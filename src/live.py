"""Lower sel/potentials.sel through sel2metal's C++20 SSA symbolic autodiff IR.

    SEL2METAL=/path/to/sel2metal python src/live.py

Writes:
  1. viewer/potentials.sel.mjs  — standalone ES module with CSE-optimized float64
     energy & exact symbolic gradient bundles for every molecular mechanics kernel.
  2. viewer/potentials.wgsl.mjs — standalone WebGPU WGSL f32 kernel library for
     4,096-trial parallel conformer & ligand-pocket relaxation.
  3. src/_potentials_gen.py     — Python float64 kernel module generated from the
     exact same sel2metal SSA IR so src/omolecule.py and viewer/molecule.mjs share
     zero hand-authored derivative equations.
"""
from __future__ import annotations

import os
import pathlib
import re
import shutil
import subprocess
import tempfile

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent.parent

KERNEL_BUNDLES: list[tuple[str, list[str], list[str]]] = [
    (
        "bond_eg",
        ["ix", "iy", "iz", "jx", "jy", "jz", "kb", "r0", "cs"],
        ["bond_e", "bond_gix", "bond_giy", "bond_giz"],
    ),
    (
        "angle_eg",
        [
            "ix", "iy", "iz", "jx", "jy", "jz", "kx", "ky", "kz",
            "ka", "th0_deg", "cb", "is_lin", "kba_ij", "kba_kj", "r0_ij", "r0_kj", "sb_scale",
        ],
        [
            "angle_e",
            "angle_gix", "angle_giy", "angle_giz",
            "angle_gjx", "angle_gjy", "angle_gjz",
            "angle_gkx", "angle_gky", "angle_gkz",
        ],
    ),
    (
        "uff_angle_eg",
        [
            "ix", "iy", "iz", "jx", "jy", "jz", "kx", "ky", "kz",
            "ka", "c0", "c1", "c2", "c3", "c4",
        ],
        [
            "uff_angle_e",
            "uff_angle_gix", "uff_angle_giy", "uff_angle_giz",
            "uff_angle_gjx", "uff_angle_gjy", "uff_angle_gjz",
            "uff_angle_gkx", "uff_angle_gky", "uff_angle_gkz",
        ],
    ),
    (
        "torsion_eg",
        [
            "ix", "iy", "iz", "jx", "jy", "jz", "kx", "ky", "kz", "lx", "ly", "lz",
            "v1", "v2", "v3", "v6",
        ],
        [
            "torsion_e",
            "torsion_gix", "torsion_giy", "torsion_giz",
            "torsion_gjx", "torsion_gjy", "torsion_gjz",
            "torsion_gkx", "torsion_gky", "torsion_gkz",
            "torsion_glx", "torsion_gly", "torsion_glz",
        ],
    ),
    (
        "oop_eg",
        [
            "ix", "iy", "iz", "jx", "jy", "jz", "kx", "ky", "kz", "lx", "ly", "lz",
            "koop_scaled",
        ],
        [
            "oop_e",
            "oop_gix", "oop_giy", "oop_giz",
            "oop_gjx", "oop_gjy", "oop_gjz",
            "oop_gkx", "oop_gky", "oop_gkz",
            "oop_glx", "oop_gly", "oop_glz",
        ],
    ),
    (
        "vdw_eg",
        ["ix", "iy", "iz", "kx", "ky", "kz", "r_star", "eps", "mode", "soft_r"],
        ["vdw_e", "vdw_gix", "vdw_giy", "vdw_giz"],
    ),
    (
        "ele_eg",
        ["ix", "iy", "iz", "kx", "ky", "kz", "q_prod", "scale_14", "diel", "delta", "soft_r"],
        ["ele_e", "ele_gix", "ele_giy", "ele_giz"],
    ),
    (
        "gb_pair_eg",
        ["ix", "iy", "iz", "kx", "ky", "kz", "q_prod", "ri_born", "rk_born", "gb_prefac"],
        ["gb_pair_e", "gb_pair_gix", "gb_pair_giy", "gb_pair_giz"],
    ),
    (
        "trilinear_eg",
        [
            "x", "y", "z", "x0", "y0", "z0", "inv_h",
            "c000", "c100", "c010", "c110", "c001", "c101", "c011", "c111",
        ],
        ["trilinear_e", "trilinear_gx", "trilinear_gy", "trilinear_gz"],
    ),
]


def find_sel2metal() -> str:
    env = os.environ.get("SEL2METAL")
    if env:
        return env
    which = shutil.which("sel2metal")
    if which:
        return which
    for candidate in (
        pathlib.Path("/Users/jamescouch/dev/sel2metal/build/sel2metal"),
        HERE.parent / "sel2metal" / "build" / "sel2metal",
    ):
        if candidate.exists():
            return str(candidate)
    raise RuntimeError("Set SEL2METAL=/path/to/sel2metal.")


def _parse_forward_ssa(ir_text: str, param_names: list[str]) -> tuple[list[tuple[str, str, list[str]]], str]:
    insns: list[tuple[str, str, list[str]]] = []
    aliases: dict[str, str] = {}
    out_reg = ""
    in_fwd = False
    for raw in ir_text.splitlines():
        s = raw.strip()
        if s.startswith("; target ") and "(forward)" in s:
            in_fwd = True
            continue
        if not in_fwd:
            continue
        if s.startswith("; target "):
            break
        if s.startswith("outputs:"):
            first = s.split(":", 1)[1].split(",")[0].strip().lstrip("%")
            out_reg = aliases.get(first, f"_ssa{first}")
            break
        m = re.match(r"%(\d+)\s*:\s*[^=]+=\s*([A-Za-z0-9_]+)(.*)$", s)
        if not m:
            continue
        rid, op, rest = m.group(1), m.group(2), m.group(3).strip()
        if op in ("Param", "Input"):
            aliases[rid] = "__input__"
            continue
        if op == "Slice":
            sm = re.search(r"axis=0,\s*(\d+)\.\.(\d+)", rest)
            if not sm:
                raise RuntimeError(f"Unexpected Slice in sel2metal IR: {s}")
            aliases[rid] = param_names[int(sm.group(1))]
            continue
        if op == "Reshape":
            am = re.search(r"%(\d+)", rest)
            src = am.group(1)
            aliases[rid] = param_names[0] if aliases.get(src) == "__input__" else aliases.get(src, f"_ssa{src}")
            continue
        if op == "Const":
            cm = re.search(r"\[([^\]]+)\]", rest)
            insns.append((f"_ssa{rid}", "Const", [cm.group(1).strip()]))
            continue
        args = [aliases.get(a, f"_ssa{a}") for a in re.findall(r"%(\d+)", rest)]
        insns.append((f"_ssa{rid}", op, args))
    if not out_reg:
        raise RuntimeError(f"Missing outputs register in sel2metal IR:\n{ir_text[:600]}")
    return insns, out_reg


JS_OPS = {
    "Add": "({0} + {1})", "Sub": "({0} - {1})", "Mul": "({0} * {1})", "Div": "({0} / {1})", "Neg": "(-{0})",
    "Exp": "Math.exp({0})", "Log": "Math.log({0})", "Sqrt": "Math.sqrt({0})",
    "Sin": "Math.sin({0})", "Cos": "Math.cos({0})", "Atan2": "Math.atan2({0}, {1})",
    "Abs": "Math.abs({0})", "MinElem": "Math.min({0}, {1})", "MaxElem": "Math.max({0}, {1})", "Pow": "Math.pow({0}, {1})",
    "CmpLt": "({0} < {1} ? 1.0 : 0.0)", "CmpLe": "({0} <= {1} ? 1.0 : 0.0)",
    "CmpGt": "({0} > {1} ? 1.0 : 0.0)", "CmpGe": "({0} >= {1} ? 1.0 : 0.0)", "CmpEq": "({0} === {1} ? 1.0 : 0.0)",
    "Where": "({0} !== 0 ? {1} : {2})", "Select": "({0} !== 0 ? {1} : {2})",
}

WGSL_OPS = {
    "Add": "({0} + {1})", "Sub": "({0} - {1})", "Mul": "({0} * {1})", "Div": "({0} / {1})", "Neg": "(-{0})",
    "Exp": "exp({0})", "Log": "log({0})", "Sqrt": "sqrt({0})",
    "Sin": "sin({0})", "Cos": "cos({0})", "Atan2": "atan2({0}, {1})",
    "Abs": "abs({0})", "MinElem": "min({0}, {1})", "MaxElem": "max({0}, {1})", "Pow": "pow({0}, {1})",
    "CmpLt": "f32({0} < {1})", "CmpLe": "f32({0} <= {1})",
    "CmpGt": "f32({0} > {1})", "CmpGe": "f32({0} >= {1})", "CmpEq": "f32({0} == {1})",
    "Where": "select({2}, {1}, {0} != 0.0)", "Select": "select({2}, {1}, {0} != 0.0)",
}

PY_OPS = {
    "Add": "({0} + {1})", "Sub": "({0} - {1})", "Mul": "({0} * {1})", "Div": "({0} / {1})", "Neg": "(-{0})",
    "Exp": "_np.exp({0})", "Log": "_np.log({0})", "Sqrt": "_np.sqrt({0})",
    "Sin": "_np.sin({0})", "Cos": "_np.cos({0})", "Atan2": "_np.arctan2({0}, {1})",
    "Abs": "_np.abs({0})", "MinElem": "_np.minimum({0}, {1})", "MaxElem": "_np.maximum({0}, {1})", "Pow": "({0} ** {1})",
    "CmpLt": "_np.where({0} < {1}, 1.0, 0.0)", "CmpLe": "_np.where({0} <= {1}, 1.0, 0.0)",
    "CmpGt": "_np.where({0} > {1}, 1.0, 0.0)", "CmpGe": "_np.where({0} >= {1}, 1.0, 0.0)",
    "CmpEq": "_np.where({0} == {1}, 1.0, 0.0)",
    "Where": "_np.where({0} != 0.0, {1}, {2})", "Select": "_np.where({0} != 0.0, {1}, {2})",
}


def _cse_and_dce(insns: list[tuple[str, str, list[str]]], outs: list[str]):
    first: dict[tuple[str, ...], str] = {}
    same: dict[str, str] = {}
    unique = []
    for dst, op, args in insns:
        args = [same.get(a, a) for a in args]
        same[dst] = first.setdefault((op, *args), dst)
        if same[dst] == dst:
            unique.append((dst, op, args))
    outs = [same.get(r, r) for r in outs]
    needed, kept = set(outs), []
    for dst, op, args in reversed(unique):
        if dst in needed:
            needed.update(args)
            kept.append((dst, op, args))
    return kept[::-1], outs


def _fmt_f32(val: str) -> str:
    s = repr(float(val))
    if "." not in s and "e" not in s and "E" not in s:
        s += ".0"
    return s


def build_all() -> None:
    s2m = find_sel2metal()
    sel_src = (HERE / "sel" / "potentials.sel").read_text()
    header = [
        "// Generated from sel/potentials.sel by src/live.py via `sel2metal ir` (C++20 symbolic autodiff).",
        "// Do not edit by hand; edit sel/potentials.sel and re-run `python src/live.py`.",
        "",
    ]
    js_blocks = [*header]
    wgsl_blocks = [*header[:2], "", "export default /* wgsl */ `"]
    py_blocks = [
        "# Generated from sel/potentials.sel by src/live.py via `sel2metal ir` (C++20 symbolic autodiff).",
        "# Do not edit by hand; edit sel/potentials.sel and re-run `python src/live.py`.",
        "from __future__ import annotations",
        "import numpy as _np",
        "",
    ]

    with tempfile.TemporaryDirectory() as tmp:
        tmp_p = pathlib.Path(tmp)
        rng = np.random.default_rng(2026)
        for bname, params, members in KERNEL_BUNDLES:
            args_sel = ", ".join(f"p_in[{i}]" for i in range(len(params)))
            probe_vec = rng.uniform(0.3, 1.8, size=len(params)).astype(np.float64)
            np.savez(tmp_p / "in.npz", p_in=probe_vec)
            insns: list[tuple[str, str, list[str]]] = []
            outs: list[str] = []
            for k, member in enumerate(members):
                (tmp_p / "p.sel").write_text(sel_src + f"\nprobe_val = {member}({args_sel})\n")
                ir = subprocess.check_output(
                    [s2m, "ir", str(tmp_p / "p.sel"), "probe_val", "--data", str(tmp_p / "in.npz")],
                    text=True,
                )
                body, out_reg = _parse_forward_ssa(ir, params)
                tag = lambda r, k=k: re.sub(r"^_ssa(\d+)$", rf"s{k}_\1", r)
                insns += [(tag(dst), op, args if op == "Const" else [tag(a) for a in args]) for dst, op, args in body]
                outs.append(tag(out_reg))
            insns, outs = _cse_and_dce(insns, outs)

            # Emit JS
            js_lines = [f"export function {bname}({', '.join(params)}) {{"]
            for dst, op, args in insns:
                expr = repr(float(args[0])) if op == "Const" else JS_OPS[op].format(*args)
                js_lines.append(f"  const {dst} = {expr};")
            js_lines.append(f"  return [{', '.join(outs)}];")
            js_lines.append("}")
            js_blocks += ["\n".join(js_lines), ""]

            # Emit WGSL
            ret_t = f"array<f32, {len(outs)}>"
            wgsl_lines = [f"fn {bname}({', '.join(f'{p}: f32' for p in params)}) -> {ret_t} {{"]
            for dst, op, args in insns:
                expr = _fmt_f32(args[0]) if op == "Const" else WGSL_OPS[op].format(*args)
                wgsl_lines.append(f"  let {dst}: f32 = {expr};")
            wgsl_lines.append(f"  return {ret_t}({', '.join(outs)});")
            wgsl_lines.append("}")
            wgsl_blocks += ["\n".join(wgsl_lines), ""]

            # Emit vectorized NumPy / scalar Python
            py_lines = [f"def {bname}({', '.join(params)}):"]
            for dst, op, args in insns:
                expr = repr(float(args[0])) if op == "Const" else PY_OPS[op].format(*args)
                py_lines.append(f"    {dst} = {expr}")
            py_lines.append(f"    return ({', '.join(outs)},)")
            py_blocks += ["\n".join(py_lines), ""]
            print(f"  lowered {bname:16s} ({len(members):2d} outputs, {len(insns):3d} CSE SSA ops)")

    viewer_dir = HERE / "viewer"
    viewer_dir.mkdir(parents=True, exist_ok=True)
    (viewer_dir / "potentials.sel.mjs").write_text("\n".join(js_blocks))
    (viewer_dir / "potentials.wgsl.mjs").write_text("\n".join([*wgsl_blocks, "`;", ""]))
    (HERE / "src" / "_potentials_gen.py").write_text("\n".join(py_blocks))
    print("Emitted viewer/potentials.sel.mjs, viewer/potentials.wgsl.mjs, and src/_potentials_gen.py via sel2metal.")


if __name__ == "__main__":
    build_all()
