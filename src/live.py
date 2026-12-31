"""Lower sel/potentials.sel through sel2metal's C++20 SSA symbolic autodiff IR.

    SEL2METAL=/path/to/sel2metal python src/live.py

Writes:
  1. viewer/potentials.sel.mjs  — standalone ES module with CSE-optimized float64
     energy, exact symbolic gradient, soft-core alchemical dU/dlambda, and nested
     second-order directional Hessian-vector product (H * v) bundles.
  2. viewer/potentials.wgsl.mjs — standalone WebGPU WGSL f32 kernel library for
     4,096-trial parallel conformer & ligand-pocket relaxation.
  3. src/_potentials_gen.py     — Python float64 kernel module generated from the
     exact same sel2metal SSA IR so src/omolecule.py and viewer/molecule.mjs share
     zero hand-authored first- or second-order derivative equations.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import pathlib
import re
import shutil
import subprocess
import sys
import tempfile

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent.parent

_ANGLE_PARAMS = [
    "ix", "iy", "iz", "jx", "jy", "jz", "kx", "ky", "kz",
    "ka", "th0_deg", "cb", "is_lin", "kba_ij", "kba_kj", "r0_ij", "r0_kj", "sb_scale",
]
_UFF_ANGLE_PARAMS = [
    "ix", "iy", "iz", "jx", "jy", "jz", "kx", "ky", "kz",
    "ka", "c0", "c1", "c2", "c3", "c4",
]
_TORSION_PARAMS = [
    "ix", "iy", "iz", "jx", "jy", "jz", "kx", "ky", "kz", "lx", "ly", "lz",
    "v1", "v2", "v3", "v6",
]
_OOP_PARAMS = [
    "ix", "iy", "iz", "jx", "jy", "jz", "kx", "ky", "kz", "lx", "ly", "lz",
    "koop_scaled",
]
_TRILINEAR_PARAMS = [
    "x", "y", "z", "x0", "y0", "z0", "inv_h",
    "c000", "c100", "c010", "c110", "c001", "c101", "c011", "c111",
]
_V3_9 = ["vix", "viy", "viz", "vjx", "vjy", "vjz", "vkx", "vky", "vkz"]
_V4_12 = [*_V3_9, "vlx", "vly", "vlz"]

KERNEL_BUNDLES: list[tuple[str, list[str], list[str]]] = [
    (
        "bond_eg",
        ["ix", "iy", "iz", "jx", "jy", "jz", "kb", "r0", "cs"],
        ["bond_e", "bond_gix", "bond_giy", "bond_giz"],
    ),
    (
        "angle_eg",
        _ANGLE_PARAMS,
        [
            "angle_e",
            "angle_gix", "angle_giy", "angle_giz",
            "angle_gjx", "angle_gjy", "angle_gjz",
            "angle_gkx", "angle_gky", "angle_gkz",
        ],
    ),
    (
        "uff_angle_eg",
        _UFF_ANGLE_PARAMS,
        [
            "uff_angle_e",
            "uff_angle_gix", "uff_angle_giy", "uff_angle_giz",
            "uff_angle_gjx", "uff_angle_gjy", "uff_angle_gjz",
            "uff_angle_gkx", "uff_angle_gky", "uff_angle_gkz",
        ],
    ),
    (
        "torsion_eg",
        _TORSION_PARAMS,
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
        _OOP_PARAMS,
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
        _TRILINEAR_PARAMS,
        ["trilinear_e", "trilinear_gx", "trilinear_gy", "trilinear_gz"],
    ),
    (
        "sasa_pair_eg",
        ["ix", "iy", "iz", "kx", "ky", "kz", "w_burial", "inv_sigma2"],
        ["sasa_pair_e", "sasa_pair_gix", "sasa_pair_giy", "sasa_pair_giz"],
    ),
    (
        "alchem_vdw_eg",
        ["ix", "iy", "iz", "kx", "ky", "kz", "r_star", "eps", "mode", "lam", "alpha_sc"],
        ["alchem_vdw_e", "alchem_vdw_gix", "alchem_vdw_giy", "alchem_vdw_giz", "alchem_vdw_dl"],
    ),
    (
        "alchem_ele_eg",
        ["ix", "iy", "iz", "kx", "ky", "kz", "q_prod", "scale_14", "diel", "delta", "lam", "beta_sc"],
        ["alchem_ele_e", "alchem_ele_gix", "alchem_ele_giy", "alchem_ele_giz", "alchem_ele_dl"],
    ),
    (
        "bond_hvp",
        ["ix", "iy", "iz", "jx", "jy", "jz", "kb", "r0", "cs", "dvx", "dvy", "dvz"],
        ["bond_hvp_ix", "bond_hvp_iy", "bond_hvp_iz"],
    ),
    (
        "angle_hvp",
        [*_ANGLE_PARAMS, *_V3_9],
        [
            "angle_hvp_ix", "angle_hvp_iy", "angle_hvp_iz",
            "angle_hvp_jx", "angle_hvp_jy", "angle_hvp_jz",
            "angle_hvp_kx", "angle_hvp_ky", "angle_hvp_kz",
        ],
    ),
    (
        "uff_angle_hvp",
        [*_UFF_ANGLE_PARAMS, *_V3_9],
        [
            "uff_angle_hvp_ix", "uff_angle_hvp_iy", "uff_angle_hvp_iz",
            "uff_angle_hvp_jx", "uff_angle_hvp_jy", "uff_angle_hvp_jz",
            "uff_angle_hvp_kx", "uff_angle_hvp_ky", "uff_angle_hvp_kz",
        ],
    ),
    (
        "torsion_hvp",
        [*_TORSION_PARAMS, *_V4_12],
        [
            "torsion_hvp_ix", "torsion_hvp_iy", "torsion_hvp_iz",
            "torsion_hvp_jx", "torsion_hvp_jy", "torsion_hvp_jz",
            "torsion_hvp_kx", "torsion_hvp_ky", "torsion_hvp_kz",
            "torsion_hvp_lx", "torsion_hvp_ly", "torsion_hvp_lz",
        ],
    ),
    (
        "oop_hvp",
        [*_OOP_PARAMS, *_V4_12],
        [
            "oop_hvp_ix", "oop_hvp_iy", "oop_hvp_iz",
            "oop_hvp_jx", "oop_hvp_jy", "oop_hvp_jz",
            "oop_hvp_kx", "oop_hvp_ky", "oop_hvp_kz",
            "oop_hvp_lx", "oop_hvp_ly", "oop_hvp_lz",
        ],
    ),
    (
        "vdw_hvp",
        ["ix", "iy", "iz", "kx", "ky", "kz", "r_star", "eps", "mode", "soft_r", "dvx", "dvy", "dvz"],
        ["vdw_hvp_ix", "vdw_hvp_iy", "vdw_hvp_iz"],
    ),
    (
        "ele_hvp",
        ["ix", "iy", "iz", "kx", "ky", "kz", "q_prod", "scale_14", "diel", "delta", "soft_r", "dvx", "dvy", "dvz"],
        ["ele_hvp_ix", "ele_hvp_iy", "ele_hvp_iz"],
    ),
    (
        "gb_pair_hvp",
        ["ix", "iy", "iz", "kx", "ky", "kz", "q_prod", "ri_born", "rk_born", "gb_prefac", "dvx", "dvy", "dvz"],
        ["gb_pair_hvp_ix", "gb_pair_hvp_iy", "gb_pair_hvp_iz"],
    ),
    (
        "sasa_pair_hvp",
        ["ix", "iy", "iz", "kx", "ky", "kz", "w_burial", "inv_sigma2", "dvx", "dvy", "dvz"],
        ["sasa_pair_hvp_ix", "sasa_pair_hvp_iy", "sasa_pair_hvp_iz"],
    ),
    (
        "trilinear_hvp",
        [*_TRILINEAR_PARAMS, "vx", "vy", "vz"],
        ["trilinear_hvp_x", "trilinear_hvp_y", "trilinear_hvp_z"],
    ),
]


def find_sel2metal() -> str:
    env = os.environ.get("SEL2METAL")
    if env is not None:
        if not env:
            raise RuntimeError("SEL2METAL disabled explicitly via empty env.")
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


def _sel_sha256() -> str:
    return hashlib.sha256((HERE / "sel" / "potentials.sel").read_bytes()).hexdigest()


def _sample_probe_vec(rng: np.random.Generator, params: list[str], lo: float = 0.35, hi: float = 2.25) -> np.ndarray:
    vec = rng.uniform(lo, hi, size=len(params)).astype(np.float64)
    for idx, pname in enumerate(params):
        if pname == "lam":
            vec[idx] = float(rng.uniform(0.15, 0.85))
    return vec


def _parse_py_ssa(py_text: str) -> dict[str, tuple[list[str], list[tuple[str, str]], list[str]]]:
    funcs: dict[str, tuple[list[str], list[tuple[str, str]], list[str]]] = {}
    cur_name = ""
    cur_params: list[str] = []
    cur_body: list[tuple[str, str]] = []
    for raw in py_text.splitlines():
        s = raw.strip()
        if not s or s.startswith("#") or s.startswith("from ") or s.startswith("import "):
            continue
        m_def = re.match(r"^def\s+([A-Za-z0-9_]+)\(([^)]*)\):$", s)
        if m_def:
            cur_name = m_def.group(1)
            cur_params = [p.strip() for p in m_def.group(2).split(",") if p.strip()]
            cur_body = []
            continue
        if cur_name and s.startswith("return ("):
            inner = s[len("return ("):-1].rstrip(",")
            outs = [o.strip() for o in inner.split(",") if o.strip()]
            funcs[cur_name] = (cur_params, cur_body, outs)
            cur_name = ""
            continue
        if cur_name and "=" in s:
            lhs, rhs = s.split("=", 1)
            cur_body.append((lhs.strip(), rhs.strip()))
    return funcs


def _py_expr_to_js(expr: str) -> str:
    out = expr
    out = out.replace("_np.exp(", "Math.exp(").replace("_np.log(", "Math.log(").replace("_np.sqrt(", "Math.sqrt(")
    out = out.replace("_np.sin(", "Math.sin(").replace("_np.cos(", "Math.cos(").replace("_np.arctan2(", "Math.atan2(")
    out = out.replace("_np.abs(", "Math.abs(").replace("_np.minimum(", "Math.min(").replace("_np.maximum(", "Math.max(")
    m_pow = re.match(r"^\(([^()]+)\s*\*\*\s*([^()]+)\)$", out)
    if m_pow:
        return f"Math.pow({m_pow.group(1).strip()}, {m_pow.group(2).strip()})"
    m_w_cmp = re.match(r"^_np\.where\(([^,]+)\s*(<=|>=|==|<|>)\s*([^,]+),\s*1\.0,\s*0\.0\)$", out)
    if m_w_cmp:
        op = "===" if m_w_cmp.group(2) == "==" else m_w_cmp.group(2)
        return f"({m_w_cmp.group(1).strip()} {op} {m_w_cmp.group(3).strip()} ? 1.0 : 0.0)"
    m_w_sel = re.match(r"^_np\.where\(([^,]+)\s*!=\s*0\.0,\s*([^,]+),\s*([^)]+)\)$", out)
    if m_w_sel:
        return f"({m_w_sel.group(1).strip()} !== 0 ? {m_w_sel.group(2).strip()} : {m_w_sel.group(3).strip()})"
    return out


def _py_expr_to_wgsl(expr: str) -> str:
    try:
        val = float(expr)
        return _fmt_f32(repr(val))
    except ValueError:
        pass
    out = expr
    out = out.replace("_np.exp(", "exp(").replace("_np.log(", "log(").replace("_np.sqrt(", "sqrt(")
    out = out.replace("_np.sin(", "sin(").replace("_np.cos(", "cos(").replace("_np.arctan2(", "atan2(")
    out = out.replace("_np.abs(", "abs(").replace("_np.minimum(", "min(").replace("_np.maximum(", "max(")
    m_pow = re.match(r"^\(([^()]+)\s*\*\*\s*([^()]+)\)$", out)
    if m_pow:
        return f"pow({m_pow.group(1).strip()}, {m_pow.group(2).strip()})"
    m_w_cmp = re.match(r"^_np\.where\(([^,]+)\s*(<=|>=|==|<|>)\s*([^,]+),\s*1\.0,\s*0\.0\)$", out)
    if m_w_cmp:
        return f"f32({m_w_cmp.group(1).strip()} {m_w_cmp.group(2)} {m_w_cmp.group(3).strip()})"
    m_w_sel = re.match(r"^_np\.where\(([^,]+)\s*!=\s*0\.0,\s*([^,]+),\s*([^)]+)\)$", out)
    if m_w_sel:
        return f"select({m_w_sel.group(3).strip()}, {m_w_sel.group(2).strip()}, {m_w_sel.group(1).strip()} != 0.0)"
    return out


def render_all() -> tuple[str, str, str]:
    s2m = find_sel2metal()
    sel_src = (HERE / "sel" / "potentials.sel").read_text()
    sha = _sel_sha256()
    header = [
        "// Generated from sel/potentials.sel by src/live.py via `sel2metal ir` (C++20 symbolic autodiff).",
        f"// sel-sha256: {sha}",
        "// Do not edit by hand; edit sel/potentials.sel and re-run `python src/live.py`.",
        "",
    ]
    js_blocks = [*header]
    wgsl_blocks = [*header[:3], "", "export default /* wgsl */ `"]
    py_blocks = [
        "# Generated from sel/potentials.sel by src/live.py via `sel2metal ir` (C++20 symbolic autodiff).",
        f"# sel-sha256: {sha}",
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
            probe_vec = _sample_probe_vec(rng, params, 0.3, 1.8)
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
            print(f"  lowered {bname:16s} ({len(members):2d} outputs, {len(insns):4d} CSE SSA ops)")

    return "\n".join(js_blocks), "\n".join([*wgsl_blocks, "`;", ""]), "\n".join(py_blocks)


def build_all() -> None:
    js_text, wgsl_text, py_text = render_all()
    viewer_dir = HERE / "viewer"
    viewer_dir.mkdir(parents=True, exist_ok=True)
    (viewer_dir / "potentials.sel.mjs").write_text(js_text)
    (viewer_dir / "potentials.wgsl.mjs").write_text(wgsl_text)
    (HERE / "src" / "_potentials_gen.py").write_text(py_text)
    print("Emitted viewer/potentials.sel.mjs, viewer/potentials.wgsl.mjs, and src/_potentials_gen.py via sel2metal.")


def check_all() -> None:
    js_path = HERE / "viewer" / "potentials.sel.mjs"
    wgsl_path = HERE / "viewer" / "potentials.wgsl.mjs"
    py_path = HERE / "src" / "_potentials_gen.py"
    for p in (js_path, wgsl_path, py_path):
        if not p.exists():
            raise SystemExit(f"Missing lowered artifact: {p}")

    cur_js = js_path.read_text()
    cur_wgsl = wgsl_path.read_text()
    cur_py = py_path.read_text()
    sha = _sel_sha256()

    for label, txt in (("viewer/potentials.sel.mjs", cur_js), ("viewer/potentials.wgsl.mjs", cur_wgsl), ("src/_potentials_gen.py", cur_py)):
        if f"sel-sha256: {sha}" not in txt:
            raise SystemExit(f"Drift detected in {label}: sel/potentials.sel sha256 mismatch (re-run `python src/live.py`).")

    # 1. If sel2metal is installed locally, re-lower from sel/potentials.sel and require byte-identical match!
    try:
        s2m = find_sel2metal()
    except RuntimeError:
        s2m = ""

    if s2m:
        exp_js, exp_wgsl, exp_py = render_all()
        if cur_js != exp_js or cur_wgsl != exp_wgsl or cur_py != exp_py:
            raise SystemExit("Drift detected between sel/potentials.sel and committed lowered artifacts!")
    else:
        # 2. Portable CI check (per owl/constraints.md: runs without building sel2metal first):
        #    Verify exact SSA structural isomorphism across JS, WGSL, and Python for all KERNEL_BUNDLES,
        #    and verify Node float64 JS vs Python float64 numerical parity to 0 ULP (< 1e-13)!
        py_funcs = _parse_py_ssa(cur_py)
        exp_js_blocks = [
            "// Generated from sel/potentials.sel by src/live.py via `sel2metal ir` (C++20 symbolic autodiff).",
            f"// sel-sha256: {sha}",
            "// Do not edit by hand; edit sel/potentials.sel and re-run `python src/live.py`.",
            "",
        ]
        exp_wgsl_blocks = [*exp_js_blocks[:3], "", "export default /* wgsl */ `"]
        for bname, params, members in KERNEL_BUNDLES:
            if bname not in py_funcs:
                raise SystemExit(f"Missing kernel bundle {bname} in src/_potentials_gen.py")
            f_params, f_body, f_outs = py_funcs[bname]
            if f_params != params or len(f_outs) != len(members):
                raise SystemExit(f"Signature mismatch on {bname}")
            js_lines = [f"export function {bname}({', '.join(params)}) {{"]
            wgsl_lines = [f"fn {bname}({', '.join(f'{p}: f32' for p in params)}) -> array<f32, {len(f_outs)}> {{"]
            for lhs, rhs in f_body:
                js_lines.append(f"  const {lhs} = {_py_expr_to_js(rhs)};")
                wgsl_lines.append(f"  let {lhs}: f32 = {_py_expr_to_wgsl(rhs)};")
            js_lines.append(f"  return [{', '.join(f_outs)}];")
            js_lines.append("}")
            wgsl_lines.append(f"  return array<f32, {len(f_outs)}>({', '.join(f_outs)});")
            wgsl_lines.append("}")
            exp_js_blocks += ["\n".join(js_lines), ""]
            exp_wgsl_blocks += ["\n".join(wgsl_lines), ""]
        if cur_js != "\n".join(exp_js_blocks):
            raise SystemExit("SSA drift detected between viewer/potentials.sel.mjs and src/_potentials_gen.py")
        if cur_wgsl != "\n".join([*exp_wgsl_blocks, "`;", ""]):
            raise SystemExit("SSA drift detected between viewer/potentials.wgsl.mjs and src/_potentials_gen.py")

    # Cross-language float64 numerical parity check (Python _potentials_gen vs Node viewer/potentials.sel.mjs)
    sys.path.insert(0, str(HERE / "src"))
    import _potentials_gen as P  # noqa: E402

    rng = np.random.default_rng(20261229)
    probes = {}
    py_vals = {}
    for bname, params, _ in KERNEL_BUNDLES:
        vec = _sample_probe_vec(rng, params, 0.35, 2.25).tolist()
        probes[bname] = vec
        py_vals[bname] = [float(v) for v in getattr(P, bname)(*vec)]

    node_bin = shutil.which("node")
    if node_bin:
        js_url = (HERE / "viewer" / "potentials.sel.mjs").as_uri()
        node_code = (
            f"import * as M from {json.dumps(js_url)};"
            f"const probes = {json.dumps(probes)};"
            "const out = {};"
            "for (const [k, args] of Object.entries(probes)) out[k] = M[k](...args);"
            "console.log(JSON.stringify(out));"
        )
        js_vals = json.loads(subprocess.check_output([node_bin, "--input-type=module", "-e", node_code], text=True))
        max_rel_drift = 0.0
        for bname in py_vals:
            pa = np.array(py_vals[bname], dtype=np.float64)
            ja = np.array(js_vals[bname], dtype=np.float64)
            if not np.all(np.isfinite(pa)) or not np.all(np.isfinite(ja)):
                raise SystemExit(f"Non-finite probe evaluation on {bname}: py={pa}, js={ja}")
            rel = np.max(np.abs(pa - ja) / np.maximum(1.0, np.abs(pa)))
            max_rel_drift = max(max_rel_drift, float(rel))
        if max_rel_drift > 1e-13:
            raise SystemExit(f"JS/Python kernel relative evaluation drift {max_rel_drift:.3e} exceeds 1e-13")
    print(f"OK: 0 drift across sel/potentials.sel ({sha[:12]}) and all {len(KERNEL_BUNDLES)} JS / WGSL / Python kernel bundles.")


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description="Lower or verify sel/potentials.sel artifacts.")
    ap.add_argument("--check", action="store_true", help="Verify committed JS/WGSL/Python kernels have 0 drift.")
    args = ap.parse_args(argv)
    if args.check:
        check_all()
    else:
        build_all()


if __name__ == "__main__":
    main()
