"""Symbolic Selection Calculus (.sel) first- and second-order potential-energy derivative tests.

Verifies:
1. `python3 src/live.py --check` reports 0 drift across `sel/potentials.sel`,
   `viewer/potentials.sel.mjs`, `viewer/potentials.wgsl.mjs`, and `src/_potentials_gen.py`
   across all 22 kernel bundles (both with `sel2metal` and in portable no-`sel2metal` CI mode).
2. All 12 `.sel`-lowered energy-and-gradient (`_eg`) kernel bundles (including soft-core
   alchemical `dU/dlambda` and nonpolar `SASA` burial) agree with central finite differences
   (`eps = 1e-6`, `max error < 1e-7`) in both Python float64 and browser ES modules.
3. All 10 nested second-order `.sel`-lowered directional Hessian-vector product (`_hvp`) bundles
   agree with central finite differences of symbolic gradients (`< 1e-6 kcal/(mol*A^2)`) in
   both Python float64 and browser ES modules.
4. Molecular `evaluate_energy_forces`, `evaluate_hessian_vector_product`, and `evaluate_analytical_hessian`
   (vacuum, Still GB, and full GBSA) satisfy FD tolerances, exact Hessian symmetry (`|H - H^T| < 1e-11`),
   rigid SE(3) translation (`< 1e-12 kcal/mol`) and SO(3) rotation (`< 1e-11 kcal/mol`) invariance,
   and zero net internal force (`< 1e-11`) plus zero net internal torque (`< 1e-11`).
"""
from __future__ import annotations

import json
import os
import pathlib
import shutil
import subprocess
import sys

import numpy as np
import pytest

import _potentials_gen as P
import live as L
import omolecule as OM

HERE = pathlib.Path(__file__).resolve().parent.parent


def _random_so3(rng: np.random.Generator) -> np.ndarray:
    q = rng.normal(size=4)
    q /= np.linalg.norm(q)
    w, x, y, z = q
    return np.array(
        [
            [1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - w * z), 2.0 * (x * z + w * y)],
            [2.0 * (x * y + w * z), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - w * x)],
            [2.0 * (x * z - w * y), 2.0 * (y * z + w * x), 1.0 - 2.0 * (x * x + y * y)],
        ],
        dtype=np.float64,
    )


def _eg_kernel_test_cases(rng: np.random.Generator) -> list[tuple[str, list[float], list[int]]]:
    """Generate physical random configurations for all 12 first-order (_eg) sel2metal kernel bundles."""
    cases: list[tuple[str, list[float], list[int]]] = []

    # 1. bond_eg (both MMFF94 quartic cs=-2.0 and UFF harmonic cs=0.0)
    for cs in (-2.0, 0.0):
        for _ in range(10):
            xi = rng.uniform(-2.0, 2.0, size=3)
            u = rng.normal(size=3)
            u /= np.linalg.norm(u)
            r0 = float(rng.uniform(1.08, 1.56))
            xj = xi + u * (r0 + float(rng.uniform(-0.14, 0.14)))
            kb = float(rng.uniform(250.0, 850.0))
            cases.append(("bond_eg", [*xi, *xj, kb, r0, cs], [0, 1, 2]))

    # 2. angle_eg (nonlinear cubic + stretch-bend is_lin=0 and linear sp is_lin=1)
    for is_lin in (0.0, 1.0):
        for _ in range(10):
            xj = rng.uniform(-1.5, 1.5, size=3)
            u = rng.normal(size=3)
            u /= np.linalg.norm(u)
            if is_lin > 0.5:
                v = -u + rng.normal(0.0, 0.2, size=3)
                v /= np.linalg.norm(v)
                th0 = 180.0
                ka = float(rng.uniform(25.0, 75.0))
            else:
                th0 = float(rng.uniform(104.0, 125.0))
                perp = rng.normal(size=3)
                perp -= np.dot(perp, u) * u
                perp /= np.linalg.norm(perp)
                ang = np.radians(th0 + float(rng.uniform(-12.0, 12.0)))
                v = np.cos(ang) * u + np.sin(ang) * perp
                ka = float(rng.uniform(0.02, 0.12))
            r0_ij = float(rng.uniform(1.08, 1.55))
            r0_kj = float(rng.uniform(1.08, 1.55))
            xi = xj + u * (r0_ij + float(rng.uniform(-0.08, 0.08)))
            xk = xj + v * (r0_kj + float(rng.uniform(-0.08, 0.08)))
            cb = -0.006981317
            kba_ij = float(rng.uniform(-0.15, 0.35))
            kba_kj = float(rng.uniform(-0.15, 0.35))
            cases.append(("angle_eg", [*xi, *xj, *xk, ka, th0, cb, is_lin, kba_ij, kba_kj, r0_ij, r0_kj, 2.51210], list(range(9))))

    # 3. uff_angle_eg
    for c0, c1, c2, c3, c4 in [(0.55, 0.66, 0.28, 0.0, 0.0), (1.0, 0.0, 0.0, -1.0, 0.0), (1.0, 1.0, 0.0, 0.0, 0.0), (1.0, 0.0, 0.0, 0.0, -1.0)]:
        for _ in range(5):
            xj = rng.uniform(-1.5, 1.5, size=3)
            u = rng.normal(size=3)
            u /= np.linalg.norm(u)
            v = rng.normal(size=3)
            v /= np.linalg.norm(v)
            xi = xj + u * float(rng.uniform(1.05, 1.60))
            xk = xj + v * float(rng.uniform(1.05, 1.60))
            ka = float(rng.uniform(15.0, 110.0))
            cases.append(("uff_angle_eg", [*xi, *xj, *xk, ka, c0, c1, c2, c3, c4], list(range(9))))

    # 4. torsion_eg
    for _ in range(16):
        xj = rng.uniform(-1.0, 1.0, size=3)
        xk = xj + np.array([1.48, 0.12, -0.08]) + rng.normal(0.0, 0.08, size=3)
        xi = xj + np.array([-0.55, 1.25, 0.35]) + rng.normal(0.0, 0.15, size=3)
        xl = xk + np.array([0.52, -0.88, 0.96]) + rng.normal(0.0, 0.15, size=3)
        v1, v2, v3, v6 = rng.uniform(-2.5, 4.5, size=4).tolist()
        cases.append(("torsion_eg", [*xi, *xj, *xk, *xl, v1, v2, v3, v6], list(range(12))))

    # 5. oop_eg
    for _ in range(16):
        xj = rng.uniform(-1.0, 1.0, size=3)
        xi = xj + np.array([1.36, 0.10, 0.08]) + rng.normal(0.0, 0.08, size=3)
        xk = xj + np.array([-0.68, 1.18, -0.06]) + rng.normal(0.0, 0.08, size=3)
        xl = xj + np.array([-0.66, -1.16, 0.32]) + rng.normal(0.0, 0.08, size=3)
        koop = float(rng.uniform(0.004, 0.05))
        cases.append(("oop_eg", [*xi, *xj, *xk, *xl, koop], list(range(12))))

    # 6. vdw_eg
    for mode in (0.0, 1.0):
        for soft_r in (0.0, 0.35):
            for _ in range(5):
                xi = rng.uniform(-1.5, 1.5, size=3)
                d = rng.normal(size=3)
                d /= np.linalg.norm(d)
                xk = xi + d * float(rng.uniform(2.6, 5.2))
                r_star = float(rng.uniform(3.1, 4.2))
                eps = float(rng.uniform(0.04, 0.28))
                cases.append(("vdw_eg", [*xi, *xk, r_star, eps, mode, soft_r], [0, 1, 2]))

    # 7. ele_eg
    for soft_r in (0.0, 0.25):
        for _ in range(8):
            xi = rng.uniform(-1.5, 1.5, size=3)
            d = rng.normal(size=3)
            d /= np.linalg.norm(d)
            xk = xi + d * float(rng.uniform(2.2, 5.5))
            q_prod = float(rng.uniform(-0.45, 0.45))
            scale_14 = float(rng.choice([0.75, 1.0]))
            diel = float(rng.choice([1.0, 2.0, 4.0]))
            cases.append(("ele_eg", [*xi, *xk, q_prod, scale_14, diel, 0.05, soft_r], [0, 1, 2]))

    # 8. gb_pair_eg
    for _ in range(12):
        xi = rng.uniform(-1.5, 1.5, size=3)
        d = rng.normal(size=3)
        d /= np.linalg.norm(d)
        xk = xi + d * float(rng.uniform(1.8, 5.5))
        q_prod = float(rng.uniform(-0.45, 0.45))
        ri_born = float(rng.uniform(1.25, 2.05))
        rk_born = float(rng.uniform(1.25, 2.05))
        gb_prefac = -2.0 * 0.5 * (1.0 - 1.0 / 78.5)
        cases.append(("gb_pair_eg", [*xi, *xk, q_prod, ri_born, rk_born, gb_prefac], [0, 1, 2]))

    # 9. trilinear_eg
    for _ in range(12):
        x0, y0, z0 = rng.uniform(-4.0, 4.0, size=3).tolist()
        h = 0.25
        x, y, z = x0 + float(rng.uniform(0.02, 0.23)), y0 + float(rng.uniform(0.02, 0.23)), z0 + float(rng.uniform(0.02, 0.23))
        corners = rng.uniform(-12.0, 18.0, size=8).tolist()
        cases.append(("trilinear_eg", [x, y, z, x0, y0, z0, 1.0 / h, *corners], [0, 1, 2]))

    # 10. sasa_pair_eg (nonpolar GBSA Gaussian surface burial)
    for _ in range(12):
        xi = rng.uniform(-1.5, 1.5, size=3)
        xk = xi + rng.normal(0.0, 1.6, size=3)
        w_burial = float(rng.uniform(0.01, 0.08))
        inv_s2 = float(rng.uniform(0.03, 0.12))
        cases.append(("sasa_pair_eg", [*xi, *xk, w_burial, inv_s2], [0, 1, 2]))

    # 11. alchem_vdw_eg (tests ix, iy, iz AND lam slot 9 for exact dU/dlambda!)
    for mode in (0.0, 1.0):
        for _ in range(8):
            xi = rng.uniform(-1.5, 1.5, size=3)
            d = rng.normal(size=3)
            d /= np.linalg.norm(d)
            xk = xi + d * float(rng.uniform(2.3, 5.0))
            r_star = float(rng.uniform(3.0, 4.1))
            eps = float(rng.uniform(0.05, 0.25))
            lam = float(rng.uniform(0.08, 0.92))
            cases.append(("alchem_vdw_eg", [*xi, *xk, r_star, eps, mode, lam, 0.5], [0, 1, 2, 9]))

    # 12. alchem_ele_eg (tests ix, iy, iz AND lam slot 10 for exact dU/dlambda!)
    for _ in range(12):
        xi = rng.uniform(-1.5, 1.5, size=3)
        xk = xi + rng.normal(0.0, 1.2, size=3)
        q_prod = float(rng.uniform(-0.45, 0.45))
        lam = float(rng.uniform(0.08, 0.92))
        cases.append(("alchem_ele_eg", [*xi, *xk, q_prod, 1.0, 2.0, 0.05, lam, 0.5], [0, 1, 2, 10]))

    return cases


def _hvp_kernel_test_cases(rng: np.random.Generator) -> list[tuple[str, str, list[float], list[int], list[float]]]:
    """Pair each of the 10 nested second-order _hvp bundles with its _eg bundle for directional FD verification."""
    eg_map: dict[str, list[list[float]]] = {}
    for bname, args, _ in _eg_kernel_test_cases(rng):
        eg_map.setdefault(bname, []).append(args)

    specs = [
        ("bond_hvp", "bond_eg", [0, 1, 2], True),
        ("angle_hvp", "angle_eg", list(range(9)), False),
        ("uff_angle_hvp", "uff_angle_eg", list(range(9)), False),
        ("torsion_hvp", "torsion_eg", list(range(12)), False),
        ("oop_hvp", "oop_eg", list(range(12)), False),
        ("vdw_hvp", "vdw_eg", [0, 1, 2], True),
        ("ele_hvp", "ele_eg", [0, 1, 2], True),
        ("gb_pair_hvp", "gb_pair_eg", [0, 1, 2], True),
        ("sasa_pair_hvp", "sasa_pair_eg", [0, 1, 2], True),
        ("trilinear_hvp", "trilinear_eg", [0, 1, 2], False),
    ]

    hvp_cases: list[tuple[str, str, list[float], list[int], list[float]]] = []
    for hvp_name, eg_name, pert_slots, is_pair_diff in specs:
        for base_args in eg_map[eg_name][:8]:
            if is_pair_diff:
                # Perturb both atom i (slots 0..2) and atom j/k (slots 3..5); kernel receives dv = vi - vk
                vi = rng.normal(0.0, 0.7, size=3)
                vk = rng.normal(0.0, 0.7, size=3)
                dv = (vi - vk).tolist()
                full_v = [*vi.tolist(), *vk.tolist()]
                hvp_cases.append((hvp_name, eg_name, [*base_args, *dv], [0, 1, 2, 3, 4, 5], full_v))
            else:
                v_vec = rng.normal(0.0, 0.7, size=len(pert_slots)).tolist()
                hvp_cases.append((hvp_name, eg_name, [*base_args, *v_vec], pert_slots, v_vec))
    return hvp_cases


def test_live_sel_check_zero_drift_and_portable_ci_mode() -> None:
    """`python3 src/live.py --check` verifies 0 drift both with sel2metal and in portable CI mode."""
    assert len(L.KERNEL_BUNDLES) == 22

    proc = subprocess.run(
        [sys.executable, str(HERE / "src" / "live.py"), "--check"],
        cwd=str(HERE),
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"live.py --check failed:\n{proc.stdout}\n{proc.stderr}"
    assert "0 drift" in proc.stdout

    # Also verify portable CI check path (when sel2metal is absent)
    env_portable = {**os.environ, "SEL2METAL": ""}
    proc_ci = subprocess.run(
        [sys.executable, str(HERE / "src" / "live.py"), "--check"],
        cwd=str(HERE),
        env=env_portable,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc_ci.returncode == 0, f"Portable live.py --check failed:\n{proc_ci.stdout}\n{proc_ci.stderr}"
    assert "0 drift" in proc_ci.stdout


def test_all_22_sel_eg_and_hvp_bundles_central_finite_differences_python_and_js() -> None:
    """All 12 _eg and 10 _hvp .sel-lowered kernel bundles match central FD in Python & browser JS."""
    rng = np.random.default_rng(20261231)
    eg_cases = _eg_kernel_test_cases(rng)
    hvp_cases = _hvp_kernel_test_cases(rng)

    seen_eg = {c[0] for c in eg_cases}
    seen_hvp = {c[0] for c in hvp_cases}
    expected_bundles = {b[0] for b in L.KERNEL_BUNDLES}
    assert len(seen_eg) == 12 and len(seen_hvp) == 10
    assert (seen_eg | seen_hvp) == expected_bundles

    eps = 1e-6
    for bname, args, coord_indices in eg_cases:
        fn = getattr(P, bname)
        out = fn(*args)
        analytic_grads = [float(v) for v in out[1:]]
        assert len(analytic_grads) == len(coord_indices)
        for g_slot, p_idx in enumerate(coord_indices):
            ap = list(args)
            am = list(args)
            ap[p_idx] += eps
            am[p_idx] -= eps
            fd_grad = (float(fn(*ap)[0]) - float(fn(*am)[0])) / (2.0 * eps)
            err = abs(analytic_grads[g_slot] - fd_grad)
            assert err < 1e-7, f"{bname} grad[{g_slot}]={analytic_grads[g_slot]} vs FD={fd_grad} (err={err:.3e})"

    eps_h = 1e-6
    for hvp_name, eg_name, hvp_args, pert_slots, full_v in hvp_cases:
        fn_hvp = getattr(P, hvp_name)
        fn_eg = getattr(P, eg_name)
        hv_analytic = [float(x) for x in fn_hvp(*hvp_args)]
        n_base = len(hvp_args) - (3 if len(pert_slots) == 6 and len(hv_analytic) == 3 else len(pert_slots))
        base_args = hvp_args[:n_base]
        ap = list(base_args)
        am = list(base_args)
        for slot, delta_v in zip(pert_slots, full_v):
            ap[slot] += eps_h * delta_v
            am[slot] -= eps_h * delta_v
        gp = fn_eg(*ap)[1:1 + len(hv_analytic)]
        gm = fn_eg(*am)[1:1 + len(hv_analytic)]
        for k_out in range(len(hv_analytic)):
            fd_hv = (float(gp[k_out]) - float(gm[k_out])) / (2.0 * eps_h)
            err = abs(hv_analytic[k_out] - fd_hv)
            assert err < 1e-6, f"{hvp_name}[{k_out}]={hv_analytic[k_out]} vs FD={fd_hv} (err={err:.3e})"

    # Verify viewer/potentials.sel.mjs in Node across all 12 _eg and 10 _hvp bundles!
    node_bin = shutil.which("node")
    assert node_bin is not None
    js_url = (HERE / "viewer" / "potentials.sel.mjs").as_uri()
    script = f"""
    import fs from 'node:fs';
    import * as K from {json.dumps(js_url)};
    const payload = JSON.parse(fs.readFileSync(0, 'utf8'));
    let worstEg = 0.0, worstHvp = 0.0;
    const eps = 1e-6, epsH = 1e-6;
    for (const [bname, args, idxs] of payload.eg) {{
      const fn = K[bname];
      const out = fn(...args);
      for (let s = 0; s < idxs.length; s++) {{
        const p = idxs[s];
        const ap = args.slice(); ap[p] += eps;
        const am = args.slice(); am[p] -= eps;
        const fd = (fn(...ap)[0] - fn(...am)[0]) / (2.0 * eps);
        worstEg = Math.max(worstEg, Math.abs(out[1 + s] - fd));
      }}
    }}
    for (const [hname, ename, hargs, slots, fv] of payload.hvp) {{
      const fh = K[hname], fe = K[ename];
      const hout = fh(...hargs);
      const nBase = hargs.length - ((slots.length === 6 && hout.length === 3) ? 3 : slots.length);
      const ap = hargs.slice(0, nBase), am = hargs.slice(0, nBase);
      for (let s = 0; s < slots.length; s++) {{
        ap[slots[s]] += epsH * fv[s];
        am[slots[s]] -= epsH * fv[s];
      }}
      const gp = fe(...ap), gm = fe(...am);
      for (let k = 0; k < hout.length; k++) {{
        const fd = (gp[1 + k] - gm[1 + k]) / (2.0 * epsH);
        worstHvp = Math.max(worstHvp, Math.abs(hout[k] - fd));
      }}
    }}
    console.log(JSON.stringify({{worstEg, worstHvp}}));
    """
    proc = subprocess.run(
        [node_bin, "--input-type=module", "-e", script],
        input=json.dumps({"eg": eg_cases, "hvp": hvp_cases}),
        text=True,
        capture_output=True,
        check=True,
    )
    res = json.loads(proc.stdout)
    assert res["worstEg"] < 1e-7, f"JS _eg worst FD error {res['worstEg']:.3e}"
    assert res["worstHvp"] < 1e-6, f"JS _hvp worst FD error {res['worstHvp']:.3e}"


@pytest.mark.parametrize(
    "smiles,solvation,sasa",
    [
        ("CC(=O)Oc1ccccc1C(=O)O", False, False),          # Aspirin vacuum
        ("CC(=O)Oc1ccccc1C(=O)O", True, True),            # Aspirin full GBSA
        ("CC(C)Cc1ccc([C@@H](C)C(=O)O)cc1", False, False),# (S)-Ibuprofen
        ("Cn1cnc2c1c(=O)n(C)c(=O)n2C", True, False),      # Caffeine Still GB
        ("Nc1ccc(S(=O)(=O)N)cc1", True, True),            # Sulfanilamide full GBSA
        ("CC#CCN(CC)CC", False, False),                   # Linear sp alkyne + tertiary amine
    ],
)
def test_molecular_forces_hessians_fd_se3_invariance_and_zero_net_force_torque(smiles: str, solvation: bool, sasa: bool) -> None:
    """Full molecular energy, forces, H*v, and 3N x 3N Hessian satisfy FD, symmetry, and SE(3) invariants."""
    rng = np.random.default_rng(1337)
    topo = OM.parse_smiles(smiles, seed=42)
    base = OM.minimize_geometry(topo, include_solvation=solvation, include_sasa=sasa)["coords"]
    X = base + rng.normal(0.0, 0.035, size=base.shape)
    ev = OM.evaluate_energy_forces(topo, X, include_solvation=solvation, include_sasa=sasa)
    forces = ev["forces"]

    # 1. Central finite differences across all 3N Cartesian coordinates (F = -grad_X E(X))
    eps = 1e-6
    fd_forces = np.zeros_like(X)
    for i in range(topo.n_atoms):
        for axis in range(3):
            xp = X.copy()
            xm = X.copy()
            xp[i, axis] += eps
            xm[i, axis] -= eps
            ep = OM.evaluate_energy_forces(topo, xp, include_solvation=solvation, include_sasa=sasa)["total"]
            em = OM.evaluate_energy_forces(topo, xm, include_solvation=solvation, include_sasa=sasa)["total"]
            fd_forces[i, axis] = -(ep - em) / (2.0 * eps)

    max_fd_err = float(np.max(np.abs(forces - fd_forces)))
    assert max_fd_err < 1e-7, f"{smiles} max molecular FD error {max_fd_err:.3e} >= 1e-7"

    # 2. Analytical 3N x 3N Hessian symmetry & directional H*v vs force finite differences (< 1e-6 kcal/(mol*A^2))
    H = OM.evaluate_analytical_hessian(topo, X, include_solvation=solvation, include_sasa=sasa)
    assert H.shape == (3 * topo.n_atoms, 3 * topo.n_atoms)
    raw_asym = float(np.max(np.abs(H - H.T)))
    assert raw_asym < 1e-11, f"{smiles} raw analytical Hessian asymmetry {raw_asym:.3e} >= 1e-11"

    v_dir = rng.normal(0.0, 1.0, size=X.shape)
    v_dir /= float(np.linalg.norm(v_dir))
    hv = OM.evaluate_hessian_vector_product(topo, X, v_dir, include_solvation=solvation, include_sasa=sasa)
    assert float(np.max(np.abs(hv.reshape(-1) - (H @ v_dir.reshape(-1))))) < 1e-11

    eps_h = 1e-6
    gp = OM.evaluate_energy_forces(topo, X + eps_h * v_dir, include_solvation=solvation, include_sasa=sasa)["grad"]
    gm = OM.evaluate_energy_forces(topo, X - eps_h * v_dir, include_solvation=solvation, include_sasa=sasa)["grad"]
    fd_hv = (gp - gm) / (2.0 * eps_h)
    max_hv_err = float(np.max(np.abs(hv - fd_hv)))
    assert max_hv_err < 1e-6, f"{smiles} max H*v FD error {max_hv_err:.3e} >= 1e-6"

    # 3. Rigid 3D translation invariance (< 1e-12 kcal/mol)
    shift = np.array([17.35, -24.80, 9.15], dtype=np.float64)
    ev_trans = OM.evaluate_energy_forces(topo, X + shift[None, :], include_solvation=solvation, include_sasa=sasa)
    assert abs(ev_trans["total"] - ev["total"]) < 1e-12
    assert float(np.max(np.abs(ev_trans["forces"] - forces))) < 1e-11

    # 4. Proper SO(3) 3D rotation invariance (< 1e-11 kcal/mol) and force covariance (F_rot = F @ R^T)
    R = _random_so3(rng)
    X_rot = (X @ R.T) + shift[None, :]
    ev_rot = OM.evaluate_energy_forces(topo, X_rot, include_solvation=solvation, include_sasa=sasa)
    assert abs(ev_rot["total"] - ev["total"]) < 1e-11
    assert float(np.max(np.abs(ev_rot["forces"] - (forces @ R.T)))) < 1e-10

    # 5. Zero net internal force (< 1e-11) and zero net internal torque (< 1e-11)
    net_force = np.sum(forces, axis=0)
    com = np.mean(X, axis=0, keepdims=True)
    net_torque = np.sum(np.cross(X - com, forces), axis=0)
    assert float(np.linalg.norm(net_force)) < 1e-11
    assert float(np.linalg.norm(net_torque)) < 1e-11
