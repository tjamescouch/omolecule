"""Symbolic Selection Calculus (.sel) potential-energy and exact gradient tests.

Verifies:
1. `python3 src/live.py --check` reports 0 drift across `sel/potentials.sel`,
   `viewer/potentials.sel.mjs`, `viewer/potentials.wgsl.mjs`, and `src/_potentials_gen.py`.
2. All 9 `.sel`-lowered energy-and-force kernel bundles agree with central finite
   differences (`eps = 1e-6`, `max error < 1e-7 kcal/(mol*A)`) in both Python float64
   and browser ES modules (`viewer/potentials.sel.mjs` via Node).
3. Molecular `evaluate_energy_forces` (with covalent, torsional, improper, vdW 12-6/14-7,
   buffered Coulomb, and Still Generalized-Born solvation terms) matches central finite
   differences within `< 1e-7 kcal/(mol*A)`.
4. Rigid SE(3) translation (`< 1e-12 kcal/mol`) and proper SO(3) rotation (`< 1e-11 kcal/mol`)
   invariance, plus zero net internal force (`< 1e-11`) and zero net internal torque (`< 1e-11`).
"""
from __future__ import annotations

import json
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


def _kernel_test_cases(rng: np.random.Generator) -> list[tuple[str, list[float], list[int]]]:
    """Generate physical random configurations for all 9 sel2metal kernel bundles."""
    cases: list[tuple[str, list[float], list[int]]] = []

    # 1. bond_eg (both MMFF94 quartic cs=-2.0 and UFF harmonic cs=0.0)
    for cs in (-2.0, 0.0):
        for _ in range(12):
            xi = rng.uniform(-2.0, 2.0, size=3)
            u = rng.normal(size=3)
            u /= np.linalg.norm(u)
            r0 = float(rng.uniform(1.08, 1.56))
            xi_j = xi + u * (r0 + float(rng.uniform(-0.14, 0.14)))
            kb = float(rng.uniform(250.0, 850.0))
            cases.append(("bond_eg", [*xi, *xi_j, kb, r0, cs], [0, 1, 2]))

    # 2. angle_eg (both nonlinear cubic + stretch-bend is_lin=0 and linear sp is_lin=1)
    for is_lin in (0.0, 1.0):
        for _ in range(12):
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
            cases.append((
                "angle_eg",
                [*xi, *xj, *xk, ka, th0, cb, is_lin, kba_ij, kba_kj, r0_ij, r0_kj, 2.51210],
                list(range(9)),
            ))

    # 3. uff_angle_eg (sp3 general Fourier, sp2 n=3, sp linear, octahedral n=4)
    coeff_sets = [
        (0.55, 0.66, 0.28, 0.0, 0.0),
        (1.0, 0.0, 0.0, -1.0, 0.0),
        (1.0, 1.0, 0.0, 0.0, 0.0),
        (1.0, 0.0, 0.0, 0.0, -1.0),
    ]
    for c0, c1, c2, c3, c4 in coeff_sets:
        for _ in range(6):
            xj = rng.uniform(-1.5, 1.5, size=3)
            u = rng.normal(size=3)
            u /= np.linalg.norm(u)
            v = rng.normal(size=3)
            v /= np.linalg.norm(v)
            if abs(float(np.dot(u, v))) > 0.96:
                v[0] += 0.5
                v /= np.linalg.norm(v)
            xi = xj + u * float(rng.uniform(1.05, 1.60))
            xk = xj + v * float(rng.uniform(1.05, 1.60))
            ka = float(rng.uniform(15.0, 110.0))
            cases.append(("uff_angle_eg", [*xi, *xj, *xk, ka, c0, c1, c2, c3, c4], list(range(9))))

    # 4. torsion_eg (4-body Fourier v1, v2, v3, v6)
    for _ in range(20):
        xj = rng.uniform(-1.0, 1.0, size=3)
        xk = xj + np.array([1.48, 0.12, -0.08]) + rng.normal(0.0, 0.08, size=3)
        xi = xj + np.array([-0.55, 1.25, 0.35]) + rng.normal(0.0, 0.15, size=3)
        xl = xk + np.array([0.52, -0.88, 0.96]) + rng.normal(0.0, 0.15, size=3)
        v1, v2, v3, v6 = rng.uniform(-2.5, 4.5, size=4).tolist()
        cases.append(("torsion_eg", [*xi, *xj, *xk, *xl, v1, v2, v3, v6], list(range(12))))

    # 5. oop_eg (4-body Wilson out-of-plane improper inversion)
    for _ in range(20):
        xj = rng.uniform(-1.0, 1.0, size=3)
        xi = xj + np.array([1.36, 0.10, 0.08]) + rng.normal(0.0, 0.08, size=3)
        xk = xj + np.array([-0.68, 1.18, -0.06]) + rng.normal(0.0, 0.08, size=3)
        xl = xj + np.array([-0.66, -1.16, 0.32]) + rng.normal(0.0, 0.08, size=3)
        koop = float(rng.uniform(0.004, 0.05))
        cases.append(("oop_eg", [*xi, *xj, *xk, *xl, koop], list(range(12))))

    # 6. vdw_eg (mode=0 MMFF94 Buffered 14-7 and mode=1 UFF Lennard-Jones 12-6, with & without soft_r)
    for mode in (0.0, 1.0):
        for soft_r in (0.0, 0.35):
            for _ in range(6):
                xi = rng.uniform(-1.5, 1.5, size=3)
                d = rng.normal(size=3)
                d /= np.linalg.norm(d)
                xk = xi + d * float(rng.uniform(2.6, 5.2))
                r_star = float(rng.uniform(3.1, 4.2))
                eps = float(rng.uniform(0.04, 0.28))
                cases.append(("vdw_eg", [*xi, *xk, r_star, eps, mode, soft_r], [0, 1, 2]))

    # 7. ele_eg (buffered Coulomb electrostatics)
    for soft_r in (0.0, 0.25):
        for _ in range(10):
            xi = rng.uniform(-1.5, 1.5, size=3)
            d = rng.normal(size=3)
            d /= np.linalg.norm(d)
            xk = xi + d * float(rng.uniform(2.2, 5.5))
            q_prod = float(rng.uniform(-0.45, 0.45))
            scale_14 = float(rng.choice([0.75, 1.0]))
            diel = float(rng.choice([1.0, 2.0, 4.0]))
            delta = 0.05
            cases.append(("ele_eg", [*xi, *xk, q_prod, scale_14, diel, delta, soft_r], [0, 1, 2]))

    # 8. gb_pair_eg (Still Generalized-Born implicit aqueous solvation)
    for _ in range(16):
        xi = rng.uniform(-1.5, 1.5, size=3)
        d = rng.normal(size=3)
        d /= np.linalg.norm(d)
        xk = xi + d * float(rng.uniform(1.8, 5.5))
        q_prod = float(rng.uniform(-0.45, 0.45))
        ri_born = float(rng.uniform(1.25, 2.05))
        rk_born = float(rng.uniform(1.25, 2.05))
        gb_prefac = -2.0 * 0.5 * (1.0 - 1.0 / 78.5)
        cases.append(("gb_pair_eg", [*xi, *xk, q_prod, ri_born, rk_born, gb_prefac], [0, 1, 2]))

    # 9. trilinear_eg (0.25 A 3D receptor pocket grid interpolation)
    for _ in range(20):
        x0, y0, z0 = rng.uniform(-4.0, 4.0, size=3).tolist()
        h = 0.25
        x = x0 + float(rng.uniform(0.02, 0.23))
        y = y0 + float(rng.uniform(0.02, 0.23))
        z = z0 + float(rng.uniform(0.02, 0.23))
        corners = rng.uniform(-12.0, 18.0, size=8).tolist()
        cases.append(("trilinear_eg", [x, y, z, x0, y0, z0, 1.0 / h, *corners], [0, 1, 2]))

    return cases


def test_live_sel_check_zero_drift() -> None:
    """`python3 src/live.py --check` verifies 0 drift across .sel, JS, WGSL, and Python."""
    proc = subprocess.run(
        [sys.executable, str(HERE / "src" / "live.py"), "--check"],
        cwd=str(HERE),
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"live.py --check failed:\n{proc.stdout}\n{proc.stderr}"
    assert "0 drift" in proc.stdout
    assert len(L.KERNEL_BUNDLES) == 9


def test_all_nine_sel_kernel_bundles_central_finite_differences_python_and_js() -> None:
    """All 9 .sel-lowered kernel bundles match central FD (eps=1e-6) within < 1e-7 kcal/(mol*A)."""
    rng = np.random.default_rng(20261229)
    cases = _kernel_test_cases(rng)
    seen_bundles = {c[0] for c in cases}
    expected_bundles = {b[0] for b in L.KERNEL_BUNDLES}
    assert seen_bundles == expected_bundles

    eps = 1e-6
    worst_err_by_bundle: dict[str, float] = {b: 0.0 for b in expected_bundles}

    for bname, args, coord_indices in cases:
        fn = getattr(P, bname)
        out = fn(*args)
        analytic_grads = [float(v) for v in out[1:]]
        assert len(analytic_grads) == len(coord_indices)

        for g_slot, p_idx in enumerate(coord_indices):
            ap = list(args)
            am = list(args)
            ap[p_idx] += eps
            am[p_idx] -= eps
            e_plus = float(fn(*ap)[0])
            e_minus = float(fn(*am)[0])
            fd_grad = (e_plus - e_minus) / (2.0 * eps)
            err = abs(analytic_grads[g_slot] - fd_grad)
            worst_err_by_bundle[bname] = max(worst_err_by_bundle[bname], err)
            assert err < 1e-7, f"{bname} grad[{g_slot}]={analytic_grads[g_slot]} vs FD={fd_grad} (err={err:.3e})"

    for bname, max_err in worst_err_by_bundle.items():
        assert max_err < 1e-7, f"{bname} worst FD error {max_err:.3e} >= 1e-7"

    # Also hold viewer/potentials.sel.mjs in Node against exact same central finite differences
    node_bin = shutil.which("node")
    assert node_bin is not None, "Node.js is required to verify viewer/potentials.sel.mjs"
    js_url = (HERE / "viewer" / "potentials.sel.mjs").as_uri()
    script = f"""
    import * as K from {json.dumps(js_url)};
    const cases = {json.dumps(cases)};
    const eps = 1e-6;
    let worst = 0.0;
    let worstName = '';
    for (const [bname, args, idxs] of cases) {{
      const fn = K[bname];
      const out = fn(...args);
      for (let s = 0; s < idxs.length; s++) {{
        const p = idxs[s];
        const ap = args.slice(); ap[p] += eps;
        const am = args.slice(); am[p] -= eps;
        const fd = (fn(...ap)[0] - fn(...am)[0]) / (2.0 * eps);
        const err = Math.abs(out[1 + s] - fd);
        if (err > worst) {{ worst = err; worstName = bname; }}
      }}
    }}
    console.log(JSON.stringify({{worst, worstName, count: cases.length}}));
    """
    res = json.loads(subprocess.check_output([node_bin, "--input-type=module", "-e", script], text=True))
    assert res["count"] == len(cases)
    assert res["worst"] < 1e-7, f"JS potentials.sel.mjs FD error {res['worst']} on {res['worstName']}"


@pytest.mark.parametrize(
    "smiles,solvation",
    [
        ("CC(=O)Oc1ccccc1C(=O)O", False),           # Aspirin (aromatic, ester, carboxylic acid)
        ("CC(=O)Oc1ccccc1C(=O)O", True),            # Aspirin + Still GB solvation
        ("CC(C)Cc1ccc([C@@H](C)C(=O)O)cc1", False), # (S)-Ibuprofen
        ("Cn1cnc2c1c(=O)n(C)c(=O)n2C", True),       # Caffeine + Still GB solvation
        ("Nc1ccc(S(=O)(=O)N)cc1", True),            # Sulfanilamide (hypervalent S(VI) + GB)
        ("CC#CCN(CC)CC", False),                    # Linear sp alkyne + tertiary amine
    ],
)
def test_molecular_forces_fd_se3_invariance_and_zero_net_force_torque(smiles: str, solvation: bool) -> None:
    """Full molecular potential satisfies FD < 1e-7, SE(3) invariance, and zero net force & torque."""
    rng = np.random.default_rng(1337)
    topo = OM.parse_smiles(smiles, seed=42)
    base = OM.minimize_geometry(topo, include_solvation=solvation)["coords"]
    # Perturb coordinates away from equilibrium so every stretch, bend, torsion, OOP, vdW, ele, GB force is active
    X = base + rng.normal(0.0, 0.035, size=base.shape)
    ev = OM.evaluate_energy_forces(topo, X, include_solvation=solvation)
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
            ep = OM.evaluate_energy_forces(topo, xp, include_solvation=solvation)["total"]
            em = OM.evaluate_energy_forces(topo, xm, include_solvation=solvation)["total"]
            fd_forces[i, axis] = -(ep - em) / (2.0 * eps)

    max_fd_err = float(np.max(np.abs(forces - fd_forces)))
    assert max_fd_err < 1e-7, f"{smiles} (solv={solvation}) max molecular FD error {max_fd_err:.3e} >= 1e-7"

    # 2. Rigid 3D translation invariance (< 1e-12 kcal/mol)
    shift = np.array([17.35, -24.80, 9.15], dtype=np.float64)
    ev_trans = OM.evaluate_energy_forces(topo, X + shift[None, :], include_solvation=solvation)
    assert abs(ev_trans["total"] - ev["total"]) < 1e-12
    assert float(np.max(np.abs(ev_trans["forces"] - forces))) < 1e-11

    # 3. Proper SO(3) 3D rotation invariance (< 1e-11 kcal/mol) and force covariance (F_rot = F @ R^T)
    R = _random_so3(rng)
    assert abs(float(np.linalg.det(R)) - 1.0) < 1e-14
    X_rot = (X @ R.T) + shift[None, :]
    ev_rot = OM.evaluate_energy_forces(topo, X_rot, include_solvation=solvation)
    assert abs(ev_rot["total"] - ev["total"]) < 1e-11
    f_cov_err = float(np.max(np.abs(ev_rot["forces"] - (forces @ R.T))))
    assert f_cov_err < 1e-10

    # 4. Zero net internal force (< 1e-11) and zero net internal torque (< 1e-11)
    net_force = np.sum(forces, axis=0)
    com = np.mean(X, axis=0, keepdims=True)
    net_torque = np.sum(np.cross(X - com, forces), axis=0)
    assert float(np.linalg.norm(net_force)) < 1e-11, f"Non-zero net force {net_force}"
    assert float(np.linalg.norm(net_torque)) < 1e-11, f"Non-zero net torque {net_torque}"
