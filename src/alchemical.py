"""Soft-core alchemical free-energy perturbation (FEP / BAR / MBAR / TI) & cycle-closure certification.

Every alchemically coupled van der Waals and Coulomb pair energy, 3D Cartesian force, and
exact symbolic coupling derivative dU/dlambda comes directly from `src/_potentials_gen.py`
(`alchem_vdw_eg` and `alchem_ele_eg`) compiled from `sel/potentials.sel` via `sel2metal`.
"""
from __future__ import annotations

import math
from typing import Any

import numpy as np

import _potentials_gen as P
import omolecule as OM


def _logsumexp(a: np.ndarray) -> float:
    m = float(np.max(a))
    if not math.isfinite(m):
        return m
    return m + math.log(float(np.sum(np.exp(a - m))))


def evaluate_alchemical_energy_forces(
    topo: OM.Topology,
    coords: np.ndarray,
    alchemical_atoms: set[int] | list[int],
    *,
    lam_elec: float = 1.0,
    lam_vdw: float = 1.0,
    alpha_sc: float = 0.5,
    beta_sc: float = 0.5,
    pocket_atoms: list[dict[str, Any]] | None = None,
    anchor_coords: np.ndarray | None = None,
    anchor_k: float = 0.0,
    diel: float = 1.0,
    pocket_diel_scale: float = 4.0,
) -> dict[str, Any]:
    """Evaluate soft-core alchemically coupled Hamiltonian U(X; lam_elec, lam_vdw) + forces + symbolic dU/dlam."""
    n = topo.n_atoms
    X = np.asarray(coords, dtype=np.float64).reshape(n, 3)
    alch_set = {int(i) for i in alchemical_atoms}
    c = OM._prepare_arrays(topo)
    grad = np.zeros((n, 3), dtype=np.float64)

    e_bond = e_angle = e_torsion = e_improper = 0.0
    e_vdw = e_ele = e_pocket = 0.0
    du_dlam_vdw = 0.0
    du_dlam_elec = 0.0

    # Covalent scaffold terms remain coupled across lambda so dummy atoms stay physically anchored
    if "bi" in c:
        bi, bj, bp = c["bi"], c["bj"], c["b_par"]
        eb, gbx, gby, gbz = P.bond_eg(X[bi, 0], X[bi, 1], X[bi, 2], X[bj, 0], X[bj, 1], X[bj, 2], bp[:, 0], bp[:, 1], bp[:, 2])
        e_bond = float(np.sum(eb))
        gb = np.stack([gbx, gby, gbz], axis=1)
        np.add.at(grad, bi, gb)
        np.add.at(grad, bj, -gb)

    if "uai" in c:
        ai, aj, ak, ap = c["uai"], c["uaj"], c["uak"], c["ua_par"]
        ao = P.uff_angle_eg(
            X[ai, 0], X[ai, 1], X[ai, 2], X[aj, 0], X[aj, 1], X[aj, 2], X[ak, 0], X[ak, 1], X[ak, 2],
            ap[:, 0], ap[:, 1], ap[:, 2], ap[:, 3], ap[:, 4], ap[:, 5],
        )
        e_angle += float(np.sum(ao[0]))
        np.add.at(grad, ai, np.stack(ao[1:4], axis=1))
        np.add.at(grad, aj, np.stack(ao[4:7], axis=1))
        np.add.at(grad, ak, np.stack(ao[7:10], axis=1))

    if "mai" in c:
        ai, aj, ak, ap = c["mai"], c["maj"], c["mak"], c["ma_par"]
        ao = P.angle_eg(
            X[ai, 0], X[ai, 1], X[ai, 2], X[aj, 0], X[aj, 1], X[aj, 2], X[ak, 0], X[ak, 1], X[ak, 2],
            ap[:, 0], ap[:, 1], ap[:, 2], ap[:, 3], ap[:, 4], ap[:, 5], ap[:, 6], ap[:, 7], ap[:, 8],
        )
        e_angle += float(np.sum(ao[0]))
        np.add.at(grad, ai, np.stack(ao[1:4], axis=1))
        np.add.at(grad, aj, np.stack(ao[4:7], axis=1))
        np.add.at(grad, ak, np.stack(ao[7:10], axis=1))

    if "ti" in c:
        ti, tj, tk, tl, tp = c["ti"], c["tj"], c["tk"], c["tl"], c["t_par"]
        to = P.torsion_eg(
            X[ti, 0], X[ti, 1], X[ti, 2], X[tj, 0], X[tj, 1], X[tj, 2],
            X[tk, 0], X[tk, 1], X[tk, 2], X[tl, 0], X[tl, 1], X[tl, 2],
            tp[:, 0], tp[:, 1], tp[:, 2], tp[:, 3],
        )
        e_torsion = float(np.sum(to[0]))
        np.add.at(grad, ti, np.stack(to[1:4], axis=1))
        np.add.at(grad, tj, np.stack(to[4:7], axis=1))
        np.add.at(grad, tk, np.stack(to[7:10], axis=1))
        np.add.at(grad, tl, np.stack(to[10:13], axis=1))

    if "oi" in c:
        oi, oj, ok, ol, op = c["oi"], c["oj"], c["ok"], c["ol"], c["o_par"]
        oo = P.oop_eg(
            X[oi, 0], X[oi, 1], X[oi, 2], X[oj, 0], X[oj, 1], X[oj, 2],
            X[ok, 0], X[ok, 1], X[ok, 2], X[ol, 0], X[ol, 1], X[ol, 2], op,
        )
        e_improper = float(np.sum(oo[0]))
        np.add.at(grad, oi, np.stack(oo[1:4], axis=1))
        np.add.at(grad, oj, np.stack(oo[4:7], axis=1))
        np.add.at(grad, ok, np.stack(oo[7:10], axis=1))
        np.add.at(grad, ol, np.stack(oo[10:13], axis=1))

    # Intramolecular nonbonded pairs partitioned into core-core vs alchemically coupled
    if "ni" in c:
        ni, nk, npa = c["ni"], c["nk"], c["nb_par"]
        is_alch = np.array([(int(i) in alch_set) or (int(k) in alch_set) for i, k in zip(ni, nk)], dtype=bool)
        core_m = ~is_alch
        if np.any(core_m):
            ci, ck, cpa = ni[core_m], nk[core_m], npa[core_m]
            ev, gvx, gvy, gvz = P.vdw_eg(X[ci, 0], X[ci, 1], X[ci, 2], X[ck, 0], X[ck, 1], X[ck, 2], cpa[:, 0], cpa[:, 1], cpa[:, 2], 0.0)
            e_vdw += float(np.sum(ev))
            gv = np.stack([gvx, gvy, gvz], axis=1)
            np.add.at(grad, ci, gv)
            np.add.at(grad, ck, -gv)

            ee, gex, gey, gez = P.ele_eg(X[ci, 0], X[ci, 1], X[ci, 2], X[ck, 0], X[ck, 1], X[ck, 2], cpa[:, 3], cpa[:, 4], diel, cpa[:, 6], 0.0)
            e_ele += float(np.sum(ee))
            ge = np.stack([gex, gey, gez], axis=1)
            np.add.at(grad, ci, ge)
            np.add.at(grad, ck, -ge)

        if np.any(is_alch):
            ai, ak, apa = ni[is_alch], nk[is_alch], npa[is_alch]
            ev, gvx, gvy, gvz, dl_v = P.alchem_vdw_eg(
                X[ai, 0], X[ai, 1], X[ai, 2], X[ak, 0], X[ak, 1], X[ak, 2],
                apa[:, 0], apa[:, 1], apa[:, 2], lam_vdw, alpha_sc,
            )
            e_vdw += float(np.sum(ev))
            du_dlam_vdw += float(np.sum(dl_v))
            gv = np.stack([gvx, gvy, gvz], axis=1)
            np.add.at(grad, ai, gv)
            np.add.at(grad, ak, -gv)

            ee, gex, gey, gez, dl_e = P.alchem_ele_eg(
                X[ai, 0], X[ai, 1], X[ai, 2], X[ak, 0], X[ak, 1], X[ak, 2],
                apa[:, 3], apa[:, 4], diel, apa[:, 6], lam_elec, beta_sc,
            )
            e_ele += float(np.sum(ee))
            du_dlam_elec += float(np.sum(dl_e))
            ge = np.stack([gex, gey, gez], axis=1)
            np.add.at(grad, ai, ge)
            np.add.at(grad, ak, -ge)

    # Optional receptor pocket intermolecular interactions (via .sel alchem_vdw_eg + alchem_ele_eg + sasa_pair_eg!)
    if pocket_atoms:
        P_xyz = np.array([[a["x"], a["y"], a["z"]] for a in pocket_atoms], dtype=np.float64)
        P_q = np.array([a["charge"] for a in pocket_atoms], dtype=np.float64)
        P_x1 = np.array([a["x1"] for a in pocket_atoms], dtype=np.float64)
        P_d1 = np.array([a["D1"] for a in pocket_atoms], dtype=np.float64)
        P_np = np.array([1.0 if a["element"] == "C" else 0.0 for a in pocket_atoms], dtype=np.float64)
        inv_hyd_s2 = 1.0 / (2.0 * 3.8 * 3.8)

        for i in range(n):
            a_lig = topo.atoms[i]
            ut_lig = OM.UFF_TYPES.get(a_lig["uffType"], OM.UFF_TYPES["C_3"])
            r_star = np.sqrt(ut_lig["x1"] * P_x1)
            eps = np.sqrt(ut_lig["D1"] * P_d1)
            q_prod = a_lig["charge"] * P_q
            is_nonpolar_lig = 1.0 if (a_lig["element"] in ("C", "Cl", "Br", "S") and abs(a_lig["charge"]) < 0.25) else 0.0
            w_hyd = 0.035 * is_nonpolar_lig * P_np

            if i in alch_set:
                ev, gvx, gvy, gvz, dl_v = P.alchem_vdw_eg(
                    X[i, 0], X[i, 1], X[i, 2], P_xyz[:, 0], P_xyz[:, 1], P_xyz[:, 2],
                    r_star, eps, 1.0, lam_vdw, alpha_sc,
                )
                ee, gex, gey, gez, dl_e = P.alchem_ele_eg(
                    X[i, 0], X[i, 1], X[i, 2], P_xyz[:, 0], P_xyz[:, 1], P_xyz[:, 2],
                    q_prod, 1.0, pocket_diel_scale, 0.25, lam_elec, beta_sc,
                )
                eh_raw, ghx_raw, ghy_raw, ghz_raw = P.sasa_pair_eg(
                    X[i, 0], X[i, 1], X[i, 2], P_xyz[:, 0], P_xyz[:, 1], P_xyz[:, 2],
                    w_hyd, inv_hyd_s2,
                )
                e_pocket += float(np.sum(ev + ee + lam_vdw * eh_raw))
                du_dlam_vdw += float(np.sum(dl_v + eh_raw))
                du_dlam_elec += float(np.sum(dl_e))
                grad[i, 0] += float(np.sum(gvx + gex + lam_vdw * ghx_raw))
                grad[i, 1] += float(np.sum(gvy + gey + lam_vdw * ghy_raw))
                grad[i, 2] += float(np.sum(gvz + gez + lam_vdw * ghz_raw))
            else:
                ev, gvx, gvy, gvz = P.vdw_eg(X[i, 0], X[i, 1], X[i, 2], P_xyz[:, 0], P_xyz[:, 1], P_xyz[:, 2], r_star, eps, 1.0, 0.0)
                ee, gex, gey, gez = P.ele_eg(
                    X[i, 0], X[i, 1], X[i, 2], P_xyz[:, 0], P_xyz[:, 1], P_xyz[:, 2],
                    q_prod, 1.0, pocket_diel_scale, 0.25, 0.0,
                )
                eh, ghx, ghy, ghz = P.sasa_pair_eg(
                    X[i, 0], X[i, 1], X[i, 2], P_xyz[:, 0], P_xyz[:, 1], P_xyz[:, 2],
                    w_hyd, inv_hyd_s2,
                )
                e_pocket += float(np.sum(ev + ee + eh))
                grad[i, 0] += float(np.sum(gvx + gex + ghx))
                grad[i, 1] += float(np.sum(gvy + gey + ghy))
                grad[i, 2] += float(np.sum(gvz + gez + ghz))

    e_restraint = 0.0
    if anchor_coords is not None and anchor_k > 0.0:
        X_anc = np.asarray(anchor_coords, dtype=np.float64).reshape(n, 3)
        core_heavy = np.array([i for i, a in enumerate(topo.atoms) if (i not in alch_set) and a["element"] != "H"], dtype=int)
        if len(core_heavy) > 0:
            er, grx, gry, grz = P.bond_eg(
                X[core_heavy, 0], X[core_heavy, 1], X[core_heavy, 2],
                X_anc[core_heavy, 0], X_anc[core_heavy, 1], X_anc[core_heavy, 2],
                anchor_k, 0.0, 0.0,
            )
            e_restraint = float(np.sum(er))
            np.add.at(grad, core_heavy, np.stack([grx, gry, grz], axis=1))

    total = e_bond + e_angle + e_torsion + e_improper + e_vdw + e_ele + e_pocket + e_restraint
    return {
        "total": total,
        "bond": e_bond,
        "angle": e_angle,
        "torsion": e_torsion,
        "improper": e_improper,
        "vdw": e_vdw,
        "electrostatic": e_ele,
        "pocket": e_pocket,
        "du_dlam_elec": du_dlam_elec,
        "du_dlam_vdw": du_dlam_vdw,
        "forces": -grad,
        "grad": grad,
    }


def default_alchemical_schedule(n_elec_windows: int = 5, n_vdw_windows: int = 6) -> list[tuple[float, float]]:
    """Staged decoupling schedule from (lam_elec=1, lam_vdw=1) -> (0, 1) -> (0, 0) avoiding charge-clash singularities."""
    elec_grid = np.linspace(1.0, 0.0, max(2, n_elec_windows))
    vdw_grid = np.linspace(1.0, 0.0, max(2, n_vdw_windows))
    sched: list[tuple[float, float]] = [(float(le), 1.0) for le in elec_grid]
    for lv in vdw_grid[1:]:
        sched.append((0.0, float(lv)))
    return sched


def estimate_bar_free_energy(
    du_forward_kcal: np.ndarray,
    du_reverse_kcal: np.ndarray,
    *,
    temp_k: float = 298.15,
) -> dict[str, float]:
    """Bennett Acceptance Ratio (Bennett 1976) two-state free-energy difference dG(0 -> 1) and asymptotic sigma."""
    kbt = OM.KB_KCAL * temp_k
    wf = np.asarray(du_forward_kcal, dtype=np.float64).reshape(-1) / kbt   # beta * (U_1(x_0) - U_0(x_0))
    wr = np.asarray(du_reverse_kcal, dtype=np.float64).reshape(-1) / kbt   # beta * (U_0(x_1) - U_1(x_1))
    n0, n1 = len(wf), len(wr)
    if n0 == 0 or n1 == 0:
        raise ValueError("BAR requires non-empty forward and reverse work arrays.")
    m_ratio = math.log(n0 / n1)

    # Initial Zwanzig exponential average bracket
    df_fwd = -_logsumexp(-wf) + math.log(n0)
    df_rev = _logsumexp(-wr) - math.log(n1)
    c_cur = 0.5 * (df_fwd + df_rev) + m_ratio

    # Self-consistent damped fixed-point / bisection on Bennett's Fermi equation:
    # sum_{x_0} 1/(1 + exp(wf - C)) = sum_{x_1} 1/(1 + exp(wr + C)) where df = C - ln(n0/n1)
    def residual(c_val: float) -> float:
        lhs = _logsumexp(-np.logaddexp(0.0, wf - c_val))
        rhs = _logsumexp(-np.logaddexp(0.0, wr + c_val))
        return lhs - rhs

    lo = min(df_fwd, df_rev) + m_ratio - 50.0
    hi = max(df_fwd, df_rev) + m_ratio + 50.0
    while residual(lo) > 0.0:
        lo -= 50.0
    while residual(hi) < 0.0:
        hi += 50.0
    for _ in range(90):
        mid = 0.5 * (lo + hi)
        if residual(mid) < 0.0:
            lo = mid
        else:
            hi = mid
        if abs(hi - lo) < 1e-13:
            break
    c_star = 0.5 * (lo + hi)
    df_reduced = c_star - m_ratio

    # Asymptotic Bennett variance estimate
    f0 = 1.0 / (1.0 + np.exp(np.clip(wf - c_star, -500.0, 500.0)))
    f1 = 1.0 / (1.0 + np.exp(np.clip(wr + c_star, -500.0, 500.0)))
    denom_overlap = float(np.mean(f0)) * n0
    if denom_overlap > 1e-12:
        var_bar = (float(np.mean(f0 * f0)) * n0 + float(np.mean(f1 * f1)) * n1) / (denom_overlap ** 2) - (1.0 / n0 + 1.0 / n1)
        sigma_reduced = math.sqrt(max(0.0, var_bar))
    else:
        sigma_reduced = float(np.std(wf) / math.sqrt(n0))

    return {
        "dg_kcal_mol": float(df_reduced * kbt),
        "sigma_kcal_mol": float(sigma_reduced * kbt),
        "dg_zwanzig_fwd_kcal_mol": float(df_fwd * kbt),
        "dg_zwanzig_rev_kcal_mol": float(df_rev * kbt),
    }


def estimate_mbar_free_energy(
    u_kn: np.ndarray,
    n_k: np.ndarray,
    *,
    temp_k: float = 298.15,
    max_iter: int = 500,
    tol: float = 1e-11,
) -> dict[str, Any]:
    """Self-consistent Multistate Bennett Acceptance Ratio (Shirts & Chodera 2008) over K windows."""
    kbt = OM.KB_KCAL * temp_k
    U = np.asarray(u_kn, dtype=np.float64)
    nk = np.asarray(n_k, dtype=np.int64).reshape(-1)
    K = len(nk)
    if U.shape != (K, int(np.sum(nk))):
        raise ValueError(f"Expected u_kn shape ({K}, {int(np.sum(nk))}), got {U.shape}")
    active = nk > 0
    log_nk = np.where(active, np.log(np.maximum(1, nk)), -np.inf)

    f = np.zeros(K, dtype=np.float64)
    for it in range(max_iter):
        # log_denom[n] = log sum_m N_m exp(f_m - U_{m, n})
        terms = (log_nk + f)[:, None] - U  # shape (K, N_tot)
        m_col = np.max(terms, axis=0)
        log_denom = m_col + np.log(np.sum(np.exp(terms - m_col[None, :]), axis=0))

        f_new = np.zeros(K, dtype=np.float64)
        for i in range(K):
            row = -U[i, :] - log_denom
            f_new[i] = -_logsumexp(row)
        f_new -= f_new[0]
        diff = float(np.max(np.abs(f_new - f)))
        f = 0.75 * f_new + 0.25 * f if it > 25 else f_new
        f -= f[0]
        if diff < tol:
            break

    # Weight matrix W_{n, i} = exp(f_i - U_{i, n} - log_denom_n) for asymptotic covariance
    terms = (log_nk + f)[:, None] - U
    m_col = np.max(terms, axis=0)
    log_denom = m_col + np.log(np.sum(np.exp(terms - m_col[None, :]), axis=0))
    W = np.exp(f[:, None] - U - log_denom[None, :]).T  # shape (N_tot, K)
    # Generalized inverse asymptotic covariance Theta = (W^T W)^+ => Var(f_i - f_j)
    N_diag = np.diag(nk.astype(np.float64))
    wt_w = W.T @ W
    theta = np.linalg.pinv(np.eye(K) - wt_w @ N_diag, rcond=1e-10) @ wt_w
    var_end = max(0.0, float(theta[0, 0] + theta[-1, -1] - 2.0 * theta[0, -1]))

    return {
        "window_free_energies_kcal_mol": f * kbt,
        "dg_kcal_mol": float((f[-1] - f[0]) * kbt),
        "sigma_kcal_mol": float(math.sqrt(var_end) * kbt),
    }


def run_alchemical_fep(
    topo: OM.Topology,
    alchemical_atoms: set[int] | list[int],
    *,
    coords: np.ndarray | None = None,
    pocket_atoms: list[dict[str, Any]] | None = None,
    anchor_coords: np.ndarray | None = None,
    anchor_k: float = 0.0,
    schedule: list[tuple[float, float]] | None = None,
    steps_per_window: int = 240,
    equil_steps: int = 80,
    sample_every: int = 4,
    dt_fs: float = 0.5,
    temp_k: float = 298.15,
    friction_ps: float = 2.0,
    alpha_sc: float = 0.5,
    beta_sc: float = 0.5,
    seed: int = 42,
) -> dict[str, Any]:
    """Sample lambda windows via BAOAB Langevin dynamics and estimate decoupling dG via MBAR, BAR, and TI."""
    sched = schedule if schedule is not None else default_alchemical_schedule()
    K = len(sched)
    n = topo.n_atoms
    masses = np.array([a["mass"] for a in topo.atoms], dtype=np.float64)[:, None]
    kbt = OM.KB_KCAL * temp_k
    sigma_v = np.sqrt(kbt * OM.ACCEL_CONV / masses)
    gamma_fs = friction_ps * 1e-3
    c1 = math.exp(-gamma_fs * dt_fs)
    c2 = math.sqrt(max(0.0, 1.0 - c1 * c1))
    rng = np.random.default_rng(seed)

    X_cur = np.array(topo.coords if coords is None else coords, dtype=np.float64).reshape(n, 3)
    window_samples: list[list[np.ndarray]] = []
    ti_means_elec: list[float] = []
    ti_means_vdw: list[float] = []

    for w_idx, (le, lv) in enumerate(sched):
        V = rng.normal(0.0, 1.0, size=(n, 3)) * sigma_v
        if n > 1:
            V -= np.sum(masses * V, axis=0, keepdims=True) / np.sum(masses)
        ev = evaluate_alchemical_energy_forces(
            topo, X_cur, alchemical_atoms, lam_elec=le, lam_vdw=lv,
            alpha_sc=alpha_sc, beta_sc=beta_sc, pocket_atoms=pocket_atoms, anchor_coords=anchor_coords, anchor_k=anchor_k,
        )
        A = ev["forces"] * (OM.ACCEL_CONV / masses)
        snaps: list[np.ndarray] = []
        dl_e_acc: list[float] = []
        dl_v_acc: list[float] = []

        for step in range(1, equil_steps + steps_per_window + 1):
            V = V + 0.5 * dt_fs * A
            X_cur = X_cur + 0.5 * dt_fs * V
            V = c1 * V + c2 * sigma_v * rng.normal(0.0, 1.0, size=(n, 3))
            X_cur = X_cur + 0.5 * dt_fs * V
            ev = evaluate_alchemical_energy_forces(
                topo, X_cur, alchemical_atoms, lam_elec=le, lam_vdw=lv,
                alpha_sc=alpha_sc, beta_sc=beta_sc, pocket_atoms=pocket_atoms, anchor_coords=anchor_coords, anchor_k=anchor_k,
            )
            A = ev["forces"] * (OM.ACCEL_CONV / masses)
            V = V + 0.5 * dt_fs * A

            if step > equil_steps and (step - equil_steps) % sample_every == 0:
                snaps.append(X_cur.copy())
                dl_e_acc.append(ev["du_dlam_elec"])
                dl_v_acc.append(ev["du_dlam_vdw"])

        window_samples.append(snaps)
        ti_means_elec.append(float(np.mean(dl_e_acc)))
        ti_means_vdw.append(float(np.mean(dl_v_acc)))

    n_k = np.array([len(s) for s in window_samples], dtype=np.int64)
    all_frames = [fr for snaps in window_samples for fr in snaps]
    n_tot = len(all_frames)
    u_kn = np.zeros((K, n_tot), dtype=np.float64)
    for k_idx, (le, lv) in enumerate(sched):
        for col, fr in enumerate(all_frames):
            ev_k = evaluate_alchemical_energy_forces(
                topo, fr, alchemical_atoms, lam_elec=le, lam_vdw=lv,
                alpha_sc=alpha_sc, beta_sc=beta_sc, pocket_atoms=pocket_atoms, anchor_coords=anchor_coords, anchor_k=anchor_k,
            )
            u_kn[k_idx, col] = ev_k["total"] / kbt

    mbar = estimate_mbar_free_energy(u_kn, n_k, temp_k=temp_k)

    # Sum pairwise adjacent-window BAR and trapezoidal TI along the schedule path
    dg_bar_total = 0.0
    var_bar_total = 0.0
    dg_ti_total = 0.0
    offsets = np.cumsum([0, *n_k.tolist()])
    for k_idx in range(K - 1):
        s0, e0 = int(offsets[k_idx]), int(offsets[k_idx + 1])
        s1, e1 = int(offsets[k_idx + 1]), int(offsets[k_idx + 2])
        du_fwd = (u_kn[k_idx + 1, s0:e0] - u_kn[k_idx, s0:e0]) * kbt
        du_rev = (u_kn[k_idx, s1:e1] - u_kn[k_idx + 1, s1:e1]) * kbt
        bar_step = estimate_bar_free_energy(du_fwd, du_rev, temp_k=temp_k)
        dg_bar_total += bar_step["dg_kcal_mol"]
        var_bar_total += bar_step["sigma_kcal_mol"] ** 2

        dle = sched[k_idx + 1][0] - sched[k_idx][0]
        dlv = sched[k_idx + 1][1] - sched[k_idx][1]
        dg_ti_total += 0.5 * (ti_means_elec[k_idx] + ti_means_elec[k_idx + 1]) * dle
        dg_ti_total += 0.5 * (ti_means_vdw[k_idx] + ti_means_vdw[k_idx + 1]) * dlv

    return {
        "schedule": sched,
        "dg_decouple_mbar_kcal_mol": mbar["dg_kcal_mol"],
        "sigma_mbar_kcal_mol": mbar["sigma_kcal_mol"],
        "dg_decouple_bar_kcal_mol": dg_bar_total,
        "sigma_bar_kcal_mol": math.sqrt(var_bar_total),
        "dg_decouple_ti_kcal_mol": dg_ti_total,
        "window_free_energies_kcal_mol": mbar["window_free_energies_kcal_mol"],
    }


def compute_relative_binding_ddg(
    ligand_a: tuple[OM.Topology, set[int] | list[int], np.ndarray],
    ligand_b: tuple[OM.Topology, set[int] | list[int], np.ndarray],
    pocket_atoms: list[dict[str, Any]],
    *,
    schedule: list[tuple[float, float]] | None = None,
    steps_per_window: int = 200,
    equil_steps: int = 60,
    temp_k: float = 298.15,
    seed: int = 42,
) -> dict[str, Any]:
    """Double-decoupling thermodynamic cycle relative binding free energy ddG_bind(A -> B)."""
    topo_a, alch_a, x_a = ligand_a
    topo_b, alch_b, x_b = ligand_b

    comp_a = run_alchemical_fep(
        topo_a, alch_a, coords=x_a, pocket_atoms=pocket_atoms, anchor_coords=x_a, anchor_k=4.0,
        schedule=schedule, steps_per_window=steps_per_window, equil_steps=equil_steps, temp_k=temp_k, seed=seed,
    )
    solv_a = run_alchemical_fep(
        topo_a, alch_a, coords=x_a, pocket_atoms=None,
        schedule=schedule, steps_per_window=steps_per_window, equil_steps=equil_steps, temp_k=temp_k, seed=seed + 1,
    )
    comp_b = run_alchemical_fep(
        topo_b, alch_b, coords=x_b, pocket_atoms=pocket_atoms, anchor_coords=x_b, anchor_k=4.0,
        schedule=schedule, steps_per_window=steps_per_window, equil_steps=equil_steps, temp_k=temp_k, seed=seed + 2,
    )
    solv_b = run_alchemical_fep(
        topo_b, alch_b, coords=x_b, pocket_atoms=None,
        schedule=schedule, steps_per_window=steps_per_window, equil_steps=equil_steps, temp_k=temp_k, seed=seed + 3,
    )

    # Decoupling A -> core gives dG_dec(A); coupling core -> B gives -dG_dec(B)
    dg_complex = comp_a["dg_decouple_mbar_kcal_mol"] - comp_b["dg_decouple_mbar_kcal_mol"]
    dg_solvent = solv_a["dg_decouple_mbar_kcal_mol"] - solv_b["dg_decouple_mbar_kcal_mol"]
    ddg_bind = dg_complex - dg_solvent
    sigma = math.sqrt(
        comp_a["sigma_mbar_kcal_mol"] ** 2
        + solv_a["sigma_mbar_kcal_mol"] ** 2
        + comp_b["sigma_mbar_kcal_mol"] ** 2
        + solv_b["sigma_mbar_kcal_mol"] ** 2
    )
    return {
        "ddg_bind_kcal_mol": ddg_bind,
        "sigma_kcal_mol": sigma,
        "dg_complex_kcal_mol": dg_complex,
        "dg_solvent_kcal_mol": dg_solvent,
    }


def audit_thermodynamic_cycle(
    edges: list[dict[str, Any]],
    *,
    cycle_nodes: list[str],
    hysteresis_bound: float = 0.4,
    flag_threshold: float = 0.5,
) -> dict[str, Any]:
    """Certify closed alchemical perturbation cycles (e.g. A -> B -> C -> A) per owl/components/pocket-scoring.md.

    Reports raw cycle-closure hysteresis BEFORE variance-weighted least-squares cycle projection and
    explicitly flags any cycle whose raw hysteresis or combined uncertainty reaches >= 0.5 kcal/mol.
    """
    if len(cycle_nodes) < 3:
        raise ValueError("A closed thermodynamic cycle requires at least 3 distinct states.")

    edge_lookup: dict[tuple[str, str], tuple[float, float]] = {}
    all_nodes: list[str] = []
    for e in edges:
        u, v = str(e["source"]), str(e["target"])
        ddg = float(e["ddg_kcal_mol"])
        sig = max(1e-4, float(e.get("sigma_kcal_mol", 0.1)))
        edge_lookup[(u, v)] = (ddg, sig)
        edge_lookup[(v, u)] = (-ddg, sig)
        if u not in all_nodes:
            all_nodes.append(u)
        if v not in all_nodes:
            all_nodes.append(v)

    raw_hysteresis = 0.0
    cycle_var = 0.0
    cycle_legs: list[dict[str, Any]] = []
    for idx in range(len(cycle_nodes)):
        u = cycle_nodes[idx]
        v = cycle_nodes[(idx + 1) % len(cycle_nodes)]
        if (u, v) not in edge_lookup:
            raise ValueError(f"Missing perturbation edge ({u} -> {v}) in closed cycle {cycle_nodes}.")
        ddg, sig = edge_lookup[(u, v)]
        raw_hysteresis += ddg
        cycle_var += sig * sig
        cycle_legs.append({"source": u, "target": v, "raw_ddg_kcal_mol": ddg, "sigma_kcal_mol": sig})

    cycle_sigma = math.sqrt(cycle_var)
    flagged = (abs(raw_hysteresis) >= flag_threshold) or (cycle_sigma >= flag_threshold)
    certified = (abs(raw_hysteresis) < hysteresis_bound) and (not flagged)

    # Variance-weighted incidence-matrix least-squares projection onto exact cycle-consistent node potentials G_i
    node_idx = {name: i for i, name in enumerate(all_nodes)}
    m_edges = len(edges)
    n_states = len(all_nodes)
    A_mat = np.zeros((m_edges + 1, n_states), dtype=np.float64)
    b_vec = np.zeros(m_edges + 1, dtype=np.float64)
    for row, e in enumerate(edges):
        u, v = str(e["source"]), str(e["target"])
        ddg = float(e["ddg_kcal_mol"])
        w = 1.0 / max(1e-4, float(e.get("sigma_kcal_mol", 0.1)))
        A_mat[row, node_idx[v]] = w
        A_mat[row, node_idx[u]] = -w
        b_vec[row] = w * ddg
    A_mat[m_edges, 0] = 1e6  # gauge anchor G_0 = 0.0 kcal/mol
    g_proj, _, _, _ = np.linalg.lstsq(A_mat, b_vec, rcond=None)
    g_proj -= g_proj[0]

    projected_nodes = {name: float(g_proj[i]) for i, name in enumerate(all_nodes)}
    projected_edges = [
        {
            "source": str(e["source"]),
            "target": str(e["target"]),
            "raw_ddg_kcal_mol": float(e["ddg_kcal_mol"]),
            "projected_ddg_kcal_mol": float(g_proj[node_idx[str(e["target"])]] - g_proj[node_idx[str(e["source"])]]),
            "sigma_kcal_mol": float(e.get("sigma_kcal_mol", 0.1)),
        }
        for e in edges
    ]

    return {
        "cycle_nodes": cycle_nodes,
        "raw_hysteresis_kcal_mol": raw_hysteresis,
        "abs_hysteresis_kcal_mol": abs(raw_hysteresis),
        "cycle_sigma_kcal_mol": cycle_sigma,
        "certified": certified,
        "flagged_unconverged": flagged,
        "cycle_legs": cycle_legs,
        "projected_node_dg_kcal_mol": projected_nodes,
        "projected_edges": projected_edges,
    }
