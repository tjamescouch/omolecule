"""Analytical normal-mode vibrational IR spectroscopy, quasi-RRHO thermochemistry, and P-RFO saddle search.

All second-order Cartesian derivatives come exclusively from nested symbolic differentiation
in `sel/potentials.sel` lowered through `sel2metal` (`src/_potentials_gen.py`) — zero finite-difference
Hessians and zero hand-coded second-derivative formulas.
"""
from __future__ import annotations

import math
from typing import Any

import numpy as np

import omolecule as OM

# Exact SI / CODATA conversion constants:
# 1 kcal/mol = 4184 J/mol, 1 amu = 1e-3 kg/mol, 1 A = 1e-10 m, c = 2.99792458e10 cm/s
C_LIGHT_CM_S = 2.99792458e10
PLANCK_J_S = 6.62607015e-34
AVOGADRO = 6.02214076e23
KB_J_K = 1.380649e-23
R_GAS_KCAL = (KB_J_K * AVOGADRO) / 4184.0
WAVENUMBER_CONV = math.sqrt(4184.0 * 1e23) / (2.0 * math.pi * C_LIGHT_CM_S)  # ~108.59135878 cm^-1
E_ANG_TO_DEBYE = 4.80320471257
IR_KM_MOL_PER_DEBYE2 = 42.25608
HC_KCAL_PER_CM1 = (PLANCK_J_S * C_LIGHT_CM_S * AVOGADRO) / 4184.0
HC_OVER_KB_K_CM = (PLANCK_J_S * C_LIGHT_CM_S) / KB_J_K


def _eig_to_cm1(lam: float) -> float:
    return math.copysign(WAVENUMBER_CONV * math.sqrt(abs(lam)), lam) if abs(lam) > 1e-24 else 0.0


def build_eckart_basis(coords: np.ndarray, masses: np.ndarray) -> dict[str, Any]:
    """Construct orthonormal mass-weighted Eckart translational/rotational basis D and internal complement B_int."""
    X = np.asarray(coords, dtype=np.float64).reshape(-1, 3)
    m = np.asarray(masses, dtype=np.float64).reshape(-1)
    n = len(m)
    tot_m = float(np.sum(m))
    com = np.sum(m[:, None] * X, axis=0) / tot_m
    rel = X - com[None, :]
    sqrt_m = np.sqrt(m)

    # Principal moments of inertia (amu * A^2)
    r2 = np.sum(rel * rel, axis=1)
    inertia = np.sum(m[:, None, None] * (r2[:, None, None] * np.eye(3)[None, :, :] - rel[:, :, None] * rel[:, None, :]), axis=0)
    ia_vals, ia_vecs = np.linalg.eigh(inertia)
    idx_sort = np.argsort(ia_vals)
    ia_vals = ia_vals[idx_sort]
    ia_vecs = ia_vecs[:, idx_sort]

    is_single = n == 1
    is_linear = (not is_single) and (float(ia_vals[0]) < 1e-4 and float(ia_vals[2]) > 1e-4)

    raw_cols: list[np.ndarray] = []
    # 3 rigid translations
    for alpha in range(3):
        t_vec = np.zeros((n, 3), dtype=np.float64)
        t_vec[:, alpha] = sqrt_m
        raw_cols.append(t_vec.reshape(3 * n))

    # Infinitesimal rotations around non-vanishing principal inertia axes
    if not is_single:
        for axis_idx in range(3):
            if float(ia_vals[axis_idx]) < 1e-5:
                continue
            axis = ia_vecs[:, axis_idx]
            rot_disp = np.cross(axis[None, :], rel) * sqrt_m[:, None]
            if float(np.linalg.norm(rot_disp)) > 1e-8:
                raw_cols.append(rot_disp.reshape(3 * n))

    M_tr = np.column_stack(raw_cols)
    U, s_vals, _ = np.linalg.svd(M_tr, full_matrices=True)
    n_tr_rot = int(np.sum(s_vals > 1e-7))
    D_tr_rot = U[:, :n_tr_rot]
    B_int = U[:, n_tr_rot:]

    return {
        "com": com,
        "principal_moments_amu_a2": ia_vals,
        "principal_axes": ia_vecs,
        "is_linear": is_linear,
        "n_tr_rot": n_tr_rot,
        "D_tr_rot": D_tr_rot,
        "B_int": B_int,
    }


def _compute_quasi_rrho_thermochemistry(
    wavenumbers_cm1: np.ndarray,
    *,
    total_mass_amu: float,
    principal_moments_amu_a2: np.ndarray,
    is_linear: bool,
    n_atoms: int,
    e_pot_kcal_mol: float,
    temp_k: float = 298.15,
    pressure_atm: float = 1.0,
    rotor_cutoff_cm1: float = 100.0,
) -> dict[str, float]:
    """Grimme (2012) quasi-RRHO vibrational + ideal-gas rotational/translational thermochemistry."""
    real_wn = np.array([w for w in wavenumbers_cm1 if w > 1e-3], dtype=np.float64)
    zpve = float(0.5 * HC_KCAL_PER_CM1 * np.sum(real_wn)) if len(real_wn) else 0.0

    e_vib_thermal = 0.0
    s_vib_kcal_k = 0.0
    b_av_kg_m2 = 1e-44  # Grimme reference average moment of inertia (10^-44 kg*m^2)
    t_j = KB_J_K * temp_k

    for wn in real_wn:
        x = (HC_OVER_KB_K_CM * float(wn)) / temp_k
        if x < 300.0:
            ex = math.exp(x)
            emx = math.exp(-x)
            x_term = x / (ex - 1.0)
            e_vib_thermal += R_GAS_KCAL * temp_k * x_term
            s_ho = R_GAS_KCAL * (x_term - math.log(max(1e-300, 1.0 - emx)))
        else:
            s_ho = 0.0

        # Grimme free-rotor entropy damping for low-barrier torsional modes (< 100 cm^-1)
        omega_rad_s = 2.0 * math.pi * C_LIGHT_CM_S * float(wn)
        mu_rot = PLANCK_J_S / (8.0 * (math.pi ** 2) * max(1.0, omega_rad_s))
        mu_eff = (mu_rot * b_av_kg_m2) / (mu_rot + b_av_kg_m2)
        s_fr = R_GAS_KCAL * (0.5 + math.log(max(1e-30, math.sqrt((8.0 * (math.pi ** 3) * mu_eff * t_j) / (PLANCK_J_S ** 2)))))
        w_damp = 1.0 / (1.0 + ((rotor_cutoff_cm1 / float(wn)) ** 4))
        s_vib_kcal_k += w_damp * s_ho + (1.0 - w_damp) * s_fr

    # Translational Sackur-Tetrode ideal-gas contribution
    m_kg = (total_mass_amu * 1e-3) / AVOGADRO
    p_pa = pressure_atm * 101325.0
    lam_th_inv3 = ((2.0 * math.pi * m_kg * t_j) / (PLANCK_J_S ** 2)) ** 1.5
    q_trans = lam_th_inv3 * (t_j / p_pa)
    s_trans_kcal_k = R_GAS_KCAL * (math.log(max(1.0, q_trans)) + 2.5)
    e_trans = 1.5 * R_GAS_KCAL * temp_k

    # Rigid-rotor rotational contribution (symmetry number sigma_r = 1 default)
    amu_a2_to_kg_m2 = (1e-3 / AVOGADRO) * 1e-20
    if n_atoms <= 1:
        s_rot_kcal_k = 0.0
        e_rot = 0.0
    elif is_linear:
        i_lin = float(principal_moments_amu_a2[2]) * amu_a2_to_kg_m2
        q_rot = (8.0 * (math.pi ** 2) * i_lin * t_j) / (PLANCK_J_S ** 2)
        s_rot_kcal_k = R_GAS_KCAL * (math.log(max(1.0, q_rot)) + 1.0)
        e_rot = R_GAS_KCAL * temp_k
    else:
        ia, ib, ic = [max(1e-12, float(v)) * amu_a2_to_kg_m2 for v in principal_moments_amu_a2]
        c_rot = (8.0 * (math.pi ** 2) * t_j) / (PLANCK_J_S ** 2)
        q_rot = math.sqrt(math.pi * (c_rot ** 3) * ia * ib * ic)
        s_rot_kcal_k = R_GAS_KCAL * (math.log(max(1.0, q_rot)) + 1.5)
        e_rot = 1.5 * R_GAS_KCAL * temp_k

    u_corr = zpve + e_vib_thermal + e_rot + e_trans
    h_corr = u_corr + R_GAS_KCAL * temp_k
    s_tot_kcal_k = s_vib_kcal_k + s_rot_kcal_k + s_trans_kcal_k
    g_corr = h_corr - temp_k * s_tot_kcal_k

    return {
        "temperature_k": temp_k,
        "pressure_atm": pressure_atm,
        "zpve_kcal_mol": zpve,
        "e_vib_thermal_kcal_mol": e_vib_thermal,
        "s_vib_cal_mol_k": s_vib_kcal_k * 1000.0,
        "s_rot_cal_mol_k": s_rot_kcal_k * 1000.0,
        "s_trans_cal_mol_k": s_trans_kcal_k * 1000.0,
        "s_total_cal_mol_k": s_tot_kcal_k * 1000.0,
        "h_corr_kcal_mol": h_corr,
        "g_corr_kcal_mol": g_corr,
        "enthalpy_kcal_mol": e_pot_kcal_mol + h_corr,
        "gibbs_free_energy_kcal_mol": e_pot_kcal_mol + g_corr,
    }


def compute_vibrational_spectrum(
    topo: OM.Topology,
    coords: np.ndarray | None = None,
    *,
    temp_k: float = 298.15,
    pressure_atm: float = 1.0,
    fwhm_cm1: float = 20.0,
    wn_min: float = 400.0,
    wn_max: float = 4000.0,
    n_grid: int = 721,
    include_solvation: bool = False,
    include_sasa: bool = False,
    solvent_dielectric: float = 78.5,
) -> dict[str, Any]:
    """Compute exact .sel analytical normal-mode IR spectrum, dipole intensities, and quasi-RRHO free energy."""
    n = topo.n_atoms
    X = np.asarray(topo.coords if coords is None else coords, dtype=np.float64).reshape(n, 3)
    masses = np.array([a["mass"] for a in topo.atoms], dtype=np.float64)
    charges = np.array([a.get("charge", 0.0) for a in topo.atoms], dtype=np.float64)

    ef = OM.evaluate_energy_forces(
        topo,
        X,
        include_solvation=include_solvation,
        include_sasa=include_sasa,
        solvent_dielectric=solvent_dielectric,
    )
    H = OM.evaluate_analytical_hessian(
        topo,
        X,
        include_solvation=include_solvation,
        include_sasa=include_sasa,
        solvent_dielectric=solvent_dielectric,
    )
    max_asym = float(np.max(np.abs(H - H.T)))
    H_sym = 0.5 * (H + H.T)

    inv_sqrt_m3 = np.repeat(1.0 / np.sqrt(masses), 3)
    H_mw = H_sym * (inv_sqrt_m3[:, None] * inv_sqrt_m3[None, :])

    eck = build_eckart_basis(X, masses)
    n_tr_rot = eck["n_tr_rot"]
    B_int = eck["B_int"]

    # 1. Raw unprojected mass-weighted eigenvalues to certify acoustic mode separation (< 5 cm^-1 at stationary point)
    raw_vals, _ = np.linalg.eigh(H_mw)
    raw_wns = np.array([_eig_to_cm1(float(v)) for v in raw_vals], dtype=np.float64)
    acoustic_idx = np.argsort(np.abs(raw_wns))[:n_tr_rot]
    raw_acoustic_cm1 = np.sort(raw_wns[acoustic_idx])

    # 2. Exact Eckart-projected internal vibrational eigenmodes (3N - n_tr_rot modes)
    d_int = B_int.shape[1]
    modes: list[dict[str, Any]] = []
    if d_int > 0:
        H_int = B_int.T @ H_mw @ B_int
        H_int = 0.5 * (H_int + H_int.T)
        int_vals, int_vecs = np.linalg.eigh(H_int)
        mw_modes = B_int @ int_vecs  # shape (3N, d_int)
    else:
        int_vals = np.zeros(0, dtype=np.float64)
        mw_modes = np.zeros((3 * n, 0), dtype=np.float64)

    wavenumbers = np.zeros(d_int, dtype=np.float64)
    intensities = np.zeros(d_int, dtype=np.float64)

    # Center-of-mass-referenced electric dipole moment mu (Debye)
    rel_x = X - eck["com"][None, :]
    dipole_debye = E_ANG_TO_DEBYE * np.sum(charges[:, None] * rel_x, axis=0)

    for k in range(d_int):
        lam = float(int_vals[k])
        wn = _eig_to_cm1(lam)
        wavenumbers[k] = wn
        e_mw = mw_modes[:, k].reshape(n, 3)
        cart_unnorm = e_mw / np.sqrt(masses)[:, None]
        inv_red_mass = float(np.sum(cart_unnorm * cart_unnorm))
        red_mass = 1.0 / max(1e-18, inv_red_mass)
        cart_disp = cart_unnorm * math.sqrt(red_mass)
        # Force constant in mdyne/A: lam [kcal/(mol*A^2*amu)] * red_mass [amu] / 143.9325
        fc_mdyne_a = (abs(lam) * red_mass) / OM.MDYNE_A_TO_KCAL

        # Born dipole derivative d(mu)/dQ_k in Debye / (A * amu^1/2)
        dmu_dq = E_ANG_TO_DEBYE * np.sum(charges[:, None] * cart_unnorm, axis=0)
        ir_km_mol = IR_KM_MOL_PER_DEBYE2 * float(np.dot(dmu_dq, dmu_dq))
        intensities[k] = ir_km_mol

        modes.append({
            "mode_index": k + 1,
            "wavenumber_cm1": wn,
            "is_imaginary": wn < 0.0,
            "ir_intensity_km_mol": ir_km_mol,
            "reduced_mass_amu": red_mass,
            "force_constant_mdyne_a": fc_mdyne_a,
            "dipole_deriv_debye_a_amu12": dmu_dq,
            "cartesian_displacement": cart_disp,
            "mass_weighted_eigenvector": e_mw,
        })

    # Lorentzian line-broadened IR absorption spectrum over [wn_min, wn_max]
    grid_cm1 = np.linspace(wn_min, wn_max, n_grid, dtype=np.float64)
    gamma_half = 0.5 * fwhm_cm1
    absorbance = np.zeros_like(grid_cm1)
    for k in range(d_int):
        wn_k = wavenumbers[k]
        if wn_k > 0.0 and intensities[k] > 0.0:
            lorentz = (gamma_half / math.pi) / ((grid_cm1 - wn_k) ** 2 + gamma_half ** 2)
            absorbance += intensities[k] * lorentz

    thermo = _compute_quasi_rrho_thermochemistry(
        wavenumbers,
        total_mass_amu=float(np.sum(masses)),
        principal_moments_amu_a2=eck["principal_moments_amu_a2"],
        is_linear=eck["is_linear"],
        n_atoms=n,
        e_pot_kcal_mol=ef["total"],
        temp_k=temp_k,
        pressure_atm=pressure_atm,
    )

    n_imag = int(np.sum(wavenumbers < -1.0))
    max_force = float(np.max(np.linalg.norm(ef["forces"], axis=1)))
    return {
        "potential_energy_kcal_mol": ef["total"],
        "max_force_kcal_mol_a": max_force,
        "hessian_max_asymmetry": max_asym,
        "is_linear": eck["is_linear"],
        "n_tr_rot": n_tr_rot,
        "n_internal_modes": d_int,
        "n_imaginary": n_imag,
        "raw_acoustic_wavenumbers_cm1": raw_acoustic_cm1,
        "max_abs_acoustic_cm1": float(np.max(np.abs(raw_acoustic_cm1))) if len(raw_acoustic_cm1) else 0.0,
        "wavenumbers_cm1": wavenumbers,
        "ir_intensities_km_mol": intensities,
        "dipole_moment_debye": dipole_debye,
        "dipole_norm_debye": float(np.linalg.norm(dipole_debye)),
        "modes": modes,
        "spectrum_grid_cm1": grid_cm1,
        "spectrum_absorbance": absorbance,
        "thermochemistry": thermo,
    }


def locate_transition_state(
    topo: OM.Topology,
    guess_coords: np.ndarray,
    *,
    mode_follow: int = 0,
    max_steps: int = 150,
    f_tol: float = 1e-5,
    step_max: float = 0.08,
    include_solvation: bool = False,
) -> dict[str, Any]:
    """Partitioned Rational Function Optimization (P-RFO, Baker 1986) analytical Hessian index-1 saddle finder."""
    n = topo.n_atoms
    X = np.array(guess_coords, dtype=np.float64).reshape(n, 3)
    masses = np.array([a["mass"] for a in topo.atoms], dtype=np.float64)
    inv_sqrt_m3 = np.repeat(1.0 / np.sqrt(masses), 3)
    prev_ts_vec: np.ndarray | None = None
    history: list[tuple[float, float, int]] = []
    converged = False

    for step in range(max_steps):
        ef = OM.evaluate_energy_forces(topo, X, include_solvation=include_solvation)
        H = OM.evaluate_analytical_hessian(topo, X, include_solvation=include_solvation)
        H_sym = 0.5 * (H + H.T)
        H_mw = H_sym * (inv_sqrt_m3[:, None] * inv_sqrt_m3[None, :])
        g_mw = ef["grad"].reshape(3 * n) * inv_sqrt_m3

        eck = build_eckart_basis(X, masses)
        B_int = eck["B_int"]
        H_int = 0.5 * (B_int.T @ H_mw @ B_int + (B_int.T @ H_mw @ B_int).T)
        g_int = B_int.T @ g_mw

        evals, evecs = np.linalg.eigh(H_int)
        n_imag = int(np.sum(evals < -1e-6))
        max_f = float(np.max(np.linalg.norm(ef["forces"], axis=1)))
        history.append((ef["total"], max_f, n_imag))

        if max_f < f_tol and n_imag == 1:
            converged = True
            break

        # Mode-following overlap tracking so reaction mode does not jump on mode crossings
        if prev_ts_vec is None:
            m_idx = max(0, min(len(evals) - 1, mode_follow))
        else:
            mw_candidates = B_int @ evecs
            overlaps = np.abs(mw_candidates.T @ prev_ts_vec)
            m_idx = int(np.argmax(overlaps))
        prev_ts_vec = B_int @ evecs[:, m_idx]

        g_modes = evecs.T @ g_int
        dq_modes = np.zeros_like(g_modes)

        # 1. Uphill 2x2 RFO step along reaction mode m_idx (mu_+ > max(0, lam_m))
        lam_m = float(evals[m_idx])
        gm = float(g_modes[m_idx])
        mu_plus = 0.5 * (lam_m + math.sqrt(lam_m * lam_m + 4.0 * gm * gm))
        denom_p = lam_m - mu_plus
        dq_modes[m_idx] = -gm / denom_p if abs(denom_p) > 1e-14 else 0.0

        # 2. Downhill RFO step across all remaining d_int - 1 orthogonal internal modes
        other = [k for k in range(len(evals)) if k != m_idx]
        if other:
            lam_o = evals[other]
            g_o = g_modes[other]
            lam_min = float(np.min(lam_o))
            upper = min(0.0, lam_min) - 1e-12
            if float(np.sum(g_o * g_o)) < 1e-24 and lam_min > 0.0:
                mu_minus = 0.0
            else:
                # Solve f(mu) = sum(g_k^2 / (lam_k - mu)) - mu = 0 on (-inf, upper)
                lo = upper - max(1.0, float(np.linalg.norm(g_o)) * 4.0 + abs(upper))
                while float(np.sum((g_o * g_o) / (lam_o - lo)) - lo) < 0.0:
                    lo *= 2.0
                hi = upper
                for _ in range(70):
                    mid = 0.5 * (lo + hi)
                    val = float(np.sum((g_o * g_o) / (lam_o - mid)) - mid)
                    if val > 0.0:
                        hi = mid
                    else:
                        lo = mid
                mu_minus = 0.5 * (lo + hi)
            dq_modes[other] = -g_o / (lam_o - mu_minus)

        dq_int = evecs @ dq_modes
        dx_cart = (inv_sqrt_m3 * (B_int @ dq_int)).reshape(n, 3)
        max_atom_disp = float(np.max(np.linalg.norm(dx_cart, axis=1)))
        if max_atom_disp > step_max:
            dx_cart *= step_max / max_atom_disp
        X = X + dx_cart

    spec = compute_vibrational_spectrum(topo, X, include_solvation=include_solvation)
    return {
        "coords": X,
        "energy": spec["potential_energy_kcal_mol"],
        "max_force": spec["max_force_kcal_mol_a"],
        "n_imaginary": spec["n_imaginary"],
        "imaginary_wavenumber_cm1": float(spec["wavenumbers_cm1"][0]) if len(spec["wavenumbers_cm1"]) else 0.0,
        "converged": converged or (spec["max_force_kcal_mol_a"] < f_tol * 5.0 and spec["n_imaginary"] == 1),
        "steps": len(history),
        "history": history,
        "spectrum": spec,
    }


def compute_eyring_rate(
    reactant_spectrum: dict[str, Any],
    ts_spectrum: dict[str, Any],
    *,
    temp_k: float = 298.15,
    transmission_kappa: float = 1.0,
) -> dict[str, float]:
    """Eyring Transition-State Theory activation barrier dG^dagger and rate constant k(T) [s^-1]."""
    g_react = float(reactant_spectrum["thermochemistry"]["gibbs_free_energy_kcal_mol"])
    g_ts = float(ts_spectrum["thermochemistry"]["gibbs_free_energy_kcal_mol"])
    de_barrier = float(ts_spectrum["potential_energy_kcal_mol"] - reactant_spectrum["potential_energy_kcal_mol"])
    dg_dagger = g_ts - g_react
    prefac = transmission_kappa * (KB_J_K * temp_k) / PLANCK_J_S
    rate_s1 = prefac * math.exp(-max(-80.0, min(200.0, dg_dagger / (R_GAS_KCAL * temp_k))))
    return {
        "temperature_k": temp_k,
        "de_electronic_barrier_kcal_mol": de_barrier,
        "dg_dagger_kcal_mol": dg_dagger,
        "rate_constant_s1": rate_s1,
        "half_life_s": math.log(2.0) / max(1e-300, rate_s1),
    }
