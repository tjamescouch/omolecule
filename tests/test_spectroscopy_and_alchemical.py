"""Differential & closed-form tests for analytical Hessians, IR spectroscopy, P-RFO TS, GBSA/3D-PSA, and alchemical MBAR.

Verifies the newly implemented OWL capabilities across `src/` and `viewer/`:
1. Second-order differential oracle parity: `evaluate_analytical_hessian` on `RDKit`-typed `MMFF94`
   molecules matches central finite differences of `RDKit`'s C++ `ff.CalcGrad()` (`< 1e-4 kcal/(mol*A^2)`)
   and matches browser JS `evaluateAnalyticalHessian` (`< 1e-10 kcal/(mol*A^2)`).
2. Normal-mode harmonic `IR` spectroscopy & quasi-`RRHO` thermochemistry (`src/spectroscopy.py` &
   `viewer/molecule.mjs`): exact closed-form diatomic wavenumber (`< 1e-9 cm^-1`), deuterium isotope-shift
   scaling law, linear (`5`) vs nonlinear (`6`) acoustic mode separation (`|nu| < 5 cm^-1`), `CO_2`
   centrosymmetric `IR` selection rule (`I_sym == 0`), and Python-vs-JS spectral parity (`< 1e-5`).
3. Partitioned Rational Function Optimization (`P-RFO`) transition-state search (`locate_transition_state`)
   converging to a certified `index-1` saddle point (`n_imaginary == 1`) with Eyring `dG^dagger` & `k(T)`.
4. Trilinear pocket-pose directional Hessian (`evaluate_grid_pose_hvp`), Fibonacci-sphere `3D-SASA` / `3D-PSA`
   (`compute_sasa_3d`), and water-to-membrane (`eps = 78.5 -> 4.0`) dielectric-transfer free energies.
5. Soft-core alchemical `.sel` potentials (`evaluate_alchemical_energy_forces`), zero-distance singularity
   freedom at `lambda -> 0`, exact analytical harmonic-oscillator `BAR` & `MBAR` partition-function recovery
   (`< 0.05 kcal/mol`), `MBAR`/`BAR`/`TI` consistency, and closed thermodynamic cycle hysteresis certification.
6. Automated `owl/SPEC.md` section structure, link completeness, and `TeX`-above-`SEL` (` ```math ` above
   ` ```sel `) audit across `README.md` and all `owl/**/*.md` files.
"""
from __future__ import annotations

import json
import math
import pathlib
import re
import shutil
import subprocess

import numpy as np
import pytest
from rdkit import Chem
from rdkit.Chem import AllChem

import alchemical as AL
import omolecule as OM
import pocket as PK
import spectroscopy as SP
from test_pocket_and_workbench import COX_POCKET_PDB
from test_rdkit_oracle import export_rdkit_mmff94_bundle

HERE = pathlib.Path(__file__).resolve().parent.parent


@pytest.mark.parametrize(
    "smiles",
    [
        "O=C=O",                        # Linear sp carbon dioxide
        "Fc1ccccc1",                    # Fluorobenzene (aromatic + OOP + halogen)
        "CC(=O)Oc1ccccc1C(=O)O",        # Aspirin (ester + carboxylic acid + ring)
        "CC#CCN(C)C",                   # Linear sp alkyne + sp3 amine
        "Nc1ccc(S(=O)(=O)N)cc1",        # Sulfanilamide (hypervalent S(VI))
    ],
)
def test_analytical_hessian_vs_rdkit_mmff94_gradient_fd_and_js_parity(smiles: str) -> None:
    """Hold nested-.sel analytical 3N x 3N MMFF94 Hessian against RDKit C++ CalcGrad() finite differences & JS."""
    rng = np.random.default_rng(202601)
    mol = Chem.AddHs(Chem.MolFromSmiles(smiles))
    assert AllChem.EmbedMolecule(mol, randomSeed=42) == 0
    mp0 = AllChem.MMFFGetMoleculeProperties(mol, mmffVariant="MMFF94")
    ff0 = AllChem.MMFFGetMoleculeForceField(mol, mp0, confId=0, nonBondedThresh=1000.0, ignoreInterfragInteractions=False)
    ff0.Minimize(maxIts=400, forceTol=1e-5, energyTol=1e-9)

    conf = mol.GetConformer()
    n = mol.GetNumAtoms()
    x0 = np.array([[conf.GetAtomPosition(i).x, conf.GetAtomPosition(i).y, conf.GetAtomPosition(i).z] for i in range(n)], dtype=np.float64)
    x_pert = x0 + rng.normal(0.0, 0.03, size=(n, 3))
    for i in range(n):
        conf.SetAtomPosition(i, (float(x_pert[i, 0]), float(x_pert[i, 1]), float(x_pert[i, 2])))

    bundle, _, _ = export_rdkit_mmff94_bundle(mol, smiles)
    topo = OM.from_topology_json(bundle)
    H_sel = OM.evaluate_analytical_hessian(topo, topo.coords)
    assert float(np.max(np.abs(H_sel - H_sel.T))) < 1e-11

    # Central finite differences of RDKit's independent C++ MMFF94 analytical gradient!
    eps = 1e-5
    H_rdkit_fd = np.zeros((3 * n, 3 * n), dtype=np.float64)
    for col in range(3 * n):
        atom_idx, axis = divmod(col, 3)
        for sign, coeff in ((+1.0, +1.0), (-1.0, -1.0)):
            m_step = Chem.Mol(mol)
            c_step = m_step.GetConformer()
            pos = list(x_pert[atom_idx])
            pos[axis] += sign * eps
            c_step.SetAtomPosition(atom_idx, (float(pos[0]), float(pos[1]), float(pos[2])))
            mp_s = AllChem.MMFFGetMoleculeProperties(m_step, mmffVariant="MMFF94")
            ff_s = AllChem.MMFFGetMoleculeForceField(m_step, mp_s, confId=0, nonBondedThresh=1000.0, ignoreInterfragInteractions=False)
            g_s = np.array(ff_s.CalcGrad(), dtype=np.float64)
            H_rdkit_fd[:, col] += coeff * g_s / (2.0 * eps)

    max_rd_diff = float(np.max(np.abs(H_sel - H_rdkit_fd)))
    assert max_rd_diff < 1e-4, f"{smiles} .sel Hessian vs RDKit C++ gradient FD diff {max_rd_diff:.3e} >= 1e-4"

    # Also hold browser JS `evaluateAnalyticalHessian` against Python `H_sel` (< 1e-10)
    node_bin = shutil.which("node")
    assert node_bin is not None
    codec_url = (HERE / "viewer" / "codec.mjs").as_uri()
    mol_url = (HERE / "viewer" / "molecule.mjs").as_uri()
    script = f"""
    import fs from 'node:fs';
    import {{fromTopologyJSON}} from {json.dumps(codec_url)};
    import {{evaluateAnalyticalHessian}} from {json.dumps(mol_url)};
    const b = JSON.parse(fs.readFileSync(0, 'utf8'));
    const topo = fromTopologyJSON(b);
    const H = evaluateAnalyticalHessian(topo, topo.coords);
    console.log(JSON.stringify(Array.from(H)));
    """
    proc = subprocess.run([node_bin, "--input-type=module", "-e", script], input=json.dumps(bundle), text=True, capture_output=True, check=True)
    H_js = np.array(json.loads(proc.stdout), dtype=np.float64).reshape(3 * n, 3 * n)
    assert float(np.max(np.abs(H_sel - H_js))) < 1e-10


def test_vibrational_ir_closed_form_isotope_shift_selection_rules_and_js_parity() -> None:
    """Verify exact diatomic formula, H->D isotope shift, CO2 IR selection rules, acoustic modes, and JS parity."""
    # 1. Closed-form 2-atom harmonic diatomic oscillator check (< 1e-9 cm^-1!)
    kb = 720.0
    m_c, m_h = 12.0, 1.007825
    diatomic = OM.from_topology_json({
        "name": "CH_harmonic",
        "forceField": "UFF",
        "atoms": [
            {"element": "C", "charge": -0.15},
            {"element": "H", "charge": +0.15},
        ],
        "bonds": [{"i": 0, "j": 1, "order": 1.0, "kb": kb, "r0": 1.09, "cs": 0.0}],
        "angles": [], "torsions": [], "impropers": [], "nonbondedPairs": [],
        "coords": [0.0, 0.0, 0.0, 1.09, 0.0, 0.0],
    })
    diatomic.atoms[0]["mass"] = m_c
    diatomic.atoms[1]["mass"] = m_h
    sp_ch = SP.compute_vibrational_spectrum(diatomic)
    assert sp_ch["is_linear"] is True
    assert sp_ch["n_tr_rot"] == 5
    assert sp_ch["n_internal_modes"] == 1
    assert sp_ch["max_abs_acoustic_cm1"] < 1e-3
    mu_ch = (m_c * m_h) / (m_c + m_h)
    wn_exact = SP.WAVENUMBER_CONV * math.sqrt(kb / mu_ch)
    assert abs(float(sp_ch["wavenumbers_cm1"][0]) - wn_exact) < 1e-9
    assert sp_ch["ir_intensities_km_mol"][0] > 1.0

    # Deuterium isotopic substitution (m_D = 2.01410178 amu): exact sqrt(mu_CH / mu_CD) frequency ratio!
    m_d = 2.01410178
    diatomic.atoms[1]["mass"] = m_d
    sp_cd = SP.compute_vibrational_spectrum(diatomic)
    mu_cd = (m_c * m_d) / (m_c + m_d)
    ratio_got = float(sp_cd["wavenumbers_cm1"][0]) / float(sp_ch["wavenumbers_cm1"][0])
    ratio_exp = math.sqrt(mu_ch / mu_cd)
    assert abs(ratio_got - ratio_exp) < 1e-12

    # 2. Linear CO2: 5 acoustic modes (< 5 cm^-1), 4 internal modes, centrosymmetric stretch has 0 IR intensity!
    co2 = OM.parse_smiles("O=C=O")
    co2_min = OM.minimize_geometry(co2, f_tol=1e-7)
    sp_co2 = SP.compute_vibrational_spectrum(co2, co2_min["coords"])
    assert sp_co2["is_linear"] is True
    assert sp_co2["n_tr_rot"] == 5
    assert sp_co2["n_internal_modes"] == 4
    assert sp_co2["max_abs_acoustic_cm1"] < 5.0
    wns_co2 = sp_co2["wavenumbers_cm1"]
    irs_co2 = sp_co2["ir_intensities_km_mol"]
    # Doubly-degenerate bending pair + 1 IR-silent symmetric stretch + 1 IR-active antisymmetric stretch
    assert abs(wns_co2[0] - wns_co2[1]) < 1e-4
    assert irs_co2[0] > 5.0 and irs_co2[1] > 5.0
    assert float(np.min(irs_co2)) < 1e-10, f"Expected centrosymmetric CO2 stretch I_IR == 0, got {irs_co2}"
    assert irs_co2[-1] > 5.0

    # 3. Nonlinear molecules on vacuum & GBSA surfaces + Eckart orthogonality + Python vs Browser JS parity
    node_bin = shutil.which("node")
    assert node_bin is not None
    codec_url = (HERE / "viewer" / "codec.mjs").as_uri()
    mol_url = (HERE / "viewer" / "molecule.mjs").as_uri()

    for smi, use_solv in [("O", True), ("C=O", False), ("c1ccccc1", False), ("CC(=O)O", True)]:
        topo = OM.parse_smiles(smi, seed=42)
        m_res = OM.minimize_geometry(topo, f_tol=1e-7, include_solvation=use_solv, include_sasa=use_solv)
        assert m_res["max_force"] < 1e-5
        sp = SP.compute_vibrational_spectrum(topo, m_res["coords"], include_solvation=use_solv, include_sasa=use_solv)
        assert sp["is_linear"] is False
        assert sp["n_tr_rot"] == 6
        assert sp["n_internal_modes"] == 3 * topo.n_atoms - 6
        assert sp["max_abs_acoustic_cm1"] < 5.0
        assert sp["n_imaginary"] == 0

        # Verify Eckart orthogonality ||D^T e_k|| < 1e-12
        eck = SP.build_eckart_basis(m_res["coords"], np.array([a["mass"] for a in topo.atoms]))
        for md in sp["modes"]:
            orth_err = float(np.linalg.norm(eck["D_tr_rot"].T @ md["mass_weighted_eigenvector"].reshape(-1)))
            assert orth_err < 1e-12

        # Verify quasi-RRHO thermochemistry invariants
        th = sp["thermochemistry"]
        exp_zpve = 0.5 * SP.HC_KCAL_PER_CM1 * float(np.sum(sp["wavenumbers_cm1"]))
        assert abs(th["zpve_kcal_mol"] - exp_zpve) < 1e-12
        assert th["s_vib_cal_mol_k"] > 0.0 and th["s_rot_cal_mol_k"] > 0.0 and th["s_trans_cal_mol_k"] > 0.0
        assert np.all(sp["spectrum_absorbance"] >= 0.0)

        # Compare against browser JS `computeVibrationalSpectrum` on identical typed topology & coordinates
        t_json = OM.topology_to_json(topo)
        t_json["coords"] = m_res["coords"].reshape(-1).tolist()
        script = f"""
        import fs from 'node:fs';
        import {{fromTopologyJSON}} from {json.dumps(codec_url)};
        import {{computeVibrationalSpectrum}} from {json.dumps(mol_url)};
        const topo = fromTopologyJSON(JSON.parse(fs.readFileSync(0, 'utf8')));
        const sp = computeVibrationalSpectrum(topo, topo.coords, {{solvation: {json.dumps(use_solv)}, includeSasa: {json.dumps(use_solv)}}});
        console.log(JSON.stringify(sp));
        """
        proc_sp = subprocess.run([node_bin, "--input-type=module", "-e", script], input=json.dumps(t_json), text=True, capture_output=True, check=True)
        sp_js = json.loads(proc_sp.stdout)
        assert sp_js["nTrRot"] == 6
        assert sp_js["nInternalModes"] == sp["n_internal_modes"]
        assert float(np.max(np.abs(np.array(sp_js["wavenumbersCm1"]) - sp["wavenumbers_cm1"]))) < 1e-5
        assert float(np.max(np.abs(np.array(sp_js["irIntensitiesKmMol"]) - sp["ir_intensities_km_mol"]))) < 1e-5


def test_prfo_transition_state_optimizer_and_eyring_rate() -> None:
    """P-RFO analytical-Hessian eigenvector-following locates an exact index-1 rotational transition state."""
    butane = OM.parse_smiles("CCCC", seed=42)
    anti = OM.minimize_geometry(butane, f_tol=1e-7)
    sp_anti = SP.compute_vibrational_spectrum(butane, anti["coords"])
    assert sp_anti["n_imaginary"] == 0

    rb = butane.rotatable_bonds[0]
    cur_phi = OM.measure_dihedral_deg(anti["coords"], rb["i"], rb["j"], rb["k"], rb["l"])
    guess = OM.rotate_dihedral(anti["coords"], rb["j"], rb["k"], rb["movingAtoms"], 120.0 - cur_phi)

    ts = SP.locate_transition_state(butane, guess, f_tol=1e-5)
    assert ts["converged"] is True
    assert ts["max_force"] < 1e-5
    assert ts["n_imaginary"] == 1
    assert ts["imaginary_wavenumber_cm1"] < -50.0
    # Every non-reaction internal mode at the index-1 saddle must be strictly positive!
    assert np.all(ts["spectrum"]["wavenumbers_cm1"][1:] > 40.0)
    assert ts["spectrum"]["max_abs_acoustic_cm1"] < 5.0

    kinetics = SP.compute_eyring_rate(sp_anti, ts["spectrum"], temp_k=298.15)
    assert 2.0 < kinetics["de_electronic_barrier_kcal_mol"] < 7.0
    assert 2.0 < kinetics["dg_dagger_kcal_mol"] < 7.0
    assert kinetics["rate_constant_s1"] > 1e7


def test_trilinear_pocket_hvp_and_3d_psa_dielectric_transfer() -> None:
    """Verify trilinear pocket-pose H*v FD (< 1e-6) and 3D-SASA / 3D-PSA / dielectric transfer physics."""
    pocket_atoms = PK.parse_pocket_pdb(COX_POCKET_PDB, radius=14.0)
    pgrid = PK.build_pocket_grid(pocket_atoms, half_extent=6.0, spacing=0.25)
    sal = OM.parse_smiles("O=C([O-])c1ccccc1O", seed=42)
    unbound = OM.minimize_geometry(sal)
    pocket_ctr = pgrid.origin + 0.5 * pgrid.spacing * (np.array(pgrid.shape, dtype=np.float64) - 1.0)
    X = (unbound["coords"] - np.mean(unbound["coords"], axis=0, keepdims=True)) + pocket_ctr[None, :] + np.array([[0.11, -0.09, 0.07]])

    rng = np.random.default_rng(88)
    v = rng.normal(0.0, 0.8, size=X.shape)
    hv = PK.evaluate_grid_pose_hvp(sal, X, v, pgrid)
    eps = 1e-5
    gp = PK.evaluate_grid_pose(sal, X + eps * v, pgrid, unbound_min_energy=unbound["energy"])["grad"]
    gm = PK.evaluate_grid_pose(sal, X - eps * v, pgrid, unbound_min_energy=unbound["energy"])["grad"]
    assert float(np.max(np.abs(hv - (gp - gm) / (2.0 * eps)))) < 1e-6

    # Single-atom exact sphere SASA check & SE(3) rotation invariance
    neon_like = OM.from_topology_json({
        "name": "C_atom", "forceField": "UFF",
        "atoms": [{"element": "C", "charge": 0.0}],
        "bonds": [], "angles": [], "torsions": [], "impropers": [], "nonbondedPairs": [],
        "coords": [1.2, -3.4, 5.6],
    })
    s1 = OM.compute_sasa_3d(neon_like)
    expected_area = 4.0 * math.pi * ((OM.ELEMENTS["C"]["rvdw"] + OM.SASA_PROBE_A) ** 2)
    assert abs(s1["total_sasa_a2"] - expected_area) < 1e-12

    s_sal_0 = OM.compute_sasa_3d(sal, unbound["coords"])
    q = rng.normal(size=4)
    q /= np.linalg.norm(q)
    w, xq, yq, zq = q
    R = np.array([
        [1 - 2*(yq*yq + zq*zq), 2*(xq*yq - w*zq), 2*(xq*zq + w*yq)],
        [2*(xq*yq + w*zq), 1 - 2*(xq*xq + zq*zq), 2*(yq*zq - w*xq)],
        [2*(xq*zq - w*yq), 2*(yq*zq + w*xq), 1 - 2*(xq*xq + yq*yq)],
    ])
    s_sal_rot = OM.compute_sasa_3d(sal, unbound["coords"] @ R.T + np.array([[9.0, -4.0, 2.0]]))
    assert abs(s_sal_0["total_sasa_a2"] - s_sal_rot["total_sasa_a2"]) < 1e-11
    assert abs((s_sal_0["polar_sasa_a2"] + s_sal_0["apolar_sasa_a2"]) - s_sal_0["total_sasa_a2"]) < 1e-12

    # Dielectric transfer dG(water eps=78.5 -> membrane eps=4.0): anionic salicylate >> neutral benzene
    tr_sal = OM.evaluate_dielectric_transfer(sal, unbound["coords"])
    benz = OM.parse_smiles("c1ccccc1", seed=42)
    tr_benz = OM.evaluate_dielectric_transfer(benz, OM.minimize_geometry(benz)["coords"])
    assert tr_sal["dg_water_to_membrane_kcal_mol"] > 12.0 and (tr_sal["dg_water_to_membrane_kcal_mol"] - tr_benz["dg_water_to_membrane_kcal_mol"]) > 14.0
    assert tr_benz["dg_water_to_membrane_kcal_mol"] < 2.0
    assert tr_sal["polar_sasa_a2"] > 40.0 and tr_benz["polar_sasa_a2"] == 0.0


def test_soft_core_alchemical_potentials_exact_partition_mbar_and_cycle_closure() -> None:
    """Verify soft-core .sel alchemical kernels, analytical harmonic MBAR/BAR, and closed-cycle hysteresis."""
    # 1. Endpoint identities (lambda=1 vs unperturbed, lambda=0 zero-distance singularity freedom) + FD + JS parity
    pocket_atoms = PK.parse_pocket_pdb(COX_POCKET_PDB, radius=14.0)
    etoh = OM.parse_smiles("CCO", seed=42)
    x_etoh = OM.minimize_geometry(etoh)["coords"]
    alch_oh = [2, 8]  # oxygen + hydroxyl hydrogen

    ev_full = AL.evaluate_alchemical_energy_forces(etoh, x_etoh, alch_oh, lam_elec=1.0, lam_vdw=1.0)
    ev_ref = OM.evaluate_energy_forces(etoh, x_etoh)
    assert abs(ev_full["total"] - ev_ref["total"]) < 1e-12
    assert float(np.max(np.abs(ev_full["forces"] - ev_ref["forces"]))) < 1e-12

    # Place alchemical oxygen at exact r = 0.0000 A on top of carbon 0 at lambda = 0: zero clash contribution & zero singularity!
    ev_zero_noclash = AL.evaluate_alchemical_energy_forces(etoh, x_etoh, alch_oh, lam_elec=0.0, lam_vdw=0.0)
    x_clash = x_etoh.copy()
    x_clash[2] = x_clash[0]
    ev_zero = AL.evaluate_alchemical_energy_forces(etoh, x_clash, alch_oh, lam_elec=0.0, lam_vdw=0.0)
    assert abs(ev_zero["vdw"] - ev_zero_noclash["vdw"]) < 1e-15
    assert abs(ev_zero["electrostatic"] - ev_zero_noclash["electrostatic"]) < 1e-15
    assert np.isfinite(ev_zero["du_dlam_vdw"]) and np.isfinite(ev_zero["du_dlam_elec"])
    ev_all_zero = AL.evaluate_alchemical_energy_forces(etoh, x_clash, list(range(etoh.n_atoms)), lam_elec=0.0, lam_vdw=0.0)
    assert abs(ev_all_zero["vdw"]) < 1e-15 and abs(ev_all_zero["electrostatic"]) < 1e-15

    # Mid-lambda FD check on forces + dU/dlambda inside COX pocket + JS parity
    x_pk = x_etoh - np.mean(x_etoh, axis=0, keepdims=True)
    ev_mid = AL.evaluate_alchemical_energy_forces(etoh, x_pk, alch_oh, lam_elec=0.37, lam_vdw=0.64, pocket_atoms=pocket_atoms)
    eps = 1e-6
    ep_e = AL.evaluate_alchemical_energy_forces(etoh, x_pk, alch_oh, lam_elec=0.37 + eps, lam_vdw=0.64, pocket_atoms=pocket_atoms)["total"]
    em_e = AL.evaluate_alchemical_energy_forces(etoh, x_pk, alch_oh, lam_elec=0.37 - eps, lam_vdw=0.64, pocket_atoms=pocket_atoms)["total"]
    ep_v = AL.evaluate_alchemical_energy_forces(etoh, x_pk, alch_oh, lam_elec=0.37, lam_vdw=0.64 + eps, pocket_atoms=pocket_atoms)["total"]
    em_v = AL.evaluate_alchemical_energy_forces(etoh, x_pk, alch_oh, lam_elec=0.37, lam_vdw=0.64 - eps, pocket_atoms=pocket_atoms)["total"]
    assert abs(ev_mid["du_dlam_elec"] - (ep_e - em_e) / (2.0 * eps)) < 1e-7
    assert abs(ev_mid["du_dlam_vdw"] - (ep_v - em_v) / (2.0 * eps)) < 1e-7

    node_bin = shutil.which("node")
    assert node_bin is not None
    codec_url = (HERE / "viewer" / "codec.mjs").as_uri()
    mol_url = (HERE / "viewer" / "molecule.mjs").as_uri()
    etoh_json = OM.topology_to_json(etoh)
    etoh_json["coords"] = x_etoh.reshape(-1).tolist()
    py_alch = AL.evaluate_alchemical_energy_forces(etoh, x_etoh, alch_oh, lam_elec=0.37, lam_vdw=0.64)
    script = f"""
    import fs from 'node:fs';
    import {{fromTopologyJSON}} from {json.dumps(codec_url)};
    import {{evaluateAlchemicalEnergyForces}} from {json.dumps(mol_url)};
    const t = fromTopologyJSON(JSON.parse(fs.readFileSync(0, 'utf8')));
    const ev = evaluateAlchemicalEnergyForces(t, t.coords, [2, 8], {{lamElec: 0.37, lamVdw: 0.64}});
    console.log(JSON.stringify(ev));
    """
    proc_alch = subprocess.run([node_bin, "--input-type=module", "-e", script], input=json.dumps(etoh_json), text=True, capture_output=True, check=True)
    js_alch = json.loads(proc_alch.stdout)
    assert abs(js_alch["total"] - py_alch["total"]) < 1e-11
    assert abs(js_alch["duDlamElec"] - py_alch["du_dlam_elec"]) < 1e-11
    assert abs(js_alch["duDlamVdw"] - py_alch["du_dlam_vdw"]) < 1e-11

    # 2. Exact analytical 3D harmonic-oscillator partition-function test for BAR and MBAR (< 0.04 kcal/mol!)
    rng = np.random.default_rng(2026)
    temp_k = 298.15
    kbt = OM.KB_KCAL * temp_k
    kappas = np.linspace(2.0, 14.0, 6)
    offsets = np.linspace(0.0, 0.75, 6)
    e0s = np.linspace(0.0, 3.2, 6)
    n_per_win = 600
    samples = []
    for kap, c_off in zip(kappas, offsets):
        sig_x = math.sqrt(kbt / kap)
        samples.append(rng.normal(c_off, sig_x, size=(n_per_win, 3)))
    all_x = np.vstack(samples)
    u_kn = np.zeros((len(kappas), len(all_x)), dtype=np.float64)
    for k_i, (kap, c_off, e0) in enumerate(zip(kappas, offsets, e0s)):
        u_kn[k_i, :] = (e0 + 0.5 * kap * np.sum((all_x - c_off) ** 2, axis=1)) / kbt

    dg_exact = (e0s[-1] - e0s[0]) + 1.5 * kbt * math.log(kappas[-1] / kappas[0])
    mbar_res = AL.estimate_mbar_free_energy(u_kn, np.full(len(kappas), n_per_win), temp_k=temp_k)
    assert abs(mbar_res["dg_kcal_mol"] - dg_exact) < 0.05
    assert 0.0 < mbar_res["sigma_kcal_mol"] < 0.08

    dg_bar_sum = 0.0
    for k_i in range(len(kappas) - 1):
        s0, e0_idx = k_i * n_per_win, (k_i + 1) * n_per_win
        s1, e1_idx = (k_i + 1) * n_per_win, (k_i + 2) * n_per_win
        b_step = AL.estimate_bar_free_energy(
            (u_kn[k_i + 1, s0:e0_idx] - u_kn[k_i, s0:e0_idx]) * kbt,
            (u_kn[k_i, s1:e1_idx] - u_kn[k_i + 1, s1:e1_idx]) * kbt,
            temp_k=temp_k,
        )
        dg_bar_sum += b_step["dg_kcal_mol"]
    assert abs(dg_bar_sum - dg_exact) < 0.05

    # 3. End-to-end molecular alchemical FEP (MBAR, BAR, and TI agreement) + closed-cycle hysteresis certification
    sched = AL.default_alchemical_schedule(n_elec_windows=4, n_vdw_windows=5)
    fep_etoh = AL.run_alchemical_fep(
        etoh, alch_oh, coords=x_etoh, schedule=sched,
        steps_per_window=160, equil_steps=50, sample_every=4, seed=123,
    )
    assert abs(fep_etoh["dg_decouple_mbar_kcal_mol"] - fep_etoh["dg_decouple_bar_kcal_mol"]) < 0.25
    assert abs(fep_etoh["dg_decouple_mbar_kcal_mol"] - fep_etoh["dg_decouple_ti_kcal_mol"]) < 0.35

    # Closed 3-ligand congeneric perturbation cycle (Ph-F -> Ph-Cl -> Ph-Br -> Ph-F) in COX pocket!
    pgrid = PK.build_pocket_grid(pocket_atoms, half_extent=6.0, spacing=0.25)
    t_phf = OM.parse_smiles("Fc1ccccc1", seed=42)
    dock_phf = PK.relax_pose_in_pocket(t_phf, pgrid, n_poses=2, seed=42)["best_pose"]["coords"]
    ligs = {"PhF": (t_phf, [0], dock_phf)}
    for label, smi in [("PhCl", "Clc1ccccc1"), ("PhBr", "Brc1ccccc1")]:
        t_l = OM.parse_smiles(smi, seed=42)
        # Align shared phenyl scaffold onto docked PhF pose and relax in pocket
        dock_l = PK.relax_pose_in_pocket(t_l, pgrid, initial_coords=dock_phf, n_poses=1, seed=42)["best_pose"]["coords"]
        ligs[label] = (t_l, [0], dock_l)

    fast_sched = AL.default_alchemical_schedule(n_elec_windows=3, n_vdw_windows=4)
    e_ab = AL.compute_relative_binding_ddg(ligs["PhF"], ligs["PhCl"], pocket_atoms, schedule=fast_sched, steps_per_window=100, equil_steps=40, seed=10)
    e_bc = AL.compute_relative_binding_ddg(ligs["PhCl"], ligs["PhBr"], pocket_atoms, schedule=fast_sched, steps_per_window=100, equil_steps=40, seed=20)
    e_ca = AL.compute_relative_binding_ddg(ligs["PhBr"], ligs["PhF"], pocket_atoms, schedule=fast_sched, steps_per_window=100, equil_steps=40, seed=30)

    cycle_ok = AL.audit_thermodynamic_cycle(
        [
            {"source": "PhF", "target": "PhCl", "ddg_kcal_mol": e_ab["ddg_bind_kcal_mol"], "sigma_kcal_mol": e_ab["sigma_kcal_mol"]},
            {"source": "PhCl", "target": "PhBr", "ddg_kcal_mol": e_bc["ddg_bind_kcal_mol"], "sigma_kcal_mol": e_bc["sigma_kcal_mol"]},
            {"source": "PhBr", "target": "PhF", "ddg_kcal_mol": e_ca["ddg_bind_kcal_mol"], "sigma_kcal_mol": e_ca["sigma_kcal_mol"]},
        ],
        cycle_nodes=["PhF", "PhCl", "PhBr"],
    )
    assert cycle_ok["abs_hysteresis_kcal_mol"] < 0.4
    assert cycle_ok["certified"] is True
    assert cycle_ok["flagged_unconverged"] is False
    proj_sum = sum(pe["projected_ddg_kcal_mol"] for pe in cycle_ok["projected_edges"])
    assert abs(proj_sum) < 1e-12

    # Broken cycle (>= 0.5 kcal/mol hysteresis) MUST report raw hysteresis unsmoothed and flag unconverged!
    cycle_bad = AL.audit_thermodynamic_cycle(
        [
            {"source": "A", "target": "B", "ddg_kcal_mol": -1.20, "sigma_kcal_mol": 0.12},
            {"source": "B", "target": "C", "ddg_kcal_mol": -0.80, "sigma_kcal_mol": 0.12},
            {"source": "C", "target": "A", "ddg_kcal_mol": +2.85, "sigma_kcal_mol": 0.15},
        ],
        cycle_nodes=["A", "B", "C"],
    )
    assert abs(cycle_bad["raw_hysteresis_kcal_mol"] - 0.85) < 1e-12
    assert cycle_bad["flagged_unconverged"] is True
    assert cycle_bad["certified"] is False


def test_owl_spec_format_and_tex_above_sel_house_rule() -> None:
    """Enforce authentic owl/SPEC.md format, complete product.md links, and TeX-above-SEL across all markdown."""
    md_files = [HERE / "README.md", *sorted((HERE / "owl").rglob("*.md"))]
    sel_count = 0
    for f in md_files:
        txt = f.read_text()
        blocks = list(re.finditer(r"```([A-Za-z0-9_-]*)\n(.*?)```", txt, flags=re.DOTALL))
        for idx, b in enumerate(blocks):
            if b.group(1).strip() == "sel":
                sel_count += 1
                assert idx > 0 and blocks[idx - 1].group(1).strip() == "math", f"```sel missing preceding ```math in {f}"
                gap = txt[blocks[idx - 1].end():b.start()]
                assert gap.strip() == "", f"Unexpected text between ```math and ```sel in {f}"
    assert sel_count >= 8

    prod_txt = (HERE / "owl" / "product.md").read_text()
    linked = {m.group(1) for m in re.finditer(r"\]\(([^)]+\.md)\)", prod_txt)}
    actual = {str(p.relative_to(HERE / "owl")) for p in (HERE / "owl").rglob("*.md") if p.name != "product.md"}
    assert linked == actual

    allowed_comp = {"## state", "## capabilities", "## interfaces", "## invariants"}
    allowed_beh = {"## flow", "## failure modes"}
    for p in (HERE / "owl" / "components").glob("*.md"):
        lines = p.read_text().splitlines()
        assert lines[0] == f"# {p.stem}"
        assert {ln.strip() for ln in lines if ln.startswith("## ")} <= allowed_comp
    for p in (HERE / "owl" / "behaviors").glob("*.md"):
        lines = p.read_text().splitlines()
        assert lines[0] == f"# {p.stem}"
        assert {ln.strip() for ln in lines if ln.startswith("## ")} <= allowed_beh
