"""Structure codec, stereochemistry preservation, atom-permutation invariance, and NVE dynamics tests.

Verifies in both Python (`src/omolecule.py`) and browser ES modules (`viewer/codec.mjs` + `viewer/molecule.mjs`):
1. `SMILES`, `V2000` & `V3000` `SDF` / `MOL`, `XYZ`, and `#mol=` URL fragment round-trip parsing/exporting.
2. Named `MoleculeRefusalError` diagnostics (`atom_index` / `atomIndex`, `element`, `rule`) for unsupported
   elements, hypervalent states, unclosed rings, and malformed records.
3. `SDF` atom-permutation invariance: permuting atom numbering permutes force vectors identically and
   preserves total potential energy within `< 1e-11 kcal/mol`.
4. Tetrahedral `[C@H]` vs `[C@@H]` (`R`/`S`) and double-bond `/` & `\\` (`E`/`Z`) stereochemistry preservation
   across initial 3D distance-geometry embedding and full L-BFGS geometry minimization.
5. `10,000`-step microcanonical (`NVE`) integration at `dt = 0.5 fs` on a relaxed molecule conserves total
   mechanical energy (`E_pot + E_kin`) within `< 1e-4` relative drift in both Python and browser JS, plus
   canonical BAOAB Langevin (`NVT`), torsion scans, and symmetry-aware conformer ensemble deduplication.
"""
from __future__ import annotations

import json
import pathlib
import shutil
import subprocess

import numpy as np
import pytest
from rdkit import Chem
from rdkit.Chem import AllChem

import omolecule as OM

HERE = pathlib.Path(__file__).resolve().parent.parent


def _to_v3000_sdf(topo: OM.Topology, coords: np.ndarray) -> str:
    X = np.asarray(coords, dtype=np.float64).reshape(topo.n_atoms, 3)
    lines = [
        topo.name,
        "  omolecule 1229263D",
        "V3000 test record",
        "  0  0  0     0  0            999 V3000",
        "M  V30 BEGIN CTAB",
        f"M  V30 COUNTS {topo.n_atoms} {len(topo.bonds)} 0 0 0",
        "M  V30 BEGIN ATOM",
    ]
    for i, a in enumerate(topo.atoms):
        fc = int(a.get("formalCharge", 0))
        chg_str = f" CHG={fc}" if fc != 0 else ""
        lines.append(f"M  V30 {i + 1} {a['element']} {X[i, 0]:.5f} {X[i, 1]:.5f} {X[i, 2]:.5f} 0{chg_str}")
    lines.append("M  V30 END ATOM")
    lines.append("M  V30 BEGIN BOND")
    for bi, b in enumerate(topo.bonds):
        btype = 4 if b.get("aromatic") else int(round(b.get("order", 1.0)))
        lines.append(f"M  V30 {bi + 1} {btype} {b['i'] + 1} {b['j'] + 1}")
    lines.append("M  V30 END BOND")
    lines.append("M  V30 END CTAB")
    lines.append("M  END")
    lines.append("$$$$")
    return "\n".join(lines) + "\n"


def _permute_v2000_sdf(sdf_text: str, perm: np.ndarray) -> str:
    """Permute atom ordering in a V2000 SDF so new_atom[k] = old_atom[perm[k]]."""
    topo = OM.parse_sdf(sdf_text)
    inv = np.empty_like(perm)
    for new_i, old_i in enumerate(perm):
        inv[old_i] = new_i

    X = topo.coords[perm]
    out = [
        f"{topo.name}_permuted",
        "  omolecule 1229263D",
        "Permuted V2000 test",
        f"{topo.n_atoms:3d}{len(topo.bonds):3d}  0  0  0  0  0  0  0  0999 V2000",
    ]
    for new_i in range(topo.n_atoms):
        a = topo.atoms[int(perm[new_i])]
        out.append(f"{X[new_i, 0]:10.4f}{X[new_i, 1]:10.4f}{X[new_i, 2]:10.4f} {a['element']:<3s} 0  0  0  0  0  0  0  0  0  0  0  0")
    # Also reverse bond order list to test bond-order independence simultaneously!
    for b in reversed(topo.bonds):
        u_new = int(inv[b["i"]]) + 1
        v_new = int(inv[b["j"]]) + 1
        btype = 4 if b.get("aromatic") else int(round(b.get("order", 1.0)))
        out.append(f"{u_new:3d}{v_new:3d}{btype:3d}  0  0  0  0")
    charged = [(new_i + 1, int(topo.atoms[int(perm[new_i])].get("formalCharge", 0))) for new_i in range(topo.n_atoms)]
    charged = [(idx1, fc) for idx1, fc in charged if fc != 0]
    if charged:
        body = "".join(f"{idx1:4d}{fc:4d}" for idx1, fc in charged)
        out.append(f"M  CHG{len(charged):3d}{body}")
    out.extend(["M  END", "$$$$"])
    return "\n".join(out) + "\n"


def test_smiles_sdf_v2000_v3000_xyz_and_hash_roundtrip_python_and_js() -> None:
    """SMILES, V2000 SDF, V3000 SDF, XYZ, and #mol= share links parse and round-trip cleanly."""
    # 1. SMILES -> V2000 SDF -> re-parse
    aspirin = OM.parse_smiles("CC(=O)Oc1ccccc1C(=O)O", seed=42)
    assert aspirin.n_atoms == 21
    assert len(aspirin.bonds) == 21
    sdf_v2000 = OM.write_sdf(aspirin)
    aspirin_v2 = OM.parse_sdf(sdf_v2000)
    assert aspirin_v2.n_atoms == 21
    ev_v2 = OM.evaluate_energy_forces(aspirin_v2, aspirin_v2.coords)

    # 2. V3000 SDF with identical coordinates must yield identical energy (< 1e-12)
    sdf_v3000 = _to_v3000_sdf(aspirin_v2, aspirin_v2.coords)
    aspirin_v3 = OM.parse_structure(sdf_v3000)
    assert aspirin_v3.n_atoms == 21
    ev_v3 = OM.evaluate_energy_forces(aspirin_v3, aspirin_v3.coords)
    assert abs(ev_v2["total"] - ev_v3["total"]) < 1e-12

    # 3. XYZ parsing on saturated molecule (cyclohexane)
    cyc = OM.minimize_geometry(OM.parse_smiles("C1CCCCC1", seed=42))
    xyz_lines = [str(18), "Cyclohexane chair"]
    for i, a in enumerate(OM.parse_smiles("C1CCCCC1", seed=42).atoms):
        x, y, z = cyc["coords"][i]
        xyz_lines.append(f"{a['element']} {x:.6f} {y:.6f} {z:.6f}")
    xyz_text = "\n".join(xyz_lines) + "\n"
    cyc_xyz = OM.parse_structure(xyz_text)
    assert cyc_xyz.n_atoms == 18
    assert len(cyc_xyz.bonds) == 18

    # 4. #mol= share link round-trip
    frag = OM.encode_mol_hash("CC(=O)Oc1ccccc1C(=O)O")
    assert frag.startswith("#mol=")
    assert OM.decode_mol_hash(frag) == "CC(=O)Oc1ccccc1C(=O)O"

    # 5. Browser ES module codec parity via Node
    node_bin = shutil.which("node")
    assert node_bin is not None
    codec_url = (HERE / "viewer" / "codec.mjs").as_uri()
    mol_url = (HERE / "viewer" / "molecule.mjs").as_uri()
    script = f"""
    import {{parseSMILES, parseSDF, parseXYZ, parseStructure, exportSDF, encodeMolHash, decodeMolHash}} from {json.dumps(codec_url)};
    import {{evaluateEnergyForces}} from {json.dumps(mol_url)};

    const smi = parseSMILES('CC(=O)Oc1ccccc1C(=O)O');
    const v2Text = exportSDF(smi);
    const v2 = parseSDF(v2Text);
    const v3 = parseStructure({json.dumps(_to_v3000_sdf(aspirin_v2, aspirin_v2.coords))});
    const v2MatchingV3 = parseSDF({json.dumps(sdf_v2000)});
    const ev2 = evaluateEnergyForces(v2MatchingV3, v2MatchingV3.coords);
    const ev3 = evaluateEnergyForces(v3, v3.coords);
    const xyz = parseXYZ({json.dumps(xyz_text)});
    const h = encodeMolHash('CC(=O)Nc1ccc(O)cc1', 'ATOM      1  CA  SER A 530       6.150  -4.180   2.220  1.00 16.90           C');
    const dec = decodeMolHash(h);
    console.log(JSON.stringify({{
      smiAtoms: smi.nAtoms,
      v2Atoms: v2.nAtoms,
      v2v3Diff: Math.abs(ev2.total - ev3.total),
      xyzAtoms: xyz.nAtoms,
      xyzBonds: xyz.bonds.length,
      decMol: dec.mol,
      hasPdb: dec.pdb.includes('SER A 530'),
    }}));
    """
    js_out = json.loads(subprocess.check_output([node_bin, "--input-type=module", "-e", script], text=True))
    assert js_out["smiAtoms"] == 21
    assert js_out["v2Atoms"] == 21
    assert js_out["v2v3Diff"] < 1e-12
    assert js_out["xyzAtoms"] == 18
    assert js_out["xyzBonds"] == 18
    assert js_out["decMol"] == "CC(=O)Nc1ccc(O)cc1"
    assert js_out["hasPdb"] is True


@pytest.mark.parametrize(
    "bad_input,expected_rule_substr,expected_element",
    [
        ("", "empty", ""),
        ("[Fe+2]", "unsupported_element", "Fe"),
        ("[Pt](N)(N)(Cl)Cl", "unsupported_element", "Pt"),
        ("C(C)(C)(C)(C)C", "valence_exceeded", "C"),
        ("CF(C)", "valence_exceeded", "F"),
        ("c1ccccc", "unclosed_ring", ""),
        ("CC(C", "smiles_syntax", ""),
        ("2\nBadXYZ\nC 0.0 0.0 0.0\n", "xyz", ""),
        ("TruncatedMol\n  omolecule\ncomment\n  3  2  0  0  0  0  0  0  0  0999 V2000\n    0.0000    0.0000    0.0000 C   0  0\nM  END\n", "sdf", ""),
    ],
)
def test_named_refusal_diagnostics_python_and_js(bad_input: str, expected_rule_substr: str, expected_element: str) -> None:
    """Invalid structures raise MoleculeRefusalError with explicit rule/atom/element metadata."""
    with pytest.raises(OM.MoleculeRefusalError) as exc_info:
        OM.parse_structure(bad_input)
    err = exc_info.value
    assert expected_rule_substr in err.rule
    if expected_element:
        assert err.element == expected_element
        assert err.atom_index is not None

    node_bin = shutil.which("node")
    assert node_bin is not None
    codec_url = (HERE / "viewer" / "codec.mjs").as_uri()
    script = f"""
    import {{parseStructure, MoleculeRefusalError}} from {json.dumps(codec_url)};
    try {{
      parseStructure({json.dumps(bad_input)});
      console.log(JSON.stringify({{threw: false}}));
    }} catch (e) {{
      console.log(JSON.stringify({{
        threw: e instanceof MoleculeRefusalError,
        name: e.name,
        rule: e.rule,
        element: e.element,
        atomIndex: e.atomIndex,
      }}));
    }}
    """
    js_err = json.loads(subprocess.check_output([node_bin, "--input-type=module", "-e", script], text=True))
    assert js_err["threw"] is True
    assert js_err["name"] == "MoleculeRefusalError"
    assert expected_rule_substr in (js_err["rule"] or "")
    if expected_element:
        assert js_err["element"] == expected_element
        assert js_err["atomIndex"] is not None


@pytest.mark.parametrize(
    "smiles",
    [
        "CC(=O)Oc1ccccc1C(=O)O",          # Aspirin
        "CC(C)Cc1ccc([C@@H](C)C(=O)O)cc1",# Ibuprofen
        "O=C([O-])c1ccccc1O",             # Salicylate anion (M  CHG formal charge)
        "Nc1ccc(S(=O)(=O)N)cc1",          # Sulfanilamide
    ],
)
def test_sdf_atom_permutation_invariance_python_and_js(smiles: str) -> None:
    """Permuting atom order in an SDF record permutes forces identically and preserves energy < 1e-11 kcal/mol."""
    rng = np.random.default_rng(9001)
    m = Chem.AddHs(Chem.MolFromSmiles(smiles))
    AllChem.EmbedMolecule(m, randomSeed=42)
    sdf_orig = Chem.MolToMolBlock(m) + "\n$$$$\n"

    topo0 = OM.parse_sdf(sdf_orig)
    ev0 = OM.evaluate_energy_forces(topo0, topo0.coords, include_solvation=True)

    node_bin = shutil.which("node")
    assert node_bin is not None
    codec_url = (HERE / "viewer" / "codec.mjs").as_uri()
    mol_url = (HERE / "viewer" / "molecule.mjs").as_uri()

    for _ in range(4):
        perm = rng.permutation(topo0.n_atoms)
        sdf_perm = _permute_v2000_sdf(sdf_orig, perm)
        # Compare against exported V2000 at 4-decimal SDF coordinate rounding so coordinates match identically
        sdf_base_4dp = _permute_v2000_sdf(sdf_orig, np.arange(topo0.n_atoms))

        t_base = OM.parse_sdf(sdf_base_4dp)
        t_perm = OM.parse_sdf(sdf_perm)
        e_base = OM.evaluate_energy_forces(t_base, t_base.coords, include_solvation=True)
        e_perm = OM.evaluate_energy_forces(t_perm, t_perm.coords, include_solvation=True)

        assert abs(e_base["total"] - e_perm["total"]) < 1e-11
        assert float(np.max(np.abs(e_base["forces"][perm] - e_perm["forces"]))) < 1e-11
        q_base = np.array([a["charge"] for a in t_base.atoms])
        q_perm = np.array([a["charge"] for a in t_perm.atoms])
        assert float(np.max(np.abs(q_base[perm] - q_perm))) < 1e-14

        script = f"""
        import {{parseSDF}} from {json.dumps(codec_url)};
        import {{evaluateEnergyForces}} from {json.dumps(mol_url)};
        const perm = {json.dumps(perm.tolist())};
        const tb = parseSDF({json.dumps(sdf_base_4dp)});
        const tp = parseSDF({json.dumps(sdf_perm)});
        const eb = evaluateEnergyForces(tb, tb.coords, {{solvation: true}});
        const ep = evaluateEnergyForces(tp, tp.coords, {{solvation: true}});
        let maxF = 0;
        for (let k = 0; k < perm.length; k++) {{
          const oldI = perm[k];
          for (let d = 0; d < 3; d++) {{
            maxF = Math.max(maxF, Math.abs(eb.forces[3 * oldI + d] - ep.forces[3 * k + d]));
          }}
        }}
        console.log(JSON.stringify({{eDiff: Math.abs(eb.total - ep.total), maxF}}));
        """
        js_res = json.loads(subprocess.check_output([node_bin, "--input-type=module", "-e", script], text=True))
        assert js_res["eDiff"] < 1e-11
        assert js_res["maxF"] < 1e-11

    assert np.isfinite(ev0["total"])


def test_tetrahedral_chiral_and_ez_double_bond_stereochemistry_preserved_under_lbfgs() -> None:
    """[C@H]/[C@@H] tetrahedral centers and E/Z double bonds retain stereochemistry across 3D embedding + L-BFGS."""
    # 1. R vs S Ibuprofen / L- vs D-Alanine dipeptide signed tetrahedral chiral volumes
    pairs = [
        ("CC(C)Cc1ccc([C@H](C)C(=O)O)cc1", "CC(C)Cc1ccc([C@@H](C)C(=O)O)cc1"),
        ("CC(=O)N[C@H](C)C(=O)NC", "CC(=O)N[C@@H](C)C(=O)NC"),
        ("N[C@H](C)C(=O)O", "N[C@@H](C)C(=O)O"),
    ]
    for smi_at, smi_atat in pairs:
        t1 = OM.parse_smiles(smi_at, seed=42)
        t2 = OM.parse_smiles(smi_atat, seed=42)
        assert len(t1.chiral_centers) == 1 and len(t2.chiral_centers) == 1
        n1 = t1.chiral_centers[0]["neighbors"]
        n2 = t2.chiral_centers[0]["neighbors"]

        vol1_init = OM.signed_tetra_volume(t1.coords, *n1)
        vol2_init = OM.signed_tetra_volume(t2.coords, *n2)
        assert vol1_init < -0.5, f"Expected negative chiral volume for @ in {smi_at}, got {vol1_init}"
        assert vol2_init > 0.5, f"Expected positive chiral volume for @@ in {smi_atat}, got {vol2_init}"

        r1 = OM.minimize_geometry(t1)
        r2 = OM.minimize_geometry(t2)
        vol1_min = OM.signed_tetra_volume(r1["coords"], *n1)
        vol2_min = OM.signed_tetra_volume(r2["coords"], *n2)
        assert vol1_min < -0.5 and vol2_min > 0.5
        # Mirror-reflecting r1 across Z flips chiral signed volume (< -0.5 -> > +0.5) while preserving internal energy (< 1e-11)!
        mirrored = r1["coords"].copy()
        mirrored[:, 2] *= -1.0
        assert abs(OM.signed_tetra_volume(mirrored, *n1) + vol1_min) < 1e-12
        assert OM.signed_tetra_volume(mirrored, *n1) > 0.5
        ev_r1 = OM.evaluate_energy_forces(t1, r1["coords"])["total"]
        ev_mirror = OM.evaluate_energy_forces(t2, mirrored)["total"]
        assert abs(ev_r1 - ev_mirror) < 1e-11

    # 2. E (trans) vs Z (cis) 2-butene / 1,2-difluoroethene double-bond dihedral preservation
    for smi_e, smi_z in [("F/C=C/F", "F/C=C\\F"), ("C/C=C/C", "C/C=C\\C")]:
        te = OM.parse_smiles(smi_e, seed=42)
        tz = OM.parse_smiles(smi_z, seed=42)
        assert len(te.ez_stereo_bonds) == 1 and len(tz.ez_stereo_bonds) == 1
        re_min = OM.minimize_geometry(te)
        rz_min = OM.minimize_geometry(tz)
        ez_e = te.ez_stereo_bonds[0]
        ez_z = tz.ez_stereo_bonds[0]
        phi_e = abs(OM.measure_dihedral_deg(re_min["coords"], ez_e["a"], ez_e["u"], ez_e["v"], ez_e["d"]))
        phi_z = abs(OM.measure_dihedral_deg(rz_min["coords"], ez_z["a"], ez_z["u"], ez_z["v"], ez_z["d"]))
        assert phi_e > 165.0, f"Expected trans E dihedral ~180 deg for {smi_e}, got {phi_e}"
        assert phi_z < 15.0, f"Expected cis Z dihedral ~0 deg for {smi_z}, got {phi_z}"

    # 3. Verify identical stereocenter & E/Z preservation in browser ES modules (viewer/codec.mjs + viewer/molecule.mjs)
    node_bin = shutil.which("node")
    assert node_bin is not None
    codec_url = (HERE / "viewer" / "codec.mjs").as_uri()
    mol_url = (HERE / "viewer" / "molecule.mjs").as_uri()
    script = f"""
    import {{parseSMILES, signedTetraVolume, measureDihedralDeg}} from {json.dumps(codec_url)};
    import {{minimizeGeometry}} from {json.dumps(mol_url)};

    const r = parseSMILES('CC(C)Cc1ccc([C@H](C)C(=O)O)cc1');
    const s = parseSMILES('CC(C)Cc1ccc([C@@H](C)C(=O)O)cc1');
    const rMin = minimizeGeometry(r, r.coords);
    const sMin = minimizeGeometry(s, s.coords);
    const vr = signedTetraVolume(rMin.coords, ...r.chiralCenters[0].neighbors);
    const vs = signedTetraVolume(sMin.coords, ...s.chiralCenters[0].neighbors);

    const te = parseSMILES('C/C=C/C');
    const tz = parseSMILES('C/C=C\\\\C');
    const teMin = minimizeGeometry(te, te.coords);
    const tzMin = minimizeGeometry(tz, tz.coords);
    const ee = te.ezStereoBonds[0], ez = tz.ezStereoBonds[0];
    const phiE = Math.abs(measureDihedralDeg(teMin.coords, ee.a, ee.b, ee.c, ee.d));
    const phiZ = Math.abs(measureDihedralDeg(tzMin.coords, ez.a, ez.b, ez.c, ez.d));
    console.log(JSON.stringify({{vr, vs, phiE, phiZ}}));
    """
    js_st = json.loads(subprocess.check_output([node_bin, "--input-type=module", "-e", script], text=True))
    assert js_st["vr"] < -0.5 and js_st["vs"] > 0.5
    assert js_st["phiE"] > 165.0 and js_st["phiZ"] < 15.0


def test_10000_step_nve_energy_conservation_and_ensemble_dynamics_python_and_js() -> None:
    """10,000-step NVE (dt=0.5 fs) conserves total energy within < 1e-4 relative drift in both Python & JS."""
    # 1. Python 10,000-step NVE conservation on relaxed n-butane (14 atoms including 3000 cm^-1 C-H stretches)
    butane = OM.parse_smiles("CCCC", seed=42)
    relaxed = OM.minimize_geometry(butane, f_tol=1e-5)
    assert relaxed["max_force"] < 1e-3

    nve_py = OM.run_dynamics(
        butane,
        relaxed["coords"],
        steps=10_000,
        dt_fs=0.5,
        ensemble="nve",
        temp_k=300.0,
        seed=42,
        record_every=500,
    )
    assert nve_py["max_relative_drift"] < 1e-4, f"Python 10k-step NVE drift {nve_py['max_relative_drift']:.3e} >= 1e-4"

    # Also check Python NVT BAOAB Langevin thermal stability, 1D torsion scan, and conformer ensemble deduplication
    nvt_py = OM.run_dynamics(butane, relaxed["coords"], steps=400, dt_fs=0.5, ensemble="nvt", temp_k=300.0, seed=7)
    assert all(np.isfinite(pt["e_tot"]) and 50.0 < pt["temp_k"] < 900.0 for pt in nvt_py["trace"])

    scan = OM.scan_torsion_1d(butane, (0, 1, 2, 3), coords=relaxed["coords"], n_points=18)
    barrier = float(np.max(scan["relative_energies"]))
    assert 2.5 < barrier < 14.0, f"Unexpected butane rotational barrier {barrier:.2f} kcal/mol"

    ens = OM.generate_conformer_ensemble(butane, relaxed["coords"], n_trials=24, rmsd_thresh=0.25, seed=42)
    assert ens["n_unique"] >= 2  # anti + gauche conformers
    assert abs(sum(c["boltzmann_weight"] for c in ens["conformers"]) - 1.0) < 1e-12

    # 2. Browser ES module 10,000-step NVE conservation (viewer/molecule.mjs via Node)
    node_bin = shutil.which("node")
    assert node_bin is not None
    codec_url = (HERE / "viewer" / "codec.mjs").as_uri()
    mol_url = (HERE / "viewer" / "molecule.mjs").as_uri()
    gpu_url = (HERE / "viewer" / "gpu_ensemble.mjs").as_uri()
    script = f"""
    import {{parseSMILES}} from {json.dumps(codec_url)};
    import {{minimizeGeometry, createDynamicsState, stepDynamics, scanTorsion1D}} from {json.dumps(mol_url)};
    import {{runConformerEnsemble}} from {json.dumps(gpu_url)};

    const topo = parseSMILES('CCCC');
    const min = minimizeGeometry(topo, topo.coords, {{gradTol: 1e-5}});
    const st = createDynamicsState(topo, min.coords, {{
      ensemble: 'NVE',
      temperatureK: 300.0,
      dtFs: 0.5,
      seed: 42,
    }});
    let maxRelDrift = 0.0;
    for (let chunk = 0; chunk < 200; chunk++) {{
      const snap = stepDynamics(st, 50);
      if (snap.relDrift > maxRelDrift) maxRelDrift = snap.relDrift;
    }}
    const scan = scanTorsion1D(topo, min.coords, topo.rotatableBonds[0], 18);
    const ens = await runConformerEnsemble(topo, min.coords, {{nTrials: 32, cpuFallbackTrials: 32, forceCpu: true}});
    const pctSum = ens.conformers.reduce((s, c) => s + c.boltzmannPct, 0);
    console.log(JSON.stringify({{
      steps: st.step,
      maxRelDrift,
      convergedMaxF: min.breakdown.maxForce,
      barrier: scan.barrier,
      nUnique: ens.conformers.length,
      pctSum,
    }}));
    """
    js_dyn = json.loads(subprocess.check_output([node_bin, "--input-type=module", "-e", script], text=True))
    assert js_dyn["steps"] == 10_000
    assert js_dyn["convergedMaxF"] < 1e-3
    assert js_dyn["maxRelDrift"] < 1e-4, f"JS 10k-step NVE drift {js_dyn['maxRelDrift']:.3e} >= 1e-4"
    assert 2.5 < js_dyn["barrier"] < 9.0
    assert js_dyn["nUnique"] >= 2
    assert abs(js_dyn["pctSum"] - 100.0) < 1e-6
