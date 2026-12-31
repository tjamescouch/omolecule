"""Regression coverage for confirmed codec, UFF parity, and torsion-scan bugs."""
from __future__ import annotations

import json
import pathlib
import shutil
import subprocess

import numpy as np
from rdkit import Chem
from rdkit.Chem import AllChem

import omolecule as OM

HERE = pathlib.Path(__file__).resolve().parent.parent


def _kekule_sdf(smiles: str, seed: int = 7) -> str:
    mol = Chem.AddHs(Chem.MolFromSmiles(smiles))
    rc = AllChem.EmbedMolecule(mol, randomSeed=seed)
    assert rc == 0
    AllChem.UFFOptimizeMolecule(mol, maxIters=200)
    return Chem.MolToMolBlock(mol, kekulize=True) + "\n$$$$\n"


def _js_eval(sdf: str) -> dict:
    node_bin = shutil.which("node")
    assert node_bin is not None
    codec_url = (HERE / "viewer" / "codec.mjs").as_uri()
    mol_url = (HERE / "viewer" / "molecule.mjs").as_uri()
    script = f"""
    import {{parseSDF}} from {json.dumps(codec_url)};
    import {{evaluateEnergyForces, scanTorsion1D, minimizeGeometry}} from {json.dumps(mol_url)};
    const topo = parseSDF({json.dumps(sdf)});
    const ev = evaluateEnergyForces(topo, topo.coords);
    console.log(JSON.stringify({{
      types: topo.atoms.map(a => a.type),
      aromaticBonds: topo.bonds.filter(b => b.aromatic).length,
      total: ev.total,
      bond: ev.bond,
      angle: ev.angle,
      torsion: ev.torsion,
      improper: ev.improper,
      vdw: ev.vdw,
      ele: ev.electrostatic,
      coords0: [topo.coords[0], topo.coords[1], topo.coords[2]],
      nAtoms: topo.nAtoms,
    }}));
    """
    return json.loads(subprocess.check_output([node_bin, "--input-type=module", "-e", script], text=True))


def test_kekule_sdf_aromatic_typing_matches_smiles_python_and_js() -> None:
    """RDKit Kekule MOL records must type benzene, furan, and pyrrole as aromatic in both engines."""
    cases = {
        "c1ccccc1": ({"C_R", "H_"}, 6),
        "c1ccoc1": ({"C_R", "O_R", "H_"}, 5),
        "c1cc[nH]c1": ({"C_R", "N_R", "H_"}, 5),
    }
    for smiles, (expect_types, n_arom) in cases.items():
        sdf = _kekule_sdf(smiles)
        topo = OM.parse_sdf(sdf)
        assert {a["uffType"] for a in topo.atoms} == expect_types, smiles
        assert sum(1 for b in topo.bonds if b["aromatic"]) == n_arom, smiles
        rings = OM._find_small_rings(topo.n_atoms, topo.bonds)
        assert any(len(r) == (6 if n_arom == 6 else 5) for r in rings), rings
        js = _js_eval(sdf)
        assert set(js["types"]) == expect_types, smiles
        assert js["aromaticBonds"] == n_arom, smiles


def test_python_and_js_uff_energies_agree_on_identical_sdf_coords() -> None:
    """Standalone UFF single-point energies agree between the Python reference and browser codec."""
    for smiles in ("CCCC", "c1ccccc1", "CC(=O)Oc1ccccc1C(=O)O", "OO", "CC(=O)N"):
        sdf = _kekule_sdf(smiles)
        topo = OM.parse_sdf(sdf)
        ev = OM.evaluate_energy_forces(topo, topo.coords)
        js = _js_eval(sdf)
        assert abs(ev["total"] - js["total"]) < 1e-7, f"{smiles} total {ev['total']} vs {js['total']}"
        assert abs(ev["bond"] - js["bond"]) < 1e-7
        assert abs(ev["vdw"] - js["vdw"]) < 1e-7
        assert abs(ev["torsion"] - js["torsion"]) < 1e-7
        assert abs(ev["improper"] - js["improper"]) < 1e-7


def test_python_metal_ions_use_uff_parameters() -> None:
    for smiles, uff_type in (("[Na+]", "Na"), ("[K+]", "K_"), ("[Mg+2]", "Mg3_2"), ("[Ca+2]", "Ca6_2"), ("[Zn+2]", "Zn3_2")):
        topo = OM.parse_smiles(smiles)
        assert topo.atoms[0]["uffType"] == uff_type
        ev = OM.evaluate_energy_forces(topo, topo.coords)
        assert np.isfinite(ev["total"])


def test_hydrogen_peroxide_group16_torsion_is_active() -> None:
    """UFF O-O torsion must keep a negative v2 and a nonzero torsion energy away from 90 deg."""
    topo = OM.parse_smiles("OO", seed=1)
    assert len(topo.torsions) == 1
    assert topo.torsions[0]["v2"] < 0.0
    relaxed = OM.minimize_geometry(topo)
    t = topo.torsions[0]
    moved = OM.rotate_dihedral(relaxed["coords"], t["j"], t["k"], [t["l"]], 90.0)
    ev = OM.evaluate_energy_forces(topo, moved)
    assert abs(ev["torsion"]) > 0.2


def test_planar_3d_molblock_keeps_input_coordinates() -> None:
    """A 3D MOL record with z = 0 must keep the supplied coordinates."""
    sdf = """benzene
     RDKit          3D

  6  6  0  0  0  0  0  0  0  0999 V2000
    1.3900    0.0000    0.0000 C   0  0  0  0  0  0  0  0  0  0  0  0
    0.6950    1.2038    0.0000 C   0  0  0  0  0  0  0  0  0  0  0  0
   -0.6950    1.2038    0.0000 C   0  0  0  0  0  0  0  0  0  0  0  0
   -1.3900    0.0000    0.0000 C   0  0  0  0  0  0  0  0  0  0  0  0
   -0.6950   -1.2038    0.0000 C   0  0  0  0  0  0  0  0  0  0  0  0
    0.6950   -1.2038    0.0000 C   0  0  0  0  0  0  0  0  0  0  0  0
  1  2  2  0  0  0  0
  2  3  1  0  0  0  0
  3  4  2  0  0  0  0
  4  5  1  0  0  0  0
  5  6  2  0  0  0  0
  6  1  1  0  0  0  0
M  END
$$$$
"""
    topo = OM.parse_sdf(sdf)
    assert np.allclose(topo.coords[0], [1.39, 0.0, 0.0], atol=1e-6)
    js = _js_eval(sdf)
    assert abs(js["coords0"][0] - 1.39) < 1e-6
    assert abs(js["coords0"][1]) < 1e-6


def test_js_torsion_scan_uses_npoints_without_duplicate_endpoint() -> None:
    node_bin = shutil.which("node")
    assert node_bin is not None
    codec_url = (HERE / "viewer" / "codec.mjs").as_uri()
    mol_url = (HERE / "viewer" / "molecule.mjs").as_uri()
    script = f"""
    import {{parseSMILES}} from {json.dumps(codec_url)};
    import {{minimizeGeometry, scanTorsion1D}} from {json.dumps(mol_url)};
    const topo = parseSMILES('CCCC');
    const min = minimizeGeometry(topo, topo.coords, {{gradTol: 1e-4}});
    const scan = scanTorsion1D(topo, min.coords, topo.rotatableBonds[0], 18);
    console.log(JSON.stringify({{n: scan.angles.length, first: scan.angles[0], last: scan.angles.at(-1)}}));
    """
    out = json.loads(subprocess.check_output([node_bin, "--input-type=module", "-e", script], text=True))
    assert out["n"] == 18
    assert out["first"] == -180.0
    assert out["last"] == 160.0
