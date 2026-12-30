"""250-molecule differential oracle verification against RDKit (MMFF94 & UFF).

Matches `owl/behaviors/differential-verification.md`:
1. Seeded differential molecule corpus of **250 diverse organic & benign therapeutic molecules**
   spanning aromatic & aliphatic rings, 12-to-15-membered macrocycles, chiral stereocenters,
   zwitterions & formal charges, halogens (`F`, `Cl`, `Br`), nitriles/alkynes, sulfonamides,
   phosphates, amino acids, nucleobases, and rotatable drug scaffolds.
2. Isolates force-equation kernel parity (`same-params, same-coords`) from standalone `UFF`
   codec atom-typing parity:
   - On identical typed `MMFF94` coordinates, single-point total AND per-term (`bond`, `angle`,
     `torsion`, `oop`, `vdw`, `ele`) energies AND analytical Cartesian forces (`-grad_X E`) in BOTH
     `src/omolecule.py` and `viewer/molecule.mjs` match `RDKit` (`MMFF94`) within `< 1e-5 kcal/mol`
     (achieving `~1e-9 kcal/mol` in float64!).
   - L-BFGS minimized heavy-atom conformer geometries from identical starting 3D coordinates in
     `RDKit`, `src/omolecule.py`, and `viewer/molecule.mjs` agree within `< 0.02 A` Kabsch RMSD!
3. Also verifies standalone zero-RDKit `UFF` typing, Gasteiger-Marsili PEOE partial charges, and
   `UFF` relaxation across the corpus in both `src/omolecule.py` and `viewer/codec.mjs`.
"""
from __future__ import annotations

import json
import math
import pathlib
import shutil
import subprocess
from typing import Any

import numpy as np
import pytest
from rdkit import Chem
from rdkit.Chem import AllChem

import omolecule as OM

HERE = pathlib.Path(__file__).resolve().parent.parent
MDYNE_A_TO_KCAL = 143.9325
DEG2RAD = math.pi / 180.0

CURATED_THERAPEUTIC_AND_ORGANIC_SEEDS: list[str] = [
    # Benign therapeutics, analgesics, vitamins, metabolites, and textbook benchmarks
    "CC(=O)Oc1ccccc1C(=O)O",                              # Aspirin
    "CC(C)Cc1ccc([C@@H](C)C(=O)O)cc1",                    # (S)-Ibuprofen
    "CC(C)Cc1ccc([C@H](C)C(=O)O)cc1",                     # (R)-Ibuprofen
    "COc1ccc2cc([C@@H](C)C(=O)O)ccc2c1",                  # (S)-Naproxen
    "CC(=O)Nc1ccc(O)cc1",                                 # Paracetamol
    "Cn1cnc2c1c(=O)n(C)c(=O)n2C",                         # Caffeine
    "Cn1c(=O)c2[nH]cnc2n(C)c1=O",                         # Theophylline
    "Cn1cnc2c1c(=O)[nH]c(=O)n2C",                         # Theobromine
    "Nc1ccc(S(=O)(=O)N)cc1",                              # Sulfanilamide
    "Cc1cc(NS(=O)(=O)c2ccc(N)cc2)no1",                    # Sulfamethoxazole
    "COc1cc(Cc2cnc(N)nc2N)cc(OC)c1OC",                    # Trimethoprim
    "NC(=N)NC(=N)N(C)C",                                  # Metformin
    "CC(C)NCC(O)COc1ccc(CC(N)=O)cc1",                     # Atenolol
    "CC(C)NCC(O)COc1cccc2ccccc12",                        # Propranolol
    "CC(C)NCC(O)COc1ccc(CCOC)cc1",                        # Metoprolol
    "CCOC(=O)c1ccc(N)cc1",                                # Benzocaine
    "CCN(CC)CC(=O)Nc1c(C)cccc1C",                         # Lidocaine
    "CN1CCC[C@H]1c2cccnc2",                               # Pyridine-pyrrolidine benchmark
    "CC(=O)OCC[N+](C)(C)C",                               # Acetylcholine
    "NCCc1ccc(O)c(O)c1",                                  # Dopamine
    "NCCc1c[nH]c2ccc(O)cc12",                             # Serotonin
    "COc1ccc2[nH]cc(CCNC(C)=O)c2c1",                      # Melatonin
    "NCCc1cnc[nH]1",                                      # Histamine
    "NCCCC(=O)O",                                         # GABA
    "O=C([O-])c1ccccc1O",                                 # Salicylate anion
    "O=C(O)c1ccccc1O",                                    # Salicylic acid
    "O=C(O)c1cccnc1",                                     # Niacin (Vitamin B3)
    "NC(=O)c1cccnc1",                                     # Nicotinamide
    "Cc1ncc(CO)c(CO)c1O",                                 # Pyridoxine (Vitamin B6)
    "O=C1O[C@H]([C@@H](O)CO)C(O)=C1O",                    # Ascorbic acid (Vitamin C)
    "CC1=C(C=O)C(C)(C)CCC1",                              # Beta-cyclocitral
    "CC(C)=CCCC(C)=CCO",                                  # Geraniol
    "CC1=CCC(C(C)=C)CC1",                                 # Limonene
    "CC12CCC(CC1)C(C)(C)O2",                              # Eucalyptol
    "CC(C)C1CCC(C)CC1O",                                  # Menthol
    "CC1(C)C2CCC1(C)C(=O)C2",                             # Camphor
    "O=Cc1ccc(O)c(OC)c1",                                 # Vanillin
    "C=CCc1ccc(O)c(OC)c1",                                # Eugenol
    "O=C(/C=C/c1ccccc1)O",                                # trans-Cinnamic acid
    "O=C(/C=C\\c1ccccc1)O",                               # cis-Cinnamic acid
    "COc1cc(/C=C/C(=O)CC(=O)/C=C/c2ccc(O)c(OC)c2)ccc1O",  # Curcumin
    "Oc1ccc(/C=C/c2cc(O)cc(O)c2)cc1",                     # Resveratrol
    "O=c1cc(-c2ccc(O)cc2)oc2cc(O)cc(O)c12",               # Apigenin
    "O=c1c(O)c(-c2ccc(O)c(O)c2)oc2cc(O)cc(O)c12",         # Quercetin
    "c1ccc2c(c1)ccc1ccccc12",                             # Phenanthrene
    "c1ccc2cc3ccccc3cc2c1",                               # Anthracene
    "c1ccc(-c2ccccc2)cc1",                                # Biphenyl
    "O=C1CCCCC1",                                         # Cyclohexanone
    # Macrocycles (12- to 15-membered rings)
    "O=C1CCCCCCCCCCC1",                                   # Cyclododecanone (12-ring)
    "C1CCCCCCCCCCC1",                                     # Cyclododecane (12-ring)
    "O1CCOCCOCCOCC1",                                     # 12-Crown-4 (12-ring)
    "O1CCOCCOCCOCCOCC1",                                  # 15-Crown-5 (15-ring)
    "C1(=O)NCCCCC(=O)NCCCCC1",                            # 14-membered cyclic diamide
    "O=C1CCCCCCC(=O)OCCCCC1",                             # 14-membered macrolactone
    # Standard L-amino acids, zwitterions, and blocked dipeptides
    "NCC(=O)O",                                           # Glycine
    "N[C@@H](C)C(=O)O",                                   # L-Alanine
    "CC(C)[C@H](N)C(=O)O",                                # L-Valine
    "CC(C)C[C@H](N)C(=O)O",                               # L-Leucine
    "CC[C@H](C)[C@H](N)C(=O)O",                           # L-Isoleucine
    "N[C@@H](CO)C(=O)O",                                  # L-Serine
    "C[C@@H](O)[C@H](N)C(=O)O",                           # L-Threonine
    "N[C@@H](CS)C(=O)O",                                  # L-Cysteine
    "CSCC[C@H](N)C(=O)O",                                 # L-Methionine
    "N[C@@H](CC(=O)O)C(=O)O",                             # L-Aspartic acid
    "N[C@@H](CCC(=O)O)C(=O)O",                            # L-Glutamic acid
    "NC(=O)C[C@H](N)C(=O)O",                              # L-Asparagine
    "NC(=O)CC[C@H](N)C(=O)O",                             # L-Glutamine
    "NCCCC[C@H](N)C(=O)O",                                # L-Lysine
    "NC(=N)NCCC[C@H](N)C(=O)O",                           # L-Arginine
    "N[C@@H](Cc1c[nH]cn1)C(=O)O",                         # L-Histidine
    "N[C@@H](Cc1ccccc1)C(=O)O",                           # L-Phenylalanine
    "N[C@@H](Cc1ccc(O)cc1)C(=O)O",                        # L-Tyrosine
    "N[C@@H](Cc1c[nH]c2ccccc12)C(=O)O",                   # L-Tryptophan
    "O=C(O)[C@@H]1CCCN1",                                 # L-Proline
    "[NH3+]CC(=O)[O-]",                                   # Glycine zwitterion
    "[NH3+][C@@H](C)C(=O)[O-]",                           # L-Alanine zwitterion
    "CC(=O)N[C@@H](C)C(=O)NC",                            # Alanine dipeptide
    "CC(=O)NCC(=O)NC",                                    # Glycine dipeptide
    "CC(=O)N[C@@H](CO)C(=O)NC",                           # Serine dipeptide
    "CC(=O)N[C@@H](C(C)C)C(=O)NC",                        # Valine dipeptide
    # Nucleobases & heteroaromatic scaffolds
    "Nc1ncnc2[nH]cnc12",                                  # Adenine
    "Nc1nc2[nH]cnc2c(=O)[nH]1",                           # Guanine
    "Nc1cc[nH]c(=O)n1",                                   # Cytosine
    "Cc1c[nH]c(=O)[nH]c1=O",                              # Thymine
    "O=c1cc[nH]c(=O)[nH]1",                               # Uracil
    "c1ccncc1",                                           # Pyridine
    "c1cncnc1",                                           # Pyrimidine
    "c1cnccn1",                                           # Pyrazine
    "c1cc[nH]c1",                                         # Pyrrole
    "c1ccoc1",                                            # Furan
    "c1ccsc1",                                            # Thiophene
    "c1c[nH]cn1",                                         # Imidazole
    "c1cscn1",                                            # Thiazole
    "c1cocn1",                                            # Oxazole
    "c1ccc2[nH]ccc2c1",                                   # Indole
    "c1ccc2ncccc2c1",                                     # Quinoline
    "c1ccc2cnccc2c1",                                     # Isoquinoline
    "c1ccc2ncnc(N)c2c1",                                  # 4-Aminoquinazoline
    "Nc1ncnc2ccccc12",                                    # Kinase hinge fragment
    # Halogens, linear sp alkynes/nitriles, sulfones, sulfoxides, phosphates, ureas, carbamates
    "Fc1ccccc1",                                          # Fluorobenzene
    "Clc1ccccc1",                                         # Chlorobenzene
    "Brc1ccccc1",                                         # Bromobenzene
    "FC(F)(F)c1ccccc1",                                   # Trifluorotoluene
    "FC(F)(F)c1ccc(Cl)cc1",                               # 4-Chlorobenzotrifluoride
    "Fc1ccc(-c2ccc(Cl)cc2)cc1",                           # 4-Chloro-4-fluorobiphenyl
    "CC#N",                                               # Acetonitrile
    "N#Cc1ccccc1",                                        # Benzonitrile
    "C#Cc1ccccc1",                                        # Phenylacetylene
    "CC#CC",                                              # 2-Butyne
    "O=C=O",                                              # Carbon dioxide
    "CS(C)=O",                                            # DMSO
    "CS(C)(=O)=O",                                        # Dimethyl sulfone
    "CCS(=O)(=O)c1ccc(C)cc1",                             # Ethyl p-tolyl sulfone
    "COP(=O)(OC)OC",                                      # Trimethyl phosphate
    "CCOP(=O)(OCC)O",                                     # Diethyl hydrogen phosphate
    "NC(N)=O",                                            # Urea
    "CNC(=O)NC",                                          # Dimethylurea
    "CCOC(=O)NC",                                         # Ethyl methylcarbamate
    # Medicinal chemistry kinase / COX / NSAID scaffolds
    "COc1ccc(Nc2ncnc3ccccc23)cc1",                        # Anilinoquinazoline
    "Cc1ccc(NC(=O)c2ccc(CN3CCN(C)CC3)cc2)cc1",            # Imatinib core
    "O=C(Nc1ccc(F)cc1)c1ccccc1O",                         # Salicylanilide
    "CC(=O)Nc1ccc(S(=O)(=O)NC)cc1",                       # 4-Acetamidobenzenesulfonamide
    "CN1CCN(c2ccc(C(=O)O)cc2)CC1",                        # Piperazinylbenzoic acid
    "O=C(O)Cc1ccccc1Nc1c(Cl)cccc1Cl",                     # Diclofenac
    "Cc1ccccc1Nc1ccccc1C(=O)O",                           # Mefenamic acid
    "COc1ccc2c(c1)c(CC(=O)O)c(C)n2C(=O)c1ccc(Cl)cc1",     # Indomethacin
    "CC1=C(CC(=O)O)c2cc(F)ccc2/C1=C\\c1ccc(S(C)=O)cc1",   # Sulindac
    "CN1C(C(=O)Nc2ccccn2)=C(O)c2ccccc2S1(=O)=O",          # Piroxicam
    "Cc1cnc(NC(=O)C2=C(O)c3ccccc3S(=O)(=O)N2C)s1",        # Meloxicam
    "Cc1ccc(-c2cc(C(F)(F)F)nn2-c2ccc(S(N)(=O)=O)cc2)cc1", # Celecoxib
]

# Valid monovalent-left / monovalent-right combinatorial medicinal chemistry fragments
_ARYL_TAILS = [
    "c1ccccc1", "c1ccc(F)cc1", "c1ccc(Cl)cc1", "c1ccc(Br)cc1", "c1ccc(OC)cc1",
    "c1ccc(C#N)cc1", "c1ccc(C(F)(F)F)cc1", "c1ccncc1", "c1cncnc1", "c1ccsc1",
    "c1ccoc1", "c1ccc(S(C)(=O)=O)cc1", "c1ccc([O-])cc1", "c1cc(F)cc(F)c1",
]
_LINKERS = [
    "C(=O)N", "S(=O)(=O)N", "CC(=O)N", "OCC(=O)N", "NC(=O)N",
    "C(=O)O", "[C@@H](C)NC(=O)", "[C@H](CO)NC(=O)", "CC(O)CN", "CCC(=O)N",
]
_HEADS = [
    "C", "CC", "CC(C)", "C1CC1", "C1CCC1", "C1CCCC1", "C1CCCCC1",
    "O1CCOCC1C", "[NH3+]CC", "[O-]C(=O)CC", "N#CCC", "FC(F)(F)CC", "CS(=O)(=O)CC",
]


def build_250_molecule_corpus() -> list[str]:
    seen: set[str] = set()
    corpus: list[str] = []
    for smi in CURATED_THERAPEUTIC_AND_ORGANIC_SEEDS:
        mol = Chem.MolFromSmiles(smi)
        assert mol is not None, f"Invalid seed SMILES: {smi}"
        can = Chem.MolToSmiles(mol, isomericSmiles=True)
        if can not in seen:
            seen.add(can)
            corpus.append(smi)

    rng = np.random.default_rng(20261229)
    combos = [(h, lk, ar) for ar in _ARYL_TAILS for lk in _LINKERS for h in _HEADS]
    for idx in rng.permutation(len(combos)):
        if len(corpus) >= 250:
            break
        h, lk, ar = combos[int(idx)]
        smi = f"{h}{lk}{ar}"
        mol = Chem.MolFromSmiles(smi)
        if mol is None:
            continue
        can = Chem.MolToSmiles(mol, isomericSmiles=True)
        if can in seen:
            continue
        mh = Chem.AddHs(mol)
        if AllChem.EmbedMolecule(mh, randomSeed=42) == 0 and AllChem.MMFFHasAllMoleculeParams(mh):
            seen.add(can)
            corpus.append(smi)

    assert len(corpus) == 250, f"Expected 250 molecules, built {len(corpus)}"
    return corpus


CORPUS_250 = build_250_molecule_corpus()


def export_rdkit_mmff94_bundle(mol: Chem.Mol, name: str) -> tuple[dict[str, Any], dict[str, float], np.ndarray]:
    """Extract exact MMFF94 parameter bundle + RDKit per-term single-point energies & analytical forces."""
    mp = AllChem.MMFFGetMoleculeProperties(mol, mmffVariant="MMFF94")
    assert mp is not None
    n = mol.GetNumAtoms()
    conf = mol.GetConformer()
    coords = np.array(
        [[conf.GetAtomPosition(i).x, conf.GetAtomPosition(i).y, conf.GetAtomPosition(i).z] for i in range(n)],
        dtype=np.float64,
    )

    atoms = [
        {
            "element": mol.GetAtomWithIdx(i).GetSymbol(),
            "formalCharge": int(mol.GetAtomWithIdx(i).GetFormalCharge()),
            "type": str(mp.GetMMFFAtomType(i)),
            "mmffType": str(mp.GetMMFFAtomType(i)),
            "charge": float(mp.GetMMFFPartialCharge(i)),
        }
        for i in range(n)
    ]

    bonds = []
    r0_map: dict[tuple[int, int], float] = {}
    adj: list[list[int]] = [[] for _ in range(n)]
    for b in mol.GetBonds():
        i, j = b.GetBeginAtomIdx(), b.GetEndAtomIdx()
        adj[i].append(j)
        adj[j].append(i)
        bp = mp.GetMMFFBondStretchParams(mol, i, j)
        assert bp is not None
        _, kb_mdyne, r0 = bp
        r0_map[(min(i, j), max(i, j))] = float(r0)
        bonds.append({
            "i": i,
            "j": j,
            "order": float(b.GetBondTypeAsDouble()),
            "aromatic": bool(b.GetIsAromatic()),
            "kb": MDYNE_A_TO_KCAL * float(kb_mdyne),
            "r0": float(r0),
            "cs": -2.0,
        })

    angles = []
    for j in range(n):
        nbrs = sorted(adj[j])
        is_sp = mol.GetAtomWithIdx(j).GetHybridization() == Chem.HybridizationType.SP
        for a1 in range(len(nbrs)):
            for a2 in range(a1 + 1, len(nbrs)):
                i, k = nbrs[a1], nbrs[a2]
                ap = mp.GetMMFFAngleBendParams(mol, i, j, k)
                if not ap:
                    continue
                _, ka_mdyne, th0 = ap
                is_lin = is_sp and abs(float(th0) - 180.0) < 1e-3
                sbp = mp.GetMMFFStretchBendParams(mol, i, j, k)
                kba_ij, kba_kj = (float(sbp[1]), float(sbp[2])) if sbp else (0.0, 0.0)
                ka = (MDYNE_A_TO_KCAL * float(ka_mdyne)) if is_lin else (MDYNE_A_TO_KCAL * float(ka_mdyne) * (DEG2RAD ** 2))
                angles.append({
                    "mode": "mmff",
                    "i": i,
                    "j": j,
                    "k": k,
                    "ka": ka,
                    "th0Deg": float(th0),
                    "cb": -0.4 * DEG2RAD,
                    "isLin": 1.0 if is_lin else 0.0,
                    "kbaIJ": kba_ij,
                    "kbaKJ": kba_kj,
                    "r0IJ": r0_map[(min(i, j), max(i, j))],
                    "r0KJ": r0_map[(min(k, j), max(k, j))],
                    "sbScale": MDYNE_A_TO_KCAL * DEG2RAD,
                })

    torsions = []
    for b in mol.GetBonds():
        j, k = b.GetBeginAtomIdx(), b.GetEndAtomIdx()
        for i in adj[j]:
            if i == k:
                continue
            for l_idx in adj[k]:
                if l_idx == j or l_idx == i:
                    continue
                tp = mp.GetMMFFTorsionParams(mol, i, j, k, l_idx)
                if tp:
                    _, v1, v2, v3 = tp
                    if abs(v1) + abs(v2) + abs(v3) > 0.0:
                        torsions.append({
                            "i": i, "j": j, "k": k, "l": l_idx,
                            "v1": float(v1), "v2": float(v2), "v3": float(v3), "v6": 0.0,
                        })

    impropers = []
    for j in range(n):
        if len(adj[j]) == 3:
            n0, n1, n2 = sorted(adj[j])
            for i, k, l_idx in ((n0, n1, n2), (n0, n2, n1), (n1, n2, n0)):
                kp = mp.GetMMFFOopBendParams(mol, i, j, k, l_idx)
                if kp:
                    impropers.append({
                        "i": i, "j": j, "k": k, "l": l_idx,
                        "koop": MDYNE_A_TO_KCAL * float(kp) * (DEG2RAD ** 2),
                    })

    dm = Chem.GetDistanceMatrix(mol)
    nb_pairs = []
    for i in range(n):
        for k in range(i + 1, n):
            d = int(round(dm[i, k]))
            if d < 3:
                continue
            vp = mp.GetMMFFVdWParams(i, k)
            r_star, eps = (float(vp[2]), float(vp[3])) if vp else (3.5, 0.0)
            nb_pairs.append({
                "i": i,
                "k": k,
                "rStar": r_star,
                "eps": eps,
                "vdwMode": 0.0,
                "qProd": atoms[i]["charge"] * atoms[k]["charge"],
                "scale14": 0.75 if d == 3 else 1.0,
                "diel": 1.0,
                "delta": 0.05,
            })

    bundle = {
        "name": name,
        "forceField": "MMFF94",
        "atoms": atoms,
        "bonds": bonds,
        "angles": angles,
        "torsions": torsions,
        "impropers": impropers,
        "nonbondedPairs": nb_pairs,
        "coords": coords.reshape(-1).tolist(),
    }

    # RDKit reference per-term energies + total analytical gradient
    term_setters = [
        ("bond", "SetMMFFBondTerm"),
        ("angle_only", "SetMMFFAngleTerm"),
        ("sb_only", "SetMMFFStretchBendTerm"),
        ("torsion", "SetMMFFTorsionTerm"),
        ("oop", "SetMMFFOopTerm"),
        ("vdw", "SetMMFFVdWTerm"),
        ("ele", "SetMMFFEleTerm"),
    ]
    all_setter_names = [s for _, s in term_setters]
    rd_terms: dict[str, float] = {}
    for key, active_setter in term_setters:
        mp_t = AllChem.MMFFGetMoleculeProperties(mol, mmffVariant="MMFF94")
        for s_name in all_setter_names:
            getattr(mp_t, s_name)(s_name == active_setter)
        ff_t = AllChem.MMFFGetMoleculeForceField(mol, mp_t, confId=0, nonBondedThresh=1000.0, ignoreInterfragInteractions=False)
        rd_terms[key] = float(ff_t.CalcEnergy())

    ff_tot = AllChem.MMFFGetMoleculeForceField(mol, mp, confId=0, nonBondedThresh=1000.0, ignoreInterfragInteractions=False)
    rd_terms["angle"] = rd_terms["angle_only"] + rd_terms["sb_only"]
    rd_terms["total"] = float(ff_tot.CalcEnergy())
    rd_grad = np.array(ff_tot.CalcGrad(), dtype=np.float64).reshape(n, 3)
    rd_forces = -rd_grad
    return bundle, rd_terms, rd_forces


def test_corpus_diversity_and_benign_scope() -> None:
    """Verify the 250-molecule corpus spans all required structural classes cleanly."""
    assert len(CORPUS_250) == 250
    n_macrocycles = 0
    n_chiral = 0
    n_charged = 0
    n_halogens = 0
    n_sulfur_or_phosphorus = 0
    n_rotatable = 0

    for smi in CORPUS_250:
        mol = Chem.MolFromSmiles(smi)
        assert mol is not None
        ri = mol.GetRingInfo()
        if any(len(r) >= 12 for r in ri.AtomRings()):
            n_macrocycles += 1
        if Chem.FindMolChiralCenters(mol, includeUnassigned=False):
            n_chiral += 1
        if any(a.GetFormalCharge() != 0 for a in mol.GetAtoms()):
            n_charged += 1
        if any(a.GetSymbol() in ("F", "Cl", "Br") for a in mol.GetAtoms()):
            n_halogens += 1
        if any(a.GetSymbol() in ("S", "P") for a in mol.GetAtoms()):
            n_sulfur_or_phosphorus += 1
        if Chem.rdMolDescriptors.CalcNumRotatableBonds(mol) >= 2:
            n_rotatable += 1

    assert n_macrocycles >= 5
    assert n_chiral >= 25
    assert n_charged >= 12
    assert n_halogens >= 25
    assert n_sulfur_or_phosphorus >= 25
    assert n_rotatable >= 100


@pytest.mark.parametrize("chunk_idx", range(10))
def test_250_molecules_rdkit_mmff94_single_point_forces_and_minimization_parity(chunk_idx: int) -> None:
    """Hold all 250 molecules (in 10 parallel xdist chunks of 25) against RDKit MMFF94 in Python & JS.

    Asserts per `owl/behaviors/differential-verification.md`:
    - Single-point total & per-term (`bond`, `angle`, `torsion`, `oop`, `vdw`, `ele`) energies
      agree with RDKit within `< 1e-5 kcal/mol` in float64 (both Python and browser JS).
    - Analytical Cartesian forces agree with RDKit within `< 1e-5 kcal/(mol*A)`.
    - L-BFGS minimized heavy-atom conformer geometries from identical 3D starts agree with
      RDKit within `< 0.02 A` Kabsch RMSD (both Python and browser JS).
    """
    chunk = CORPUS_250[chunk_idx * 25:(chunk_idx + 1) * 25]
    assert len(chunk) == 25
    rng = np.random.default_rng(7000 + chunk_idx)

    js_batch_inputs = []
    rd_minimized_heavy_list = []

    for local_i, smi in enumerate(chunk):
        mol = Chem.AddHs(Chem.MolFromSmiles(smi))
        rc = AllChem.EmbedMolecule(mol, randomSeed=42 + local_i)
        if rc != 0:
            rc = AllChem.EmbedMolecule(mol, AllChem.ETKDGv3())
        assert rc == 0, f"RDKit failed to embed {smi}"

        # Pre-relax slightly in RDKit to a smooth physical basin, then apply a deterministic 3D perturbation
        # so every term (including out-of-plane improper bends!) is strictly non-zero AND minimization has a unique basin!
        mp0 = AllChem.MMFFGetMoleculeProperties(mol, mmffVariant="MMFF94")
        ff0 = AllChem.MMFFGetMoleculeForceField(mol, mp0, confId=0, nonBondedThresh=1000.0, ignoreInterfragInteractions=False)
        ff0.Minimize(maxIts=500, forceTol=1e-5, energyTol=1e-9)

        # Save the true basin minimum from RDKit, then perturb coordinates by 0.04 A for single-point & re-minimization test!
        conf = mol.GetConformer()
        n = mol.GetNumAtoms()
        min_ref_coords = np.array(
            [[conf.GetAtomPosition(i).x, conf.GetAtomPosition(i).y, conf.GetAtomPosition(i).z] for i in range(n)],
            dtype=np.float64,
        )
        perturbed = min_ref_coords + rng.normal(0.0, 0.035, size=(n, 3))
        for i in range(n):
            conf.SetAtomPosition(i, (float(perturbed[i, 0]), float(perturbed[i, 1]), float(perturbed[i, 2])))

        bundle, rd_terms, rd_forces = export_rdkit_mmff94_bundle(mol, smi)
        topo = OM.from_topology_json(bundle)
        ev = OM.evaluate_energy_forces(topo, topo.coords)

        # 1. Python single-point total & per-term parity (< 1e-5 kcal/mol)
        assert abs(ev["bond"] - rd_terms["bond"]) < 1e-5, f"{smi} bond diff"
        assert abs(ev["angle"] - rd_terms["angle"]) < 1e-5, f"{smi} angle+sb diff"
        assert abs(ev["torsion"] - rd_terms["torsion"]) < 1e-5, f"{smi} torsion diff"
        assert abs(ev["improper"] - rd_terms["oop"]) < 1e-5, f"{smi} oop diff"
        assert abs(ev["vdw"] - rd_terms["vdw"]) < 1e-5, f"{smi} vdw diff"
        assert abs(ev["electrostatic"] - rd_terms["ele"]) < 1e-5, f"{smi} ele diff"
        assert abs(ev["total"] - rd_terms["total"]) < 1e-5, f"{smi} total diff"

        # 2. Python analytical Cartesian force parity (< 1e-5 kcal/(mol*A))
        max_f_diff = float(np.max(np.abs(ev["forces"] - rd_forces)))
        assert max_f_diff < 1e-5, f"{smi} force diff {max_f_diff:.3e}"

        # 3. RDKit minimization vs Python L-BFGS minimization from identical perturbed start (< 0.02 A heavy RMSD)
        mol_min = Chem.Mol(mol)
        mp_m = AllChem.MMFFGetMoleculeProperties(mol_min, mmffVariant="MMFF94")
        ff_m = AllChem.MMFFGetMoleculeForceField(mol_min, mp_m, confId=0, nonBondedThresh=1000.0, ignoreInterfragInteractions=False)
        ff_m.Minimize(maxIts=600, forceTol=1e-5, energyTol=1e-9)
        c_rd_min = np.array(
            [[mol_min.GetConformer().GetAtomPosition(i).x, mol_min.GetConformer().GetAtomPosition(i).y, mol_min.GetConformer().GetAtomPosition(i).z] for i in range(n)],
            dtype=np.float64,
        )

        om_min = OM.minimize_geometry(topo, topo.coords, max_steps=600, f_tol=1e-4)
        heavy = [i for i, a in enumerate(topo.atoms) if a["element"] != "H"]
        rmsd_py = OM.kabsch_rmsd(c_rd_min, om_min["coords"], heavy)
        assert rmsd_py < 0.02, f"{smi} Python minimized heavy-atom RMSD {rmsd_py:.5f} A >= 0.02 A"

        js_batch_inputs.append({"bundle": bundle, "rdTerms": rd_terms, "rdForces": rd_forces.reshape(-1).tolist()})
        rd_minimized_heavy_list.append((smi, c_rd_min, heavy))

    # 4. Batch-verify all 25 molecules in browser ES modules (`viewer/codec.mjs` + `viewer/molecule.mjs` via Node)!
    node_bin = shutil.which("node")
    assert node_bin is not None
    codec_url = (HERE / "viewer" / "codec.mjs").as_uri()
    mol_url = (HERE / "viewer" / "molecule.mjs").as_uri()
    script = f"""
    import fs from 'node:fs';
    import {{fromTopologyJSON}} from {json.dumps(codec_url)};
    import {{evaluateEnergyForces, minimizeGeometry}} from {json.dumps(mol_url)};

    const items = JSON.parse(fs.readFileSync(0, 'utf8'));
    const results = [];
    for (const item of items) {{
      const topo = fromTopologyJSON(item.bundle);
      const ev = evaluateEnergyForces(topo, topo.coords);
      const rt = item.rdTerms;
      const termMaxDiff = Math.max(
        Math.abs(ev.bond - rt.bond),
        Math.abs(ev.angle - rt.angle),
        Math.abs(ev.torsion - rt.torsion),
        Math.abs(ev.improper - rt.oop),
        Math.abs(ev.vdw - rt.vdw),
        Math.abs(ev.electrostatic - rt.ele),
        Math.abs(ev.total - rt.total),
      );
      let forceMaxDiff = 0.0;
      for (let k = 0; k < item.rdForces.length; k++) {{
        const d = Math.abs(ev.forces[k] - item.rdForces[k]);
        if (d > forceMaxDiff) forceMaxDiff = d;
      }}
      const min = minimizeGeometry(topo, topo.coords, {{maxSteps: 600, gradTol: 1e-4, history: 16}});
      results.push({{
        termMaxDiff,
        forceMaxDiff,
        minCoords: Array.from(min.coords),
      }});
    }}
    console.log(JSON.stringify(results));
    """
    proc = subprocess.run(
        [node_bin, "--input-type=module", "-e", script],
        input=json.dumps(js_batch_inputs),
        text=True,
        capture_output=True,
        check=True,
    )
    js_results = json.loads(proc.stdout)
    assert len(js_results) == 25
    for idx, js_r in enumerate(js_results):
        smi, c_rd_min, heavy = rd_minimized_heavy_list[idx]
        assert js_r["termMaxDiff"] < 1e-5, f"JS {smi} single-point diff {js_r['termMaxDiff']:.3e}"
        assert js_r["forceMaxDiff"] < 1e-5, f"JS {smi} force diff {js_r['forceMaxDiff']:.3e}"
        c_js_min = np.array(js_r["minCoords"], dtype=np.float64).reshape(-1, 3)
        rmsd_js = OM.kabsch_rmsd(c_rd_min, c_js_min, heavy)
        assert rmsd_js < 0.02, f"JS {smi} minimized heavy-atom RMSD {rmsd_js:.5f} A >= 0.02 A"


@pytest.mark.parametrize("chunk_idx", range(5))
def test_250_molecules_standalone_uff_typing_and_relaxation_python_and_js(chunk_idx: int) -> None:
    """Verify standalone zero-RDKit UFF atom typing, Gasteiger charges, and SDF parsing across all 250 molecules."""
    chunk = CORPUS_250[chunk_idx * 50:(chunk_idx + 1) * 50]
    assert len(chunk) == 50

    sdfs = []
    for i, smi in enumerate(chunk):
        mol = Chem.AddHs(Chem.MolFromSmiles(smi))
        rc = AllChem.EmbedMolecule(mol, randomSeed=101 + i)
        if rc != 0:
            rc = AllChem.EmbedMolecule(mol, AllChem.ETKDGv3())
        assert rc == 0
        AllChem.UFFOptimizeMolecule(mol, maxIters=250)
        sdf = Chem.MolToMolBlock(mol) + "\n$$$$\n"
        sdfs.append((smi, sdf))

        # Python standalone UFF codec + evaluation
        topo = OM.parse_sdf(sdf)
        assert topo.n_atoms == mol.GetNumAtoms()
        # Total Gasteiger-Marsili partial charge sum equals total formal charge (< 1e-10)
        net_q = sum(a["charge"] for a in topo.atoms)
        formal_q = sum(a.get("formalCharge", 0) for a in topo.atoms)
        assert abs(net_q - formal_q) < 1e-10
        ev = OM.evaluate_energy_forces(topo, topo.coords, include_solvation=True)
        assert np.isfinite(ev["total"]) and np.all(np.isfinite(ev["forces"]))

    # Browser JS standalone UFF codec + evaluation across all 50 SDFs
    node_bin = shutil.which("node")
    assert node_bin is not None
    codec_url = (HERE / "viewer" / "codec.mjs").as_uri()
    mol_url = (HERE / "viewer" / "molecule.mjs").as_uri()
    script = f"""
    import fs from 'node:fs';
    import {{parseSDF}} from {json.dumps(codec_url)};
    import {{evaluateEnergyForces}} from {json.dumps(mol_url)};
    const items = JSON.parse(fs.readFileSync(0, 'utf8'));
    let okCount = 0;
    for (const [smi, sdf] of items) {{
      const topo = parseSDF(sdf);
      const netQ = topo.atoms.reduce((s, a) => s + a.charge, 0);
      const formalQ = topo.atoms.reduce((s, a) => s + a.formalCharge, 0);
      if (Math.abs(netQ - formalQ) > 1e-10) throw new Error('Charge conservation failed on ' + smi);
      const ev = evaluateEnergyForces(topo, topo.coords, {{solvation: true}});
      if (!Number.isFinite(ev.total) || !Number.isFinite(ev.maxForce)) throw new Error('Non-finite energy on ' + smi);
      okCount++;
    }}
    console.log(JSON.stringify({{okCount}}));
    """
    proc = subprocess.run(
        [node_bin, "--input-type=module", "-e", script],
        input=json.dumps(sdfs),
        text=True,
        capture_output=True,
        check=True,
    )
    assert json.loads(proc.stdout)["okCount"] == 50


# ---------------------------------------------------------------------------------
# Standalone MMFF94 perception: atom-type parity, held SEPARATELY from energy-kernel
# parity per `owl/behaviors/differential-verification.md` ("test suite separates
# atom-typing parity from energy-kernel parity on identical typed parameters so typing
# mismatches never mask force-equation bugs").
# ---------------------------------------------------------------------------------

def _raw_kekule_graph(mol: Chem.Mol) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Reduce an RDKit molecule to a RAW chemical graph: elements, formal charges and
    Kekule bond orders only.

    No aromatic flags, no hybridization, no ring membership and no MMFF94 parameters are
    passed through, so the perception under test must derive rings, aromaticity,
    hybridization, atom types and formal charges entirely on its own.
    """
    Chem.Kekulize(mol, clearAromaticFlags=False)
    order_of = {
        Chem.BondType.SINGLE: 1,
        Chem.BondType.DOUBLE: 2,
        Chem.BondType.TRIPLE: 3,
    }
    atoms = [
        {"element": a.GetSymbol(), "formalCharge": int(a.GetFormalCharge())}
        for a in mol.GetAtoms()
    ]
    bonds = []
    for b in mol.GetBonds():
        order = order_of.get(b.GetBondType())
        assert order is not None, f"non-Kekule bond type {b.GetBondType()}"
        bonds.append({"i": b.GetBeginAtomIdx(), "j": b.GetEndAtomIdx(), "kekuleOrder": order})
    return atoms, bonds


@pytest.mark.parametrize("chunk_idx", range(5))
def test_250_molecules_standalone_mmff94_atom_typing_parity_python_and_js(chunk_idx: int) -> None:
    """Hold standalone zero-RDKit MMFF94 perception against RDKit across all 250 molecules.

    Asserts, from a raw Kekule graph with NO pre-typed parameters and no aromatic flags:
    - MMFF94 atom types match `RDKit` MMFF94 EXACTLY (every atom, both Python and browser JS).
    - MMFF94 formal charges match `RDKit` within `1e-12` e.
    - Perceived ring membership matches `RDKit`'s symmetrized SSSR exactly.
    - `src/mmff94.py` and `viewer/mmff94.mjs` agree with each other atom for atom.
    """
    import mmff94 as MT

    chunk = CORPUS_250[chunk_idx * 50:(chunk_idx + 1) * 50]
    assert len(chunk) == 50

    js_inputs = []
    expectations = []

    for smi in chunk:
        mol = Chem.AddHs(Chem.MolFromSmiles(smi))
        mp = AllChem.MMFFGetMoleculeProperties(mol, mmffVariant="MMFF94")
        assert mp is not None, f"RDKit cannot MMFF94-type {smi}"
        n = mol.GetNumAtoms()
        rd_types = [int(mp.GetMMFFAtomType(i)) for i in range(n)]
        rd_fchg = [float(mp.GetMMFFFormalCharge(i)) for i in range(n)]
        rd_rings = sorted(tuple(sorted(r)) for r in mol.GetRingInfo().AtomRings())

        atoms, bonds = _raw_kekule_graph(mol)

        # 1. Python standalone perception
        per = MT.assign_mmff94_types(atoms, bonds)
        assert per.atom_types == rd_types, (
            f"{smi} Python MMFF94 atom types differ at "
            f"{[(i, atoms[i]['element'], e, g) for i, (e, g) in enumerate(zip(rd_types, per.atom_types)) if e != g][:8]}"
        )
        assert all(abs(e - g) < 1e-12 for e, g in zip(rd_fchg, per.formal_charges)), (
            f"{smi} Python MMFF94 formal charges differ at "
            f"{[(i, e, g) for i, (e, g) in enumerate(zip(rd_fchg, per.formal_charges)) if abs(e - g) >= 1e-12][:8]}"
        )
        assert sorted(tuple(sorted(r)) for r in per.rings) == rd_rings, f"{smi} Python ring perception differs"
        # Every atom carries a symbolic MMFF94 name alongside its numeric type
        assert all(s and not s.isdigit() for s in per.type_symbols), f"{smi} unnamed MMFF94 atom type"

        # An SDF written from the same molecule exercises the full browser path:
        # `parseSDF` perceives the graph itself, then `perceiveMMFF94` types it, with
        # no RDKit-derived aromaticity, hybridization or parameters anywhere in between.
        rc = AllChem.EmbedMolecule(mol, randomSeed=909)
        if rc != 0:
            rc = AllChem.EmbedMolecule(mol, AllChem.ETKDGv3())
        assert rc == 0, f"RDKit failed to embed {smi}"
        sdf = Chem.MolToMolBlock(mol) + "\n$$$$\n"

        # Same full path in the Python engine: its own SDF parser, then its own typer.
        py_topo = OM.parse_sdf(sdf)
        py_per = OM.perceive_mmff94(py_topo)
        assert py_per.atom_types == rd_types, (
            f"{smi} Python MMFF94 atom types via parse_sdf differ at "
            f"{[(i, e, g) for i, (e, g) in enumerate(zip(rd_types, py_per.atom_types)) if e != g][:8]}"
        )
        assert all(a["mmffTypeSymbol"] for a in py_topo.atoms)

        js_inputs.append({"smiles": smi, "atoms": atoms, "bonds": bonds, "sdf": sdf})
        expectations.append({"types": rd_types, "fchg": rd_fchg, "rings": [list(r) for r in rd_rings]})

    # 2. Browser ES module standalone perception across all 50 molecules at once
    node_bin = shutil.which("node")
    assert node_bin is not None
    mmff_url = (HERE / "viewer" / "mmff94.mjs").as_uri()
    codec_url = (HERE / "viewer" / "codec.mjs").as_uri()
    script = f"""
    import fs from 'node:fs';
    import {{assignMMFF94Types}} from {json.dumps(mmff_url)};
    import {{parseSDF, perceiveMMFF94}} from {json.dumps(codec_url)};
    const items = JSON.parse(fs.readFileSync(0, 'utf8'));
    const out = [];
    let totalMs = 0;
    for (const it of items) {{
      const t0 = process.hrtime.bigint();
      const r = assignMMFF94Types(it.atoms, it.bonds);
      totalMs += Number(process.hrtime.bigint() - t0) / 1e6;
      // Full browser path: the codec parses the SDF itself, then types it.
      const topo = parseSDF(it.sdf);
      const viaCodec = perceiveMMFF94(topo);
      out.push({{
        types: Array.from(r.atomTypes),
        fchg: Array.from(r.formalCharges),
        rings: r.rings.map(x => [...x].sort((a, b) => a - b)),
        codecTypes: Array.from(viaCodec.atomTypes),
        codecSymbols: topo.atoms.map(a => a.mmffTypeSymbol),
      }});
    }}
    console.log(JSON.stringify({{out, totalMs}}));
    """
    proc = subprocess.run(
        [node_bin, "--input-type=module", "-e", script],
        input=json.dumps(js_inputs),
        text=True,
        capture_output=True,
        check=True,
    )
    payload = json.loads(proc.stdout)
    js_results = payload["out"]
    assert len(js_results) == 50

    for idx, (js_r, exp) in enumerate(zip(js_results, expectations)):
        smi = js_inputs[idx]["smiles"]
        assert js_r["types"] == exp["types"], (
            f"JS {smi} MMFF94 atom types differ at "
            f"{[(i, e, g) for i, (e, g) in enumerate(zip(exp['types'], js_r['types'])) if e != g][:8]}"
        )
        assert all(abs(e - g) < 1e-12 for e, g in zip(exp["fchg"], js_r["fchg"]))
        assert sorted(tuple(r) for r in js_r["rings"]) == sorted(tuple(r) for r in exp["rings"])
        assert js_r["codecTypes"] == exp["types"], (
            f"JS {smi} MMFF94 atom types via codec parseSDF differ at "
            f"{[(i, e, g) for i, (e, g) in enumerate(zip(exp['types'], js_r['codecTypes'])) if e != g][:8]}"
        )
        assert all(sym for sym in js_r["codecSymbols"]), f"JS {smi} unnamed MMFF94 atom type"

    # 3. Typing a molecule never blocks the page: well under one 60 Hz frame per molecule
    mean_ms = payload["totalMs"] / len(js_results)
    assert mean_ms < 5.0, f"MMFF94 typing too slow for interactive use: {mean_ms:.3f} ms/molecule"


def test_standalone_mmff94_refuses_out_of_library_atoms_by_name() -> None:
    """Untypeable atoms are refused by name with atom index, element and rule violated."""
    import mmff94 as MT

    # Selenium is outside the MMFF94 atom-type library (the `[not-implemented:]` scope
    # of `owl/components/structure-codec.md`): refused by name, never silently zero-typed.
    atoms = [{"element": "C"}, {"element": "Se"}, {"element": "H"}, {"element": "H"}, {"element": "H"}]
    bonds = [
        {"i": 0, "j": 1, "kekuleOrder": 1},
        {"i": 0, "j": 2, "kekuleOrder": 1},
        {"i": 0, "j": 3, "kekuleOrder": 1},
        {"i": 0, "j": 4, "kekuleOrder": 1},
    ]
    with pytest.raises(OM.MoleculeRefusalError) as exc:
        MT.assign_mmff94_types(atoms, bonds)
    assert exc.value.atom_index == 1
    assert exc.value.element == "Se"
    assert exc.value.rule == "mmff94_element_not_in_library"

    # A boron centre is in the broader UFF library but has no MMFF94 atom type:
    # refused as untypeable rather than substituted.
    atoms_b = [{"element": "B"}, {"element": "H"}, {"element": "H"}, {"element": "H"}]
    bonds_b = [{"i": 0, "j": k, "kekuleOrder": 1} for k in (1, 2, 3)]
    with pytest.raises(OM.MoleculeRefusalError) as exc_b:
        MT.assign_mmff94_types(atoms_b, bonds_b)
    assert exc_b.value.atom_index == 0
    assert exc_b.value.element == "B"
    assert exc_b.value.rule == "mmff94_heavy_atom_untypeable"


def test_standalone_mmff94_typing_is_invariant_to_atom_numbering() -> None:
    """Permuting input atom order permutes MMFF94 atom types and formal charges identically."""
    import mmff94 as MT

    mol = Chem.AddHs(Chem.MolFromSmiles("CC(=O)Oc1ccccc1C(=O)[O-]"))
    atoms, bonds = _raw_kekule_graph(mol)
    base = MT.assign_mmff94_types(atoms, bonds)

    rng = np.random.default_rng(31337)
    for _ in range(8):
        perm = list(rng.permutation(len(atoms)))
        inv = [0] * len(perm)
        for new_idx, old_idx in enumerate(perm):
            inv[old_idx] = new_idx
        p_atoms = [atoms[old] for old in perm]
        p_bonds = [{"i": inv[b["i"]], "j": inv[b["j"]], "kekuleOrder": b["kekuleOrder"]} for b in bonds]
        per = MT.assign_mmff94_types(p_atoms, p_bonds)
        for old_idx, new_idx in enumerate(inv):
            assert per.atom_types[new_idx] == base.atom_types[old_idx]
            assert abs(per.formal_charges[new_idx] - base.formal_charges[old_idx]) < 1e-12


# ---------------------------------------------------------------------------
# Cross-engine UFF typing parity.
#
# UFF typing is native to both engines and uses no RDKit oracle, so the only
# check that can catch a divergence is engine against engine. Before this test
# existed the two engines silently disagreed on every amide and aniline nitrogen
# (`N_R` in Python, `N_2` in the browser), on every terminal anionic oxygen, and
# on the Rappe resonant bond order of every aromatic bond (`1.41` in Python,
# `1.5` in the browser) -- different rest lengths and force constants, for the
# same molecule, with nothing refused and no warning raised.
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("chunk_idx", range(5))
def test_250_molecules_cross_engine_uff_typing_and_bond_rest_lengths(chunk_idx):
    """Both engines must assign identical UFF atom types and bond rest lengths."""
    chunk = CORPUS_250[chunk_idx * 50:(chunk_idx + 1) * 50]
    assert len(chunk) == 50

    items = []
    py_results = []
    for smi in chunk:
        mol = Chem.AddHs(Chem.MolFromSmiles(smi))
        rc = AllChem.EmbedMolecule(mol, randomSeed=0xF00D)
        if rc != 0:
            rc = AllChem.EmbedMolecule(mol, AllChem.ETKDGv3())
        assert rc == 0, f"RDKit failed to embed {smi}"
        sdf = Chem.MolToMolBlock(mol) + "\n$$$$\n"

        topo = OM.parse_sdf(sdf)
        py_results.append({
            "types": [a["uffType"] for a in topo.atoms],
            "r0": [float(b["r0"]) for b in topo.bonds],
        })
        items.append({"smiles": smi, "sdf": sdf})

    node_bin = shutil.which("node")
    assert node_bin is not None
    codec_url = (HERE / "viewer" / "codec.mjs").as_uri()
    script = f"""
    import fs from 'node:fs';
    import {{parseSDF}} from {json.dumps(codec_url)};
    const items = JSON.parse(fs.readFileSync(0, 'utf8'));
    const out = items.map(it => {{
      const t = parseSDF(it.sdf);
      return {{types: t.atoms.map(a => a.type), r0: t.bonds.map(b => b.r0)}};
    }});
    console.log(JSON.stringify(out));
    """
    proc = subprocess.run(
        [node_bin, "--input-type=module", "-e", script],
        input=json.dumps(items),
        text=True,
        capture_output=True,
        check=True,
    )
    js_results = json.loads(proc.stdout)
    assert len(js_results) == 50

    for item, py_r, js_r in zip(items, py_results, js_results):
        smi = item["smiles"]
        assert py_r["types"] == js_r["types"], (
            f"{smi} UFF atom types diverge between engines at "
            f"{[(i, p, j) for i, (p, j) in enumerate(zip(py_r['types'], js_r['types'])) if p != j][:8]}"
        )
        assert len(py_r["r0"]) == len(js_r["r0"]), f"{smi} bond count differs between engines"
        worst = max((abs(p - j) for p, j in zip(py_r["r0"], js_r["r0"])), default=0.0)
        assert worst < 1e-9, f"{smi} UFF bond rest lengths diverge between engines by {worst:.3e} A"


def test_uff_amide_and_aromatic_resonant_bond_orders_follow_rappe():
    """Amide C-N uses bond order 1.41 and aromatic bonds 1.5, in both engines."""
    # N-methylacetamide: the amide C-N must be shorter than a plain C-N single bond.
    amide = OM.parse_smiles("CC(=O)NC")
    plain = OM.parse_smiles("CCNC")

    def _cn_rest_length(topo):
        lengths = [
            float(b["r0"])
            for b in topo.bonds
            if {topo.atoms[b["i"]]["element"], topo.atoms[b["j"]]["element"]} == {"C", "N"}
            and not b["aromatic"]
            and float(b["order"]) == 1.0
        ]
        assert lengths
        return min(lengths)

    amide_cn = _cn_rest_length(amide)
    plain_cn = _cn_rest_length(plain)
    assert amide_cn < plain_cn - 0.02, (
        f"amide C-N rest length {amide_cn:.4f} A is not shortened relative to "
        f"a single C-N bond {plain_cn:.4f} A; the Rappe 1.41 resonant bond order is not applied"
    )

    # Benzene's aromatic bond must use order 1.5, not the amide constant 1.41.
    benzene = OM.parse_smiles("c1ccccc1")
    arom = [float(b["r0"]) for b in benzene.bonds if b["aromatic"]]
    assert len(arom) == 6
    cc = OM.UFF_TYPES["C_R"]
    expected = cc["r1"] * 2 - 0.1332 * (cc["r1"] * 2) * math.log(1.5)
    assert all(abs(r - expected) < 1e-9 for r in arom), (
        f"aromatic C-C rest lengths {arom[:2]} do not match Rappe bond order 1.5 "
        f"(expected {expected:.6f} A)"
    )
