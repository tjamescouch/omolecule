"""Reference Python molecular mechanics, codec, conformer ensemble, and dynamics engine.

Every potential energy term and Cartesian force derivative (-dE/dx, -dE/dy, -dE/dz)
is computed exclusively by `src/_potentials_gen.py` lowered from `sel/potentials.sel`
via `sel2metal` C++20 symbolic SSA autodiff. Zero force derivatives are hand-coded,
and `rdkit` is never imported at runtime (reserved strictly for `tests/` oracles).
"""
from __future__ import annotations

import base64
import json
import math
from dataclasses import dataclass, field
from typing import Any

import numpy as np
from scipy.optimize import minimize

import _potentials_gen as P

KB_KCAL = 0.001987204259  # kcal / (mol * K)
ACCEL_CONV = 0.0004184    # 1 kcal/(mol*A*amu) in A/fs^2
MDYNE_A_TO_KCAL = 143.9325
DEG2RAD = math.pi / 180.0
RAD2DEG = 180.0 / math.pi
GB_PREFAC_WATER = -0.5 * (1.0 - 1.0 / 78.5)
SASA_GAMMA_KCAL_A2 = 0.0054
SASA_PROBE_A = 1.4
SASA_OVERLAP_COEFF = 0.12
SASA_SIGMA_SCALE = 0.72


class MoleculeRefusalError(ValueError):
    """Named refusal diagnostic naming atom index, element, and rule violated."""

    def __init__(self, message: str, *, atom_index: int | None = None, element: str | None = None, rule: str = "valence_or_syntax"):
        super().__init__(message)
        self.atom_index = atom_index
        self.element = element
        self.rule = rule


ELEMENTS: dict[str, dict[str, Any]] = {
    "H":  {"z": 1,  "mass": 1.00794,  "rcov": 0.31, "rvdw": 1.20, "valences": [1],       "born": 1.25, "peoe": {"sp3": (7.17, 6.24, -0.56)}},
    "B":  {"z": 5,  "mass": 10.811,   "rcov": 0.84, "rvdw": 1.92, "valences": [3, 4],    "born": 1.80, "peoe": {"sp3": (5.98, 6.82, 1.60), "sp2": (6.42, 7.12, 1.70)}},
    "C":  {"z": 6,  "mass": 12.0107,  "rcov": 0.76, "rvdw": 1.70, "valences": [4],       "born": 1.90, "peoe": {"sp3": (7.98, 9.18, 1.88), "sp2": (8.79, 9.32, 1.51), "sp": (10.39, 9.45, 0.73)}},
    "N":  {"z": 7,  "mass": 14.0067,  "rcov": 0.71, "rvdw": 1.55, "valences": [3, 4, 5], "born": 1.65, "peoe": {"sp3": (11.54, 10.82, 1.36), "sp2": (12.87, 11.15, 0.85), "sp": (15.68, 11.70, -0.27)}},
    "O":  {"z": 8,  "mass": 15.9994,  "rcov": 0.66, "rvdw": 1.52, "valences": [2, 1, 3], "born": 1.55, "peoe": {"sp3": (14.18, 12.92, 1.39), "sp2": (17.07, 13.79, 0.47)}},
    "F":  {"z": 9,  "mass": 18.9984,  "rcov": 0.57, "rvdw": 1.47, "valences": [1],       "born": 1.50, "peoe": {"sp3": (14.66, 13.85, 2.31)}},
    "Si": {"z": 14, "mass": 28.0855,  "rcov": 1.11, "rvdw": 2.10, "valences": [4],       "born": 2.10, "peoe": {"sp3": (7.30, 6.56, 0.65)}},
    "P":  {"z": 15, "mass": 30.97376, "rcov": 1.07, "rvdw": 1.80, "valences": [3, 5, 4], "born": 1.95, "peoe": {"sp3": (8.90, 8.24, 0.96), "sp2": (9.65, 8.48, 0.88)}},
    "S":  {"z": 16, "mass": 32.065,   "rcov": 1.05, "rvdw": 1.80, "valences": [2, 4, 6], "born": 1.90, "peoe": {"sp3": (10.14, 9.13, 1.38), "sp2": (10.88, 9.49, 1.33)}},
    "Cl": {"z": 17, "mass": 35.453,   "rcov": 1.02, "rvdw": 1.75, "valences": [1],       "born": 1.80, "peoe": {"sp3": (11.00, 9.69, 1.35)}},
    "Br": {"z": 35, "mass": 79.904,   "rcov": 1.20, "rvdw": 1.85, "valences": [1],       "born": 1.95, "peoe": {"sp3": (10.08, 8.47, 1.16)}},
    "I":  {"z": 53, "mass": 126.9045, "rcov": 1.39, "rvdw": 1.98, "valences": [1],       "born": 2.10, "peoe": {"sp3": (9.90, 7.96, 0.96)}},
    "Na": {"z": 11, "mass": 22.9897,  "rcov": 1.66, "rvdw": 2.27, "valences": [0, 1],    "born": 1.70, "peoe": {"sp3": (2.85, 4.10, 0.40)}},
    "K":  {"z": 19, "mass": 39.0983,  "rcov": 2.03, "rvdw": 2.75, "valences": [0, 1],    "born": 2.00, "peoe": {"sp3": (2.42, 3.60, 0.35)}},
    "Mg": {"z": 12, "mass": 24.305,   "rcov": 1.41, "rvdw": 1.73, "valences": [0, 2],    "born": 1.55, "peoe": {"sp3": (3.75, 5.10, 0.70)}},
    "Ca": {"z": 20, "mass": 40.078,   "rcov": 1.76, "rvdw": 2.31, "valences": [0, 2],    "born": 1.85, "peoe": {"sp3": (3.10, 4.40, 0.55)}},
    "Zn": {"z": 30, "mass": 65.38,    "rcov": 1.22, "rvdw": 1.39, "valences": [0, 2],    "born": 1.45, "peoe": {"sp3": (4.45, 5.90, 0.85)}},
}

UFF_TYPES: dict[str, dict[str, Any]] = {
    "H_":    {"r1": 0.354, "theta0": 180.0,  "x1": 2.886, "D1": 0.044, "Z1": 0.712, "V": 0.0,   "U": 0.0,  "chi": 4.528, "hyb": "s"},
    "B_3":   {"r1": 0.838, "theta0": 109.47, "x1": 4.083, "D1": 0.180, "Z1": 1.755, "V": 1.0,   "U": 0.0,  "chi": 4.290, "hyb": "sp3"},
    "B_2":   {"r1": 0.828, "theta0": 120.0,  "x1": 4.083, "D1": 0.180, "Z1": 1.755, "V": 0.0,   "U": 2.0,  "chi": 4.290, "hyb": "sp2"},
    "C_3":   {"r1": 0.757, "theta0": 109.47, "x1": 3.851, "D1": 0.105, "Z1": 1.912, "V": 2.119, "U": 2.0,  "chi": 5.343, "hyb": "sp3"},
    "C_R":   {"r1": 0.729, "theta0": 120.0,  "x1": 3.851, "D1": 0.105, "Z1": 1.912, "V": 0.0,   "U": 2.0,  "chi": 5.343, "hyb": "aromatic"},
    "C_2":   {"r1": 0.732, "theta0": 120.0,  "x1": 3.851, "D1": 0.105, "Z1": 1.912, "V": 0.0,   "U": 2.0,  "chi": 5.343, "hyb": "sp2"},
    "C_1":   {"r1": 0.706, "theta0": 180.0,  "x1": 3.851, "D1": 0.105, "Z1": 1.912, "V": 0.0,   "U": 0.0,  "chi": 5.343, "hyb": "sp"},
    "N_3":   {"r1": 0.700, "theta0": 106.7,  "x1": 3.660, "D1": 0.069, "Z1": 2.544, "V": 0.450, "U": 2.0,  "chi": 6.899, "hyb": "sp3"},
    "N_R":   {"r1": 0.699, "theta0": 120.0,  "x1": 3.660, "D1": 0.069, "Z1": 2.544, "V": 0.0,   "U": 2.0,  "chi": 6.899, "hyb": "aromatic"},
    "N_2":   {"r1": 0.685, "theta0": 111.2,  "x1": 3.660, "D1": 0.069, "Z1": 2.544, "V": 0.0,   "U": 2.0,  "chi": 6.899, "hyb": "sp2"},
    "N_1":   {"r1": 0.656, "theta0": 180.0,  "x1": 3.660, "D1": 0.069, "Z1": 2.544, "V": 0.0,   "U": 0.0,  "chi": 6.899, "hyb": "sp"},
    "O_3":   {"r1": 0.658, "theta0": 104.51, "x1": 3.500, "D1": 0.060, "Z1": 2.300, "V": 0.018, "U": 2.0,  "chi": 8.741, "hyb": "sp3"},
    "O_R":   {"r1": 0.680, "theta0": 110.0,  "x1": 3.500, "D1": 0.060, "Z1": 2.300, "V": 0.0,   "U": 2.0,  "chi": 8.741, "hyb": "aromatic"},
    "O_2":   {"r1": 0.634, "theta0": 120.0,  "x1": 3.500, "D1": 0.060, "Z1": 2.300, "V": 0.0,   "U": 2.0,  "chi": 8.741, "hyb": "sp2"},
    "O_1":   {"r1": 0.639, "theta0": 180.0,  "x1": 3.500, "D1": 0.060, "Z1": 2.300, "V": 0.0,   "U": 0.0,  "chi": 8.741, "hyb": "sp"},
    "F_":    {"r1": 0.668, "theta0": 180.0,  "x1": 3.364, "D1": 0.050, "Z1": 1.735, "V": 0.0,   "U": 0.0,  "chi": 10.874,"hyb": "sp3"},
    "Si3":   {"r1": 1.117, "theta0": 109.47, "x1": 4.295, "D1": 0.402, "Z1": 2.323, "V": 1.225, "U": 1.25, "chi": 4.168, "hyb": "sp3"},
    "P_3_3": {"r1": 1.056, "theta0": 93.8,   "x1": 4.147, "D1": 0.305, "Z1": 2.863, "V": 2.400, "U": 1.25, "chi": 5.463, "hyb": "sp3"},
    "P_3_5": {"r1": 1.056, "theta0": 109.47, "x1": 4.147, "D1": 0.305, "Z1": 2.863, "V": 2.400, "U": 1.25, "chi": 5.463, "hyb": "sp3"},
    "S_3_2": {"r1": 1.064, "theta0": 92.1,   "x1": 4.035, "D1": 0.274, "Z1": 2.703, "V": 0.484, "U": 1.25, "chi": 6.928, "hyb": "sp3"},
    "S_3_4": {"r1": 1.049, "theta0": 103.2,  "x1": 4.035, "D1": 0.274, "Z1": 2.703, "V": 0.484, "U": 1.25, "chi": 6.928, "hyb": "sp3"},
    "S_3_6": {"r1": 1.027, "theta0": 109.47, "x1": 4.035, "D1": 0.274, "Z1": 2.703, "V": 0.484, "U": 1.25, "chi": 6.928, "hyb": "sp3"},
    "S_R":   {"r1": 1.032, "theta0": 92.2,   "x1": 4.035, "D1": 0.274, "Z1": 2.703, "V": 0.0,   "U": 1.25, "chi": 6.928, "hyb": "aromatic"},
    "S_2":   {"r1": 0.854, "theta0": 120.0,  "x1": 4.035, "D1": 0.274, "Z1": 2.703, "V": 0.0,   "U": 1.25, "chi": 6.928, "hyb": "sp2"},
    "Cl":    {"r1": 1.044, "theta0": 180.0,  "x1": 3.947, "D1": 0.227, "Z1": 2.348, "V": 0.0,   "U": 0.0,  "chi": 8.564, "hyb": "sp3"},
    "Br":    {"r1": 1.218, "theta0": 180.0,  "x1": 4.189, "D1": 0.251, "Z1": 2.519, "V": 0.0,   "U": 0.0,  "chi": 7.790, "hyb": "sp3"},
    "I_":    {"r1": 1.382, "theta0": 180.0,  "x1": 4.500, "D1": 0.339, "Z1": 2.650, "V": 0.0,   "U": 0.0,  "chi": 6.822, "hyb": "sp3"},
}


def _norm_element(sym: str, atom_index: int = 0) -> str:
    clean = (sym or "").strip()
    if not clean:
        raise MoleculeRefusalError(f"Atom {atom_index}: missing element symbol", atom_index=atom_index, element=sym, rule="missing_element")
    norm = clean[0].upper() + clean[1:].lower()
    if norm not in ELEMENTS:
        raise MoleculeRefusalError(
            f"Atom {atom_index} ({clean}): unsupported element '{clean}' outside organic/bio-inorganic parameter tables",
            atom_index=atom_index,
            element=clean,
            rule="unsupported_element",
        )
    return norm


@dataclass
class Topology:
    name: str
    force_field: str
    atoms: list[dict[str, Any]]
    bonds: list[dict[str, Any]]
    angles: list[dict[str, Any]]
    torsions: list[dict[str, Any]]
    impropers: list[dict[str, Any]]
    nonbonded_pairs: list[dict[str, Any]]
    coords: np.ndarray
    rotatable_bonds: list[dict[str, Any]] = field(default_factory=list)
    chiral_centers: list[dict[str, Any]] = field(default_factory=list)
    ez_stereo_bonds: list[dict[str, Any]] = field(default_factory=list)
    _cache: dict[str, Any] = field(default_factory=dict, repr=False)

    @property
    def n_atoms(self) -> int:
        return len(self.atoms)


def _prepare_arrays(topo: Topology) -> dict[str, Any]:
    if topo._cache:
        return topo._cache
    c: dict[str, Any] = {}
    if topo.bonds:
        b = np.array([[x["i"], x["j"], x["kb"], x["r0"], x.get("cs", 0.0)] for x in topo.bonds], dtype=np.float64)
        c["bi"], c["bj"], c["b_par"] = b[:, 0].astype(int), b[:, 1].astype(int), b[:, 2:]
    uff_angs = [a for a in topo.angles if a.get("mode") == "uff"]
    mmff_angs = [a for a in topo.angles if a.get("mode") != "uff"]
    if uff_angs:
        ua = np.array([[x["i"], x["j"], x["k"], x["ka"], x["c0"], x["c1"], x["c2"], x.get("c3", 0.0), x.get("c4", 0.0)] for x in uff_angs], dtype=np.float64)
        c["uai"], c["uaj"], c["uak"], c["ua_par"] = ua[:, 0].astype(int), ua[:, 1].astype(int), ua[:, 2].astype(int), ua[:, 3:]
    if mmff_angs:
        ma = np.array([
            [x["i"], x["j"], x["k"], x["ka"], x["th0Deg"], x["cb"], x["isLin"], x["kbaIJ"], x["kbaKJ"], x["r0IJ"], x["r0KJ"], x["sbScale"]]
            for x in mmff_angs
        ], dtype=np.float64)
        c["mai"], c["maj"], c["mak"], c["ma_par"] = ma[:, 0].astype(int), ma[:, 1].astype(int), ma[:, 2].astype(int), ma[:, 3:]
    if topo.torsions:
        t = np.array([[x["i"], x["j"], x["k"], x["l"], x.get("v1", 0.0), x.get("v2", 0.0), x.get("v3", 0.0), x.get("v6", 0.0)] for x in topo.torsions], dtype=np.float64)
        c["ti"], c["tj"], c["tk"], c["tl"], c["t_par"] = t[:, 0].astype(int), t[:, 1].astype(int), t[:, 2].astype(int), t[:, 3].astype(int), t[:, 4:]
    if topo.impropers:
        o = np.array([[x["i"], x["j"], x["k"], x["l"], x["koop"]] for x in topo.impropers], dtype=np.float64)
        c["oi"], c["oj"], c["ok"], c["ol"], c["o_par"] = o[:, 0].astype(int), o[:, 1].astype(int), o[:, 2].astype(int), o[:, 3].astype(int), o[:, 4]
    if topo.nonbonded_pairs:
        nb = np.array([
            [x["i"], x["k"], x["rStar"], x["eps"], x.get("vdwMode", 0.0), x["qProd"], x.get("scale14", 1.0), x.get("diel", 1.0), x.get("delta", 0.05)]
            for x in topo.nonbonded_pairs
        ], dtype=np.float64)
        c["ni"], c["nk"], c["nb_par"] = nb[:, 0].astype(int), nb[:, 1].astype(int), nb[:, 2:]
    charges = np.array([a.get("charge", 0.0) for a in topo.atoms], dtype=np.float64)
    born = np.array([a.get("bornRadius", ELEMENTS[a["element"]]["born"]) for a in topo.atoms], dtype=np.float64)
    c["charges"], c["born"] = charges, born
    n = topo.n_atoms
    gi, gk = np.triu_indices(n, k=1)
    c["gi"], c["gk"] = gi, gk
    c["gq"] = charges[gi] * charges[gk]
    c["gri"], c["grk"] = born[gi], born[gk]
    rvdw = np.array([a.get("rvdw", ELEMENTS[a["element"]]["rvdw"]) for a in topo.atoms], dtype=np.float64)
    r_solv = rvdw + SASA_PROBE_A
    c["sasa_self"] = float(np.sum(SASA_GAMMA_KCAL_A2 * 4.0 * math.pi * (r_solv * r_solv)))
    c["sasa_w"] = SASA_GAMMA_KCAL_A2 * SASA_OVERLAP_COEFF * math.pi * (r_solv[gi] * r_solv[gk])
    c["sasa_inv_s2"] = 1.0 / np.maximum(1e-12, (SASA_SIGMA_SCALE * (r_solv[gi] + r_solv[gk])) ** 2)
    topo._cache = c
    return c


def from_topology_json(obj: dict[str, Any]) -> Topology:
    atoms = []
    for idx, a in enumerate(obj["atoms"]):
        el = _norm_element(a["element"], idx)
        info = ELEMENTS[el]
        atoms.append({
            "index": idx,
            "element": el,
            "z": info["z"],
            "mass": info["mass"],
            "formalCharge": int(a.get("formalCharge", 0)),
            "uffType": a.get("uffType", a.get("mmffType", el)),
            "hybridization": a.get("hybridization", "sp3"),
            "charge": float(a.get("charge", 0.0)),
            "bornRadius": float(a.get("bornRadius", info["born"])),
            "rvdw": info["rvdw"],
            "rcov": info["rcov"],
        })
    ff = obj.get("forceField", "MMFF94")
    bonds = [
        {
            "i": int(b["i"]), "j": int(b["j"]),
            "order": float(b.get("order", 1.0)),
            "aromatic": bool(b.get("aromatic", False)),
            "kb": float(b["kb"]), "r0": float(b["r0"]),
            "cs": float(b.get("cs", -2.0 if ff == "MMFF94" else 0.0)),
        }
        for b in obj.get("bonds", [])
    ]
    angles = []
    for ag in obj.get("angles", []):
        if ag.get("mode") == "uff":
            angles.append({
                "mode": "uff", "i": int(ag["i"]), "j": int(ag["j"]), "k": int(ag["k"]),
                "ka": float(ag["ka"]), "c0": float(ag["c0"]), "c1": float(ag["c1"]),
                "c2": float(ag["c2"]), "c3": float(ag.get("c3", 0.0)), "c4": float(ag.get("c4", 0.0)),
            })
        else:
            angles.append({
                "mode": "mmff", "i": int(ag["i"]), "j": int(ag["j"]), "k": int(ag["k"]),
                "ka": float(ag["ka"]),
                "th0Deg": float(ag.get("th0Deg", ag.get("th0_deg", 109.5))),
                "cb": float(ag.get("cb", -0.4 * DEG2RAD)),
                "isLin": float(ag.get("isLin", ag.get("is_lin", 0.0))),
                "kbaIJ": float(ag.get("kbaIJ", ag.get("kba_ij", 0.0))),
                "kbaKJ": float(ag.get("kbaKJ", ag.get("kba_kj", 0.0))),
                "r0IJ": float(ag.get("r0IJ", ag.get("r0_ij", 1.5))),
                "r0KJ": float(ag.get("r0KJ", ag.get("r0_kj", 1.5))),
                "sbScale": float(ag.get("sbScale", ag.get("sb_scale", MDYNE_A_TO_KCAL * DEG2RAD))),
            })
    torsions = [
        {
            "i": int(t["i"]), "j": int(t["j"]), "k": int(t["k"]), "l": int(t["l"]),
            "v1": float(t.get("v1", 0.0)), "v2": float(t.get("v2", 0.0)),
            "v3": float(t.get("v3", 0.0)), "v6": float(t.get("v6", 0.0)),
        }
        for t in obj.get("torsions", [])
    ]
    impropers = [
        {"i": int(o["i"]), "j": int(o["j"]), "k": int(o["k"]), "l": int(o["l"]), "koop": float(o["koop"])}
        for o in obj.get("impropers", [])
    ]
    nb_pairs = [
        {
            "i": int(p["i"]), "k": int(p["k"]),
            "rStar": float(p.get("rStar", p.get("r_star", 3.5))),
            "eps": float(p.get("eps", 0.0)),
            "vdwMode": float(p.get("vdwMode", 0.0 if ff == "MMFF94" else 1.0)),
            "qProd": float(p.get("qProd", atoms[int(p["i"])]["charge"] * atoms[int(p["k"])]["charge"])),
            "scale14": float(p.get("scale14", 1.0)),
            "diel": float(p.get("diel", 1.0)),
            "delta": float(p.get("delta", 0.05)),
        }
        for p in obj.get("nonbondedPairs", [])
    ]
    coords = np.asarray(obj.get("coords", np.zeros((len(atoms), 3))), dtype=np.float64).reshape(len(atoms), 3)
    topo = Topology(
        name=obj.get("name", "molecule"),
        force_field=ff,
        atoms=atoms,
        bonds=bonds,
        angles=angles,
        torsions=torsions,
        impropers=impropers,
        nonbonded_pairs=nb_pairs,
        coords=coords,
    )
    topo.rotatable_bonds = detect_rotatable_bonds(topo)
    return topo


def topology_to_json(topo: Topology) -> dict[str, Any]:
    return {
        "name": topo.name,
        "forceField": topo.force_field,
        "atoms": topo.atoms,
        "bonds": topo.bonds,
        "angles": topo.angles,
        "torsions": topo.torsions,
        "impropers": topo.impropers,
        "nonbondedPairs": topo.nonbonded_pairs,
        "coords": topo.coords.reshape(-1).tolist(),
    }


def evaluate_energy_forces(
    topo: Topology,
    coords: np.ndarray,
    *,
    include_solvation: bool = False,
    include_sasa: bool = False,
    solvent_dielectric: float = 78.5,
    soft_r: float = 0.0,
    diel: float | None = None,
) -> dict[str, Any]:
    n = topo.n_atoms
    X = np.asarray(coords, dtype=np.float64).reshape(n, 3)
    c = _prepare_arrays(topo)
    grad = np.zeros((n, 3), dtype=np.float64)
    strain = np.zeros(n, dtype=np.float64)

    e_bond = e_angle = e_torsion = e_improper = e_vdw = e_ele = e_solv = 0.0

    if "bi" in c:
        bi, bj, bp = c["bi"], c["bj"], c["b_par"]
        eb, gbx, gby, gbz = P.bond_eg(X[bi, 0], X[bi, 1], X[bi, 2], X[bj, 0], X[bj, 1], X[bj, 2], bp[:, 0], bp[:, 1], bp[:, 2])
        e_bond = float(np.sum(eb))
        gb = np.stack([gbx, gby, gbz], axis=1)
        np.add.at(grad, bi, gb)
        np.add.at(grad, bj, -gb)
        np.add.at(strain, bi, 0.5 * eb)
        np.add.at(strain, bj, 0.5 * eb)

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
        np.add.at(strain, ai, 0.25 * ao[0])
        np.add.at(strain, aj, 0.50 * ao[0])
        np.add.at(strain, ak, 0.25 * ao[0])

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
        np.add.at(strain, ai, 0.25 * ao[0])
        np.add.at(strain, aj, 0.50 * ao[0])
        np.add.at(strain, ak, 0.25 * ao[0])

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
        np.add.at(strain, ti, 0.15 * to[0])
        np.add.at(strain, tj, 0.35 * to[0])
        np.add.at(strain, tk, 0.35 * to[0])
        np.add.at(strain, tl, 0.15 * to[0])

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
        np.add.at(strain, oj, oo[0])

    if "ni" in c:
        ni, nk, npa = c["ni"], c["nk"], c["nb_par"]
        ev, gvx, gvy, gvz = P.vdw_eg(X[ni, 0], X[ni, 1], X[ni, 2], X[nk, 0], X[nk, 1], X[nk, 2], npa[:, 0], npa[:, 1], npa[:, 2], soft_r)
        e_vdw = float(np.sum(ev))
        gv = np.stack([gvx, gvy, gvz], axis=1)
        np.add.at(grad, ni, gv)
        np.add.at(grad, nk, -gv)

        d_use = npa[:, 5] if diel is None else diel
        ee, gex, gey, gez = P.ele_eg(X[ni, 0], X[ni, 1], X[ni, 2], X[nk, 0], X[nk, 1], X[nk, 2], npa[:, 3], npa[:, 4], d_use, npa[:, 6], soft_r)
        e_ele = float(np.sum(ee))
        ge = np.stack([gex, gey, gez], axis=1)
        np.add.at(grad, ni, ge)
        np.add.at(grad, nk, -ge)

    e_gb = e_sasa = 0.0
    if include_solvation:
        q = c["charges"]
        born = c["born"]
        gb_pref = -0.5 * (1.0 - 1.0 / solvent_dielectric)
        e_self = float(np.sum(gb_pref * (3320716.0 / 10000.0) * (q * q) / born))
        gi, gk = c["gi"], c["gk"]
        if len(gi) > 0:
            egb, ggx, ggy, ggz = P.gb_pair_eg(
                X[gi, 0], X[gi, 1], X[gi, 2], X[gk, 0], X[gk, 1], X[gk, 2],
                c["gq"], c["gri"], c["grk"], 2.0 * gb_pref,
            )
            e_gb = e_self + float(np.sum(egb))
            gg = np.stack([ggx, ggy, ggz], axis=1)
            np.add.at(grad, gi, gg)
            np.add.at(grad, gk, -gg)
        else:
            e_gb = e_self

    if include_sasa:
        gi, gk = c["gi"], c["gk"]
        if len(gi) > 0:
            es, gsx, gsy, gsz = P.sasa_pair_eg(
                X[gi, 0], X[gi, 1], X[gi, 2], X[gk, 0], X[gk, 1], X[gk, 2],
                c["sasa_w"], c["sasa_inv_s2"],
            )
            e_sasa = c["sasa_self"] + float(np.sum(es))
            gs = np.stack([gsx, gsy, gsz], axis=1)
            np.add.at(grad, gi, gs)
            np.add.at(grad, gk, -gs)
        else:
            e_sasa = c["sasa_self"]

    e_solv = e_gb + e_sasa
    total = e_bond + e_angle + e_torsion + e_improper + e_vdw + e_ele + e_solv
    return {
        "total": total,
        "bond": e_bond,
        "angle": e_angle,
        "torsion": e_torsion,
        "improper": e_improper,
        "vdw": e_vdw,
        "electrostatic": e_ele,
        "solvation": e_solv,
        "polar_solvation": e_gb,
        "sasa": e_sasa,
        "atom_strain": strain,
        "forces": -grad,
        "grad": grad,
    }


# ---------------- CODEC: SMILES, SDF (V2000/V3000), XYZ, UFF + PEOE, 3D EMBEDDER ----------------

def _find_small_rings(n: int, bonds: list[dict[str, Any]]) -> list[list[int]]:
    adj = [[] for _ in range(n)]
    for b in bonds:
        adj[b["i"]].append(b["j"])
        adj[b["j"]].append(b["i"])
    rings_map: dict[tuple[int, ...], list[int]] = {}
    for b in bonds:
        u, v = b["i"], b["j"]
        q = [(u, [u])]
        while q:
            cur, path = q.pop(0)
            if len(path) > 7:
                continue
            for nxt in adj[cur]:
                if cur == u and nxt == v:
                    continue
                if nxt == v and len(path) >= 3:
                    cyc = path[:]
                    key = tuple(sorted(cyc))
                    if key not in rings_map:
                        rings_map[key] = cyc
                    break
                if nxt not in path and len(path) < 7:
                    q.append((nxt, path + [nxt]))
    return list(rings_map.values())


def _compute_gasteiger_charges(atoms: list[dict[str, Any]], bonds: list[dict[str, Any]], hybs: list[str]) -> np.ndarray:
    """Permutation-invariant Gasteiger-Marsili PEOE partial charges (sorted per-atom edge summation)."""
    n = len(atoms)
    q = np.array([float(a.get("formalCharge", 0)) for a in atoms], dtype=np.float64)
    abc = []
    for i, a in enumerate(atoms):
        ptab = ELEMENTS[a["element"]]["peoe"]
        h = hybs[i]
        if h == "sp" and "sp" in ptab:
            p = ptab["sp"]
        elif h in ("sp2", "aromatic") and "sp2" in ptab:
            p = ptab["sp2"]
        else:
            p = ptab["sp3"]
        abc.append((p[0], p[1], p[2], p[0] + p[1] + p[2]))
    damp = 1.0
    for _ in range(6):
        damp *= 0.5
        chi = np.array([abc[i][0] + abc[i][1] * q[i] + abc[i][2] * q[i] * q[i] for i in range(n)], dtype=np.float64)
        contribs: list[list[float]] = [[] for _ in range(n)]
        for b in bonds:
            i, j = b["i"], b["j"]
            if abs(chi[i] - chi[j]) < 1e-15:
                continue
            if chi[i] > chi[j]:
                denom = 20.02 if atoms[j]["element"] == "H" else abc[j][3]
            else:
                denom = 20.02 if atoms[i]["element"] == "H" else abc[i][3]
            dq = damp * (chi[j] - chi[i]) / denom
            contribs[i].append(dq)
            contribs[j].append(-dq)
        for i in range(n):
            contribs[i].sort()
            q[i] += math.fsum(contribs[i])
    return q


def detect_rotatable_bonds(topo: Topology) -> list[dict[str, Any]]:
    n = topo.n_atoms
    adj = [[] for _ in range(n)]
    for idx, b in enumerate(topo.bonds):
        adj[b["i"]].append((b["j"], idx))
        adj[b["j"]].append((b["i"], idx))
    rings = _find_small_rings(n, topo.bonds)
    ring_edges = set()
    for r in rings:
        for k in range(len(r)):
            u, v = r[k], r[(k + 1) % len(r)]
            ring_edges.add((min(u, v), max(u, v)))
    rot = []
    for idx, b in enumerate(topo.bonds):
        u, v = b["i"], b["j"]
        if b.get("aromatic") or round(b.get("order", 1)) != 1:
            continue
        if (min(u, v), max(u, v)) in ring_edges:
            continue
        if topo.atoms[u]["element"] == "H" or topo.atoms[v]["element"] == "H":
            continue
        u_heavy = [x for x, _ in adj[u] if x != v and topo.atoms[x]["element"] != "H"]
        v_heavy = [x for x, _ in adj[v] if x != u and topo.atoms[x]["element"] != "H"]
        if not u_heavy or not v_heavy:
            continue
        # BFS downstream from v excluding u
        seen = {u, v}
        queue = [v]
        moving = []
        while queue:
            cur = queue.pop(0)
            for nxt, _ in adj[cur]:
                if nxt not in seen:
                    seen.add(nxt)
                    moving.append(nxt)
                    queue.append(nxt)
        rot.append({
            "bondIndex": idx,
            "i": min(u_heavy),
            "j": u,
            "k": v,
            "l": min(v_heavy),
            "movingAtoms": moving,
        })
    return rot


def build_uff_topology(
    raw_atoms: list[dict[str, Any]],
    raw_bonds: list[dict[str, Any]],
    coords: np.ndarray | None = None,
    *,
    name: str = "molecule",
    chiral_centers: list[dict[str, Any]] | None = None,
    ez_bonds: list[dict[str, Any]] | None = None,
    seed: int = 42,
) -> Topology:
    n = len(raw_atoms)
    if n == 0:
        raise MoleculeRefusalError("Empty molecular graph", atom_index=0, element="", rule="empty_graph")
    adj = [[] for _ in range(n)]
    val_sum = [0.0] * n
    max_order = [1.0] * n
    has_arom = [False] * n
    for b in raw_bonds:
        i, j = int(b["i"]), int(b["j"])
        order = float(b.get("order", 1.0))
        arom = bool(b.get("aromatic", False))
        bo = 1.5 if arom else order
        adj[i].append((j, bo, arom))
        adj[j].append((i, bo, arom))
        val_sum[i] += bo
        val_sum[j] += bo
        max_order[i] = max(max_order[i], bo)
        max_order[j] = max(max_order[j], bo)
        if arom:
            has_arom[i] = has_arom[j] = True

    hybs = []
    uff_types = []
    for i, a in enumerate(raw_atoms):
        el = _norm_element(a["element"], i)
        deg = len(adj[i])
        fc = int(a.get("formalCharge", 0))
        # Validate valence against allowed organic limits
        allowed = ELEMENTS[el]["valences"]
        eff_val = round(val_sum[i] - fc) if el in ("N", "B", "O", "C") else round(val_sum[i])
        if el in ("H", "F", "Cl", "Br", "I") and deg > 1:
            raise MoleculeRefusalError(f"Atom {i} ({el}): hypervalent degree {deg} exceeds valence 1", atom_index=i, element=el, rule="valence_exceeded")
        arom_cnt = sum(1 for _, _, ar in adj[i] if ar)
        non_arom_bo = sum(bo for _, bo, ar in adj[i] if not ar)
        if el == "C":
            # In aromatic ring carbonyls like c(=O) in caffeine/pyridone, two aromatic ring bonds are single (1+1) + exocyclic =O (2) -> arom_cnt + non_arom_bo == 4
            if deg > 4 or (arom_cnt > 0 and non_arom_bo + arom_cnt - abs(fc) > 4.1) or (arom_cnt == 0 and val_sum[i] - abs(fc) > 4.1):
                raise MoleculeRefusalError(f"Atom {i} (C): bond order sum {val_sum[i]} exceeds tetravalent carbon limit", atom_index=i, element=el, rule="valence_exceeded")
        if el == "N" and fc == 0 and deg > 4:
            raise MoleculeRefusalError(f"Atom {i} (N): degree {deg} exceeds nitrogen limit", atom_index=i, element=el, rule="valence_exceeded")
        if el == "O" and fc == 0 and val_sum[i] > 2.1 and arom_cnt == 0:
            raise MoleculeRefusalError(f"Atom {i} (O): bond order sum {val_sum[i]} exceeds divalent oxygen limit", atom_index=i, element=el, rule="valence_exceeded")

        if el == "H":
            hyb, ut = "s", "H_"
        elif el in ("F", "Cl", "Br", "I"):
            hyb, ut = "sp3", ("F_" if el == "F" else "I_" if el == "I" else el)
        elif el == "C":
            if has_arom[i]:
                hyb, ut = "aromatic", "C_R"
            elif max_order[i] >= 2.9 or (deg == 2 and round(val_sum[i]) == 4):
                hyb, ut = "sp", "C_1"
            elif max_order[i] >= 1.9:
                hyb, ut = "sp2", "C_2"
            else:
                hyb, ut = "sp3", "C_3"
        elif el == "N":
            if has_arom[i]:
                hyb, ut = "aromatic", "N_R"
            elif max_order[i] >= 2.9:
                hyb, ut = "sp", "N_1"
            elif max_order[i] >= 1.9:
                hyb, ut = "sp2", "N_2"
            else:
                # Amide / aniline resonance check
                conj = any(raw_atoms[nb]["element"] in ("C", "S", "P") and (has_arom[nb] or max_order[nb] >= 1.9) for nb, _, _ in adj[i])
                hyb, ut = ("sp2", "N_R") if (conj and deg <= 3 and fc == 0) else ("sp3", "N_3")
        elif el == "O":
            if has_arom[i]:
                hyb, ut = "aromatic", "O_R"
            elif max_order[i] >= 2.9:
                hyb, ut = "sp", "O_1"
            elif max_order[i] >= 1.9:
                hyb, ut = "sp2", "O_2"
            else:
                hyb, ut = "sp3", "O_3"
        elif el == "S":
            if has_arom[i]:
                hyb, ut = "aromatic", "S_R"
            elif deg >= 4 or val_sum[i] >= 5.5:
                hyb, ut = "sp3", "S_3_6"
            elif deg == 3 or val_sum[i] >= 3.5:
                hyb, ut = "sp3", "S_3_4"
            elif max_order[i] >= 1.9:
                hyb, ut = "sp2", "S_2"
            else:
                hyb, ut = "sp3", "S_3_2"
        elif el == "P":
            hyb, ut = "sp3", ("P_3_5" if deg >= 4 or val_sum[i] >= 4.5 else "P_3_3")
        elif el == "B":
            hyb, ut = ("sp2", "B_2") if deg <= 3 else ("sp3", "B_3")
        elif el == "Si":
            hyb, ut = "sp3", "Si3"
        else:
            hyb, ut = "s", {"Na": "Na", "K": "K_", "Mg": "Mg3_2", "Ca": "Ca6_2", "Zn": "Zn3_2"}[el]
        hybs.append(hyb)
        uff_types.append(ut)

    atoms = []
    for i, a in enumerate(raw_atoms):
        el = _norm_element(a["element"], i)
        info = ELEMENTS[el]
        atoms.append({
            "index": i,
            "element": el,
            "z": info["z"],
            "mass": info["mass"],
            "formalCharge": int(a.get("formalCharge", 0)),
            "uffType": uff_types[i],
            "hybridization": hybs[i],
            "charge": 0.0,
            "bornRadius": info["born"],
            "rvdw": info["rvdw"],
            "rcov": info["rcov"],
        })

    q_peoe = _compute_gasteiger_charges(atoms, raw_bonds, hybs)
    for i in range(n):
        atoms[i]["charge"] = float(q_peoe[i])

    # UFF bond lengths & force constants (Rappe 1992 eq 2-6)
    bond_r0_map: dict[tuple[int, int], float] = {}
    bonds = []
    for b in raw_bonds:
        i, j = int(b["i"]), int(b["j"])
        ti, tj = UFF_TYPES[uff_types[i]], UFF_TYPES[uff_types[j]]
        arom = bool(b.get("aromatic", False))
        order = float(b.get("order", 1.0))
        bo = 1.41 if arom else order
        r_bo = -0.1332 * (ti["r1"] + tj["r1"]) * math.log(max(0.25, bo))
        sq_i, sq_j = math.sqrt(ti["chi"]), math.sqrt(tj["chi"])
        r_en = ti["r1"] * tj["r1"] * ((sq_i - sq_j) ** 2) / (ti["chi"] * ti["r1"] + tj["chi"] * tj["r1"])
        r0 = ti["r1"] + tj["r1"] + r_bo - r_en
        kb = 664.12 * ti["Z1"] * tj["Z1"] / (r0 ** 3)
        bond_r0_map[(min(i, j), max(i, j))] = r0
        bonds.append({"i": i, "j": j, "order": order, "aromatic": arom, "kb": kb, "r0": r0, "cs": 0.0})

    # UFF angles (Rappe 1992 eq 8-14; sorted canonically so permutation-invariant)
    angles = []
    for j in range(n):
        nbrs = [nb for nb, _, _ in adj[j]]
        if len(nbrs) < 2:
            continue
        tj = UFF_TYPES[uff_types[j]]
        th0_deg = tj["theta0"]
        th0 = th0_deg * DEG2RAD
        for a1 in range(len(nbrs)):
            for a2 in range(a1 + 1, len(nbrs)):
                i, k = nbrs[a1], nbrs[a2]
                ti, tk = UFF_TYPES[uff_types[i]], UFF_TYPES[uff_types[k]]
                rij = bond_r0_map[(min(i, j), max(i, j))]
                rkj = bond_r0_map[(min(k, j), max(k, j))]
                rik = math.sqrt(max(1e-6, rij * rij + rkj * rkj - 2.0 * rij * rkj * math.cos(th0)))
                beta = 664.12 / (rij * rkj)
                ka = beta * (ti["Z1"] * tk["Z1"] / (rik ** 5)) * rij * rkj * (3.0 * rij * rkj * (1.0 - math.cos(th0) ** 2) - rik * rik * math.cos(th0))
                ka = abs(ka)
                if abs(th0_deg - 180.0) < 1e-2:
                    c0, c1, c2, c3, c4 = 1.0, 1.0, 0.0, 0.0, 0.0
                elif hybs[j] in ("sp2", "aromatic") and abs(th0_deg - 120.0) < 1e-2:
                    ka = ka / 9.0
                    c0, c1, c2, c3, c4 = 1.0, 0.0, 0.0, -1.0, 0.0
                else:
                    s0, cs0 = math.sin(th0), math.cos(th0)
                    c2 = 1.0 / (4.0 * max(1e-4, s0 * s0))
                    c1 = -4.0 * c2 * cs0
                    c0 = c2 * (2.0 * cs0 * cs0 + 1.0)
                    c3 = c4 = 0.0
                angles.append({"mode": "uff", "i": i, "j": j, "k": k, "ka": ka, "c0": c0, "c1": c1, "c2": c2, "c3": c3, "c4": c4})

    # UFF torsions
    torsions = []
    grp16 = {"O", "S"}
    for b in bonds:
        j, k = b["i"], b["j"]
        hj, hk = hybs[j], hybs[k]
        if hj not in ("sp3", "sp2", "aromatic") or hk not in ("sp3", "sp2", "aromatic"):
            continue
        quads = [(i, l) for i, _, _ in adj[j] if i != k for l, _, _ in adj[k] if l != j and l != i]
        if not quads:
            continue
        m_mult = float(len(quads))
        tj, tk = UFF_TYPES[uff_types[j]], UFF_TYPES[uff_types[k]]
        bo = 1.41 if b["aromatic"] else b["order"]
        for i, l in quads:
            v1 = v2 = v3 = v6 = 0.0
            if hj == "sp3" and hk == "sp3":
                if atoms[j]["element"] in grp16 and atoms[k]["element"] in grp16:
                    vj = 2.0 if atoms[j]["element"] == "O" else 6.8
                    vk = 2.0 if atoms[k]["element"] == "O" else 6.8
                    v2 = -math.sqrt(vj * vk) / m_mult  # n=2, phi0=90 -> 0.5*V*(1 + cos 2phi) -> use constant shift via v2
                else:
                    v3 = math.sqrt(max(0.0, tj["V"] * tk["V"])) / m_mult
            elif hj in ("sp2", "aromatic") and hk in ("sp2", "aromatic"):
                v2 = 5.0 * math.sqrt(max(0.0, tj["U"] * tk["U"])) * (1.0 + 4.18 * math.log(max(0.5, bo))) / m_mult
            else:
                v6 = 1.0 / m_mult
            if abs(v1) + abs(v2) + abs(v3) + abs(v6) > 1e-9:
                torsions.append({"i": i, "j": j, "k": k, "l": l, "v1": v1, "v2": max(0.0, v2), "v3": v3, "v6": v6})

    # UFF out-of-plane inversions on degree-3 sp2/aromatic C, N, O
    impropers = []
    for j in range(n):
        if len(adj[j]) != 3 or hybs[j] not in ("sp2", "aromatic"):
            continue
        if atoms[j]["element"] not in ("C", "N", "O"):
            continue
        nbrs = [nb for nb, _, _ in adj[j]]
        has_o2 = any(uff_types[nb] == "O_2" for nb in nbrs)
        k_inv = (50.0 if (atoms[j]["element"] == "C" and has_o2) else 6.0) / 3.0
        koop_scaled = k_inv * (DEG2RAD ** 2)
        for i, k, l in ((nbrs[0], nbrs[1], nbrs[2]), (nbrs[0], nbrs[2], nbrs[1]), (nbrs[1], nbrs[2], nbrs[0])):
            impropers.append({"i": i, "j": j, "k": k, "l": l, "koop": koop_scaled})

    # Shortest topological path lengths for 1-2/1-3 exclusion and 1-4 scaling
    topo_dist = np.full((n, n), 99, dtype=int)
    for src in range(n):
        topo_dist[src, src] = 0
        q_bfs = [src]
        while q_bfs:
            u = q_bfs.pop(0)
            if topo_dist[src, u] >= 4:
                continue
            for v, _, _ in adj[u]:
                if topo_dist[src, v] > topo_dist[src, u] + 1:
                    topo_dist[src, v] = topo_dist[src, u] + 1
                    q_bfs.append(v)

    nb_pairs = []
    for i in range(n):
        ti = UFF_TYPES[uff_types[i]]
        for k in range(i + 1, n):
            d_top = int(topo_dist[i, k])
            if d_top < 3:
                continue
            tk = UFF_TYPES[uff_types[k]]
            r_star = math.sqrt(ti["x1"] * tk["x1"])
            eps = math.sqrt(ti["D1"] * tk["D1"])
            nb_pairs.append({
                "i": i, "k": k,
                "rStar": r_star,
                "eps": eps,
                "vdwMode": 1.0,
                "qProd": float(atoms[i]["charge"] * atoms[k]["charge"]),
                "scale14": 0.75 if d_top == 3 else 1.0,
                "diel": 1.0,
                "delta": 0.05,
            })

    chiral_list = chiral_centers or []
    ez_list = ez_bonds or []
    if coords is None:
        coords_arr = embed_3d(n, atoms, bonds, angles, impropers, topo_dist, chiral_list, ez_list, seed=seed)
    else:
        coords_arr = np.asarray(coords, dtype=np.float64).reshape(n, 3)

    topo = Topology(
        name=name,
        force_field="UFF",
        atoms=atoms,
        bonds=bonds,
        angles=angles,
        torsions=torsions,
        impropers=impropers,
        nonbonded_pairs=nb_pairs,
        coords=coords_arr,
        chiral_centers=chiral_list,
        ez_stereo_bonds=ez_list,
    )
    topo.rotatable_bonds = detect_rotatable_bonds(topo)
    return topo


def signed_tetra_volume(coords: np.ndarray, n0: int, n1: int, n2: int, n3: int) -> float:
    X = np.asarray(coords, dtype=np.float64).reshape(-1, 3)
    a = X[n1] - X[n0]
    b = X[n2] - X[n0]
    c = X[n3] - X[n0]
    return float(np.dot(a, np.cross(b, c)))


def embed_3d(
    n: int,
    atoms: list[dict[str, Any]],
    bonds: list[dict[str, Any]],
    angles: list[dict[str, Any]],
    impropers: list[dict[str, Any]],
    topo_dist: np.ndarray,
    chiral_centers: list[dict[str, Any]],
    ez_bonds: list[dict[str, Any]],
    *,
    seed: int = 42,
) -> np.ndarray:
    rng = np.random.default_rng(seed)
    lb = np.full((n, n), 2.35, dtype=np.float64)
    ub = np.full((n, n), max(6.0, 1.6 * n), dtype=np.float64)
    np.fill_diagonal(lb, 0.0)
    np.fill_diagonal(ub, 0.0)

    r0_map: dict[tuple[int, int], float] = {}
    for b in bonds:
        i, j = b["i"], b["j"]
        lb[i, j] = lb[j, i] = b["r0"] - 0.02
        ub[i, j] = ub[j, i] = b["r0"] + 0.02
        r0_map[(min(i, j), max(i, j))] = b["r0"]

    for ag in angles:
        i, j, k = ag["i"], ag["j"], ag["k"]
        rij = r0_map[(min(i, j), max(i, j))]
        rkj = r0_map[(min(k, j), max(k, j))]
        th0_deg = UFF_TYPES[atoms[j]["uffType"]]["theta0"]
        rik = math.sqrt(max(0.2, rij * rij + rkj * rkj - 2.0 * rij * rkj * math.cos(th0_deg * DEG2RAD)))
        lb[i, k] = lb[k, i] = rik - 0.05
        ub[i, k] = ub[k, i] = rik + 0.05

    # E/Z double-bond 1-4 cis/trans exact geometric distance bounds
    for ez in ez_bonds:
        a, u_c, v_c, d_idx = ez["a"], ez["u"], ez["v"], ez["d"]
        rab = r0_map.get((min(a, u_c), max(a, u_c)), 1.5)
        rbc = r0_map.get((min(u_c, v_c), max(u_c, v_c)), 1.34)
        rcd = r0_map.get((min(v_c, d_idx), max(v_c, d_idx)), 1.5)
        s60, c60 = math.sin(60.0 * DEG2RAD), math.cos(60.0 * DEG2RAD)
        dx_ez = rbc + rab * c60 + rcd * c60
        dy_ez = (rab * s60 + rcd * s60) if ez["is_trans"] else abs(rab * s60 - rcd * s60)
        d_target = math.hypot(dx_ez, dy_ez)
        lb[a, d_idx] = lb[d_idx, a] = d_target - 0.10
        ub[a, d_idx] = ub[d_idx, a] = d_target + 0.10
        # Also set complementary 1-4 distance to any second substituent on u_c/v_c so L-BFGS never flips E <-> Z!
        u_others = [nb for b_e in bonds for nb in ([b_e["j"]] if b_e["i"] == u_c else [b_e["i"]] if b_e["j"] == u_c else []) if nb not in (v_c, a)]
        v_others = [nb for b_e in bonds for nb in ([b_e["j"]] if b_e["i"] == v_c else [b_e["i"]] if b_e["j"] == v_c else []) if nb not in (u_c, d_idx)]
        for a2 in u_others:
            ra2 = r0_map.get((min(a2, u_c), max(a2, u_c)), 1.09)
            dx2 = rbc + ra2 * c60 + rcd * c60
            dy2 = abs(ra2 * s60 - rcd * s60) if ez["is_trans"] else (ra2 * s60 + rcd * s60)
            dt2 = math.hypot(dx2, dy2)
            lb[a2, d_idx] = lb[d_idx, a2] = dt2 - 0.10
            ub[a2, d_idx] = ub[d_idx, a2] = dt2 + 0.10
        for d2 in v_others:
            rd2 = r0_map.get((min(d2, v_c), max(d2, v_c)), 1.09)
            dx2 = rbc + rab * c60 + rd2 * c60
            dy2 = abs(rab * s60 - rd2 * s60) if ez["is_trans"] else (rab * s60 + rd2 * s60)
            dt2 = math.hypot(dx2, dy2)
            lb[a, d2] = lb[d2, a] = dt2 - 0.10
            ub[a, d2] = ub[d2, a] = dt2 + 0.10

    # Triangle-inequality upper-bound smoothing (Floyd-Warshall)
    for m in range(min(n, 64)):
        ub = np.minimum(ub, ub[:, [m]] + ub[[m], :])
    lb = np.minimum(lb, ub - 1e-3)

    d_pick = np.where(topo_dist <= 2, 0.5 * (lb + ub), lb + (0.35 + 0.35 * rng.random((n, n))) * np.maximum(0.0, ub - lb))
    d_pick = 0.5 * (d_pick + d_pick.T)
    np.fill_diagonal(d_pick, 0.0)
    d2 = d_pick * d_pick
    row_mean = np.mean(d2, axis=1, keepdims=True)
    grand_mean = float(np.mean(d2))
    G = -0.5 * (d2 - row_mean - row_mean.T + grand_mean)
    vals, vecs = np.linalg.eigh(G)
    top3 = np.argsort(vals)[::-1][:3]
    X = np.zeros((n, 3), dtype=np.float64)
    for k_idx, col in enumerate(top3):
        if col < len(vals):
            X[:, k_idx] = vecs[:, col] * math.sqrt(max(0.12, float(vals[col])))

    # Refine bounds + sp2 planarity + R/S signed chiral volumes
    for step in range(200):
        grad = np.zeros((n, 3), dtype=np.float64)
        diff = X[:, None, :] - X[None, :, :]
        r = np.sqrt(np.sum(diff * diff, axis=-1) + 1e-12)
        w = np.where(topo_dist <= 2, 8.0, 1.0)
        violation = np.where(r < lb, r - lb, np.where(r > ub, r - ub, 0.0))
        np.fill_diagonal(violation, 0.0)
        f = (w * violation / r)[:, :, None] * diff
        grad += np.sum(f, axis=1)

        for imp in impropers:
            n0, n1, n2, n3 = imp["j"], imp["i"], imp["k"], imp["l"]
            _add_volume_grad(X, grad, n0, n1, n2, n3, 0.0, 2.5)
        for ch in chiral_centers:
            n0, n1, n2, n3 = ch["neighbors"]
            _add_volume_grad(X, grad, n0, n1, n2, n3, ch["target_sign"] * 8.3, 4.0)

        alpha = 0.04 if step < 80 else 0.022
        X -= alpha * np.clip(grad, -2.5, 2.5)

    X -= np.mean(X, axis=0, keepdims=True)
    return X


def _add_volume_grad(X: np.ndarray, grad: np.ndarray, n0: int, n1: int, n2: int, n3: int, target: float, weight: float) -> None:
    a, b, c = X[n1] - X[n0], X[n2] - X[n0], X[n3] - X[n0]
    bc, ca, ab = np.cross(b, c), np.cross(c, a), np.cross(a, b)
    vol = float(np.dot(a, bc))
    s = weight * (vol - target)
    grad[n1] += s * bc
    grad[n2] += s * ca
    grad[n3] += s * ab
    grad[n0] -= s * (bc + ca + ab)


def parse_smiles(smiles: str, *, seed: int = 42, name: str | None = None) -> Topology:
    s = (smiles or "").strip().split()[0] if (smiles or "").strip() else ""
    if not s:
        raise MoleculeRefusalError("Empty SMILES string", atom_index=0, element="", rule="empty_input")
    raw_atoms: list[dict[str, Any]] = []
    raw_bonds: list[dict[str, Any]] = []
    branch_stack: list[int] = []
    ring_open: dict[int, tuple[int, float, bool, str | None]] = {}
    prev = -1
    pending_order = 1.0
    pending_arom = False
    pending_dir: str | None = None
    chiral_tags: list[tuple[int, str, int]] = []  # (atom_idx, '@'/'@@', bracket_h_count)
    dir_bonds: list[tuple[int, int, str]] = []    # (u, v, '/' or '\\')

    i = 0
    L = len(s)
    while i < L:
        ch = s[i]
        if ch == "(":
            if prev < 0:
                raise MoleculeRefusalError("Branch '(' before any atom in SMILES", atom_index=0, element="", rule="smiles_syntax")
            branch_stack.append(prev)
            i += 1
        elif ch == ")":
            if not branch_stack:
                raise MoleculeRefusalError("Unmatched ')' in SMILES", atom_index=max(0, prev), element="", rule="smiles_syntax")
            prev = branch_stack.pop()
            i += 1
        elif ch in "-=#:/\\":
            if ch == "-":
                pending_order, pending_arom = 1.0, False
            elif ch == "=":
                pending_order, pending_arom = 2.0, False
            elif ch == "#":
                pending_order, pending_arom = 3.0, False
            elif ch == ":":
                pending_order, pending_arom = 1.5, True
            else:
                pending_order, pending_arom, pending_dir = 1.0, False, ch
            i += 1
        elif ch == "%" or ch.isdigit():
            if ch == "%":
                if i + 2 >= L or not s[i + 1:i + 3].isdigit():
                    raise MoleculeRefusalError("Malformed two-digit ring closure in SMILES", atom_index=max(0, prev), element="", rule="smiles_syntax")
                rnum = int(s[i + 1:i + 3])
                i += 3
            else:
                rnum = int(ch)
                i += 1
            if prev < 0:
                raise MoleculeRefusalError("Ring digit before atom in SMILES", atom_index=0, element="", rule="smiles_syntax")
            if rnum in ring_open:
                open_idx, open_ord, open_arom, open_dir = ring_open.pop(rnum)
                arom = open_arom or pending_arom or (raw_atoms[open_idx]["aromatic"] and raw_atoms[prev]["aromatic"] and pending_order == 1.0 and open_ord == 1.0)
                ord_use = 1.5 if arom else max(open_ord, pending_order)
                raw_bonds.append({"i": open_idx, "j": prev, "order": 1.0 if arom else ord_use, "aromatic": arom})
            else:
                ring_open[rnum] = (prev, pending_order, pending_arom, pending_dir)
            pending_order, pending_arom, pending_dir = 1.0, False, None
        elif ch == "[":
            end = s.find("]", i + 1)
            if end < 0:
                raise MoleculeRefusalError("Unclosed '[' bracket atom in SMILES", atom_index=len(raw_atoms), element="", rule="smiles_syntax")
            inner = s[i + 1:end]
            i = end + 1
            # Parse optional isotope, element, @/@@, H<n>, +/-<n>
            p = 0
            while p < len(inner) and inner[p].isdigit():
                p += 1
            if p >= len(inner) or not inner[p].isalpha():
                raise MoleculeRefusalError(f"Bracket atom '[{inner}]' missing element symbol", atom_index=len(raw_atoms), element=inner, rule="smiles_syntax")
            is_arom = inner[p].islower()
            if p + 1 < len(inner) and inner[p + 1].islower() and not is_arom:
                sym = inner[p:p + 2]
                p += 2
            else:
                sym = inner[p].upper()
                p += 1
            _norm_element(sym, len(raw_atoms))
            chiral = ""
            if inner[p:p + 2] == "@@":
                chiral = "@@"
                p += 2
            elif inner[p:p + 1] == "@":
                chiral = "@"
                p += 1
            h_count = 0
            if p < len(inner) and inner[p] == "H":
                p += 1
                if p < len(inner) and inner[p].isdigit():
                    h_count = int(inner[p])
                    p += 1
                else:
                    h_count = 1
            fc = 0
            if p < len(inner) and inner[p] in "+-":
                sign = 1 if inner[p] == "+" else -1
                p += 1
                if p < len(inner) and inner[p].isdigit():
                    fc = sign * int(inner[p])
                else:
                    fc = sign * (1 + sum(1 for ch_c in inner[p:] if ch_c in "+-"))
            cur = len(raw_atoms)
            raw_atoms.append({"element": sym, "formalCharge": fc, "aromatic": is_arom, "explicitBracket": True, "hCount": h_count})
            if chiral:
                chiral_tags.append((cur, chiral, h_count))
            if prev >= 0:
                arom = pending_arom or (raw_atoms[prev]["aromatic"] and is_arom and pending_order == 1.0)
                raw_bonds.append({"i": prev, "j": cur, "order": 1.0 if arom else pending_order, "aromatic": arom})
                if pending_dir:
                    dir_bonds.append((prev, cur, pending_dir))
            prev = cur
            pending_order, pending_arom, pending_dir = 1.0, False, None
        elif ch.isalpha():
            is_arom = ch.islower()
            if not is_arom and i + 1 < L and s[i + 1].islower() and s[i + 1] not in ("b", "c", "n", "o", "p", "s"):
                sym = s[i:i + 2]
                i += 2
            else:
                sym = ch.upper()
                i += 1
            _norm_element(sym, len(raw_atoms))
            if is_arom and sym not in ("B", "C", "N", "O", "P", "S"):
                raise MoleculeRefusalError(f"Atom {len(raw_atoms)} ({ch}): invalid aromatic symbol '{ch}'", atom_index=len(raw_atoms), element=ch, rule="invalid_aromatic")
            cur = len(raw_atoms)
            raw_atoms.append({"element": sym, "formalCharge": 0, "aromatic": is_arom, "explicitBracket": False, "hCount": -1})
            if prev >= 0:
                arom = pending_arom or (raw_atoms[prev]["aromatic"] and is_arom and pending_order == 1.0)
                raw_bonds.append({"i": prev, "j": cur, "order": 1.0 if arom else pending_order, "aromatic": arom})
                if pending_dir:
                    dir_bonds.append((prev, cur, pending_dir))
            prev = cur
            pending_order, pending_arom, pending_dir = 1.0, False, None
        elif ch == ".":
            prev = -1
            pending_order, pending_arom, pending_dir = 1.0, False, None
            i += 1
        else:
            raise MoleculeRefusalError(f"Unexpected character '{ch}' at position {i} in SMILES", atom_index=len(raw_atoms), element=ch, rule="smiles_syntax")

    if branch_stack:
        raise MoleculeRefusalError("Unclosed '(' branch in SMILES", atom_index=prev, element="", rule="smiles_syntax")
    if ring_open:
        r_un = next(iter(ring_open))
        raise MoleculeRefusalError(f"Unclosed ring '{r_un}' in SMILES", atom_index=ring_open[r_un][0], element="", rule="unclosed_ring")

    # Add explicit/implicit hydrogens (with Kekule-aware aromatic carbon valence)
    n_heavy = len(raw_atoms)
    val_used = [0.0] * n_heavy
    arom_deg = [0] * n_heavy
    non_arom_used = [0.0] * n_heavy
    nbr_orders: list[list[int]] = [[] for _ in range(n_heavy)]
    for b in raw_bonds:
        u, v = b["i"], b["j"]
        if b["aromatic"]:
            arom_deg[u] += 1
            arom_deg[v] += 1
            bo = 1.5
        else:
            bo = b["order"]
            non_arom_used[u] += bo
            non_arom_used[v] += bo
        val_used[u] += bo
        val_used[v] += bo
        nbr_orders[u].append(v)
        nbr_orders[v].append(u)

    bracket_h_idx: dict[int, int] = {}
    for idx in range(n_heavy):
        a = raw_atoms[idx]
        el = a["element"]
        fc = int(a.get("formalCharge", 0))
        if a["explicitBracket"]:
            nh = a["hCount"]
            tot_v = int(round(non_arom_used[idx])) + arom_deg[idx] + nh
            if el == "C" and arom_deg[idx] == 0 and tot_v > 4 - abs(fc):
                raise MoleculeRefusalError(
                    f"Atom {idx} (C): bracket valence {tot_v} exceeds allowed carbon valence",
                    atom_index=idx,
                    element=el,
                    rule="valence_exceeded",
                )
        elif el == "H":
            nh = 0
        else:
            used_int = int(math.ceil(val_used[idx] - 1e-6))
            if a["aromatic"] and el == "C":
                # In any aromatic carbon with non_arom_used < 2 (e.g. cH has arom_deg=2 -> 1 H; bridgehead/substituted c has arom_deg+non_arom=3 -> 0 H; carbonyl c(=O) in ring has non_arom=2, arom_deg=2 -> 0 H)
                if non_arom_used[idx] >= 1.9:
                    nh = max(0, 4 - int(round(non_arom_used[idx])) - arom_deg[idx])
                else:
                    nh = max(0, 3 - int(round(non_arom_used[idx])) - arom_deg[idx])
            elif a["aromatic"] and el in ("N", "O", "S", "P", "B"):
                nh = 0
            else:
                targets = [v for v in ELEMENTS[el]["valences"] if v >= used_int]
                if not targets:
                    raise MoleculeRefusalError(
                        f"Atom {idx} ({el}): valence {val_used[idx]} exceeds maximum allowed valence {max(ELEMENTS[el]['valences'])}",
                        atom_index=idx,
                        element=el,
                        rule="valence_exceeded",
                    )
                nh = targets[0] - used_int
        for h_k in range(nh):
            h_id = len(raw_atoms)
            raw_atoms.append({"element": "H", "formalCharge": 0, "aromatic": False, "explicitBracket": True, "hCount": 0})
            raw_bonds.append({"i": idx, "j": h_id, "order": 1.0, "aromatic": False})
            if h_k == 0:
                bracket_h_idx[idx] = h_id
            nbr_orders[idx].append(h_id)

    chiral_centers = []
    for c_idx, tag, h_cnt in chiral_tags:
        nbrs = nbr_orders[c_idx]
        if len(nbrs) == 4:
            # Put bracket H in second slot per SMILES [C@H] convention when h_cnt == 1
            if h_cnt == 1 and c_idx in bracket_h_idx:
                hid = bracket_h_idx[c_idx]
                others = [x for x in nbrs if x != hid]
                ordered = [others[0], hid, others[1], others[2]]
            else:
                ordered = nbrs[:4]
            chiral_centers.append({"center": c_idx, "neighbors": ordered, "target_sign": 1.0 if tag == "@@" else -1.0})

    # Detect E/Z double-bond constraints from directional single bonds
    dir_map: dict[tuple[int, int], str] = {}
    for u, v, d_ch in dir_bonds:
        dir_map[(u, v)] = d_ch
        dir_map[(v, u)] = "/" if d_ch == "\\" else "\\"
    ez_bonds = []
    for b in raw_bonds:
        if round(b["order"]) == 2 and not b["aromatic"]:
            u, v = b["i"], b["j"]
            u_dirs = [(nb, dir_map[(nb, u)]) for nb in nbr_orders[u] if nb != v and (nb, u) in dir_map]
            v_dirs = [(nb, dir_map[(v, nb)]) for nb in nbr_orders[v] if nb != u and (v, nb) in dir_map]
            if u_dirs and v_dirs:
                a_nb, d1 = u_dirs[0]
                d_nb, d2 = v_dirs[0]
                ez_bonds.append({"a": a_nb, "u": u, "v": v, "d": d_nb, "is_trans": (d1 == d2)})

    return build_uff_topology(raw_atoms, raw_bonds, name=name or s, chiral_centers=chiral_centers, ez_bonds=ez_bonds, seed=seed)


def parse_sdf(sdf_text: str, *, seed: int = 42) -> Topology:
    lines = sdf_text.replace("\r\n", "\n").split("\n")
    if len(lines) < 4:
        raise MoleculeRefusalError("Malformed SDF/MOL record: fewer than 4 header lines", atom_index=0, element="", rule="sdf_syntax")
    title = lines[0].strip() or "sdf_molecule"
    counts = lines[3]
    if "V3000" in counts:
        return _parse_sdf_v3000(lines, title, seed=seed)
    try:
        n_atoms = int(counts[0:3].strip())
        n_bonds = int(counts[3:6].strip())
    except ValueError as exc:
        raise MoleculeRefusalError(f"Malformed V2000 counts line: '{counts}'", atom_index=0, element="", rule="sdf_syntax") from exc
    if len(lines) < 4 + n_atoms + n_bonds:
        raise MoleculeRefusalError("Truncated V2000 atom/bond block", atom_index=0, element="", rule="sdf_syntax")

    chg_code_map = {1: 3, 2: 2, 3: 1, 5: -1, 6: -2, 7: -3}
    raw_atoms = []
    coords = np.zeros((n_atoms, 3), dtype=np.float64)
    for idx in range(n_atoms):
        ln = lines[4 + idx]
        x, y, z = float(ln[0:10]), float(ln[10:20]), float(ln[20:30])
        sym = _norm_element(ln[31:34].strip(), idx)
        chg_code = int(ln[36:39].strip() or "0") if len(ln) >= 39 else 0
        coords[idx] = [x, y, z]
        raw_atoms.append({"element": sym, "formalCharge": chg_code_map.get(chg_code, 0)})

    raw_bonds = []
    for b_idx in range(n_bonds):
        ln = lines[4 + n_atoms + b_idx]
        u = int(ln[0:3].strip()) - 1
        v = int(ln[3:6].strip()) - 1
        btype = int(ln[6:9].strip())
        if u < 0 or u >= n_atoms or v < 0 or v >= n_atoms:
            raise MoleculeRefusalError(f"Bond {b_idx} atom index out of range", atom_index=max(u, v), element="", rule="sdf_syntax")
        raw_bonds.append({"i": u, "j": v, "order": 1.0 if btype == 4 else float(btype), "aromatic": (btype == 4)})

    for ln in lines[4 + n_atoms + n_bonds:]:
        if ln.startswith("M  END") or ln.startswith("$$$$"):
            break
        if ln.startswith("M  CHG"):
            parts = ln[6:].split()
            cnt = int(parts[0])
            for k in range(cnt):
                aid = int(parts[1 + 2 * k]) - 1
                fc = int(parts[2 + 2 * k])
                raw_atoms[aid]["formalCharge"] = fc

    is_2d = float(np.ptp(coords[:, 2])) < 1e-4 and n_atoms > 3
    return build_uff_topology(raw_atoms, raw_bonds, None if is_2d else coords, name=title, seed=seed)


def _parse_sdf_v3000(lines: list[str], title: str, *, seed: int = 42) -> Topology:
    raw_atoms: list[dict[str, Any]] = []
    raw_bonds: list[dict[str, Any]] = []
    coords_list: list[list[float]] = []
    id_to_idx: dict[int, int] = {}
    mode = ""
    for raw in lines:
        ln = raw.strip()
        if ln.startswith("M  V30 BEGIN ATOM"):
            mode = "ATOM"
            continue
        if ln.startswith("M  V30 END ATOM"):
            mode = ""
            continue
        if ln.startswith("M  V30 BEGIN BOND"):
            mode = "BOND"
            continue
        if ln.startswith("M  V30 END BOND"):
            mode = ""
            continue
        if mode == "ATOM" and ln.startswith("M  V30 "):
            toks = ln[7:].split()
            aid = int(toks[0])
            sym = _norm_element(toks[1], len(raw_atoms))
            x, y, z = float(toks[2]), float(toks[3]), float(toks[4])
            fc = 0
            for t in toks[5:]:
                if t.startswith("CHG="):
                    fc = int(t.split("=", 1)[1])
            id_to_idx[aid] = len(raw_atoms)
            raw_atoms.append({"element": sym, "formalCharge": fc})
            coords_list.append([x, y, z])
        elif mode == "BOND" and ln.startswith("M  V30 "):
            toks = ln[7:].split()
            btype = int(toks[1])
            u, v = id_to_idx[int(toks[2])], id_to_idx[int(toks[3])]
            raw_bonds.append({"i": u, "j": v, "order": 1.0 if btype == 4 else float(btype), "aromatic": (btype == 4)})
    coords = np.array(coords_list, dtype=np.float64)
    is_2d = len(coords) > 3 and float(np.ptp(coords[:, 2])) < 1e-4
    return build_uff_topology(raw_atoms, raw_bonds, None if is_2d else coords, name=title, seed=seed)


def parse_xyz(xyz_text: str) -> Topology:
    lines = [ln.strip() for ln in xyz_text.strip().replace("\r\n", "\n").split("\n")]
    if len(lines) < 3:
        raise MoleculeRefusalError("Malformed XYZ input: expected atom count, comment line, and coordinate lines", atom_index=0, element="", rule="xyz_syntax")
    try:
        n_atoms = int(lines[0])
    except ValueError as exc:
        raise MoleculeRefusalError("XYZ first line must be integer atom count", atom_index=0, element="", rule="xyz_syntax") from exc
    if n_atoms <= 0 or len(lines) < 2 + n_atoms:
        raise MoleculeRefusalError("Truncated XYZ coordinate block", atom_index=max(0, len(lines) - 2), element="", rule="xyz_syntax")
    atom_lines = lines[2:2 + n_atoms]
    raw_atoms = []
    coords = np.zeros((n_atoms, 3), dtype=np.float64)
    for i, ln in enumerate(atom_lines):
        toks = ln.split()
        if len(toks) < 4:
            raise MoleculeRefusalError(f"Atom {i}: malformed XYZ line '{ln}'", atom_index=i, element=toks[0] if toks else "", rule="xyz_syntax")
        el = _norm_element(toks[0], i)
        coords[i] = [float(toks[1]), float(toks[2]), float(toks[3])]
        raw_atoms.append({"element": el, "formalCharge": 0})
    raw_bonds = []
    for i in range(n_atoms):
        ri = ELEMENTS[raw_atoms[i]["element"]]["rcov"]
        for j in range(i + 1, n_atoms):
            rj = ELEMENTS[raw_atoms[j]["element"]]["rcov"]
            dist = float(np.linalg.norm(coords[i] - coords[j]))
            if 0.35 < dist < 1.25 * (ri + rj):
                raw_bonds.append({"i": i, "j": j, "order": 1.0, "aromatic": False})
    return build_uff_topology(raw_atoms, raw_bonds, coords, name="xyz_molecule")


def parse_structure(text: str, *, seed: int = 42) -> Topology:
    t = (text or "").strip()
    if not t:
        raise MoleculeRefusalError("Empty structure input", atom_index=0, element="", rule="empty_input")
    if t.startswith("{"):
        return from_topology_json(json.loads(t))
    if "V2000" in t or "V3000" in t or "M  END" in t:
        return parse_sdf(t, seed=seed)
    lines = t.splitlines()
    if len(lines) >= 2 and lines[0].strip().isdigit():
        return parse_xyz(t)
    return parse_smiles(t, seed=seed)


def write_sdf(topo: Topology, conformers: list[dict[str, Any]] | None = None) -> str:
    frames = conformers if conformers else [{"coords": topo.coords, "energy": None, "dE": None, "boltzmann_weight": None}]
    blocks = []
    for idx, fr in enumerate(frames):
        X = np.asarray(fr["coords"], dtype=np.float64).reshape(topo.n_atoms, 3)
        out = [
            f"{topo.name} (conformer {idx + 1}/{len(frames)})",
            "  omolecule 1229263D",
            "Generated by omolecule (Selection Calculus symbolic potentials)",
            f"{topo.n_atoms:3d}{len(topo.bonds):3d}  0  0  0  0  0  0  0  0999 V2000",
        ]
        for i, a in enumerate(topo.atoms):
            out.append(f"{X[i, 0]:10.4f}{X[i, 1]:10.4f}{X[i, 2]:10.4f} {a['element']:<3s} 0  0  0  0  0  0  0  0  0  0  0  0")
        for b in topo.bonds:
            btype = 4 if b.get("aromatic") else int(round(b.get("order", 1.0)))
            out.append(f"{b['i'] + 1:3d}{b['j'] + 1:3d}{btype:3d}  0  0  0  0")
        charged = [a for a in topo.atoms if a.get("formalCharge", 0) != 0]
        for start in range(0, len(charged), 8):
            chunk = charged[start:start + 8]
            body = "".join(f"{a['index'] + 1:4d}{int(a['formalCharge']):4d}" for a in chunk)
            out.append(f"M  CHG{len(chunk):3d}{body}")
        out.append("M  END")
        if fr.get("energy") is not None:
            out.extend([">  <ENERGY_KCAL_MOL>", f"{float(fr['energy']):.6f}", ""])
        blocks.append("\n".join([*out, "$$$$"]))
    return "\n".join(blocks) + "\n"


def encode_mol_hash(text: str) -> str:
    b64 = base64.urlsafe_b64encode(text.encode("utf-8")).decode("ascii").rstrip("=")
    return f"#mol={b64}"


def decode_mol_hash(fragment: str) -> str:
    raw = fragment[5:] if fragment.startswith("#mol=") else fragment
    pad = "=" * ((4 - len(raw) % 4) % 4)
    return base64.urlsafe_b64decode((raw + pad).encode("ascii")).decode("utf-8")


# ---------------- MINIMIZER, TORSION SCAN, ENSEMBLE & DYNAMICS ----------------

def minimize_geometry(
    topo: Topology,
    coords: np.ndarray | None = None,
    *,
    max_steps: int = 400,
    f_tol: float = 1e-3,
    include_solvation: bool = False,
    include_sasa: bool = False,
    solvent_dielectric: float = 78.5,
) -> dict[str, Any]:
    n = topo.n_atoms
    X = np.array(topo.coords if coords is None else coords, dtype=np.float64).reshape(n, 3)
    history: list[tuple[float, float]] = []

    # Automatic soft-core steric clash relief for severe initial overlaps (r_ij < 0.8 A)
    if n > 1:
        diff = X[:, None, :] - X[None, :, :]
        dist = np.sqrt(np.sum(diff * diff, axis=-1) + np.eye(n) * 100.0)
        if float(np.min(dist)) < 0.8:
            for step in range(20):
                sr = 0.65 * (1.0 - step / 20.0)
                ef = evaluate_energy_forces(topo, X, include_solvation=include_solvation, include_sasa=include_sasa, solvent_dielectric=solvent_dielectric, soft_r=sr)
                f = ef["forces"]
                f_norms = np.linalg.norm(f, axis=1, keepdims=True)
                step_vec = np.where(f_norms > 1e-12, f / np.maximum(1.0, f_norms / 0.08) * 0.015, 0.0)
                X = X + np.clip(step_vec, -0.08, 0.08)
                history.append((ef["total"], float(np.max(f_norms))))

    def obj(x_flat: np.ndarray) -> tuple[float, np.ndarray]:
        ef = evaluate_energy_forces(topo, x_flat.reshape(n, 3), include_solvation=include_solvation, include_sasa=include_sasa, solvent_dielectric=solvent_dielectric, soft_r=0.0)
        fmax = float(np.max(np.linalg.norm(ef["forces"], axis=1)))
        history.append((ef["total"], fmax))
        return ef["total"], ef["grad"].reshape(-1)

    res = minimize(
        obj,
        X.reshape(-1),
        jac=True,
        method="L-BFGS-B",
        options={"gtol": min(f_tol * 0.25, 1e-4), "ftol": 1e-14, "maxiter": max_steps, "maxls": 40},
    )
    X_opt = res.x.reshape(n, 3)
    final_ef = evaluate_energy_forces(topo, X_opt, include_solvation=include_solvation, include_sasa=include_sasa, solvent_dielectric=solvent_dielectric)
    max_force = float(np.max(np.linalg.norm(final_ef["forces"], axis=1)))
    return {
        "coords": X_opt,
        "energy": final_ef["total"],
        "breakdown": final_ef,
        "max_force": max_force,
        "converged": max_force < max(f_tol * 5.0, 5e-3) or bool(res.success),
        "steps": int(res.nit),
        "history": history,
    }


def measure_dihedral_deg(coords: np.ndarray, i: int, j: int, k: int, l: int) -> float:
    X = np.asarray(coords, dtype=np.float64).reshape(-1, 3)
    b1 = X[j] - X[i]
    b2 = X[k] - X[j]
    b3 = X[l] - X[k]
    b2_norm = np.linalg.norm(b2) + 1e-15
    u = b2 / b2_norm
    m = np.cross(b1, b2)
    n = np.cross(b2, b3)
    x = float(np.dot(m, n))
    y = float(np.dot(np.cross(m, n), u))
    return math.degrees(math.atan2(y, x))


def rotate_dihedral(coords: np.ndarray, j: int, k: int, moving_atoms: list[int], delta_deg: float) -> np.ndarray:
    X = np.array(coords, dtype=np.float64).reshape(-1, 3)
    rad = math.radians(delta_deg)
    c, s = math.cos(rad), math.sin(rad)
    origin = X[j].copy()
    axis = X[k] - origin
    axis /= np.linalg.norm(axis) + 1e-15
    for idx in moving_atoms:
        p = X[idx] - origin
        X[idx] = origin + p * c + np.cross(axis, p) * s + axis * np.dot(axis, p) * (1.0 - c)
    return X


def kabsch_rmsd(coords_a: np.ndarray, coords_b: np.ndarray, indices: list[int] | None = None) -> float:
    A = np.asarray(coords_a, dtype=np.float64).reshape(-1, 3)
    B = np.asarray(coords_b, dtype=np.float64).reshape(-1, 3)
    if indices is not None:
        A = A[indices]
        B = B[indices]
    Ac = A - np.mean(A, axis=0, keepdims=True)
    Bc = B - np.mean(B, axis=0, keepdims=True)
    H = Bc.T @ Ac
    U, _, Vt = np.linalg.svd(H)
    d = 1.0 if np.linalg.det(Vt.T @ U.T) >= 0.0 else -1.0
    R = U @ np.diag([1.0, 1.0, d]) @ Vt
    diff = (Bc @ R) - Ac
    return float(math.sqrt(np.mean(np.sum(diff * diff, axis=1))))


def heavy_atom_automorphisms(topo: Topology, max_perms: int = 64) -> list[list[int]]:
    heavy = [i for i, a in enumerate(topo.atoms) if a["element"] != "H"]
    m = len(heavy)
    h_pos = {a: idx for idx, a in enumerate(heavy)}
    adj = [set() for _ in range(m)]
    for b in topo.bonds:
        if b["i"] in h_pos and b["j"] in h_pos:
            u, v = h_pos[b["i"]], h_pos[b["j"]]
            adj[u].add(v)
            adj[v].add(u)
    sigs = [(topo.atoms[a]["element"], topo.atoms[a]["uffType"], len(adj[h_pos[a]])) for a in heavy]
    candidates = [[cand for cand in range(m) if sigs[cand] == sigs[idx]] for idx in range(m)]
    perms: list[list[int]] = []
    used = [False] * m
    cur = [-1] * m

    def dfs(pos: int) -> None:
        if len(perms) >= max_perms:
            return
        if pos == m:
            perms.append([heavy[c] for c in cur])
            return
        for cand in candidates[pos]:
            if used[cand]:
                continue
            ok = True
            for prev in range(pos):
                if (prev in adj[pos]) != (cur[prev] in adj[cand]):
                    ok = False
                    break
            if ok:
                used[cand] = True
                cur[pos] = cand
                dfs(pos + 1)
                used[cand] = False

    dfs(0)
    return perms or [heavy]


def symmetry_aware_heavy_rmsd(topo: Topology, coords_a: np.ndarray, coords_b: np.ndarray, perms: list[list[int]] | None = None) -> float:
    heavy = [i for i, a in enumerate(topo.atoms) if a["element"] != "H"]
    if not heavy:
        return kabsch_rmsd(coords_a, coords_b)
    plist = perms if perms is not None else heavy_atom_automorphisms(topo)
    A = np.asarray(coords_a, dtype=np.float64).reshape(-1, 3)[heavy]
    B_all = np.asarray(coords_b, dtype=np.float64).reshape(-1, 3)
    best = float("inf")
    for p in plist:
        val = kabsch_rmsd(A, B_all[p])
        if val < best:
            best = val
    return best


def generate_conformer_ensemble(
    topo: Topology,
    coords: np.ndarray | None = None,
    *,
    n_trials: int = 32,
    temp_k: float = 298.15,
    rmsd_thresh: float = 0.25,
    include_solvation: bool = False,
    seed: int = 42,
) -> dict[str, Any]:
    rng = np.random.default_rng(seed)
    base = minimize_geometry(topo, coords, include_solvation=include_solvation)
    x_base = base["coords"]
    rot_bonds = topo.rotatable_bonds or detect_rotatable_bonds(topo)
    raw_confs = [{"coords": x_base, "energy": base["energy"]}]

    for trial in range(1, n_trials):
        xt = x_base.copy()
        for rb in rot_bonds:
            delta = float(rng.uniform(-180.0, 180.0))
            xt = rotate_dihedral(xt, rb["j"], rb["k"], rb["movingAtoms"], delta)
        if not rot_bonds:
            xt = xt + rng.normal(0.0, 0.08, size=xt.shape)
        res = minimize_geometry(topo, xt, max_steps=160, include_solvation=include_solvation)
        raw_confs.append({"coords": res["coords"], "energy": res["energy"]})

    raw_confs.sort(key=lambda c: c["energy"])
    perms = heavy_atom_automorphisms(topo)
    unique: list[dict[str, Any]] = []
    for cand in raw_confs:
        if all(symmetry_aware_heavy_rmsd(topo, cand["coords"], u["coords"], perms) >= rmsd_thresh for u in unique):
            unique.append(cand)

    e_min = unique[0]["energy"]
    kbt = KB_KCAL * temp_k
    weights = np.array([math.exp(-max(0.0, c["energy"] - e_min) / kbt) for c in unique], dtype=np.float64)
    weights /= np.sum(weights)
    for idx, c in enumerate(unique):
        c["rank"] = idx + 1
        c["dE"] = float(c["energy"] - e_min)
        c["boltzmann_weight"] = float(weights[idx])
        c["boltzmann_pct"] = float(weights[idx] * 100.0)
    return {"conformers": unique, "global_min_energy": e_min, "n_trials": n_trials, "n_unique": len(unique)}


def scan_torsion_1d(topo: Topology, dihedral_atoms: tuple[int, int, int, int], *, coords: np.ndarray | None = None, n_points: int = 36) -> dict[str, Any]:
    i, j, k, l = dihedral_atoms
    base = minimize_geometry(topo, coords)
    x_cur = base["coords"].copy()
    # Find downstream moving atoms across j -> k
    adj = [[] for _ in range(topo.n_atoms)]
    for b in topo.bonds:
        adj[b["i"]].append(b["j"])
        adj[b["j"]].append(b["i"])
    seen = {j, k}
    queue = [k]
    moving = []
    while queue:
        u = queue.pop(0)
        for v in adj[u]:
            if v not in seen:
                seen.add(v)
                moving.append(v)
                queue.append(v)

    angles_deg = np.linspace(-180.0, 180.0, n_points, endpoint=False)
    energies = []
    frames = []
    mask_fix = np.zeros((topo.n_atoms, 3), dtype=bool)
    for fi in (i, j, k, l):
        mask_fix[fi, :] = True

    for target_deg in angles_deg:
        cur_deg = measure_dihedral_deg(x_cur, i, j, k, l)
        x_rot = rotate_dihedral(x_cur, j, k, moving, float(target_deg - cur_deg))

        def obj(z: np.ndarray) -> tuple[float, np.ndarray]:
            ef = evaluate_energy_forces(topo, z.reshape(topo.n_atoms, 3))
            g = ef["grad"].copy()
            g[mask_fix] = 0.0
            return ef["total"], g.reshape(-1)

        res = minimize(obj, x_rot.reshape(-1), jac=True, method="L-BFGS-B", options={"maxiter": 60})
        x_cur = res.x.reshape(topo.n_atoms, 3)
        energies.append(float(res.fun))
        frames.append(x_cur.copy())

    e_arr = np.array(energies, dtype=np.float64)
    return {"angles_deg": angles_deg, "energies": e_arr, "relative_energies": e_arr - np.min(e_arr), "frames": frames}


def run_dynamics(
    topo: Topology,
    coords: np.ndarray | None = None,
    *,
    steps: int = 1000,
    dt_fs: float = 0.5,
    ensemble: str = "nve",
    temp_k: float = 298.15,
    friction_ps: float = 1.0,
    seed: int = 42,
    record_every: int = 50,
) -> dict[str, Any]:
    n = topo.n_atoms
    X = np.array(topo.coords if coords is None else coords, dtype=np.float64).reshape(n, 3)
    masses = np.array([a["mass"] for a in topo.atoms], dtype=np.float64)[:, None]
    rng = np.random.default_rng(seed)

    # Maxwell-Boltzmann initial velocities with zero center-of-mass linear momentum
    sigma_v = np.sqrt(KB_KCAL * temp_k * ACCEL_CONV / masses)
    V = rng.normal(0.0, 1.0, size=(n, 3)) * sigma_v
    if n > 1:
        V -= np.sum(masses * V, axis=0, keepdims=True) / np.sum(masses)

    ef = evaluate_energy_forces(topo, X)
    A = ef["forces"] * (ACCEL_CONV / masses)

    def kinetic_kcal(vel: np.ndarray) -> float:
        return float(0.5 * np.sum(masses * vel * vel) / ACCEL_CONV)

    e_pot0 = ef["total"]
    e_kin0 = kinetic_kcal(V)
    e_tot0 = e_pot0 + e_kin0
    max_rel_drift = 0.0
    trace = []
    dof = max(1, 3 * n - 3)
    gamma_fs = friction_ps * 1e-3
    c1 = math.exp(-gamma_fs * dt_fs)
    c2 = math.sqrt(max(0.0, 1.0 - c1 * c1))

    y_w1 = 1.0 / (2.0 - (2.0 ** (1.0 / 3.0)))
    y_w0 = 1.0 - 2.0 * y_w1
    yoshida_subs = (y_w1, y_w0, y_w1)

    for step in range(1, steps + 1):
        if ensemble.lower() == "nve":
            for w_sub in yoshida_subs:
                sub_dt = w_sub * dt_fs
                V = V + 0.5 * sub_dt * A
                X = X + sub_dt * V
                ef = evaluate_energy_forces(topo, X)
                A = ef["forces"] * (ACCEL_CONV / masses)
                V = V + 0.5 * sub_dt * A
        else:
            # BAOAB Langevin integrator (Leimkuhler & Matthews)
            V = V + 0.5 * dt_fs * A
            X = X + 0.5 * dt_fs * V
            V = c1 * V + c2 * sigma_v * rng.normal(0.0, 1.0, size=(n, 3))
            X = X + 0.5 * dt_fs * V
            ef = evaluate_energy_forces(topo, X)
            A = ef["forces"] * (ACCEL_CONV / masses)
            V = V + 0.5 * dt_fs * A

        ek = kinetic_kcal(V)
        et = ef["total"] + ek
        denom = max(1.0, abs(e_tot0), ek)
        max_rel_drift = max(max_rel_drift, abs(et - e_tot0) / denom)
        if step % record_every == 0 or step == steps:
            inst_temp = 2.0 * ek / (dof * KB_KCAL)
            trace.append({"step": step, "time_fs": step * dt_fs, "e_pot": ef["total"], "e_kin": ek, "e_tot": et, "temp_k": inst_temp})

    return {
        "coords": X,
        "velocities": V,
        "e_tot_initial": e_tot0,
        "e_tot_final": trace[-1]["e_tot"],
        "max_relative_drift": max_rel_drift,
        "trace": trace,
    }



def _evaluate_hvp_columns(
    topo: Topology,
    coords: np.ndarray,
    V: np.ndarray,
    *,
    include_solvation: bool = False,
    include_sasa: bool = False,
    solvent_dielectric: float = 78.5,
    soft_r: float = 0.0,
    diel: float | None = None,
) -> np.ndarray:
    """Vectorized nested-.sel analytical Hessian action H(X) @ V for V of shape (N, 3, K)."""
    n = topo.n_atoms
    X = np.asarray(coords, dtype=np.float64).reshape(n, 3)
    K = V.shape[2]
    c = _prepare_arrays(topo)
    hv = np.zeros((n, 3, K), dtype=np.float64)

    if "bi" in c:
        bi, bj, bp = c["bi"], c["bj"], c["b_par"]
        hx, hy, hz = P.bond_hvp(
            X[bi, 0][:, None], X[bi, 1][:, None], X[bi, 2][:, None],
            X[bj, 0][:, None], X[bj, 1][:, None], X[bj, 2][:, None],
            bp[:, 0][:, None], bp[:, 1][:, None], bp[:, 2][:, None],
            V[bi, 0, :] - V[bj, 0, :], V[bi, 1, :] - V[bj, 1, :], V[bi, 2, :] - V[bj, 2, :],
        )
        hb = np.stack([hx, hy, hz], axis=1)
        np.add.at(hv, bi, hb)
        np.add.at(hv, bj, -hb)

    if "uai" in c:
        ai, aj, ak, ap = c["uai"], c["uaj"], c["uak"], c["ua_par"]
        ho = P.uff_angle_hvp(
            X[ai, 0][:, None], X[ai, 1][:, None], X[ai, 2][:, None],
            X[aj, 0][:, None], X[aj, 1][:, None], X[aj, 2][:, None],
            X[ak, 0][:, None], X[ak, 1][:, None], X[ak, 2][:, None],
            ap[:, 0][:, None], ap[:, 1][:, None], ap[:, 2][:, None],
            ap[:, 3][:, None], ap[:, 4][:, None], ap[:, 5][:, None],
            V[ai, 0, :], V[ai, 1, :], V[ai, 2, :],
            V[aj, 0, :], V[aj, 1, :], V[aj, 2, :],
            V[ak, 0, :], V[ak, 1, :], V[ak, 2, :],
        )
        np.add.at(hv, ai, np.stack(ho[0:3], axis=1))
        np.add.at(hv, aj, np.stack(ho[3:6], axis=1))
        np.add.at(hv, ak, np.stack(ho[6:9], axis=1))

    if "mai" in c:
        ai, aj, ak, ap = c["mai"], c["maj"], c["mak"], c["ma_par"]
        ho = P.angle_hvp(
            X[ai, 0][:, None], X[ai, 1][:, None], X[ai, 2][:, None],
            X[aj, 0][:, None], X[aj, 1][:, None], X[aj, 2][:, None],
            X[ak, 0][:, None], X[ak, 1][:, None], X[ak, 2][:, None],
            ap[:, 0][:, None], ap[:, 1][:, None], ap[:, 2][:, None],
            ap[:, 3][:, None], ap[:, 4][:, None], ap[:, 5][:, None],
            ap[:, 6][:, None], ap[:, 7][:, None], ap[:, 8][:, None],
            V[ai, 0, :], V[ai, 1, :], V[ai, 2, :],
            V[aj, 0, :], V[aj, 1, :], V[aj, 2, :],
            V[ak, 0, :], V[ak, 1, :], V[ak, 2, :],
        )
        np.add.at(hv, ai, np.stack(ho[0:3], axis=1))
        np.add.at(hv, aj, np.stack(ho[3:6], axis=1))
        np.add.at(hv, ak, np.stack(ho[6:9], axis=1))

    if "ti" in c:
        ti, tj, tk, tl, tp = c["ti"], c["tj"], c["tk"], c["tl"], c["t_par"]
        ho = P.torsion_hvp(
            X[ti, 0][:, None], X[ti, 1][:, None], X[ti, 2][:, None],
            X[tj, 0][:, None], X[tj, 1][:, None], X[tj, 2][:, None],
            X[tk, 0][:, None], X[tk, 1][:, None], X[tk, 2][:, None],
            X[tl, 0][:, None], X[tl, 1][:, None], X[tl, 2][:, None],
            tp[:, 0][:, None], tp[:, 1][:, None], tp[:, 2][:, None], tp[:, 3][:, None],
            V[ti, 0, :], V[ti, 1, :], V[ti, 2, :],
            V[tj, 0, :], V[tj, 1, :], V[tj, 2, :],
            V[tk, 0, :], V[tk, 1, :], V[tk, 2, :],
            V[tl, 0, :], V[tl, 1, :], V[tl, 2, :],
        )
        np.add.at(hv, ti, np.stack(ho[0:3], axis=1))
        np.add.at(hv, tj, np.stack(ho[3:6], axis=1))
        np.add.at(hv, tk, np.stack(ho[6:9], axis=1))
        np.add.at(hv, tl, np.stack(ho[9:12], axis=1))

    if "oi" in c:
        oi, oj, ok, ol, op = c["oi"], c["oj"], c["ok"], c["ol"], c["o_par"]
        ho = P.oop_hvp(
            X[oi, 0][:, None], X[oi, 1][:, None], X[oi, 2][:, None],
            X[oj, 0][:, None], X[oj, 1][:, None], X[oj, 2][:, None],
            X[ok, 0][:, None], X[ok, 1][:, None], X[ok, 2][:, None],
            X[ol, 0][:, None], X[ol, 1][:, None], X[ol, 2][:, None],
            op[:, None],
            V[oi, 0, :], V[oi, 1, :], V[oi, 2, :],
            V[oj, 0, :], V[oj, 1, :], V[oj, 2, :],
            V[ok, 0, :], V[ok, 1, :], V[ok, 2, :],
            V[ol, 0, :], V[ol, 1, :], V[ol, 2, :],
        )
        np.add.at(hv, oi, np.stack(ho[0:3], axis=1))
        np.add.at(hv, oj, np.stack(ho[3:6], axis=1))
        np.add.at(hv, ok, np.stack(ho[6:9], axis=1))
        np.add.at(hv, ol, np.stack(ho[9:12], axis=1))

    if "ni" in c:
        ni, nk, npa = c["ni"], c["nk"], c["nb_par"]
        dvx = V[ni, 0, :] - V[nk, 0, :]
        dvy = V[ni, 1, :] - V[nk, 1, :]
        dvz = V[ni, 2, :] - V[nk, 2, :]
        hvx, hvy, hvz = P.vdw_hvp(
            X[ni, 0][:, None], X[ni, 1][:, None], X[ni, 2][:, None],
            X[nk, 0][:, None], X[nk, 1][:, None], X[nk, 2][:, None],
            npa[:, 0][:, None], npa[:, 1][:, None], npa[:, 2][:, None], soft_r,
            dvx, dvy, dvz,
        )
        hvdw = np.stack([hvx, hvy, hvz], axis=1)
        np.add.at(hv, ni, hvdw)
        np.add.at(hv, nk, -hvdw)

        d_use = npa[:, 5][:, None] if diel is None else diel
        hex_, hey, hez = P.ele_hvp(
            X[ni, 0][:, None], X[ni, 1][:, None], X[ni, 2][:, None],
            X[nk, 0][:, None], X[nk, 1][:, None], X[nk, 2][:, None],
            npa[:, 3][:, None], npa[:, 4][:, None], d_use, npa[:, 6][:, None], soft_r,
            dvx, dvy, dvz,
        )
        hele = np.stack([hex_, hey, hez], axis=1)
        np.add.at(hv, ni, hele)
        np.add.at(hv, nk, -hele)

    if include_solvation:
        gi, gk = c["gi"], c["gk"]
        if len(gi) > 0:
            gb_pref = -0.5 * (1.0 - 1.0 / solvent_dielectric)
            hgx, hgy, hgz = P.gb_pair_hvp(
                X[gi, 0][:, None], X[gi, 1][:, None], X[gi, 2][:, None],
                X[gk, 0][:, None], X[gk, 1][:, None], X[gk, 2][:, None],
                c["gq"][:, None], c["gri"][:, None], c["grk"][:, None], 2.0 * gb_pref,
                V[gi, 0, :] - V[gk, 0, :], V[gi, 1, :] - V[gk, 1, :], V[gi, 2, :] - V[gk, 2, :],
            )
            hgb = np.stack([hgx, hgy, hgz], axis=1)
            np.add.at(hv, gi, hgb)
            np.add.at(hv, gk, -hgb)

    if include_sasa:
        gi, gk = c["gi"], c["gk"]
        if len(gi) > 0:
            hsx, hsy, hsz = P.sasa_pair_hvp(
                X[gi, 0][:, None], X[gi, 1][:, None], X[gi, 2][:, None],
                X[gk, 0][:, None], X[gk, 1][:, None], X[gk, 2][:, None],
                c["sasa_w"][:, None], c["sasa_inv_s2"][:, None],
                V[gi, 0, :] - V[gk, 0, :], V[gi, 1, :] - V[gk, 1, :], V[gi, 2, :] - V[gk, 2, :],
            )
            hsasa = np.stack([hsx, hsy, hsz], axis=1)
            np.add.at(hv, gi, hsasa)
            np.add.at(hv, gk, -hsasa)

    return hv


def evaluate_hessian_vector_product(
    topo: Topology,
    coords: np.ndarray,
    vector: np.ndarray,
    *,
    include_solvation: bool = False,
    include_sasa: bool = False,
    solvent_dielectric: float = 78.5,
    soft_r: float = 0.0,
    diel: float | None = None,
) -> np.ndarray:
    """Exact O(N_terms) directional Hessian-vector product H(X) @ v from nested .sel autodiff."""
    n = topo.n_atoms
    v_arr = np.asarray(vector, dtype=np.float64)
    orig_shape = v_arr.shape
    V = v_arr.reshape(n, 3, 1)
    hv = _evaluate_hvp_columns(
        topo,
        coords,
        V,
        include_solvation=include_solvation,
        include_sasa=include_sasa,
        solvent_dielectric=solvent_dielectric,
        soft_r=soft_r,
        diel=diel,
    )
    return hv[:, :, 0].reshape(orig_shape)


def evaluate_analytical_hessian(
    topo: Topology,
    coords: np.ndarray,
    *,
    include_solvation: bool = False,
    include_sasa: bool = False,
    solvent_dielectric: float = 78.5,
    soft_r: float = 0.0,
    diel: float | None = None,
) -> np.ndarray:
    """Exact 3N x 3N Cartesian Hessian matrix d^2 E / (dX_a dX_b) assembled purely from nested .sel autodiff."""
    n = topo.n_atoms
    basis = np.eye(3 * n, dtype=np.float64).reshape(n, 3, 3 * n)
    hv = _evaluate_hvp_columns(
        topo,
        coords,
        basis,
        include_solvation=include_solvation,
        include_sasa=include_sasa,
        solvent_dielectric=solvent_dielectric,
        soft_r=soft_r,
        diel=diel,
    )
    return hv.reshape(3 * n, 3 * n)


def compute_sasa_3d(
    topo: Topology,
    coords: np.ndarray | None = None,
    *,
    probe_radius: float = SASA_PROBE_A,
    n_sphere_points: int = 96,
) -> dict[str, Any]:
    """Deterministic Shrake-Rupley Fibonacci-sphere 3D solvent-accessible and polar surface area (3D-PSA)."""
    n = topo.n_atoms
    X = np.asarray(topo.coords if coords is None else coords, dtype=np.float64).reshape(n, 3)
    radii = np.array([a.get("rvdw", ELEMENTS[a["element"]]["rvdw"]) + probe_radius for a in topo.atoms], dtype=np.float64)

    # Golden-spiral unit sphere quadrature points anchored in a body-fixed SE(3)-covariant frame
    idx = np.arange(n_sphere_points, dtype=np.float64) + 0.5
    phi = math.pi * (1.0 + math.sqrt(5.0)) * idx
    cos_th = 1.0 - 2.0 * idx / n_sphere_points
    sin_th = np.sqrt(np.maximum(0.0, 1.0 - cos_th * cos_th))
    local_pts = np.stack([sin_th * np.cos(phi), sin_th * np.sin(phi), cos_th], axis=1)

    e1 = None
    e2 = None
    for k in range(1, n):
        d = X[k] - X[0]
        dn = float(np.linalg.norm(d))
        if dn > 1e-8:
            e1 = d / dn
            break
    if e1 is not None:
        for k in range(1, n):
            d = X[k] - X[0]
            perp = d - float(np.dot(d, e1)) * e1
            pn = float(np.linalg.norm(perp))
            if pn > 1e-6:
                e2 = perp / pn
                break
        if e2 is None:
            # Collinear molecule: rotate local_pts z-axis onto e1 (azimuthal ring symmetry around e1)
            ref = np.array([1.0, 0.0, 0.0]) if abs(float(e1[0])) < 0.9 else np.array([0.0, 1.0, 0.0])
            e2 = ref - float(np.dot(ref, e1)) * e1
            e2 /= float(np.linalg.norm(e2))
        e3 = np.cross(e1, e2)
        frame = np.stack([e2, e3, e1], axis=1)  # columns are body-fixed orthonormal axes; z aligns with e1
        sphere_pts = local_pts @ frame.T
    else:
        sphere_pts = local_pts

    adj_polar_h = set()
    for b in topo.bonds:
        ei = topo.atoms[b["i"]]["element"]
        ej = topo.atoms[b["j"]]["element"]
        if ei == "H" and ej in ("N", "O", "S", "P"):
            adj_polar_h.add(b["i"])
        elif ej == "H" and ei in ("N", "O", "S", "P"):
            adj_polar_h.add(b["j"])

    per_atom = np.zeros(n, dtype=np.float64)
    polar_sasa = 0.0
    apolar_sasa = 0.0
    for i in range(n):
        ri = radii[i]
        pts = X[i][None, :] + ri * sphere_pts
        exposed = np.ones(n_sphere_points, dtype=bool)
        for k in range(n):
            if k == i:
                continue
            rk = radii[k]
            if float(np.linalg.norm(X[i] - X[k])) >= ri + rk:
                continue
            d2 = np.sum((pts - X[k][None, :]) ** 2, axis=1)
            exposed &= d2 >= (rk * rk - 1e-12)
            if not np.any(exposed):
                break
        area = (4.0 * math.pi * ri * ri) * (float(np.sum(exposed)) / n_sphere_points)
        per_atom[i] = area
        el = topo.atoms[i]["element"]
        if el in ("N", "O", "S", "P") or i in adj_polar_h:
            polar_sasa += area
        else:
            apolar_sasa += area

    return {
        "total_sasa_a2": float(np.sum(per_atom)),
        "polar_sasa_a2": float(polar_sasa),
        "apolar_sasa_a2": float(apolar_sasa),
        "per_atom_sasa_a2": per_atom,
    }


def evaluate_dielectric_transfer(
    topo: Topology,
    coords: np.ndarray | None = None,
    *,
    eps_water: float = 78.5,
    eps_membrane: float = 4.0,
) -> dict[str, Any]:
    """Compute water (eps=78.5, GBSA) -> low-dielectric membrane (eps=4.0, GB) transfer dG and 3D-PSA."""
    X = np.asarray(topo.coords if coords is None else coords, dtype=np.float64).reshape(topo.n_atoms, 3)
    ev_water = evaluate_energy_forces(topo, X, include_solvation=True, include_sasa=True, solvent_dielectric=eps_water)
    ev_memb = evaluate_energy_forces(topo, X, include_solvation=True, include_sasa=False, solvent_dielectric=eps_membrane)
    sasa = compute_sasa_3d(topo, X)
    return {
        "g_solv_water_kcal_mol": ev_water["solvation"],
        "g_solv_membrane_kcal_mol": ev_memb["solvation"],
        "dg_water_to_membrane_kcal_mol": float(ev_memb["solvation"] - ev_water["solvation"]),
        "polar_sasa_a2": sasa["polar_sasa_a2"],
        "apolar_sasa_a2": sasa["apolar_sasa_a2"],
        "total_sasa_a2": sasa["total_sasa_a2"],
    }
