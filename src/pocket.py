"""Differentiable ligand-in-pocket pose relaxation, 0.25 A trilinear grids, and strain attribution.

Every trilinear receptor grid interpolation and pairwise receptor-ligand force uses
`src/_potentials_gen.py` compiled from `sel/potentials.sel` via `sel2metal`.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import numpy as np
from scipy.optimize import minimize

import _potentials_gen as P
from omolecule import ELEMENTS, UFF_TYPES, Topology, evaluate_energy_forces, minimize_geometry, rotate_dihedral

RESIDUE_ATOM_CHARGES: dict[tuple[str, str], float] = {
    ("ARG", "NH1"): 0.45, ("ARG", "NH2"): 0.45, ("ARG", "NE"): 0.30, ("ARG", "CZ"): 0.35,
    ("LYS", "NZ"): 0.75,
    ("ASP", "OD1"): -0.55, ("ASP", "OD2"): -0.55, ("ASP", "CG"): 0.35,
    ("GLU", "OE1"): -0.55, ("GLU", "OE2"): -0.55, ("GLU", "CD"): 0.35,
    ("SER", "OG"): -0.42, ("THR", "OG1"): -0.42, ("TYR", "OH"): -0.42,
    ("HIS", "ND1"): -0.28, ("HIS", "NE2"): -0.25,
    ("ASN", "OD1"): -0.45, ("ASN", "ND2"): 0.30,
    ("GLN", "OE1"): -0.45, ("GLN", "NE2"): 0.30,
}


@dataclass
class PocketGrid:
    atoms: list[dict[str, Any]]
    origin: np.ndarray
    spacing: float
    shape: tuple[int, int, int]
    grid_rep: np.ndarray    # 1/r^12 repulsion coefficient grid (coupled to sqrt(eps_lig) * r_lig^6)
    grid_att: np.ndarray    # -2/r^6 attraction coefficient grid (coupled to sqrt(eps_lig) * r_lig^3)
    grid_elec: np.ndarray   # electrostatic potential grid (kcal / (mol * e))
    grid_desolv: np.ndarray # Gaussian hydrophobic/desolvation burial grid


def parse_pocket_pdb(pdb_text: str, *, center: np.ndarray | None = None, radius: float = 12.0) -> list[dict[str, Any]]:
    atoms = []
    for raw in pdb_text.splitlines():
        if not (raw.startswith("ATOM  ") or raw.startswith("HETATM")):
            continue
        atom_name = raw[12:16].strip()
        res_name = raw[17:20].strip()
        chain = raw[21:22].strip() or "A"
        res_seq = int(raw[22:26].strip() or "1")
        x, y, z = float(raw[30:38]), float(raw[38:46]), float(raw[46:54])
        el = (raw[76:78].strip() if len(raw) >= 78 else "") or "".join(ch for ch in atom_name if ch.isalpha())[:1]
        el = el[0].upper() + el[1:].lower()
        if el not in ELEMENTS:
            el = "C"
        q = RESIDUE_ATOM_CHARGES.get((res_name, atom_name))
        if q is None:
            q = -0.42 if atom_name == "O" else (0.28 if atom_name == "N" else (0.38 if atom_name == "C" else 0.0))
        ut_key = {"H": "H_", "C": "C_3", "N": "N_3", "O": "O_3", "S": "S_3_2", "P": "P_3_5", "F": "F_", "Cl": "Cl"}.get(el, "C_3")
        ut = UFF_TYPES[ut_key]
        atoms.append({
            "index": len(atoms),
            "atom_name": atom_name,
            "res_name": res_name,
            "chain": chain,
            "res_seq": res_seq,
            "residue_label": f"{res_name}{res_seq}",
            "element": el,
            "x": x, "y": y, "z": z,
            "charge": float(q),
            "x1": ut["x1"],
            "D1": ut["D1"],
            "rvdw": ELEMENTS[el]["rvdw"],
            "is_hbond_polar": el in ("N", "O", "S"),
            "is_backbone": atom_name in ("N", "CA", "C", "O", "H", "HA"),
        })
    if not atoms:
        raise ValueError("No ATOM/HETATM records found in receptor PDB.")
    pts = np.array([[a["x"], a["y"], a["z"]] for a in atoms], dtype=np.float64)
    ctr = np.mean(pts, axis=0) if center is None else np.asarray(center, dtype=np.float64)
    dists = np.linalg.norm(pts - ctr[None, :], axis=1)
    cropped = [a for a, d in zip(atoms, dists) if d <= radius]
    for idx, a in enumerate(cropped):
        a["index"] = idx
    return cropped


def evaluate_pairwise_pocket(
    topo: Topology,
    coords: np.ndarray,
    pocket_atoms: list[dict[str, Any]],
    *,
    diel_dist_scale: float = 4.0,
    soft_r: float = 0.0,
) -> dict[str, Any]:
    """Exact pairwise receptor-ligand intermolecular potential using sel2metal vdw_eg + ele_eg."""
    n_lig = topo.n_atoms
    X = np.asarray(coords, dtype=np.float64).reshape(n_lig, 3)
    P_xyz = np.array([[a["x"], a["y"], a["z"]] for a in pocket_atoms], dtype=np.float64)
    P_q = np.array([a["charge"] for a in pocket_atoms], dtype=np.float64)
    P_x1 = np.array([a["x1"] for a in pocket_atoms], dtype=np.float64)
    P_d1 = np.array([a["D1"] for a in pocket_atoms], dtype=np.float64)

    lig_grad = np.zeros((n_lig, 3), dtype=np.float64)
    rec_grad = np.zeros((len(pocket_atoms), 3), dtype=np.float64)
    per_lig = [{"steric": 0.0, "electrostatic": 0.0, "hbond": 0.0, "hydrophobic": 0.0} for _ in range(n_lig)]
    per_res: dict[str, dict[str, float]] = {}

    e_steric = e_elec = e_desolv = 0.0
    for i in range(n_lig):
        a_lig = topo.atoms[i]
        ut_lig = UFF_TYPES.get(a_lig["uffType"], UFF_TYPES["C_3"])
        r_star = np.sqrt(ut_lig["x1"] * P_x1)
        eps = np.sqrt(ut_lig["D1"] * P_d1)
        ev, gvx, gvy, gvz = P.vdw_eg(X[i, 0], X[i, 1], X[i, 2], P_xyz[:, 0], P_xyz[:, 1], P_xyz[:, 2], r_star, eps, 1.0, soft_r)
        ee, gex, gey, gez = P.ele_eg(
            X[i, 0], X[i, 1], X[i, 2], P_xyz[:, 0], P_xyz[:, 1], P_xyz[:, 2],
            a_lig["charge"] * P_q, 1.0, diel_dist_scale, 0.25, soft_r,
        )
        # Smooth Gaussian hydrophobic contact reward between nonpolar carbons (captured identically in grid_desolv!)
        dx = X[i, 0] - P_xyz[:, 0]
        dy = X[i, 1] - P_xyz[:, 1]
        dz = X[i, 2] - P_xyz[:, 2]
        r2 = dx * dx + dy * dy + dz * dz
        is_nonpolar_lig = 1.0 if a_lig["element"] in ("C", "Cl", "Br", "S") and abs(a_lig["charge"]) < 0.25 else 0.0
        rec_nonpolar = np.array([1.0 if pa["element"] == "C" else 0.0 for pa in pocket_atoms], dtype=np.float64)
        eh = -0.035 * is_nonpolar_lig * rec_nonpolar * np.exp(-r2 / (2.0 * 3.8 * 3.8))
        gh_fac = -2.0 * eh / (2.0 * 3.8 * 3.8)
        ghx, ghy, ghz = gh_fac * dx, gh_fac * dy, gh_fac * dz

        e_steric += float(np.sum(ev))
        e_elec += float(np.sum(ee))
        e_desolv += float(np.sum(eh))

        gx_all = gvx + gex + ghx
        gy_all = gvy + gey + ghy
        gz_all = gvz + gez + ghz
        lig_grad[i] += [float(np.sum(gx_all)), float(np.sum(gy_all)), float(np.sum(gz_all))]
        rec_grad -= np.stack([gx_all, gy_all, gz_all], axis=1)

        per_lig[i]["steric"] = float(np.sum(ev))
        per_lig[i]["electrostatic"] = float(np.sum(ee))
        per_lig[i]["hydrophobic"] = float(np.sum(eh))
        for p_idx, pa in enumerate(pocket_atoms):
            rl = pa["residue_label"]
            entry = per_res.setdefault(rl, {"steric": 0.0, "electrostatic": 0.0, "hydrophobic": 0.0, "total": 0.0})
            s_v, e_v, h_v = float(ev[p_idx]), float(ee[p_idx]), float(eh[p_idx])
            entry["steric"] += s_v
            entry["electrostatic"] += e_v
            entry["hydrophobic"] += h_v
            entry["total"] += s_v + e_v + h_v
            if a_lig["element"] in ("N", "O") and pa["is_hbond_polar"] and r2[p_idx] < 12.25 and e_v < 0.0:
                per_lig[i]["hbond"] += e_v

    return {
        "intermolecular": e_steric + e_elec + e_desolv,
        "steric": e_steric,
        "electrostatic": e_elec,
        "hydrophobic": e_desolv,
        "lig_forces": -lig_grad,
        "lig_grad": lig_grad,
        "rec_grad": rec_grad,
        "per_ligand_atom": per_lig,
        "per_residue": per_res,
    }


def build_pocket_grid(
    pocket_atoms: list[dict[str, Any]],
    *,
    bounds_center: np.ndarray | None = None,
    half_extent: float = 6.0,
    spacing: float = 0.25,
    diel_dist_scale: float = 4.0,
) -> PocketGrid:
    """Precompute 0.25 A 3D trilinear receptor grids factorizing exact UFF LJ 12-6 + buffered Coulomb + hydrophobic burial."""
    P_xyz = np.array([[a["x"], a["y"], a["z"]] for a in pocket_atoms], dtype=np.float64)
    P_q = np.array([a["charge"] for a in pocket_atoms], dtype=np.float64)
    P_x1 = np.array([a["x1"] for a in pocket_atoms], dtype=np.float64)
    P_d1 = np.array([a["D1"] for a in pocket_atoms], dtype=np.float64)
    P_np = np.array([1.0 if a["element"] == "C" else 0.0 for a in pocket_atoms], dtype=np.float64)

    # Note: for geometric-mean UFF rules r_star = sqrt(x_lig * x_rec), eps = sqrt(D_lig * D_rec):
    #   eps * ((r_star / r)^12 - 2 * (r_star / r)^6)
    # = (sqrt(D_lig) * x_lig^6) * sum_rec [sqrt(D_rec) * x_rec^6 / r^12]
    # + (sqrt(D_lig) * x_lig^3) * sum_rec [-2 * sqrt(D_rec) * x_rec^3 / r^6]
    # This factorizes EXACTLY across every ligand atom type with ZERO probe approximation error!
    c12_rec = np.sqrt(P_d1) * (P_x1 ** 6)
    c6_rec = -2.0 * np.sqrt(P_d1) * (P_x1 ** 3)

    ctr = np.mean(P_xyz, axis=0) if bounds_center is None else np.asarray(bounds_center, dtype=np.float64)
    origin = ctr - half_extent
    n_pts = int(round(2.0 * half_extent / spacing)) + 1
    xs = origin[0] + np.arange(n_pts) * spacing
    ys = origin[1] + np.arange(n_pts) * spacing
    zs = origin[2] + np.arange(n_pts) * spacing
    GX, GY, GZ = np.meshgrid(xs, ys, zs, indexing="ij")

    grid_rep = np.zeros((n_pts, n_pts, n_pts), dtype=np.float64)
    grid_att = np.zeros((n_pts, n_pts, n_pts), dtype=np.float64)
    grid_elec = np.zeros((n_pts, n_pts, n_pts), dtype=np.float64)
    grid_desolv = np.zeros((n_pts, n_pts, n_pts), dtype=np.float64)
    coulomb = 3320716.0 / 10000.0

    for a_idx in range(len(pocket_atoms)):
        dx = GX - P_xyz[a_idx, 0]
        dy = GY - P_xyz[a_idx, 1]
        dz = GZ - P_xyz[a_idx, 2]
        r2 = np.maximum(0.36, dx * dx + dy * dy + dz * dz)  # cap interior singularity inside r < 0.6 A core
        r = np.sqrt(r2)
        r6 = r2 * r2 * r2
        grid_rep += c12_rec[a_idx] / (r6 * r6)
        grid_att += c6_rec[a_idx] / r6
        if abs(P_q[a_idx]) > 1e-12:
            grid_elec += (coulomb * P_q[a_idx]) / (diel_dist_scale * (r + 0.25))
        if P_np[a_idx] > 0.0:
            grid_desolv += -0.035 * np.exp(-(dx * dx + dy * dy + dz * dz) / (2.0 * 3.8 * 3.8))

    return PocketGrid(
        atoms=pocket_atoms,
        origin=origin,
        spacing=spacing,
        shape=(n_pts, n_pts, n_pts),
        grid_rep=grid_rep,
        grid_att=grid_att,
        grid_elec=grid_elec,
        grid_desolv=grid_desolv,
    )


def _sample_trilinear_sel(grid: np.ndarray, origin: np.ndarray, spacing: float, pts: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Evaluate 3D trilinear grid & exact symbolic gradient via sel2metal `trilinear_eg`."""
    inv_h = 1.0 / spacing
    nx, ny, nz = grid.shape
    rel = (pts - origin[None, :]) * inv_h
    ix = np.clip(np.floor(rel[:, 0]).astype(int), 0, nx - 2)
    iy = np.clip(np.floor(rel[:, 1]).astype(int), 0, ny - 2)
    iz = np.clip(np.floor(rel[:, 2]).astype(int), 0, nz - 2)
    x0 = origin[0] + ix * spacing
    y0 = origin[1] + iy * spacing
    z0 = origin[2] + iz * spacing

    e, gx, gy, gz = P.trilinear_eg(
        pts[:, 0], pts[:, 1], pts[:, 2],
        x0, y0, z0, inv_h,
        grid[ix, iy, iz], grid[ix + 1, iy, iz], grid[ix, iy + 1, iz], grid[ix + 1, iy + 1, iz],
        grid[ix, iy, iz + 1], grid[ix + 1, iy, iz + 1], grid[ix, iy + 1, iz + 1], grid[ix + 1, iy + 1, iz + 1],
    )
    return e, np.stack([gx, gy, gz], axis=1)


def evaluate_grid_pose(topo: Topology, coords: np.ndarray, pgrid: PocketGrid, *, unbound_min_energy: float | None = None) -> dict[str, Any]:
    n = topo.n_atoms
    X = np.asarray(coords, dtype=np.float64).reshape(n, 3)
    intra = evaluate_energy_forces(topo, X)

    w_rep = np.zeros(n, dtype=np.float64)
    w_att = np.zeros(n, dtype=np.float64)
    w_ele = np.zeros(n, dtype=np.float64)
    w_hyd = np.zeros(n, dtype=np.float64)
    for i, a in enumerate(topo.atoms):
        ut = UFF_TYPES.get(a["uffType"], UFF_TYPES["C_3"])
        sq_d = math.sqrt(ut["D1"])
        w_rep[i] = sq_d * (ut["x1"] ** 6)
        w_att[i] = sq_d * (ut["x1"] ** 3)
        w_ele[i] = a["charge"]
        w_hyd[i] = 1.0 if (a["element"] in ("C", "Cl", "Br", "S") and abs(a["charge"]) < 0.25) else 0.0

    e_rep, g_rep = _sample_trilinear_sel(pgrid.grid_rep, pgrid.origin, pgrid.spacing, X)
    e_att, g_att = _sample_trilinear_sel(pgrid.grid_att, pgrid.origin, pgrid.spacing, X)
    e_ele, g_ele = _sample_trilinear_sel(pgrid.grid_elec, pgrid.origin, pgrid.spacing, X)
    e_hyd, g_hyd = _sample_trilinear_sel(pgrid.grid_desolv, pgrid.origin, pgrid.spacing, X)

    atom_steric = w_rep * e_rep + w_att * e_att
    atom_elec = w_ele * e_ele
    atom_hyd = w_hyd * e_hyd
    inter_grad = (
        w_rep[:, None] * g_rep
        + w_att[:, None] * g_att
        + w_ele[:, None] * g_ele
        + w_hyd[:, None] * g_hyd
    )

    e_inter = float(np.sum(atom_steric + atom_elec + atom_hyd))
    ref_min = unbound_min_energy if unbound_min_energy is not None else minimize_geometry(topo)["energy"]
    e_strain = max(0.0, float(intra["total"] - ref_min))
    total_grad = intra["grad"] + inter_grad
    return {
        "total_score": e_inter + e_strain,
        "intermolecular": e_inter,
        "internal_strain": e_strain,
        "intra_total": intra["total"],
        "unbound_min_energy": ref_min,
        "steric": float(np.sum(atom_steric)),
        "electrostatic": float(np.sum(atom_elec)),
        "hydrophobic": float(np.sum(atom_hyd)),
        "atom_steric": atom_steric,
        "atom_electrostatic": atom_elec,
        "atom_hydrophobic": atom_hyd,
        "forces": -total_grad,
        "grad": total_grad,
    }


def relax_pose_in_pocket(
    topo: Topology,
    pgrid: PocketGrid,
    *,
    initial_coords: np.ndarray | None = None,
    n_poses: int = 8,
    flexible_residue_labels: set[str] | None = None,
    seed: int = 42,
) -> dict[str, Any]:
    rng = np.random.default_rng(seed)
    unbound = minimize_geometry(topo, initial_coords)
    e_unbound_min = unbound["energy"]
    x_unbound = unbound["coords"] - np.mean(unbound["coords"], axis=0, keepdims=True)
    pocket_ctr = pgrid.origin + 0.5 * pgrid.spacing * (np.array(pgrid.shape, dtype=np.float64) - 1.0)

    poses = []
    for p_idx in range(n_poses):
        # Random SO(3) rotation + small translation inside pocket + rotatable torsion kicks
        xt = x_unbound.copy()
        if p_idx > 0:
            q_rand = rng.normal(size=4)
            q_rand /= np.linalg.norm(q_rand) + 1e-15
            w, xq, yq, zq = q_rand
            R = np.array([
                [1 - 2*(yq*yq + zq*zq), 2*(xq*yq - w*zq), 2*(xq*zq + w*yq)],
                [2*(xq*yq + w*zq), 1 - 2*(xq*xq + zq*zq), 2*(yq*zq - w*xq)],
                [2*(xq*zq - w*yq), 2*(yq*zq + w*xq), 1 - 2*(xq*xq + yq*yq)],
            ])
            xt = xt @ R.T
            for rb in topo.rotatable_bonds:
                xt = rotate_dihedral(xt, rb["j"], rb["k"], rb["movingAtoms"], float(rng.uniform(-90.0, 90.0)))
            xt += pocket_ctr[None, :] + rng.uniform(-1.0, 1.0, size=(1, 3))
        else:
            xt += pocket_ctr[None, :] if initial_coords is None else np.mean(np.asarray(initial_coords).reshape(-1, 3), axis=0, keepdims=True)

        def obj_grid(z: np.ndarray) -> tuple[float, np.ndarray]:
            ev = evaluate_grid_pose(topo, z.reshape(topo.n_atoms, 3), pgrid, unbound_min_energy=e_unbound_min)
            return ev["intra_total"] + ev["intermolecular"], ev["grad"].reshape(-1)

        res = minimize(obj_grid, xt.reshape(-1), jac=True, method="L-BFGS-B", options={"maxiter": 120})
        x_opt = res.x.reshape(topo.n_atoms, 3)

        # Optional joint co-relaxation of selected flexible pocket sidechain atoms!
        rec_atoms = [dict(a) for a in pgrid.atoms]
        if flexible_residue_labels:
            flex_idx = [idx for idx, a in enumerate(rec_atoms) if a["residue_label"] in flexible_residue_labels and not a["is_backbone"]]
            if flex_idx:
                x0_flex = np.array([[rec_atoms[idx]["x"], rec_atoms[idx]["y"], rec_atoms[idx]["z"]] for idx in flex_idx], dtype=np.float64)

                def obj_joint(z_joint: np.ndarray) -> tuple[float, np.ndarray]:
                    xl = z_joint[:3 * topo.n_atoms].reshape(topo.n_atoms, 3)
                    xf = z_joint[3 * topo.n_atoms:].reshape(len(flex_idx), 3)
                    for k_f, r_i in enumerate(flex_idx):
                        rec_atoms[r_i]["x"], rec_atoms[r_i]["y"], rec_atoms[r_i]["z"] = float(xf[k_f, 0]), float(xf[k_f, 1]), float(xf[k_f, 2])
                    intra = evaluate_energy_forces(topo, xl)
                    pw = evaluate_pairwise_pocket(topo, xl, rec_atoms)
                    # Harmonic sidechain tether (2.5 kcal/(mol*A^2)) keeping sidechains physically anchored to C-alpha
                    disp = xf - x0_flex
                    e_tether = float(1.25 * np.sum(disp * disp))
                    g_flex = pw["rec_grad"][flex_idx] + 2.5 * disp
                    return intra["total"] + pw["intermolecular"] + e_tether, np.concatenate([
                        (intra["grad"] + pw["lig_grad"]).reshape(-1),
                        g_flex.reshape(-1),
                    ])

                z0 = np.concatenate([x_opt.reshape(-1), x0_flex.reshape(-1)])
                rj = minimize(obj_joint, z0, jac=True, method="L-BFGS-B", options={"maxiter": 60})
                x_opt = rj.x[:3 * topo.n_atoms].reshape(topo.n_atoms, 3)
                xf_opt = rj.x[3 * topo.n_atoms:].reshape(len(flex_idx), 3)
                for k_f, r_i in enumerate(flex_idx):
                    rec_atoms[r_i]["x"], rec_atoms[r_i]["y"], rec_atoms[r_i]["z"] = float(xf_opt[k_f, 0]), float(xf_opt[k_f, 1]), float(xf_opt[k_f, 2])

        intra_f = evaluate_energy_forces(topo, x_opt)
        pw_f = evaluate_pairwise_pocket(topo, x_opt, rec_atoms)
        strain = max(0.0, float(intra_f["total"] - e_unbound_min))
        poses.append({
            "coords": x_opt,
            "pocket_atoms": rec_atoms,
            "total_score": pw_f["intermolecular"] + strain,
            "intermolecular": pw_f["intermolecular"],
            "internal_strain": strain,
            "unbound_min_energy": e_unbound_min,
            "steric": pw_f["steric"],
            "electrostatic": pw_f["electrostatic"],
            "hydrophobic": pw_f["hydrophobic"],
            "per_ligand_atom": pw_f["per_ligand_atom"],
            "per_residue": pw_f["per_residue"],
        })

    poses.sort(key=lambda p: p["total_score"])
    return {"best_pose": poses[0], "poses": poses, "unbound_min_energy": e_unbound_min}



def _sample_trilinear_hvp_sel(grid: np.ndarray, origin: np.ndarray, spacing: float, pts: np.ndarray, vec: np.ndarray) -> np.ndarray:
    """Evaluate exact intra-voxel second-derivative HVP of 3D trilinear grid via sel2metal `trilinear_hvp`."""
    inv_h = 1.0 / spacing
    nx, ny, nz = grid.shape
    rel = (pts - origin[None, :]) * inv_h
    ix = np.clip(np.floor(rel[:, 0]).astype(int), 0, nx - 2)
    iy = np.clip(np.floor(rel[:, 1]).astype(int), 0, ny - 2)
    iz = np.clip(np.floor(rel[:, 2]).astype(int), 0, nz - 2)
    x0 = origin[0] + ix * spacing
    y0 = origin[1] + iy * spacing
    z0 = origin[2] + iz * spacing

    hx, hy, hz = P.trilinear_hvp(
        pts[:, 0], pts[:, 1], pts[:, 2],
        x0, y0, z0, inv_h,
        grid[ix, iy, iz], grid[ix + 1, iy, iz], grid[ix, iy + 1, iz], grid[ix + 1, iy + 1, iz],
        grid[ix, iy, iz + 1], grid[ix + 1, iy, iz + 1], grid[ix, iy + 1, iz + 1], grid[ix + 1, iy + 1, iz + 1],
        vec[:, 0], vec[:, 1], vec[:, 2],
    )
    return np.stack([hx, hy, hz], axis=1)


def evaluate_grid_pose_hvp(topo: Topology, coords: np.ndarray, vector: np.ndarray, pgrid: PocketGrid) -> np.ndarray:
    """Exact directional Hessian-vector product H_pose(X) @ v combining intramolecular + trilinear receptor grid."""
    from omolecule import evaluate_hessian_vector_product

    n = topo.n_atoms
    X = np.asarray(coords, dtype=np.float64).reshape(n, 3)
    v_arr = np.asarray(vector, dtype=np.float64)
    orig_shape = v_arr.shape
    V = v_arr.reshape(n, 3)

    hv_intra = evaluate_hessian_vector_product(topo, X, V)
    w_rep = np.zeros(n, dtype=np.float64)
    w_att = np.zeros(n, dtype=np.float64)
    w_ele = np.zeros(n, dtype=np.float64)
    w_hyd = np.zeros(n, dtype=np.float64)
    for i, a in enumerate(topo.atoms):
        ut = UFF_TYPES.get(a["uffType"], UFF_TYPES["C_3"])
        sq_d = math.sqrt(ut["D1"])
        w_rep[i] = sq_d * (ut["x1"] ** 6)
        w_att[i] = sq_d * (ut["x1"] ** 3)
        w_ele[i] = a["charge"]
        w_hyd[i] = 1.0 if (a["element"] in ("C", "Cl", "Br", "S") and abs(a["charge"]) < 0.25) else 0.0

    hv_inter = (
        w_rep[:, None] * _sample_trilinear_hvp_sel(pgrid.grid_rep, pgrid.origin, pgrid.spacing, X, V)
        + w_att[:, None] * _sample_trilinear_hvp_sel(pgrid.grid_att, pgrid.origin, pgrid.spacing, X, V)
        + w_ele[:, None] * _sample_trilinear_hvp_sel(pgrid.grid_elec, pgrid.origin, pgrid.spacing, X, V)
        + w_hyd[:, None] * _sample_trilinear_hvp_sel(pgrid.grid_desolv, pgrid.origin, pgrid.spacing, X, V)
    )
    return (hv_intra + hv_inter).reshape(orig_shape)
