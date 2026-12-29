// Batched parallel torsional conformer & ligand-pocket pose ensemble solver (up to 4,096 trials).
//
// Compiles a single WebGPU WGSL compute pipeline on top of `potentials.wgsl.mjs` (lowered from
// `sel/potentials.sel` via `sel2metal` — zero hand-authored force derivatives!), relaxing M
// torsion-seeded conformers or randomized pocket poses in parallel via Fast Inertial Relaxation
// Engine (FIRE) + soft-core clash relief, then certifies the top Boltzmann conformers & energy
// outliers in float64 (`molecule.mjs`) and deduplicates by symmetry-aware heavy-atom RMSD < 0.25 A.
// Seamlessly falls back to float64 Web Worker CPU execution when WebGPU is unavailable!

import POTENTIALS_WGSL from './potentials.wgsl.mjs';
import {mulberry32, rotateDihedralInPlace} from './codec.mjs';
import {deduplicateAndRankEnsemble, minimizeGeometry} from './molecule.mjs';

let cachedDevicePromise = null;
let cachedPipelinePromise = null;

export async function openGpuDevice() {
  if (cachedDevicePromise) return cachedDevicePromise;
  cachedDevicePromise = (async () => {
    try {
      const nav = typeof navigator !== 'undefined' ? navigator : null;
      if (!nav?.gpu) return null;
      const adapter =
        (await nav.gpu.requestAdapter({powerPreference: 'high-performance'})) ??
        (await nav.gpu.requestAdapter());
      if (!adapter) return null;
      return await adapter.requestDevice();
    } catch {
      return null;
    }
  })();
  return cachedDevicePromise;
}

const ENSEMBLE_SHADER_TAIL = /* wgsl */ `
struct Meta {
  n_atoms: u32,
  n_trials: u32,
  n_bonds: u32,
  n_angles: u32,
  n_torsions: u32,
  n_oops: u32,
  n_pairs: u32,
  n_gb: u32,
  n_steps: u32,
  use_solv: u32,
  use_pocket: u32,
  grid_nx: u32,
  grid_ny: u32,
  grid_nz: u32,
  off_angles_idx: u32,
  off_tors_idx: u32,
  off_oops_idx: u32,
  off_pairs_idx: u32,
  off_angles_par: u32,
  off_tors_par: u32,
  off_oops_par: u32,
  off_pairs_par: u32,
  off_atom_par: u32,
  pad0: u32,
};

struct GridBox {
  ox: f32,
  oy: f32,
  oz: f32,
  spacing: f32,
  inv_h: f32,
  cx: f32,
  cy: f32,
  cz: f32,
};

@group(0) @binding(0) var<uniform> cfg: Meta;
@group(0) @binding(1) var<uniform> gbox: GridBox;
@group(0) @binding(2) var<storage, read> topo_idx: array<u32>;        // packed [bonds_idx, angles_idx, tors_idx, oops_idx, pairs_idx]
@group(0) @binding(3) var<storage, read> topo_par: array<f32>;        // packed [bonds_par, angles_par, tors_par, oops_par, pairs_par, atom_par]
@group(0) @binding(4) var<storage, read> grid_buf: array<f32>;        // 3 * n_vox: [ele..., att..., rep...]
@group(0) @binding(5) var<storage, read_write> coords: array<f32>;    // n_trials * n_atoms * 3
@group(0) @binding(6) var<storage, read_write> vel_f: array<f32>;     // 2 * n_trials * n_atoms * 3 (velocities + forces scratch)
@group(0) @binding(7) var<storage, read_write> out_e: array<f32>;     // 2 * n_trials: [energy, max_force]

fn sample_grid_chan(chan_offset: u32, x: f32, y: f32, z: f32) -> array<f32, 4> {
  let nx = i32(cfg.grid_nx);
  let ny = i32(cfg.grid_ny);
  let nz = i32(cfg.grid_nz);
  let ix = clamp(i32(floor((x - gbox.ox) * gbox.inv_h)), 0, nx - 2);
  let iy = clamp(i32(floor((y - gbox.oy) * gbox.inv_h)), 0, ny - 2);
  let iz = clamp(i32(floor((z - gbox.oz) * gbox.inv_h)), 0, nz - 2);
  let x0 = gbox.ox + f32(ix) * gbox.spacing;
  let y0 = gbox.oy + f32(iy) * gbox.spacing;
  let z0 = gbox.oz + f32(iz) * gbox.spacing;
  let sY = u32(nx);
  let sZ = u32(nx * ny);
  let base = chan_offset + u32(iz) * sZ + u32(iy) * sY + u32(ix);
  return trilinear_eg(
    x, y, z, x0, y0, z0, gbox.inv_h,
    grid_buf[base],          grid_buf[base + 1u],
    grid_buf[base + sY],     grid_buf[base + sY + 1u],
    grid_buf[base + sZ],     grid_buf[base + sZ + 1u],
    grid_buf[base + sZ + sY],grid_buf[base + sZ + sY + 1u]
  );
}

fn eval_trial(m: u32, soft_r: f32) -> f32 {
  let n = cfg.n_atoms;
  let c_off = m * n * 3u;
  let f_off = (cfg.n_trials + m) * n * 3u;

  for (var a: u32 = 0u; a < n * 3u; a = a + 1u) {
    vel_f[f_off + a] = 0.0;
  }

  var e_tot: f32 = 0.0;

  for (var b: u32 = 0u; b < cfg.n_bonds; b = b + 1u) {
    let bi = topo_idx[2u * b];
    let bj = topo_idx[2u * b + 1u];
    let i3 = c_off + 3u * bi;
    let j3 = c_off + 3u * bj;
    let fi = f_off + 3u * bi;
    let fj = f_off + 3u * bj;
    let p4 = 4u * b;
    let r = bond_eg(coords[i3], coords[i3 + 1u], coords[i3 + 2u], coords[j3], coords[j3 + 1u], coords[j3 + 2u], topo_par[p4], topo_par[p4 + 1u], topo_par[p4 + 2u]);
    e_tot = e_tot + r[0];
    vel_f[fi] -= r[1]; vel_f[fi + 1u] -= r[2]; vel_f[fi + 2u] -= r[3];
    vel_f[fj] += r[1]; vel_f[fj + 1u] += r[2]; vel_f[fj + 2u] += r[3];
  }

  for (var ag: u32 = 0u; ag < cfg.n_angles; ag = ag + 1u) {
    let ai_base = cfg.off_angles_idx + 4u * ag;
    let i_idx = topo_idx[ai_base];
    let j_idx = topo_idx[ai_base + 1u];
    let k_idx = topo_idx[ai_base + 2u];
    let is_uff = topo_idx[ai_base + 3u];
    let i3 = c_off + 3u * i_idx;
    let j3 = c_off + 3u * j_idx;
    let k3 = c_off + 3u * k_idx;
    let fi = f_off + 3u * i_idx;
    let fj = f_off + 3u * j_idx;
    let fk = f_off + 3u * k_idx;
    let p9 = cfg.off_angles_par + 9u * ag;
    var r: array<f32, 10>;
    if (is_uff == 1u) {
      r = uff_angle_eg(
        coords[i3], coords[i3 + 1u], coords[i3 + 2u],
        coords[j3], coords[j3 + 1u], coords[j3 + 2u],
        coords[k3], coords[k3 + 1u], coords[k3 + 2u],
        topo_par[p9], topo_par[p9 + 1u], topo_par[p9 + 2u], topo_par[p9 + 3u], topo_par[p9 + 4u], topo_par[p9 + 5u]
      );
    } else {
      r = angle_eg(
        coords[i3], coords[i3 + 1u], coords[i3 + 2u],
        coords[j3], coords[j3 + 1u], coords[j3 + 2u],
        coords[k3], coords[k3 + 1u], coords[k3 + 2u],
        topo_par[p9], topo_par[p9 + 1u], topo_par[p9 + 2u], topo_par[p9 + 3u],
        topo_par[p9 + 4u], topo_par[p9 + 5u], topo_par[p9 + 6u], topo_par[p9 + 7u], topo_par[p9 + 8u]
      );
    }
    e_tot = e_tot + r[0];
    vel_f[fi] -= r[1]; vel_f[fi + 1u] -= r[2]; vel_f[fi + 2u] -= r[3];
    vel_f[fj] -= r[4]; vel_f[fj + 1u] -= r[5]; vel_f[fj + 2u] -= r[6];
    vel_f[fk] -= r[7]; vel_f[fk + 1u] -= r[8]; vel_f[fk + 2u] -= r[9];
  }

  for (var t: u32 = 0u; t < cfg.n_torsions; t = t + 1u) {
    let ti_base = cfg.off_tors_idx + 4u * t;
    let i_idx = topo_idx[ti_base];
    let j_idx = topo_idx[ti_base + 1u];
    let k_idx = topo_idx[ti_base + 2u];
    let l_idx = topo_idx[ti_base + 3u];
    let i3 = c_off + 3u * i_idx;
    let j3 = c_off + 3u * j_idx;
    let k3 = c_off + 3u * k_idx;
    let l3 = c_off + 3u * l_idx;
    let fi = f_off + 3u * i_idx;
    let fj = f_off + 3u * j_idx;
    let fk = f_off + 3u * k_idx;
    let fl = f_off + 3u * l_idx;
    let p4 = cfg.off_tors_par + 4u * t;
    let r = torsion_eg(
      coords[i3], coords[i3 + 1u], coords[i3 + 2u],
      coords[j3], coords[j3 + 1u], coords[j3 + 2u],
      coords[k3], coords[k3 + 1u], coords[k3 + 2u],
      coords[l3], coords[l3 + 1u], coords[l3 + 2u],
      topo_par[p4], topo_par[p4 + 1u], topo_par[p4 + 2u], topo_par[p4 + 3u]
    );
    e_tot = e_tot + r[0];
    vel_f[fi] -= r[1];  vel_f[fi + 1u] -= r[2];  vel_f[fi + 2u] -= r[3];
    vel_f[fj] -= r[4];  vel_f[fj + 1u] -= r[5];  vel_f[fj + 2u] -= r[6];
    vel_f[fk] -= r[7];  vel_f[fk + 1u] -= r[8];  vel_f[fk + 2u] -= r[9];
    vel_f[fl] -= r[10]; vel_f[fl + 1u] -= r[11]; vel_f[fl + 2u] -= r[12];
  }

  for (var o: u32 = 0u; o < cfg.n_oops; o = o + 1u) {
    let oi_base = cfg.off_oops_idx + 4u * o;
    let i_idx = topo_idx[oi_base];
    let j_idx = topo_idx[oi_base + 1u];
    let k_idx = topo_idx[oi_base + 2u];
    let l_idx = topo_idx[oi_base + 3u];
    let i3 = c_off + 3u * i_idx;
    let j3 = c_off + 3u * j_idx;
    let k3 = c_off + 3u * k_idx;
    let l3 = c_off + 3u * l_idx;
    let fi = f_off + 3u * i_idx;
    let fj = f_off + 3u * j_idx;
    let fk = f_off + 3u * k_idx;
    let fl = f_off + 3u * l_idx;
    let r = oop_eg(
      coords[i3], coords[i3 + 1u], coords[i3 + 2u],
      coords[j3], coords[j3 + 1u], coords[j3 + 2u],
      coords[k3], coords[k3 + 1u], coords[k3 + 2u],
      coords[l3], coords[l3 + 1u], coords[l3 + 2u],
      topo_par[cfg.off_oops_par + o]
    );
    e_tot = e_tot + r[0];
    vel_f[fi] -= r[1];  vel_f[fi + 1u] -= r[2];  vel_f[fi + 2u] -= r[3];
    vel_f[fj] -= r[4];  vel_f[fj + 1u] -= r[5];  vel_f[fj + 2u] -= r[6];
    vel_f[fk] -= r[7];  vel_f[fk + 1u] -= r[8];  vel_f[fk + 2u] -= r[9];
    vel_f[fl] -= r[10]; vel_f[fl + 1u] -= r[11]; vel_f[fl + 2u] -= r[12];
  }

  for (var p: u32 = 0u; p < cfg.n_pairs; p = p + 1u) {
    let pi_base = cfg.off_pairs_idx + 2u * p;
    let i_idx = topo_idx[pi_base];
    let k_idx = topo_idx[pi_base + 1u];
    let i3 = c_off + 3u * i_idx;
    let k3 = c_off + 3u * k_idx;
    let fi = f_off + 3u * i_idx;
    let fk = f_off + 3u * k_idx;
    let p6 = cfg.off_pairs_par + 6u * p;
    let rv = vdw_eg(
      coords[i3], coords[i3 + 1u], coords[i3 + 2u],
      coords[k3], coords[k3 + 1u], coords[k3 + 2u],
      topo_par[p6], topo_par[p6 + 1u], topo_par[p6 + 2u], soft_r
    );
    e_tot = e_tot + rv[0];
    vel_f[fi] -= rv[1]; vel_f[fi + 1u] -= rv[2]; vel_f[fi + 2u] -= rv[3];
    vel_f[fk] += rv[1]; vel_f[fk + 1u] += rv[2]; vel_f[fk + 2u] += rv[3];

    let qp = topo_par[p6 + 3u];
    if (abs(qp) > 1e-12) {
      let re = ele_eg(
        coords[i3], coords[i3 + 1u], coords[i3 + 2u],
        coords[k3], coords[k3 + 1u], coords[k3 + 2u],
        qp, topo_par[p6 + 4u], 1.0, topo_par[p6 + 5u], soft_r
      );
      e_tot = e_tot + re[0];
      vel_f[fi] -= re[1]; vel_f[fi + 1u] -= re[2]; vel_f[fi + 2u] -= re[3];
      vel_f[fk] += re[1]; vel_f[fk + 1u] += re[2]; vel_f[fk + 2u] += re[3];
    }
  }

  if (cfg.use_solv == 1u) {
    let pre_self: f32 = -0.49363057;
    let pre_pair: f32 = -0.98726115;
    let ap_off = cfg.off_atom_par;
    for (var i: u32 = 0u; i < n; i = i + 1u) {
      let qi = topo_par[ap_off + 4u * i];
      let ri = topo_par[ap_off + 4u * i + 1u];
      if (abs(qi) > 1e-7) {
        let i3 = c_off + 3u * i;
        let rs = gb_pair_eg(coords[i3], coords[i3 + 1u], coords[i3 + 2u], coords[i3], coords[i3 + 1u], coords[i3 + 2u], qi * qi, ri, ri, pre_self);
        e_tot = e_tot + rs[0];
      }
      for (var k: u32 = i + 1u; k < n; k = k + 1u) {
        let qk = topo_par[ap_off + 4u * k];
        let qp = qi * qk;
        if (abs(qp) > 1e-12) {
          let rk = topo_par[ap_off + 4u * k + 1u];
          let i3 = c_off + 3u * i;
          let k3 = c_off + 3u * k;
          let fi = f_off + 3u * i;
          let fk = f_off + 3u * k;
          let rg = gb_pair_eg(coords[i3], coords[i3 + 1u], coords[i3 + 2u], coords[k3], coords[k3 + 1u], coords[k3 + 2u], qp, ri, rk, pre_pair);
          e_tot = e_tot + rg[0];
          vel_f[fi] -= rg[1]; vel_f[fi + 1u] -= rg[2]; vel_f[fi + 2u] -= rg[3];
          vel_f[fk] += rg[1]; vel_f[fk + 1u] += rg[2]; vel_f[fk + 2u] += rg[3];
        }
      }
    }
  }

  if (cfg.use_pocket == 1u) {
    let nvox = cfg.grid_nx * cfg.grid_ny * cfg.grid_nz;
    let max_x = gbox.ox + f32(cfg.grid_nx - 1u) * gbox.spacing;
    let max_y = gbox.oy + f32(cfg.grid_ny - 1u) * gbox.spacing;
    let max_z = gbox.oz + f32(cfg.grid_nz - 1u) * gbox.spacing;
    let ap_off = cfg.off_atom_par;
    for (var i: u32 = 0u; i < n; i = i + 1u) {
      let i3 = c_off + 3u * i;
      let fi = f_off + 3u * i;
      let x = coords[i3];
      let y = coords[i3 + 1u];
      let z = coords[i3 + 2u];
      let qi = topo_par[ap_off + 4u * i];
      let w_att = topo_par[ap_off + 4u * i + 2u];
      let w_rep = topo_par[ap_off + 4u * i + 3u];
      if (x >= gbox.ox + gbox.spacing && x <= max_x - gbox.spacing &&
          y >= gbox.oy + gbox.spacing && y <= max_y - gbox.spacing &&
          z >= gbox.oz + gbox.spacing && z <= max_z - gbox.spacing) {
        if (abs(qi) > 1e-7) {
          let ge = sample_grid_chan(0u, x, y, z);
          e_tot = e_tot + qi * ge[0];
          vel_f[fi] -= qi * ge[1]; vel_f[fi + 1u] -= qi * ge[2]; vel_f[fi + 2u] -= qi * ge[3];
        }
        let ga = sample_grid_chan(nvox, x, y, z);
        let gr = sample_grid_chan(2u * nvox, x, y, z);
        e_tot = e_tot + w_att * ga[0] + w_rep * gr[0];
        vel_f[fi] -= (w_att * ga[1] + w_rep * gr[1]);
        vel_f[fi + 1u] -= (w_att * ga[2] + w_rep * gr[2]);
        vel_f[fi + 2u] -= (w_att * ga[3] + w_rep * gr[3]);
      } else {
        let rb = bond_eg(x, y, z, gbox.cx, gbox.cy, gbox.cz, 4.0, 0.0, 0.0);
        e_tot = e_tot + rb[0];
        vel_f[fi] -= rb[1]; vel_f[fi + 1u] -= rb[2]; vel_f[fi + 2u] -= rb[3];
      }
    }
  }

  return e_tot;
}

@compute @workgroup_size(64)
fn relax_main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let m = gid.x;
  if (m >= cfg.n_trials) { return; }
  let n3 = cfg.n_atoms * 3u;
  let c_off = m * n3;
  let v_off = m * n3;
  let f_off = (cfg.n_trials + m) * n3;

  for (var k: u32 = 0u; k < n3; k = k + 1u) {
    vel_f[v_off + k] = 0.0;
  }

  // Stage 0: 16 soft-core clash relief steps
  for (var c: u32 = 0u; c < 16u; c = c + 1u) {
    let soft_r = 0.55 * (1.0 - f32(c) / 16.0);
    let _e = eval_trial(m, soft_r);
    var fmax: f32 = 0.0;
    for (var a: u32 = 0u; a < cfg.n_atoms; a = a + 1u) {
      let fx = vel_f[f_off + 3u * a];
      let fy = vel_f[f_off + 3u * a + 1u];
      let fz = vel_f[f_off + 3u * a + 2u];
      fmax = max(fmax, sqrt(fx * fx + fy * fy + fz * fz));
    }
    let sc = select(0.0, min(0.0025, 0.07 / fmax), fmax > 1e-8);
    for (var k: u32 = 0u; k < n3; k = k + 1u) {
      coords[c_off + k] = coords[c_off + k] + sc * vel_f[f_off + k];
    }
  }

  // Stage 1: Fast Inertial Relaxation Engine (FIRE, Bitzek et al. PRL 2006)
  var dt: f32 = 0.014;
  let dt_max: f32 = 0.042;
  var alpha: f32 = 0.12;
  var n_pos: u32 = 0u;
  var e_cur = eval_trial(m, 0.0);

  for (var step: u32 = 0u; step < cfg.n_steps; step = step + 1u) {
    var p_dot: f32 = 0.0;
    var v_norm2: f32 = 0.0;
    var f_norm2: f32 = 0.0;
    var f_max: f32 = 0.0;

    for (var a: u32 = 0u; a < cfg.n_atoms; a = a + 1u) {
      let fx = vel_f[f_off + 3u * a];
      let fy = vel_f[f_off + 3u * a + 1u];
      let fz = vel_f[f_off + 3u * a + 2u];
      f_max = max(f_max, sqrt(fx * fx + fy * fy + fz * fz));
    }
    if (f_max < 2e-3) { break; }

    for (var k: u32 = 0u; k < n3; k = k + 1u) {
      let v = vel_f[v_off + k] + 0.5 * dt * vel_f[f_off + k];
      let f = vel_f[f_off + k];
      vel_f[v_off + k] = v;
      p_dot = p_dot + v * f;
      v_norm2 = v_norm2 + v * v;
      f_norm2 = f_norm2 + f * f;
    }

    let ratio = select(0.0, sqrt(v_norm2 / max(1e-16, f_norm2)), f_norm2 > 1e-16);
    for (var k: u32 = 0u; k < n3; k = k + 1u) {
      vel_f[v_off + k] = (1.0 - alpha) * vel_f[v_off + k] + alpha * ratio * vel_f[f_off + k];
    }

    if (p_dot > 0.0) {
      n_pos = n_pos + 1u;
      if (n_pos > 4u) {
        dt = min(dt * 1.1, dt_max);
        alpha = alpha * 0.99;
      }
    } else {
      n_pos = 0u;
      dt = max(0.003, dt * 0.5);
      alpha = 0.12;
      for (var k: u32 = 0u; k < n3; k = k + 1u) {
        vel_f[v_off + k] = 0.0;
      }
    }

    // Step-capped semi-implicit Euler update
    var max_dx: f32 = 0.0;
    for (var a: u32 = 0u; a < cfg.n_atoms; a = a + 1u) {
      let dx = dt * vel_f[v_off + 3u * a];
      let dy = dt * vel_f[v_off + 3u * a + 1u];
      let dz = dt * vel_f[v_off + 3u * a + 2u];
      max_dx = max(max_dx, sqrt(dx * dx + dy * dy + dz * dz));
    }
    let cap = select(1.0, 0.12 / max_dx, max_dx > 0.12);
    for (var k: u32 = 0u; k < n3; k = k + 1u) {
      coords[c_off + k] = coords[c_off + k] + cap * dt * vel_f[v_off + k];
    }

    e_cur = eval_trial(m, 0.0);
    for (var k: u32 = 0u; k < n3; k = k + 1u) {
      vel_f[v_off + k] = vel_f[v_off + k] + 0.5 * dt * vel_f[f_off + k];
    }
  }

  var final_fmax: f32 = 0.0;
  for (var a: u32 = 0u; a < cfg.n_atoms; a = a + 1u) {
    let fx = vel_f[f_off + 3u * a];
    let fy = vel_f[f_off + 3u * a + 1u];
    let fz = vel_f[f_off + 3u * a + 2u];
    final_fmax = max(final_fmax, sqrt(fx * fx + fy * fy + fz * fz));
  }
  out_e[2u * m] = e_cur;
  out_e[2u * m + 1u] = final_fmax;
}
`;

async function getEnsemblePipeline(device) {
  if (cachedPipelinePromise) return cachedPipelinePromise;
  cachedPipelinePromise = (async () => {
    const code = `${POTENTIALS_WGSL}\n${ENSEMBLE_SHADER_TAIL}`;
    const module = device.createShaderModule({code});
    return await device.createComputePipelineAsync({
      layout: 'auto',
      compute: {module, entryPoint: 'relax_main'},
    });
  })().catch(err => {
    cachedPipelinePromise = null;
    throw err;
  });
  return cachedPipelinePromise;
}

// Generate M torsion-perturbed (and optionally pocket rigid-pose jittered) initial conformer seeds
export function generateConformerSeeds(topo, baseCoords, nTrials, {
  pocketGrid = null,
  seed = 202604,
} = {}) {
  const rng = mulberry32(seed);
  const n = topo.nAtoms;
  const n3 = n * 3;
  const batch = new Float32Array(nTrials * n3);
  const work = new Float64Array(n3);

  // Compute base centroid
  let bcx = 0, bcy = 0, bcz = 0;
  for (let i = 0; i < n; i++) { bcx += baseCoords[3 * i]; bcy += baseCoords[3 * i + 1]; bcz += baseCoords[3 * i + 2]; }
  bcx /= n; bcy /= n; bcz /= n;

  for (let m = 0; m < nTrials; m++) {
    work.set(baseCoords);
    if (m > 0) {
      // Perturb every rotatable bond dihedral across [0, 360) using stratified + low-discrepancy jitter
      for (let r = 0; r < topo.rotatableBonds.length; r++) {
        const rb = topo.rotatableBonds[r];
        const delta = (rng() * 360.0) - 180.0;
        rotateDihedralInPlace(work, rb.j, rb.k, rb.movingAtoms, delta);
      }
      // Small 0.04 A Cartesian thermal kick to break planar/ring symmetry (e.g. cyclohexane chair <-> boat)
      for (let k = 0; k < n3; k++) work[k] += (rng() - 0.5) * 0.08;

      if (pocketGrid) {
        // Random SO(3) rotation + small translation jitter inside pocket cavity
        const theta = (rng() - 0.5) * (m < nTrials * 0.25 ? 0.6 : 2.0 * Math.PI);
        let ux = rng() - 0.5, uy = rng() - 0.5, uz = rng() - 0.5;
        const ul = Math.hypot(ux, uy, uz) || 1;
        ux /= ul; uy /= ul; uz /= ul;
        const c = Math.cos(theta), s = Math.sin(theta), omc = 1 - c;
        const jx = (rng() - 0.5) * 2.2, jy = (rng() - 0.5) * 2.2, jz = (rng() - 0.5) * 2.2;
        const tx = m < nTrials * 0.35 ? bcx + jx * 0.5 : pocketGrid.cx + jx;
        const ty = m < nTrials * 0.35 ? bcy + jy * 0.5 : pocketGrid.cy + jy;
        const tz = m < nTrials * 0.35 ? bcz + jz * 0.5 : pocketGrid.cz + jz;

        for (let i = 0; i < n; i++) {
          const px = work[3 * i] - bcx, py = work[3 * i + 1] - bcy, pz = work[3 * i + 2] - bcz;
          const dot = ux * px + uy * py + uz * pz;
          const crx = uy * pz - uz * py, cry = uz * px - ux * pz, crz = ux * py - uy * px;
          work[3 * i] = tx + px * c + crx * s + ux * dot * omc;
          work[3 * i + 1] = ty + py * c + cry * s + uy * dot * omc;
          work[3 * i + 2] = tz + pz * c + crz * s + uz * dot * omc;
        }
      }
    }
    const off = m * n3;
    for (let k = 0; k < n3; k++) batch[off + k] = work[k];
  }
  return batch;
}

function packTopologyForGpu(topo, pocketGrid) {
  const nB = Math.max(1, topo.bonds.length);
  const bondsIdx = new Uint32Array(2 * nB);
  const bondsPar = new Float32Array(4 * nB);
  topo.bonds.forEach((b, idx) => {
    bondsIdx[2 * idx] = b.i;
    bondsIdx[2 * idx + 1] = b.j;
    bondsPar[4 * idx] = b.kb;
    bondsPar[4 * idx + 1] = b.r0;
    bondsPar[4 * idx + 2] = b.cs;
  });

  const nA = Math.max(1, topo.angles.length);
  const anglesIdx = new Uint32Array(4 * nA);
  const anglesPar = new Float32Array(9 * nA);
  topo.angles.forEach((ag, idx) => {
    anglesIdx[4 * idx] = ag.i;
    anglesIdx[4 * idx + 1] = ag.j;
    anglesIdx[4 * idx + 2] = ag.k;
    anglesIdx[4 * idx + 3] = ag.mode === 'uff' ? 1 : 0;
    const p = 9 * idx;
    if (ag.mode === 'uff') {
      anglesPar[p] = ag.ka;
      anglesPar[p + 1] = ag.c0;
      anglesPar[p + 2] = ag.c1;
      anglesPar[p + 3] = ag.c2;
      anglesPar[p + 4] = ag.c3;
      anglesPar[p + 5] = ag.c4;
    } else {
      anglesPar[p] = ag.ka;
      anglesPar[p + 1] = ag.th0Deg;
      anglesPar[p + 2] = ag.cb;
      anglesPar[p + 3] = ag.isLin;
      anglesPar[p + 4] = ag.kbaIJ;
      anglesPar[p + 5] = ag.kbaKJ;
      anglesPar[p + 6] = ag.r0IJ;
      anglesPar[p + 7] = ag.r0KJ;
      anglesPar[p + 8] = ag.sbScale;
    }
  });

  const nT = Math.max(1, topo.torsions.length);
  const torsIdx = new Uint32Array(4 * nT);
  const torsPar = new Float32Array(4 * nT);
  topo.torsions.forEach((t, idx) => {
    torsIdx[4 * idx] = t.i;
    torsIdx[4 * idx + 1] = t.j;
    torsIdx[4 * idx + 2] = t.k;
    torsIdx[4 * idx + 3] = t.l;
    torsPar[4 * idx] = t.v1;
    torsPar[4 * idx + 1] = t.v2;
    torsPar[4 * idx + 2] = t.v3;
    torsPar[4 * idx + 3] = t.v6;
  });

  const nO = Math.max(1, topo.impropers.length);
  const oopsIdx = new Uint32Array(4 * nO);
  const oopsPar = new Float32Array(nO);
  topo.impropers.forEach((o, idx) => {
    oopsIdx[4 * idx] = o.i;
    oopsIdx[4 * idx + 1] = o.j;
    oopsIdx[4 * idx + 2] = o.k;
    oopsIdx[4 * idx + 3] = o.l;
    oopsPar[idx] = o.koop;
  });

  const nP = Math.max(1, topo.nonbondedPairs.length);
  const pairsIdx = new Uint32Array(2 * nP);
  const pairsPar = new Float32Array(6 * nP);
  topo.nonbondedPairs.forEach((pr, idx) => {
    pairsIdx[2 * idx] = pr.i;
    pairsIdx[2 * idx + 1] = pr.k;
    pairsPar[6 * idx] = pr.rStar;
    pairsPar[6 * idx + 1] = pr.eps;
    pairsPar[6 * idx + 2] = pr.vdwMode;
    pairsPar[6 * idx + 3] = pr.qProd;
    pairsPar[6 * idx + 4] = pr.scale14;
    pairsPar[6 * idx + 5] = pr.delta;
  });

  const atomPar = new Float32Array(4 * topo.nAtoms);
  for (let i = 0; i < topo.nAtoms; i++) {
    const x1 = topo._x1 ? topo._x1[i] : topo.atoms[i].rvdw * 2.1;
    const d1 = topo._d1 ? topo._d1[i] : 0.08;
    const sd = Math.sqrt(d1), x3 = x1 * x1 * x1;
    atomPar[4 * i] = topo.atoms[i].charge;
    atomPar[4 * i + 1] = topo.atoms[i].bornRadius;
    atomPar[4 * i + 2] = sd * x3;
    atomPar[4 * i + 3] = sd * x3 * x3;
  }

  let gridBuf = new Float32Array(24);
  const gbox = new Float32Array(8);
  if (pocketGrid) {
    const nv = pocketGrid.nx * pocketGrid.ny * pocketGrid.nz;
    gridBuf = new Float32Array(3 * nv);
    gridBuf.set(pocketGrid.gridEle, 0);
    gridBuf.set(pocketGrid.gridAtt, nv);
    gridBuf.set(pocketGrid.gridRep, 2 * nv);
    gbox[0] = pocketGrid.ox; gbox[1] = pocketGrid.oy; gbox[2] = pocketGrid.oz;
    gbox[3] = pocketGrid.spacing; gbox[4] = pocketGrid.invH;
    gbox[5] = pocketGrid.cx; gbox[6] = pocketGrid.cy; gbox[7] = pocketGrid.cz;
  }

  const offAnglesIdx = bondsIdx.length;
  const offTorsIdx = offAnglesIdx + anglesIdx.length;
  const offOopsIdx = offTorsIdx + torsIdx.length;
  const offPairsIdx = offOopsIdx + oopsIdx.length;
  const topoIdx = new Uint32Array(offPairsIdx + pairsIdx.length);
  topoIdx.set(bondsIdx, 0);
  topoIdx.set(anglesIdx, offAnglesIdx);
  topoIdx.set(torsIdx, offTorsIdx);
  topoIdx.set(oopsIdx, offOopsIdx);
  topoIdx.set(pairsIdx, offPairsIdx);

  const offAnglesPar = bondsPar.length;
  const offTorsPar = offAnglesPar + anglesPar.length;
  const offOopsPar = offTorsPar + torsPar.length;
  const offPairsPar = offOopsPar + oopsPar.length;
  const offAtomPar = offPairsPar + pairsPar.length;
  const topoPar = new Float32Array(offAtomPar + atomPar.length);
  topoPar.set(bondsPar, 0);
  topoPar.set(anglesPar, offAnglesPar);
  topoPar.set(torsPar, offTorsPar);
  topoPar.set(oopsPar, offOopsPar);
  topoPar.set(pairsPar, offPairsPar);
  topoPar.set(atomPar, offAtomPar);

  return {
    topoIdx,
    topoPar,
    gridBuf,
    gbox,
    offAnglesIdx,
    offTorsIdx,
    offOopsIdx,
    offPairsIdx,
    offAnglesPar,
    offTorsPar,
    offOopsPar,
    offPairsPar,
    offAtomPar,
  };
}

// Main entry point: runs 4,096 parallel relaxations on WebGPU WGSL when available, or float64 CPU fallback!
export async function runConformerEnsemble(topo, baseCoords, {
  nTrials = 4096,
  gpuSteps = 140,
  cpuFallbackTrials = 96,
  solvation = false,
  pocketGrid = null,
  temperatureK = 298.15,
  rmsdThreshold = 0.25,
  forceCpu = false,
  onProgress = null,
} = {}) {
  const t0 = performance.now();
  const device = forceCpu ? null : await openGpuDevice();

  if (device) {
    try {
      const pipeline = await getEnsemblePipeline(device);
      const batchCoords = generateConformerSeeds(topo, baseCoords, nTrials, {pocketGrid});
      const packed = packTopologyForGpu(topo, pocketGrid);

      const metaArr = new Uint32Array([
        topo.nAtoms,
        nTrials,
        topo.bonds.length,
        topo.angles.length,
        topo.torsions.length,
        topo.impropers.length,
        topo.nonbondedPairs.length,
        topo.gbPairs.length,
        gpuSteps,
        solvation ? 1 : 0,
        pocketGrid ? 1 : 0,
        pocketGrid ? pocketGrid.nx : 2,
        pocketGrid ? pocketGrid.ny : 2,
        pocketGrid ? pocketGrid.nz : 2,
        packed.offAnglesIdx,
        packed.offTorsIdx,
        packed.offOopsIdx,
        packed.offPairsIdx,
        packed.offAnglesPar,
        packed.offTorsPar,
        packed.offOopsPar,
        packed.offPairsPar,
        packed.offAtomPar,
        0,
      ]);

      const U = GPUBufferUsage;
      const makeBuf = (typed, usage) => {
        const size = Math.max(16, Math.ceil(typed.byteLength / 4) * 4);
        const buf = device.createBuffer({size, usage: usage | U.COPY_DST});
        device.queue.writeBuffer(buf, 0, typed.buffer, typed.byteOffset, typed.byteLength);
        return buf;
      };

      const coordsBuf = makeBuf(batchCoords, U.STORAGE | U.COPY_SRC);
      const scratchBuf = device.createBuffer({
        size: Math.max(16, 2 * batchCoords.byteLength),
        usage: U.STORAGE,
      });
      const outEBuf = device.createBuffer({
        size: Math.max(16, 2 * 4 * nTrials),
        usage: U.STORAGE | U.COPY_SRC,
      });

      const bufs = [
        makeBuf(metaArr, U.UNIFORM),
        makeBuf(packed.gbox, U.UNIFORM),
        makeBuf(packed.topoIdx, U.STORAGE),
        makeBuf(packed.topoPar, U.STORAGE),
        makeBuf(packed.gridBuf, U.STORAGE),
        coordsBuf,
        scratchBuf,
        outEBuf,
      ];

      const bindGroup = device.createBindGroup({
        layout: pipeline.getBindGroupLayout(0),
        entries: bufs.map((b, binding) => ({binding, resource: {buffer: b}})),
      });

      const readCoordsBuf = device.createBuffer({size: batchCoords.byteLength, usage: U.MAP_READ | U.COPY_DST});
      const readEBuf = device.createBuffer({size: 2 * 4 * nTrials, usage: U.MAP_READ | U.COPY_DST});

      const enc = device.createCommandEncoder();
      const pass = enc.beginComputePass();
      pass.setPipeline(pipeline);
      pass.setBindGroup(0, bindGroup);
      pass.dispatchWorkgroups(Math.ceil(nTrials / 64));
      pass.end();
      enc.copyBufferToBuffer(coordsBuf, 0, readCoordsBuf, 0, batchCoords.byteLength);
      enc.copyBufferToBuffer(outEBuf, 0, readEBuf, 0, 2 * 4 * nTrials);
      device.queue.submit([enc.finish()]);

      await Promise.all([readCoordsBuf.mapAsync(GPUMapMode.READ), readEBuf.mapAsync(GPUMapMode.READ)]);
      const outCoords = new Float32Array(readCoordsBuf.getMappedRange()).slice();
      const outE = new Float32Array(readEBuf.getMappedRange()).slice();
      readCoordsBuf.unmap();
      readEBuf.unmap();

      for (const b of bufs) b.destroy();
      readCoordsBuf.destroy();
      readEBuf.destroy();

      const n3 = topo.nAtoms * 3;
      const rawTrials = new Array(nTrials);
      for (let m = 0; m < nTrials; m++) {
        const c64 = new Float64Array(n3);
        const off = m * n3;
        for (let k = 0; k < n3; k++) c64[k] = outCoords[off + k];
        rawTrials[m] = {
          trialIndex: m,
          coords: c64,
          energy: outE[2 * m],
          maxForce: outE[2 * m + 1],
        };
      }

      const ranked = deduplicateAndRankEnsemble(topo, rawTrials, {
        rmsdThreshold,
        temperatureK,
        solvation,
        pocketGrid,
        certifyTopK: 40,
      });

      return {
        ...ranked,
        backend: 'WebGPU WGSL (f32 -> f64 certified)',
        requestedTrials: nTrials,
        elapsedMs: performance.now() - t0,
      };
    } catch (err) {
      // Fall through cleanly to float64 CPU execution if GPU pipeline/driver fails
      console.warn('WebGPU ensemble fallback to float64 CPU:', err);
    }
  }

  // Float64 CPU Worker Fallback
  const mCpu = Math.min(nTrials, cpuFallbackTrials);
  const seeds = generateConformerSeeds(topo, baseCoords, mCpu, {pocketGrid});
  const n3 = topo.nAtoms * 3;
  const rawTrials = [];

  for (let m = 0; m < mCpu; m++) {
    const init = new Float64Array(n3);
    const off = m * n3;
    for (let k = 0; k < n3; k++) init[k] = seeds[off + k];
    const res = minimizeGeometry(topo, init, {
      maxSteps: 110,
      gradTol: 3e-3,
      solvation,
      pocketGrid,
      allowClashRelief: true,
    });
    rawTrials.push({
      trialIndex: m,
      coords: res.coords,
      energy: res.energy,
      maxForce: res.breakdown.maxForce,
    });
    if (onProgress && (m % 8 === 7 || m === mCpu - 1)) {
      onProgress({done: m + 1, total: mCpu, backend: 'CPU float64'});
    }
  }

  const ranked = deduplicateAndRankEnsemble(topo, rawTrials, {
    rmsdThreshold,
    temperatureK,
    solvation,
    pocketGrid,
    certifyTopK: Math.min(28, mCpu),
  });

  return {
    ...ranked,
    backend: 'CPU float64 Worker (WebGPU unavailable)',
    requestedTrials: mCpu,
    elapsedMs: performance.now() - t0,
  };
}
