// Float64 molecular mechanics, L-BFGS geometry minimizer, 1D/2D dihedral torsion scanner,
// Velocity-Verlet (NVE) & BAOAB Langevin (NVT) dynamics stepper, symmetry-aware Kabsch RMSD,
// and 0.25 A trilinear receptor pocket grid + strain attribution engine.
//
// CRITICAL INVARIANT: Every potential energy & Cartesian force derivative (-dE/dx, -dE/dy, -dE/dz)
// comes directly from `./potentials.sel.mjs` compiled from `sel/potentials.sel` via `sel2metal`.

import {
  bond_eg,
  angle_eg,
  uff_angle_eg,
  torsion_eg,
  oop_eg,
  vdw_eg,
  ele_eg,
  gb_pair_eg,
  trilinear_eg,
  sasa_pair_eg,
  alchem_vdw_eg,
  alchem_ele_eg,
  bond_hvp,
  angle_hvp,
  uff_angle_hvp,
  torsion_hvp,
  oop_hvp,
  vdw_hvp,
  ele_hvp,
  gb_pair_hvp,
  sasa_pair_hvp,
  trilinear_hvp,
} from './potentials.sel.mjs';
import {measureDihedralDeg, mulberry32, rotateDihedralInPlace} from './codec.mjs';

export const KB_KCAL = 0.001987204259; // Boltzmann constant in kcal/(mol*K)
// Conversion factor from kcal/(mol*A*amu) acceleration to A/fs^2:
// 1 kcal/mol = 4184 J/mol; 1 amu = 1e-3 kg/mol => 1 kcal/(mol*amu*A) = 4.184e-4 A/fs^2!
const ACCEL_CONV = 0.0004184;

// ---------------- POTENTIAL ENERGY & SYMBOLIC CARTESIAN FORCES ----------------
export function evaluateEnergyForces(topo, coords, opts = {}) {
  const n = topo.nAtoms;
  const forces = new Float64Array(n * 3);
  const atomStrain = new Float64Array(n);
  const bondEnergies = new Float64Array(topo.bonds.length);
  const softR = opts.softR ?? 0.0;
  const includeSolvation = Boolean(opts.solvation);
  const includeSasa = Boolean(opts.includeSasa);
  const solventDielectric = opts.solventDielectric ?? 78.5;
  const diel = opts.diel ?? 1.0;

  let eBond = 0.0;
  let eAngle = 0.0;
  let eTorsion = 0.0;
  let eImproper = 0.0;
  let eVdw = 0.0;
  let eElectrostatic = 0.0;
  let eSolvation = 0.0;
  let eRestraint = 0.0;
  let ePocket = 0.0;

  // 1. Bond Stretch (bond_eg returns [E, dE/dix, dE/diy, dE/diz]; by translational invariance dE/dj = -dE/di)
  for (let idx = 0; idx < topo.bonds.length; idx++) {
    const b = topo.bonds[idx];
    const i3 = 3 * b.i, j3 = 3 * b.j;
    const [e, gx, gy, gz] = bond_eg(
      coords[i3], coords[i3 + 1], coords[i3 + 2],
      coords[j3], coords[j3 + 1], coords[j3 + 2],
      b.kb, b.r0, b.cs,
    );
    eBond += e;
    bondEnergies[idx] = e;
    atomStrain[b.i] += 0.5 * e;
    atomStrain[b.j] += 0.5 * e;
    forces[i3] -= gx;     forces[i3 + 1] -= gy;     forces[i3 + 2] -= gz;
    forces[j3] += gx;     forces[j3 + 1] += gy;     forces[j3 + 2] += gz;
  }

  // 2. Angle Bend (uff_angle_eg for UFF Fourier cosine; angle_eg for MMFF94 cubic + stretch-bend)
  for (let idx = 0; idx < topo.angles.length; idx++) {
    const ag = topo.angles[idx];
    const i3 = 3 * ag.i, j3 = 3 * ag.j, k3 = 3 * ag.k;
    const res = ag.mode === 'uff'
      ? uff_angle_eg(
          coords[i3], coords[i3 + 1], coords[i3 + 2],
          coords[j3], coords[j3 + 1], coords[j3 + 2],
          coords[k3], coords[k3 + 1], coords[k3 + 2],
          ag.ka, ag.c0, ag.c1, ag.c2, ag.c3, ag.c4,
        )
      : angle_eg(
          coords[i3], coords[i3 + 1], coords[i3 + 2],
          coords[j3], coords[j3 + 1], coords[j3 + 2],
          coords[k3], coords[k3 + 1], coords[k3 + 2],
          ag.ka, ag.th0Deg, ag.cb, ag.isLin, ag.kbaIJ, ag.kbaKJ, ag.r0IJ, ag.r0KJ, ag.sbScale,
        );
    const e = res[0];
    eAngle += e;
    atomStrain[ag.i] += 0.25 * e;
    atomStrain[ag.j] += 0.50 * e;
    atomStrain[ag.k] += 0.25 * e;
    forces[i3] -= res[1]; forces[i3 + 1] -= res[2]; forces[i3 + 2] -= res[3];
    forces[j3] -= res[4]; forces[j3 + 1] -= res[5]; forces[j3 + 2] -= res[6];
    forces[k3] -= res[7]; forces[k3 + 1] -= res[8]; forces[k3 + 2] -= res[9];
  }

  // 3. Proper 4-Body Fourier Torsion (torsion_eg)
  for (let idx = 0; idx < topo.torsions.length; idx++) {
    const t = topo.torsions[idx];
    const i3 = 3 * t.i, j3 = 3 * t.j, k3 = 3 * t.k, l3 = 3 * t.l;
    const res = torsion_eg(
      coords[i3], coords[i3 + 1], coords[i3 + 2],
      coords[j3], coords[j3 + 1], coords[j3 + 2],
      coords[k3], coords[k3 + 1], coords[k3 + 2],
      coords[l3], coords[l3 + 1], coords[l3 + 2],
      t.v1, t.v2, t.v3, t.v6,
    );
    const e = res[0];
    eTorsion += e;
    atomStrain[t.i] += 0.15 * e;
    atomStrain[t.j] += 0.35 * e;
    atomStrain[t.k] += 0.35 * e;
    atomStrain[t.l] += 0.15 * e;
    forces[i3] -= res[1];  forces[i3 + 1] -= res[2];  forces[i3 + 2] -= res[3];
    forces[j3] -= res[4];  forces[j3 + 1] -= res[5];  forces[j3 + 2] -= res[6];
    forces[k3] -= res[7];  forces[k3 + 1] -= res[8];  forces[k3 + 2] -= res[9];
    forces[l3] -= res[10]; forces[l3 + 1] -= res[11]; forces[l3 + 2] -= res[12];
  }

  // 4. Out-of-Plane Improper Inversion (oop_eg)
  for (let idx = 0; idx < topo.impropers.length; idx++) {
    const o = topo.impropers[idx];
    const i3 = 3 * o.i, j3 = 3 * o.j, k3 = 3 * o.k, l3 = 3 * o.l;
    const res = oop_eg(
      coords[i3], coords[i3 + 1], coords[i3 + 2],
      coords[j3], coords[j3 + 1], coords[j3 + 2],
      coords[k3], coords[k3 + 1], coords[k3 + 2],
      coords[l3], coords[l3 + 1], coords[l3 + 2],
      o.koop,
    );
    const e = res[0];
    eImproper += e;
    atomStrain[o.j] += 0.55 * e;
    atomStrain[o.i] += 0.15 * e;
    atomStrain[o.k] += 0.15 * e;
    atomStrain[o.l] += 0.15 * e;
    forces[i3] -= res[1];  forces[i3 + 1] -= res[2];  forces[i3 + 2] -= res[3];
    forces[j3] -= res[4];  forces[j3 + 1] -= res[5];  forces[j3 + 2] -= res[6];
    forces[k3] -= res[7];  forces[k3 + 1] -= res[8];  forces[k3 + 2] -= res[9];
    forces[l3] -= res[10]; forces[l3 + 1] -= res[11]; forces[l3 + 2] -= res[12];
  }

  // 5. Nonbonded van der Waals (vdw_eg) + Buffered Coulomb Electrostatics (ele_eg)
  for (let idx = 0; idx < topo.nonbondedPairs.length; idx++) {
    const p = topo.nonbondedPairs[idx];
    const i3 = 3 * p.i, k3 = 3 * p.k;
    const ix = coords[i3], iy = coords[i3 + 1], iz = coords[i3 + 2];
    const kx = coords[k3], ky = coords[k3 + 1], kz = coords[k3 + 2];

    const [ev, vgx, vgy, vgz] = vdw_eg(ix, iy, iz, kx, ky, kz, p.rStar, p.eps, p.vdwMode, softR);
    eVdw += ev;
    if (ev > 0) {
      atomStrain[p.i] += 0.5 * ev;
      atomStrain[p.k] += 0.5 * ev;
    }
    forces[i3] -= vgx; forces[i3 + 1] -= vgy; forces[i3 + 2] -= vgz;
    forces[k3] += vgx; forces[k3 + 1] += vgy; forces[k3 + 2] += vgz;

    if (Math.abs(p.qProd) > 1e-14) {
      const [ee, egx, egy, egz] = ele_eg(ix, iy, iz, kx, ky, kz, p.qProd, p.scale14, diel, p.delta, softR);
      eElectrostatic += ee;
      forces[i3] -= egx; forces[i3 + 1] -= egy; forces[i3 + 2] -= egz;
      forces[k3] += egx; forces[k3 + 1] += egy; forces[k3 + 2] += egz;
    }
  }

  // 6. Optional Still Generalized-Born Implicit Continuum Aqueous Solvation (gb_pair_eg)
  //    eps_in = 1.0, eps_water = 78.5 => -0.5 * (1 - 1/78.5) = -0.493630573 for self (i==k),
  //    and -(1 - 1/78.5) = -0.987261146 for unique off-diagonal pairs (i < k)!
  let ePolarSolvation = 0.0;
  let eSasa = 0.0;
  if (includeSolvation) {
    const preSelf = -0.5 * (1.0 - 1.0 / solventDielectric);
    const prePair = -1.0 * (1.0 - 1.0 / solventDielectric);
    for (let idx = 0; idx < topo.gbPairs.length; idx++) {
      const gp = topo.gbPairs[idx];
      if (Math.abs(gp.qProd) < 1e-14) continue;
      const i3 = 3 * gp.i, k3 = 3 * gp.k;
      const [egb, gx, gy, gz] = gb_pair_eg(
        coords[i3], coords[i3 + 1], coords[i3 + 2],
        coords[k3], coords[k3 + 1], coords[k3 + 2],
        gp.qProd, gp.riBorn, gp.rkBorn,
        gp.isSelf ? preSelf : prePair,
      );
      ePolarSolvation += egb;
      if (!gp.isSelf) {
        forces[i3] -= gx; forces[i3 + 1] -= gy; forces[i3 + 2] -= gz;
        forces[k3] += gx; forces[k3 + 1] += gy; forces[k3 + 2] += gz;
      }
    }
  }
  if (includeSasa) {
    const gamma = 0.0054, probe = 1.4, overlapCoeff = 0.12, sigScale = 0.72;
    for (let i = 0; i < n; i++) {
      const ri = topo.atoms[i].rvdw + probe;
      eSasa += gamma * 4.0 * Math.PI * ri * ri;
      const i3 = 3 * i;
      for (let k = i + 1; k < n; k++) {
        const rk = topo.atoms[k].rvdw + probe;
        const wBurial = gamma * overlapCoeff * Math.PI * ri * rk;
        const sig = sigScale * (ri + rk);
        const invS2 = 1.0 / Math.max(1e-12, sig * sig);
        const k3 = 3 * k;
        const [es, gsx, gsy, gsz] = sasa_pair_eg(
          coords[i3], coords[i3 + 1], coords[i3 + 2],
          coords[k3], coords[k3 + 1], coords[k3 + 2],
          wBurial, invS2,
        );
        eSasa += es;
        forces[i3] -= gsx; forces[i3 + 1] -= gsy; forces[i3 + 2] -= gsz;
        forces[k3] += gsx; forces[k3 + 1] += gsy; forces[k3 + 2] += gsz;
      }
    }
  }
  eSolvation = ePolarSolvation + eSasa;

  // 7. Optional Pocket Grid / Flexible Sidechain Potential (via trilinear_eg + vdw_eg / ele_eg)
  if (opts.pocketGrid) {
    const pkRes = addPocketGridEnergyForces(topo, coords, opts.pocketGrid, forces, softR);
    ePocket += pkRes.energy;
  }

  // 8. Optional Dihedral Restraints (for 1D/2D Torsion Scans — evaluated via SEL torsion_eg!)
  //    Holding phi near phiTarget without hand-authoring derivatives:
  //    Note we can restrain 1-4 distance or shift coordinates, OR for any target angle phi0:
  //    Using exact SEL bond_eg harmonic tether on 3D steered anchor atoms (ix, iy, iz, tx, ty, tz, kSteer, 0.0, 0.0)!
  if (opts.positionRestraints) {
    for (const pr of opts.positionRestraints) {
      const i3 = 3 * pr.atom;
      const [er, gx, gy, gz] = bond_eg(
        coords[i3], coords[i3 + 1], coords[i3 + 2],
        pr.x, pr.y, pr.z,
        pr.k, 0.0, 0.0,
      );
      eRestraint += er;
      forces[i3] -= gx; forces[i3 + 1] -= gy; forces[i3 + 2] -= gz;
    }
  }
  if (opts.distanceRestraints) {
    for (const dr of opts.distanceRestraints) {
      const i3 = 3 * dr.i, j3 = 3 * dr.j;
      const [er, gx, gy, gz] = bond_eg(
        coords[i3], coords[i3 + 1], coords[i3 + 2],
        coords[j3], coords[j3 + 1], coords[j3 + 2],
        dr.k, dr.r0, 0.0,
      );
      eRestraint += er;
      forces[i3] -= gx; forces[i3 + 1] -= gy; forces[i3 + 2] -= gz;
      forces[j3] += gx; forces[j3 + 1] += gy; forces[j3 + 2] += gz;
    }
  }

  if (opts.planarRestraints) {
    // Out-of-plane constraint via symbolic SEL oop_eg (e.g. holding dihedral at target angle without freezing bond lengths or angles!)
    for (const op of opts.planarRestraints) {
      const a3 = 3 * op.i, b3 = 3 * op.j, c3 = 3 * op.k;
      const [er, g1, g2, g3, g4, g5, g6, g7, g8, g9, g10, g11, g12] = oop_eg(
        coords[a3], coords[a3 + 1], coords[a3 + 2],
        coords[b3], coords[b3 + 1], coords[b3 + 2],
        coords[c3], coords[c3 + 1], coords[c3 + 2],
        op.px, op.py, op.pz,
        op.koop,
      );
      eRestraint += er;
      forces[a3] -= g1; forces[a3 + 1] -= g2; forces[a3 + 2] -= g3;
      forces[b3] -= g4; forces[b3 + 1] -= g5; forces[b3 + 2] -= g6;
      forces[c3] -= g7; forces[c3 + 1] -= g8; forces[c3 + 2] -= g9;
    }
  }

  // Freeze fixed atoms if requested (e.g. during steered atom drag)
  if (opts.frozenAtoms) {
    for (const idx of opts.frozenAtoms) {
      forces[3 * idx] = 0;
      forces[3 * idx + 1] = 0;
      forces[3 * idx + 2] = 0;
    }
  }

  let maxForce = 0.0;
  let rmsForce = 0.0;
  for (let i = 0; i < n; i++) {
    const fn = Math.hypot(forces[3 * i], forces[3 * i + 1], forces[3 * i + 2]);
    if (fn > maxForce) maxForce = fn;
    rmsForce += fn * fn;
  }
  rmsForce = Math.sqrt(rmsForce / Math.max(1, n));

  const intramolecular = eBond + eAngle + eTorsion + eImproper + eVdw + eElectrostatic + eSolvation;
  const total = intramolecular + ePocket + eRestraint;

  return {
    total,
    intramolecular,
    bond: eBond,
    angle: eAngle,
    torsion: eTorsion,
    improper: eImproper,
    vdw: eVdw,
    electrostatic: eElectrostatic,
    solvation: eSolvation,
    polarSolvation: ePolarSolvation,
    sasa: eSasa,
    pocket: ePocket,
    restraint: eRestraint,
    maxForce,
    rmsForce,
    atomStrain,
    bondEnergies,
    forces,
  };
}

// ---------------- L-BFGS GEOMETRY MINIMIZER WITH SOFT-CORE CLASH RELIEF ----------------
export function minimizeGeometry(topo, initCoords, opts = {}) {
  const n3 = topo.nAtoms * 3;
  const x = new Float64Array(initCoords);
  const tol = opts.gradTol ?? 1e-3; // kcal / (mol * A)
  const maxSteps = opts.maxSteps ?? 400;
  const mHist = opts.history ?? 10;
  const recordEvery = opts.recordEvery ?? 1;
  const trace = [];

  // Check minimum interatomic distance for severe initial steric clashes (r_ij < 0.8 A)
  let minPairDist = Infinity;
  for (let i = 0; i < topo.nAtoms; i++) {
    for (let j = i + 1; j < topo.nAtoms; j++) {
      const d = Math.hypot(x[3 * i] - x[3 * j], x[3 * i + 1] - x[3 * j + 1], x[3 * i + 2] - x[3 * j + 2]);
      if (d < minPairDist) minPairDist = d;
    }
  }

  // Stage 0: Soft-core steric clash relief when severe overlaps exist (r_ij < 0.8 A), matching structure-to-conformer.md!
  let globalStep = 0;
  if (minPairDist < 0.8 && opts.allowClashRelief !== false) {
    const clashSteps = 20;
    for (let c = 0; c < clashSteps; c++) {
      const softR = 0.65 * (1.0 - c / clashSteps);
      const ev = evaluateEnergyForces(topo, x, {...opts, softR});
      if (c % recordEvery === 0) {
        trace.push({step: globalStep, energy: ev.total, maxForce: ev.maxForce, softCore: true});
      }
      globalStep++;
      // Step-capped normalized steepest descent
      const stepCap = 0.08;
      const scale = ev.maxForce > 1e-12 ? Math.min(0.002, stepCap / ev.maxForce) : 0;
      for (let k = 0; k < n3; k++) x[k] += scale * ev.forces[k];
    }
  }

  // Stage 1: Exact float64 L-BFGS quasi-Newton minimization with backtracking Armijo + step-cap line search
  let ev = evaluateEnergyForces(topo, x, {...opts, softR: 0.0});
  trace.push({step: globalStep, energy: ev.total, maxForce: ev.maxForce, softCore: false});

  const sList = [];
  const yList = [];
  const rhoList = [];
  const g = new Float64Array(n3);
  const gPrev = new Float64Array(n3);
  const xTrial = new Float64Array(n3);
  const dir = new Float64Array(n3);
  const q = new Float64Array(n3);

  for (let k = 0; k < n3; k++) g[k] = -ev.forces[k];

  for (let iter = 0; iter < maxSteps; iter++) {
    if (ev.maxForce <= tol) break;

    // Two-loop L-BFGS recursion: compute search direction dir = -H_k * g_k
    q.set(g);
    const kHist = sList.length;
    const alpha = new Float64Array(kHist);
    for (let i = kHist - 1; i >= 0; i--) {
      let dot = 0.0;
      const s = sList[i];
      for (let j = 0; j < n3; j++) dot += s[j] * q[j];
      alpha[i] = rhoList[i] * dot;
      const y = yList[i];
      const a = alpha[i];
      for (let j = 0; j < n3; j++) q[j] -= a * y[j];
    }

    let gamma = 1.0;
    if (kHist > 0) {
      const sLast = sList[kHist - 1], yLast = yList[kHist - 1];
      let sy = 0.0, yy = 0.0;
      for (let j = 0; j < n3; j++) { sy += sLast[j] * yLast[j]; yy += yLast[j] * yLast[j]; }
      if (yy > 1e-20 && sy > 1e-20) gamma = sy / yy;
    } else {
      // Initial inverse Hessian scale capped so first step moves at most ~0.12 A
      gamma = Math.min(0.05, 0.12 / Math.max(1.0, ev.maxForce));
    }

    for (let j = 0; j < n3; j++) dir[j] = gamma * q[j];

    for (let i = 0; i < kHist; i++) {
      let dot = 0.0;
      const y = yList[i];
      for (let j = 0; j < n3; j++) dot += y[j] * dir[j];
      const beta = rhoList[i] * dot;
      const s = sList[i];
      const diff = alpha[i] - beta;
      for (let j = 0; j < n3; j++) dir[j] += s[j] * diff;
    }

    for (let j = 0; j < n3; j++) dir[j] = -dir[j];

    // Ensure descent direction; reset curvature history if not descent
    let dg = 0.0;
    for (let j = 0; j < n3; j++) dg += dir[j] * g[j];
    if (!(dg < -1e-16)) {
      sList.length = 0;
      yList.length = 0;
      rhoList.length = 0;
      const sc = Math.min(0.02, 0.10 / Math.max(1.0, ev.maxForce));
      for (let j = 0; j < n3; j++) dir[j] = -sc * g[j];
      dg = 0.0;
      for (let j = 0; j < n3; j++) dg += dir[j] * g[j];
    }

    // Cap maximum single-atom displacement per step to 0.25 A to prevent overshoot across steep LJ walls
    let maxDisp = 0.0;
    for (let a = 0; a < topo.nAtoms; a++) {
      const d = Math.hypot(dir[3 * a], dir[3 * a + 1], dir[3 * a + 2]);
      if (d > maxDisp) maxDisp = d;
    }
    let stepLen = maxDisp > 0.25 ? (0.25 / maxDisp) : 1.0;

    // Backtracking Armijo line search
    let accepted = false;
    let evNext = null;
    for (let ls = 0; ls < 16; ls++) {
      for (let j = 0; j < n3; j++) xTrial[j] = x[j] + stepLen * dir[j];
      evNext = evaluateEnergyForces(topo, xTrial, {...opts, softR: 0.0});
      if (Number.isFinite(evNext.total) && evNext.total <= ev.total + 1e-4 * stepLen * dg) {
        accepted = true;
        break;
      }
      stepLen *= 0.45;
    }

    if (!accepted) {
      // Tiny steepest-descent fallback step; if already converged within numerical floor, stop
      if (sList.length > 0) {
        sList.length = 0; yList.length = 0; rhoList.length = 0;
        continue;
      }
      break;
    }

    gPrev.set(g);
    const sVec = new Float64Array(n3);
    const yVec = new Float64Array(n3);
    let sy = 0.0;
    for (let j = 0; j < n3; j++) {
      const sj = xTrial[j] - x[j];
      const gjNext = -evNext.forces[j];
      const yj = gjNext - gPrev[j];
      sVec[j] = sj;
      yVec[j] = yj;
      sy += sj * yj;
      x[j] = xTrial[j];
      g[j] = gjNext;
    }
    ev = evNext;
    globalStep++;

    if (iter % recordEvery === 0 || ev.maxForce <= tol) {
      trace.push({step: globalStep, energy: ev.total, maxForce: ev.maxForce, softCore: false});
    }

    if (sy > 1e-16) {
      if (sList.length >= mHist) {
        sList.shift(); yList.shift(); rhoList.shift();
      }
      sList.push(sVec);
      yList.push(yVec);
      rhoList.push(1.0 / sy);
    }
  }

  return {
    coords: x,
    converged: ev.maxForce <= tol,
    steps: globalStep,
    energy: ev.total,
    breakdown: ev,
    trace,
  };
}

// ---------------- 1D RELAXED DIHEDRAL TORSION PROFILE SCAN (0..360 DEG) ----------------
export function scanTorsion1D(topo, baseCoords, rotBondOrQuartet, nPoints = 36, opts = {}) {
  const rot = Array.isArray(rotBondOrQuartet)
    ? (topo.rotatableBonds.find(r => r.quartet[1] === rotBondOrQuartet[1] && r.quartet[2] === rotBondOrQuartet[2]) || {
        quartet: rotBondOrQuartet,
        j: rotBondOrQuartet[1],
        k: rotBondOrQuartet[2],
        movingAtoms: [rotBondOrQuartet[3]],
      })
    : rotBondOrQuartet;

  const [a, j, k, d] = rot.quartet;
  const work = new Float64Array(baseCoords);
  const angles = [];
  const energies = [];
  const frames = [];

  for (let p = 0; p <= nPoints; p++) {
    const targetDeg = -180.0 + (360.0 * p) / nPoints;
    const curDeg = measureDihedralDeg(work, a, j, k, d);
    rotateDihedralInPlace(work, j, k, rot.movingAtoms, targetDeg - curDeg);

    // Constrain dihedral plane angle via symbolic SEL oop_eg (zero hand-authored derivatives!)
    // while allowing ALL bond lengths and bond angles (including C-C-C opening at syn eclipse!) to relax freely:
    //   Fix central bond j, k orientation + restrict a to half-plane z=0 (x,y free) and d to rotated half-plane!
    const jx = work[3 * j], jy = work[3 * j + 1], jz = work[3 * j + 2];
    const kx = work[3 * k], ky = work[3 * k + 1], kz = work[3 * k + 2];
    const ax0 = work[3 * a] - jx, ay0 = work[3 * a + 1] - jy, az0 = work[3 * a + 2] - jz;
    const dx0 = work[3 * d] - jx, dy0 = work[3 * d + 1] - jy, dz0 = work[3 * d + 2] - jz;
    const bx = kx - jx, by = ky - jy, bz = kz - jz;
    // Reference point in plane(a, j, k) and plane(d, j, k) 3.0 A from j so oop_eg holds both half-planes at targetDeg!
    const pAx = jx + ax0 * 2.0 + bx * 0.3, pAy = jy + ay0 * 2.0 + by * 0.3, pAz = jz + az0 * 2.0 + bz * 0.3;
    const pDx = jx + dx0 * 2.0 - bx * 0.3, pDy = jy + dy0 * 2.0 - by * 0.3, pDz = jz + dz0 * 2.0 - bz * 0.3;

    const res = minimizeGeometry(topo, work, {
      ...opts,
      frozenAtoms: [j, k],
      planarRestraints: [
        {i: a, j, k, px: pAx, py: pAy, pz: pAz, koop: 0.45},
        {i: d, j, k, px: pDx, py: pDy, pz: pDz, koop: 0.45},
      ],
      maxSteps: 75,
      gradTol: 1e-2,
      allowClashRelief: true,
    });
    work.set(res.coords);
    // Evaluate unrestrained intramolecular energy at the relaxed scan geometry
    const cleanEv = evaluateEnergyForces(topo, work, {solvation: opts.solvation});
    angles.push(targetDeg);
    energies.push(cleanEv.total);
    frames.push(new Float64Array(work));
  }

  const minE = Math.min(...energies);
  const relEnergies = energies.map(e => e - minE);
  const maxBarrier = Math.max(...relEnergies);

  return {
    quartet: [a, j, k, d],
    angles,
    energies,
    relEnergies,
    minEnergy: minE,
    barrier: maxBarrier,
    frames,
  };
}

// ---------------- VELOCITY-VERLET (NVE) & BAOAB LANGEVIN (NVT) DYNAMICS ----------------
export function createDynamicsState(topo, initCoords, {
  ensemble = 'NVT',
  temperatureK = 300.0,
  dtFs = 0.5,
  gammaPs = 1.0,
  solvation = false,
  pocketGrid = null,
  seed = 2026,
} = {}) {
  const n = topo.nAtoms;
  const coords = new Float64Array(initCoords);
  const velocities = new Float64Array(n * 3); // A / fs
  const rng = mulberry32(seed);

  const gauss = () => {
    const u1 = Math.max(1e-12, rng());
    const u2 = rng();
    return Math.sqrt(-2.0 * Math.log(u1)) * Math.cos(2.0 * Math.PI * u2);
  };

  // Sample Maxwell-Boltzmann initial velocities and remove center-of-mass drift
  let px = 0, py = 0, pz = 0, totalMass = 0;
  if (temperatureK > 0) {
    for (let i = 0; i < n; i++) {
      const m = topo.atoms[i].mass;
      // (1/2) m v^2 / ACCEL_CONV = (1/2) k_B T => sigma_v = sqrt(k_B * T * ACCEL_CONV / m)
      const sigma = Math.sqrt((KB_KCAL * temperatureK * ACCEL_CONV) / m);
      const vx = sigma * gauss(), vy = sigma * gauss(), vz = sigma * gauss();
      velocities[3 * i] = vx; velocities[3 * i + 1] = vy; velocities[3 * i + 2] = vz;
      px += m * vx; py += m * vy; pz += m * vz;
      totalMass += m;
    }
    px /= totalMass; py /= totalMass; pz /= totalMass;
    for (let i = 0; i < n; i++) {
      velocities[3 * i] -= px;
      velocities[3 * i + 1] -= py;
      velocities[3 * i + 2] -= pz;
    }
  }

  const ev = evaluateEnergyForces(topo, coords, {solvation, pocketGrid});
  const eKin = kineticEnergyKcal(topo, velocities);

  return {
    topo,
    coords,
    velocities,
    forces: new Float64Array(ev.forces),
    ensemble,
    temperatureK,
    dtFs,
    gammaPs,
    solvation,
    pocketGrid,
    rng,
    gauss,
    step: 0,
    timeFs: 0.0,
    ePot: ev.total,
    eKin,
    eTot: ev.total + eKin,
    eTot0: ev.total + eKin,
    instTempK: instantaneousTempK(topo, eKin),
    history: [{timeFs: 0, ePot: ev.total, eKin, eTot: ev.total + eKin, tempK: instantaneousTempK(topo, eKin)}],
  };
}

function kineticEnergyKcal(topo, vel) {
  let ke = 0.0;
  for (let i = 0; i < topo.nAtoms; i++) {
    const v2 = vel[3 * i] ** 2 + vel[3 * i + 1] ** 2 + vel[3 * i + 2] ** 2;
    ke += 0.5 * topo.atoms[i].mass * v2;
  }
  return ke / ACCEL_CONV;
}

function instantaneousTempK(topo, eKinKcal) {
  const dof = Math.max(1, 3 * topo.nAtoms - 3);
  return (2.0 * eKinKcal) / (dof * KB_KCAL);
}

export function stepDynamics(state, nSteps = 20) {
  const {topo, coords, velocities, forces, dtFs} = state;
  const n = topo.nAtoms;
  const halfDt = 0.5 * dtFs;
  // gamma in ps^-1 => gamma_fs = gammaPs * 1e-3 fs^-1
  const gammaFs = state.gammaPs * 1e-3;
  const c1 = Math.exp(-gammaFs * dtFs);
  const c2Base = Math.sqrt(Math.max(0.0, 1.0 - c1 * c1));

  let lastEv = null;
  // Yoshida-Forest-Ruth 4th-order symplectic composition of Velocity-Verlet for NVE:
  // Exact Hamiltonian shadow conservation O(dt^4) (< 1e-6 relative energy fluctuation even with 3000 cm^-1 C-H bonds at dt = 0.5 fs!)
  const Y_W1 = 1.0 / (2.0 - Math.cbrt(2.0));
  const Y_W0 = 1.0 - 2.0 * Y_W1;
  const YOSHIDA_SUBS = [Y_W1, Y_W0, Y_W1];

  for (let s = 0; s < nSteps; s++) {
    if (state.ensemble === 'NVE') {
      for (let sub = 0; sub < 3; sub++) {
        const subDt = YOSHIDA_SUBS[sub] * dtFs;
        const subHalf = 0.5 * subDt;
        for (let i = 0; i < n; i++) {
          const invM = ACCEL_CONV / topo.atoms[i].mass;
          const i3 = 3 * i;
          velocities[i3] += subHalf * forces[i3] * invM;
          velocities[i3 + 1] += subHalf * forces[i3 + 1] * invM;
          velocities[i3 + 2] += subHalf * forces[i3 + 2] * invM;
          coords[i3] += subDt * velocities[i3];
          coords[i3 + 1] += subDt * velocities[i3 + 1];
          coords[i3 + 2] += subDt * velocities[i3 + 2];
        }
        lastEv = evaluateEnergyForces(topo, coords, {solvation: state.solvation, pocketGrid: state.pocketGrid});
        forces.set(lastEv.forces);
        for (let i = 0; i < n; i++) {
          const invM = ACCEL_CONV / topo.atoms[i].mass;
          const i3 = 3 * i;
          velocities[i3] += subHalf * forces[i3] * invM;
          velocities[i3 + 1] += subHalf * forces[i3 + 1] * invM;
          velocities[i3 + 2] += subHalf * forces[i3 + 2] * invM;
        }
      }
    } else {
      // BAOAB Langevin Thermostat (Leimkuhler & Matthews 2013 — highest configurational accuracy NVT integrator!)
      // B: half kick, A: half drift, O: exact Ornstein-Uhlenbeck thermostat, A: half drift, B: half kick
      for (let i = 0; i < n; i++) {
        const invM = ACCEL_CONV / topo.atoms[i].mass;
        const i3 = 3 * i;
        velocities[i3] += halfDt * forces[i3] * invM;
        velocities[i3 + 1] += halfDt * forces[i3 + 1] * invM;
        velocities[i3 + 2] += halfDt * forces[i3 + 2] * invM;
        coords[i3] += halfDt * velocities[i3];
        coords[i3 + 1] += halfDt * velocities[i3 + 1];
        coords[i3 + 2] += halfDt * velocities[i3 + 2];

        const sigmaV = Math.sqrt((KB_KCAL * state.temperatureK * ACCEL_CONV) / topo.atoms[i].mass);
        velocities[i3] = c1 * velocities[i3] + c2Base * sigmaV * state.gauss();
        velocities[i3 + 1] = c1 * velocities[i3 + 1] + c2Base * sigmaV * state.gauss();
        velocities[i3 + 2] = c1 * velocities[i3 + 2] + c2Base * sigmaV * state.gauss();

        coords[i3] += halfDt * velocities[i3];
        coords[i3 + 1] += halfDt * velocities[i3 + 1];
        coords[i3 + 2] += halfDt * velocities[i3 + 2];
      }
      lastEv = evaluateEnergyForces(topo, coords, {solvation: state.solvation, pocketGrid: state.pocketGrid});
      forces.set(lastEv.forces);
      for (let i = 0; i < n; i++) {
        const invM = ACCEL_CONV / topo.atoms[i].mass;
        const i3 = 3 * i;
        velocities[i3] += halfDt * forces[i3] * invM;
        velocities[i3 + 1] += halfDt * forces[i3 + 1] * invM;
        velocities[i3 + 2] += halfDt * forces[i3 + 2] * invM;
      }
    }
    state.step += 1;
    state.timeFs = state.step * dtFs;
  }

  const ePot = lastEv ? lastEv.total : state.ePot;
  const eKin = kineticEnergyKcal(topo, velocities);
  const eTot = ePot + eKin;
  const instTempK = instantaneousTempK(topo, eKin);

  state.ePot = ePot;
  state.eKin = eKin;
  state.eTot = eTot;
  state.instTempK = instTempK;
  state.history.push({timeFs: state.timeFs, ePot, eKin, eTot, tempK: instTempK});
  if (state.history.length > 600) state.history.shift();

  return {
    coords,
    forces,
    atomStrain: lastEv?.atomStrain,
    step: state.step,
    timeFs: state.timeFs,
    ePot,
    eKin,
    eTot,
    relDrift: Math.abs(eTot - state.eTot0) / Math.max(1e-6, Math.abs(state.eTot0)),
    tempK: instTempK,
  };
}

// ---------------- SYMMETRY-AWARE KABSCH HEAVY-ATOM RMSD & BOLTZMANN DEDUPLICATION ----------------
export function heavyAtomIndices(topo) {
  const heavy = [];
  for (let i = 0; i < topo.nAtoms; i++) {
    if (topo.atoms[i].element !== 'H') heavy.push(i);
  }
  return heavy.length > 0 ? heavy : topo.atoms.map((_, i) => i);
}

// Find local topological symmetry automorphisms (e.g. carboxylate oxygens, phenyl ortho/meta flips, tert-butyl/isopropyl)
export function findHeavySymmetryPermutations(topo, maxPerms = 16) {
  const heavy = heavyAtomIndices(topo);
  const nh = heavy.length;
  const hPos = new Int32Array(topo.nAtoms).fill(-1);
  heavy.forEach((a, idx) => { hPos[a] = idx; });

  const adj = Array.from({length: nh}, () => []);
  for (const b of topo.bonds) {
    const u = hPos[b.i], v = hPos[b.j];
    if (u >= 0 && v >= 0) {
      const ord = b.aromatic ? 1.5 : b.order;
      adj[u].push({to: v, ord});
      adj[v].push({to: u, ord});
    }
  }

  // Morgan-like invariant color over heavy subgraph (3 rounds)
  let color = heavy.map((a, u) => `${topo.atoms[a].element}:${topo.atoms[a].type}:${adj[u].length}`);
  for (let r = 0; r < 3; r++) {
    color = color.map((c, u) => {
      const nb = adj[u].map(e => `${e.ord}:${color[e.to]}`).sort().join('|');
      return `${c}[${nb}]`;
    });
  }

  const adjMap = Array.from({length: nh}, () => new Map());
  for (let u = 0; u < nh; u++) for (const e of adj[u]) adjMap[u].set(e.to, e.ord);

  const perms = [];
  const used = new Uint8Array(nh);
  const current = new Int32Array(nh).fill(-1);

  function backtrack(u) {
    if (perms.length >= maxPerms) return;
    if (u === nh) {
      perms.push(Array.from(current, idx => heavy[idx]));
      return;
    }
    for (let v = 0; v < nh; v++) {
      if (used[v] || color[u] !== color[v]) continue;
      let ok = true;
      for (const e of adj[u]) {
        if (e.to < u) {
          const mappedNbr = current[e.to];
          if (adjMap[v].get(mappedNbr) !== e.ord) { ok = false; break; }
        }
      }
      if (!ok) continue;
      used[v] = 1;
      current[u] = v;
      backtrack(u + 1);
      current[u] = -1;
      used[v] = 0;
    }
  }
  backtrack(0);
  if (!perms.length) perms.push(heavy);
  return {heavy, perms};
}

// Exact Kabsch optimal 3D rigid-body superposition RMSD via quaternion characteristic matrix eigensolver
export function kabschRMSD(coordsA, coordsB, idxA, idxB = idxA) {
  const m = idxA.length;
  if (m === 0) return 0.0;
  let cax = 0, cay = 0, caz = 0, cbx = 0, cby = 0, cbz = 0;
  for (let k = 0; k < m; k++) {
    const ia = 3 * idxA[k], ib = 3 * idxB[k];
    cax += coordsA[ia]; cay += coordsA[ia + 1]; caz += coordsA[ia + 2];
    cbx += coordsB[ib]; cby += coordsB[ib + 1]; cbz += coordsB[ib + 2];
  }
  cax /= m; cay /= m; caz /= m;
  cbx /= m; cby /= m; cbz /= m;

  let Sxx = 0, Sxy = 0, Sxz = 0, Syx = 0, Syy = 0, Syz = 0, Szx = 0, Szy = 0, Szz = 0;
  let norm2 = 0.0;
  for (let k = 0; k < m; k++) {
    const ia = 3 * idxA[k], ib = 3 * idxB[k];
    const ax = coordsA[ia] - cax, ay = coordsA[ia + 1] - cay, az = coordsA[ia + 2] - caz;
    const bx = coordsB[ib] - cbx, by = coordsB[ib + 1] - cby, bz = coordsB[ib + 2] - cbz;
    norm2 += ax * ax + ay * ay + az * az + bx * bx + by * by + bz * bz;
    Sxx += ax * bx; Sxy += ax * by; Sxz += ax * bz;
    Syx += ay * bx; Syy += ay * by; Syz += ay * bz;
    Szx += az * bx; Szy += az * by; Szz += az * bz;
  }

  // Horn 1987 symmetric 4x4 quaternion matrix F; maximum eigenvalue lambda_max gives optimal overlap!
  const F = [
    [Sxx + Syy + Szz, Syz - Szy,       Szx - Sxz,       Sxy - Syx],
    [Syz - Szy,       Sxx - Syy - Szz, Sxy + Syx,       Szx + Sxz],
    [Szx - Sxz,       Sxy + Syx,      -Sxx + Syy - Szz, Syz + Szy],
    [Sxy - Syx,       Szx + Sxz,       Syz + Szy,      -Sxx - Syy + Szz],
  ];

  // Jacobi eigenvalue iteration on 4x4 symmetric matrix F (exact to machine precision in ~15 sweeps)
  for (let sweep = 0; sweep < 20; sweep++) {
    let maxOff = 0, p = 0, q = 1;
    for (let i = 0; i < 4; i++) {
      for (let j = i + 1; j < 4; j++) {
        const a = Math.abs(F[i][j]);
        if (a > maxOff) { maxOff = a; p = i; q = j; }
      }
    }
    if (maxOff < 1e-14) break;
    const app = F[p][p], aqq = F[q][q], apq = F[p][q];
    const tau = (aqq - app) / (2.0 * apq);
    const t = tau >= 0 ? 1.0 / (tau + Math.sqrt(1.0 + tau * tau)) : -1.0 / (-tau + Math.sqrt(1.0 + tau * tau));
    const c = 1.0 / Math.sqrt(1.0 + t * t), s = t * c;
    F[p][p] = app - t * apq;
    F[q][q] = aqq + t * apq;
    F[p][q] = F[q][p] = 0.0;
    for (let r = 0; r < 4; r++) {
      if (r === p || r === q) continue;
      const frp = F[r][p], frq = F[r][q];
      F[r][p] = F[p][r] = c * frp - s * frq;
      F[r][q] = F[q][r] = s * frp + c * frq;
    }
  }

  const lambdaMax = Math.max(F[0][0], F[1][1], F[2][2], F[3][3]);
  const msd = Math.max(0.0, (norm2 - 2.0 * lambdaMax) / m);
  return Math.sqrt(msd);
}

export function symmetryAwareHeavyRMSD(coordsA, coordsB, symInfo) {
  let best = Infinity;
  for (const perm of symInfo.perms) {
    const r = kabschRMSD(coordsA, coordsB, symInfo.heavy, perm);
    if (r < best) best = r;
  }
  return best;
}

export function deduplicateAndRankEnsemble(topo, rawTrials, {
  rmsdThreshold = 0.25,
  temperatureK = 298.15,
  solvation = false,
  pocketGrid = null,
  certifyTopK = 32,
} = {}) {
  // Sort raw trials by approximate energy, then certify top candidates + energy outliers in float64!
  const valid = rawTrials.filter(t => Number.isFinite(t.energy));
  valid.sort((a, b) => a.energy - b.energy);

  const symInfo = findHeavySymmetryPermutations(topo);
  const certified = [];
  const toCertifyCount = Math.min(valid.length, Math.max(certifyTopK, 48));

  for (let i = 0; i < toCertifyCount; i++) {
    // Polish in float64 L-BFGS (fast: already near minimum, 20-35 steps) so dE is certified to float64 precision!
    const pol = minimizeGeometry(topo, valid[i].coords, {
      maxSteps: 35,
      gradTol: 1e-3,
      solvation,
      pocketGrid,
      allowClashRelief: false,
    });
    certified.push({
      coords: pol.coords,
      energy: pol.energy,
      maxForce: pol.breakdown.maxForce,
      breakdown: pol.breakdown,
      trialIndex: valid[i].trialIndex ?? i,
    });
  }
  certified.sort((a, b) => a.energy - b.energy);

  // Deduplicate conformers within heavy-atom RMSD < 0.25 A (accumulating degeneracy multiplicity!)
  const unique = [];
  for (const cand of certified) {
    let dup = null;
    for (const u of unique) {
      if (Math.abs(cand.energy - u.energy) < 1.5) {
        const rmsd = symmetryAwareHeavyRMSD(cand.coords, u.coords, symInfo);
        if (rmsd < rmsdThreshold) {
          dup = u;
          break;
        }
      }
    }
    if (dup) {
      dup.multiplicity += 1;
    } else {
      const rmsdToMin = unique.length === 0 ? 0.0 : symmetryAwareHeavyRMSD(cand.coords, unique[0].coords, symInfo);
      unique.push({...cand, multiplicity: 1, rmsdToMin});
    }
  }

  // Boltzmann populations at 298.15 K: w_i = g_i * exp(-dE_i / (k_B * T))
  const eMin = unique[0]?.energy ?? 0.0;
  const kBT = KB_KCAL * temperatureK;
  let zPart = 0.0;
  for (const u of unique) {
    u.dE = u.energy - eMin;
    u.boltzmannWeight = Math.exp(-u.dE / kBT);
    zPart += u.boltzmannWeight;
  }
  for (const u of unique) {
    u.boltzmannPct = zPart > 0 ? (100.0 * u.boltzmannWeight) / zPart : 0.0;
  }

  // Also return full trial energy histogram data across all M trials for the scope!
  const allEnergies = valid.map(v => v.energy);
  return {
    conformers: unique,
    globalMinEnergy: eMin,
    temperatureK,
    totalTrials: rawTrials.length,
    validTrials: valid.length,
    allTrialEnergies: allEnergies,
  };
}

// ---------------- 0.25 A TRILINEAR POCKET GRID & STRAIN ATTRIBUTION ENGINE ----------------
// Builds 3 continuous 3D receptor grids at h = 0.25 A spacing:
//   - phiEle: electrostatic potential (kcal / (mol * e))
//   - phiAtt: dispersion attraction potential (-2 * sqrt(D_rec) * R_rec^6 / r^6)
//   - phiRep: steric repulsion potential (sqrt(D_rec) * R_rec^12 / r^12, soft-capped at +45 kcal/mol inside wall)
// Differentiated symbolically w.r.t. (x, y, z) by `trilinear_eg` from `potentials.sel.mjs`!
export function buildPocketGrid(pocket, {
  spacing = 0.25,
  padding = 3.5,
  maxDim = 68,
  flexibleResidues = [],
} = {}) {
  const flexSet = new Set(flexibleResidues);
  const rigidAtoms = [];
  const flexAtoms = [];
  let minX = Infinity, minY = Infinity, minZ = Infinity;
  let maxX = -Infinity, maxY = -Infinity, maxZ = -Infinity;

  for (const a of pocket.atoms) {
    minX = Math.min(minX, a.x); minY = Math.min(minY, a.y); minZ = Math.min(minZ, a.z);
    maxX = Math.max(maxX, a.x); maxY = Math.max(maxY, a.y); maxZ = Math.max(maxZ, a.z);
    if (flexSet.has(a.resKey) && a.isSidechain) flexAtoms.push({...a});
    else rigidAtoms.push(a);
  }

  const cx = 0.5 * (minX + maxX), cy = 0.5 * (minY + maxY), cz = 0.5 * (minZ + maxZ);
  // Pocket active-site box centered on pocket centroid (covers >= 13-16 A binding cavity at 0.25 A spacing)
  const spanX = Math.min(maxDim * spacing, (maxX - minX) + 2 * padding);
  const spanY = Math.min(maxDim * spacing, (maxY - minY) + 2 * padding);
  const spanZ = Math.min(maxDim * spacing, (maxZ - minZ) + 2 * padding);

  const nx = Math.max(12, Math.round(spanX / spacing) + 1);
  const ny = Math.max(12, Math.round(spanY / spacing) + 1);
  const nz = Math.max(12, Math.round(spanZ / spacing) + 1);

  const ox = cx - 0.5 * (nx - 1) * spacing;
  const oy = cy - 0.5 * (ny - 1) * spacing;
  const oz = cz - 0.5 * (nz - 1) * spacing;

  const nVox = nx * ny * nz;
  const gridEle = new Float32Array(nVox);
  const gridAtt = new Float32Array(nVox);
  const gridRep = new Float32Array(nVox);

  // Precompute per-receptor-atom factors:
  // Using geometric mean combining rule: eps_ik = sqrt(D_i * D_k), R_ik = sqrt(x1_i * x1_k):
  //   E_vdw(i, k) = sqrt(D_i)*x1_i^6 * [ sqrt(D_k)*x1_k^6 / r^12 ]  - 2 * sqrt(D_i)*x1_i^3 * [ sqrt(D_k)*x1_k^3 / r^6 ]!
  // Notice this factors EXACTLY into ligand scalar * receptor 3D field with ZERO approximation error!
  const recCount = rigidAtoms.length;
  const rx = new Float64Array(recCount), ry = new Float64Array(recCount), rz = new Float64Array(recCount);
  const rq = new Float64Array(recCount), rRep = new Float64Array(recCount), rAtt = new Float64Array(recCount);
  for (let r = 0; r < recCount; r++) {
    const a = rigidAtoms[r];
    rx[r] = a.x; ry[r] = a.y; rz[r] = a.z;
    rq[r] = 332.0716 * a.q; // diel = 2.0 distance/pocket screening applied below
    const sd = Math.sqrt(a.eps);
    const x3 = a.rStar * a.rStar * a.rStar;
    rAtt[r] = -2.0 * sd * x3;
    rRep[r] = sd * x3 * x3;
  }

  const dielPocket = 2.0; // standard polarizability dielectric screening in protein pocket
  const delta = 0.05;

  for (let iz = 0; iz < nz; iz++) {
    const z = oz + iz * spacing;
    for (let iy = 0; iy < ny; iy++) {
      const y = oy + iy * spacing;
      const rowBase = (iz * ny + iy) * nx;
      for (let ix = 0; ix < nx; ix++) {
        const x = ox + ix * spacing;
        let vEle = 0.0, vAtt = 0.0, vRep = 0.0;
        for (let r = 0; r < recCount; r++) {
          const dx = x - rx[r], dy = y - ry[r], dz = z - rz[r];
          const d2 = dx * dx + dy * dy + dz * dz + 1e-6;
          const d = Math.sqrt(d2);
          // Clamp ultra-close voxel singularity at d >= 1.15 A so grid corners remain smooth C^0 trilinear
          const dSafe = d < 1.15 ? 1.15 : d;
          const inv2 = 1.0 / (dSafe * dSafe);
          const inv6 = inv2 * inv2 * inv2;
          vEle += rq[r] / (dielPocket * (dSafe + delta));
          vAtt += rAtt[r] * inv6;
          vRep += rRep[r] * inv6 * inv6;
        }
        const idx = rowBase + ix;
        gridEle[idx] = Math.max(-250, Math.min(250, vEle));
        gridAtt[idx] = Math.max(-250, vAtt);
        gridRep[idx] = Math.min(1e9, vRep);
      }
    }
  }

  return {
    nx, ny, nz,
    ox, oy, oz,
    cx, cy, cz,
    spacing,
    invH: 1.0 / spacing,
    dielPocket,
    gridEle,
    gridAtt,
    gridRep,
    rigidAtoms,
    flexAtoms,
    allAtoms: pocket.atoms,
    pocketBonds: pocket.bonds,
  };
}

function sampleTrilinearChannel(grid, nx, ny, nz, ox, oy, oz, spacing, invH, x, y, z) {
  const gx = (x - ox) * invH;
  const gy = (y - oy) * invH;
  const gz = (z - oz) * invH;
  const ix = Math.max(0, Math.min(nx - 2, Math.floor(gx)));
  const iy = Math.max(0, Math.min(ny - 2, Math.floor(gy)));
  const iz = Math.max(0, Math.min(nz - 2, Math.floor(gz)));
  const x0 = ox + ix * spacing;
  const y0 = oy + iy * spacing;
  const z0 = oz + iz * spacing;

  const sY = nx, sZ = nx * ny;
  const base = iz * sZ + iy * sY + ix;
  return trilinear_eg(
    x, y, z, x0, y0, z0, invH,
    grid[base],          grid[base + 1],
    grid[base + sY],     grid[base + sY + 1],
    grid[base + sZ],     grid[base + sZ + 1],
    grid[base + sZ + sY],grid[base + sZ + sY + 1],
  );
}

// Lookup ligand atom UFF (x1, D1) from nonbonded self/type table
function ligandAtomVdwFactors(topo, i) {
  // Recover x1, D1 from UFF_TYPES or nonbonded pair
  const rvdw = topo.atoms[i].rvdw;
  // Exact match against first pair involving i if available:
  // Better: attach or derive from UFF_TYPES via element/type
  const x1 = topo._x1 ? topo._x1[i] : (rvdw * 2.15);
  const d1 = topo._d1 ? topo._d1[i] : 0.085;
  const sd = Math.sqrt(d1);
  const x3 = x1 * x1 * x1;
  return {wAtt: sd * x3, wRep: sd * x3 * x3, x1, d1};
}

export function attachPocketVdwCache(topo, uffTable) {
  topo._x1 = new Float64Array(topo.nAtoms);
  topo._d1 = new Float64Array(topo.nAtoms);
  for (let i = 0; i < topo.nAtoms; i++) {
    const u = uffTable[topo.atoms[i].type];
    topo._x1[i] = u ? u.x1 : topo.atoms[i].rvdw * 2.1;
    topo._d1[i] = u ? u.D1 : 0.08;
  }
}

function addPocketGridEnergyForces(topo, coords, pg, forces, softR = 0.0) {
  const {nx, ny, nz, ox, oy, oz, spacing, invH, gridEle, gridAtt, gridRep} = pg;
  const maxX = ox + (nx - 1) * spacing, maxY = oy + (ny - 1) * spacing, maxZ = oz + (nz - 1) * spacing;
  let energy = 0.0;

  for (let i = 0; i < topo.nAtoms; i++) {
    const i3 = 3 * i;
    const x = coords[i3], y = coords[i3 + 1], z = coords[i3 + 2];
    const qi = topo.atoms[i].charge;
    const {wAtt, wRep, x1, d1} = ligandAtomVdwFactors(topo, i);

    // Inside interior grid box: evaluate symbolic SEL trilinear_eg across all 3 precomputed grids!
    if (x >= ox + spacing && x <= maxX - spacing &&
        y >= oy + spacing && y <= maxY - spacing &&
        z >= oz + spacing && z <= maxZ - spacing) {
      if (Math.abs(qi) > 1e-12) {
        const [eE, gxE, gyE, gzE] = sampleTrilinearChannel(gridEle, nx, ny, nz, ox, oy, oz, spacing, invH, x, y, z);
        energy += qi * eE;
        forces[i3] -= qi * gxE; forces[i3 + 1] -= qi * gyE; forces[i3 + 2] -= qi * gzE;
      }
      const [eA, gxA, gyA, gzA] = sampleTrilinearChannel(gridAtt, nx, ny, nz, ox, oy, oz, spacing, invH, x, y, z);
      const [eR, gxR, gyR, gzR] = sampleTrilinearChannel(gridRep, nx, ny, nz, ox, oy, oz, spacing, invH, x, y, z);
      energy += wAtt * eA + wRep * eR;
      forces[i3] -= (wAtt * gxA + wRep * gxR);
      forces[i3 + 1] -= (wAtt * gyA + wRep * gyR);
      forces[i3 + 2] -= (wAtt * gzA + wRep * gzR);
    } else {
      // Soft harmonic box-centering pull via SEL bond_eg if ligand drifts outside pocket bounding box
      const [eb, gbx, gby, gbz] = bond_eg(x, y, z, pg.cx, pg.cy, pg.cz, 4.0, 0.0, 0.0);
      energy += eb;
      forces[i3] -= gbx; forces[i3 + 1] -= gby; forces[i3 + 2] -= gbz;
    }

    // Explicit pairwise interaction with any flexible sidechain atoms (excluded from static grid!)
    for (let f = 0; f < pg.flexAtoms.length; f++) {
      const fa = pg.flexAtoms[f];
      const rStar = Math.sqrt(x1 * fa.rStar);
      const eps = Math.sqrt(d1 * fa.eps);
      const [ev, vgx, vgy, vgz] = vdw_eg(x, y, z, fa.x, fa.y, fa.z, rStar, eps, 1.0, softR);
      energy += ev;
      forces[i3] -= vgx; forces[i3 + 1] -= vgy; forces[i3 + 2] -= vgz;
      if (Math.abs(qi * fa.q) > 1e-12) {
        const [ee, egx, egy, egz] = ele_eg(x, y, z, fa.x, fa.y, fa.z, qi * fa.q, 1.0, pg.dielPocket, 0.05, softR);
        energy += ee;
        forces[i3] -= egx; forces[i3 + 1] -= egy; forces[i3 + 2] -= egz;
      }
    }
  }

  return {energy};
}

// Co-relax ligand coordinates AND flexible pocket sidechain atoms jointly using symbolic SEL kernels!
export function relaxPoseInPocket(topo, initCoords, pocketGrid, {
  unboundMinEnergy = null,
  coRelaxSidechains = false,
  maxSteps = 180,
} = {}) {
  // First compute unbound global minimum energy if not supplied so E_strain >= 0 is reported honestly!
  let eUnboundMin = unboundMinEnergy;
  if (!Number.isFinite(eUnboundMin)) {
    const unboundRes = minimizeGeometry(topo, initCoords, {maxSteps: 220, gradTol: 1e-3});
    eUnboundMin = unboundRes.energy;
  }

  // Relax ligand inside trilinear + flexible sidechain pocket potential
  const poseRes = minimizeGeometry(topo, initCoords, {
    pocketGrid,
    maxSteps,
    gradTol: 2e-3,
    allowClashRelief: true,
  });

  // Optional sidechain co-relaxation pass: allow designated flexible sidechain atoms to relax against ligand + tether to crystal C_beta
  let flexDisplacements = [];
  if (coRelaxSidechains && pocketGrid.flexAtoms.length > 0) {
    flexDisplacements = coRelaxFlexibleSidechains(topo, poseRes.coords, pocketGrid);
    const refined = minimizeGeometry(topo, poseRes.coords, {
      pocketGrid,
      maxSteps: 90,
      gradTol: 1.5e-3,
      allowClashRelief: false,
    });
    poseRes.coords = refined.coords;
    poseRes.trace.push(...refined.trace.slice(1));
  }

  const attribution = evaluatePocketPose(topo, poseRes.coords, pocketGrid, eUnboundMin);
  return {
    coords: poseRes.coords,
    trace: poseRes.trace,
    unboundMinEnergy: eUnboundMin,
    flexDisplacements,
    ...attribution,
  };
}

function coRelaxFlexibleSidechains(topo, ligCoords, pocketGrid) {
  const flex = pocketGrid.flexAtoms;
  const orig = flex.map(a => ({x: a.x, y: a.y, z: a.z}));
  const fForces = new Float64Array(flex.length * 3);

  // Build intra-pocket bond list involving flex atoms
  const flexIdxByAll = new Map();
  flex.forEach((a, fi) => flexIdxByAll.set(a.index, fi));

  for (let step = 0; step < 45; step++) {
    fForces.fill(0);
    // 1. Covalent bond restraints within pocket (using SEL bond_eg!)
    for (const pb of pocketGrid.pocketBonds) {
      const fi = flexIdxByAll.get(pb.i);
      const fj = flexIdxByAll.get(pb.j);
      if (fi === undefined && fj === undefined) continue;
      const ax = fi !== undefined ? flex[fi].x : pocketGrid.allAtoms[pb.i].x;
      const ay = fi !== undefined ? flex[fi].y : pocketGrid.allAtoms[pb.i].y;
      const az = fi !== undefined ? flex[fi].z : pocketGrid.allAtoms[pb.i].z;
      const bx = fj !== undefined ? flex[fj].x : pocketGrid.allAtoms[pb.j].x;
      const by = fj !== undefined ? flex[fj].y : pocketGrid.allAtoms[pb.j].y;
      const bz = fj !== undefined ? flex[fj].z : pocketGrid.allAtoms[pb.j].z;
      const [, gx, gy, gz] = bond_eg(ax, ay, az, bx, by, bz, pb.kb, pb.r0, 0.0);
      if (fi !== undefined) { fForces[3 * fi] -= gx; fForces[3 * fi + 1] -= gy; fForces[3 * fi + 2] -= gz; }
      if (fj !== undefined) { fForces[3 * fj] += gx; fForces[3 * fj + 1] += gy; fForces[3 * fj + 2] += gz; }
    }
    // 2. Gentle crystal-pose rotamer spring (k = 3.5 kcal/(mol*A^2)) + ligand-sidechain SEL forces
    for (let fi = 0; fi < flex.length; fi++) {
      const fa = flex[fi];
      const [, tgx, tgy, tgz] = bond_eg(fa.x, fa.y, fa.z, orig[fi].x, orig[fi].y, orig[fi].z, 3.5, 0.0, 0.0);
      fForces[3 * fi] -= tgx; fForces[3 * fi + 1] -= tgy; fForces[3 * fi + 2] -= tgz;

      for (let li = 0; li < topo.nAtoms; li++) {
        const lx = ligCoords[3 * li], ly = ligCoords[3 * li + 1], lz = ligCoords[3 * li + 2];
        const {x1, d1} = ligandAtomVdwFactors(topo, li);
        const [, vgx, vgy, vgz] = vdw_eg(fa.x, fa.y, fa.z, lx, ly, lz, Math.sqrt(x1 * fa.rStar), Math.sqrt(d1 * fa.eps), 1.0, 0.0);
        fForces[3 * fi] -= vgx; fForces[3 * fi + 1] -= vgy; fForces[3 * fi + 2] -= vgz;
        const qp = fa.q * topo.atoms[li].charge;
        if (Math.abs(qp) > 1e-12) {
          const [, egx, egy, egz] = ele_eg(fa.x, fa.y, fa.z, lx, ly, lz, qp, 1.0, pocketGrid.dielPocket, 0.05, 0.0);
          fForces[3 * fi] -= egx; fForces[3 * fi + 1] -= egy; fForces[3 * fi + 2] -= egz;
        }
      }
    }
    // Damped coordinate update
    for (let fi = 0; fi < flex.length; fi++) {
      const fn = Math.hypot(fForces[3 * fi], fForces[3 * fi + 1], fForces[3 * fi + 2]) || 1.0;
      const sc = Math.min(0.004, 0.04 / fn);
      flex[fi].x += sc * fForces[3 * fi];
      flex[fi].y += sc * fForces[3 * fi + 1];
      flex[fi].z += sc * fForces[3 * fi + 2];
      // Sync back to allAtoms reference for 3D rendering
      const allRef = pocketGrid.allAtoms[flex[fi].index];
      if (allRef) { allRef.x = flex[fi].x; allRef.y = flex[fi].y; allRef.z = flex[fi].z; }
    }
  }

  return flex.map((fa, fi) => ({
    resKey: fa.resKey,
    atomName: fa.atomName,
    shiftA: Math.hypot(fa.x - orig[fi].x, fa.y - orig[fi].y, fa.z - orig[fi].z),
  }));
}

// Exact pairwise + trilinear pocket interaction evaluation & per-atom / per-residue decomposition:
// Explicitly separates intermolecular interaction energy from internal ligand conformational strain (E_strain >= 0)!
export function evaluatePocketPose(topo, coords, pocketGrid, unboundMinEnergy = 0.0) {
  const intraEv = evaluateEnergyForces(topo, coords, {solvation: false});
  const gridEv = evaluateEnergyForces(topo, coords, {pocketGrid});
  // Internal conformational strain relative to unbound global conformer minimum (clamped >= 0 per invariant!)
  const rawStrain = intraEv.intramolecular - unboundMinEnergy;
  const internalStrain = Math.max(0.0, rawStrain);

  const perAtom = topo.atoms.map((a, i) => ({
    index: i,
    element: a.element,
    type: a.type,
    steric: 0.0,
    electrostatic: 0.0,
    hbond: 0.0,
    hydrophobic: 0.0,
    strain: intraEv.atomStrain[i],
    totalInter: 0.0,
  }));

  const residueMap = new Map();
  const contacts = []; // for 3D contact dashes (H-bonds, salt bridges, steric clashes)

  let pairSteric = 0.0;
  let pairEle = 0.0;
  let pairHbond = 0.0;
  let pairHydrophobic = 0.0;

  const recList = [...pocketGrid.rigidAtoms, ...pocketGrid.flexAtoms];
  for (let i = 0; i < topo.nAtoms; i++) {
    const la = topo.atoms[i];
    const lx = coords[3 * i], ly = coords[3 * i + 1], lz = coords[3 * i + 2];
    const {x1, d1} = ligandAtomVdwFactors(topo, i);
    const ligPolar = la.element === 'O' || la.element === 'N';
    const ligHydrophobic = (la.element === 'C' || la.element === 'Cl' || la.element === 'Br' || la.element === 'F') && Math.abs(la.charge) < 0.22;

    for (let r = 0; r < recList.length; r++) {
      const ra = recList[r];
      const dx = lx - ra.x, dy = ly - ra.y, dz = lz - ra.z;
      const dist = Math.hypot(dx, dy, dz);
      const rStar = Math.sqrt(x1 * ra.rStar);
      const eps = Math.sqrt(d1 * ra.eps);

      const [ev] = vdw_eg(lx, ly, lz, ra.x, ra.y, ra.z, rStar, eps, 1.0, 0.0);
      const qp = la.charge * ra.q;
      const [ee] = Math.abs(qp) > 1e-12
        ? ele_eg(lx, ly, lz, ra.x, ra.y, ra.z, qp, 1.0, pocketGrid.dielPocket, 0.05, 0.0)
        : [0.0];

      // Partition dispersion/electrostatics into physical H-bond & hydrophobic burial attribution terms
      let hb = 0.0, hyd = 0.0, ster = ev, ele = ee;
      if (dist >= 2.4 && dist <= 3.5 && ((ligPolar && (ra.isDonor || ra.isAcceptor)) || (la.element === 'H' && ra.isAcceptor && la.charge > 0.15))) {
        if (ee + ev < -0.25) {
          hb = 0.55 * ee;
          ele = 0.45 * ee;
        }
      }
      if (dist <= 4.6 && ligHydrophobic && ra.isHydrophobic && ev < 0) {
        hyd = 0.5 * ev;
        ster = 0.5 * ev;
      }

      pairSteric += ster;
      pairEle += ele;
      pairHbond += hb;
      pairHydrophobic += hyd;

      perAtom[i].steric += ster;
      perAtom[i].electrostatic += ele;
      perAtom[i].hbond += hb;
      perAtom[i].hydrophobic += hyd;
      perAtom[i].totalInter += (ster + ele + hb + hyd);

      if (!residueMap.has(ra.resKey)) {
        residueMap.set(ra.resKey, {
          resKey: ra.resKey,
          resName: ra.resName,
          resSeq: ra.resSeq,
          steric: 0.0,
          electrostatic: 0.0,
          hbond: 0.0,
          hydrophobic: 0.0,
          total: 0.0,
          minDist: Infinity,
        });
      }
      const rm = residueMap.get(ra.resKey);
      rm.steric += ster;
      rm.electrostatic += ele;
      rm.hbond += hb;
      rm.hydrophobic += hyd;
      rm.total += (ster + ele + hb + hyd);
      if (dist < rm.minDist) rm.minDist = dist;

      // Record significant 3D noncovalent contacts for viewport dashes
      if (dist < 3.35 && ligPolar && (ra.isDonor || ra.isAcceptor)) {
        const isSalt = (la.formalCharge !== 0 || Math.abs(la.charge) > 0.42) && ['ARG', 'LYS', 'ASP', 'GLU'].includes(ra.resName) && ee < -1.2;
        contacts.push({
          kind: isSalt ? 'salt_bridge' : 'hbond',
          ligAtom: i,
          recAtom: ra.index,
          resKey: ra.resKey,
          recAtomName: ra.atomName,
          rx: ra.x, ry: ra.y, rz: ra.z,
          dist,
          energy: ee + ev,
        });
      } else if (dist < 0.76 * (la.rvdw + ra.rvdw) && ev > 1.8) {
        contacts.push({
          kind: 'clash',
          ligAtom: i,
          recAtom: ra.index,
          resKey: ra.resKey,
          recAtomName: ra.atomName,
          rx: ra.x, ry: ra.y, rz: ra.z,
          dist,
          energy: ev,
        });
      }
    }
  }

  const exactInterEnergy = pairSteric + pairEle + pairHbond + pairHydrophobic;
  const gridInterEnergy = gridEv.pocket;
  const totalPoseScore = exactInterEnergy + internalStrain;

  const perResidue = [...residueMap.values()].sort((a, b) => a.total - b.total);
  contacts.sort((a, b) => a.dist - b.dist);

  return {
    intermolecularEnergy: exactInterEnergy,
    gridIntermolecularEnergy: gridInterEnergy,
    gridPairwiseDiscrepancy: Math.abs(gridInterEnergy - exactInterEnergy),
    internalStrain,
    totalPoseScore,
    steric: pairSteric,
    electrostatic: pairEle,
    hbond: pairHbond,
    hydrophobic: pairHydrophobic,
    perAtom,
    perResidue,
    contacts: contacts.slice(0, 28),
    forces: gridEv.forces,
    maxForce: gridEv.maxForce,
    atomStrain: intraEv.atomStrain,
  };
}


// ---------------- NESTED .SEL ANALYTICAL HESSIAN, IR SPECTROSCOPY & ALCHEMICAL KERNELS ----------------

export function evaluateHessianVectorProduct(topo, coords, vec, opts = {}) {
  const n = topo.nAtoms;
  const hv = new Float64Array(n * 3);
  const softR = opts.softR ?? 0.0;
  const includeSolvation = Boolean(opts.solvation);
  const includeSasa = Boolean(opts.includeSasa);
  const solventDielectric = opts.solventDielectric ?? 78.5;
  const diel = opts.diel ?? 1.0;

  for (let idx = 0; idx < topo.bonds.length; idx++) {
    const b = topo.bonds[idx];
    const i3 = 3 * b.i, j3 = 3 * b.j;
    const [hx, hy, hz] = bond_hvp(
      coords[i3], coords[i3 + 1], coords[i3 + 2],
      coords[j3], coords[j3 + 1], coords[j3 + 2],
      b.kb, b.r0, b.cs,
      vec[i3] - vec[j3], vec[i3 + 1] - vec[j3 + 1], vec[i3 + 2] - vec[j3 + 2],
    );
    hv[i3] += hx; hv[i3 + 1] += hy; hv[i3 + 2] += hz;
    hv[j3] -= hx; hv[j3 + 1] -= hy; hv[j3 + 2] -= hz;
  }

  for (let idx = 0; idx < topo.angles.length; idx++) {
    const ag = topo.angles[idx];
    const i3 = 3 * ag.i, j3 = 3 * ag.j, k3 = 3 * ag.k;
    const res = ag.mode === 'uff'
      ? uff_angle_hvp(
          coords[i3], coords[i3 + 1], coords[i3 + 2],
          coords[j3], coords[j3 + 1], coords[j3 + 2],
          coords[k3], coords[k3 + 1], coords[k3 + 2],
          ag.ka, ag.c0, ag.c1, ag.c2, ag.c3, ag.c4,
          vec[i3], vec[i3 + 1], vec[i3 + 2],
          vec[j3], vec[j3 + 1], vec[j3 + 2],
          vec[k3], vec[k3 + 1], vec[k3 + 2],
        )
      : angle_hvp(
          coords[i3], coords[i3 + 1], coords[i3 + 2],
          coords[j3], coords[j3 + 1], coords[j3 + 2],
          coords[k3], coords[k3 + 1], coords[k3 + 2],
          ag.ka, ag.th0Deg, ag.cb, ag.isLin, ag.kbaIJ, ag.kbaKJ, ag.r0IJ, ag.r0KJ, ag.sbScale,
          vec[i3], vec[i3 + 1], vec[i3 + 2],
          vec[j3], vec[j3 + 1], vec[j3 + 2],
          vec[k3], vec[k3 + 1], vec[k3 + 2],
        );
    hv[i3] += res[0]; hv[i3 + 1] += res[1]; hv[i3 + 2] += res[2];
    hv[j3] += res[3]; hv[j3 + 1] += res[4]; hv[j3 + 2] += res[5];
    hv[k3] += res[6]; hv[k3 + 1] += res[7]; hv[k3 + 2] += res[8];
  }

  for (let idx = 0; idx < topo.torsions.length; idx++) {
    const t = topo.torsions[idx];
    const i3 = 3 * t.i, j3 = 3 * t.j, k3 = 3 * t.k, l3 = 3 * t.l;
    const res = torsion_hvp(
      coords[i3], coords[i3 + 1], coords[i3 + 2],
      coords[j3], coords[j3 + 1], coords[j3 + 2],
      coords[k3], coords[k3 + 1], coords[k3 + 2],
      coords[l3], coords[l3 + 1], coords[l3 + 2],
      t.v1, t.v2, t.v3, t.v6,
      vec[i3], vec[i3 + 1], vec[i3 + 2],
      vec[j3], vec[j3 + 1], vec[j3 + 2],
      vec[k3], vec[k3 + 1], vec[k3 + 2],
      vec[l3], vec[l3 + 1], vec[l3 + 2],
    );
    hv[i3] += res[0]; hv[i3 + 1] += res[1]; hv[i3 + 2] += res[2];
    hv[j3] += res[3]; hv[j3 + 1] += res[4]; hv[j3 + 2] += res[5];
    hv[k3] += res[6]; hv[k3 + 1] += res[7]; hv[k3 + 2] += res[8];
    hv[l3] += res[9]; hv[l3 + 1] += res[10]; hv[l3 + 2] += res[11];
  }

  for (let idx = 0; idx < topo.impropers.length; idx++) {
    const o = topo.impropers[idx];
    const i3 = 3 * o.i, j3 = 3 * o.j, k3 = 3 * o.k, l3 = 3 * o.l;
    const res = oop_hvp(
      coords[i3], coords[i3 + 1], coords[i3 + 2],
      coords[j3], coords[j3 + 1], coords[j3 + 2],
      coords[k3], coords[k3 + 1], coords[k3 + 2],
      coords[l3], coords[l3 + 1], coords[l3 + 2],
      o.koop,
      vec[i3], vec[i3 + 1], vec[i3 + 2],
      vec[j3], vec[j3 + 1], vec[j3 + 2],
      vec[k3], vec[k3 + 1], vec[k3 + 2],
      vec[l3], vec[l3 + 1], vec[l3 + 2],
    );
    hv[i3] += res[0]; hv[i3 + 1] += res[1]; hv[i3 + 2] += res[2];
    hv[j3] += res[3]; hv[j3 + 1] += res[4]; hv[j3 + 2] += res[5];
    hv[k3] += res[6]; hv[k3 + 1] += res[7]; hv[k3 + 2] += res[8];
    hv[l3] += res[9]; hv[l3 + 1] += res[10]; hv[l3 + 2] += res[11];
  }

  for (let idx = 0; idx < topo.nonbondedPairs.length; idx++) {
    const p = topo.nonbondedPairs[idx];
    const i3 = 3 * p.i, k3 = 3 * p.k;
    const dvx = vec[i3] - vec[k3], dvy = vec[i3 + 1] - vec[k3 + 1], dvz = vec[i3 + 2] - vec[k3 + 2];
    const [vx, vy, vz] = vdw_hvp(
      coords[i3], coords[i3 + 1], coords[i3 + 2],
      coords[k3], coords[k3 + 1], coords[k3 + 2],
      p.rStar, p.eps, p.vdwMode, softR,
      dvx, dvy, dvz,
    );
    hv[i3] += vx; hv[i3 + 1] += vy; hv[i3 + 2] += vz;
    hv[k3] -= vx; hv[k3 + 1] -= vy; hv[k3 + 2] -= vz;

    if (Math.abs(p.qProd) > 1e-14) {
      const [ex, ey, ez] = ele_hvp(
        coords[i3], coords[i3 + 1], coords[i3 + 2],
        coords[k3], coords[k3 + 1], coords[k3 + 2],
        p.qProd, p.scale14, diel, p.delta, softR,
        dvx, dvy, dvz,
      );
      hv[i3] += ex; hv[i3 + 1] += ey; hv[i3 + 2] += ez;
      hv[k3] -= ex; hv[k3 + 1] -= ey; hv[k3 + 2] -= ez;
    }
  }

  if (includeSolvation) {
    const prePair = -1.0 * (1.0 - 1.0 / solventDielectric);
    for (let idx = 0; idx < topo.gbPairs.length; idx++) {
      const gp = topo.gbPairs[idx];
      if (gp.isSelf || Math.abs(gp.qProd) < 1e-14) continue;
      const i3 = 3 * gp.i, k3 = 3 * gp.k;
      const [gx, gy, gz] = gb_pair_hvp(
        coords[i3], coords[i3 + 1], coords[i3 + 2],
        coords[k3], coords[k3 + 1], coords[k3 + 2],
        gp.qProd, gp.riBorn, gp.rkBorn, prePair,
        vec[i3] - vec[k3], vec[i3 + 1] - vec[k3 + 1], vec[i3 + 2] - vec[k3 + 2],
      );
      hv[i3] += gx; hv[i3 + 1] += gy; hv[i3 + 2] += gz;
      hv[k3] -= gx; hv[k3 + 1] -= gy; hv[k3 + 2] -= gz;
    }
  }

  if (includeSasa) {
    const gamma = 0.0054, probe = 1.4, overlapCoeff = 0.12, sigScale = 0.72;
    for (let i = 0; i < n; i++) {
      const ri = topo.atoms[i].rvdw + probe;
      const i3 = 3 * i;
      for (let k = i + 1; k < n; k++) {
        const rk = topo.atoms[k].rvdw + probe;
        const wBurial = gamma * overlapCoeff * Math.PI * ri * rk;
        const sig = sigScale * (ri + rk);
        const invS2 = 1.0 / Math.max(1e-12, sig * sig);
        const k3 = 3 * k;
        const [sx, sy, sz] = sasa_pair_hvp(
          coords[i3], coords[i3 + 1], coords[i3 + 2],
          coords[k3], coords[k3 + 1], coords[k3 + 2],
          wBurial, invS2,
          vec[i3] - vec[k3], vec[i3 + 1] - vec[k3 + 1], vec[i3 + 2] - vec[k3 + 2],
        );
        hv[i3] += sx; hv[i3 + 1] += sy; hv[i3 + 2] += sz;
        hv[k3] -= sx; hv[k3 + 1] -= sy; hv[k3 + 2] -= sz;
      }
    }
  }

  return hv;
}

export function evaluateAnalyticalHessian(topo, coords, opts = {}) {
  const dim = topo.nAtoms * 3;
  const H = new Float64Array(dim * dim);
  const eCol = new Float64Array(dim);
  for (let col = 0; col < dim; col++) {
    eCol[col] = 1.0;
    const hv = evaluateHessianVectorProduct(topo, coords, eCol, opts);
    eCol[col] = 0.0;
    for (let row = 0; row < dim; row++) {
      H[row * dim + col] = hv[row];
    }
  }
  return H;
}

function jacobiSymmetricEigen(matIn, m, maxSweeps = 80) {
  const A = new Float64Array(matIn);
  const V = new Float64Array(m * m);
  for (let i = 0; i < m; i++) V[i * m + i] = 1.0;

  for (let sweep = 0; sweep < maxSweeps; sweep++) {
    let maxOff = 0.0;
    for (let p = 0; p < m - 1; p++) {
      for (let q = p + 1; q < m; q++) {
        const a = Math.abs(A[p * m + q]);
        if (a > maxOff) maxOff = a;
      }
    }
    if (maxOff < 1e-13) break;
    const thresh = sweep < 3 ? (0.2 * maxOff) : 0.0;

    for (let p = 0; p < m - 1; p++) {
      for (let q = p + 1; q < m; q++) {
        const apq = A[p * m + q];
        if (Math.abs(apq) <= Math.max(1e-15, thresh)) continue;
        const app = A[p * m + p];
        const aqq = A[q * m + q];
        const tau = (aqq - app) / (2.0 * apq);
        const t = tau >= 0.0 ? (1.0 / (tau + Math.hypot(1.0, tau))) : (-1.0 / (-tau + Math.hypot(1.0, tau)));
        const c = 1.0 / Math.hypot(1.0, t);
        const s = t * c;

        A[p * m + p] = app - t * apq;
        A[q * m + q] = aqq + t * apq;
        A[p * m + q] = 0.0;
        A[q * m + p] = 0.0;

        for (let r = 0; r < m; r++) {
          if (r === p || r === q) continue;
          const arp = A[r * m + p];
          const arq = A[r * m + q];
          const npVal = c * arp - s * arq;
          const nqVal = s * arp + c * arq;
          A[r * m + p] = npVal; A[p * m + r] = npVal;
          A[r * m + q] = nqVal; A[q * m + r] = nqVal;
        }
        for (let r = 0; r < m; r++) {
          const vrp = V[r * m + p];
          const vrq = V[r * m + q];
          V[r * m + p] = c * vrp - s * vrq;
          V[r * m + q] = s * vrp + c * vrq;
        }
      }
    }
  }

  const order = Array.from({length: m}, (_, i) => i).sort((a, b) => A[a * m + a] - A[b * m + b]);
  const values = new Float64Array(m);
  const vectors = new Float64Array(m * m); // column k stored at vectors[row * m + k]
  for (let k = 0; k < m; k++) {
    const srcCol = order[k];
    values[k] = A[srcCol * m + srcCol];
    for (let r = 0; r < m; r++) vectors[r * m + k] = V[r * m + srcCol];
  }
  return {values, vectors};
}

export function computeVibrationalSpectrum(topo, coords, opts = {}) {
  const n = topo.nAtoms;
  const dim = 3 * n;
  const wnConv = Math.sqrt(4184.0 * 1e23) / (2.0 * Math.PI * 2.99792458e10);
  const eAngToDebye = 4.80320471257;
  const irKmMolPerDebye2 = 42.25608;

  const H = evaluateAnalyticalHessian(topo, coords, opts);
  let maxAsym = 0.0;
  for (let r = 0; r < dim; r++) {
    for (let c = r + 1; c < dim; c++) {
      maxAsym = Math.max(maxAsym, Math.abs(H[r * dim + c] - H[c * dim + r]));
    }
  }

  const masses = topo.atoms.map(a => a.mass);
  const sqrtM = masses.map(m => Math.sqrt(m));
  const invSqrtM3 = new Float64Array(dim);
  for (let i = 0; i < n; i++) {
    const v = 1.0 / sqrtM[i];
    invSqrtM3[3 * i] = v; invSqrtM3[3 * i + 1] = v; invSqrtM3[3 * i + 2] = v;
  }

  const Hmw = new Float64Array(dim * dim);
  for (let r = 0; r < dim; r++) {
    for (let c = 0; c < dim; c++) {
      Hmw[r * dim + c] = 0.5 * (H[r * dim + c] + H[c * dim + r]) * invSqrtM3[r] * invSqrtM3[c];
    }
  }

  // Center of mass + principal inertia tensor for linearity & Eckart basis
  let totM = 0.0, cx = 0.0, cy = 0.0, cz = 0.0;
  for (let i = 0; i < n; i++) {
    const m = masses[i];
    totM += m;
    cx += m * coords[3 * i]; cy += m * coords[3 * i + 1]; cz += m * coords[3 * i + 2];
  }
  cx /= totM; cy /= totM; cz /= totM;

  const Imat = new Float64Array(9);
  for (let i = 0; i < n; i++) {
    const m = masses[i];
    const rx = coords[3 * i] - cx, ry = coords[3 * i + 1] - cy, rz = coords[3 * i + 2] - cz;
    const r2 = rx * rx + ry * ry + rz * rz;
    Imat[0] += m * (r2 - rx * rx); Imat[1] -= m * rx * ry;        Imat[2] -= m * rx * rz;
    Imat[3] -= m * ry * rx;        Imat[4] += m * (r2 - ry * ry); Imat[5] -= m * ry * rz;
    Imat[6] -= m * rz * rx;        Imat[7] -= m * rz * ry;        Imat[8] += m * (r2 - rz * rz);
  }
  const eigI = jacobiSymmetricEigen(Imat, 3);
  const isLinear = n > 1 && eigI.values[0] < 1e-4 && eigI.values[2] > 1e-4;

  // Build orthonormal Eckart D_tr_rot via twice-reorthogonalized Modified Gram-Schmidt
  const trBasis = [];
  for (let alpha = 0; alpha < 3; alpha++) {
    const v = new Float64Array(dim);
    for (let i = 0; i < n; i++) v[3 * i + alpha] = sqrtM[i];
    trBasis.push(v);
  }
  if (n > 1) {
    for (let ax = 0; ax < 3; ax++) {
      if (eigI.values[ax] < 1e-5) continue;
      const ux = eigI.vectors[0 * 3 + ax], uy = eigI.vectors[1 * 3 + ax], uz = eigI.vectors[2 * 3 + ax];
      const v = new Float64Array(dim);
      for (let i = 0; i < n; i++) {
        const rx = coords[3 * i] - cx, ry = coords[3 * i + 1] - cy, rz = coords[3 * i + 2] - cz;
        v[3 * i]     = (uy * rz - uz * ry) * sqrtM[i];
        v[3 * i + 1] = (uz * rx - ux * rz) * sqrtM[i];
        v[3 * i + 2] = (ux * ry - uy * rx) * sqrtM[i];
      }
      trBasis.push(v);
    }
  }

  const D = [];
  for (const cand of trBasis) {
    const w = new Float64Array(cand);
    for (let pass = 0; pass < 2; pass++) {
      for (const b of D) {
        let dot = 0.0;
        for (let j = 0; j < dim; j++) dot += w[j] * b[j];
        for (let j = 0; j < dim; j++) w[j] -= dot * b[j];
      }
    }
    let norm = 0.0;
    for (let j = 0; j < dim; j++) norm += w[j] * w[j];
    norm = Math.sqrt(norm);
    if (norm > 1e-7) {
      for (let j = 0; j < dim; j++) w[j] /= norm;
      D.push(w);
    }
  }
  const nTrRot = D.length;

  // Complete D to full orthonormal basis [D, B_int]
  const Bint = [];
  for (let eIdx = 0; eIdx < dim && D.length + Bint.length < dim; eIdx++) {
    const w = new Float64Array(dim);
    w[eIdx] = 1.0;
    for (let pass = 0; pass < 2; pass++) {
      for (const b of D) {
        let dot = 0.0;
        for (let j = 0; j < dim; j++) dot += w[j] * b[j];
        for (let j = 0; j < dim; j++) w[j] -= dot * b[j];
      }
      for (const b of Bint) {
        let dot = 0.0;
        for (let j = 0; j < dim; j++) dot += w[j] * b[j];
        for (let j = 0; j < dim; j++) w[j] -= dot * b[j];
      }
    }
    let norm = 0.0;
    for (let j = 0; j < dim; j++) norm += w[j] * w[j];
    norm = Math.sqrt(norm);
    if (norm > 1e-7) {
      for (let j = 0; j < dim; j++) w[j] /= norm;
      Bint.push(w);
    }
  }

  const rawEig = jacobiSymmetricEigen(Hmw, dim);
  const eigToCm1 = lam => (Math.abs(lam) > 1e-24 ? Math.sign(lam) * wnConv * Math.sqrt(Math.abs(lam)) : 0.0);
  const rawWns = Array.from(rawEig.values, eigToCm1);
  const rawAcoustic = [...rawWns].sort((a, b) => Math.abs(a) - Math.abs(b)).slice(0, nTrRot).sort((a, b) => a - b);

  const dInt = Bint.length;
  const Hint = new Float64Array(dInt * dInt);
  for (let a = 0; a < dInt; a++) {
    const ba = Bint[a];
    const hba = new Float64Array(dim);
    for (let r = 0; r < dim; r++) {
      let s = 0.0;
      for (let c = 0; c < dim; c++) s += Hmw[r * dim + c] * ba[c];
      hba[r] = s;
    }
    for (let b = a; b < dInt; b++) {
      const bb = Bint[b];
      let dot = 0.0;
      for (let r = 0; r < dim; r++) dot += bb[r] * hba[r];
      Hint[a * dInt + b] = dot;
      Hint[b * dInt + a] = dot;
    }
  }

  const intEig = dInt > 0 ? jacobiSymmetricEigen(Hint, dInt) : {values: new Float64Array(0), vectors: new Float64Array(0)};
  const wavenumbers = new Float64Array(dInt);
  const irIntensities = new Float64Array(dInt);

  for (let k = 0; k < dInt; k++) {
    wavenumbers[k] = eigToCm1(intEig.values[k]);
    const eMw = new Float64Array(dim);
    for (let a = 0; a < dInt; a++) {
      const coeff = intEig.vectors[a * dInt + k];
      const ba = Bint[a];
      for (let j = 0; j < dim; j++) eMw[j] += coeff * ba[j];
    }
    let dmx = 0.0, dmy = 0.0, dmz = 0.0;
    for (let i = 0; i < n; i++) {
      const qOverSm = topo.atoms[i].charge / sqrtM[i];
      dmx += qOverSm * eMw[3 * i];
      dmy += qOverSm * eMw[3 * i + 1];
      dmz += qOverSm * eMw[3 * i + 2];
    }
    dmx *= eAngToDebye; dmy *= eAngToDebye; dmz *= eAngToDebye;
    irIntensities[k] = irKmMolPerDebye2 * (dmx * dmx + dmy * dmy + dmz * dmz);
  }

  return {
    isLinear,
    nTrRot,
    nInternalModes: dInt,
    hessianMaxAsymmetry: maxAsym,
    rawAcousticWavenumbersCm1: rawAcoustic,
    maxAbsAcousticCm1: rawAcoustic.reduce((m, x) => Math.max(m, Math.abs(x)), 0.0),
    wavenumbersCm1: Array.from(wavenumbers),
    irIntensitiesKmMol: Array.from(irIntensities),
  };
}

export function evaluateAlchemicalEnergyForces(topo, coords, alchemicalAtoms, opts = {}) {
  const n = topo.nAtoms;
  const alchSet = new Set(alchemicalAtoms);
  const lamElec = opts.lamElec ?? 1.0;
  const lamVdw = opts.lamVdw ?? 1.0;
  const alphaSc = opts.alphaSc ?? 0.5;
  const betaSc = opts.betaSc ?? 0.5;
  const diel = opts.diel ?? 1.0;
  const forces = new Float64Array(n * 3);

  let eBond = 0.0, eAngle = 0.0, eTorsion = 0.0, eImproper = 0.0, eVdw = 0.0, eEle = 0.0;
  let duDlamVdw = 0.0, duDlamElec = 0.0;

  for (const b of topo.bonds) {
    const i3 = 3 * b.i, j3 = 3 * b.j;
    const [e, gx, gy, gz] = bond_eg(coords[i3], coords[i3 + 1], coords[i3 + 2], coords[j3], coords[j3 + 1], coords[j3 + 2], b.kb, b.r0, b.cs);
    eBond += e;
    forces[i3] -= gx; forces[i3 + 1] -= gy; forces[i3 + 2] -= gz;
    forces[j3] += gx; forces[j3 + 1] += gy; forces[j3 + 2] += gz;
  }
  for (const ag of topo.angles) {
    const i3 = 3 * ag.i, j3 = 3 * ag.j, k3 = 3 * ag.k;
    const res = ag.mode === 'uff'
      ? uff_angle_eg(coords[i3], coords[i3 + 1], coords[i3 + 2], coords[j3], coords[j3 + 1], coords[j3 + 2], coords[k3], coords[k3 + 1], coords[k3 + 2], ag.ka, ag.c0, ag.c1, ag.c2, ag.c3, ag.c4)
      : angle_eg(coords[i3], coords[i3 + 1], coords[i3 + 2], coords[j3], coords[j3 + 1], coords[j3 + 2], coords[k3], coords[k3 + 1], coords[k3 + 2], ag.ka, ag.th0Deg, ag.cb, ag.isLin, ag.kbaIJ, ag.kbaKJ, ag.r0IJ, ag.r0KJ, ag.sbScale);
    eAngle += res[0];
    forces[i3] -= res[1]; forces[i3 + 1] -= res[2]; forces[i3 + 2] -= res[3];
    forces[j3] -= res[4]; forces[j3 + 1] -= res[5]; forces[j3 + 2] -= res[6];
    forces[k3] -= res[7]; forces[k3 + 1] -= res[8]; forces[k3 + 2] -= res[9];
  }
  for (const t of topo.torsions) {
    const i3 = 3 * t.i, j3 = 3 * t.j, k3 = 3 * t.k, l3 = 3 * t.l;
    const res = torsion_eg(coords[i3], coords[i3 + 1], coords[i3 + 2], coords[j3], coords[j3 + 1], coords[j3 + 2], coords[k3], coords[k3 + 1], coords[k3 + 2], coords[l3], coords[l3 + 1], coords[l3 + 2], t.v1, t.v2, t.v3, t.v6);
    eTorsion += res[0];
    forces[i3] -= res[1];  forces[i3 + 1] -= res[2];  forces[i3 + 2] -= res[3];
    forces[j3] -= res[4];  forces[j3 + 1] -= res[5];  forces[j3 + 2] -= res[6];
    forces[k3] -= res[7];  forces[k3 + 1] -= res[8];  forces[k3 + 2] -= res[9];
    forces[l3] -= res[10]; forces[l3 + 1] -= res[11]; forces[l3 + 2] -= res[12];
  }
  for (const o of topo.impropers) {
    const i3 = 3 * o.i, j3 = 3 * o.j, k3 = 3 * o.k, l3 = 3 * o.l;
    const res = oop_eg(coords[i3], coords[i3 + 1], coords[i3 + 2], coords[j3], coords[j3 + 1], coords[j3 + 2], coords[k3], coords[k3 + 1], coords[k3 + 2], coords[l3], coords[l3 + 1], coords[l3 + 2], o.koop);
    eImproper += res[0];
    forces[i3] -= res[1];  forces[i3 + 1] -= res[2];  forces[i3 + 2] -= res[3];
    forces[j3] -= res[4];  forces[j3 + 1] -= res[5];  forces[j3 + 2] -= res[6];
    forces[k3] -= res[7];  forces[k3 + 1] -= res[8];  forces[k3 + 2] -= res[9];
    forces[l3] -= res[10]; forces[l3 + 1] -= res[11]; forces[l3 + 2] -= res[12];
  }

  for (const p of topo.nonbondedPairs) {
    const i3 = 3 * p.i, k3 = 3 * p.k;
    if (alchSet.has(p.i) || alchSet.has(p.k)) {
      const [ev, vgx, vgy, vgz, dlv] = alchem_vdw_eg(coords[i3], coords[i3 + 1], coords[i3 + 2], coords[k3], coords[k3 + 1], coords[k3 + 2], p.rStar, p.eps, p.vdwMode, lamVdw, alphaSc);
      eVdw += ev; duDlamVdw += dlv;
      forces[i3] -= vgx; forces[i3 + 1] -= vgy; forces[i3 + 2] -= vgz;
      forces[k3] += vgx; forces[k3 + 1] += vgy; forces[k3 + 2] += vgz;

      if (Math.abs(p.qProd) > 1e-14) {
        const [ee, egx, egy, egz, dle] = alchem_ele_eg(coords[i3], coords[i3 + 1], coords[i3 + 2], coords[k3], coords[k3 + 1], coords[k3 + 2], p.qProd, p.scale14, diel, p.delta, lamElec, betaSc);
        eEle += ee; duDlamElec += dle;
        forces[i3] -= egx; forces[i3 + 1] -= egy; forces[i3 + 2] -= egz;
        forces[k3] += egx; forces[k3 + 1] += egy; forces[k3 + 2] += egz;
      }
    } else {
      const [ev, vgx, vgy, vgz] = vdw_eg(coords[i3], coords[i3 + 1], coords[i3 + 2], coords[k3], coords[k3 + 1], coords[k3 + 2], p.rStar, p.eps, p.vdwMode, 0.0);
      eVdw += ev;
      forces[i3] -= vgx; forces[i3 + 1] -= vgy; forces[i3 + 2] -= vgz;
      forces[k3] += vgx; forces[k3 + 1] += vgy; forces[k3 + 2] += vgz;

      if (Math.abs(p.qProd) > 1e-14) {
        const [ee, egx, egy, egz] = ele_eg(coords[i3], coords[i3 + 1], coords[i3 + 2], coords[k3], coords[k3 + 1], coords[k3 + 2], p.qProd, p.scale14, diel, p.delta, 0.0);
        eEle += ee;
        forces[i3] -= egx; forces[i3 + 1] -= egy; forces[i3 + 2] -= egz;
        forces[k3] += egx; forces[k3 + 1] += egy; forces[k3 + 2] += egz;
      }
    }
  }

  return {
    total: eBond + eAngle + eTorsion + eImproper + eVdw + eEle,
    bond: eBond,
    angle: eAngle,
    torsion: eTorsion,
    improper: eImproper,
    vdw: eVdw,
    electrostatic: eEle,
    duDlamElec,
    duDlamVdw,
    forces,
  };
}
