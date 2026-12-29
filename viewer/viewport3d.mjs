// Zero-dependency 3D molecular bench viewport rendering ball-and-stick, licorice, van der Waals
// spheres, translucent receptor pocket residues & surface halos, live symbolic force-vector arrows,
// noncovalent contact dashes (hydrogen bonds, salt bridges, steric clashes), synchronized 2D/3D
// point-to-probe inspection, and interactive 3D steered atom dragging (`Shift+Drag` or Steer mode).

import {measureBondLength, measureDihedralDeg} from './codec.mjs';

// Monochrome + restrained bench CPK shading palette matching the `o`-series instrument aesthetic
// (high-contrast monochrome luminance hierarchy with subtle biophysical heteroatom distinction)
const ATOM_STYLE = {
  H:  {core: '#a1a1aa', spec: '#ffffff', rim: '#3f3f46', rBall: 0.24},
  C:  {core: '#52525b', spec: '#d4d4d8', rim: '#18181b', rBall: 0.38},
  N:  {core: '#93c5fd', spec: '#eff6ff', rim: '#1e3a8a', rBall: 0.37},
  O:  {core: '#fca5a5', spec: '#fef2f2', rim: '#7f1d1d', rBall: 0.36},
  F:  {core: '#bbf7d0', spec: '#f0fdf4', rim: '#14532d', rBall: 0.34},
  S:  {core: '#fde047', spec: '#fefce8', rim: '#713f12', rBall: 0.44},
  P:  {core: '#fdba74', spec: '#fff7ed', rim: '#7c2d12', rBall: 0.44},
  Cl: {core: '#86efac', spec: '#f0fdf4', rim: '#14532d', rBall: 0.42},
  Br: {core: '#fda4af', spec: '#fff1f2', rim: '#881337', rBall: 0.45},
  I:  {core: '#d8b4fe', spec: '#faf5ff', rim: '#581c87', rBall: 0.48},
  B:  {core: '#fbcfe8', spec: '#fdf2f8', rim: '#831843', rBall: 0.38},
  Si: {core: '#cbd5e1', spec: '#f8fafc', rim: '#334155', rBall: 0.44},
};

export class MolecularViewport3D {
  constructor(canvas, {
    onHover = null,
    onSelect = null,
    onSteerDrag = null,
    onSteerEnd = null,
  } = {}) {
    this.canvas = canvas;
    this.ctx = canvas.getContext('2d');
    this.onHover = onHover;
    this.onSelect = onSelect;
    this.onSteerDrag = onSteerDrag;
    this.onSteerEnd = onSteerEnd;

    this.topo = null;
    this.coords = null;
    this.evalData = null;
    this.pocket = null;      // {atoms, bonds, cx, cy, cz}
    this.pocketAttr = null;  // {contacts, perResidue, ...}

    this.repr = 'ball_stick'; // 'ball_stick' | 'licorice' | 'vdw'
    this.showForces = true;
    this.showContacts = true;
    this.showPocket = true;
    this.steerMode = false;

    // Camera orthonormal basis (right, up, forward) + target center + scale (px / A)
    this.rot = [
      1, 0, 0,
      0, 1, 0,
      0, 0, 1,
    ];
    this.#applyTrackball(0.32, -0.24);
    this.center = [0, 0, 0];
    this.zoom = 38.0; // pixels per Angstrom at z = 0
    this.fovDist = 28.0;

    this.hovered = null;
    this.selected = null;
    this.dragState = null;
    this.projectedAtoms = [];
    this.projectedBonds = [];

    this.#bindEvents();
  }

  setMolecule(topo, coords, evalData, {fit = true, pocket = null, pocketAttr = null} = {}) {
    this.topo = topo;
    this.coords = coords;
    this.evalData = evalData;
    if (pocket !== undefined) this.pocket = pocket;
    if (pocketAttr !== undefined) this.pocketAttr = pocketAttr;
    if (fit) this.fitCamera();
    this.draw();
  }

  updateFrame(coords, evalData, pocketAttr = undefined, pocket = undefined) {
    this.coords = coords;
    this.evalData = evalData;
    if (pocketAttr !== undefined) this.pocketAttr = pocketAttr;
    if (pocket !== undefined) this.pocket = pocket;
    this.draw();
  }

  setExternalHighlight(target, {lock = false} = {}) {
    if (lock) this.selected = target;
    else this.hovered = target;
    this.draw();
  }

  fitCamera() {
    if (!this.topo || !this.coords) return;
    const n = this.topo.nAtoms;
    let cx = 0, cy = 0, cz = 0;
    for (let i = 0; i < n; i++) {
      cx += this.coords[3 * i];
      cy += this.coords[3 * i + 1];
      cz += this.coords[3 * i + 2];
    }
    cx /= Math.max(1, n); cy /= Math.max(1, n); cz /= Math.max(1, n);
    this.center = [cx, cy, cz];

    let maxR = 2.4;
    for (let i = 0; i < n; i++) {
      const d = Math.hypot(this.coords[3 * i] - cx, this.coords[3 * i + 1] - cy, this.coords[3 * i + 2] - cz) + 1.2;
      if (d > maxR) maxR = d;
    }
    if (this.pocket && this.showPocket) {
      maxR = Math.max(maxR, 7.2);
    }
    const rect = this.canvas.parentElement?.getBoundingClientRect() || {width: 540, height: 320};
    const minSide = Math.max(160, Math.min(rect.width, rect.height));
    this.zoom = (minSide * 0.42) / maxR;
  }

  #applyTrackball(yaw, pitch) {
    // Premultiply view rotation by screen-space yaw (around Y) and pitch (around X)
    const cy = Math.cos(yaw), sy = Math.sin(yaw);
    const cp = Math.cos(pitch), sp = Math.sin(pitch);
    // R_delta = R_x(pitch) * R_y(yaw)
    const d00 = cy,      d01 = 0,   d02 = sy;
    const d10 = sp * sy, d11 = cp,  d12 = -sp * cy;
    const d20 = -cp * sy,d21 = sp,  d22 = cp * cy;
    const r = this.rot;
    const out = [
      d00 * r[0] + d01 * r[3] + d02 * r[6], d00 * r[1] + d01 * r[4] + d02 * r[7], d00 * r[2] + d01 * r[5] + d02 * r[8],
      d10 * r[0] + d11 * r[3] + d12 * r[6], d10 * r[1] + d11 * r[4] + d12 * r[7], d10 * r[2] + d11 * r[5] + d12 * r[8],
      d20 * r[0] + d21 * r[3] + d22 * r[6], d20 * r[1] + d21 * r[4] + d22 * r[7], d20 * r[2] + d21 * r[5] + d22 * r[8],
    ];
    // Re-orthonormalize rows to prevent drift
    const n0 = Math.hypot(out[0], out[1], out[2]) || 1;
    out[0] /= n0; out[1] /= n0; out[2] /= n0;
    const dot01 = out[0] * out[3] + out[1] * out[4] + out[2] * out[5];
    out[3] -= dot01 * out[0]; out[4] -= dot01 * out[1]; out[5] -= dot01 * out[2];
    const n1 = Math.hypot(out[3], out[4], out[5]) || 1;
    out[3] /= n1; out[4] /= n1; out[5] /= n1;
    out[6] = out[1] * out[5] - out[2] * out[4];
    out[7] = out[2] * out[3] - out[0] * out[5];
    out[8] = out[0] * out[4] - out[1] * out[3];
    this.rot = out;
  }

  #project(x, y, z, w, h, dpr) {
    const dx = x - this.center[0], dy = y - this.center[1], dz = z - this.center[2];
    const r = this.rot;
    const vx = r[0] * dx + r[1] * dy + r[2] * dz;
    const vy = r[3] * dx + r[4] * dy + r[5] * dz;
    const vz = r[6] * dx + r[7] * dy + r[8] * dz; // +vz is closer to viewer
    const persp = this.fovDist / Math.max(4.0, this.fovDist - vz);
    const scale = this.zoom * dpr * persp;
    return {
      sx: w * 0.5 + vx * scale,
      sy: h * 0.5 - vy * scale,
      vz,
      scale,
      persp,
    };
  }

  #unprojectDelta(dsxCss, dsyCss, vz) {
    // Convert CSS-pixel pointer displacement at view-depth vz back into 3D world Angstroms!
    const persp = this.fovDist / Math.max(4.0, this.fovDist - vz);
    const effZoom = this.zoom * persp;
    const dvx = dsxCss / effZoom;
    const dvy = -dsyCss / effZoom;
    const r = this.rot;
    // World delta = R^T * [dvx, dvy, 0]
    return [
      r[0] * dvx + r[3] * dvy,
      r[1] * dvx + r[4] * dvy,
      r[2] * dvx + r[5] * dvy,
    ];
  }

  #bindEvents() {
    this.canvas.addEventListener('pointerdown', e => {
      const rect = this.canvas.getBoundingClientRect();
      const dpr = window.devicePixelRatio || 1;
      const sx = (e.clientX - rect.left) * dpr;
      const sy = (e.clientY - rect.top) * dpr;
      const hit = this.#pickAt(sx, sy, dpr);

      this.canvas.setPointerCapture(e.pointerId);

      // Shift+Drag or Steer-Mode drag on an atom activates real-time 3D steered molecular mechanics!
      if ((e.shiftKey || this.steerMode) && hit?.kind === 'atom' && this.coords) {
        const i = hit.index;
        const proj = this.projectedAtoms[i];
        this.dragState = {
          mode: 'steer',
          atomIndex: i,
          lastX: e.clientX,
          lastY: e.clientY,
          vz: proj ? proj.vz : 0,
          targetXYZ: [this.coords[3 * i], this.coords[3 * i + 1], this.coords[3 * i + 2]],
          moved: false,
        };
        this.selected = hit;
        this.onSelect?.(this.selected, hit);
        this.draw();
        return;
      }

      this.dragState = {
        mode: e.button === 2 || e.altKey ? 'pan' : 'orbit',
        startX: e.clientX,
        startY: e.clientY,
        lastX: e.clientX,
        lastY: e.clientY,
        hit,
        moved: false,
      };
    });

    this.canvas.addEventListener('pointermove', e => {
      const rect = this.canvas.getBoundingClientRect();
      const dpr = window.devicePixelRatio || 1;
      const sx = (e.clientX - rect.left) * dpr;
      const sy = (e.clientY - rect.top) * dpr;

      if (!this.dragState) {
        const hit = this.#pickAt(sx, sy, dpr);
        this.canvas.style.cursor = hit
          ? ((e.shiftKey || this.steerMode) && hit.kind === 'atom' ? 'grab' : 'pointer')
          : 'crosshair';
        const changed = (hit?.kind !== this.hovered?.kind) || (hit?.index !== this.hovered?.index);
        if (changed) {
          this.hovered = hit;
          this.onHover?.(hit);
          this.draw();
        }
        return;
      }

      const dx = e.clientX - this.dragState.lastX;
      const dy = e.clientY - this.dragState.lastY;
      if (Math.hypot(e.clientX - (this.dragState.startX ?? e.clientX), e.clientY - (this.dragState.startY ?? e.clientY)) > 3) {
        this.dragState.moved = true;
      }
      this.dragState.lastX = e.clientX;
      this.dragState.lastY = e.clientY;

      if (this.dragState.mode === 'steer') {
        this.canvas.style.cursor = 'grabbing';
        const dWorld = this.#unprojectDelta(dx, dy, this.dragState.vz);
        this.dragState.targetXYZ[0] += dWorld[0];
        this.dragState.targetXYZ[1] += dWorld[1];
        this.dragState.targetXYZ[2] += dWorld[2];
        this.onSteerDrag?.(this.dragState.atomIndex, [...this.dragState.targetXYZ]);
        this.draw();
      } else if (this.dragState.mode === 'pan') {
        const dWorld = this.#unprojectDelta(-dx, -dy, 0);
        this.center[0] += dWorld[0];
        this.center[1] += dWorld[1];
        this.center[2] += dWorld[2];
        this.draw();
      } else {
        this.#applyTrackball(dx * 0.0085, dy * 0.0085);
        this.draw();
      }
    });

    const finishDrag = e => {
      if (!this.dragState) return;
      if (this.canvas.hasPointerCapture(e.pointerId)) this.canvas.releasePointerCapture(e.pointerId);
      const st = this.dragState;
      this.dragState = null;
      this.canvas.style.cursor = 'crosshair';
      if (st.mode === 'steer') {
        this.onSteerEnd?.(st.atomIndex, st.targetXYZ);
      } else if (!st.moved) {
        const hit = st.hit;
        if (hit) {
          const same = this.selected && this.selected.kind === hit.kind && this.selected.index === hit.index;
          this.selected = same ? null : hit;
          this.onSelect?.(this.selected, hit);
        } else {
          this.selected = null;
          this.onSelect?.(null, null);
        }
      }
      this.draw();
    };

    this.canvas.addEventListener('pointerup', finishDrag);
    this.canvas.addEventListener('pointercancel', finishDrag);
    this.canvas.addEventListener('contextmenu', e => e.preventDefault());
    this.canvas.addEventListener('pointerleave', () => {
      if (!this.dragState && this.hovered) {
        this.hovered = null;
        this.onHover?.(null);
        this.draw();
      }
    });

    this.canvas.addEventListener('wheel', e => {
      e.preventDefault();
      const factor = Math.exp(-e.deltaY * 0.0014);
      this.zoom = Math.max(8.0, Math.min(180.0, this.zoom * factor));
      this.draw();
    }, {passive: false});
  }

  #pickAt(sx, sy, dpr) {
    if (!this.topo || !this.projectedAtoms.length) return null;
    // Pick closest front-most atom within screen radius + 5 px
    let bestAtom = null;
    let bestVz = -Infinity;
    for (let i = 0; i < this.projectedAtoms.length; i++) {
      const p = this.projectedAtoms[i];
      if (!p) continue;
      const dist = Math.hypot(sx - p.sx, sy - p.sy);
      if (dist <= Math.max(10 * dpr, p.sr + 4 * dpr)) {
        if (p.vz > bestVz) {
          bestVz = p.vz;
          bestAtom = {kind: 'atom', index: i};
        }
      }
    }
    if (bestAtom) return bestAtom;

    // Otherwise check covalent bond segments
    let bestBond = null;
    let bestBondVz = -Infinity;
    for (const pb of this.projectedBonds) {
      const dist = pointSegmentDist(sx, sy, pb.x1, pb.y1, pb.x2, pb.y2);
      if (dist <= 7.5 * dpr && pb.vz > bestBondVz) {
        bestBondVz = pb.vz;
        bestBond = {kind: 'bond', index: pb.bi};
      }
    }
    return bestBond;
  }

  draw() {
    const rect = this.canvas.parentElement?.getBoundingClientRect();
    if (!rect) return;
    const dpr = window.devicePixelRatio || 1;
    const w = Math.max(20, Math.round(rect.width * dpr));
    const h = Math.max(20, Math.round(rect.height * dpr));
    if (this.canvas.width !== w || this.canvas.height !== h) {
      this.canvas.width = w;
      this.canvas.height = h;
    }

    const g = this.ctx;
    g.clearRect(0, 0, w, h);

    // Subtle bench calibration grid & axial crosshairs
    this.#drawBenchBackdrop(g, w, h, dpr);

    if (!this.topo || !this.coords) return;

    const n = this.topo.nAtoms;
    const active = this.hovered || this.selected;
    const highlightAtoms = new Set();
    const highlightBonds = new Set();

    if (active) {
      if (active.kind === 'atom') highlightAtoms.add(active.index);
      else if (active.kind === 'bond') {
        highlightBonds.add(active.index);
        const b = this.topo.bonds[active.index];
        if (b) { highlightAtoms.add(b.i); highlightAtoms.add(b.j); }
      } else if (active.kind === 'torsion') {
        const rb = this.topo.rotatableBonds[active.index];
        if (rb) {
          highlightBonds.add(rb.bondIndex);
          rb.quartet.forEach(a => highlightAtoms.add(a));
        }
      } else if (active.kind === 'ring') {
        const r = this.topo.rings[active.index];
        if (r) {
          const rs = new Set(r);
          r.forEach(a => highlightAtoms.add(a));
          this.topo.bonds.forEach((b, bi) => { if (rs.has(b.i) && rs.has(b.j)) highlightBonds.add(bi); });
        }
      }
    }

    // Build depth-sorted render primitives (pocket surface halos, pocket sticks, ligand bonds, ligand spheres, contacts, force vectors)
    const prims = [];

    // 1. Receptor Pocket Surface & Stick Representation (if active)
    if (this.pocket && this.showPocket && this.pocket.atoms?.length) {
      const pProj = this.pocket.atoms.map(pa => this.#project(pa.x, pa.y, pa.z, w, h, dpr));

      // Translucent van der Waals pocket cavity surface clouds
      this.pocket.atoms.forEach((pa, idx) => {
        if (pa.element === 'H') return;
        const pp = pProj[idx];
        prims.push({
          vz: pp.vz - 1.2,
          kind: 'pocket_surf',
          sx: pp.sx, sy: pp.sy,
          sr: pa.rvdw * pp.scale * 0.92,
          q: pa.q,
        });
      });

      // Pocket covalent sticks
      for (const pb of (this.pocket.bonds || [])) {
        const p1 = pProj[pb.i], p2 = pProj[pb.j];
        if (!p1 || !p2) continue;
        prims.push({
          vz: 0.5 * (p1.vz + p2.vz) - 0.1,
          kind: 'pocket_stick',
          x1: p1.sx, y1: p1.sy, x2: p2.sx, y2: p2.sy,
          lw: Math.max(1.1 * dpr, 0.085 * 0.5 * (p1.scale + p2.scale)),
          isFlex: this.pocket.atoms[pb.i].isSidechain || this.pocket.atoms[pb.j].isSidechain,
        });
      }

      // Residue C-alpha / polar heteroatom labels
      const labeledRes = new Set();
      this.pocket.atoms.forEach((pa, idx) => {
        if (pa.atomName === 'CA' && !labeledRes.has(pa.resKey)) {
          labeledRes.add(pa.resKey);
          const pp = pProj[idx];
          prims.push({
            vz: pp.vz + 0.1,
            kind: 'pocket_label',
            sx: pp.sx, sy: pp.sy,
            text: pa.resKey,
          });
        }
      });
    }

    // 2. Project Ligand Atoms
    this.projectedAtoms = new Array(n);
    for (let i = 0; i < n; i++) {
      const a = this.topo.atoms[i];
      const p = this.#project(this.coords[3 * i], this.coords[3 * i + 1], this.coords[3 * i + 2], w, h, dpr);
      const st = ATOM_STYLE[a.element] || ATOM_STYLE.C;
      const radA = this.repr === 'vdw'
        ? a.rvdw * 0.88
        : this.repr === 'licorice'
          ? (a.element === 'H' ? 0.15 : 0.19)
          : st.rBall;
      const sr = Math.max(3.2 * dpr, radA * p.scale);
      this.projectedAtoms[i] = {...p, sr, radA, style: st};

      prims.push({
        vz: p.vz,
        kind: 'atom',
        index: i,
        sx: p.sx,
        sy: p.sy,
        sr,
        style: st,
        element: a.element,
        strain: this.evalData?.atomStrain?.[i] ?? 0,
        highlighted: highlightAtoms.has(i),
      });

      // Symbolic SEL Force-Vector Arrows (`F = -grad_X E(X)`)
      if (this.showForces && this.evalData?.forces) {
        const fx = this.evalData.forces[3 * i];
        const fy = this.evalData.forces[3 * i + 1];
        const fz = this.evalData.forces[3 * i + 2];
        const fMag = Math.hypot(fx, fy, fz);
        if (fMag > 0.04) {
          // Logarithmic arrow length scaling in Angstroms so both 0.1 and 100 kcal/(mol*A) forces read cleanly
          const lenA = Math.min(1.65, 0.28 * Math.log1p(fMag * 2.4));
          const ux = fx / fMag, uy = fy / fMag, uz = fz / fMag;
          const tip = this.#project(
            this.coords[3 * i] + ux * lenA,
            this.coords[3 * i + 1] + uy * lenA,
            this.coords[3 * i + 2] + uz * lenA,
            w, h, dpr,
          );
          prims.push({
            vz: Math.max(p.vz, tip.vz) + 0.18,
            kind: 'force_arrow',
            x1: p.sx, y1: p.sy,
            x2: tip.sx, y2: tip.sy,
            fMag,
            highlighted: highlightAtoms.has(i),
          });
        }
      }
    }

    // 3. Project Ligand Covalent Bonds
    this.projectedBonds = [];
    if (this.repr !== 'vdw') {
      this.topo.bonds.forEach((b, bi) => {
        const p1 = this.projectedAtoms[b.i];
        const p2 = this.projectedAtoms[b.j];
        const vz = 0.5 * (p1.vz + p2.vz) - 0.04;
        this.projectedBonds.push({bi, x1: p1.sx, y1: p1.sy, x2: p2.sx, y2: p2.sy, vz});
        prims.push({
          vz,
          kind: 'bond',
          bi,
          b,
          p1,
          p2,
          highlighted: highlightBonds.has(bi),
        });
      });
    }

    // 4. Noncovalent Contact Dashes (intramolecular H-bonds/clashes + ligand-pocket H-bonds/salt bridges/clashes!)
    if (this.showContacts) {
      // Pocket contacts
      if (this.pocket && this.showPocket && this.pocketAttr?.contacts) {
        for (const c of this.pocketAttr.contacts) {
          const pLig = this.projectedAtoms[c.ligAtom];
          const pRec = this.#project(c.rx, c.ry, c.rz, w, h, dpr);
          if (!pLig || !pRec) continue;
          prims.push({
            vz: 0.5 * (pLig.vz + pRec.vz) + 0.12,
            kind: 'contact',
            contactKind: c.kind,
            x1: pLig.sx, y1: pLig.sy,
            x2: pRec.sx, y2: pRec.sy,
            label: `${c.dist.toFixed(2)}Å`,
          });
        }
      }
      // Intramolecular H-bonds & close steric clashes
      for (const pr of this.topo.nonbondedPairs) {
        if (pr.is14) continue;
        const ai = this.topo.atoms[pr.i], ak = this.topo.atoms[pr.k];
        if (!ai || !ak) continue;
        const d = measureBondLength(this.coords, pr.i, pr.k);
        const p1 = this.projectedAtoms[pr.i], p2 = this.projectedAtoms[pr.k];
        if (d < 0.72 * (ai.rvdw + ak.rvdw)) {
          prims.push({
            vz: 0.5 * (p1.vz + p2.vz) + 0.12,
            kind: 'contact',
            contactKind: 'clash',
            x1: p1.sx, y1: p1.sy, x2: p2.sx, y2: p2.sy,
            label: `${d.toFixed(2)}Å`,
          });
        } else if (d >= 1.65 && d <= 2.45) {
          const isHB = (ai.element === 'H' && ai.charge > 0.15 && (ak.element === 'O' || ak.element === 'N')) ||
                       (ak.element === 'H' && ak.charge > 0.15 && (ai.element === 'O' || ai.element === 'N'));
          if (isHB) {
            prims.push({
              vz: 0.5 * (p1.vz + p2.vz) + 0.12,
              kind: 'contact',
              contactKind: 'hbond',
              x1: p1.sx, y1: p1.sy, x2: p2.sx, y2: p2.sy,
              label: `${d.toFixed(2)}Å`,
            });
          }
        }
      }
    }

    // Back-to-front painter's sort
    prims.sort((a, b) => a.vz - b.vz);

    for (const pr of prims) {
      if (pr.kind === 'pocket_surf') {
        const grad = g.createRadialGradient(pr.sx, pr.sy, pr.sr * 0.1, pr.sx, pr.sy, pr.sr);
        const tint = pr.q > 0.25 ? 'rgba(147,197,253,0.065)' : pr.q < -0.25 ? 'rgba(252,165,165,0.065)' : 'rgba(228,228,231,0.045)';
        grad.addColorStop(0, tint);
        grad.addColorStop(1, 'rgba(0,0,0,0)');
        g.fillStyle = grad;
        g.beginPath();
        g.arc(pr.sx, pr.sy, pr.sr, 0, Math.PI * 2);
        g.fill();
      } else if (pr.kind === 'pocket_stick') {
        g.strokeStyle = pr.isFlex ? 'rgba(212,212,216,0.46)' : 'rgba(113,113,122,0.34)';
        g.lineWidth = pr.lw;
        g.lineCap = 'round';
        g.beginPath();
        g.moveTo(pr.x1, pr.y1);
        g.lineTo(pr.x2, pr.y2);
        g.stroke();
      } else if (pr.kind === 'pocket_label') {
        g.fillStyle = 'rgba(161,161,170,0.72)';
        g.font = `${9.5 * dpr}px ui-monospace, SFMono-Regular, Menlo, monospace`;
        g.textAlign = 'center';
        g.fillText(pr.text, pr.sx, pr.sy - 6 * dpr);
      } else if (pr.kind === 'bond') {
        this.#drawBond3D(g, pr, dpr);
      } else if (pr.kind === 'atom') {
        this.#drawAtomSphere3D(g, pr, dpr);
      } else if (pr.kind === 'contact') {
        this.#drawContactDash(g, pr, dpr);
      } else if (pr.kind === 'force_arrow') {
        this.#drawForceArrow(g, pr, dpr);
      }
    }

    // Active Dihedral Arc Overlay if a rotatable torsion is hovered or selected!
    if (active?.kind === 'torsion') {
      const rb = this.topo.rotatableBonds[active.index];
      if (rb) {
        const [a, j, k, d] = rb.quartet;
        const pj = this.projectedAtoms[j], pk = this.projectedAtoms[k];
        if (pj && pk) {
          const mx = 0.5 * (pj.sx + pk.sx), my = 0.5 * (pj.sy + pk.sy);
          const phi = measureDihedralDeg(this.coords, a, j, k, d);
          g.save();
          g.strokeStyle = '#ffffff';
          g.lineWidth = 1.4 * dpr;
          g.setLineDash([3 * dpr, 2.5 * dpr]);
          g.beginPath();
          g.arc(mx, my, 18 * dpr, 0, Math.PI * 2);
          g.stroke();
          g.setLineDash([]);
          g.fillStyle = '#ffffff';
          g.font = `700 ${10.5 * dpr}px ui-monospace, SFMono-Regular, Menlo, monospace`;
          g.textAlign = 'center';
          g.fillText(`φ = ${phi.toFixed(1)}°`, mx, my - 22 * dpr);
          g.restore();
        }
      }
    }

    // Steered drag spring vector overlay
    if (this.dragState?.mode === 'steer') {
      const idx = this.dragState.atomIndex;
      const pa = this.projectedAtoms[idx];
      const pt = this.#project(this.dragState.targetXYZ[0], this.dragState.targetXYZ[1], this.dragState.targetXYZ[2], w, h, dpr);
      if (pa && pt) {
        g.save();
        g.strokeStyle = '#ffffff';
        g.lineWidth = 1.6 * dpr;
        g.setLineDash([4 * dpr, 3 * dpr]);
        g.beginPath();
        g.moveTo(pa.sx, pa.sy);
        g.lineTo(pt.sx, pt.sy);
        g.stroke();
        g.setLineDash([]);
        g.beginPath();
        g.arc(pt.sx, pt.sy, 4.5 * dpr, 0, Math.PI * 2);
        g.stroke();
        g.restore();
      }
    }

    // Bottom-left 3D coordinate triad + scale bar (1.0 Å)
    this.#drawAxesAndScaleBar(g, w, h, dpr);
  }

  #drawBenchBackdrop(g, w, h, dpr) {
    g.save();
    g.strokeStyle = 'rgba(255,255,255,0.032)';
    g.lineWidth = 1;
    const step = Math.round(44 * dpr);
    g.beginPath();
    for (let x = (w * 0.5) % step; x < w; x += step) {
      g.moveTo(x, 0); g.lineTo(x, h);
    }
    for (let y = (h * 0.5) % step; y < h; y += step) {
      g.moveTo(0, y); g.lineTo(w, y);
    }
    g.stroke();
    g.restore();
  }

  #drawBond3D(g, pr, dpr) {
    const {b, p1, p2, highlighted} = pr;
    const dx = p2.sx - p1.sx, dy = p2.sy - p1.sy;
    const len = Math.hypot(dx, dy) || 1;
    const nx = -dy / len, ny = dx / len;
    const mx = 0.5 * (p1.sx + p2.sx), my = 0.5 * (p1.sy + p2.sy);
    const avgScale = 0.5 * (p1.scale + p2.scale);
    const baseW = Math.max(1.8 * dpr, (this.repr === 'licorice' ? 0.19 : 0.125) * avgScale);

    g.save();
    g.lineCap = 'round';
    if (highlighted) {
      g.shadowColor = '#ffffff';
      g.shadowBlur = 9 * dpr;
    }

    const drawSplitCylinder = (ox, oy, width, dashed = false) => {
      g.lineWidth = width;
      if (dashed) g.setLineDash([4 * dpr, 3 * dpr]);
      else g.setLineDash([]);
      g.strokeStyle = highlighted ? '#ffffff' : p1.style.core;
      g.beginPath();
      g.moveTo(p1.sx + ox, p1.sy + oy);
      g.lineTo(mx + ox, my + oy);
      g.stroke();

      g.strokeStyle = highlighted ? '#ffffff' : p2.style.core;
      g.beginPath();
      g.moveTo(mx + ox, my + oy);
      g.lineTo(p2.sx + ox, p2.sy + oy);
      g.stroke();

      // Specular cylinder highlight along center ridge
      g.strokeStyle = 'rgba(255,255,255,0.28)';
      g.lineWidth = Math.max(0.8 * dpr, width * 0.26);
      g.beginPath();
      g.moveTo(p1.sx + ox - nx * width * 0.18, p1.sy + oy - ny * width * 0.18);
      g.lineTo(p2.sx + ox - nx * width * 0.18, p2.sy + oy - ny * width * 0.18);
      g.stroke();
    };

    if (b.order === 2 && !b.aromatic) {
      const sep = baseW * 0.85;
      drawSplitCylinder(nx * sep, ny * sep, baseW * 0.68);
      drawSplitCylinder(-nx * sep, -ny * sep, baseW * 0.68);
    } else if (b.aromatic) {
      const sep = baseW * 0.82;
      drawSplitCylinder(nx * sep * 0.45, ny * sep * 0.45, baseW * 0.78);
      drawSplitCylinder(-nx * sep * 0.9, -ny * sep * 0.9, baseW * 0.56, true);
    } else if (b.order === 3) {
      const sep = baseW * 1.05;
      drawSplitCylinder(0, 0, baseW * 0.58);
      drawSplitCylinder(nx * sep, ny * sep, baseW * 0.52);
      drawSplitCylinder(-nx * sep, -ny * sep, baseW * 0.52);
    } else {
      drawSplitCylinder(0, 0, baseW);
    }
    g.restore();
  }

  #drawAtomSphere3D(g, pr, dpr) {
    const {sx, sy, sr, style, strain, highlighted, index, element} = pr;
    g.save();

    // High-strain halo ring when local strain > 1.2 kcal/mol
    if (strain > 1.2 || highlighted) {
      g.beginPath();
      g.arc(sx, sy, sr + (highlighted ? 4.2 : 2.8) * dpr, 0, Math.PI * 2);
      g.strokeStyle = highlighted ? '#ffffff' : `rgba(255,255,255,${Math.min(0.65, strain / 7.0).toFixed(2)})`;
      g.lineWidth = (highlighted ? 1.8 : 1.1) * dpr;
      g.stroke();
    }

    // 3D Phong-like radial sphere shading (top-left key light)
    const lx = sx - sr * 0.34, ly = sy - sr * 0.36;
    const grad = g.createRadialGradient(lx, ly, sr * 0.08, sx, sy, sr);
    grad.addColorStop(0.0, style.spec);
    grad.addColorStop(0.45, style.core);
    grad.addColorStop(1.0, style.rim);

    g.fillStyle = grad;
    g.beginPath();
    g.arc(sx, sy, sr, 0, Math.PI * 2);
    g.fill();

    g.strokeStyle = highlighted ? '#ffffff' : 'rgba(0,0,0,0.65)';
    g.lineWidth = (highlighted ? 1.5 : 0.8) * dpr;
    g.stroke();

    if (highlighted) {
      g.fillStyle = '#ffffff';
      g.font = `700 ${10 * dpr}px ui-monospace, SFMono-Regular, Menlo, monospace`;
      g.textAlign = 'center';
      g.fillText(`${element}${index + 1}`, sx, sy - sr - 6 * dpr);
    }
    g.restore();
  }

  #drawContactDash(g, pr, dpr) {
    g.save();
    const isClash = pr.contactKind === 'clash';
    const isSalt = pr.contactKind === 'salt_bridge';
    g.strokeStyle = isClash ? '#fca5a5' : isSalt ? '#ffffff' : '#93c5fd';
    g.lineWidth = (isSalt ? 1.9 : 1.4) * dpr;
    g.setLineDash(isClash ? [2.2 * dpr, 2.2 * dpr] : [4.5 * dpr, 3.5 * dpr]);
    g.beginPath();
    g.moveTo(pr.x1, pr.y1);
    g.lineTo(pr.x2, pr.y2);
    g.stroke();
    g.setLineDash([]);
    const mx = 0.5 * (pr.x1 + pr.x2), my = 0.5 * (pr.y1 + pr.y2);
    g.fillStyle = 'rgba(8,8,10,0.82)';
    g.fillRect(mx - 16 * dpr, my - 6.5 * dpr, 32 * dpr, 12 * dpr);
    g.fillStyle = isClash ? '#fca5a5' : '#e4e4e7';
    g.font = `${8.8 * dpr}px ui-monospace, SFMono-Regular, Menlo, monospace`;
    g.textAlign = 'center';
    g.textBaseline = 'middle';
    g.fillText(pr.label, mx, my);
    g.restore();
  }

  #drawForceArrow(g, pr, dpr) {
    const dx = pr.x2 - pr.x1, dy = pr.y2 - pr.y1;
    const len = Math.hypot(dx, dy);
    if (len < 3 * dpr) return;
    const ang = Math.atan2(dy, dx);
    const head = Math.min(6.5 * dpr, len * 0.42);
    g.save();
    g.strokeStyle = pr.highlighted ? '#ffffff' : 'rgba(244,244,245,0.82)';
    g.fillStyle = pr.highlighted ? '#ffffff' : 'rgba(244,244,245,0.86)';
    g.lineWidth = (pr.highlighted ? 2.0 : 1.35) * dpr;
    if (pr.highlighted) {
      g.shadowColor = '#ffffff';
      g.shadowBlur = 7 * dpr;
    }
    g.beginPath();
    g.moveTo(pr.x1, pr.y1);
    g.lineTo(pr.x2, pr.y2);
    g.stroke();

    g.beginPath();
    g.moveTo(pr.x2, pr.y2);
    g.lineTo(pr.x2 - head * Math.cos(ang - 0.45), pr.y2 - head * Math.sin(ang - 0.45));
    g.lineTo(pr.x2 - head * Math.cos(ang + 0.45), pr.y2 - head * Math.sin(ang + 0.45));
    g.closePath();
    g.fill();
    g.restore();
  }

  #drawAxesAndScaleBar(g, w, h, dpr) {
    const ox = 28 * dpr, oy = h - 26 * dpr, L = 18 * dpr;
    const r = this.rot;
    const axes = [
      {lbl: 'X', vx: r[0], vy: r[3], col: '#e4e4e7'},
      {lbl: 'Y', vx: r[1], vy: r[4], col: '#a1a1aa'},
      {lbl: 'Z', vx: r[2], vy: r[5], col: '#71717a'},
    ];
    g.save();
    g.font = `${9 * dpr}px ui-monospace, SFMono-Regular, Menlo, monospace`;
    for (const ax of axes) {
      const ex = ox + ax.vx * L, ey = oy - ax.vy * L;
      g.strokeStyle = ax.col;
      g.lineWidth = 1.25 * dpr;
      g.beginPath(); g.moveTo(ox, oy); g.lineTo(ex, ey); g.stroke();
      g.fillStyle = ax.col;
      g.fillText(ax.lbl, ex + 2 * dpr, ey + 3 * dpr);
    }

    // Calibrated 1.0 Angstrom scale bar
    const barPx = this.zoom * dpr;
    const bx = 66 * dpr, by = h - 18 * dpr;
    g.strokeStyle = '#a1a1aa';
    g.lineWidth = 1.25 * dpr;
    g.beginPath();
    g.moveTo(bx, by - 3 * dpr); g.lineTo(bx, by + 3 * dpr);
    g.moveTo(bx, by); g.lineTo(bx + barPx, by);
    g.moveTo(bx + barPx, by - 3 * dpr); g.lineTo(bx + barPx, by + 3 * dpr);
    g.stroke();
    g.fillStyle = '#a1a1aa';
    g.textAlign = 'center';
    g.fillText('1.0 Å', bx + barPx * 0.5, by - 5 * dpr);
    g.restore();
  }
}

function pointSegmentDist(px, py, x1, y1, x2, y2) {
  const dx = x2 - x1, dy = y2 - y1;
  const l2 = dx * dx + dy * dy;
  if (l2 < 1e-9) return Math.hypot(px - x1, py - y1);
  const t = Math.max(0, Math.min(1, ((px - x1) * dx + (py - y1) * dy) / l2));
  return Math.hypot(px - (x1 + t * dx), py - (y1 + t * dy));
}
