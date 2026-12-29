// Off-thread Web Worker running float64 L-BFGS minimization, 4,096-trial WebGPU / CPU conformer
// ensembles, 1D torsion profile scans, Velocity-Verlet / BAOAB Langevin dynamics chunks,
// real-time 3D steered atom dragging, and 0.25 A trilinear receptor pocket docking so the main
// UI thread never blocks (< 16 ms frame render budget).

import {UFF_TYPES, parsePocketPDB, parseStructure} from './codec.mjs';
import {
  attachPocketVdwCache,
  buildPocketGrid,
  createDynamicsState,
  evaluateEnergyForces,
  evaluatePocketPose,
  minimizeGeometry,
  relaxPoseInPocket,
  scanTorsion1D,
  stepDynamics,
} from './molecule.mjs';
import {runConformerEnsemble} from './gpu_ensemble.mjs';

let activeTopo = null;
let activePocketGrid = null;
let activeUnboundMinE = null;
let dynState = null;

function ensureTyped(deckText, pocketPdbText, flexibleResidues = []) {
  const topo = parseStructure(deckText);
  attachPocketVdwCache(topo, UFF_TYPES);
  let pocketGrid = null;
  if (pocketPdbText && pocketPdbText.trim()) {
    const pocket = parsePocketPDB(pocketPdbText);
    pocketGrid = buildPocketGrid(pocket, {
      spacing: 0.25,
      flexibleResidues,
    });
    // Center initial ligand inside pocket cavity if its centroid is far from pocket centroid
    let lx = 0, ly = 0, lz = 0;
    for (let i = 0; i < topo.nAtoms; i++) {
      lx += topo.coords[3 * i]; ly += topo.coords[3 * i + 1]; lz += topo.coords[3 * i + 2];
    }
    lx /= topo.nAtoms; ly /= topo.nAtoms; lz /= topo.nAtoms;
    const distToPocket = Math.hypot(lx - pocketGrid.cx, ly - pocketGrid.cy, lz - pocketGrid.cz);
    if (distToPocket > 4.0) {
      const dx = pocketGrid.cx - lx, dy = pocketGrid.cy - ly, dz = pocketGrid.cz - lz;
      for (let i = 0; i < topo.nAtoms; i++) {
        topo.coords[3 * i] += dx;
        topo.coords[3 * i + 1] += dy;
        topo.coords[3 * i + 2] += dz;
      }
    }
  }
  activeTopo = topo;
  activePocketGrid = pocketGrid;
  activeUnboundMinE = null;
  dynState = null;
  return {topo, pocketGrid};
}

function serializePocketSummary(pg) {
  if (!pg) return null;
  return {
    nx: pg.nx, ny: pg.ny, nz: pg.nz,
    ox: pg.ox, oy: pg.oy, oz: pg.oz,
    cx: pg.cx, cy: pg.cy, cz: pg.cz,
    spacing: pg.spacing,
    atoms: pg.allAtoms,
    bonds: pg.pocketBonds,
    flexCount: pg.flexAtoms.length,
  };
}

self.onmessage = async e => {
  const msg = e.data;
  const {id, cmd} = msg;
  try {
    if (cmd === 'load') {
      const {topo, pocketGrid} = ensureTyped(msg.deck, msg.pocketPdb, msg.flexibleResidues || []);
      const ev = evaluateEnergyForces(topo, topo.coords, {
        solvation: msg.solvation,
        pocketGrid,
      });
      let pocketAttr = null;
      if (pocketGrid) {
        const unbound = minimizeGeometry(topo, topo.coords, {maxSteps: 160, gradTol: 2e-3});
        activeUnboundMinE = unbound.energy;
        pocketAttr = evaluatePocketPose(topo, topo.coords, pocketGrid, activeUnboundMinE);
      }
      self.postMessage({
        id, ok: true, cmd,
        topo,
        coords: topo.coords,
        eval: ev,
        pocket: serializePocketSummary(pocketGrid),
        pocketAttr,
      });
      return;
    }

    if (!activeTopo && msg.deck) {
      ensureTyped(msg.deck, msg.pocketPdb, msg.flexibleResidues || []);
    }
    if (!activeTopo) {
      throw new Error('No active molecule loaded in worker');
    }

    if (cmd === 'eval') {
      const coords = msg.coords ? new Float64Array(msg.coords) : activeTopo.coords;
      const ev = evaluateEnergyForces(activeTopo, coords, {
        solvation: msg.solvation,
        pocketGrid: activePocketGrid,
      });
      const pocketAttr = activePocketGrid
        ? evaluatePocketPose(activeTopo, coords, activePocketGrid, activeUnboundMinE ?? ev.intramolecular)
        : null;
      self.postMessage({id, ok: true, cmd, coords, eval: ev, pocketAttr});
      return;
    }

    if (cmd === 'relax') {
      const startCoords = msg.coords ? new Float64Array(msg.coords) : activeTopo.coords;
      if (activePocketGrid) {
        const docked = relaxPoseInPocket(activeTopo, startCoords, activePocketGrid, {
          unboundMinEnergy: activeUnboundMinE,
          coRelaxSidechains: msg.coRelaxSidechains !== false,
          maxSteps: msg.maxSteps ?? 220,
        });
        activeUnboundMinE = docked.unboundMinEnergy;
        activeTopo.coords.set(docked.coords);
        const ev = evaluateEnergyForces(activeTopo, docked.coords, {
          solvation: msg.solvation,
          pocketGrid: activePocketGrid,
        });
        self.postMessage({
          id, ok: true, cmd,
          coords: docked.coords,
          trace: docked.trace,
          eval: ev,
          pocket: serializePocketSummary(activePocketGrid),
          pocketAttr: docked,
        });
      } else {
        const res = minimizeGeometry(activeTopo, startCoords, {
          solvation: msg.solvation,
          maxSteps: msg.maxSteps ?? 350,
          gradTol: msg.gradTol ?? 1e-3,
        });
        activeTopo.coords.set(res.coords);
        self.postMessage({
          id, ok: true, cmd,
          coords: res.coords,
          converged: res.converged,
          steps: res.steps,
          trace: res.trace,
          eval: res.breakdown,
          pocketAttr: null,
        });
      }
      return;
    }

    if (cmd === 'ensemble') {
      const startCoords = msg.coords ? new Float64Array(msg.coords) : activeTopo.coords;
      const ens = await runConformerEnsemble(activeTopo, startCoords, {
        nTrials: msg.nTrials ?? 4096,
        solvation: msg.solvation,
        pocketGrid: activePocketGrid,
        onProgress: prog => self.postMessage({id, progress: prog, cmd: 'ensemble_progress'}),
      });
      if (ens.conformers.length > 0) {
        activeTopo.coords.set(ens.conformers[0].coords);
      }
      const pocketAttr = (activePocketGrid && ens.conformers.length > 0)
        ? evaluatePocketPose(activeTopo, ens.conformers[0].coords, activePocketGrid, activeUnboundMinE ?? ens.globalMinEnergy)
        : null;
      self.postMessage({
        id, ok: true, cmd,
        ensemble: ens,
        pocketAttr,
      });
      return;
    }

    if (cmd === 'torsion_scan') {
      const startCoords = msg.coords ? new Float64Array(msg.coords) : activeTopo.coords;
      const rotIdx = msg.rotIndex ?? 0;
      const rot = activeTopo.rotatableBonds[rotIdx];
      if (!rot) {
        throw new Error('Molecule has no rotatable single bonds for 1D dihedral scan');
      }
      const scan = scanTorsion1D(activeTopo, startCoords, rot, msg.nPoints ?? 36, {
        solvation: msg.solvation,
      });
      self.postMessage({id, ok: true, cmd, scan, rotIndex: rotIdx});
      return;
    }

    if (cmd === 'steered_drag') {
      // Interactive 3D steered mechanics: pull target atom toward 3D cursor target via symbolic SEL bond_eg
      // while relaxing remaining coordinates for 18 L-BFGS steps (< 6 ms!)
      const startCoords = msg.coords ? new Float64Array(msg.coords) : activeTopo.coords;
      const {atomIndex, targetXYZ} = msg;
      const work = new Float64Array(startCoords);
      work[3 * atomIndex] = targetXYZ[0];
      work[3 * atomIndex + 1] = targetXYZ[1];
      work[3 * atomIndex + 2] = targetXYZ[2];
      const res = minimizeGeometry(activeTopo, work, {
        solvation: msg.solvation,
        pocketGrid: activePocketGrid,
        frozenAtoms: [atomIndex],
        maxSteps: 18,
        gradTol: 2e-2,
        allowClashRelief: true,
      });
      activeTopo.coords.set(res.coords);
      const cleanEv = evaluateEnergyForces(activeTopo, res.coords, {
        solvation: msg.solvation,
        pocketGrid: activePocketGrid,
      });
      const pocketAttr = activePocketGrid
        ? evaluatePocketPose(activeTopo, res.coords, activePocketGrid, activeUnboundMinE ?? cleanEv.intramolecular)
        : null;
      self.postMessage({
        id, ok: true, cmd,
        coords: res.coords,
        eval: cleanEv,
        pocketAttr,
      });
      return;
    }

    if (cmd === 'dynamics_init') {
      const startCoords = msg.coords ? new Float64Array(msg.coords) : activeTopo.coords;
      dynState = createDynamicsState(activeTopo, startCoords, {
        ensemble: msg.ensemble || 'NVT',
        temperatureK: msg.temperatureK ?? 300.0,
        dtFs: msg.dtFs ?? 0.5,
        gammaPs: msg.gammaPs ?? 1.5,
        solvation: msg.solvation,
        pocketGrid: activePocketGrid,
      });
      self.postMessage({
        id, ok: true, cmd,
        coords: dynState.coords,
        forces: dynState.forces,
        step: 0,
        timeFs: 0,
        ePot: dynState.ePot,
        eKin: dynState.eKin,
        eTot: dynState.eTot,
        tempK: dynState.instTempK,
        history: dynState.history,
      });
      return;
    }

    if (cmd === 'dynamics_chunk') {
      if (!dynState) {
        dynState = createDynamicsState(activeTopo, activeTopo.coords, {
          ensemble: msg.ensemble || 'NVT',
          temperatureK: msg.temperatureK ?? 300.0,
          dtFs: msg.dtFs ?? 0.5,
          solvation: msg.solvation,
          pocketGrid: activePocketGrid,
        });
      }
      const snap = stepDynamics(dynState, msg.nSteps ?? 16);
      activeTopo.coords.set(snap.coords);
      self.postMessage({
        id, ok: true, cmd,
        ...snap,
        history: dynState.history,
      });
      return;
    }

    if (cmd === 'pocket_dock') {
      if (!activePocketGrid) throw new Error('No receptor pocket PDB loaded');
      const startCoords = msg.coords ? new Float64Array(msg.coords) : activeTopo.coords;
      const docked = relaxPoseInPocket(activeTopo, startCoords, activePocketGrid, {
        unboundMinEnergy: activeUnboundMinE,
        coRelaxSidechains: msg.coRelaxSidechains !== false,
        maxSteps: 220,
      });
      activeUnboundMinE = docked.unboundMinEnergy;
      activeTopo.coords.set(docked.coords);
      const ev = evaluateEnergyForces(activeTopo, docked.coords, {
        solvation: msg.solvation,
        pocketGrid: activePocketGrid,
      });
      self.postMessage({
        id, ok: true, cmd,
        coords: docked.coords,
        trace: docked.trace,
        eval: ev,
        pocket: serializePocketSummary(activePocketGrid),
        pocketAttr: docked,
      });
      return;
    }

    throw new Error(`Unknown worker command "${cmd}"`);
  } catch (err) {
    self.postMessage({
      id,
      ok: false,
      cmd,
      error: {
        name: err.name || 'Error',
        message: err.message || String(err),
        atomIndex: err.atomIndex ?? null,
        element: err.element ?? null,
        rule: err.rule ?? null,
      },
    });
  }
};
