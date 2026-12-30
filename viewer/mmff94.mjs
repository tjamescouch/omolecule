// Standalone in-browser MMFF94 perception: ring perception, MMFF94 aromaticity model,
// heavy-atom and hydrogen atom typing, and MMFF94 formal-charge assignment, computed
// from a raw Kekule chemical graph with no pre-typed parameters and no parameter tables.
//
// ---------------------------------------------------------------------------------
// Provenance and licensing
// ---------------------------------------------------------------------------------
// The *rules* implemented here are the MMFF94 atom-typing and aromaticity rules of
//   T. A. Halgren, "Merck Molecular Force Field. I-V", J. Comput. Chem. 1996, 17, 490-641.
//
// This file is an independent JavaScript implementation whose control flow follows the
// reference open-source implementation in RDKit
// (`Code/GraphMol/ForceFieldHelpers/MMFF/AtomTyper.cpp`, `Code/GraphMol/Aromaticity.cpp`,
// `Code/GraphMol/ConjugHybrid.cpp`), used under the RDKit BSD 3-Clause licence:
//
//   Copyright (C) 2013 Paolo Tosco
//   Copyright (C) 2004-2006 Rational Discovery LLC
//   Copyright (c) 2006-2015, Rational Discovery LLC, Greg Landrum, and Julie Penzotti
//   and others. All rights reserved.
//
//   Redistribution and use in source and binary forms, with or without modification,
//   are permitted provided that the following conditions are met: redistributions of
//   source code must retain the above copyright notice, this list of conditions and the
//   following disclaimer; redistributions in binary form must reproduce the above
//   copyright notice, this list of conditions and the following disclaimer in the
//   documentation and/or other materials provided with the distribution; neither the
//   name of the copyright holder nor the names of its contributors may be used to
//   endorse or promote products derived from this software without specific prior
//   written permission.  THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND
//   CONTRIBUTORS "AS IS" AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT
//   LIMITED TO, THE IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR
//   PURPOSE ARE DISCLAIMED.  IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE
//   LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL
//   DAMAGES HOWEVER CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT
//   LIABILITY, OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF
//   THE USE OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
//
// No Merck MMFF94 `*.PAR` numeric parameter table is reproduced in this repository:
// typing and formal-charge assignment are purely algorithmic.  See `README.md`.

import {MoleculeRefusalError} from './codec.mjs';

// MMFF94 atom types that are aromatic (MMFF-I Table III `arom` column).
export const MMFF94_AROMATIC_TYPES = new Set([37, 38, 39, 44, 58, 59, 63, 64, 65, 66, 69, 76, 78, 79, 80, 81, 82]);

// MMFF94 symbolic names, keyed by numeric atom type, for refusal diagnostics and UI labels.
export const MMFF94_TYPE_SYMBOLS = {
  1: 'CR', 2: 'C=C', 3: 'C=O', 4: 'CSP', 5: 'HC', 6: 'OR', 7: 'O=C', 8: 'NR', 9: 'N=C', 10: 'NC=O',
  11: 'F', 12: 'CL', 13: 'BR', 14: 'I', 15: 'S', 16: 'S=C', 17: 'S=O', 18: '=SO2', 19: 'SI', 20: 'CR4R',
  21: 'HO', 22: 'CR3R', 23: 'HNR', 24: 'HOCO', 25: 'PO4', 26: 'P', 27: 'HN=C', 28: 'HNCO', 29: 'HOCC',
  30: 'CR4E', 31: 'HOH', 32: 'O2CM', 33: 'HOS', 34: 'NR+', 35: 'OM', 36: 'H3N+', 37: 'CB', 38: 'NPYD',
  39: 'NPYL', 40: 'NC=C', 41: 'CO2M', 42: 'NSP', 43: 'NSO2', 44: 'STHI', 45: 'NO2', 46: 'N=O', 47: 'NAZT',
  48: 'NSO', 49: 'O+', 50: 'HO+', 51: 'O=+', 52: 'HO=+', 53: '=N=', 54: 'N+=C', 55: 'NCN+', 56: 'NGD+',
  57: 'CGD+', 58: 'NPD+', 59: 'OFUR', 60: 'C%-', 61: 'NR%', 62: 'NM', 63: 'C5A', 64: 'C5B', 65: 'N5A',
  66: 'N5B', 67: 'N2OX', 68: 'N3OX', 69: 'NPOX', 70: 'OH2', 71: 'HS', 72: 'SM', 73: 'SSOM', 74: '=S=O',
  75: '-P=C', 76: 'N5M', 77: 'CLO4', 78: 'C5', 79: 'N5', 80: 'CIM+', 81: 'NIM+', 82: 'N5AX', 87: 'FE+2',
  88: 'FE+3', 89: 'F-', 90: 'CL-', 91: 'BR-', 92: 'LI+', 93: 'NA+', 94: 'K+', 95: 'ZN+2', 96: 'CA+2',
  97: 'CU+1', 98: 'CU+2', 99: 'MG+2',
};

const ATOMIC_NUMBER = {
  H: 1, He: 2, Li: 3, Be: 4, B: 5, C: 6, N: 7, O: 8, F: 9, Ne: 10,
  Na: 11, Mg: 12, Al: 13, Si: 14, P: 15, S: 16, Cl: 17, Ar: 18,
  K: 19, Ca: 20, Fe: 26, Cu: 29, Zn: 30, Br: 35, I: 53,
};

// Outer-shell electron counts and default (lowest) valences, as used by the
// conjugation / hybridization / pi-electron-count rules.
const N_OUTER_ELECS = {1: 1, 2: 2, 3: 1, 4: 2, 5: 3, 6: 4, 7: 5, 8: 6, 9: 7, 10: 8,
  11: 1, 12: 2, 13: 3, 14: 4, 15: 5, 16: 6, 17: 7, 18: 8, 19: 1, 20: 2, 26: 2, 29: 1, 30: 2, 35: 7, 53: 7};
const DEFAULT_VALENCE = {1: 1, 2: 0, 3: 1, 4: 2, 5: 3, 6: 4, 7: 3, 8: 2, 9: 1, 10: 0,
  11: 1, 12: 2, 13: 3, 14: 4, 15: 3, 16: 2, 17: 1, 18: 0, 19: 1, 20: 2, 26: -1, 29: -1, 30: -1, 35: 1, 53: 1};

// Bond-order codes used internally (mirroring the reference implementation's enum).
const SINGLE = 1;
const DOUBLE = 2;
const TRIPLE = 3;
const AROMATIC = 12;

/**
 * Minimal molecular graph view with the accessors the MMFF94 rules need.
 * `atoms`: [{element, formalCharge}]; `bonds`: [{i, j, order}] with Kekule orders 1/2/3.
 */
class MMFFGraph {
  /** `tolerant` keeps elements outside the MMFF94 library instead of refusing them, so that
   *  aromaticity perception can serve the wider `UFF` element library; such atoms get atomic
   *  number 0 and can never be perceived aromatic. */
  constructor(atoms, bonds, {tolerant = false} = {}) {
    const n = atoms.length;
    this.n = n;
    this.atomicNum = new Int32Array(n);
    this.formalCharge = new Int32Array(n);
    this.isAromatic = new Uint8Array(n);
    this.nbrs = Array.from({length: n}, () => []);
    this.bondOrder = new Int32Array(bonds.length);
    this.bondIsAromatic = new Uint8Array(bonds.length);
    this.bonds = bonds;
    this.bondIndex = new Map();

    for (let i = 0; i < n; i++) {
      const el = atoms[i].element;
      const z = ATOMIC_NUMBER[el];
      if (!z && tolerant) {
        this.atomicNum[i] = 0;
        this.formalCharge[i] = atoms[i].formalCharge || 0;
        continue;
      }
      if (!z) {
        throw new MoleculeRefusalError(
          `Atom ${i} (${el}): element is outside the MMFF94 atom-type library`,
          {atomIndex: i, element: el, rule: 'mmff94_element_not_in_library'},
        );
      }
      this.atomicNum[i] = z;
      this.formalCharge[i] = atoms[i].formalCharge || 0;
    }
    bonds.forEach((b, bi) => {
      // A Kekule order always wins: MMFF94 perception counts pi electrons from the
      // Kekule structure, so an aromatic flag alone is only a fallback.
      let explicitOrder = b.kekuleOrder ?? null;
      if (explicitOrder === null && !b.aromatic) {
        explicitOrder = (b.order === 1.5 || b.order === undefined) ? null : b.order;
      }
      const order = explicitOrder === null
        ? (b.aromatic ? AROMATIC : 1)
        : Math.round(explicitOrder);
      this.bondOrder[bi] = order;
      this.nbrs[b.i].push({to: b.j, bi});
      this.nbrs[b.j].push({to: b.i, bi});
      this.bondIndex.set(b.i * n + b.j, bi);
      this.bondIndex.set(b.j * n + b.i, bi);
    });
    for (let i = 0; i < n; i++) this.nbrs[i].sort((a, b) => a.to - b.to);
  }

  bondBetween(i, j) {
    const bi = this.bondIndex.get(i * this.n + j);
    return bi === undefined ? -1 : bi;
  }

  orderBetween(i, j) {
    const bi = this.bondBetween(i, j);
    return bi < 0 ? 0 : this.bondOrder[bi];
  }

  /** Explicit connectivity; hydrogens are always explicit here, so degree == total degree. */
  degree(i) {
    return this.nbrs[i].length;
  }

  totalDegree(i) {
    return this.nbrs[i].length;
  }

  /** Sum of Kekule bond orders incident on `i` (aromatic bonds count 1.5 -> rounded up per ring). */
  valence(i) {
    let v = 0;
    for (const {bi} of this.nbrs[i]) {
      const o = this.bondOrder[bi];
      v += o === AROMATIC ? 1.5 : o;
    }
    return Math.round(v);
  }

  numHs(i) {
    let c = 0;
    for (const {to} of this.nbrs[i]) if (this.atomicNum[to] === 1) c++;
    return c;
  }
}

// Expected bond-order sum for a neutral or charged main-group atom, used to decide how
// many double bonds an aromatic-flagged atom must carry inside the aromatic system.
const KEKULE_TARGET_VALENCE = {
  5: (q) => 3 + q, 6: (q) => 4 - Math.abs(q), 7: (q) => 3 + q, 8: (q) => 2 + q,
  15: (q) => 3 + q, 16: (q) => 2 + q,
};

/**
 * Kekulizes a graph whose aromatic bonds arrived without an explicit integer order,
 * so that MMFF94 perception always has a Kekule structure to count pi electrons from.
 * Mutates `graph.bondOrder`.  Refuses by name when no Kekule structure exists.
 */
export function kekulizeAromaticBonds(graph, atoms) {
  const aromBondIdx = [];
  for (let bi = 0; bi < graph.bonds.length; bi++) if (graph.bondOrder[bi] === AROMATIC) aromBondIdx.push(bi);
  if (!aromBondIdx.length) return;

  const aromAtoms = new Set();
  for (const bi of aromBondIdx) { aromAtoms.add(graph.bonds[bi].i); aromAtoms.add(graph.bonds[bi].j); }

  // How many double bonds does each aromatic atom still need inside the aromatic system?
  const needsDouble = [];
  for (const u of [...aromAtoms].sort((a, b) => a - b)) {
    const target = KEKULE_TARGET_VALENCE[graph.atomicNum[u]];
    if (!target) continue;
    let extra = 0;
    for (const {bi} of graph.nbrs[u]) {
      if (graph.bondOrder[bi] !== AROMATIC) extra += graph.bondOrder[bi] - 1;
    }
    const need = target(graph.formalCharge[u]) - (graph.degree(u) + extra);
    if (need === 1) needsDouble.push(u);
    else if (need > 1) {
      throw new MoleculeRefusalError(
        `Atom ${u} (${atoms[u].element}): aromatic ring atom needs ${need} double bonds, `
        + 'which no Kekule structure can supply',
        {atomIndex: u, element: atoms[u].element, rule: 'mmff94_kekulization_failed'},
      );
    }
  }

  const matched = new Set();
  const chosen = new Set();
  const solve = (k) => {
    while (k < needsDouble.length && matched.has(needsDouble[k])) k++;
    if (k >= needsDouble.length) return true;
    const u = needsDouble[k];
    for (const {to: v, bi} of graph.nbrs[u]) {
      if (graph.bondOrder[bi] !== AROMATIC || matched.has(v) || !needsDouble.includes(v)) continue;
      matched.add(u); matched.add(v); chosen.add(bi);
      if (solve(k + 1)) return true;
      chosen.delete(bi); matched.delete(v); matched.delete(u);
    }
    return false;
  };
  if (!solve(0)) {
    const bad = needsDouble[0] ?? [...aromAtoms][0];
    throw new MoleculeRefusalError(
      `Atom ${bad} (${atoms[bad].element}): aromatic ring system admits no Kekule structure`,
      {atomIndex: bad, element: atoms[bad].element, rule: 'mmff94_kekulization_failed'},
    );
  }
  for (const bi of aromBondIdx) graph.bondOrder[bi] = chosen.has(bi) ? DOUBLE : SINGLE;
}

// ---------------------------------------------------------------------------------
// 1. Ring perception (symmetrized smallest set of smallest rings)
// ---------------------------------------------------------------------------------

/**
 * Returns the symmetrized SSSR as arrays of atom indices in ring-walk order
 * (consecutive entries, and the last with the first, are bonded).
 */
export function perceiveRings(graph) {
  const {n} = graph;
  const nBonds = graph.bonds.length;

  // Number of independent cycles per connected component (cyclomatic number).
  const comp = new Int32Array(n).fill(-1);
  let nComp = 0;
  for (let s = 0; s < n; s++) {
    if (comp[s] !== -1) continue;
    const stack = [s];
    comp[s] = nComp;
    while (stack.length) {
      const u = stack.pop();
      for (const {to} of graph.nbrs[u]) {
        if (comp[to] === -1) { comp[to] = nComp; stack.push(to); }
      }
    }
    nComp++;
  }
  const nSSSR = nBonds - n + nComp;
  if (nSSSR <= 0) return [];

  // Candidate rings: for every atom, the shortest cycle through it via each pair of
  // its ring bonds.  This enumerates every relevant small ring for ordinary molecules.
  const candidates = new Map();
  const addCandidate = (cycle) => {
    if (cycle.length < 3) return;
    const key = [...cycle].sort((a, b) => a - b).join(',');
    const prev = candidates.get(key);
    if (!prev || cycle.length < prev.length) candidates.set(key, cycle);
  };

  for (let bi = 0; bi < nBonds; bi++) {
    const {i: src, j: dst} = graph.bonds[bi];
    // Shortest path from src to dst that avoids bond `bi` closes a cycle through it.
    const prev = new Int32Array(n).fill(-1);
    const dist = new Int32Array(n).fill(-1);
    dist[src] = 0;
    const q = [src];
    for (let head = 0; head < q.length; head++) {
      const u = q[head];
      if (u === dst) break;
      for (const {to: v, bi: ebi} of graph.nbrs[u]) {
        if (ebi === bi) continue;
        if (dist[v] === -1) { dist[v] = dist[u] + 1; prev[v] = u; q.push(v); }
      }
    }
    if (dist[dst] < 2) continue;
    const cycle = [];
    for (let cur = dst; cur !== -1; cur = prev[cur]) cycle.push(cur);
    addCandidate(cycle);
  }

  // Also enumerate cycles closed through each atom's neighbour pairs, so that rings
  // whose every bond lies on a shorter cycle are still found (fused/bridged systems).
  for (let v = 0; v < n; v++) {
    const nb = graph.nbrs[v];
    for (let a = 0; a < nb.length; a++) {
      for (let b = a + 1; b < nb.length; b++) {
        const prev = new Int32Array(n).fill(-1);
        const dist = new Int32Array(n).fill(-1);
        dist[v] = 0;
        dist[nb[a].to] = 1; prev[nb[a].to] = v;
        const q = [nb[a].to];
        let found = false;
        for (let head = 0; head < q.length && !found; head++) {
          const u = q[head];
          for (const {to: w} of graph.nbrs[u]) {
            if (w === v) continue;
            if (w === nb[b].to) { prev[w] = u; found = true; break; }
            if (dist[w] === -1) { dist[w] = dist[u] + 1; prev[w] = u; q.push(w); }
          }
        }
        if (!found) continue;
        const cycle = [v];
        for (let cur = nb[b].to; cur !== v && cur !== -1; cur = prev[cur]) cycle.push(cur);
        addCandidate(cycle);
      }
    }
  }

  const ordered = [...candidates.values()].sort((x, y) => (x.length - y.length) || cmpRing(x, y));

  // Greedy SSSR: accept a ring when its bond set is not spanned by the already
  // accepted rings (GF(2) independence over the bond cycle space).
  const basis = [];
  const accepted = [];
  for (const ring of ordered) {
    const vec = ringBondVector(graph, ring, nBonds);
    let reduced = vec;
    for (const b of basis) {
      const pivot = b.pivot;
      if (reduced[pivot >> 5] & (1 << (pivot & 31))) {
        const next = reduced.slice();
        for (let w = 0; w < next.length; w++) next[w] ^= b.vec[w];
        reduced = next;
      }
    }
    let pivot = -1;
    for (let w = 0; w < reduced.length && pivot < 0; w++) {
      if (reduced[w]) pivot = (w << 5) + Math.log2(reduced[w] & -reduced[w]);
    }
    if (pivot < 0) continue; // dependent: not an SSSR member
    basis.push({vec: reduced, pivot});
    accepted.push(ring);
    if (accepted.length === nSSSR) break;
  }

  // Symmetrization: re-admit rings that are dependent on the chosen basis but have the
  // same size as an accepted ring and introduce no larger ring, so that symmetry-equivalent
  // rings of fused cages are all present (matching symmetrized-SSSR ring membership).
  const acceptedKeys = new Set(accepted.map(r => [...r].sort((a, b) => a - b).join(',')));
  const acceptedSizes = new Set(accepted.map(r => r.length));
  const extra = [];
  for (const ring of ordered) {
    const key = [...ring].sort((a, b) => a - b).join(',');
    if (acceptedKeys.has(key)) continue;
    if (!acceptedSizes.has(ring.length)) continue;
    // Only admit if every bond of this ring is already covered by accepted rings of the
    // same size: that is the hallmark of a symmetry-duplicate rather than a new ring.
    let covered = true;
    for (let k = 0; k < ring.length && covered; k++) {
      const u = ring[k];
      const v = ring[(k + 1) % ring.length];
      covered = accepted.some(r => r.length === ring.length && ringHasBond(r, u, v));
    }
    if (covered) { extra.push(ring); acceptedKeys.add(key); }
  }

  return [...accepted, ...extra];
}

function ringHasBond(ring, u, v) {
  for (let k = 0; k < ring.length; k++) {
    const a = ring[k];
    const b = ring[(k + 1) % ring.length];
    if ((a === u && b === v) || (a === v && b === u)) return true;
  }
  return false;
}

function cmpRing(x, y) {
  const a = [...x].sort((p, q) => p - q);
  const b = [...y].sort((p, q) => p - q);
  for (let k = 0; k < a.length; k++) if (a[k] !== b[k]) return a[k] - b[k];
  return 0;
}

function ringBondVector(graph, ring, nBonds) {
  const words = (nBonds + 31) >> 5;
  const vec = new Int32Array(words);
  for (let k = 0; k < ring.length; k++) {
    const bi = graph.bondBetween(ring[k], ring[(k + 1) % ring.length]);
    if (bi >= 0) vec[bi >> 5] ^= 1 << (bi & 31);
  }
  return vec;
}

// ---------------------------------------------------------------------------------
// 2. Conjugation and hybridization (inputs to the MMFF94 aromaticity model)
// ---------------------------------------------------------------------------------

function countAtomElec(graph, i) {
  const z = graph.atomicNum[i];
  const dv = DEFAULT_VALENCE[z] ?? -1;
  if (dv <= 1) return -1;
  let degree = graph.degree(i);
  if (degree > 3) return -1;
  let nlp = (N_OUTER_ELECS[z] ?? 0) - dv;
  nlp = Math.max(nlp - graph.formalCharge[i], 0);
  let res = (dv - degree) + nlp;
  if (res > 1) {
    const nUnsat = graph.valence(i) - graph.degree(i);
    if (nUnsat > 1) res = 1;
  }
  return res;
}

function isAtomConjugCand(graph, i) {
  const z = graph.atomicNum[i];
  const dv = DEFAULT_VALENCE[z] ?? -1;
  if (!graph.formalCharge[i] && dv >= 0 && graph.valence(i) > dv) return false;
  const nouter = N_OUTER_ELECS[z] ?? 0;
  return ((z <= 10) || (nouter !== 5 && nouter !== 6) || (nouter === 6 && graph.degree(i) < 2))
    && countAtomElec(graph, i) > 0;
}

/**
 * Marks conjugated bonds, then assigns the number of sigma bonds plus lone pairs and
 * derives whether each atom is sp2, exactly as the reference sanitization does.
 * `inputAromaticBonds` seeds conjugation from the perceived aromatic bonds of the
 * input graph, mirroring the fact that hybridization is assigned before MMFF
 * aromaticity is re-perceived on the Kekule structure.
 */
function assignHybridization(graph, inputAromaticBonds) {
  const nBonds = graph.bonds.length;
  const isConjugated = new Uint8Array(nBonds);
  for (let bi = 0; bi < nBonds; bi++) isConjugated[bi] = inputAromaticBonds[bi] ? 1 : 0;

  const isCandidate = new Uint8Array(graph.n);
  const numSubstituents = new Int32Array(graph.n);
  for (let i = 0; i < graph.n; i++) {
    isCandidate[i] = isAtomConjugCand(graph, i) ? 1 : 0;
    numSubstituents[i] = isCandidate[i] ? graph.degree(i) : 0;
  }
  for (let i = 0; i < graph.n; i++) {
    if (!isCandidate[i] || numSubstituents[i] < 2 || numSubstituents[i] > 3) continue;
    for (const {to: o1, bi: b1} of graph.nbrs[i]) {
      const contrib1 = graph.bondOrder[b1] === AROMATIC ? 1.5 : graph.bondOrder[b1];
      if (contrib1 < 1.5 || !isCandidate[o1]) continue;
      for (const {to: o2, bi: b2} of graph.nbrs[i]) {
        if (b1 === b2) continue;
        if (numSubstituents[o2] > 3) continue;
        if (isCandidate[o2]) { isConjugated[b1] = 1; isConjugated[b2] = 1; }
      }
    }
  }

  const isSp2 = new Uint8Array(graph.n);
  for (let i = 0; i < graph.n; i++) {
    const z = graph.atomicNum[i];
    let deg = graph.totalDegree(i);
    let norbs = deg;
    if (z > 1) {
      const nouter = N_OUTER_ELECS[z] ?? 0;
      const totalValence = graph.valence(i);
      const chg = graph.formalCharge[i];
      // Sigma bonds plus lone pairs.  Radical electrons are not modelled here: every
      // structure the codec admits is closed-shell, so the lone-pair count is simply
      // half the free electrons in both the sub-octet and the octet-or-above case.
      const numFree = nouter - (totalValence + chg);
      norbs = deg + Math.trunc(numFree / 2);
    }
    if (norbs === 3) {
      isSp2[i] = 1;
    } else if (norbs === 4) {
      let hasConj = false;
      for (const {bi} of graph.nbrs[i]) if (isConjugated[bi]) { hasConj = true; break; }
      isSp2[i] = (graph.totalDegree(i) > 3 || !hasConj) ? 0 : 1;
    }
  }
  return isSp2;
}

// ---------------------------------------------------------------------------------
// 3. MMFF94 aromaticity model
// ---------------------------------------------------------------------------------

/**
 * Perceives aromaticity under the MMFF94 model: iteratively counts pi electrons per
 * ring from the Kekule structure, applies the 4n+2 rule, and promotes ring bonds of
 * aromatic rings to aromatic.  Mutates `graph`.
 */
export function setMMFFAromaticity(graph, rings, isSp2) {
  const nRings = rings.length;
  if (!nRings) return new Uint8Array(0);
  const aromBit = new Uint8Array(graph.n);
  const aromRing = new Uint8Array(nRings);

  let aromRingsAllSet = false;
  let nAromSet = 0;
  let oldNAromSet = -1;

  while (!aromRingsAllSet && nAromSet > oldNAromSet) {
    for (let i = 0; i < nRings; i++) {
      const ring = rings[i];
      let piE = 0;
      let moveToNextRing = false;
      let isNOSinRing = false;
      let exoDoubleBond = false;

      for (let j = 0; !moveToNextRing && j < ring.length; j++) {
        const idx = ring[j];
        const z = graph.atomicNum[idx];
        if (z === 7 || z === 8 || (z === 16 && graph.degree(idx) === 2)) isNOSinRing = true;
        const nextInRing = (j === ring.length - 1) ? ring[0] : ring[j + 1];
        if (graph.orderBetween(idx, nextInRing) === DOUBLE) {
          piE += 2;
          continue;
        }
        if (z !== 6 && !(z === 7 && graph.valence(idx) === 4)) continue;
        for (const {to: nbr} of graph.nbrs[idx]) {
          if (ring.includes(nbr)) continue;
          const bo = graph.orderBetween(idx, nbr);
          if (bo === SINGLE) continue;
          const nbrInRing = rings.some(r => r.includes(nbr));
          if (nbrInRing && !aromBit[nbr]) { moveToNextRing = true; break; }
          if (bo === DOUBLE) {
            if (graph.isAromatic[nbr]) piE += 1;
            else exoDoubleBond = true;
          }
        }
      }
      if (moveToNextRing) continue;

      let canBeAromatic = true;
      for (let j = 0; j < ring.length; j++) {
        const idx = ring[j];
        aromBit[idx] = 1;
        const z = graph.atomicNum[idx];
        if ((z === 6 || z === 7) && !isSp2[idx]) canBeAromatic = false;
      }
      if (!canBeAromatic) continue;

      if (isNOSinRing && !exoDoubleBond && (ring.length % 2)) piE += 2;

      if (piE > 2 && !((piE - 2) % 4)) {
        aromRing[i] = 1;
        for (let j = 0; j < ring.length; j++) graph.isAromatic[ring[j]] = 1;
      }
    }

    oldNAromSet = nAromSet;
    nAromSet = 0;
    aromRingsAllSet = true;
    for (let i = 0; i < nRings; i++) {
      for (let j = 0; j < rings[i].length; j++) {
        if (aromBit[rings[i][j]]) nAromSet++;
        else aromRingsAllSet = false;
      }
    }
  }

  for (let i = 0; i < nRings; i++) {
    if (!aromRing[i]) continue;
    const ring = rings[i];
    for (let j = 0; j < ring.length; j++) {
      const nextInRing = (j === ring.length - 1) ? ring[0] : ring[j + 1];
      const bi = graph.bondBetween(ring[j], nextInRing);
      if (bi >= 0) { graph.bondOrder[bi] = AROMATIC; graph.bondIsAromatic[bi] = 1; }
    }
  }
  return aromRing;
}

// ---------------------------------------------------------------------------------
// 4. Ring-membership helpers used by the typing rules
// ---------------------------------------------------------------------------------

class RingMembership {
  constructor(graph, rings) {
    this.graph = graph;
    this.rings = rings;
    this.ringIsAromatic = rings.map(r => isRingAromatic(graph, r));
    // size -> atomIdx -> Set(ringIdx)
    this.bySize = new Map();
    this.inAromaticRingOfSize = new Map();
    rings.forEach((ring, ri) => {
      const size = ring.length;
      if (!this.bySize.has(size)) this.bySize.set(size, new Map());
      const m = this.bySize.get(size);
      for (const u of ring) {
        if (!m.has(u)) m.set(u, new Set());
        m.get(u).add(ri);
      }
      if (this.ringIsAromatic[ri]) {
        if (!this.inAromaticRingOfSize.has(size)) this.inAromaticRingOfSize.set(size, new Set());
        for (const u of ring) this.inAromaticRingOfSize.get(size).add(u);
      }
    });
    this.sizesByAtom = new Map();
    rings.forEach((ring) => {
      for (const u of ring) {
        if (!this.sizesByAtom.has(u)) this.sizesByAtom.set(u, new Set());
        this.sizesByAtom.get(u).add(ring.length);
      }
    });
  }

  isAtomInRingOfSize(idx, size) {
    const s = this.sizesByAtom.get(idx);
    return Boolean(s && s.has(size));
  }

  isAtomInRing(idx) {
    return this.sizesByAtom.has(idx);
  }

  numRings(idx) {
    let c = 0;
    for (const ring of this.rings) if (ring.includes(idx)) c++;
    return c;
  }

  isAtomInAromaticRingOfSize(idx, size) {
    const s = this.inAromaticRingOfSize.get(size);
    return Boolean(s && s.has(idx));
  }

  areAtomsInSameRingOfSize(size, ...idxs) {
    const m = this.bySize.get(size);
    if (!m) return false;
    let common = m.get(idxs[0]);
    if (!common) return false;
    common = new Set(common);
    for (let k = 1; k < idxs.length; k++) {
      const next = m.get(idxs[k]);
      if (!next) return false;
      for (const ri of [...common]) if (!next.has(ri)) common.delete(ri);
      if (!common.size) return false;
    }
    return common.size > 0;
  }

  areAtomsInSameAromaticRing(idx1, idx2) {
    for (const [, m] of this.bySize) {
      const a = m.get(idx1);
      const b = m.get(idx2);
      if (!a || !b) continue;
      for (const ri of a) if (b.has(ri) && this.ringIsAromatic[ri]) return true;
    }
    return false;
  }
}

function isRingAromatic(graph, ring) {
  // Consecutive pairs only, leaving out the ring-closing bond, as in the reference
  // implementation: a ring whose every other bond is aromatic has an aromatic closure too.
  for (let i = 0; i + 1 < ring.length; i++) {
    if (graph.orderBetween(ring[i], ring[i + 1]) !== AROMATIC) return false;
  }
  return true;
}

function isAtomNOxide(graph, idx) {
  if (graph.atomicNum[idx] !== 7 || graph.totalDegree(idx) < 3) return false;
  for (const {to} of graph.nbrs[idx]) {
    if (graph.atomicNum[to] === 8 && graph.totalDegree(to) === 1) return true;
  }
  return false;
}

// ---------------------------------------------------------------------------------
// 5. Heavy-atom typing
// ---------------------------------------------------------------------------------

function setMMFFHeavyAtomType(graph, rm, idx) {
  let atomType = 0;
  const z = graph.atomicNum[idx];
  const alphaHet = [];
  const betaHet = [];
  let alphaOrBetaInSameRing = false;
  let isAlphaOS = false;
  let isBetaOS = false;
  let isNSO2orNSO3orNCN = false;
  let nTermObondedToN = 0;

  const isHet5 = (a) => (graph.atomicNum[a] === 8) || (graph.atomicNum[a] === 16)
    || (graph.atomicNum[a] === 7 && graph.totalDegree(a) === 3 && !isAtomNOxide(graph, a));

  if (graph.isAromatic[idx]) {
    if (rm.isAtomInAromaticRingOfSize(idx, 5)) {
      if (z === 6 || z === 7) {
        for (const {to: nbr} of graph.nbrs[idx]) {
          if (!rm.isAtomInAromaticRingOfSize(nbr, 5)) continue;
          if (rm.areAtomsInSameRingOfSize(5, idx, nbr) && isHet5(nbr)) alphaHet.push(nbr);
          for (const {to: nbr2} of graph.nbrs[nbr]) {
            if (nbr2 === idx) continue;
            if (!rm.isAtomInAromaticRingOfSize(nbr2, 5)) continue;
            if (rm.areAtomsInSameRingOfSize(5, idx, nbr2) && isHet5(nbr2)) betaHet.push(nbr2);
          }
        }
        isAlphaOS = alphaHet.some(a => graph.atomicNum[a] === 8 || graph.atomicNum[a] === 16);
        isBetaOS = betaHet.some(a => graph.atomicNum[a] === 8 || graph.atomicNum[a] === 16);
        if (alphaHet.length && betaHet.length) {
          for (const a of alphaHet) {
            for (const b of betaHet) {
              if (rm.areAtomsInSameRingOfSize(5, a, b)) { alphaOrBetaInSameRing = true; break; }
            }
            if (alphaOrBetaInSameRing) break;
          }
        }
      }

      if (z === 6) {
        let done = false;
        if (!betaHet.length) {
          let nN = 0, nFormalCharge = 0, nInAromatic5Ring = 0, nInAromatic6Ring = 0;
          for (const {to: nbr} of graph.nbrs[idx]) {
            if (graph.atomicNum[nbr] === 7 && graph.totalDegree(nbr) === 3) {
              nN++;
              if (graph.formalCharge[nbr] > 0 && !isAtomNOxide(graph, nbr)) nFormalCharge++;
              if (rm.isAtomInAromaticRingOfSize(nbr, 5)) nInAromatic5Ring++;
              if (rm.isAtomInAromaticRingOfSize(nbr, 6)) nInAromatic6Ring++;
            }
          }
          if ((((nN === 2) && nInAromatic5Ring) || ((nN === 3) && (nInAromatic5Ring === 2)))
              && nFormalCharge && !nInAromatic6Ring) {
            atomType = 80; // CIM+
            done = true;
          }
        }
        if (!done && alphaHet.length === betaHet.length) {
          let surroundedByBenzeneC = true;
          let surroundedByArom = true;
          for (const {to: nbr} of graph.nbrs[idx]) {
            if (graph.atomicNum[nbr] !== 6 || !rm.isAtomInRingOfSize(nbr, 6)) surroundedByBenzeneC = false;
            if (rm.areAtomsInSameRingOfSize(5, idx, nbr) && !graph.isAromatic[nbr]) surroundedByArom = false;
          }
          if ((!alphaHet.length && !betaHet.length && !surroundedByBenzeneC && surroundedByArom)
              || (alphaHet.length && betaHet.length && (!alphaOrBetaInSameRing || (!isAlphaOS && !isBetaOS)))) {
            atomType = 78; // C5
            done = true;
          }
        }
        if (!done && alphaHet.length && (!betaHet.length || isAlphaOS)) { atomType = 63; done = true; }
        if (!done && betaHet.length && (!alphaHet.length || isBetaOS)) { atomType = 64; done = true; }
      } else if (z === 7) {
        if (isAtomNOxide(graph, idx)) atomType = 82;
        else if (!alphaHet.length && !betaHet.length) atomType = (graph.totalDegree(idx) === 3) ? 39 : 76;
        else if (graph.totalDegree(idx) === 3 && alphaHet.length !== betaHet.length) atomType = 81;
        else if (alphaHet.length && (!betaHet.length || isAlphaOS)) atomType = 65;
        else if (betaHet.length && (!alphaHet.length || isBetaOS)) atomType = 66;
        else if (alphaHet.length && betaHet.length) atomType = 79;
      } else if (z === 8) {
        atomType = 59; // OFUR
      } else if (z === 16) {
        atomType = 44; // STHI
      }
    }

    if (!atomType && rm.isAtomInAromaticRingOfSize(idx, 6)) {
      if (z === 6) atomType = 37;
      else if (z === 7) {
        if (isAtomNOxide(graph, idx)) atomType = 69;
        else if (graph.totalDegree(idx) === 3) atomType = 58;
        else atomType = 38;
      }
    }
  }

  if (atomType) return atomType;

  switch (z) {
    case 3: // Lithium
      if (graph.degree(idx) === 0) atomType = 92;
      break;

    case 6: { // Carbon
      const td = graph.totalDegree(idx);
      if (td === 4) {
        if (rm.isAtomInRingOfSize(idx, 3)) { atomType = 22; break; }
        if (rm.isAtomInRingOfSize(idx, 4)) { atomType = 20; break; }
        atomType = 1;
        break;
      }
      if (td === 3) {
        let nN2 = 0, nN3 = 0, nO = 0, nS = 0, doubleBondedElement = 0;
        for (const {to: nbr} of graph.nbrs[idx]) {
          if (graph.orderBetween(nbr, idx) === DOUBLE) doubleBondedElement = graph.atomicNum[nbr];
          if (graph.totalDegree(nbr) === 1) {
            if (graph.atomicNum[nbr] === 8) nO++;
            else if (graph.atomicNum[nbr] === 16) nS++;
          } else if (graph.atomicNum[nbr] === 7) {
            if (graph.totalDegree(nbr) === 3) nN3++;
            else if (graph.totalDegree(nbr) === 2 && graph.orderBetween(nbr, idx) === DOUBLE) nN2++;
          }
        }
        if (nN3 >= 2 && !nN2 && doubleBondedElement === 7) { atomType = 57; break; }
        if (nO === 2 || nS === 2) { atomType = 41; break; }
        if (rm.isAtomInRingOfSize(idx, 4) && doubleBondedElement === 6) { atomType = 30; break; }
        if (doubleBondedElement === 7 || doubleBondedElement === 8
            || doubleBondedElement === 15 || doubleBondedElement === 16) { atomType = 3; break; }
        atomType = 2;
        break;
      }
      if (td === 2) { atomType = 4; break; }
      if (td === 1) { atomType = 60; break; }
      break;
    }

    case 7: { // Nitrogen
      for (const {to: nbr} of graph.nbrs[idx]) {
        if (graph.atomicNum[nbr] === 8 && graph.totalDegree(nbr) === 1) nTermObondedToN++;
        if (graph.valence(idx) >= 3 && (graph.atomicNum[nbr] === 15 || graph.atomicNum[nbr] === 16)) {
          let nObondedToSP = 0;
          for (const {to: nbr2} of graph.nbrs[nbr]) {
            if (graph.atomicNum[nbr2] === 8 && graph.totalDegree(nbr2) === 1) nObondedToSP++;
          }
          if (!isNSO2orNSO3orNCN) isNSO2orNSO3orNCN = (nObondedToSP >= 2);
        }
      }

      const td = graph.totalDegree(idx);
      if (td === 4) {
        atomType = isAtomNOxide(graph, idx) ? 68 : 34;
        break;
      }
      if (td === 3) {
        if (graph.valence(idx) >= 4) {
          let doubleBondedCN = false;
          for (const {to: nbr} of graph.nbrs[idx]) {
            if (graph.orderBetween(nbr, idx) !== DOUBLE) continue;
            doubleBondedCN = (graph.atomicNum[nbr] === 7 || graph.atomicNum[nbr] === 6);
            if (graph.atomicNum[nbr] === 6) {
              for (const {to: nbr2} of graph.nbrs[nbr]) {
                if (!doubleBondedCN) break;
                if (nbr2 === idx) continue;
                doubleBondedCN = !(graph.atomicNum[nbr2] === 7 && graph.totalDegree(nbr2) === 3);
              }
            }
          }
          if (nTermObondedToN === 1) { atomType = 67; break; }
          if (nTermObondedToN >= 2) { atomType = 45; break; }
          if (doubleBondedCN) { atomType = 54; break; }
        }
        if (graph.valence(idx) >= 3) {
          let isNCOorNCS = false, isNCNplus = false, isNGDplus = false, isNNNorNNC = false;
          let isNbrC = false, isNbrBenzeneC = false;
          let elementDoubleBondedToC = 0, elementTripleBondedToC = 0;
          let nN2bondedToC = 0, nN3bondedToC = 0, nObondedToC = 0, nSbondedToC = 0;

          for (const {to: nbr} of graph.nbrs[idx]) {
            if (graph.atomicNum[nbr] === 6) {
              isNbrC = true;
              if (graph.isAromatic[nbr] && rm.isAtomInRingOfSize(nbr, 6)) isNbrBenzeneC = true;
              nN2bondedToC = 0; nN3bondedToC = 0; nObondedToC = 0; nSbondedToC = 0;
              let nFormalCharge = 0, nInAromatic6Ring = 0;
              for (const {to: nbr2} of graph.nbrs[nbr]) {
                const bo = graph.orderBetween(nbr, nbr2);
                if (bo === DOUBLE && (graph.atomicNum[nbr2] === 8 || graph.atomicNum[nbr2] === 16)) {
                  isNCOorNCS = true;
                }
                if (bo === DOUBLE || (bo === AROMATIC && (graph.atomicNum[nbr2] === 6
                    || (graph.atomicNum[nbr2] === 7 && rm.numRings(nbr2) === 1)))) {
                  elementDoubleBondedToC = graph.atomicNum[nbr2];
                }
                if (bo === TRIPLE) elementTripleBondedToC = graph.atomicNum[nbr2];
                if (graph.atomicNum[nbr2] === 7 && graph.totalDegree(nbr2) === 3) {
                  if (graph.formalCharge[nbr2] === 1) nFormalCharge++;
                  if (rm.isAtomInAromaticRingOfSize(nbr, 6)) nInAromatic6Ring++;
                  let nObondedToN3 = 0;
                  for (const {to: nbr3} of graph.nbrs[nbr2]) if (graph.atomicNum[nbr3] === 8) nObondedToN3++;
                  if (nObondedToN3 < 2) nN3bondedToC++;
                }
                if (graph.atomicNum[nbr2] === 7 && graph.totalDegree(nbr2) === 2
                    && (bo === DOUBLE || bo === AROMATIC)) nN2bondedToC++;
                if (graph.isAromatic[nbr2]) {
                  if (graph.atomicNum[nbr2] === 8) nObondedToC++;
                  if (graph.atomicNum[nbr2] === 16) nSbondedToC++;
                }
              }
              if (elementDoubleBondedToC === 7) {
                if (nN3bondedToC === 2 && !nN2bondedToC && nFormalCharge
                    && !nInAromatic6Ring && graph.totalDegree(nbr) < 4) isNCNplus = true;
                if (nN3bondedToC === 3) isNGDplus = true;
              }
            }
            if (graph.atomicNum[nbr] === 7) {
              let nNbondedToN = 0, nObondedToN = 0, nSbondedToN = 0;
              for (const {to: nbr2} of graph.nbrs[nbr]) {
                if (graph.orderBetween(nbr, nbr2) !== DOUBLE) continue;
                if (graph.atomicNum[nbr2] === 6) {
                  for (const {to: nbr3} of graph.nbrs[nbr2]) {
                    if (nbr3 === nbr) continue;
                    if (graph.atomicNum[nbr3] === 7) nNbondedToN++;
                    else if (graph.atomicNum[nbr3] === 8) nObondedToN++;
                    else if (graph.atomicNum[nbr3] === 16) nSbondedToN++;
                  }
                  if (!nObondedToN && !nSbondedToN && !nNbondedToN && !isNbrBenzeneC) isNNNorNNC = true;
                }
                if (graph.atomicNum[nbr2] === 7 && !isNbrBenzeneC) isNNNorNNC = true;
              }
            }
          }

          if (isNbrC) {
            if (elementTripleBondedToC === 7) isNSO2orNSO3orNCN = true;
            if (isNCNplus) { atomType = 55; break; }
            if (isNGDplus) { atomType = 56; break; }
            if ((!isNCOorNCS && !isNSO2orNSO3orNCN)
                && ((!nObondedToC && !nSbondedToC && isNbrBenzeneC)
                  || (elementDoubleBondedToC === 6 || elementDoubleBondedToC === 7
                    || elementDoubleBondedToC === 15 || elementTripleBondedToC === 6))) {
              atomType = 40;
              break;
            }
          }
          if (!isNSO2orNSO3orNCN && (isNCOorNCS || isNNNorNNC)) { atomType = 10; break; }
        }
      }
      if (!atomType && td === 2) {
        const val = graph.valence(idx);
        if (val === 4) {
          let isIsonitrile = false;
          for (const {to: nbr} of graph.nbrs[idx]) {
            if (graph.orderBetween(idx, nbr) === TRIPLE) { isIsonitrile = true; break; }
          }
          atomType = isIsonitrile ? 61 : 53;
          break;
        }
        if (val === 3) {
          let isNitroso = false, isImineOrAzo = false;
          for (const {to: nbr} of graph.nbrs[idx]) {
            if (graph.orderBetween(idx, nbr) !== DOUBLE) continue;
            isNitroso = (graph.atomicNum[nbr] === 8 && nTermObondedToN === 1);
            isImineOrAzo = (graph.atomicNum[nbr] === 6 || graph.atomicNum[nbr] === 7);
          }
          if (isNitroso && !isImineOrAzo) { atomType = 46; break; }
          if (isImineOrAzo) { atomType = 9; break; }
        }
        if (val >= 2) {
          let isNSO = false;
          for (const {to: nbr} of graph.nbrs[idx]) {
            if (isNSO) break;
            if (graph.atomicNum[nbr] !== 16) continue;
            let nTermObondedToS = 0;
            for (const {to: nbr2} of graph.nbrs[nbr]) {
              if (graph.atomicNum[nbr2] === 8 && graph.totalDegree(nbr2) === 1) nTermObondedToS++;
            }
            isNSO = (nTermObondedToS === 1);
          }
          if (isNSO) { atomType = 48; break; }
          if (!isNSO2orNSO3orNCN) { atomType = 62; break; }
        }
      }
      if (!atomType && isNSO2orNSO3orNCN) { atomType = 43; break; }
      if (!atomType && td === 1) {
        let isNSP = false, isNAZT = false;
        for (const {to: nbr} of graph.nbrs[idx]) {
          if (isNSP || isNAZT) break;
          isNSP = (graph.orderBetween(idx, nbr) === TRIPLE);
          if (graph.atomicNum[nbr] === 7 && graph.totalDegree(nbr) === 2) {
            for (const {to: nbr2} of graph.nbrs[nbr]) {
              if (isNAZT) break;
              isNAZT = ((graph.atomicNum[nbr2] === 7 && graph.totalDegree(nbr2) === 2)
                || (graph.atomicNum[nbr2] === 6 && graph.totalDegree(nbr2) === 3));
            }
          }
        }
        if (isNSP) { atomType = 42; break; }
        if (isNAZT) { atomType = 47; break; }
      }
      if (!atomType) atomType = 8;
      break;
    }

    case 8: { // Oxygen
      const td = graph.totalDegree(idx);
      if (td === 3) { atomType = 49; break; }
      if (td === 2) {
        if (graph.valence(idx) === 3) { atomType = 51; break; }
        let nHbondedToO = 0;
        for (const {to: nbr} of graph.nbrs[idx]) if (graph.atomicNum[nbr] === 1) nHbondedToO++;
        if (nHbondedToO === 2) { atomType = 70; break; }
        atomType = 6;
        break;
      }
      if (graph.degree(idx) <= 1) {
        let nNbondedToCorNorS = 0, nObondedToCorNorS = 0, nSbondedToCorNorS = 0;
        let isOxideOBondedToH = false, isCarboxylateO = false, isCarbonylO = false;
        let isOxideOBondedToC = false, isNitrosoO = false, isOxideOBondedToN = false;
        let isNOxideO = false, isNitroO = false, isThioSulfinateO = false;
        let isSulfateO = false, isSulfoxideO = false, isPhosphateOrPerchlorateO = false;

        for (const {to: nbr} of graph.nbrs[idx]) {
          if (isOxideOBondedToC || isOxideOBondedToN || isOxideOBondedToH || isCarboxylateO
            || isNitroO || isNOxideO || isThioSulfinateO || isSulfateO
            || isPhosphateOrPerchlorateO || isCarbonylO || isNitrosoO || isSulfoxideO) break;
          const zn = graph.atomicNum[nbr];
          const bo = graph.orderBetween(idx, nbr);
          if (zn === 6 || zn === 7 || zn === 16) {
            for (const {to: nbr2} of graph.nbrs[nbr]) {
              if (graph.atomicNum[nbr2] === 7 && graph.totalDegree(nbr2) === 2) nNbondedToCorNorS++;
              if (graph.atomicNum[nbr2] === 8 && graph.totalDegree(nbr2) === 1) nObondedToCorNorS++;
              if (graph.atomicNum[nbr2] === 16 && graph.totalDegree(nbr2) === 1) nSbondedToCorNorS++;
            }
          }
          isOxideOBondedToH = (zn === 1);
          if (zn === 6) {
            isCarboxylateO = (nObondedToCorNorS === 2);
            isCarbonylO = (bo === DOUBLE);
            isOxideOBondedToC = (bo === SINGLE && nObondedToCorNorS === 1);
          }
          if (zn === 7) {
            isNitrosoO = (bo === DOUBLE);
            if (bo === SINGLE && nObondedToCorNorS === 1) {
              isOxideOBondedToN = (graph.totalDegree(nbr) === 2 || graph.valence(nbr) === 3);
              isNOxideO = (graph.valence(nbr) === 4);
            }
            isNitroO = (nObondedToCorNorS >= 2);
          }
          if (zn === 16) {
            isThioSulfinateO = (nSbondedToCorNorS === 1);
            isSulfateO = (bo === SINGLE
              || (bo === DOUBLE && (nObondedToCorNorS + nNbondedToCorNorS) > 1));
            isSulfoxideO = (bo === DOUBLE && (nObondedToCorNorS + nNbondedToCorNorS) === 1);
          }
          isPhosphateOrPerchlorateO = (zn === 15 || zn === 17);
        }
        if (isOxideOBondedToC || isOxideOBondedToN || isOxideOBondedToH) { atomType = 35; break; }
        if (isCarboxylateO || isNitroO || isNOxideO || isThioSulfinateO || isSulfateO
            || isPhosphateOrPerchlorateO) { atomType = 32; break; }
        if (isCarbonylO || isNitrosoO || isSulfoxideO) { atomType = 7; break; }
      }
      break;
    }

    case 9: // Fluorine
      if (graph.degree(idx) === 1) atomType = 11;
      else if (graph.degree(idx) === 0) atomType = 89;
      break;

    case 11: if (graph.degree(idx) === 0) atomType = 93; break;
    case 12: if (graph.degree(idx) === 0) atomType = 99; break;
    case 14: atomType = 19; break;

    case 15: { // Phosphorus
      const td = graph.totalDegree(idx);
      if (td === 4) atomType = 25;
      else if (td === 3) atomType = 26;
      else if (td === 2) atomType = 75;
      break;
    }

    case 16: { // Sulfur
      const td = graph.totalDegree(idx);
      if (td === 3 || td === 4) {
        let nOorNbondedToS = 0, nSbondedToS = 0, isCDoubleBondedToS = false;
        for (const {to: nbr} of graph.nbrs[idx]) {
          if (graph.atomicNum[nbr] === 6 && graph.orderBetween(idx, nbr) === DOUBLE) isCDoubleBondedToS = true;
          if ((graph.degree(nbr) === 1 && graph.atomicNum[nbr] === 8)
            || (graph.totalDegree(nbr) === 2 && graph.atomicNum[nbr] === 7)) nOorNbondedToS++;
          if (graph.degree(nbr) === 1 && graph.atomicNum[nbr] === 16) nSbondedToS++;
        }
        if ((td === 3 && nOorNbondedToS === 2 && isCDoubleBondedToS) || td === 4) { atomType = 18; break; }
        if ((nOorNbondedToS && nSbondedToS) || (nOorNbondedToS === 2 && !isCDoubleBondedToS)) {
          atomType = 73;
          break;
        }
        atomType = 17;
        break;
      }
      if (td === 2) {
        let isODoubleBondedToS = false;
        for (const {to: nbr} of graph.nbrs[idx]) {
          if (graph.atomicNum[nbr] === 8 && graph.orderBetween(idx, nbr) === DOUBLE) isODoubleBondedToS = true;
        }
        atomType = isODoubleBondedToS ? 74 : 15;
        break;
      }
      if (graph.degree(idx) === 1) {
        let nTermSbondedToNbr = 0;
        let isCDoubleBondedToS = false;
        for (const {to: nbr} of graph.nbrs[idx]) {
          for (const {to: nbr2} of graph.nbrs[nbr]) {
            if (graph.atomicNum[nbr2] === 16 && graph.totalDegree(nbr2) === 1) nTermSbondedToNbr++;
          }
          if (graph.atomicNum[nbr] === 6 && graph.orderBetween(idx, nbr) === DOUBLE) isCDoubleBondedToS = true;
        }
        atomType = (isCDoubleBondedToS && nTermSbondedToNbr !== 2) ? 16 : 72;
        break;
      }
      break;
    }

    case 17: { // Chlorine
      if (graph.totalDegree(idx) === 4) {
        let nObondedToCl = 0;
        for (const {to: nbr} of graph.nbrs[idx]) if (graph.atomicNum[nbr] === 8) nObondedToCl++;
        if (nObondedToCl === 4) { atomType = 77; break; }
      }
      if (graph.totalDegree(idx) === 1) { atomType = 12; break; }
      if (graph.degree(idx) === 0) { atomType = 90; break; }
      break;
    }

    case 19: if (graph.degree(idx) === 0) atomType = 94; break;
    case 20: if (graph.degree(idx) === 0) atomType = 96; break;
    case 26:
      if (graph.degree(idx) === 0) {
        if (graph.formalCharge[idx] === 2) atomType = 87;
        else if (graph.formalCharge[idx] === 3) atomType = 88;
      }
      break;
    case 29:
      if (graph.degree(idx) === 0) {
        if (graph.formalCharge[idx] === 1) atomType = 97;
        else if (graph.formalCharge[idx] === 2) atomType = 98;
      }
      break;
    case 30: if (graph.degree(idx) === 0) atomType = 95; break;
    case 35:
      if (graph.degree(idx) === 1) atomType = 13;
      else if (graph.degree(idx) === 0) atomType = 91;
      break;
    case 53: if (graph.degree(idx) === 1) atomType = 14; break;
    default: break;
  }

  return atomType;
}

// ---------------------------------------------------------------------------------
// 6. Hydrogen typing
// ---------------------------------------------------------------------------------

function setMMFFHydrogenType(graph, atomTypes, idx) {
  let atomType = 0;
  for (const {to: nbr} of graph.nbrs[idx]) {
    const zn = graph.atomicNum[nbr];
    if (zn === 6 || zn === 14) { atomType = 5; break; }
    if (zn === 7) {
      switch (atomTypes[nbr]) {
        case 8: case 39: case 62: case 67: case 68: atomType = 23; break;
        case 34: case 54: case 55: case 56: case 58: case 81: atomType = 36; break;
        case 9: atomType = 27; break;
        default: atomType = 28; break;
      }
      break;
    }
    if (zn === 8) {
      const t = atomTypes[nbr];
      if (t === 49) { atomType = 50; break; }
      if (t === 51) { atomType = 52; break; }
      if (t === 70) { atomType = 31; break; }
      if (t === 6) {
        let isHOCCorHOCN = false, isHOCO = false, isHOP = false, isHOS = false;
        for (const {to: nbr2} of graph.nbrs[nbr]) {
          if (graph.atomicNum[nbr2] === 6) {
            for (const {to: nbr3} of graph.nbrs[nbr2]) {
              if (nbr3 === nbr) continue;
              const bo = graph.orderBetween(nbr2, nbr3);
              if ((graph.atomicNum[nbr3] === 6 || graph.atomicNum[nbr3] === 7)
                && (bo === DOUBLE || bo === AROMATIC)) isHOCCorHOCN = true;
              if (graph.atomicNum[nbr3] === 8 && bo === DOUBLE) isHOCO = true;
            }
          }
          if (graph.atomicNum[nbr2] === 15) isHOP = true;
          if (graph.atomicNum[nbr2] === 16) isHOS = true;
        }
        if (isHOCO || isHOP) { atomType = 24; break; }
        if (isHOCCorHOCN) { atomType = 29; break; }
        if (isHOS) { atomType = 33; break; }
      }
      atomType = 21;
      break;
    }
    if (zn === 15 || zn === 16) { atomType = 71; break; }
  }
  return atomType;
}

// ---------------------------------------------------------------------------------
// 7. MMFF94 formal charges
// ---------------------------------------------------------------------------------

function computeMMFFFormalCharges(graph, rm, atomTypes) {
  const n = graph.n;
  const fCharges = new Float64Array(n);

  for (let idx = 0; idx < n; idx++) {
    const atomType = atomTypes[idx];
    let fChg = 0.0;

    if (atomType === 32 || atomType === 72) {
      for (const {to: nbr} of graph.nbrs[idx]) {
        const nbrAtomType = atomTypes[nbr];
        let nSecNbondedToNbr = 0;
        let nTermOSbondedToNbr = 0;
        for (const {to: nbr2} of graph.nbrs[nbr]) {
          if (graph.atomicNum[nbr2] === 7 && graph.degree(nbr2) === 2 && !graph.isAromatic[nbr2]) {
            nSecNbondedToNbr++;
          }
          if ((graph.atomicNum[nbr2] === 8 || graph.atomicNum[nbr2] === 16) && graph.degree(nbr2) === 1) {
            nTermOSbondedToNbr++;
          }
        }
        if (graph.atomicNum[nbr] === 16 && nTermOSbondedToNbr === 2 && nSecNbondedToNbr === 1) {
          nSecNbondedToNbr = 0;
        }
        if (graph.atomicNum[nbr] === 6 && nTermOSbondedToNbr) {
          fChg = (nTermOSbondedToNbr === 1) ? -1.0 : -((nTermOSbondedToNbr - 1) / nTermOSbondedToNbr);
          break;
        }
        if (nbrAtomType === 45 && nTermOSbondedToNbr === 3) { fChg = -1.0 / 3.0; break; }
        if (nbrAtomType === 25 && nTermOSbondedToNbr) {
          fChg = (nTermOSbondedToNbr === 1) ? 0.0 : -((nTermOSbondedToNbr - 1) / nTermOSbondedToNbr);
          break;
        }
        if (nbrAtomType === 18 && nTermOSbondedToNbr) {
          fChg = ((nSecNbondedToNbr + nTermOSbondedToNbr) === 2)
            ? 0.0
            : -(((nSecNbondedToNbr + nTermOSbondedToNbr) - 2) / nTermOSbondedToNbr);
          break;
        }
        if (nbrAtomType === 73 && nTermOSbondedToNbr) {
          fChg = (nTermOSbondedToNbr === 1) ? 0.0 : -((nTermOSbondedToNbr - 1) / nTermOSbondedToNbr);
          break;
        }
        if (nbrAtomType === 77 && nTermOSbondedToNbr) { fChg = -(1.0 / nTermOSbondedToNbr); break; }
      }
    } else if (atomType === 76) {
      const ri = rm.rings.findIndex(r => r.includes(idx));
      if (ri >= 0) {
        let nNitrogensIn5Ring = 0;
        for (const u of rm.rings[ri]) if (atomTypes[u] === 76) nNitrogensIn5Ring++;
        if (nNitrogensIn5Ring) fChg = -(1.0 / nNitrogensIn5Ring);
      }
    } else if (atomType === 55 || atomType === 56 || atomType === 81) {
      // Share the total formal charge of the conjugated amidinium/guanidinium/imidazolium
      // system across every type-55/56/81 nitrogen it contains.
      fChg = graph.formalCharge[idx];
      let nConj = 1;
      let oldNConj = 0;
      const conj = new Uint8Array(n);
      conj[idx] = 1;
      while (nConj > oldNConj) {
        oldNConj = nConj;
        for (let i = 0; i < n; i++) {
          if (!conj[i]) continue;
          for (const {to: nbr} of graph.nbrs[i]) {
            const nt = atomTypes[nbr];
            if (nt !== 57 && nt !== 80) continue;
            for (const {to: nbr2} of graph.nbrs[nbr]) {
              const nt2 = atomTypes[nbr2];
              if (nt2 !== 55 && nt2 !== 56 && nt2 !== 81) continue;
              if (!conj[nbr2]) {
                conj[nbr2] = 1;
                fChg += graph.formalCharge[nbr2];
                nConj++;
              }
            }
          }
        }
      }
      if (nConj) fChg /= nConj;
    } else if (atomType === 61) {
      for (const {to: nbr} of graph.nbrs[idx]) if (atomTypes[nbr] === 42) fChg = 1.0;
    } else if ([34, 49, 51, 54, 58, 92, 93, 94, 97].includes(atomType)) {
      fChg = 1.0;
    } else if ([87, 95, 96, 98, 99].includes(atomType)) {
      fChg = 2.0;
    } else if (atomType === 88) {
      fChg = 3.0;
    } else if ([35, 62, 89, 90, 91].includes(atomType)) {
      fChg = -1.0;
    }

    fCharges[idx] = fChg;
  }
  return fCharges;
}

// ---------------------------------------------------------------------------------
// 8. Public entry point
// ---------------------------------------------------------------------------------

/**
 * Assigns MMFF94 atom types, aromaticity and formal charges from a raw chemical graph.
 *
 * @param {Array<{element: string, formalCharge?: number}>} atoms
 *        All atoms, hydrogens explicit.  No aromatic flag is read from atoms: ring
 *        aromaticity is re-perceived from the Kekule bond orders alone.
 * @param {Array<{i: number, j: number, order?: number, kekuleOrder?: number, aromatic?: boolean}>} bonds
 *        Kekule bond orders (1, 2 or 3).  `kekuleOrder` wins over `order` when present,
 *        so graphs whose aromatic bonds carry order 1.5 are handled.
 * @returns {{atomTypes: Int32Array, typeSymbols: string[], formalCharges: Float64Array,
 *            aromaticAtoms: Uint8Array, aromaticBonds: Uint8Array, rings: number[][]}}
 * @throws {MoleculeRefusalError} naming the atom index, element and rule violated.
 */
function perceiveGraphAromaticity(atoms, bonds, {tolerant = false} = {}) {
  const graph = new MMFFGraph(atoms, bonds, {tolerant});
  // Aromatic bonds given without an integer order are Kekulized first: aromaticity is
  // re-perceived from a Kekule structure, never taken from an input flag.
  kekulizeAromaticBonds(graph, atoms);
  const rings = perceiveRings(graph);

  const inputAromaticBonds = new Uint8Array(bonds.length);
  bonds.forEach((b, bi) => { inputAromaticBonds[bi] = b.aromatic ? 1 : 0; });
  const isSp2 = assignHybridization(graph, inputAromaticBonds);

  setMMFFAromaticity(graph, rings, isSp2);
  return {graph, rings};
}

/**
 * Perceives ring aromaticity alone, for force fields that only need resonance flags
 * (`UFF`'s `C_R` / `N_R` / `O_R` / `S_R`) rather than full MMFF94 atom types.
 *
 * Runs the same verified `4n+2` pi-electron model as `assignMMFF94Types`, so a 5-membered
 * heteroaromatic such as thiophene, pyrrole, furan, imidazole or oxazole is perceived
 * aromatic exactly as a 6-membered ring is.  Elements outside the MMFF94 library are
 * tolerated and simply never perceived aromatic.
 */
export function perceiveAromaticity(atoms, bonds) {
  const {graph, rings} = perceiveGraphAromaticity(atoms, bonds, {tolerant: true});
  return {aromaticAtoms: graph.isAromatic, aromaticBonds: graph.bondIsAromatic, rings};
}

export function assignMMFF94Types(atoms, bonds) {
  const {graph, rings} = perceiveGraphAromaticity(atoms, bonds);
  const rm = new RingMembership(graph, rings);

  const atomTypes = new Int32Array(graph.n);
  for (let i = 0; i < graph.n; i++) {
    if (graph.atomicNum[i] === 1) continue;
    atomTypes[i] = setMMFFHeavyAtomType(graph, rm, i);
    if (!atomTypes[i]) {
      throw new MoleculeRefusalError(
        `Atom ${i} (${atoms[i].element}): no MMFF94 atom type for connectivity `
        + `${graph.totalDegree(i)}, bond-order sum ${graph.valence(i)}, formal charge `
        + `${graph.formalCharge[i]}`,
        {atomIndex: i, element: atoms[i].element, rule: 'mmff94_heavy_atom_untypeable'},
      );
    }
  }
  for (let i = 0; i < graph.n; i++) {
    if (graph.atomicNum[i] !== 1) continue;
    atomTypes[i] = setMMFFHydrogenType(graph, atomTypes, i);
    if (!atomTypes[i]) {
      const attached = graph.nbrs[i].map(({to}) => atoms[to].element).join(',') || 'none';
      throw new MoleculeRefusalError(
        `Atom ${i} (H): no MMFF94 hydrogen type; attached to [${attached}]`,
        {atomIndex: i, element: 'H', rule: 'mmff94_hydrogen_untypeable'},
      );
    }
  }

  const formalCharges = computeMMFFFormalCharges(graph, rm, atomTypes);

  return {
    atomTypes,
    typeSymbols: Array.from(atomTypes, t => MMFF94_TYPE_SYMBOLS[t] ?? String(t)),
    formalCharges,
    aromaticAtoms: graph.isAromatic,
    aromaticBonds: graph.bondIsAromatic,
    rings,
  };
}
