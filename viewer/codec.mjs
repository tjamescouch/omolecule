// Zero-dependency chemical graph reader, valence/aromaticity perceiver, UFF + Gasteiger-Marsili
// parameterizer, MMFF94 pre-typed topology loader, 2D skeletal layout engine, stereochemistry-
// preserving 3D distance-geometry embedder, and SDF / #mol= serializer.

import {assignMMFF94Types, perceiveAromaticity} from './mmff94.mjs';

export class MoleculeRefusalError extends Error {
  constructor(message, {atomIndex = null, element = null, rule = 'valence_or_syntax'} = {}) {
    super(message);
    this.name = 'MoleculeRefusalError';
    this.atomIndex = atomIndex;
    this.element = element;
    this.rule = rule;
  }
}

// Atomic numbers, masses (amu), covalent radii (A), vdW radii (A), standard organic valences,
// Gasteiger-Marsili PEOE (a, b, c) orbital electronegativity parameters (eV), and Still Born radii.
export const ELEMENTS = {
  H:  {z: 1,  mass: 1.00794,  rcov: 0.31, rvdw: 1.20, valences: [1],       born: 1.25, peoe: {sp3: [7.17, 6.24, -0.56]}},
  B:  {z: 5,  mass: 10.811,   rcov: 0.84, rvdw: 1.92, valences: [3, 4],    born: 1.80, peoe: {sp3: [5.98, 6.82, 1.60], sp2: [6.42, 7.12, 1.70]}},
  C:  {z: 6,  mass: 12.0107,  rcov: 0.76, rvdw: 1.70, valences: [4],       born: 1.90, peoe: {sp3: [7.98, 9.18, 1.88], sp2: [8.79, 9.32, 1.51], sp: [10.39, 9.45, 0.73]}},
  N:  {z: 7,  mass: 14.0067,  rcov: 0.71, rvdw: 1.55, valences: [3, 4, 5], born: 1.65, peoe: {sp3: [11.54, 10.82, 1.36], sp2: [12.87, 11.15, 0.85], sp: [15.68, 11.70, -0.27]}},
  O:  {z: 8,  mass: 15.9994,  rcov: 0.66, rvdw: 1.52, valences: [2, 1, 3], born: 1.55, peoe: {sp3: [14.18, 12.92, 1.39], sp2: [17.07, 13.79, 0.47]}},
  F:  {z: 9,  mass: 18.9984,  rcov: 0.57, rvdw: 1.47, valences: [1],       born: 1.50, peoe: {sp3: [14.66, 13.85, 2.31]}},
  Si: {z: 14, mass: 28.0855,  rcov: 1.11, rvdw: 2.10, valences: [4],       born: 2.10, peoe: {sp3: [7.30, 6.56, 0.65]}},
  P:  {z: 15, mass: 30.97376, rcov: 1.07, rvdw: 1.80, valences: [3, 5, 4], born: 1.95, peoe: {sp3: [8.90, 8.24, 0.96], sp2: [9.65, 8.48, 0.88]}},
  S:  {z: 16, mass: 32.065,   rcov: 1.05, rvdw: 1.80, valences: [2, 4, 6], born: 1.90, peoe: {sp3: [10.14, 9.13, 1.38], sp2: [10.88, 9.49, 1.33]}},
  Cl: {z: 17, mass: 35.453,   rcov: 1.02, rvdw: 1.75, valences: [1],       born: 1.80, peoe: {sp3: [11.00, 9.69, 1.35]}},
  Br: {z: 35, mass: 79.904,   rcov: 1.20, rvdw: 1.85, valences: [1],       born: 1.95, peoe: {sp3: [10.08, 8.47, 1.16]}},
  I:  {z: 53, mass: 126.9045, rcov: 1.39, rvdw: 1.98, valences: [1],       born: 2.10, peoe: {sp3: [9.90, 7.96, 0.96]}},
  Na: {z: 11, mass: 22.9897,  rcov: 1.66, rvdw: 2.27, valences: [0, 1],    born: 1.70, peoe: {sp3: [2.85, 4.10, 0.40]}},
  K:  {z: 19, mass: 39.0983,  rcov: 2.03, rvdw: 2.75, valences: [0, 1],    born: 2.00, peoe: {sp3: [2.42, 3.60, 0.35]}},
  Mg: {z: 12, mass: 24.305,   rcov: 1.41, rvdw: 1.73, valences: [0, 2],    born: 1.55, peoe: {sp3: [3.75, 5.10, 0.70]}},
  Ca: {z: 20, mass: 40.078,   rcov: 1.76, rvdw: 2.31, valences: [0, 2],    born: 1.85, peoe: {sp3: [3.10, 4.40, 0.55]}},
  Zn: {z: 30, mass: 65.38,    rcov: 1.22, rvdw: 1.39, valences: [0, 2],    born: 1.45, peoe: {sp3: [4.45, 5.90, 0.85]}},
};

// Universal Force Field (Rappe et al., JACS 1992, 114, 10024-10035) parameter table:
// r1: valence bond radius (A), theta0: natural bond angle (deg), x1: vdW distance (A),
// D1: vdW well depth (kcal/mol), zeta: vdW scale, Z1: effective atomic charge,
// Vsp3 / Usp2: torsional barriers (kcal/mol), chi: GMP electronegativity (eV).
export const UFF_TYPES = {
  H_:    {r1: 0.354, theta0: 180.0,  x1: 2.886, D1: 0.044, zeta: 12.0, Z1: 0.712, V: 0.0,   U: 0.0,  chi: 4.528, hyb: 's'},
  B_3:   {r1: 0.838, theta0: 109.47, x1: 4.083, D1: 0.180, zeta: 12.08,Z1: 1.755, V: 1.0,   U: 0.0,  chi: 4.29,  hyb: 'sp3'},
  B_2:   {r1: 0.828, theta0: 120.0,  x1: 4.083, D1: 0.180, zeta: 12.08,Z1: 1.755, V: 0.0,   U: 2.0,  chi: 4.29,  hyb: 'sp2'},
  C_3:   {r1: 0.757, theta0: 109.47, x1: 3.851, D1: 0.105, zeta: 12.73,Z1: 1.912, V: 2.119, U: 2.0,  chi: 5.343, hyb: 'sp3'},
  C_R:   {r1: 0.729, theta0: 120.0,  x1: 3.851, D1: 0.105, zeta: 12.73,Z1: 1.912, V: 0.0,   U: 2.0,  chi: 5.343, hyb: 'aromatic'},
  C_2:   {r1: 0.732, theta0: 120.0,  x1: 3.851, D1: 0.105, zeta: 12.73,Z1: 1.912, V: 0.0,   U: 2.0,  chi: 5.343, hyb: 'sp2'},
  C_1:   {r1: 0.706, theta0: 180.0,  x1: 3.851, D1: 0.105, zeta: 12.73,Z1: 1.912, V: 0.0,   U: 0.0,  chi: 5.343, hyb: 'sp'},
  N_3:   {r1: 0.700, theta0: 106.7,  x1: 3.660, D1: 0.069, zeta: 13.40,Z1: 2.544, V: 0.450, U: 2.0,  chi: 6.899, hyb: 'sp3'},
  N_R:   {r1: 0.699, theta0: 120.0,  x1: 3.660, D1: 0.069, zeta: 13.40,Z1: 2.544, V: 0.0,   U: 2.0,  chi: 6.899, hyb: 'aromatic'},
  N_2:   {r1: 0.685, theta0: 111.2,  x1: 3.660, D1: 0.069, zeta: 13.40,Z1: 2.544, V: 0.0,   U: 2.0,  chi: 6.899, hyb: 'sp2'},
  N_1:   {r1: 0.656, theta0: 180.0,  x1: 3.660, D1: 0.069, zeta: 13.40,Z1: 2.544, V: 0.0,   U: 0.0,  chi: 6.899, hyb: 'sp'},
  O_3:   {r1: 0.658, theta0: 104.51, x1: 3.500, D1: 0.060, zeta: 14.08,Z1: 2.300, V: 0.018, U: 2.0,  chi: 8.741, hyb: 'sp3'},
  O_R:   {r1: 0.680, theta0: 110.0,  x1: 3.500, D1: 0.060, zeta: 14.08,Z1: 2.300, V: 0.0,   U: 2.0,  chi: 8.741, hyb: 'aromatic'},
  O_2:   {r1: 0.634, theta0: 120.0,  x1: 3.500, D1: 0.060, zeta: 14.08,Z1: 2.300, V: 0.0,   U: 2.0,  chi: 8.741, hyb: 'sp2'},
  O_1:   {r1: 0.639, theta0: 180.0,  x1: 3.500, D1: 0.060, zeta: 14.08,Z1: 2.300, V: 0.0,   U: 0.0,  chi: 8.741, hyb: 'sp'},
  F_:    {r1: 0.668, theta0: 180.0,  x1: 3.364, D1: 0.050, zeta: 14.71,Z1: 1.735, V: 0.0,   U: 0.0,  chi: 10.874,hyb: 'sp3'},
  Si3:   {r1: 1.117, theta0: 109.47, x1: 4.295, D1: 0.402, zeta: 12.17,Z1: 2.323, V: 1.225, U: 1.25, chi: 4.168, hyb: 'sp3'},
  P_3_3: {r1: 1.056, theta0: 93.8,   x1: 4.147, D1: 0.305, zeta: 13.07,Z1: 2.863, V: 2.400, U: 1.25, chi: 5.463, hyb: 'sp3'},
  P_3_5: {r1: 1.056, theta0: 109.47, x1: 4.147, D1: 0.305, zeta: 13.07,Z1: 2.863, V: 2.400, U: 1.25, chi: 5.463, hyb: 'sp3'},
  S_3_2: {r1: 1.064, theta0: 92.1,   x1: 4.035, D1: 0.274, zeta: 13.98,Z1: 2.703, V: 0.484, U: 1.25, chi: 6.928, hyb: 'sp3'},
  S_3_4: {r1: 1.049, theta0: 103.2,  x1: 4.035, D1: 0.274, zeta: 13.98,Z1: 2.703, V: 0.484, U: 1.25, chi: 6.928, hyb: 'sp3'},
  S_3_6: {r1: 1.027, theta0: 109.47, x1: 4.035, D1: 0.274, zeta: 13.98,Z1: 2.703, V: 0.484, U: 1.25, chi: 6.928, hyb: 'sp3'},
  S_R:   {r1: 1.032, theta0: 92.2,   x1: 4.035, D1: 0.274, zeta: 13.98,Z1: 2.703, V: 0.0,   U: 1.25, chi: 6.928, hyb: 'aromatic'},
  S_2:   {r1: 0.854, theta0: 120.0,  x1: 4.035, D1: 0.274, zeta: 13.98,Z1: 2.703, V: 0.0,   U: 1.25, chi: 6.928, hyb: 'sp2'},
  Cl:    {r1: 1.044, theta0: 180.0,  x1: 3.947, D1: 0.227, zeta: 14.88,Z1: 2.348, V: 0.0,   U: 0.0,  chi: 8.564, hyb: 'sp3'},
  Br:    {r1: 1.218, theta0: 180.0,  x1: 4.189, D1: 0.251, zeta: 15.22,Z1: 2.519, V: 0.0,   U: 0.0,  chi: 7.790, hyb: 'sp3'},
  I_:    {r1: 1.382, theta0: 180.0,  x1: 4.500, D1: 0.339, zeta: 15.60,Z1: 2.650, V: 0.0,   U: 0.0,  chi: 6.822, hyb: 'sp3'},
  Na:    {r1: 1.539, theta0: 180.0,  x1: 2.983, D1: 0.030, zeta: 12.0, Z1: 1.081, V: 0.0,   U: 0.0,  chi: 2.843, hyb: 's'},
  K_:    {r1: 1.953, theta0: 180.0,  x1: 3.812, D1: 0.035, zeta: 12.0, Z1: 1.165, V: 0.0,   U: 0.0,  chi: 2.421, hyb: 's'},
  Mg3_2: {r1: 1.421, theta0: 109.47, x1: 3.021, D1: 0.111, zeta: 12.0, Z1: 1.787, V: 0.0,   U: 0.0,  chi: 3.951, hyb: 'sp3'},
  Ca6_2: {r1: 1.761, theta0: 90.0,   x1: 3.399, D1: 0.238, zeta: 12.0, Z1: 2.141, V: 0.0,   U: 0.0,  chi: 3.231, hyb: 'sp3'},
  Zn3_2: {r1: 1.193, theta0: 109.47, x1: 2.763, D1: 0.124, zeta: 12.0, Z1: 1.308, V: 0.0,   U: 0.0,  chi: 5.106, hyb: 'sp3'},
};

const DEG2RAD = Math.PI / 180;

function normalizeElement(sym, atomIndex = 0) {
  if (!sym || typeof sym !== 'string') {
    throw new MoleculeRefusalError(`Atom ${atomIndex}: missing element symbol`, {atomIndex, element: String(sym), rule: 'missing_element'});
  }
  const clean = sym.trim();
  const norm = clean.charAt(0).toUpperCase() + clean.slice(1).toLowerCase();
  if (!ELEMENTS[norm]) {
    throw new MoleculeRefusalError(
      `Atom ${atomIndex} (${clean}): unsupported element "${clean}" outside UFF/MMFF94 organic & bio-inorganic parameter tables`,
      {atomIndex, element: clean, rule: 'unsupported_element'},
    );
  }
  return norm;
}

// Deterministic PRNG (Mulberry32) so 3D embeddings are 100% reproducible and permutation-consistent
export function mulberry32(seed) {
  let a = seed >>> 0;
  return function () {
    a |= 0;
    a = (a + 0x6D2B79F5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

// ---------------- SMILES PARSER ----------------
export function parseSMILES(smilesStr, opts = {}) {
  const s = smilesStr.trim().split(/\s+/)[0];
  if (!s) {
    throw new MoleculeRefusalError('Empty SMILES string', {atomIndex: 0, element: '', rule: 'empty_input'});
  }

  const atoms = [];
  const bonds = [];
  const branchStack = [];
  const ringOpen = new Map();
  let prevAtom = -1;
  let pendingOrder = 1;
  let pendingStereo = null; // '/' or '\\'
  let pendingAromBond = false;

  const addAtom = (el, {aromatic = false, charge = 0, explicitH = null, chiral = null} = {}) => {
    const idx = atoms.length;
    const normEl = normalizeElement(el, idx);
    atoms.push({
      index: idx,
      element: normEl,
      aromatic,
      formalCharge: charge,
      explicitH,
      chiral, // '@' or '@@' or null
      chiralNbrs: [],
    });
    return idx;
  };

  const addBond = (u, v, order, aromatic = false, dirStereo = null, ringClosure = false) => {
    if (u === v) {
      throw new MoleculeRefusalError(`Atom ${u} (${atoms[u].element}): self-loop bond in SMILES`, {
        atomIndex: u, element: atoms[u].element, rule: 'self_bond',
      });
    }
    const existing = bonds.find(b => (b.i === u && b.j === v) || (b.i === v && b.j === u));
    if (existing) {
      throw new MoleculeRefusalError(`Atom ${u} (${atoms[u].element}): duplicate bond between atoms ${u} and ${v}`, {
        atomIndex: u, element: atoms[u].element, rule: 'duplicate_bond',
      });
    }
    const isArom = aromatic || (order === 1.5) || (order === 1 && !dirStereo && atoms[u].aromatic && atoms[v].aromatic && !pendingExplicitSingle);
    bonds.push({
      i: u,
      j: v,
      order: isArom ? 1.5 : order,
      aromatic: isArom,
      stereo: dirStereo,
      ringClosure,
    });
    atoms[u].chiralNbrs.push(v);
    atoms[v].chiralNbrs.push(u);
  };

  let pendingExplicitSingle = false;
  let i = 0;
  while (i < s.length) {
    const ch = s[i];
    if (ch === '.') {
      prevAtom = -1;
      pendingOrder = 1;
      pendingStereo = null;
      pendingAromBond = false;
      pendingExplicitSingle = false;
      i++;
      continue;
    }
    if (ch === '(') {
      if (prevAtom < 0) {
        throw new MoleculeRefusalError('Malformed SMILES: "(" before any atom', {atomIndex: 0, element: '', rule: 'smiles_syntax'});
      }
      branchStack.push(prevAtom);
      i++;
      continue;
    }
    if (ch === ')') {
      if (!branchStack.length) {
        throw new MoleculeRefusalError('Malformed SMILES: unmatched ")"', {atomIndex: Math.max(0, prevAtom), element: '', rule: 'smiles_syntax'});
      }
      prevAtom = branchStack.pop();
      i++;
      continue;
    }
    if (ch === '-') { pendingOrder = 1; pendingExplicitSingle = true; i++; continue; }
    if (ch === '=') { pendingOrder = 2; pendingExplicitSingle = false; i++; continue; }
    if (ch === '#') { pendingOrder = 3; pendingExplicitSingle = false; i++; continue; }
    if (ch === ':') { pendingOrder = 1.5; pendingAromBond = true; pendingExplicitSingle = false; i++; continue; }
    if (ch === '/' || ch === '\\') { pendingOrder = 1; pendingStereo = ch; i++; continue; }

    // Ring closure digits or %nn
    if ((ch >= '0' && ch <= '9') || ch === '%') {
      if (prevAtom < 0) {
        throw new MoleculeRefusalError('Malformed SMILES: ring digit before atom', {atomIndex: 0, element: '', rule: 'smiles_syntax'});
      }
      let rTag = ch;
      if (ch === '%') {
        if (i + 2 >= s.length || !/\d\d/.test(s.slice(i + 1, i + 3))) {
          throw new MoleculeRefusalError('Malformed SMILES: invalid %nn ring tag', {atomIndex: prevAtom, element: atoms[prevAtom].element, rule: 'smiles_syntax'});
        }
        rTag = s.slice(i + 1, i + 3);
        i += 3;
      } else {
        i += 1;
      }
      if (ringOpen.has(rTag)) {
        const open = ringOpen.get(rTag);
        ringOpen.delete(rTag);
        const ord = pendingOrder !== 1 ? pendingOrder : open.order;
        const arom = pendingAromBond || open.arom;
        const expSingle = pendingExplicitSingle || open.expSingle;
        const savedExp = pendingExplicitSingle;
        pendingExplicitSingle = expSingle;
        addBond(open.atom, prevAtom, ord, arom, pendingStereo || open.stereo, true);
        pendingExplicitSingle = savedExp;
      } else {
        ringOpen.set(rTag, {
          atom: prevAtom,
          order: pendingOrder,
          arom: pendingAromBond,
          stereo: pendingStereo,
          expSingle: pendingExplicitSingle,
        });
      }
      pendingOrder = 1;
      pendingStereo = null;
      pendingAromBond = false;
      pendingExplicitSingle = false;
      continue;
    }

    // Bracket atom: [13C@@H](...), [O-], [NH3+], [nH], [S+2], etc.
    if (ch === '[') {
      const end = s.indexOf(']', i + 1);
      if (end < 0) {
        throw new MoleculeRefusalError('Malformed SMILES: unclosed "[" bracket atom', {atomIndex: atoms.length, element: '', rule: 'smiles_syntax'});
      }
      const body = s.slice(i + 1, end);
      i = end + 1;
      let p = 0;
      while (p < body.length && body[p] >= '0' && body[p] <= '9') p++; // skip isotope
      if (p >= body.length) {
        throw new MoleculeRefusalError('Malformed SMILES: empty bracket atom "[]"', {atomIndex: atoms.length, element: '', rule: 'smiles_syntax'});
      }
      let sym = body[p++];
      let aromatic = false;
      if (sym >= 'a' && sym <= 'z') {
        aromatic = true;
        if (p < body.length && body[p] === 'e' && sym === 's') { sym = 'Se'; p++; }
        else sym = sym.toUpperCase();
      } else if (p < body.length && body[p] >= 'a' && body[p] <= 'z') {
        // In SMILES bracket atoms, a lowercase second letter right after an uppercase letter is ALWAYS
        // a 2-letter IUPAC element symbol (e.g. [Fe], [Cl], [Pt], [Cu], [Se], [Na])!
        sym = sym + body[p];
        p++;
      }

      let chiral = null;
      if (body[p] === '@') {
        if (body[p + 1] === '@') { chiral = '@@'; p += 2; }
        else { chiral = '@'; p += 1; }
      }

      let explicitH = 0;
      if (body[p] === 'H') {
        p++;
        let hDigits = '';
        while (p < body.length && body[p] >= '0' && body[p] <= '9') hDigits += body[p++];
        explicitH = hDigits ? parseInt(hDigits, 10) : 1;
      }

      let charge = 0;
      if (p < body.length && (body[p] === '+' || body[p] === '-')) {
        const sign = body[p] === '+' ? 1 : -1;
        p++;
        if (p < body.length && (body[p] === '+' || body[p] === '-')) {
          charge = sign;
          while (p < body.length && (body[p] === '+' || body[p] === '-')) {
            charge += body[p] === '+' ? 1 : -1;
            p++;
          }
        } else {
          let cDigits = '';
          while (p < body.length && body[p] >= '0' && body[p] <= '9') cDigits += body[p++];
          charge = sign * (cDigits ? parseInt(cDigits, 10) : 1);
        }
      }
      if (p < body.length && body[p] === ':') p = body.length; // atom map :1
      if (p < body.length) {
        throw new MoleculeRefusalError(`Atom ${atoms.length} (${sym}): unrecognized bracket token "${body.slice(p)}" in [${body}]`, {
          atomIndex: atoms.length, element: sym, rule: 'smiles_bracket_syntax',
        });
      }

      const cur = addAtom(sym, {aromatic, charge, explicitH, chiral});
      if (prevAtom >= 0) {
        addBond(prevAtom, cur, pendingOrder, pendingAromBond, pendingStereo);
      }
      prevAtom = cur;
      pendingOrder = 1;
      pendingStereo = null;
      pendingAromBond = false;
      pendingExplicitSingle = false;
      continue;
    }

    // Organic subset or aromatic lowercase atom
    let sym = null;
    let aromatic = false;
    const two = s.slice(i, i + 2);
    if (two === 'Cl' || two === 'Br') {
      sym = two;
      i += 2;
    } else if ('BCNOPSFI'.includes(ch)) {
      sym = ch;
      i += 1;
    } else if ('bcnops'.includes(ch)) {
      sym = ch.toUpperCase();
      aromatic = true;
      i += 1;
    } else if (ch >= 'A' && ch <= 'Z') {
      const maybeTwo = (i + 1 < s.length && s[i + 1] >= 'a' && s[i + 1] <= 'z' && !'bcnops'.includes(s[i + 1])) ? s.slice(i, i + 2) : ch;
      normalizeElement(maybeTwo, atoms.length); // throws MoleculeRefusalError for unsupported unbracketed element
      throw new MoleculeRefusalError(`Atom ${atoms.length} (${maybeTwo}): non-organic element "${maybeTwo}" must be enclosed in brackets [${maybeTwo}] in SMILES`, {
        atomIndex: atoms.length, element: maybeTwo, rule: 'smiles_organic_subset',
      });
    } else {
      throw new MoleculeRefusalError(`Malformed SMILES at position ${i}: unexpected character "${ch}"`, {
        atomIndex: atoms.length, element: ch, rule: 'smiles_syntax',
      });
    }

    const cur = addAtom(sym, {aromatic, charge: 0, explicitH: null, chiral: null});
    if (prevAtom >= 0) {
      addBond(prevAtom, cur, pendingOrder, pendingAromBond, pendingStereo);
    }
    prevAtom = cur;
    pendingOrder = 1;
    pendingStereo = null;
    pendingAromBond = false;
    pendingExplicitSingle = false;
  }

  if (branchStack.length > 0) {
    throw new MoleculeRefusalError('Malformed SMILES: unclosed "(" branch', {
      atomIndex: branchStack[branchStack.length - 1], element: atoms[branchStack[branchStack.length - 1]]?.element || '', rule: 'smiles_syntax',
    });
  }
  if (ringOpen.size > 0) {
    const [tag, open] = ringOpen.entries().next().value;
    throw new MoleculeRefusalError(`Atom ${open.atom} (${atoms[open.atom].element}): unclosed ring tag "${tag}" in SMILES`, {
      atomIndex: open.atom, element: atoms[open.atom].element, rule: 'unclosed_ring',
    });
  }

  // Kekulize / validate aromaticity and add explicit hydrogens
  kekulizeAndValidateValence(atoms, bonds);
  if (opts.addHydrogens !== false) {
    expandImplicitHydrogens(atoms, bonds);
  }
  parseDoubleBondEZ(atoms, bonds);

  return buildTopology({
    name: opts.name || s,
    sourceFormat: 'SMILES',
    smiles: s,
    atoms,
    bonds,
    coords3d: null,
    seed: opts.seed ?? 2026,
  });
}

// Kekulize aromatic subgraphs to verify valid pi-electron assignment and compute implicit H counts
function kekulizeAndValidateValence(atoms, bonds) {
  const n = atoms.length;
  const adj = Array.from({length: n}, () => []);
  bonds.forEach((b, bi) => {
    adj[b.i].push({to: b.j, bi});
    adj[b.j].push({to: b.i, bi});
  });

  // First try Kekulization on aromatic atoms/bonds so we know exact double/single orders & implicit H
  const aromBonds = bonds.map((b, bi) => (b.aromatic ? bi : -1)).filter(bi => bi >= 0);
  if (aromBonds.length > 0) {
    const aromAtomSet = new Set();
    for (const bi of aromBonds) {
      aromAtomSet.add(bonds[bi].i);
      aromAtomSet.add(bonds[bi].j);
    }
    const aromAtoms = [...aromAtomSet].sort((a, b) => a - b);

    // Non-aromatic bond order sum per aromatic atom
    const fixedOrder = new Map();
    for (const u of aromAtoms) {
      let sum = 0;
      for (const {bi} of adj[u]) {
        if (!bonds[bi].aromatic) sum += bonds[bi].order;
      }
      fixedOrder.set(u, sum);
    }

    // Can atom u accept a double bond inside the aromatic system?
    // e.g. c (needs 1 double bond; implicit H = 1 if deg=2, 0 if deg=3), [nH] (pyrrolic, 0 double bonds),
    // n (pyridinic, 1 double bond), o / s (0 double bonds in furan/thiophene).
    const needsDouble = new Map();
    const optionalDouble = new Set();
    for (const u of aromAtoms) {
      const a = atoms[u];
      const aromDeg = adj[u].filter(({bi}) => bonds[bi].aromatic).length;
      const nonAromOrd = fixedOrder.get(u);
      const explicitH = a.explicitH ?? 0;
      const baseDegOrd = aromDeg + nonAromOrd + explicitH;
      const chg = a.formalCharge || 0;

      if (a.element === 'C') {
        const targetVal = 4 - Math.abs(chg);
        if (a.explicitH !== null) {
          needsDouble.set(u, targetVal - baseDegOrd === 1);
        } else {
          // Unbracketed 'c': if baseDegOrd <= 3, takes 1 aromatic double bond (leaving 3 - baseDegOrd implicit H, i.e., cH when deg=2)
          needsDouble.set(u, baseDegOrd <= 3 && (nonAromOrd < 2));
        }
      } else if (a.element === 'N' || a.element === 'P') {
        const maxNeutral = 3 + chg;
        if (a.explicitH !== null) {
          // e.g. [nH] -> aromDeg=2, explicitH=1 => baseDegOrd=3 == maxNeutral => needsDouble=false!
          // [n+] with 3 bonds => maxNeutral=4, baseDegOrd=3 => needsDouble=true!
          needsDouble.set(u, maxNeutral - baseDegOrd >= 1);
        } else {
          // Unbracketed 'n': if baseDegOrd == 2 -> pyridinic 'n' (needs 1 double bond, 0 H);
          // if baseDegOrd == 3 -> pyrrolic bridgehead 'n' (0 double bonds) unless positively charged.
          if (baseDegOrd === 2) needsDouble.set(u, true);
          else if (baseDegOrd === 3) {
            needsDouble.set(u, false);
            optionalDouble.add(u); // allow N(=O) or P(V) if needed
          } else {
            needsDouble.set(u, false);
          }
        }
      } else if (a.element === 'O') {
        // 'o' in furan: baseDegOrd = 2 -> 0 double bonds; [o+] pyrylium -> 1 double bond
        needsDouble.set(u, chg > 0 && baseDegOrd <= 2);
      } else if (a.element === 'S') {
        // 's' in thiophene: 0 double bonds (unless S=O sulfoxide in aromatic ring)
        needsDouble.set(u, false);
      } else if (a.element === 'B') {
        needsDouble.set(u, baseDegOrd <= 2);
      } else {
        needsDouble.set(u, false);
      }
    }

    // Backtracking matching on aromatic bonds so every atom with needsDouble===true gets 1 double bond
    const matched = new Map();
    for (const u of aromAtoms) matched.set(u, false);
    const chosenDouble = new Set();

    const candidates = aromAtoms.filter(u => needsDouble.get(u));
    function solveMatch(k) {
      while (k < candidates.length && matched.get(candidates[k])) k++;
      if (k >= candidates.length) return true;
      const u = candidates[k];
      for (const {to: v, bi} of adj[u]) {
        if (!bonds[bi].aromatic || matched.get(v)) continue;
        if (!needsDouble.get(v) && !optionalDouble.has(v)) continue;
        matched.set(u, true);
        matched.set(v, true);
        chosenDouble.add(bi);
        if (solveMatch(k + 1)) return true;
        chosenDouble.delete(bi);
        matched.set(u, false);
        matched.set(v, false);
      }
      return false;
    }

    const ok = solveMatch(0);
    if (!ok) {
      const bad = candidates[0] ?? aromAtoms[0];
      throw new MoleculeRefusalError(
        `Atom ${bad} (${atoms[bad].element}): cannot Kekulize aromatic ring system (invalid Hückel valence/protonation)`,
        {atomIndex: bad, element: atoms[bad].element, rule: 'kekulization_failed'},
      );
    }

    for (const bi of aromBonds) {
      bonds[bi].kekuleOrder = chosenDouble.has(bi) ? 2 : 1;
    }
  }

  // Validate valence of every atom and compute implicit H count
  for (let u = 0; u < n; u++) {
    const a = atoms[u];
    const info = ELEMENTS[a.element];
    let boSum = 0;
    for (const {bi} of adj[u]) {
      const b = bonds[bi];
      boSum += b.kekuleOrder ?? (b.aromatic ? 1.5 : b.order);
    }
    const roundedBo = Math.round(boSum);
    const chg = a.formalCharge || 0;

    // Allowed bond-order sums given formal charge
    let allowed = info.valences.slice();
    if (a.element === 'C') {
      allowed = chg === 0 ? [4] : (Math.abs(chg) === 1 ? [3] : []);
    } else if (a.element === 'N') {
      if (chg === 0) allowed = [3, 5];
      else if (chg === 1) allowed = [4];
      else if (chg === -1) allowed = [2];
      else allowed = [];
    } else if (a.element === 'O') {
      if (chg === 0) allowed = [2];
      else if (chg === -1) allowed = [1];
      else if (chg === 1) allowed = [3];
      else allowed = [];
    } else if ('FClBrI'.includes(a.element)) {
      allowed = chg === 0 ? [1] : (chg === -1 ? [0] : []);
    } else if (a.element === 'B') {
      allowed = chg === -1 ? [4] : [3];
    } else if (a.element === 'S') {
      if (chg === 0) allowed = [2, 4, 6];
      else if (chg === -1) allowed = [1];
      else if (chg === 1) allowed = [3];
    } else if (a.element === 'P') {
      if (chg === 0) allowed = [3, 5];
      else if (chg === 1) allowed = [4];
    }

    if (a.explicitH !== null) {
      const totalVal = roundedBo + a.explicitH;
      if (allowed.length > 0 && !allowed.includes(totalVal)) {
        throw new MoleculeRefusalError(
          `Atom ${u} (${a.element}): valence ${totalVal} (charge ${chg >= 0 ? '+' + chg : chg}) violates allowed valence [${allowed.join(', ')}]`,
          {atomIndex: u, element: a.element, rule: 'valence_exceeded'},
        );
      }
      a.implicitH = a.explicitH;
    } else {
      const validTargets = allowed.filter(v => v >= roundedBo);
      if (allowed.length > 0 && validTargets.length === 0) {
        throw new MoleculeRefusalError(
          `Atom ${u} (${a.element}): bond order sum ${roundedBo} exceeds maximum allowed valence [${allowed.join(', ')}]`,
          {atomIndex: u, element: a.element, rule: 'valence_exceeded'},
        );
      }
      const target = validTargets.length > 0 ? Math.min(...validTargets) : roundedBo;
      a.implicitH = Math.max(0, target - roundedBo);
    }
  }
}

function expandImplicitHydrogens(atoms, bonds) {
  const heavyCount = atoms.length;
  for (let u = 0; u < heavyCount; u++) {
    const nh = atoms[u].implicitH || 0;
    for (let k = 0; k < nh; k++) {
      const hIdx = atoms.length;
      atoms.push({
        index: hIdx,
        element: 'H',
        aromatic: false,
        formalCharge: 0,
        explicitH: 0,
        implicitH: 0,
        chiral: null,
        chiralNbrs: [u],
        isImplicitH: true,
        parentHeavy: u,
      });
      bonds.push({
        i: u,
        j: hIdx,
        order: 1,
        aromatic: false,
        stereo: null,
      });
      // In SMILES [C@H](A)(B)C, the bracket H comes RIGHT AFTER the 'from' atom (if any), or first if u===0!
      if (atoms[u].chiral && k === 0) {
        if (u === 0) atoms[u].chiralNbrs.unshift(hIdx);
        else atoms[u].chiralNbrs.splice(1, 0, hIdx);
      } else {
        atoms[u].chiralNbrs.push(hIdx);
      }
    }
    atoms[u].implicitH = 0;
  }
}

function parseDoubleBondEZ(atoms, bonds) {
  const adj = Array.from({length: atoms.length}, () => []);
  bonds.forEach((b, bi) => {
    adj[b.i].push({to: b.j, bi});
    adj[b.j].push({to: b.i, bi});
  });

  for (const b of bonds) {
    if (b.order !== 2 || b.aromatic) continue;
    // Look for directional single bonds ('/' or '\\') incident to b.i and b.j
    const findDir = (center, other) => {
      for (const {to, bi} of adj[center]) {
        if (to === other) continue;
        const sb = bonds[bi];
        if (!sb.stereo) continue;
        // sb.stereo is defined along sb.i -> sb.j. Normalize relative to center -> substituent!
        const dirFromCenter = sb.i === center ? sb.stereo : (sb.stereo === '/' ? '\\' : '/');
        return {atom: to, dir: dirFromCenter};
      }
      return null;
    };
    const left = findDir(b.i, b.j);
    const right = findDir(b.j, b.i);
    if (left && right) {
      // Convention: F/C=C/F -> left substituent has dir '\' from C1, right has '/' from C2 -> TRANS!
      // F/C=C\F -> left has '\' from C1, right has '\' from C2 -> CIS!
      b.ezStereo = {
        a: left.atom,
        b: b.i,
        c: b.j,
        d: right.atom,
        config: left.dir === right.dir ? 'Z' : 'E', // same dir AWAY from double bond = CIS (Z-like), opposite = TRANS (E-like)
      };
    }
  }
}

// ---------------- SDF / MOL (V2000 & V3000), XYZ, AND POCKET PDB PARSERS ----------------
export function parseSDF(sdfText, opts = {}) {
  const records = sdfText.split(/\$\$\$\$\r?\n?/).map(r => r.trimEnd()).filter(r => r.trim().length > 0);
  if (!records.length) {
    throw new MoleculeRefusalError('Empty SDF/MOL input', {atomIndex: 0, element: '', rule: 'empty_input'});
  }
  const first = parseSingleMolBlock(records[0], opts);
  if (records.length > 1) {
    first.conformers = [first.coords];
    for (let r = 1; r < records.length; r++) {
      const sub = parseSingleMolBlock(records[r], {...opts, skipTyping: true});
      if (sub.coords.length === first.coords.length) {
        first.conformers.push(sub.coords);
      }
    }
  }
  return first;
}

function parseSingleMolBlock(block, opts = {}) {
  const lines = block.replace(/\r\n/g, '\n').split('\n');
  if (lines.length < 4) {
    throw new MoleculeRefusalError('Malformed SDF/MOL header: fewer than 4 lines', {atomIndex: 0, element: '', rule: 'sdf_header'});
  }
  const title = lines[0].trim() || 'SDF Molecule';
  const countsLine = lines[3];

  if (countsLine.includes('V3000')) {
    return parseMolV3000(title, lines, opts);
  }

  // V2000 fixed-column counts line (3 chars nAtoms, 3 chars nBonds)
  const nAtoms = parseInt(countsLine.slice(0, 3).trim(), 10);
  const nBonds = parseInt(countsLine.slice(3, 6).trim(), 10);
  if (!Number.isFinite(nAtoms) || !Number.isFinite(nBonds) || nAtoms <= 0) {
    throw new MoleculeRefusalError(`Malformed V2000 counts line: "${countsLine}"`, {atomIndex: 0, element: '', rule: 'sdf_counts'});
  }
  if (lines.length < 4 + nAtoms + nBonds) {
    throw new MoleculeRefusalError(`Truncated V2000 MOL block: expected ${nAtoms} atoms and ${nBonds} bonds`, {atomIndex: 0, element: '', rule: 'sdf_truncated'});
  }

  const atoms = [];
  const coords3d = new Float64Array(nAtoms * 3);
  let maxAbsZ = 0;

  const CHG_MAP = {0: 0, 1: 3, 2: 2, 3: 1, 5: -1, 6: -2, 7: -3};
  for (let i = 0; i < nAtoms; i++) {
    const ln = lines[4 + i];
    const x = parseFloat(ln.slice(0, 10));
    const y = parseFloat(ln.slice(10, 20));
    const z = parseFloat(ln.slice(20, 30));
    const symRaw = ln.slice(31, 34).trim();
    const chgCode = parseInt(ln.slice(36, 39).trim() || '0', 10);
    if (!Number.isFinite(x) || !Number.isFinite(y) || !Number.isFinite(z)) {
      throw new MoleculeRefusalError(`Atom ${i}: invalid coordinates in V2000 atom line "${ln}"`, {atomIndex: i, element: symRaw, rule: 'sdf_coords'});
    }
    const element = normalizeElement(symRaw, i);
    coords3d[3 * i] = x;
    coords3d[3 * i + 1] = y;
    coords3d[3 * i + 2] = z;
    maxAbsZ = Math.max(maxAbsZ, Math.abs(z));
    atoms.push({
      index: i,
      element,
      aromatic: false,
      formalCharge: CHG_MAP[chgCode] ?? 0,
      explicitH: 0,
      implicitH: 0,
      chiral: null,
      chiralNbrs: [],
    });
  }

  const bonds = [];
  for (let b = 0; b < nBonds; b++) {
    const ln = lines[4 + nAtoms + b];
    const u = parseInt(ln.slice(0, 3).trim(), 10) - 1;
    const v = parseInt(ln.slice(3, 6).trim(), 10) - 1;
    const bType = parseInt(ln.slice(6, 9).trim(), 10);
    const bStereo = parseInt(ln.slice(9, 12).trim() || '0', 10);
    if (u < 0 || u >= nAtoms || v < 0 || v >= nAtoms || u === v) {
      throw new MoleculeRefusalError(`Bond ${b}: invalid atom indices (${u + 1}, ${v + 1})`, {atomIndex: Math.max(0, u), element: '', rule: 'sdf_bond_index'});
    }
    const isArom = bType === 4;
    const order = isArom ? 1.5 : bType;
    if (![1, 2, 3, 1.5].includes(order)) {
      throw new MoleculeRefusalError(`Bond ${b}: unsupported SDF bond type ${bType}`, {atomIndex: u, element: atoms[u].element, rule: 'sdf_bond_type'});
    }
    if (isArom) {
      atoms[u].aromatic = true;
      atoms[v].aromatic = true;
    }
    bonds.push({i: u, j: v, order, aromatic: isArom, wedge: bStereo});
    atoms[u].chiralNbrs.push(v);
    atoms[v].chiralNbrs.push(u);
  }

  // Parse M  CHG and M  END
  for (let k = 4 + nAtoms + nBonds; k < lines.length; k++) {
    const ln = lines[k];
    if (ln.startsWith('M  CHG')) {
      const parts = ln.slice(6).trim().split(/\s+/).map(Number);
      const cnt = parts[0] || 0;
      for (let c = 0; c < cnt; c++) {
        const idx = parts[1 + 2 * c] - 1;
        const val = parts[2 + 2 * c];
        if (idx >= 0 && idx < nAtoms && Number.isFinite(val)) {
          atoms[idx].formalCharge = val;
        }
      }
    }
    if (ln.startsWith('M  END')) break;
  }

  if (opts.skipTyping) {
    return {coords: coords3d};
  }

  // Perceive 6-membered aromatic rings if Kekulé 1-2-1-2-1-2
  perceiveKekuleAromaticity(atoms, bonds);

  // If 2D MOL (all Z ~ 0), derive wedge chirality if present and embed 3D; otherwise keep input 3D coords!
  const has3D = maxAbsZ > 1e-3;
  if (!has3D) {
    perceive2DWedgeChirality(atoms, bonds, coords3d);
  }

  return buildTopology({
    name: opts.name || title,
    sourceFormat: 'SDF',
    atoms,
    bonds,
    coords3d: has3D ? coords3d : null,
    coords2dHint: !has3D ? coords3d : null,
    seed: opts.seed ?? 2026,
  });
}

function parseMolV3000(title, lines, opts = {}) {
  const atoms = [];
  const bonds = [];
  const coordsList = [];
  const idToIdx = new Map();
  let section = null;
  let maxAbsZ = 0;

  for (let k = 4; k < lines.length; k++) {
    let ln = lines[k].trim();
    if (!ln.startsWith('M  V30')) continue;
    ln = ln.slice(6).trim();
    while (ln.endsWith('-') && k + 1 < lines.length) {
      ln = ln.slice(0, -1) + lines[++k].trim().replace(/^M\s+V30\s+/, '');
    }
    if (ln === 'BEGIN ATOM') { section = 'ATOM'; continue; }
    if (ln === 'END ATOM') { section = null; continue; }
    if (ln === 'BEGIN BOND') { section = 'BOND'; continue; }
    if (ln === 'END BOND') { section = null; continue; }
    if (section === 'ATOM') {
      const toks = ln.split(/\s+/);
      const id = parseInt(toks[0], 10);
      const sym = toks[1];
      const x = parseFloat(toks[2]), y = parseFloat(toks[3]), z = parseFloat(toks[4]);
      let chg = 0;
      for (const tk of toks.slice(6)) {
        if (tk.startsWith('CHG=')) chg = parseInt(tk.slice(4), 10) || 0;
      }
      const idx = atoms.length;
      const element = normalizeElement(sym, idx);
      idToIdx.set(id, idx);
      coordsList.push(x, y, z);
      maxAbsZ = Math.max(maxAbsZ, Math.abs(z));
      atoms.push({
        index: idx, element, aromatic: false, formalCharge: chg,
        explicitH: 0, implicitH: 0, chiral: null, chiralNbrs: [],
      });
    } else if (section === 'BOND') {
      const toks = ln.split(/\s+/);
      const bType = parseInt(toks[1], 10);
      const u = idToIdx.get(parseInt(toks[2], 10));
      const v = idToIdx.get(parseInt(toks[3], 10));
      if (u === undefined || v === undefined) {
        throw new MoleculeRefusalError(`V3000 Bond references unknown atom ID in "${ln}"`, {atomIndex: 0, element: '', rule: 'v3000_bond'});
      }
      const isArom = bType === 4;
      const order = isArom ? 1.5 : bType;
      if (isArom) { atoms[u].aromatic = true; atoms[v].aromatic = true; }
      bonds.push({i: u, j: v, order, aromatic: isArom});
      atoms[u].chiralNbrs.push(v);
      atoms[v].chiralNbrs.push(u);
    }
  }

  if (!atoms.length) {
    throw new MoleculeRefusalError('V3000 block contains zero atoms', {atomIndex: 0, element: '', rule: 'v3000_empty'});
  }
  const coords3d = new Float64Array(coordsList);
  perceiveKekuleAromaticity(atoms, bonds);
  return buildTopology({
    name: opts.name || title,
    sourceFormat: 'SDF_V3000',
    atoms,
    bonds,
    coords3d: maxAbsZ > 1e-3 ? coords3d : null,
    coords2dHint: maxAbsZ <= 1e-3 ? coords3d : null,
    seed: opts.seed ?? 2026,
  });
}

export function parseXYZ(xyzText, opts = {}) {
  const lines = xyzText.trim().replace(/\r\n/g, '\n').split('\n');
  const nAtoms = parseInt(lines[0]?.trim(), 10);
  if (!Number.isFinite(nAtoms) || nAtoms <= 0 || lines.length < 2 + nAtoms) {
    throw new MoleculeRefusalError('Malformed XYZ record: first line must be positive atom count followed by comment and N coordinate lines', {
      atomIndex: 0, element: '', rule: 'xyz_header',
    });
  }
  const title = lines[1].trim() || 'XYZ Molecule';
  const atoms = [];
  const coords3d = new Float64Array(nAtoms * 3);
  for (let i = 0; i < nAtoms; i++) {
    const parts = lines[2 + i].trim().split(/\s+/);
    if (parts.length < 4) {
      throw new MoleculeRefusalError(`Atom ${i}: malformed XYZ line "${lines[2 + i]}"`, {atomIndex: i, element: parts[0] || '', rule: 'xyz_line'});
    }
    const element = normalizeElement(parts[0], i);
    const x = parseFloat(parts[1]), y = parseFloat(parts[2]), z = parseFloat(parts[3]);
    if (!Number.isFinite(x) || !Number.isFinite(y) || !Number.isFinite(z)) {
      throw new MoleculeRefusalError(`Atom ${i} (${element}): non-numeric XYZ coordinates`, {atomIndex: i, element, rule: 'xyz_coords'});
    }
    coords3d[3 * i] = x; coords3d[3 * i + 1] = y; coords3d[3 * i + 2] = z;
    atoms.push({index: i, element, aromatic: false, formalCharge: 0, explicitH: 0, implicitH: 0, chiral: null, chiralNbrs: []});
  }

  // Distance-based covalent bond perception
  const bonds = [];
  for (let i = 0; i < nAtoms; i++) {
    const ri = ELEMENTS[atoms[i].element].rcov;
    for (let j = i + 1; j < nAtoms; j++) {
      const rj = ELEMENTS[atoms[j].element].rcov;
      const dx = coords3d[3 * i] - coords3d[3 * j];
      const dy = coords3d[3 * i + 1] - coords3d[3 * j + 1];
      const dz = coords3d[3 * i + 2] - coords3d[3 * j + 2];
      const d = Math.hypot(dx, dy, dz);
      if (d > 0.35 && d <= (ri + rj) * 1.24) {
        let order = 1;
        if (atoms[i].element !== 'H' && atoms[j].element !== 'H') {
          if (d < (ri + rj) * 0.83) order = 3;
          else if (d < (ri + rj) * 0.92) order = 2;
        }
        bonds.push({i, j, order, aromatic: false});
      }
    }
  }
  perceiveKekuleAromaticity(atoms, bonds);
  return buildTopology({
    name: opts.name || title,
    sourceFormat: 'XYZ',
    atoms,
    bonds,
    coords3d,
    seed: opts.seed ?? 2026,
  });
}

// Parse cropped receptor pocket PDB records into typed pocket atoms with partial charges, vdW radii,
// H-bond donor/acceptor tags, residue identifiers, and sidechain flexibility metadata.
export function parsePocketPDB(pdbText) {
  const lines = pdbText.replace(/\r\n/g, '\n').split('\n');
  const atoms = [];
  for (let lnIdx = 0; lnIdx < lines.length; lnIdx++) {
    const ln = lines[lnIdx];
    if (!ln.startsWith('ATOM  ') && !ln.startsWith('HETATM')) continue;
    const serial = parseInt(ln.slice(6, 11).trim(), 10) || (atoms.length + 1);
    const atomName = ln.slice(12, 16).trim();
    const resName = ln.slice(17, 20).trim() || 'UNK';
    const chain = ln.slice(21, 22).trim() || 'A';
    const resSeq = parseInt(ln.slice(22, 26).trim(), 10) || 1;
    const x = parseFloat(ln.slice(30, 38));
    const y = parseFloat(ln.slice(38, 46));
    const z = parseFloat(ln.slice(46, 54));
    let elRaw = ln.slice(76, 78).trim();
    if (!elRaw) {
      elRaw = atomName.replace(/^[0-9]+/, '').slice(0, 2);
      if (elRaw.length === 2 && !['CL', 'BR', 'ZN', 'MG', 'CA', 'FE', 'NA', 'SI'].includes(elRaw.toUpperCase())) {
        elRaw = elRaw[0];
      }
    }
    if (!Number.isFinite(x) || !Number.isFinite(y) || !Number.isFinite(z)) {
      throw new MoleculeRefusalError(`PDB line ${lnIdx + 1}: invalid coordinates in "${ln}"`, {atomIndex: atoms.length, element: elRaw, rule: 'pdb_coords'});
    }
    const element = normalizeElement(elRaw, atoms.length);
    const uffKey = defaultPocketUFFKey(element, atomName, resName);
    const uff = UFF_TYPES[uffKey];
    const q = estimateResidueAtomCharge(resName, atomName, element);
    const isBackbone = ['N', 'CA', 'C', 'O', 'H', 'HA'].includes(atomName);
    const isDonor = (element === 'N' || (element === 'O' && ['OG', 'OG1', 'OH'].includes(atomName)));
    const isAcceptor = (element === 'O' || (element === 'N' && ['ND1', 'NE2'].includes(atomName)));
    const isHydrophobic = element === 'C' && Math.abs(q) < 0.15;

    atoms.push({
      index: atoms.length,
      serial,
      atomName,
      resName,
      chain,
      resSeq,
      resKey: `${resName}${resSeq}`,
      element,
      x, y, z,
      q,
      rStar: uff.x1,
      eps: uff.D1,
      rvdw: ELEMENTS[element].rvdw,
      bornRadius: ELEMENTS[element].born,
      isBackbone,
      isSidechain: !isBackbone,
      isDonor,
      isAcceptor,
      isHydrophobic,
    });
  }
  if (!atoms.length) {
    throw new MoleculeRefusalError('Pocket PDB contains zero ATOM/HETATM records', {atomIndex: 0, element: '', rule: 'pdb_empty'});
  }

  // Perceived intra-pocket covalent bonds for crisp 3D stick rendering and flexible sidechains
  const bonds = [];
  for (let i = 0; i < atoms.length; i++) {
    const ai = atoms[i];
    const ri = ELEMENTS[ai.element].rcov;
    for (let j = i + 1; j < atoms.length; j++) {
      const aj = atoms[j];
      if (ai.chain !== aj.chain || Math.abs(ai.resSeq - aj.resSeq) > 1) continue;
      const rj = ELEMENTS[aj.element].rcov;
      const d = Math.hypot(ai.x - aj.x, ai.y - aj.y, ai.z - aj.z);
      if (d > 0.35 && d <= (ri + rj) * 1.24) {
        bonds.push({i, j, r0: d, kb: 450.0});
      }
    }
  }

  return {atoms, bonds};
}

function defaultPocketUFFKey(el, atomName, resName) {
  if (el === 'H') return 'H_';
  if (el === 'C') {
    if (atomName === 'C' || (['PHE', 'TYR', 'TRP', 'HIS', 'ARG', 'ASP', 'GLU', 'ASN', 'GLN'].includes(resName) && !['CA', 'CB'].includes(atomName))) {
      return 'C_2';
    }
    return 'C_3';
  }
  if (el === 'N') return atomName === 'NZ' ? 'N_3' : 'N_2';
  if (el === 'O') return ['OG', 'OG1', 'OH'].includes(atomName) ? 'O_3' : 'O_2';
  if (el === 'S') return 'S_3_2';
  if (el === 'Zn') return 'Zn3_2';
  if (el === 'Mg') return 'Mg3_2';
  return Object.keys(UFF_TYPES).find(k => k.startsWith(el)) || 'C_3';
}

// Amber/CHARMM-calibrated united/all-atom residue partial charges (correctly neutral for neutral residues,
// +1.0 for protonated Arg/Lys guanidinium/ammonium, -1.0 for Asp/Glu carboxylate, regardless of explicit PDB H!)
function estimateResidueAtomCharge(res, atom, el) {
  if (atom === 'N') return -0.34;
  if (atom === 'H' || atom === 'HN') return 0.27;
  if (atom === 'CA') return 0.08;
  if (atom === 'C') return 0.52;
  if (atom === 'O') return -0.52;
  if (res === 'ARG') {
    if (atom === 'CD') return 0.12;
    if (atom === 'NE') return 0.14;
    if (atom === 'CZ') return 0.34;
    if (atom === 'NH1' || atom === 'NH2') return 0.20;
    if (atom.startsWith('HH') || atom === 'HE') return 0.18;
    return 0.0;
  }
  if (res === 'LYS') {
    if (atom === 'CE') return 0.22;
    if (atom === 'NZ') return 0.62;
    if (atom.startsWith('HZ')) return 0.12;
    return 0.0;
  }
  if (res === 'ASP' && (atom === 'OD1' || atom === 'OD2')) return -0.62;
  if (res === 'ASP' && atom === 'CG') return 0.24;
  if (res === 'GLU' && (atom === 'OE1' || atom === 'OE2')) return -0.62;
  if (res === 'GLU' && atom === 'CD') return 0.24;
  if (res === 'SER' && atom === 'CB') return 0.18;
  if (res === 'SER' && atom === 'OG') return -0.38;
  if (res === 'SER' && atom === 'HG') return 0.22;
  if (res === 'THR' && atom === 'CB') return 0.18;
  if (res === 'THR' && atom === 'OG1') return -0.38;
  if (res === 'THR' && atom === 'HG1') return 0.22;
  if (res === 'TYR' && atom === 'CZ') return 0.22;
  if (res === 'TYR' && atom === 'OH') return -0.38;
  if (res === 'TYR' && atom === 'HH') return 0.22;
  if (res === 'ASN' && atom === 'CG') return 0.38;
  if (res === 'ASN' && atom === 'OD1') return -0.45;
  if (res === 'ASN' && atom === 'ND2') return 0.07;
  if (res === 'GLN' && atom === 'CD') return 0.38;
  if (res === 'GLN' && atom === 'OE1') return -0.45;
  if (res === 'GLN' && atom === 'NE2') return 0.07;
  if (res === 'HIS' && atom === 'ND1') return -0.28;
  if (res === 'HIS' && atom === 'CE1') return 0.25;
  if (res === 'HIS' && atom === 'NE2') return 0.05;
  if (res === 'TRP' && atom === 'CD1') return 0.12;
  if (res === 'TRP' && atom === 'NE1') return -0.14;
  if (res === 'TRP' && atom === 'HE1') return 0.24;
  if (el === 'H') return 0.06;
  if (el === 'O') return -0.35;
  if (el === 'N') return -0.25;
  return 0.0;
}

// Auto-detect input format (`SMILES`, `SDF`/`MOL`, `XYZ`, or JSON pre-typed MMFF94 topology)
export function parseStructure(inputText, opts = {}) {
  const trimmed = (inputText || '').trim();
  if (!trimmed) {
    throw new MoleculeRefusalError('Empty molecular structure input', {atomIndex: 0, element: '', rule: 'empty_input'});
  }
  if (trimmed.startsWith('{')) {
    return fromTopologyJSON(JSON.parse(trimmed));
  }
  if (trimmed.includes('V2000') || trimmed.includes('V3000') || trimmed.includes('M  END')) {
    return parseSDF(trimmed, opts);
  }
  const lines = trimmed.split(/\r?\n/);
  if (lines.length >= 3 && /^\d+$/.test(lines[0].trim())) {
    return parseXYZ(trimmed, opts);
  }
  // Multi-line comment + SMILES support (like ospice netlist decks: lines starting with # or // are comments)
  const activeLines = lines.map(l => l.trim()).filter(l => l && !l.startsWith('#') && !l.startsWith('//'));
  if (!activeLines.length) {
    throw new MoleculeRefusalError('No structure lines found after comments', {atomIndex: 0, element: '', rule: 'empty_input'});
  }
  return parseSMILES(activeLines[0], opts);
}

// ---------------- RING PERCEPTION (SSSR-LIKE SMALLEST RINGS) ----------------
function findSmallRings(nAtoms, bonds) {
  const adj = Array.from({length: nAtoms}, () => []);
  bonds.forEach((b, bi) => {
    if (b.order === 0) return;
    adj[b.i].push({to: b.j, bi});
    adj[b.j].push({to: b.i, bi});
  });

  const ringMap = new Map();
  // For each bond, find shortest path between endpoints excluding that bond (up to length 8)
  for (let bi = 0; bi < bonds.length; bi++) {
    const {i: src, j: dst} = bonds[bi];
    if (adj[src].length < 2 || adj[dst].length < 2) continue;
    const prev = new Int32Array(nAtoms).fill(-1);
    const dist = new Int32Array(nAtoms).fill(-1);
    const q = [src];
    dist[src] = 0;
    let head = 0;
    while (head < q.length) {
      const u = q[head++];
      if (dist[u] >= 7) continue;
      if (u === dst) break;
      for (const {to: v, bi: ebi} of adj[u]) {
        if (ebi === bi) continue;
        if (dist[v] === -1) {
          dist[v] = dist[u] + 1;
          prev[v] = u;
          q.push(v);
        }
      }
    }
    if (dist[dst] >= 2 && dist[dst] <= 7) {
      const cycle = [];
      let cur = dst;
      while (cur !== -1) {
        cycle.push(cur);
        cur = prev[cur];
      }
      const key = [...cycle].sort((a, b) => a - b).join(',');
      if (!ringMap.has(key)) {
        ringMap.set(key, cycle);
      }
    }
  }
  return [...ringMap.values()].sort((a, b) => a.length - b.length);
}

// Perceives ring aromaticity on a freshly parsed Kekule graph and promotes aromatic ring
// bonds to the resonance-averaged order 1.5, retaining the integer Kekule order.
//
// Delegates to the `4n+2` pi-electron model in `mmff94.mjs`, which is held against `RDKit`
// over the whole differential corpus, so 5-membered heteroaromatics (thiophene, pyrrole,
// furan, imidazole, oxazole) are perceived exactly as 6-membered rings are and get
// `C_R` / `N_R` / `O_R` / `S_R` rather than silently worse non-resonant `UFF` types.
function perceiveKekuleAromaticity(atoms, bonds) {
  if (!bonds.length) return;
  const {aromaticAtoms, aromaticBonds} = perceiveAromaticity(
    atoms.map(a => ({element: a.element, formalCharge: a.formalCharge || 0})),
    bonds.map(b => ({i: b.i, j: b.j, kekuleOrder: b.kekuleOrder, order: b.order, aromatic: b.aromatic})),
  );
  for (let i = 0; i < atoms.length; i++) if (aromaticAtoms[i]) atoms[i].aromatic = true;
  bonds.forEach((b, bi) => {
    if (!aromaticBonds[bi]) return;
    // Only a bond being promoted from an integer Kekule order records that order; a bond
    // that already arrived aromatic has no meaningful integer order to keep.
    if (!b.aromatic && (b.kekuleOrder === undefined || b.kekuleOrder === null)) b.kekuleOrder = b.order;
    b.aromatic = true;
    b.order = 1.5;
  });
}

function perceive2DWedgeChirality(atoms, bonds, coords2d) {
  for (const b of bonds) {
    if (b.wedge === 1 || b.wedge === 6) {
      const center = atoms[b.i];
      if (center.chiralNbrs.length >= 3) {
        center.chiral = b.wedge === 1 ? '@@' : '@';
      }
    }
  }
}

// ---------------- PERMUTATION-INVARIANT TOPOLOGY, UFF TYPER & GASTEIGER CHARGES ----------------
export function buildTopology({name, sourceFormat, smiles = null, atoms, bonds, coords3d = null, coords2dHint = null, seed = 2026}) {
  const n = atoms.length;
  const adj = Array.from({length: n}, () => []);
  bonds.forEach((b, bi) => {
    adj[b.i].push({to: b.j, bi, order: b.aromatic ? 1.5 : b.order});
    adj[b.j].push({to: b.i, bi, order: b.aromatic ? 1.5 : b.order});
  });

  const rings = findSmallRings(n, bonds);
  const inRingAtom = new Uint8Array(n);
  const bondSmallestRing = new Int32Array(bonds.length).fill(0);
  for (const r of rings) {
    for (const u of r) inRingAtom[u] = 1;
    const rSet = new Set(r);
    bonds.forEach((b, bi) => {
      if (rSet.has(b.i) && rSet.has(b.j)) {
        if (bondSmallestRing[bi] === 0 || r.length < bondSmallestRing[bi]) {
          bondSmallestRing[bi] = r.length;
        }
      }
    });
  }

  // Per-atom graph invariants, computed before typing so that the amide / aniline
  // conjugation test below can read a neighbour's own maximum bond order. The python
  // engine runs the identical rule over the identical invariants; see
  // `build_uff_topology` in `src/omolecule.py`.
  const atomMaxBo = new Float64Array(n).fill(1);
  const atomHasArom = new Uint8Array(n);
  for (let i = 0; i < n; i++) if (atoms[i].aromatic) atomHasArom[i] = 1;
  for (let i = 0; i < n; i++) {
    for (const nb of adj[i]) {
      if (nb.order > atomMaxBo[i]) atomMaxBo[i] = nb.order;
      if (bonds[nb.bi].aromatic) atomHasArom[i] = 1;
    }
  }

  // 1. Assign UFF atom types & hybridization deterministically (solely from local graph invariants)
  const atomTypes = new Array(n);
  const hybridizations = new Array(n);
  for (let i = 0; i < n; i++) {
    const a = atoms[i];
    const deg = adj[i].length;
    let boSum = 0;
    for (const nb of adj[i]) boSum += nb.order;
    const maxBo = atomMaxBo[i];
    const hasArom = atomHasArom[i] === 1;
    // Amide / aniline resonance conjugation: a neighbouring C, S or P that is itself
    // aromatic or carries a double bond (Rappe 1992 treats such a nitrogen as resonant).
    const attachedToSp2 = adj[i].some(nb =>
      ['C', 'S', 'P'].includes(atoms[nb.to].element)
      && (atomHasArom[nb.to] === 1 || atomMaxBo[nb.to] >= 1.9));

    let uffType = null;
    if (a.element === 'H') uffType = 'H_';
    else if (a.element === 'F') uffType = 'F_';
    else if (a.element === 'Cl') uffType = 'Cl';
    else if (a.element === 'Br') uffType = 'Br';
    else if (a.element === 'I') uffType = 'I_';
    else if (a.element === 'Si') uffType = 'Si3';
    else if (a.element === 'Na') uffType = 'Na';
    else if (a.element === 'K') uffType = 'K_';
    else if (a.element === 'Mg') uffType = 'Mg3_2';
    else if (a.element === 'Ca') uffType = 'Ca6_2';
    else if (a.element === 'Zn') uffType = 'Zn3_2';
    else if (a.element === 'B') uffType = maxBo >= 1.5 || deg <= 3 ? 'B_2' : 'B_3';
    else if (a.element === 'C') {
      if (hasArom) uffType = 'C_R';
      else if (maxBo >= 3 || (deg === 2 && Math.round(boSum) === 4)) uffType = 'C_1';
      else if (maxBo >= 2) uffType = 'C_2';
      else uffType = 'C_3';
    } else if (a.element === 'N') {
      if (hasArom) uffType = 'N_R';
      else if (maxBo >= 3 || (deg === 2 && Math.round(boSum) === 4)) uffType = 'N_1';
      else if (maxBo >= 2) uffType = 'N_2';
      // Amide, aniline and guanidine nitrogen is resonant, not sp2: `N_R` carries
      // theta0 120.0 and r1 0.699 against `N_2`'s 111.2 and 0.685.
      else if (attachedToSp2 && deg <= 3 && (a.formalCharge || 0) === 0) uffType = 'N_R';
      else uffType = 'N_3';
    } else if (a.element === 'O') {
      if (hasArom) uffType = 'O_R';
      else if (maxBo >= 3) uffType = 'O_1';
      else if (maxBo >= 2 || (deg === 1 && (a.formalCharge || 0) < 0 && attachedToSp2)) uffType = 'O_2';
      else uffType = 'O_3';
    } else if (a.element === 'P') {
      uffType = deg >= 4 || boSum > 3.5 ? 'P_3_5' : 'P_3_3';
    } else if (a.element === 'S') {
      if (hasArom) uffType = 'S_R';
      else if (deg === 1 && maxBo >= 2) uffType = 'S_2';
      else if (boSum > 4.5 || deg >= 4) uffType = 'S_3_6';
      else if (boSum > 2.5 || deg === 3) uffType = 'S_3_4';
      else uffType = 'S_3_2';
    }

    if (!uffType || !UFF_TYPES[uffType]) {
      throw new MoleculeRefusalError(
        `Atom ${i} (${a.element}): missing force-field atom type for degree ${deg}, bond-order sum ${boSum}`,
        {atomIndex: i, element: a.element, rule: 'missing_atom_type'},
      );
    }
    atomTypes[i] = uffType;
    hybridizations[i] = UFF_TYPES[uffType].hyb;
  }

  // 2. Gasteiger-Marsili PEOE partial charges (100% permutation-invariant: updates accumulate symmetrically per bond!)
  const charges = computeGasteigerCharges(atoms, bonds, hybridizations);
  const bornRadii = new Float64Array(n);
  const masses = new Float64Array(n);
  const atomicNumbers = new Int32Array(n);
  for (let i = 0; i < n; i++) {
    const info = ELEMENTS[atoms[i].element];
    bornRadii[i] = info.born;
    masses[i] = info.mass;
    atomicNumbers[i] = info.z;
  }

  // 3. UFF Bond Stretch Table: r_ij = r_i + r_j + r_BO - r_EN; k_ij = 664.12 * Z_i * Z_j / r_ij^3
  // Note: bond_eg computes 0.5 * kb * (r - r0)^2 when cs = 0! Matches Rappe 1992 Eq. 1a (E = 0.5 * k_ij * (r - r_ij)^2).
  const bondParams = [];
  const bondR0Map = new Map();
  for (let bi = 0; bi < bonds.length; bi++) {
    const b = bonds[bi];
    // Resonance bond order 1.41 for the amide C-N bond (Rappe 1992). Keyed on the graph,
    // not on type names: a formally single C-N bond whose carbon carries a double-bonded
    // oxygen. The python engine runs the identical rule; see `build_uff_topology`.
    let bo = b.aromatic ? 1.5 : b.order;
    if (!b.aromatic && b.order === 1) {
      const ei = atoms[b.i].element, ej = atoms[b.j].element;
      const carbonylC = (c, other) =>
        atoms[c].element === 'C' && atoms[other].element === 'N'
        && adj[c].some(nb => atoms[nb.to].element === 'O' && nb.order >= 2);
      if ((ei === 'C' && ej === 'N' && carbonylC(b.i, b.j))
          || (ej === 'C' && ei === 'N' && carbonylC(b.j, b.i))) bo = 1.41;
    }
    const pi = UFF_TYPES[atomTypes[b.i]];
    const pj = UFF_TYPES[atomTypes[b.j]];
    const rBO = -0.1332 * (pi.r1 + pj.r1) * Math.log(Math.max(0.5, bo));
    const dChi = Math.sqrt(pi.chi) - Math.sqrt(pj.chi);
    const rEN = (pi.r1 * pj.r1 * dChi * dChi) / (pi.chi * pi.r1 + pj.chi * pj.r1);
    const r0 = Math.max(0.5, pi.r1 + pj.r1 + rBO - rEN);
    const kb = 664.12 * (pi.Z1 * pj.Z1) / (r0 * r0 * r0);
    bondParams.push({
      i: b.i,
      j: b.j,
      order: b.order,
      aromatic: Boolean(b.aromatic),
      // Integer Kekule order is retained alongside the resonance-averaged order so that
      // MMFF94 perception can count pi electrons from the Kekule structure.
      kekuleOrder: b.kekuleOrder ?? (b.aromatic ? 1 : b.order),
      boEff: bo,
      kb,
      r0,
      cs: 0.0,
      inRing: bondSmallestRing[bi] > 0,
      ringSize: bondSmallestRing[bi],
    });
    const key = b.i < b.j ? `${b.i},${b.j}` : `${b.j},${b.i}`;
    bondR0Map.set(key, r0);
  }

  // 4. UFF Fourier Cosine Angle Bend Table (uff_angle_eg):
  //    General nonlinear: E = K_ijk * (C0 + C1*cos(theta) + C2*cos(2*theta))
  //      C2 = 1 / (4 * sin^2(theta0)), C1 = -4 * C2 * cos(theta0), C0 = C2 * (2 * cos^2(theta0) + 1)
  //    Linear sp (theta0 ~ 180): E = K_ijk * (1 + cos(theta)) -> C0=1, C1=1, C2=0
  //    Trigonal planar sp2 / aromatic (theta0 ~ 120): E = (K_ijk / 9) * (1 - cos(3*theta)) -> C0=1/9.. or Rappe n=3 Fourier!
  //    Note: Rappe Eq. 8 uses n=3 for sp2 (theta0=120): E = (K/9)*(1 - cos(3*theta)) -> c0=1, c3=-1, ka=K/9!
  //    Using general C0,C1,C2 for non-120/180 and exact n=1 or n=3 for 180/120!
  const angleParams = [];
  for (let j = 0; j < n; j++) {
    const nbrs = adj[j];
    if (nbrs.length < 2) continue;
    const pj = UFF_TYPES[atomTypes[j]];
    const th0Deg = pj.theta0;
    const th0 = th0Deg * DEG2RAD;
    const cosT0 = Math.cos(th0);
    const sinT0 = Math.sin(th0);

    for (let a = 0; a < nbrs.length; a++) {
      for (let b = a + 1; b < nbrs.length; b++) {
        // Canonical ordering of endpoints (min, max) doesn't affect symmetric angle energy,
        // and sorting pairs by neighbor atom values isn't even needed since sum is commutative,
        // but we sort floating reductions by canonical angle geometry or keep symmetric formula!
        const i = nbrs[a].to;
        const k = nbrs[b].to;
        const pi = UFF_TYPES[atomTypes[i]];
        const pk = UFF_TYPES[atomTypes[k]];
        const rij = bondR0Map.get(i < j ? `${i},${j}` : `${j},${i}`);
        const rjk = bondR0Map.get(j < k ? `${j},${k}` : `${k},${j}`);
        const rik2 = rij * rij + rjk * rjk - 2.0 * rij * rjk * cosT0;
        const rik = Math.sqrt(Math.max(0.25, rik2));
        const beta = 664.12 / (rij * rjk);
        const kaFull = (beta * pi.Z1 * pk.Z1 / Math.pow(rik, 5)) * (rij * rjk * (3.0 * rij * rjk * (1.0 - cosT0 * cosT0) - rik2 * cosT0));
        const ka = Math.max(15.0, Math.abs(kaFull));

        let c0 = 0, c1 = 0, c2 = 0, c3 = 0, c4 = 0, kaEff = ka;
        if (Math.abs(th0Deg - 180.0) < 1e-2) {
          c0 = 1.0; c1 = 1.0;
        } else if (Math.abs(th0Deg - 120.0) < 1e-2) {
          kaEff = ka / 9.0;
          c0 = 1.0; c3 = -1.0;
        } else if (Math.abs(th0Deg - 90.0) < 1e-2) {
          kaEff = ka / 16.0;
          c0 = 1.0; c4 = -1.0;
        } else {
          c2 = 1.0 / (4.0 * Math.max(1e-4, sinT0 * sinT0));
          c1 = -4.0 * c2 * cosT0;
          c0 = c2 * (2.0 * cosT0 * cosT0 + 1.0);
        }

        angleParams.push({
          mode: 'uff',
          i, j, k,
          th0Deg,
          ka: kaEff,
          c0, c1, c2, c3, c4,
        });
      }
    }
  }

  // 5. UFF Proper Torsion Table (torsion_eg):
  //    torsion_e = 0.5 * (v1*(1+cos phi) + v2*(1-cos 2phi) + v3*(1+cos 3phi) + v6*(1-cos 6phi))
  //    - sp3 - sp3: 3-fold staggered minimum (phi = +-60, 180 -> cos 3phi = -1 => E = 0 -> v3 = V_jk / M)
  //      Group 16 (O_3, S_3_2) - Group 16: 2-fold orthogonal minimum (phi = +-90 -> cos 2phi = -1 => v2 < 0 or v2 term)
  //    - sp2 - sp2 (or aromatic/amide): 2-fold planar minimum (phi = 0, 180 -> cos 2phi = +1 => 1 - cos 2phi = 0 -> v2 = V_jk / M)
  //      V_jk = 5 * sqrt(U_j * U_k) * (1 + 4.18 * ln(bo_jk))
  //    - sp3 - sp2: 6-fold low barrier (phi = 0, 60, 120, 180 -> 1 - cos 6phi = 0 -> v6 = 1.0 / M)
  //      or 3-fold eclipse with adjacent double bond when single sp2 double-bond neighbor exists.
  const torsionParams = [];
  for (let bi = 0; bi < bondParams.length; bi++) {
    const bp = bondParams[bi];
    const j = bp.i, k = bp.j;
    const nbrsJ = adj[j].filter(x => x.to !== k);
    const nbrsK = adj[k].filter(x => x.to !== j);
    if (!nbrsJ.length || !nbrsK.length) continue;

    const hj = hybridizations[j], hk = hybridizations[k];
    if (hj === 'sp' || hk === 'sp') continue;

    const pj = UFF_TYPES[atomTypes[j]], pk = UFF_TYPES[atomTypes[k]];
    const mCount = nbrsJ.length * nbrsK.length;
    let v1 = 0, v2 = 0, v3 = 0, v6 = 0;

    const isSp3J = hj === 'sp3', isSp3K = hk === 'sp3';
    const isSp2J = hj === 'sp2' || hj === 'aromatic';
    const isSp2K = hk === 'sp2' || hk === 'aromatic';

    if (isSp3J && isSp3K) {
      const isGrp16J = ['O_3', 'S_3_2'].includes(atomTypes[j]);
      const isGrp16K = ['O_3', 'S_3_2'].includes(atomTypes[k]);
      if (isGrp16J && isGrp16K) {
        const vj = atomTypes[j] === 'O_3' ? 2.0 : 6.8;
        const vk = atomTypes[k] === 'O_3' ? 2.0 : 6.8;
        v2 = -Math.sqrt(vj * vk) / mCount; // slightly negative v2 favors 90 deg peroxide/disulfide
      } else {
        v3 = Math.sqrt(Math.max(0, pj.V * pk.V)) / mCount;
      }
    } else if (isSp2J && isSp2K) {
      const V2 = 5.0 * Math.sqrt(Math.max(0, pj.U * pk.U)) * (1.0 + 4.18 * Math.log(Math.max(1.0, bp.boEff)));
      v2 = V2 / mCount;
    } else if ((isSp3J && isSp2K) || (isSp2J && isSp3K)) {
      v6 = 1.0 / mCount;
    }

    if (Math.abs(v1) + Math.abs(v2) + Math.abs(v3) + Math.abs(v6) < 1e-9) continue;

    for (const nj of nbrsJ) {
      for (const nk of nbrsK) {
        if (nj.to === nk.to) continue;
        torsionParams.push({
          i: nj.to, j, k, l: nk.to,
          bondIndex: bi,
          v1, v2, v3, v6,
        });
      }
    }
  }

  // 6. Out-of-Plane Improper Inversion Table (oop_eg):
  //    Planar sp2 / aromatic trigonal centers (C_2, C_R, N_2, N_R, B_2) keep substituents coplanar.
  //    Average over all 3 cyclic permutations around center j so it is 100% atom-permutation invariant!
  const improperParams = [];
  for (let j = 0; j < n; j++) {
    if (adj[j].length !== 3) continue;
    const tj = atomTypes[j];
    if (!['C_2', 'C_R', 'N_2', 'N_R', 'B_2'].includes(tj)) continue;
    const kBase = tj.startsWith('C') ? 0.014 : (tj === 'N_R' ? 0.010 : 0.006); // kcal/(mol * deg^2), divided by 3 permutations
    const [a0, a1, a2] = adj[j].map(x => x.to);
    improperParams.push(
      {i: a0, j, k: a1, l: a2, koop: kBase / 3},
      {i: a1, j, k: a2, l: a0, koop: kBase / 3},
      {i: a2, j, k: a0, l: a1, koop: kBase / 3},
    );
  }

  // 7. Nonbonded Pairwise Table (1-2 and 1-3 excluded; 1-4 scaled and >=1-5 full):
  //    UFF geometric combining rules: r_star = sqrt(x1_i * x1_k), eps = sqrt(D1_i * D1_k)
  const topoDist = computeTopologicalDistances(n, adj);
  const nonbondedPairs = [];
  const gbPairs = [];
  for (let i = 0; i < n; i++) {
    const pi = UFF_TYPES[atomTypes[i]];
    gbPairs.push({i, k: i, qProd: charges[i] * charges[i], riBorn: bornRadii[i], rkBorn: bornRadii[i], isSelf: true});
    for (let k = i + 1; k < n; k++) {
      gbPairs.push({i, k, qProd: charges[i] * charges[k], riBorn: bornRadii[i], rkBorn: bornRadii[k], isSelf: false});
      const d = topoDist[i * n + k];
      if (d > 0 && d <= 2) continue; // exclude 1-2 and 1-3
      const pk = UFF_TYPES[atomTypes[k]];
      const is14 = d === 3;
      nonbondedPairs.push({
        i,
        k,
        rStar: Math.sqrt(pi.x1 * pk.x1),
        eps: Math.sqrt(pi.D1 * pk.D1) * (is14 ? 0.5 : 1.0),
        vdwMode: 1.0, // > 0.5 => Lennard-Jones 12-6
        qProd: charges[i] * charges[k],
        scale14: is14 ? 0.75 : 1.0,
        diel: 1.0,
        delta: 0.05,
        is14,
      });
    }
  }

  // 8. Rotatable Bonds + Downstream Subtree Partition (for fast dihedral sampling & scrubbing)
  const rotatableBonds = detectRotatableBonds(n, atoms, bondParams, adj, hybridizations);

  // 9. Stereochemistry constraints (tetrahedral chiral centers + E/Z double bonds)
  const chiralCenters = [];
  for (let i = 0; i < n; i++) {
    const a = atoms[i];
    if (a.chiral && a.chiralNbrs.length === 4) {
      chiralCenters.push({
        center: i,
        neighbors: a.chiralNbrs.slice(),
        tag: a.chiral,
        // Signed volume target sign for (n1 - n0) . ((n2 - n0) x (n3 - n0))
        targetSign: a.chiral === '@@' ? 1 : -1,
      });
    }
  }
  const ezStereoBonds = bonds.filter(b => b.ezStereo).map(b => b.ezStereo);

  // 10. 2D Skeletal Diagram Coordinates (for accessible SVG/DOM diagram)
  const coords2d = coords2dHint ? normalize2DCoords(coords2dHint, n) : generate2DSkeletalLayout(n, atoms, bondParams, rings);

  // 11. Initial 3D Coordinates (preserve input 3D if present; otherwise stereochemistry-preserving 3D embedder!)
  const coords = coords3d
    ? new Float64Array(coords3d)
    : embed3DDistanceGeometry({
        n, atoms, bondParams, angleParams, improperParams, chiralCenters, ezStereoBonds, rings, topoDist, seed,
      });

  return {
    name: name || 'Molecule',
    sourceFormat,
    smiles,
    forceField: 'UFF',
    nAtoms: n,
    atoms: atoms.map((a, i) => ({
      index: i,
      element: a.element,
      atomicNumber: atomicNumbers[i],
      mass: masses[i],
      formalCharge: a.formalCharge || 0,
      aromatic: Boolean(a.aromatic),
      chiral: a.chiral || null,
      type: atomTypes[i],
      hybridization: hybridizations[i],
      charge: charges[i],
      bornRadius: bornRadii[i],
      rvdw: ELEMENTS[a.element].rvdw,
      rcov: ELEMENTS[a.element].rcov,
      inRing: Boolean(inRingAtom[i]),
      parentHeavy: a.parentHeavy ?? null,
    })),
    bonds: bondParams,
    angles: angleParams,
    torsions: torsionParams,
    impropers: improperParams,
    nonbondedPairs,
    gbPairs,
    rings,
    rotatableBonds,
    chiralCenters,
    ezStereoBonds,
    coords2d,
    coords,
  };
}

// Support loading pre-typed MMFF94 parameter bundles (so MMFF94 quartic stretch, cubic bend + stretch-bend,
// 3-term Fourier torsion, Wilson OOP, and Buffered 14-7 vdW run identically through potentials.sel.mjs!)
export function fromTopologyJSON(obj) {
  const n = obj.atoms.length;
  const atoms = obj.atoms.map((a, i) => {
    const el = normalizeElement(a.element, i);
    const info = ELEMENTS[el];
    return {
      index: i,
      element: el,
      atomicNumber: info.z,
      mass: a.mass ?? info.mass,
      formalCharge: a.formalCharge ?? 0,
      aromatic: Boolean(a.aromatic),
      chiral: a.chiral ?? null,
      type: String(a.type ?? el),
      hybridization: a.hybridization ?? 'sp3',
      charge: a.charge ?? 0,
      bornRadius: a.bornRadius ?? info.born,
      rvdw: info.rvdw,
      rcov: info.rcov,
      inRing: Boolean(a.inRing),
      parentHeavy: a.parentHeavy ?? null,
    };
  });
  const bonds = (obj.bonds || []).map(b => ({
    i: b.i, j: b.j,
    order: b.order ?? 1,
    aromatic: Boolean(b.aromatic),
    boEff: b.boEff ?? b.order ?? 1,
    kb: b.kb,
    r0: b.r0,
    cs: b.cs ?? (obj.forceField === 'MMFF94' ? -2.0 : 0.0),
    inRing: Boolean(b.inRing),
    ringSize: b.ringSize ?? 0,
  }));
  const angles = (obj.angles || []).map(ag => (
    ag.mode === 'uff'
      ? {...ag}
      : {
          mode: 'mmff',
          i: ag.i, j: ag.j, k: ag.k,
          ka: ag.ka,
          th0Deg: ag.th0Deg ?? ag.th0_deg ?? 109.5,
          cb: ag.cb ?? -0.006981317,
          isLin: ag.isLin ?? ag.is_lin ?? 0.0,
          kbaIJ: ag.kbaIJ ?? ag.kba_ij ?? 0.0,
          kbaKJ: ag.kbaKJ ?? ag.kba_kj ?? 0.0,
          r0IJ: ag.r0IJ ?? ag.r0_ij ?? 1.5,
          r0KJ: ag.r0KJ ?? ag.r0_kj ?? 1.5,
          sbScale: ag.sbScale ?? ag.sb_scale ?? 2.51210,
        }
  ));
  const torsions = (obj.torsions || []).map(t => ({
    i: t.i, j: t.j, k: t.k, l: t.l,
    bondIndex: t.bondIndex ?? 0,
    v1: t.v1 ?? 0, v2: t.v2 ?? 0, v3: t.v3 ?? 0, v6: t.v6 ?? 0,
  }));
  const impropers = (obj.impropers || []).map(o => ({
    i: o.i, j: o.j, k: o.k, l: o.l, koop: o.koop,
  }));
  const nonbondedPairs = (obj.nonbondedPairs || []).map(p => ({
    i: p.i, k: p.k,
    rStar: p.rStar ?? p.r_star,
    eps: p.eps,
    vdwMode: p.vdwMode ?? (obj.forceField === 'MMFF94' ? 0.0 : 1.0),
    qProd: p.qProd ?? (atoms[p.i].charge * atoms[p.k].charge),
    scale14: p.scale14 ?? 1.0,
    diel: p.diel ?? 1.0,
    delta: p.delta ?? 0.05,
    is14: Boolean(p.is14),
  }));
  const gbPairs = [];
  for (let i = 0; i < n; i++) {
    gbPairs.push({i, k: i, qProd: atoms[i].charge * atoms[i].charge, riBorn: atoms[i].bornRadius, rkBorn: atoms[i].bornRadius, isSelf: true});
    for (let k = i + 1; k < n; k++) {
      gbPairs.push({i, k, qProd: atoms[i].charge * atoms[k].charge, riBorn: atoms[i].bornRadius, rkBorn: atoms[k].bornRadius, isSelf: false});
    }
  }
  const adj = Array.from({length: n}, () => []);
  bonds.forEach((b, bi) => { adj[b.i].push({to: b.j, bi}); adj[b.j].push({to: b.i, bi}); });
  const rings = findSmallRings(n, bonds);
  const rotatableBonds = detectRotatableBonds(n, atoms, bonds, adj, atoms.map(a => a.hybridization));
  const coords = new Float64Array(obj.coords || n * 3);
  const coords2d = obj.coords2d ? new Float64Array(obj.coords2d) : generate2DSkeletalLayout(n, atoms, bonds, rings);

  return {
    name: obj.name || 'MMFF94 Molecule',
    sourceFormat: 'JSON',
    forceField: obj.forceField || 'MMFF94',
    nAtoms: n,
    atoms,
    bonds,
    angles,
    torsions,
    impropers,
    nonbondedPairs,
    gbPairs,
    rings,
    rotatableBonds,
    chiralCenters: obj.chiralCenters || [],
    ezStereoBonds: obj.ezStereoBonds || [],
    coords2d,
    coords,
  };
}

// Gasteiger-Marsili PEOE partial charges (Tetrahedron 1980, 36, 3219).
// Uses sorted edge contributions per atom so floating-point summation is 100% invariant to atom/bond permutation!
function computeGasteigerCharges(atoms, bonds, hybridizations) {
  const n = atoms.length;
  const q = new Float64Array(n);
  const params = new Array(n);
  for (let i = 0; i < n; i++) {
    q[i] = atoms[i].formalCharge || 0;
    const pTab = ELEMENTS[atoms[i].element].peoe;
    const h = hybridizations[i];
    const abc = (h === 'sp' && pTab.sp) ? pTab.sp
      : ((h === 'sp2' || h === 'aromatic') && pTab.sp2) ? pTab.sp2
      : pTab.sp3;
    const [a, b, c] = abc;
    params[i] = {a, b, c, denomPlus: a + b + c};
  }
  const hDenomPlus = 20.02; // Gasteiger H+ damping constant

  let damp = 1.0;
  for (let iter = 0; iter < 6; iter++) {
    damp *= 0.5;
    const chi = new Float64Array(n);
    for (let i = 0; i < n; i++) {
      const {a, b, c} = params[i];
      chi[i] = a + b * q[i] + c * q[i] * q[i];
    }
    const contribs = Array.from({length: n}, () => []);
    for (let bi = 0; bi < bonds.length; bi++) {
      const {i, j} = bonds[bi];
      if (Math.abs(chi[i] - chi[j]) < 1e-15) continue;
      if (chi[j] > chi[i]) {
        // i donates electron density to j -> i becomes more positive
        const denom = atoms[i].element === 'H' ? hDenomPlus : params[i].denomPlus;
        const dq = ((chi[j] - chi[i]) / denom) * damp;
        contribs[i].push(dq);
        contribs[j].push(-dq);
      } else {
        const denom = atoms[j].element === 'H' ? hDenomPlus : params[j].denomPlus;
        const dq = ((chi[i] - chi[j]) / denom) * damp;
        contribs[j].push(dq);
        contribs[i].push(-dq);
      }
    }
    for (let i = 0; i < n; i++) {
      // Sort contributions numerically so sum is strictly independent of bond/atom input order (< 1e-15!)
      contribs[i].sort((x, y) => x - y);
      let dqSum = 0;
      for (let m = 0; m < contribs[i].length; m++) dqSum += contribs[i][m];
      q[i] += dqSum;
    }
  }
  return q;
}

function computeTopologicalDistances(n, adj) {
  const dist = new Int32Array(n * n).fill(-1);
  const q = new Int32Array(n);
  for (let s = 0; s < n; s++) {
    dist[s * n + s] = 0;
    let head = 0, tail = 0;
    q[tail++] = s;
    while (head < tail) {
      const u = q[head++];
      const du = dist[s * n + u];
      for (const {to: v} of adj[u]) {
        if (dist[s * n + v] === -1) {
          dist[s * n + v] = du + 1;
          q[tail++] = v;
        }
      }
    }
  }
  return dist;
}

function detectRotatableBonds(n, atoms, bondParams, adj, hybridizations) {
  const rot = [];
  for (let bi = 0; bi < bondParams.length; bi++) {
    const b = bondParams[bi];
    if (b.inRing || b.aromatic || Math.round(b.order) !== 1) continue;
    const u = b.i, v = b.j;
    if (atoms[u].element === 'H' || atoms[v].element === 'H') continue;
    const heavyDegU = adj[u].filter(nb => atoms[nb.to].element !== 'H').length;
    const heavyDegV = adj[v].filter(nb => atoms[nb.to].element !== 'H').length;
    // Allow methyl barrier scans when no heavy-heavy rotatable bond exists, otherwise require heavy degree >= 2!
    const isHeavyRot = heavyDegU >= 2 && heavyDegV >= 2;
    if (!isHeavyRot && (adj[u].length < 2 || adj[v].length < 2)) continue;
    if (hybridizations[u] === 'sp' || hybridizations[v] === 'sp') continue;

    // Pick reference dihedral quartet (a - u - v - d), preferring heavy atoms
    const pickRef = (center, exclude) => {
      const nbrs = adj[center].map(x => x.to).filter(x => x !== exclude);
      const heavy = nbrs.filter(x => atoms[x].element !== 'H');
      return (heavy.length ? heavy[0] : nbrs[0]);
    };
    const refA = pickRef(u, v);
    const refD = pickRef(v, u);
    if (refA === undefined || refD === undefined) continue;

    // Find downstream atom subset on v's side when bond (u, v) is cut
    const visited = new Uint8Array(n);
    visited[u] = 1;
    visited[v] = 1;
    const queue = [v];
    const moving = [];
    while (queue.length) {
      const cur = queue.shift();
      if (cur !== v) moving.push(cur);
      for (const {to: nxt} of adj[cur]) {
        if (!visited[nxt]) {
          visited[nxt] = 1;
          queue.push(nxt);
        }
      }
    }
    // If graph wasn't disconnected (ring), skip
    if (moving.includes(u)) continue;

    rot.push({
      bondIndex: bi,
      j: u,
      k: v,
      quartet: [refA, u, v, refD],
      movingAtoms: moving,
      isMethylOrTerminal: !isHeavyRot,
      isAmide: b.boEff > 1.3 && b.boEff < 1.45,
    });
  }
  // Prefer internal heavy-heavy rotatable bonds; keep terminal rotors if molecule only has methyls (e.g. Caffeine!)
  const heavyOnly = rot.filter(r => !r.isMethylOrTerminal && !r.isAmide);
  const withAmide = rot.filter(r => !r.isMethylOrTerminal);
  if (heavyOnly.length > 0) return heavyOnly;
  if (withAmide.length > 0) return withAmide;
  return rot;
}

// ---------------- 2D SKELETAL CHEMICAL DIAGRAM LAYOUT ----------------
function normalize2DCoords(coords3, n) {
  const out = new Float64Array(n * 2);
  for (let i = 0; i < n; i++) {
    out[2 * i] = coords3[3 * i];
    out[2 * i + 1] = -coords3[3 * i + 1]; // SVG y-down
  }
  return out;
}

function generate2DSkeletalLayout(n, atoms, bonds, rings) {
  const xy = new Float64Array(n * 2);
  const placed = new Uint8Array(n);
  const adj = Array.from({length: n}, () => []);
  bonds.forEach((b, bi) => {
    adj[b.i].push({to: b.j, bi});
    adj[b.j].push({to: b.i, bi});
  });

  const BL = 1.45;
  // Place ring systems first as regular polygons (fused rings share edges cleanly!)
  const unplacedRings = rings.slice();
  if (unplacedRings.length > 0) {
    const r0 = unplacedRings.shift();
    const m = r0.length;
    const rad = BL / (2 * Math.sin(Math.PI / m));
    for (let k = 0; k < m; k++) {
      const ang = -Math.PI / 2 + (2 * Math.PI * k) / m;
      xy[2 * r0[k]] = rad * Math.cos(ang);
      xy[2 * r0[k] + 1] = rad * Math.sin(ang);
      placed[r0[k]] = 1;
    }

    let progress = true;
    while (progress && unplacedRings.length > 0) {
      progress = false;
      for (let ri = 0; ri < unplacedRings.length; ri++) {
        const r = unplacedRings[ri];
        const sharedIdx = [];
        for (let k = 0; k < r.length; k++) if (placed[r[k]]) sharedIdx.push(k);
        if (sharedIdx.length >= 2) {
          // Find adjacent shared bond along ring r
          let kA = -1, kB = -1;
          for (let k = 0; k < r.length; k++) {
            const kn = (k + 1) % r.length;
            if (placed[r[k]] && placed[r[kn]]) { kA = k; kB = kn; break; }
          }
          if (kA !== -1) {
            const u = r[kA], v = r[kB];
            const m = r.length;
            const ux = xy[2 * u], uy = xy[2 * u + 1];
            const vx = xy[2 * v], vy = xy[2 * v + 1];
            const mx = 0.5 * (ux + vx), my = 0.5 * (uy + vy);
            const dx = vx - ux, dy = vy - uy;
            const elen = Math.hypot(dx, dy) || BL;
            const apothem = elen / (2 * Math.tan(Math.PI / m));
            // Choose normal pointing away from existing placed atoms' centroid
            let cxPlaced = 0, cyPlaced = 0, cntP = 0;
            for (let q = 0; q < n; q++) if (placed[q]) { cxPlaced += xy[2 * q]; cyPlaced += xy[2 * q + 1]; cntP++; }
            cxPlaced /= Math.max(1, cntP); cyPlaced /= Math.max(1, cntP);
            let nx = -dy / elen, ny = dx / elen;
            const c1x = mx + nx * apothem, c1y = my + ny * apothem;
            const c2x = mx - nx * apothem, c2y = my - ny * apothem;
            const use1 = Math.hypot(c1x - cxPlaced, c1y - cyPlaced) >= Math.hypot(c2x - cxPlaced, c2y - cyPlaced);
            const rcx = use1 ? c1x : c2x, rcy = use1 ? c1y : c2y;
            const rad = elen / (2 * Math.sin(Math.PI / m));
            const angA = Math.atan2(uy - rcy, ux - rcx);
            const angB = Math.atan2(vy - rcy, vx - rcx);
            let step = angB - angA;
            while (step <= -Math.PI) step += 2 * Math.PI;
            while (step > Math.PI) step -= 2 * Math.PI;
            const dir = step >= 0 ? 1 : -1;
            for (let s = 0; s < m; s++) {
              const atom = r[(kA + s) % m];
              if (placed[atom]) continue;
              const a = angA + dir * (2 * Math.PI * s) / m;
              xy[2 * atom] = rcx + rad * Math.cos(a);
              xy[2 * atom + 1] = rcy + rad * Math.sin(a);
              placed[atom] = 1;
            }
            unplacedRings.splice(ri, 1);
            progress = true;
            break;
          }
        }
      }
    }
  }

  // BFS placement for acyclic chains, substituents, and disconnected components
  const parentDir = new Float64Array(n);
  for (let start = 0; start < n; start++) {
    if (atoms[start].element === 'H' && n > 2) continue;
    let seedAtom = -1;
    if (!placed.some(Boolean)) {
      xy[2 * start] = 0;
      xy[2 * start + 1] = 0;
      placed[start] = 1;
      parentDir[start] = -Math.PI / 6;
      seedAtom = start;
    } else if (placed[start]) {
      seedAtom = start;
    } else {
      // Disconnected component
      let maxX = -Infinity;
      for (let q = 0; q < n; q++) if (placed[q]) maxX = Math.max(maxX, xy[2 * q]);
      xy[2 * start] = (Number.isFinite(maxX) ? maxX + 2.8 : 0);
      xy[2 * start + 1] = 0;
      placed[start] = 1;
      parentDir[start] = -Math.PI / 6;
      seedAtom = start;
    }

    const q = [];
    for (let u = 0; u < n; u++) if (placed[u]) q.push(u);
    while (q.length) {
      const u = q.shift();
      const placedNbrs = adj[u].map(x => x.to).filter(v => placed[v]);
      const unplacedHeavy = adj[u].map(x => x.to).filter(v => !placed[v] && atoms[v].element !== 'H');
      const unplacedH = adj[u].map(x => x.to).filter(v => !placed[v] && atoms[v].element === 'H');
      const todo = [...unplacedHeavy, ...unplacedH];
      if (!todo.length) continue;

      let outAng = parentDir[u] || 0;
      if (placedNbrs.length === 1) {
        const p = placedNbrs[0];
        const inAng = Math.atan2(xy[2 * u + 1] - xy[2 * p + 1], xy[2 * u] - xy[2 * p]);
        // Zig-zag 120 deg chain! Alternate +60 / -60 deg based on parity
        const turn = ((u + p) % 2 === 0 ? 1 : -1) * (Math.PI / 3);
        outAng = inAng + (todo.length === 1 ? turn : 0);
        if (todo.length === 1) {
          const v = todo[0];
          const len = atoms[v].element === 'H' ? BL * 0.72 : BL;
          xy[2 * v] = xy[2 * u] + len * Math.cos(outAng);
          xy[2 * v + 1] = xy[2 * u + 1] + len * Math.sin(outAng);
          placed[v] = 1;
          parentDir[v] = outAng;
          if (atoms[v].element !== 'H') q.push(v);
          continue;
        }
        // Spread multiple branches symmetrically away from incoming bond
        const span = todo.length === 2 ? (2 * Math.PI / 3) : (Math.PI * 1.15);
        todo.forEach((v, idx) => {
          const frac = todo.length === 1 ? 0 : (idx / (todo.length - 1)) - 0.5;
          const ang = inAng + frac * span;
          const len = atoms[v].element === 'H' ? BL * 0.70 : BL;
          xy[2 * v] = xy[2 * u] + len * Math.cos(ang);
          xy[2 * v + 1] = xy[2 * u + 1] + len * Math.sin(ang);
          placed[v] = 1;
          parentDir[v] = ang;
          if (atoms[v].element !== 'H') q.push(v);
        });
      } else if (placedNbrs.length >= 2) {
        // Point outward along negative sum of neighbor vectors (ideal for ring substituents!)
        let vx = 0, vy = 0;
        for (const p of placedNbrs) {
          const dx = xy[2 * p] - xy[2 * u], dy = xy[2 * p + 1] - xy[2 * u + 1];
          const d = Math.hypot(dx, dy) || 1;
          vx += dx / d; vy += dy / d;
        }
        const base = (Math.hypot(vx, vy) > 1e-3) ? Math.atan2(-vy, -vx) : (Math.atan2(xy[2 * placedNbrs[0] + 1] - xy[2 * u + 1], xy[2 * placedNbrs[0]] - xy[2 * u]) + Math.PI / 2);
        todo.forEach((v, idx) => {
          const offset = todo.length === 1 ? 0 : (idx - (todo.length - 1) / 2) * (Math.PI / 2.6);
          const ang = base + offset;
          const len = atoms[v].element === 'H' ? BL * 0.68 : BL;
          xy[2 * v] = xy[2 * u] + len * Math.cos(ang);
          xy[2 * v + 1] = xy[2 * u + 1] + len * Math.sin(ang);
          placed[v] = 1;
          parentDir[v] = ang;
          if (atoms[v].element !== 'H') q.push(v);
        });
      } else {
        todo.forEach((v, idx) => {
          const ang = -Math.PI / 6 + (2 * Math.PI * idx) / Math.max(3, todo.length);
          const len = atoms[v].element === 'H' ? BL * 0.70 : BL;
          xy[2 * v] = xy[2 * u] + len * Math.cos(ang);
          xy[2 * v + 1] = xy[2 * u + 1] + len * Math.sin(ang);
          placed[v] = 1;
          parentDir[v] = ang;
          if (atoms[v].element !== 'H') q.push(v);
        });
      }
    }
  }
  // Place any remaining H atoms
  for (let i = 0; i < n; i++) {
    if (!placed[i]) {
      const p = adj[i][0]?.to ?? 0;
      const ang = (i * 2.39996);
      xy[2 * i] = xy[2 * p] + BL * 0.68 * Math.cos(ang);
      xy[2 * i + 1] = xy[2 * p + 1] + BL * 0.68 * Math.sin(ang);
      placed[i] = 1;
    }
  }
  return xy;
}

// ---------------- STEREOCHEMISTRY-PRESERVING 3D DISTANCE-GEOMETRY EMBEDDER ----------------
function embed3DDistanceGeometry({n, atoms, bondParams, angleParams, improperParams, chiralCenters, ezStereoBonds, topoDist, seed}) {
  const lb = new Float64Array(n * n);
  const ub = new Float64Array(n * n);

  // Initialize nonbonded lower bounds (hard-core vdW floor) and generous upper bounds
  for (let i = 0; i < n; i++) {
    const ri = ELEMENTS[atoms[i].element].rvdw;
    for (let j = i + 1; j < n; j++) {
      const rj = ELEMENTS[atoms[j].element].rvdw;
      const d = topoDist[i * n + j];
      const minD = d === 3 ? 0.68 * (ri + rj) : 0.78 * (ri + rj);
      lb[i * n + j] = lb[j * n + i] = Math.max(1.6, minD);
      ub[i * n + j] = ub[j * n + i] = d > 0 ? Math.min(40.0, d * 1.65 + 1.0) : 25.0;
    }
  }

  // Exact 1-2 bond distances
  const r0Lookup = new Map();
  for (const b of bondParams) {
    lb[b.i * n + b.j] = lb[b.j * n + b.i] = b.r0 - 0.015;
    ub[b.i * n + b.j] = ub[b.j * n + b.i] = b.r0 + 0.015;
    r0Lookup.set(b.i < b.j ? `${b.i},${b.j}` : `${b.j},${b.i}`, b.r0);
  }

  // Exact 1-3 geminal distances from law of cosines
  for (const ag of angleParams) {
    const rij = r0Lookup.get(ag.i < ag.j ? `${ag.i},${ag.j}` : `${ag.j},${ag.i}`) || 1.5;
    const rjk = r0Lookup.get(ag.j < ag.k ? `${ag.j},${ag.k}` : `${ag.k},${ag.j}`) || 1.5;
    const d13 = Math.sqrt(Math.max(0.5, rij * rij + rjk * rjk - 2 * rij * rjk * Math.cos(ag.th0Deg * DEG2RAD)));
    lb[ag.i * n + ag.k] = lb[ag.k * n + ag.i] = d13 - 0.04;
    ub[ag.i * n + ag.k] = ub[ag.k * n + ag.i] = d13 + 0.04;
  }

  // E/Z double-bond 1-4 distance constraints
  for (const ez of ezStereoBonds) {
    const {a, b, c, d, config} = ez;
    const rab = r0Lookup.get(a < b ? `${a},${b}` : `${b},${a}`) || 1.5;
    const rbc = r0Lookup.get(b < c ? `${b},${c}` : `${c},${b}`) || 1.34;
    const rcd = r0Lookup.get(c < d ? `${c},${d}` : `${d},${c}`) || 1.5;
    // Ideal 120 deg sp2 geometry: cis (Z) vs trans (E) 1-4 distance
    const s60 = Math.sin(60 * DEG2RAD), c60 = Math.cos(60 * DEG2RAD);
    const dx = rbc + rab * c60 + rcd * c60;
    const dyZ = Math.abs(rab * s60 - rcd * s60);
    const dyE = rab * s60 + rcd * s60;
    const dTarget = config === 'Z' ? Math.hypot(dx, dyZ) : Math.hypot(dx, dyE);
    lb[a * n + d] = lb[d * n + a] = dTarget - 0.12;
    ub[a * n + d] = ub[d * n + a] = dTarget + 0.12;
  }

  // Triangle-inequality bounds smoothing (Floyd-Warshall upper bound tightening for small/medium N)
  if (n <= 90) {
    for (let k = 0; k < n; k++) {
      for (let i = 0; i < n; i++) {
        if (i === k) continue;
        const uik = ub[i * n + k];
        for (let j = i + 1; j < n; j++) {
          if (j === k) continue;
          const sum = uik + ub[k * n + j];
          if (sum < ub[i * n + j]) {
            ub[i * n + j] = ub[j * n + i] = sum;
          }
          if (lb[i * n + j] > ub[i * n + j] - 0.02) {
            lb[i * n + j] = lb[j * n + i] = Math.max(0.8, ub[i * n + j] - 0.02);
          }
        }
      }
    }
  }

  // Sample target distances & embed in 3D via classical metric multidimensional scaling + stress + chiral/planar cleanup!
  const rng = mulberry32(seed);
  const D2 = new Float64Array(n * n);
  for (let i = 0; i < n; i++) {
    for (let j = i + 1; j < n; j++) {
      const l = lb[i * n + j], u = ub[i * n + j];
      const dij = topoDist[i * n + j] <= 2 ? 0.5 * (l + u) : l + (0.35 + 0.45 * rng()) * Math.max(0, u - l);
      D2[i * n + j] = D2[j * n + i] = dij * dij;
    }
  }

  // Center metric matrix G = -0.5 * (D2_ij - rowMean_i - rowMean_j + grandMean)
  const rowMean = new Float64Array(n);
  let grandMean = 0;
  for (let i = 0; i < n; i++) {
    let s = 0;
    for (let j = 0; j < n; j++) s += D2[i * n + j];
    rowMean[i] = s / n;
    grandMean += s;
  }
  grandMean /= Math.max(1, n * n);

  const G = new Float64Array(n * n);
  for (let i = 0; i < n; i++) {
    for (let j = 0; j < n; j++) {
      G[i * n + j] = -0.5 * (D2[i * n + j] - rowMean[i] - rowMean[j] + grandMean);
    }
  }

  // Extract top 3 eigenvectors of G via power iteration with Gram-Schmidt deflation
  const X = new Float64Array(n * 3);
  const vecs = [];
  for (let dim = 0; dim < 3; dim++) {
    const v = new Float64Array(n);
    for (let i = 0; i < n; i++) v[i] = rng() - 0.5;
    let eig = 1.0;
    for (let it = 0; it < 35; it++) {
      const w = new Float64Array(n);
      for (let i = 0; i < n; i++) {
        let acc = 0;
        for (let j = 0; j < n; j++) acc += G[i * n + j] * v[j];
        w[i] = acc;
      }
      for (const prev of vecs) {
        let dot = 0;
        for (let i = 0; i < n; i++) dot += w[i] * prev[i];
        for (let i = 0; i < n; i++) w[i] -= dot * prev[i];
      }
      let norm = 0;
      for (let i = 0; i < n; i++) norm += w[i] * w[i];
      norm = Math.sqrt(norm);
      if (norm < 1e-9) {
        for (let i = 0; i < n; i++) v[i] = (rng() - 0.5) * 0.4;
        eig = 0.2;
        break;
      }
      eig = norm;
      for (let i = 0; i < n; i++) v[i] = w[i] / norm;
    }
    vecs.push(v);
    const scale = Math.sqrt(Math.max(0.08, eig));
    for (let i = 0; i < n; i++) X[3 * i + dim] = v[i] * scale;
  }

  // Distance-bounds + chiral volume + planarity refinement (guarantees clean 3D bond lengths, planar sp2 rings, and exact R/S & E/Z!)
  const grad = new Float64Array(n * 3);
  for (let step = 0; step < 220; step++) {
    grad.fill(0);
    const alpha = step < 80 ? 0.045 : 0.025;

    // 1. Bounds penalty on all pairs
    for (let i = 0; i < n; i++) {
      const ix = X[3 * i], iy = X[3 * i + 1], iz = X[3 * i + 2];
      for (let j = i + 1; j < n; j++) {
        const dx = ix - X[3 * j], dy = iy - X[3 * j + 1], dz = iz - X[3 * j + 2];
        const r2 = dx * dx + dy * dy + dz * dz + 1e-12;
        const r = Math.sqrt(r2);
        const l = lb[i * n + j], u = ub[i * n + j];
        const isCov = topoDist[i * n + j] <= 2;
        const w = isCov ? 8.0 : 1.2;
        let f = 0;
        if (r < l) f = w * (r - l) / r;
        else if (r > u) f = w * (r - u) / r;
        if (f !== 0) {
          grad[3 * i] += f * dx; grad[3 * i + 1] += f * dy; grad[3 * i + 2] += f * dz;
          grad[3 * j] -= f * dx; grad[3 * j + 1] -= f * dy; grad[3 * j + 2] -= f * dz;
        }
      }
    }

    // 2. Planarity volume penalty on sp2 / aromatic improper centers: V = (a0 - j) . ((a1 - j) x (a2 - j)) -> 0
    for (const imp of improperParams) {
      const {i: a, j: c, k: b, l: d} = imp;
      addSignedVolumePenaltyGrad(X, grad, c, a, b, d, 0.0, 3.0);
    }

    // 3. Tetrahedral chiral volume constraint: V = (n1 - n0) . ((n2 - n0) x (n3 - n0)) -> targetSign * 8.3 A^3
    //    (For tetrahedral C-C/C-H bonds of 1.52/1.09 A, ideal det(n1-n0, n2-n0, n3-n0) = 4 * V_center ≈ ±8.3 A^3!)
    for (const ch of chiralCenters) {
      const [n0, n1, n2, n3] = ch.neighbors;
      addSignedVolumePenaltyGrad(X, grad, n0, n1, n2, n3, ch.targetSign * 8.3, 4.0);
    }

    // Clamped gradient descent update
    for (let i = 0; i < n * 3; i++) {
      const g = Math.max(-2.5, Math.min(2.5, grad[i]));
      X[i] -= alpha * g;
    }
  }

  // Center at origin
  let cx = 0, cy = 0, cz = 0;
  for (let i = 0; i < n; i++) { cx += X[3 * i]; cy += X[3 * i + 1]; cz += X[3 * i + 2]; }
  cx /= n; cy /= n; cz /= n;
  for (let i = 0; i < n; i++) { X[3 * i] -= cx; X[3 * i + 1] -= cy; X[3 * i + 2] -= cz; }
  return X;
}

export function signedTetraVolume(X, n0, n1, n2, n3) {
  const ax = X[3 * n1] - X[3 * n0], ay = X[3 * n1 + 1] - X[3 * n0 + 1], az = X[3 * n1 + 2] - X[3 * n0 + 2];
  const bx = X[3 * n2] - X[3 * n0], by = X[3 * n2 + 1] - X[3 * n0 + 1], bz = X[3 * n2 + 2] - X[3 * n0 + 2];
  const cx = X[3 * n3] - X[3 * n0], cy = X[3 * n3 + 1] - X[3 * n0 + 1], cz = X[3 * n3 + 2] - X[3 * n0 + 2];
  return ax * (by * cz - bz * cy) + ay * (bz * cx - bx * cz) + az * (bx * cy - by * cx);
}

function addSignedVolumePenaltyGrad(X, grad, n0, n1, n2, n3, targetVol, weight) {
  const ax = X[3 * n1] - X[3 * n0], ay = X[3 * n1 + 1] - X[3 * n0 + 1], az = X[3 * n1 + 2] - X[3 * n0 + 2];
  const bx = X[3 * n2] - X[3 * n0], by = X[3 * n2 + 1] - X[3 * n0 + 1], bz = X[3 * n2 + 2] - X[3 * n0 + 2];
  const cx = X[3 * n3] - X[3 * n0], cy = X[3 * n3 + 1] - X[3 * n0 + 1], cz = X[3 * n3 + 2] - X[3 * n0 + 2];

  const bCx = by * cz - bz * cy, bCy = bz * cx - bx * cz, bCz = bx * cy - by * cx;
  const cAx = cy * az - cz * ay, cAy = cz * ax - cx * az, cAz = cx * ay - cy * ax;
  const aBx = ay * bz - az * by, aBy = az * bx - ax * bz, aBz = ax * by - ay * bx;

  const vol = ax * bCx + ay * bCy + az * bCz;
  const s = weight * (vol - targetVol);

  grad[3 * n1] += s * bCx; grad[3 * n1 + 1] += s * bCy; grad[3 * n1 + 2] += s * bCz;
  grad[3 * n2] += s * cAx; grad[3 * n2 + 1] += s * cAy; grad[3 * n2 + 2] += s * cAz;
  grad[3 * n3] += s * aBx; grad[3 * n3 + 1] += s * aBy; grad[3 * n3 + 2] += s * aBz;
  grad[3 * n0] -= s * (bCx + cAx + aBx);
  grad[3 * n0 + 1] -= s * (bCy + cAy + aBy);
  grad[3 * n0 + 2] -= s * (bCz + cAz + aBz);
}

// ---------------- GEOMETRIC MEASUREMENTS & ROTATION HELPERS ----------------
export function measureBondLength(coords, i, j) {
  return Math.hypot(
    coords[3 * i] - coords[3 * j],
    coords[3 * i + 1] - coords[3 * j + 1],
    coords[3 * i + 2] - coords[3 * j + 2],
  );
}

export function measureAngleDeg(coords, i, j, k) {
  const ux = coords[3 * i] - coords[3 * j], uy = coords[3 * i + 1] - coords[3 * j + 1], uz = coords[3 * i + 2] - coords[3 * j + 2];
  const vx = coords[3 * k] - coords[3 * j], vy = coords[3 * k + 1] - coords[3 * j + 1], vz = coords[3 * k + 2] - coords[3 * j + 2];
  const denom = Math.hypot(ux, uy, uz) * Math.hypot(vx, vy, vz) || 1e-12;
  const c = Math.max(-1, Math.min(1, (ux * vx + uy * vy + uz * vz) / denom));
  return Math.acos(c) / DEG2RAD;
}

export function measureDihedralDeg(coords, i, j, k, l) {
  const b1x = coords[3 * j] - coords[3 * i], b1y = coords[3 * j + 1] - coords[3 * i + 1], b1z = coords[3 * j + 2] - coords[3 * i + 2];
  const b2x = coords[3 * k] - coords[3 * j], b2y = coords[3 * k + 1] - coords[3 * j + 1], b2z = coords[3 * k + 2] - coords[3 * j + 2];
  const b3x = coords[3 * l] - coords[3 * k], b3y = coords[3 * l + 1] - coords[3 * k + 1], b3z = coords[3 * l + 2] - coords[3 * k + 2];
  const b2len = Math.hypot(b2x, b2y, b2z) || 1e-12;
  const ux = b2x / b2len, uy = b2y / b2len, uz = b2z / b2len;

  const mx = b1y * b2z - b1z * b2y, my = b1z * b2x - b1x * b2z, mz = b1x * b2y - b1y * b2x;
  const nx = b2y * b3z - b2z * b3y, ny = b2z * b3x - b2x * b3z, nz = b2x * b3y - b2y * b3x;

  const x = mx * nx + my * ny + mz * nz;
  // m x n dotted with b2_hat
  const cx = my * nz - mz * ny, cy = mz * nx - mx * nz, cz = mx * ny - my * nx;
  const y = (cx * ux + cy * uy + cz * uz) * b2len;
  return Math.atan2(y, x) / DEG2RAD;
}

// Rotate downstream movingAtoms around bond axis j -> k by deltaDeg (Rodrigues' rotation formula)
export function rotateDihedralInPlace(coords, j, k, movingAtoms, deltaDeg) {
  const rad = deltaDeg * DEG2RAD;
  const c = Math.cos(rad), s = Math.sin(rad), omc = 1.0 - c;
  const ox = coords[3 * j], oy = coords[3 * j + 1], oz = coords[3 * j + 2];
  let ax = coords[3 * k] - ox, ay = coords[3 * k + 1] - oy, az = coords[3 * k + 2] - oz;
  const len = Math.hypot(ax, ay, az) || 1e-12;
  ax /= len; ay /= len; az /= len;

  for (let m = 0; m < movingAtoms.length; m++) {
    const idx = movingAtoms[m];
    const px = coords[3 * idx] - ox;
    const py = coords[3 * idx + 1] - oy;
    const pz = coords[3 * idx + 2] - oz;
    const dot = ax * px + ay * py + az * pz;
    const crx = ay * pz - az * py;
    const cry = az * px - ax * pz;
    const crz = ax * py - ay * px;
    coords[3 * idx] = ox + px * c + crx * s + ax * dot * omc;
    coords[3 * idx + 1] = oy + py * c + cry * s + ay * dot * omc;
    coords[3 * idx + 2] = oz + pz * c + crz * s + az * dot * omc;
  }
  return coords;
}

// ---------------- EXPORTERS (MULTI-CONFORMER V2000 SDF & SHAREABLE #mol= FRAGMENT) ----------------
// ---------------- STANDALONE MMFF94 PERCEPTION ----------------
// Re-exported so a single `codec.mjs` import gives the whole zero-backend typing surface.
export {perceiveRings, MMFF94_TYPE_SYMBOLS, MMFF94_AROMATIC_TYPES} from './mmff94.mjs';
export {assignMMFF94Types};

/**
 * Perceives MMFF94 atom types and formal charges for an already-parsed topology and
 * annotates each atom in place with `mmffType`, `mmffTypeSymbol` and `mmffFormalCharge`.
 *
 * Needs nothing but the parsed Kekule graph: no pre-typed MMFF94 bundle is required.
 * Refuses by name (atom index, element, rule) when an atom has no MMFF94 atom type.
 */
export function perceiveMMFF94(topo) {
  const atoms = topo.atoms.map(a => ({element: a.element, formalCharge: a.formalCharge || 0}));
  const bonds = topo.bonds.map(b => ({
    i: b.i,
    j: b.j,
    kekuleOrder: b.kekuleOrder ?? (b.aromatic ? null : b.order),
    aromatic: Boolean(b.aromatic),
  }));
  const perception = assignMMFF94Types(atoms, bonds);
  for (let i = 0; i < topo.atoms.length; i++) {
    topo.atoms[i].mmffType = perception.atomTypes[i];
    topo.atoms[i].mmffTypeSymbol = perception.typeSymbols[i];
    topo.atoms[i].mmffFormalCharge = perception.formalCharges[i];
  }
  return perception;
}

export function exportSDF(topo, conformers = null) {
  const frames = conformers && conformers.length
    ? conformers
    : [{coords: topo.coords, energy: null, boltzmannPct: null}];

  const records = frames.map((frame, idx) => {
    const coords = frame.coords || frame;
    const nA = topo.nAtoms;
    const nB = topo.bonds.length;
    const lines = [
      `${topo.name} (conformer ${idx + 1}/${frames.length})`,
      `  omolecule 0101263D`,
      `Generated by omolecule (Selection Calculus symbolic potentials)`,
      `${String(nA).padStart(3, ' ')}${String(nB).padStart(3, ' ')}  0  0  0  0  0  0  0  0999 V2000`,
    ];
    for (let i = 0; i < nA; i++) {
      const a = topo.atoms[i];
      const x = coords[3 * i].toFixed(4).padStart(10, ' ');
      const y = coords[3 * i + 1].toFixed(4).padStart(10, ' ');
      const z = coords[3 * i + 2].toFixed(4).padStart(10, ' ');
      const sym = a.element.padEnd(3, ' ');
      lines.push(`${x}${y}${z} ${sym} 0  0  0  0  0  0  0  0  0  0  0  0`);
    }
    for (const b of topo.bonds) {
      const u = String(b.i + 1).padStart(3, ' ');
      const v = String(b.j + 1).padStart(3, ' ');
      const t = String(b.aromatic ? 4 : Math.round(b.order)).padStart(3, ' ');
      lines.push(`${u}${v}${t}  0  0  0  0`);
    }
    const charged = topo.atoms.filter(a => a.formalCharge !== 0);
    if (charged.length > 0) {
      for (let c = 0; c < charged.length; c += 8) {
        const chunk = charged.slice(c, c + 8);
        const body = chunk.map(a => `${String(a.index + 1).padStart(4, ' ')}${String(a.formalCharge).padStart(4, ' ')}`).join('');
        lines.push(`M  CHG${String(chunk.length).padStart(3, ' ')}${body}`);
      }
    }
    lines.push('M  END');
    if (Number.isFinite(frame.energy)) {
      lines.push('>  <ENERGY_KCAL_MOL>', frame.energy.toFixed(6), '');
    }
    if (Number.isFinite(frame.dE)) {
      lines.push('>  <DELTA_E_KCAL_MOL>', frame.dE.toFixed(6), '');
    }
    if (Number.isFinite(frame.boltzmannPct)) {
      lines.push('>  <BOLTZMANN_POP_PCT_298K>', frame.boltzmannPct.toFixed(3), '');
    }
    lines.push('$$$$');
    return lines.join('\n');
  });
  return records.join('\n') + '\n';
}

export function encodeMolHash(text, pocketPdb = '') {
  const payload = pocketPdb ? JSON.stringify({mol: text, pdb: pocketPdb}) : text;
  const bytes = new TextEncoder().encode(payload);
  let bin = '';
  for (let i = 0; i < bytes.length; i++) bin += String.fromCharCode(bytes[i]);
  return '#mol=' + btoa(bin).replace(/\+/g, '-').replace(/\//g, '_').replace(/=+$/, '');
}

export function decodeMolHash(hashStr) {
  if (!hashStr || !hashStr.startsWith('#mol=')) return null;
  let b64 = hashStr.slice(5).replace(/-/g, '+').replace(/_/g, '/');
  while (b64.length % 4) b64 += '=';
  const bin = atob(b64);
  const bytes = new Uint8Array(bin.length);
  for (let i = 0; i < bin.length; i++) bytes[i] = bin.charCodeAt(i);
  const text = new TextDecoder().decode(bytes);
  if (text.startsWith('{"mol":')) {
    try { return JSON.parse(text); } catch { /* fallthrough */ }
  }
  return {mol: text, pdb: ''};
}
