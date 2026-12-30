"""Standalone MMFF94 perception: ring perception, MMFF94 aromaticity model, heavy-atom
and hydrogen atom typing, and MMFF94 formal-charge assignment, computed from a raw Kekule
chemical graph with no pre-typed parameters and no parameter tables.

Line-by-line mirror of the browser module `viewer/mmff94.mjs`; the two are maintained
together and must stay behaviourally identical.

---------------------------------------------------------------------------------
Provenance and licensing
---------------------------------------------------------------------------------
The *rules* implemented here are the MMFF94 atom-typing and aromaticity rules of
  T. A. Halgren, "Merck Molecular Force Field. I-V", J. Comput. Chem. 1996, 17, 490-641.

This file is an independent Python implementation whose control flow follows the
reference open-source implementation in RDKit
(`Code/GraphMol/ForceFieldHelpers/MMFF/AtomTyper.cpp`, `Code/GraphMol/Aromaticity.cpp`,
`Code/GraphMol/ConjugHybrid.cpp`), used under the RDKit BSD 3-Clause licence:

  Copyright (C) 2013 Paolo Tosco
  Copyright (C) 2004-2006 Rational Discovery LLC
  Copyright (c) 2006-2015, Rational Discovery LLC, Greg Landrum, and Julie Penzotti
  and others. All rights reserved.

  Redistribution and use in source and binary forms, with or without modification,
  are permitted provided that the following conditions are met: redistributions of
  source code must retain the above copyright notice, this list of conditions and the
  following disclaimer; redistributions in binary form must reproduce the above
  copyright notice, this list of conditions and the following disclaimer in the
  documentation and/or other materials provided with the distribution; neither the
  name of the copyright holder nor the names of its contributors may be used to
  endorse or promote products derived from this software without specific prior
  written permission.  THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND
  CONTRIBUTORS "AS IS" AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT
  LIMITED TO, THE IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR
  PURPOSE ARE DISCLAIMED.  IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE
  LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL
  DAMAGES HOWEVER CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT
  LIABILITY, OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF
  THE USE OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.

No Merck MMFF94 `*.PAR` numeric parameter table is reproduced in this repository:
typing and formal-charge assignment are purely algorithmic.  See `README.md`.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

from omolecule import MoleculeRefusalError

# MMFF94 atom types that are aromatic (MMFF-I Table III `arom` column).
MMFF94_AROMATIC_TYPES: frozenset[int] = frozenset(
    [37, 38, 39, 44, 58, 59, 63, 64, 65, 66, 69, 76, 78, 79, 80, 81, 82]
)

# MMFF94 symbolic names, keyed by numeric atom type, for refusal diagnostics and UI labels.
MMFF94_TYPE_SYMBOLS: dict[int, str] = {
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
}

ATOMIC_NUMBER: dict[str, int] = {
    "H": 1, "He": 2, "Li": 3, "Be": 4, "B": 5, "C": 6, "N": 7, "O": 8, "F": 9, "Ne": 10,
    "Na": 11, "Mg": 12, "Al": 13, "Si": 14, "P": 15, "S": 16, "Cl": 17, "Ar": 18,
    "K": 19, "Ca": 20, "Fe": 26, "Cu": 29, "Zn": 30, "Br": 35, "I": 53,
}

# Outer-shell electron counts and default (lowest) valences, as used by the
# conjugation / hybridization / pi-electron-count rules.
N_OUTER_ELECS: dict[int, int] = {1: 1, 2: 2, 3: 1, 4: 2, 5: 3, 6: 4, 7: 5, 8: 6, 9: 7, 10: 8,
    11: 1, 12: 2, 13: 3, 14: 4, 15: 5, 16: 6, 17: 7, 18: 8, 19: 1, 20: 2, 26: 2, 29: 1, 30: 2, 35: 7, 53: 7}
DEFAULT_VALENCE: dict[int, int] = {1: 1, 2: 0, 3: 1, 4: 2, 5: 3, 6: 4, 7: 3, 8: 2, 9: 1, 10: 0,
    11: 1, 12: 2, 13: 3, 14: 4, 15: 3, 16: 2, 17: 1, 18: 0, 19: 1, 20: 2, 26: -1, 29: -1, 30: -1, 35: 1, 53: 1}

# Bond-order codes used internally (mirroring the reference implementation's enum).
SINGLE = 1
DOUBLE = 2
TRIPLE = 3
AROMATIC = 12


def _js_round(x: float) -> int:
    """JavaScript `Math.round`: halves go towards +Infinity (not banker's rounding)."""
    return int(math.floor(x + 0.5))


class MMFFGraph:
    """Minimal molecular graph view with the accessors the MMFF94 rules need.

    `atoms`: [{element, formalCharge}]; `bonds`: [{i, j, order}] with Kekule orders 1/2/3.
    """

    def __init__(self, atoms: list[dict[str, Any]], bonds: list[dict[str, Any]], *, tolerant: bool = False) -> None:
        """`tolerant` keeps elements outside the MMFF94 library instead of refusing them, so
        that aromaticity perception can serve the wider UFF element library; such atoms get
        atomic number 0 and can never be perceived aromatic.
        """
        n = len(atoms)
        self.n = n
        self.atomic_num: list[int] = [0] * n
        self.formal_charge: list[int] = [0] * n
        self.is_aromatic: list[int] = [0] * n
        self.nbrs: list[list[tuple[int, int]]] = [[] for _ in range(n)]
        self.bond_order: list[int] = [0] * len(bonds)
        self.bond_is_aromatic: list[int] = [0] * len(bonds)
        self.bonds = bonds
        self.bond_index: dict[int, int] = {}

        for i in range(n):
            el = atoms[i].get("element")
            z = ATOMIC_NUMBER.get(el) if isinstance(el, str) else None
            if not z and tolerant:
                fc_t = atoms[i].get("formalCharge", atoms[i].get("formal_charge"))
                self.atomic_num[i] = 0
                self.formal_charge[i] = int(fc_t) if fc_t else 0
                continue
            if not z:
                raise MoleculeRefusalError(
                    f"Atom {i} ({el}): element is outside the MMFF94 atom-type library",
                    atom_index=i,
                    element=el,
                    rule="mmff94_element_not_in_library",
                )
            self.atomic_num[i] = z
            fc = atoms[i].get("formalCharge", atoms[i].get("formal_charge"))
            self.formal_charge[i] = int(fc) if fc else 0

        for bi, b in enumerate(bonds):
            # A Kekule order always wins: MMFF94 perception counts pi electrons from the
            # Kekule structure, so an aromatic flag alone is only a fallback.
            kekule = b.get("kekuleOrder", b.get("kekule_order"))
            explicit_order = kekule
            if explicit_order is None and not b.get("aromatic"):
                raw = b.get("order")
                explicit_order = None if (raw == 1.5 or raw is None) else raw
            if explicit_order is None:
                order = AROMATIC if b.get("aromatic") else 1
            else:
                order = _js_round(explicit_order)
            self.bond_order[bi] = order
            self.nbrs[b["i"]].append((b["j"], bi))
            self.nbrs[b["j"]].append((b["i"], bi))
            self.bond_index[b["i"] * n + b["j"]] = bi
            self.bond_index[b["j"] * n + b["i"]] = bi
        for i in range(n):
            self.nbrs[i].sort(key=lambda e: e[0])

    def bond_between(self, i: int, j: int) -> int:
        return self.bond_index.get(i * self.n + j, -1)

    def order_between(self, i: int, j: int) -> int:
        bi = self.bond_between(i, j)
        return 0 if bi < 0 else self.bond_order[bi]

    def degree(self, i: int) -> int:
        """Explicit connectivity; hydrogens are always explicit here, so degree == total degree."""
        return len(self.nbrs[i])

    def total_degree(self, i: int) -> int:
        return len(self.nbrs[i])

    def valence(self, i: int) -> int:
        """Sum of Kekule bond orders incident on `i` (aromatic bonds count 1.5 -> rounded up per ring)."""
        v = 0.0
        for _to, bi in self.nbrs[i]:
            o = self.bond_order[bi]
            v += 1.5 if o == AROMATIC else o
        return _js_round(v)

    def num_hs(self, i: int) -> int:
        c = 0
        for to, _bi in self.nbrs[i]:
            if self.atomic_num[to] == 1:
                c += 1
        return c


# Expected bond-order sum for a neutral or charged main-group atom, used to decide how
# many double bonds an aromatic-flagged atom must carry inside the aromatic system.
KEKULE_TARGET_VALENCE: dict[int, Any] = {
    5: lambda q: 3 + q,
    6: lambda q: 4 - abs(q),
    7: lambda q: 3 + q,
    8: lambda q: 2 + q,
    15: lambda q: 3 + q,
    16: lambda q: 2 + q,
}


def kekulize_aromatic_bonds(graph: MMFFGraph, atoms: list[dict[str, Any]]) -> None:
    """Kekulizes a graph whose aromatic bonds arrived without an explicit integer order,
    so that MMFF94 perception always has a Kekule structure to count pi electrons from.

    Mutates `graph.bond_order`.  Refuses by name when no Kekule structure exists.
    """
    arom_bond_idx = [bi for bi in range(len(graph.bonds)) if graph.bond_order[bi] == AROMATIC]
    if not arom_bond_idx:
        return

    arom_atoms: set[int] = set()
    for bi in arom_bond_idx:
        arom_atoms.add(graph.bonds[bi]["i"])
        arom_atoms.add(graph.bonds[bi]["j"])

    # How many double bonds does each aromatic atom still need inside the aromatic system?
    needs_double: list[int] = []
    for u in sorted(arom_atoms):
        target = KEKULE_TARGET_VALENCE.get(graph.atomic_num[u])
        if target is None:
            continue
        extra = 0
        for _to, bi in graph.nbrs[u]:
            if graph.bond_order[bi] != AROMATIC:
                extra += graph.bond_order[bi] - 1
        need = target(graph.formal_charge[u]) - (graph.degree(u) + extra)
        if need == 1:
            needs_double.append(u)
        elif need > 1:
            raise MoleculeRefusalError(
                f"Atom {u} ({atoms[u]['element']}): aromatic ring atom needs {need} double bonds, "
                "which no Kekule structure can supply",
                atom_index=u,
                element=atoms[u]["element"],
                rule="mmff94_kekulization_failed",
            )

    needs_set = set(needs_double)
    matched: set[int] = set()
    chosen: set[int] = set()

    def solve(k: int) -> bool:
        while k < len(needs_double) and needs_double[k] in matched:
            k += 1
        if k >= len(needs_double):
            return True
        u = needs_double[k]
        for v, bi in graph.nbrs[u]:
            if graph.bond_order[bi] != AROMATIC or v in matched or v not in needs_set:
                continue
            matched.add(u)
            matched.add(v)
            chosen.add(bi)
            if solve(k + 1):
                return True
            chosen.discard(bi)
            matched.discard(v)
            matched.discard(u)
        return False

    if not solve(0):
        bad = needs_double[0] if needs_double else sorted(arom_atoms)[0]
        raise MoleculeRefusalError(
            f"Atom {bad} ({atoms[bad]['element']}): aromatic ring system admits no Kekule structure",
            atom_index=bad,
            element=atoms[bad]["element"],
            rule="mmff94_kekulization_failed",
        )

    for bi in arom_bond_idx:
        graph.bond_order[bi] = DOUBLE if bi in chosen else SINGLE


# ---------------------------------------------------------------------------------
# 1. Ring perception (symmetrized smallest set of smallest rings)
# ---------------------------------------------------------------------------------


def perceive_rings(graph: MMFFGraph) -> list[list[int]]:
    """Returns the symmetrized SSSR as lists of atom indices in ring-walk order
    (consecutive entries, and the last with the first, are bonded)."""
    n = graph.n
    n_bonds = len(graph.bonds)

    # Number of independent cycles per connected component (cyclomatic number).
    comp = [-1] * n
    n_comp = 0
    for s in range(n):
        if comp[s] != -1:
            continue
        stack = [s]
        comp[s] = n_comp
        while stack:
            u = stack.pop()
            for to, _bi in graph.nbrs[u]:
                if comp[to] == -1:
                    comp[to] = n_comp
                    stack.append(to)
        n_comp += 1
    n_sssr = n_bonds - n + n_comp
    if n_sssr <= 0:
        return []

    # Candidate rings: for every atom, the shortest cycle through it via each pair of
    # its ring bonds.  This enumerates every relevant small ring for ordinary molecules.
    candidates: dict[tuple[int, ...], list[int]] = {}

    def add_candidate(cycle: list[int]) -> None:
        if len(cycle) < 3:
            return
        key = tuple(sorted(cycle))
        prev_ring = candidates.get(key)
        if prev_ring is None or len(cycle) < len(prev_ring):
            candidates[key] = cycle

    for bi in range(n_bonds):
        src = graph.bonds[bi]["i"]
        dst = graph.bonds[bi]["j"]
        # Shortest path from src to dst that avoids bond `bi` closes a cycle through it.
        prev = [-1] * n
        dist = [-1] * n
        dist[src] = 0
        q = [src]
        head = 0
        while head < len(q):
            u = q[head]
            if u == dst:
                break
            for v, ebi in graph.nbrs[u]:
                if ebi == bi:
                    continue
                if dist[v] == -1:
                    dist[v] = dist[u] + 1
                    prev[v] = u
                    q.append(v)
            head += 1
        if dist[dst] < 2:
            continue
        cycle = []
        cur = dst
        while cur != -1:
            cycle.append(cur)
            cur = prev[cur]
        add_candidate(cycle)

    # Also enumerate cycles closed through each atom's neighbour pairs, so that rings
    # whose every bond lies on a shorter cycle are still found (fused/bridged systems).
    for v in range(n):
        nb = graph.nbrs[v]
        for a in range(len(nb)):
            for b in range(a + 1, len(nb)):
                prev = [-1] * n
                dist = [-1] * n
                dist[v] = 0
                dist[nb[a][0]] = 1
                prev[nb[a][0]] = v
                q = [nb[a][0]]
                found = False
                head = 0
                while head < len(q) and not found:
                    u = q[head]
                    for w, _ebi in graph.nbrs[u]:
                        if w == v:
                            continue
                        if w == nb[b][0]:
                            prev[w] = u
                            found = True
                            break
                        if dist[w] == -1:
                            dist[w] = dist[u] + 1
                            prev[w] = u
                            q.append(w)
                    head += 1
                if not found:
                    continue
                cycle = [v]
                cur = nb[b][0]
                while cur != v and cur != -1:
                    cycle.append(cur)
                    cur = prev[cur]
                add_candidate(cycle)

    ordered = sorted(candidates.values(), key=lambda r: (len(r), sorted(r)))

    # Greedy SSSR: accept a ring when its bond set is not spanned by the already
    # accepted rings (GF(2) independence over the bond cycle space).
    basis: list[tuple[list[int], int]] = []
    accepted: list[list[int]] = []
    for ring in ordered:
        vec = _ring_bond_vector(graph, ring, n_bonds)
        reduced = vec
        for b_vec, pivot in basis:
            if reduced[pivot >> 5] & (1 << (pivot & 31)):
                nxt = list(reduced)
                for w in range(len(nxt)):
                    nxt[w] ^= b_vec[w]
                reduced = nxt
        pivot = -1
        for w in range(len(reduced)):
            if pivot >= 0:
                break
            word = reduced[w]
            if word:
                pivot = (w << 5) + ((word & -word).bit_length() - 1)
        if pivot < 0:
            continue  # dependent: not an SSSR member
        basis.append((reduced, pivot))
        accepted.append(ring)
        if len(accepted) == n_sssr:
            break

    # Symmetrization: re-admit rings that are dependent on the chosen basis but have the
    # same size as an accepted ring and introduce no larger ring, so that symmetry-equivalent
    # rings of fused cages are all present (matching symmetrized-SSSR ring membership).
    accepted_keys = {tuple(sorted(r)) for r in accepted}
    accepted_sizes = {len(r) for r in accepted}
    extra: list[list[int]] = []
    for ring in ordered:
        key = tuple(sorted(ring))
        if key in accepted_keys:
            continue
        if len(ring) not in accepted_sizes:
            continue
        # Only admit if every bond of this ring is already covered by accepted rings of the
        # same size: that is the hallmark of a symmetry-duplicate rather than a new ring.
        covered = True
        k = 0
        while k < len(ring) and covered:
            u = ring[k]
            v = ring[(k + 1) % len(ring)]
            covered = any(len(r) == len(ring) and _ring_has_bond(r, u, v) for r in accepted)
            k += 1
        if covered:
            extra.append(ring)
            accepted_keys.add(key)

    return [*accepted, *extra]


def _ring_has_bond(ring: list[int], u: int, v: int) -> bool:
    for k in range(len(ring)):
        a = ring[k]
        b = ring[(k + 1) % len(ring)]
        if (a == u and b == v) or (a == v and b == u):
            return True
    return False


def _ring_bond_vector(graph: MMFFGraph, ring: list[int], n_bonds: int) -> list[int]:
    words = (n_bonds + 31) >> 5
    vec = [0] * words
    for k in range(len(ring)):
        bi = graph.bond_between(ring[k], ring[(k + 1) % len(ring)])
        if bi >= 0:
            vec[bi >> 5] ^= 1 << (bi & 31)
    return vec


# ---------------------------------------------------------------------------------
# 2. Conjugation and hybridization (inputs to the MMFF94 aromaticity model)
# ---------------------------------------------------------------------------------


def _count_atom_elec(graph: MMFFGraph, i: int) -> int:
    z = graph.atomic_num[i]
    dv = DEFAULT_VALENCE.get(z, -1)
    if dv <= 1:
        return -1
    degree = graph.degree(i)
    if degree > 3:
        return -1
    nlp = N_OUTER_ELECS.get(z, 0) - dv
    nlp = max(nlp - graph.formal_charge[i], 0)
    res = (dv - degree) + nlp
    if res > 1:
        n_unsat = graph.valence(i) - graph.degree(i)
        if n_unsat > 1:
            res = 1
    return res


def _is_atom_conjug_cand(graph: MMFFGraph, i: int) -> bool:
    z = graph.atomic_num[i]
    dv = DEFAULT_VALENCE.get(z, -1)
    if not graph.formal_charge[i] and dv >= 0 and graph.valence(i) > dv:
        return False
    nouter = N_OUTER_ELECS.get(z, 0)
    return ((z <= 10) or (nouter != 5 and nouter != 6) or (nouter == 6 and graph.degree(i) < 2)) \
        and _count_atom_elec(graph, i) > 0


def _assign_hybridization(graph: MMFFGraph, input_aromatic_bonds: list[int]) -> list[int]:
    """Marks conjugated bonds, then assigns the number of sigma bonds plus lone pairs and
    derives whether each atom is sp2, exactly as the reference sanitization does.

    `input_aromatic_bonds` seeds conjugation from the perceived aromatic bonds of the
    input graph, mirroring the fact that hybridization is assigned before MMFF
    aromaticity is re-perceived on the Kekule structure.
    """
    n_bonds = len(graph.bonds)
    is_conjugated = [1 if input_aromatic_bonds[bi] else 0 for bi in range(n_bonds)]

    is_candidate = [0] * graph.n
    num_substituents = [0] * graph.n
    for i in range(graph.n):
        is_candidate[i] = 1 if _is_atom_conjug_cand(graph, i) else 0
        num_substituents[i] = graph.degree(i) if is_candidate[i] else 0
    for i in range(graph.n):
        if not is_candidate[i] or num_substituents[i] < 2 or num_substituents[i] > 3:
            continue
        for o1, b1 in graph.nbrs[i]:
            contrib1 = 1.5 if graph.bond_order[b1] == AROMATIC else graph.bond_order[b1]
            if contrib1 < 1.5 or not is_candidate[o1]:
                continue
            for o2, b2 in graph.nbrs[i]:
                if b1 == b2:
                    continue
                if num_substituents[o2] > 3:
                    continue
                if is_candidate[o2]:
                    is_conjugated[b1] = 1
                    is_conjugated[b2] = 1

    is_sp2 = [0] * graph.n
    for i in range(graph.n):
        z = graph.atomic_num[i]
        deg = graph.total_degree(i)
        norbs = deg
        if z > 1:
            nouter = N_OUTER_ELECS.get(z, 0)
            total_valence = graph.valence(i)
            chg = graph.formal_charge[i]
            # Sigma bonds plus lone pairs.  Radical electrons are not modelled here: every
            # structure the codec admits is closed-shell, so the lone-pair count is simply
            # half the free electrons in both the sub-octet and the octet-or-above case.
            num_free = nouter - (total_valence + chg)
            norbs = deg + int(num_free / 2)
        if norbs == 3:
            is_sp2[i] = 1
        elif norbs == 4:
            has_conj = False
            for _to, bi in graph.nbrs[i]:
                if is_conjugated[bi]:
                    has_conj = True
                    break
            is_sp2[i] = 0 if (graph.total_degree(i) > 3 or not has_conj) else 1
    return is_sp2


# ---------------------------------------------------------------------------------
# 3. MMFF94 aromaticity model
# ---------------------------------------------------------------------------------


def set_mmff_aromaticity(graph: MMFFGraph, rings: list[list[int]], is_sp2: list[int]) -> list[int]:
    """Perceives aromaticity under the MMFF94 model: iteratively counts pi electrons per
    ring from the Kekule structure, applies the 4n+2 rule, and promotes ring bonds of
    aromatic rings to aromatic.  Mutates `graph`."""
    n_rings = len(rings)
    if not n_rings:
        return []
    arom_bit = [0] * graph.n
    arom_ring = [0] * n_rings

    arom_rings_all_set = False
    n_arom_set = 0
    old_n_arom_set = -1

    while not arom_rings_all_set and n_arom_set > old_n_arom_set:
        for i in range(n_rings):
            ring = rings[i]
            pi_e = 0
            move_to_next_ring = False
            is_nos_in_ring = False
            exo_double_bond = False

            j = 0
            while not move_to_next_ring and j < len(ring):
                idx = ring[j]
                z = graph.atomic_num[idx]
                if z == 7 or z == 8 or (z == 16 and graph.degree(idx) == 2):
                    is_nos_in_ring = True
                next_in_ring = ring[0] if j == len(ring) - 1 else ring[j + 1]
                j += 1
                if graph.order_between(idx, next_in_ring) == DOUBLE:
                    pi_e += 2
                    continue
                if z != 6 and not (z == 7 and graph.valence(idx) == 4):
                    continue
                for nbr, _bi in graph.nbrs[idx]:
                    if nbr in ring:
                        continue
                    bo = graph.order_between(idx, nbr)
                    if bo == SINGLE:
                        continue
                    nbr_in_ring = any(nbr in r for r in rings)
                    if nbr_in_ring and not arom_bit[nbr]:
                        move_to_next_ring = True
                        break
                    if bo == DOUBLE:
                        if graph.is_aromatic[nbr]:
                            pi_e += 1
                        else:
                            exo_double_bond = True
            if move_to_next_ring:
                continue

            can_be_aromatic = True
            for j in range(len(ring)):
                idx = ring[j]
                arom_bit[idx] = 1
                z = graph.atomic_num[idx]
                if (z == 6 or z == 7) and not is_sp2[idx]:
                    can_be_aromatic = False
            if not can_be_aromatic:
                continue

            if is_nos_in_ring and not exo_double_bond and (len(ring) % 2):
                pi_e += 2

            if pi_e > 2 and not ((pi_e - 2) % 4):
                arom_ring[i] = 1
                for j in range(len(ring)):
                    graph.is_aromatic[ring[j]] = 1

        old_n_arom_set = n_arom_set
        n_arom_set = 0
        arom_rings_all_set = True
        for i in range(n_rings):
            for j in range(len(rings[i])):
                if arom_bit[rings[i][j]]:
                    n_arom_set += 1
                else:
                    arom_rings_all_set = False

    for i in range(n_rings):
        if not arom_ring[i]:
            continue
        ring = rings[i]
        for j in range(len(ring)):
            next_in_ring = ring[0] if j == len(ring) - 1 else ring[j + 1]
            bi = graph.bond_between(ring[j], next_in_ring)
            if bi >= 0:
                graph.bond_order[bi] = AROMATIC
                graph.bond_is_aromatic[bi] = 1
    return arom_ring


# ---------------------------------------------------------------------------------
# 4. Ring-membership helpers used by the typing rules
# ---------------------------------------------------------------------------------


class RingMembership:
    def __init__(self, graph: MMFFGraph, rings: list[list[int]]) -> None:
        self.graph = graph
        self.rings = rings
        self.ring_is_aromatic = [_is_ring_aromatic(graph, r) for r in rings]
        # size -> atomIdx -> set(ringIdx)
        self.by_size: dict[int, dict[int, set[int]]] = {}
        self.in_aromatic_ring_of_size: dict[int, set[int]] = {}
        for ri, ring in enumerate(rings):
            size = len(ring)
            m = self.by_size.setdefault(size, {})
            for u in ring:
                m.setdefault(u, set()).add(ri)
            if self.ring_is_aromatic[ri]:
                s = self.in_aromatic_ring_of_size.setdefault(size, set())
                for u in ring:
                    s.add(u)
        self.sizes_by_atom: dict[int, set[int]] = {}
        for ring in rings:
            for u in ring:
                self.sizes_by_atom.setdefault(u, set()).add(len(ring))

    def is_atom_in_ring_of_size(self, idx: int, size: int) -> bool:
        s = self.sizes_by_atom.get(idx)
        return bool(s and size in s)

    def is_atom_in_ring(self, idx: int) -> bool:
        return idx in self.sizes_by_atom

    def num_rings(self, idx: int) -> int:
        c = 0
        for ring in self.rings:
            if idx in ring:
                c += 1
        return c

    def is_atom_in_aromatic_ring_of_size(self, idx: int, size: int) -> bool:
        s = self.in_aromatic_ring_of_size.get(size)
        return bool(s and idx in s)

    def are_atoms_in_same_ring_of_size(self, size: int, *idxs: int) -> bool:
        m = self.by_size.get(size)
        if not m:
            return False
        common = m.get(idxs[0])
        if not common:
            return False
        common = set(common)
        for k in range(1, len(idxs)):
            nxt = m.get(idxs[k])
            if not nxt:
                return False
            for ri in list(common):
                if ri not in nxt:
                    common.discard(ri)
            if not common:
                return False
        return len(common) > 0

    def are_atoms_in_same_aromatic_ring(self, idx1: int, idx2: int) -> bool:
        for m in self.by_size.values():
            a = m.get(idx1)
            b = m.get(idx2)
            if not a or not b:
                continue
            for ri in a:
                if ri in b and self.ring_is_aromatic[ri]:
                    return True
        return False


def _is_ring_aromatic(graph: MMFFGraph, ring: list[int]) -> bool:
    for i in range(len(ring) - 1):
        if graph.order_between(ring[i], ring[i + 1]) != AROMATIC:
            return False
    return True


def _is_atom_n_oxide(graph: MMFFGraph, idx: int) -> bool:
    if graph.atomic_num[idx] != 7 or graph.total_degree(idx) < 3:
        return False
    for to, _bi in graph.nbrs[idx]:
        if graph.atomic_num[to] == 8 and graph.total_degree(to) == 1:
            return True
    return False


# ---------------------------------------------------------------------------------
# 5. Heavy-atom typing
# ---------------------------------------------------------------------------------


def _set_mmff_heavy_atom_type(graph: MMFFGraph, rm: RingMembership, idx: int) -> int:
    atom_type = 0
    z = graph.atomic_num[idx]
    alpha_het: list[int] = []
    beta_het: list[int] = []
    alpha_or_beta_in_same_ring = False
    is_alpha_os = False
    is_beta_os = False
    is_nso2_or_nso3_or_ncn = False
    n_term_o_bonded_to_n = 0

    def is_het5(a: int) -> bool:
        return (graph.atomic_num[a] == 8) or (graph.atomic_num[a] == 16) \
            or (graph.atomic_num[a] == 7 and graph.total_degree(a) == 3 and not _is_atom_n_oxide(graph, a))

    if graph.is_aromatic[idx]:
        if rm.is_atom_in_aromatic_ring_of_size(idx, 5):
            if z == 6 or z == 7:
                for nbr, _b in graph.nbrs[idx]:
                    if not rm.is_atom_in_aromatic_ring_of_size(nbr, 5):
                        continue
                    if rm.are_atoms_in_same_ring_of_size(5, idx, nbr) and is_het5(nbr):
                        alpha_het.append(nbr)
                    for nbr2, _b2 in graph.nbrs[nbr]:
                        if nbr2 == idx:
                            continue
                        if not rm.is_atom_in_aromatic_ring_of_size(nbr2, 5):
                            continue
                        if rm.are_atoms_in_same_ring_of_size(5, idx, nbr2) and is_het5(nbr2):
                            beta_het.append(nbr2)
                is_alpha_os = any(graph.atomic_num[a] == 8 or graph.atomic_num[a] == 16 for a in alpha_het)
                is_beta_os = any(graph.atomic_num[a] == 8 or graph.atomic_num[a] == 16 for a in beta_het)
                if alpha_het and beta_het:
                    for a in alpha_het:
                        for b in beta_het:
                            if rm.are_atoms_in_same_ring_of_size(5, a, b):
                                alpha_or_beta_in_same_ring = True
                                break
                        if alpha_or_beta_in_same_ring:
                            break

            if z == 6:
                done = False
                if not beta_het:
                    n_n = 0
                    n_formal_charge = 0
                    n_in_aromatic_5_ring = 0
                    n_in_aromatic_6_ring = 0
                    for nbr, _b in graph.nbrs[idx]:
                        if graph.atomic_num[nbr] == 7 and graph.total_degree(nbr) == 3:
                            n_n += 1
                            if graph.formal_charge[nbr] > 0 and not _is_atom_n_oxide(graph, nbr):
                                n_formal_charge += 1
                            if rm.is_atom_in_aromatic_ring_of_size(nbr, 5):
                                n_in_aromatic_5_ring += 1
                            if rm.is_atom_in_aromatic_ring_of_size(nbr, 6):
                                n_in_aromatic_6_ring += 1
                    if ((((n_n == 2) and n_in_aromatic_5_ring) or ((n_n == 3) and (n_in_aromatic_5_ring == 2)))
                            and n_formal_charge and not n_in_aromatic_6_ring):
                        atom_type = 80  # CIM+
                        done = True
                if not done and len(alpha_het) == len(beta_het):
                    surrounded_by_benzene_c = True
                    surrounded_by_arom = True
                    for nbr, _b in graph.nbrs[idx]:
                        if graph.atomic_num[nbr] != 6 or not rm.is_atom_in_ring_of_size(nbr, 6):
                            surrounded_by_benzene_c = False
                        if rm.are_atoms_in_same_ring_of_size(5, idx, nbr) and not graph.is_aromatic[nbr]:
                            surrounded_by_arom = False
                    if ((not alpha_het and not beta_het and not surrounded_by_benzene_c and surrounded_by_arom)
                            or (alpha_het and beta_het and (not alpha_or_beta_in_same_ring or (not is_alpha_os and not is_beta_os)))):
                        atom_type = 78  # C5
                        done = True
                if not done and alpha_het and (not beta_het or is_alpha_os):
                    atom_type = 63
                    done = True
                if not done and beta_het and (not alpha_het or is_beta_os):
                    atom_type = 64
                    done = True
            elif z == 7:
                if _is_atom_n_oxide(graph, idx):
                    atom_type = 82
                elif not alpha_het and not beta_het:
                    atom_type = 39 if graph.total_degree(idx) == 3 else 76
                elif graph.total_degree(idx) == 3 and len(alpha_het) != len(beta_het):
                    atom_type = 81
                elif alpha_het and (not beta_het or is_alpha_os):
                    atom_type = 65
                elif beta_het and (not alpha_het or is_beta_os):
                    atom_type = 66
                elif alpha_het and beta_het:
                    atom_type = 79
            elif z == 8:
                atom_type = 59  # OFUR
            elif z == 16:
                atom_type = 44  # STHI

        if not atom_type and rm.is_atom_in_aromatic_ring_of_size(idx, 6):
            if z == 6:
                atom_type = 37
            elif z == 7:
                if _is_atom_n_oxide(graph, idx):
                    atom_type = 69
                elif graph.total_degree(idx) == 3:
                    atom_type = 58
                else:
                    atom_type = 38

    if atom_type:
        return atom_type

    def by_element() -> int:
        """The `switch (z)` block; every `break` of the JS switch is a `return` here."""
        nonlocal is_nso2_or_nso3_or_ncn, n_term_o_bonded_to_n
        atom_type = 0

        if z == 3:  # Lithium
            if graph.degree(idx) == 0:
                atom_type = 92
            return atom_type

        if z == 6:  # Carbon
            td = graph.total_degree(idx)
            if td == 4:
                if rm.is_atom_in_ring_of_size(idx, 3):
                    return 22
                if rm.is_atom_in_ring_of_size(idx, 4):
                    return 20
                return 1
            if td == 3:
                n_n2 = 0
                n_n3 = 0
                n_o = 0
                n_s = 0
                double_bonded_element = 0
                for nbr, _b in graph.nbrs[idx]:
                    if graph.order_between(nbr, idx) == DOUBLE:
                        double_bonded_element = graph.atomic_num[nbr]
                    if graph.total_degree(nbr) == 1:
                        if graph.atomic_num[nbr] == 8:
                            n_o += 1
                        elif graph.atomic_num[nbr] == 16:
                            n_s += 1
                    elif graph.atomic_num[nbr] == 7:
                        if graph.total_degree(nbr) == 3:
                            n_n3 += 1
                        elif graph.total_degree(nbr) == 2 and graph.order_between(nbr, idx) == DOUBLE:
                            n_n2 += 1
                if n_n3 >= 2 and not n_n2 and double_bonded_element == 7:
                    return 57
                if n_o == 2 or n_s == 2:
                    return 41
                if rm.is_atom_in_ring_of_size(idx, 4) and double_bonded_element == 6:
                    return 30
                if (double_bonded_element == 7 or double_bonded_element == 8
                        or double_bonded_element == 15 or double_bonded_element == 16):
                    return 3
                return 2
            if td == 2:
                return 4
            if td == 1:
                return 60
            return atom_type

        if z == 7:  # Nitrogen
            for nbr, _b in graph.nbrs[idx]:
                if graph.atomic_num[nbr] == 8 and graph.total_degree(nbr) == 1:
                    n_term_o_bonded_to_n += 1
                if graph.valence(idx) >= 3 and (graph.atomic_num[nbr] == 15 or graph.atomic_num[nbr] == 16):
                    n_o_bonded_to_sp = 0
                    for nbr2, _b2 in graph.nbrs[nbr]:
                        if graph.atomic_num[nbr2] == 8 and graph.total_degree(nbr2) == 1:
                            n_o_bonded_to_sp += 1
                    if not is_nso2_or_nso3_or_ncn:
                        is_nso2_or_nso3_or_ncn = (n_o_bonded_to_sp >= 2)

            td = graph.total_degree(idx)
            if td == 4:
                return 68 if _is_atom_n_oxide(graph, idx) else 34
            if td == 3:
                if graph.valence(idx) >= 4:
                    double_bonded_cn = False
                    for nbr, _b in graph.nbrs[idx]:
                        if graph.order_between(nbr, idx) != DOUBLE:
                            continue
                        double_bonded_cn = (graph.atomic_num[nbr] == 7 or graph.atomic_num[nbr] == 6)
                        if graph.atomic_num[nbr] == 6:
                            for nbr2, _b2 in graph.nbrs[nbr]:
                                if not double_bonded_cn:
                                    break
                                if nbr2 == idx:
                                    continue
                                double_bonded_cn = not (graph.atomic_num[nbr2] == 7 and graph.total_degree(nbr2) == 3)
                    if n_term_o_bonded_to_n == 1:
                        return 67
                    if n_term_o_bonded_to_n >= 2:
                        return 45
                    if double_bonded_cn:
                        return 54
                if graph.valence(idx) >= 3:
                    is_nco_or_ncs = False
                    is_ncn_plus = False
                    is_ngd_plus = False
                    is_nnn_or_nnc = False
                    is_nbr_c = False
                    is_nbr_benzene_c = False
                    element_double_bonded_to_c = 0
                    element_triple_bonded_to_c = 0
                    n_n2_bonded_to_c = 0
                    n_n3_bonded_to_c = 0
                    n_o_bonded_to_c = 0
                    n_s_bonded_to_c = 0

                    for nbr, _b in graph.nbrs[idx]:
                        if graph.atomic_num[nbr] == 6:
                            is_nbr_c = True
                            if graph.is_aromatic[nbr] and rm.is_atom_in_ring_of_size(nbr, 6):
                                is_nbr_benzene_c = True
                            n_n2_bonded_to_c = 0
                            n_n3_bonded_to_c = 0
                            n_o_bonded_to_c = 0
                            n_s_bonded_to_c = 0
                            n_formal_charge = 0
                            n_in_aromatic_6_ring = 0
                            for nbr2, _b2 in graph.nbrs[nbr]:
                                bo = graph.order_between(nbr, nbr2)
                                if bo == DOUBLE and (graph.atomic_num[nbr2] == 8 or graph.atomic_num[nbr2] == 16):
                                    is_nco_or_ncs = True
                                if bo == DOUBLE or (bo == AROMATIC and (graph.atomic_num[nbr2] == 6
                                        or (graph.atomic_num[nbr2] == 7 and rm.num_rings(nbr2) == 1))):
                                    element_double_bonded_to_c = graph.atomic_num[nbr2]
                                if bo == TRIPLE:
                                    element_triple_bonded_to_c = graph.atomic_num[nbr2]
                                if graph.atomic_num[nbr2] == 7 and graph.total_degree(nbr2) == 3:
                                    if graph.formal_charge[nbr2] == 1:
                                        n_formal_charge += 1
                                    if rm.is_atom_in_aromatic_ring_of_size(nbr, 6):
                                        n_in_aromatic_6_ring += 1
                                    n_o_bonded_to_n3 = 0
                                    for nbr3, _b3 in graph.nbrs[nbr2]:
                                        if graph.atomic_num[nbr3] == 8:
                                            n_o_bonded_to_n3 += 1
                                    if n_o_bonded_to_n3 < 2:
                                        n_n3_bonded_to_c += 1
                                if (graph.atomic_num[nbr2] == 7 and graph.total_degree(nbr2) == 2
                                        and (bo == DOUBLE or bo == AROMATIC)):
                                    n_n2_bonded_to_c += 1
                                if graph.is_aromatic[nbr2]:
                                    if graph.atomic_num[nbr2] == 8:
                                        n_o_bonded_to_c += 1
                                    if graph.atomic_num[nbr2] == 16:
                                        n_s_bonded_to_c += 1
                            if element_double_bonded_to_c == 7:
                                if (n_n3_bonded_to_c == 2 and not n_n2_bonded_to_c and n_formal_charge
                                        and not n_in_aromatic_6_ring and graph.total_degree(nbr) < 4):
                                    is_ncn_plus = True
                                if n_n3_bonded_to_c == 3:
                                    is_ngd_plus = True
                        if graph.atomic_num[nbr] == 7:
                            n_n_bonded_to_n = 0
                            n_o_bonded_to_n = 0
                            n_s_bonded_to_n = 0
                            for nbr2, _b2 in graph.nbrs[nbr]:
                                if graph.order_between(nbr, nbr2) != DOUBLE:
                                    continue
                                if graph.atomic_num[nbr2] == 6:
                                    for nbr3, _b3 in graph.nbrs[nbr2]:
                                        if nbr3 == nbr:
                                            continue
                                        if graph.atomic_num[nbr3] == 7:
                                            n_n_bonded_to_n += 1
                                        elif graph.atomic_num[nbr3] == 8:
                                            n_o_bonded_to_n += 1
                                        elif graph.atomic_num[nbr3] == 16:
                                            n_s_bonded_to_n += 1
                                    if not n_o_bonded_to_n and not n_s_bonded_to_n and not n_n_bonded_to_n and not is_nbr_benzene_c:
                                        is_nnn_or_nnc = True
                                if graph.atomic_num[nbr2] == 7 and not is_nbr_benzene_c:
                                    is_nnn_or_nnc = True

                    if is_nbr_c:
                        if element_triple_bonded_to_c == 7:
                            is_nso2_or_nso3_or_ncn = True
                        if is_ncn_plus:
                            return 55
                        if is_ngd_plus:
                            return 56
                        if ((not is_nco_or_ncs and not is_nso2_or_nso3_or_ncn)
                                and ((not n_o_bonded_to_c and not n_s_bonded_to_c and is_nbr_benzene_c)
                                     or (element_double_bonded_to_c == 6 or element_double_bonded_to_c == 7
                                         or element_double_bonded_to_c == 15 or element_triple_bonded_to_c == 6))):
                            return 40
                    if not is_nso2_or_nso3_or_ncn and (is_nco_or_ncs or is_nnn_or_nnc):
                        return 10
            if not atom_type and td == 2:
                val = graph.valence(idx)
                if val == 4:
                    is_isonitrile = False
                    for nbr, _b in graph.nbrs[idx]:
                        if graph.order_between(idx, nbr) == TRIPLE:
                            is_isonitrile = True
                            break
                    return 61 if is_isonitrile else 53
                if val == 3:
                    is_nitroso = False
                    is_imine_or_azo = False
                    for nbr, _b in graph.nbrs[idx]:
                        if graph.order_between(idx, nbr) != DOUBLE:
                            continue
                        is_nitroso = (graph.atomic_num[nbr] == 8 and n_term_o_bonded_to_n == 1)
                        is_imine_or_azo = (graph.atomic_num[nbr] == 6 or graph.atomic_num[nbr] == 7)
                    if is_nitroso and not is_imine_or_azo:
                        return 46
                    if is_imine_or_azo:
                        return 9
                if val >= 2:
                    is_nso = False
                    for nbr, _b in graph.nbrs[idx]:
                        if is_nso:
                            break
                        if graph.atomic_num[nbr] != 16:
                            continue
                        n_term_o_bonded_to_s = 0
                        for nbr2, _b2 in graph.nbrs[nbr]:
                            if graph.atomic_num[nbr2] == 8 and graph.total_degree(nbr2) == 1:
                                n_term_o_bonded_to_s += 1
                        is_nso = (n_term_o_bonded_to_s == 1)
                    if is_nso:
                        return 48
                    if not is_nso2_or_nso3_or_ncn:
                        return 62
            if not atom_type and is_nso2_or_nso3_or_ncn:
                return 43
            if not atom_type and td == 1:
                is_nsp = False
                is_nazt = False
                for nbr, _b in graph.nbrs[idx]:
                    if is_nsp or is_nazt:
                        break
                    is_nsp = (graph.order_between(idx, nbr) == TRIPLE)
                    if graph.atomic_num[nbr] == 7 and graph.total_degree(nbr) == 2:
                        for nbr2, _b2 in graph.nbrs[nbr]:
                            if is_nazt:
                                break
                            is_nazt = ((graph.atomic_num[nbr2] == 7 and graph.total_degree(nbr2) == 2)
                                       or (graph.atomic_num[nbr2] == 6 and graph.total_degree(nbr2) == 3))
                if is_nsp:
                    return 42
                if is_nazt:
                    return 47
            if not atom_type:
                atom_type = 8
            return atom_type

        if z == 8:  # Oxygen
            td = graph.total_degree(idx)
            if td == 3:
                return 49
            if td == 2:
                if graph.valence(idx) == 3:
                    return 51
                n_h_bonded_to_o = 0
                for nbr, _b in graph.nbrs[idx]:
                    if graph.atomic_num[nbr] == 1:
                        n_h_bonded_to_o += 1
                if n_h_bonded_to_o == 2:
                    return 70
                return 6
            if graph.degree(idx) <= 1:
                n_n_bonded_to_c_or_n_or_s = 0
                n_o_bonded_to_c_or_n_or_s = 0
                n_s_bonded_to_c_or_n_or_s = 0
                is_oxide_o_bonded_to_h = False
                is_carboxylate_o = False
                is_carbonyl_o = False
                is_oxide_o_bonded_to_c = False
                is_nitroso_o = False
                is_oxide_o_bonded_to_n = False
                is_n_oxide_o = False
                is_nitro_o = False
                is_thio_sulfinate_o = False
                is_sulfate_o = False
                is_sulfoxide_o = False
                is_phosphate_or_perchlorate_o = False

                for nbr, _b in graph.nbrs[idx]:
                    if (is_oxide_o_bonded_to_c or is_oxide_o_bonded_to_n or is_oxide_o_bonded_to_h or is_carboxylate_o
                            or is_nitro_o or is_n_oxide_o or is_thio_sulfinate_o or is_sulfate_o
                            or is_phosphate_or_perchlorate_o or is_carbonyl_o or is_nitroso_o or is_sulfoxide_o):
                        break
                    zn = graph.atomic_num[nbr]
                    bo = graph.order_between(idx, nbr)
                    if zn == 6 or zn == 7 or zn == 16:
                        for nbr2, _b2 in graph.nbrs[nbr]:
                            if graph.atomic_num[nbr2] == 7 and graph.total_degree(nbr2) == 2:
                                n_n_bonded_to_c_or_n_or_s += 1
                            if graph.atomic_num[nbr2] == 8 and graph.total_degree(nbr2) == 1:
                                n_o_bonded_to_c_or_n_or_s += 1
                            if graph.atomic_num[nbr2] == 16 and graph.total_degree(nbr2) == 1:
                                n_s_bonded_to_c_or_n_or_s += 1
                    is_oxide_o_bonded_to_h = (zn == 1)
                    if zn == 6:
                        is_carboxylate_o = (n_o_bonded_to_c_or_n_or_s == 2)
                        is_carbonyl_o = (bo == DOUBLE)
                        is_oxide_o_bonded_to_c = (bo == SINGLE and n_o_bonded_to_c_or_n_or_s == 1)
                    if zn == 7:
                        is_nitroso_o = (bo == DOUBLE)
                        if bo == SINGLE and n_o_bonded_to_c_or_n_or_s == 1:
                            is_oxide_o_bonded_to_n = (graph.total_degree(nbr) == 2 or graph.valence(nbr) == 3)
                            is_n_oxide_o = (graph.valence(nbr) == 4)
                        is_nitro_o = (n_o_bonded_to_c_or_n_or_s >= 2)
                    if zn == 16:
                        is_thio_sulfinate_o = (n_s_bonded_to_c_or_n_or_s == 1)
                        is_sulfate_o = (bo == SINGLE
                                        or (bo == DOUBLE and (n_o_bonded_to_c_or_n_or_s + n_n_bonded_to_c_or_n_or_s) > 1))
                        is_sulfoxide_o = (bo == DOUBLE and (n_o_bonded_to_c_or_n_or_s + n_n_bonded_to_c_or_n_or_s) == 1)
                    is_phosphate_or_perchlorate_o = (zn == 15 or zn == 17)
                if is_oxide_o_bonded_to_c or is_oxide_o_bonded_to_n or is_oxide_o_bonded_to_h:
                    return 35
                if (is_carboxylate_o or is_nitro_o or is_n_oxide_o or is_thio_sulfinate_o or is_sulfate_o
                        or is_phosphate_or_perchlorate_o):
                    return 32
                if is_carbonyl_o or is_nitroso_o or is_sulfoxide_o:
                    return 7
            return atom_type

        if z == 9:  # Fluorine
            if graph.degree(idx) == 1:
                atom_type = 11
            elif graph.degree(idx) == 0:
                atom_type = 89
            return atom_type

        if z == 11:
            if graph.degree(idx) == 0:
                atom_type = 93
            return atom_type
        if z == 12:
            if graph.degree(idx) == 0:
                atom_type = 99
            return atom_type
        if z == 14:
            return 19

        if z == 15:  # Phosphorus
            td = graph.total_degree(idx)
            if td == 4:
                atom_type = 25
            elif td == 3:
                atom_type = 26
            elif td == 2:
                atom_type = 75
            return atom_type

        if z == 16:  # Sulfur
            td = graph.total_degree(idx)
            if td == 3 or td == 4:
                n_o_or_n_bonded_to_s = 0
                n_s_bonded_to_s = 0
                is_c_double_bonded_to_s = False
                for nbr, _b in graph.nbrs[idx]:
                    if graph.atomic_num[nbr] == 6 and graph.order_between(idx, nbr) == DOUBLE:
                        is_c_double_bonded_to_s = True
                    if ((graph.degree(nbr) == 1 and graph.atomic_num[nbr] == 8)
                            or (graph.total_degree(nbr) == 2 and graph.atomic_num[nbr] == 7)):
                        n_o_or_n_bonded_to_s += 1
                    if graph.degree(nbr) == 1 and graph.atomic_num[nbr] == 16:
                        n_s_bonded_to_s += 1
                if (td == 3 and n_o_or_n_bonded_to_s == 2 and is_c_double_bonded_to_s) or td == 4:
                    return 18
                if (n_o_or_n_bonded_to_s and n_s_bonded_to_s) or (n_o_or_n_bonded_to_s == 2 and not is_c_double_bonded_to_s):
                    return 73
                return 17
            if td == 2:
                is_o_double_bonded_to_s = False
                for nbr, _b in graph.nbrs[idx]:
                    if graph.atomic_num[nbr] == 8 and graph.order_between(idx, nbr) == DOUBLE:
                        is_o_double_bonded_to_s = True
                return 74 if is_o_double_bonded_to_s else 15
            if graph.degree(idx) == 1:
                n_term_s_bonded_to_nbr = 0
                is_c_double_bonded_to_s = False
                for nbr, _b in graph.nbrs[idx]:
                    for nbr2, _b2 in graph.nbrs[nbr]:
                        if graph.atomic_num[nbr2] == 16 and graph.total_degree(nbr2) == 1:
                            n_term_s_bonded_to_nbr += 1
                    if graph.atomic_num[nbr] == 6 and graph.order_between(idx, nbr) == DOUBLE:
                        is_c_double_bonded_to_s = True
                return 16 if (is_c_double_bonded_to_s and n_term_s_bonded_to_nbr != 2) else 72
            return atom_type

        if z == 17:  # Chlorine
            if graph.total_degree(idx) == 4:
                n_o_bonded_to_cl = 0
                for nbr, _b in graph.nbrs[idx]:
                    if graph.atomic_num[nbr] == 8:
                        n_o_bonded_to_cl += 1
                if n_o_bonded_to_cl == 4:
                    return 77
            if graph.total_degree(idx) == 1:
                return 12
            if graph.degree(idx) == 0:
                return 90
            return atom_type

        if z == 19:
            if graph.degree(idx) == 0:
                atom_type = 94
            return atom_type
        if z == 20:
            if graph.degree(idx) == 0:
                atom_type = 96
            return atom_type
        if z == 26:
            if graph.degree(idx) == 0:
                if graph.formal_charge[idx] == 2:
                    atom_type = 87
                elif graph.formal_charge[idx] == 3:
                    atom_type = 88
            return atom_type
        if z == 29:
            if graph.degree(idx) == 0:
                if graph.formal_charge[idx] == 1:
                    atom_type = 97
                elif graph.formal_charge[idx] == 2:
                    atom_type = 98
            return atom_type
        if z == 30:
            if graph.degree(idx) == 0:
                atom_type = 95
            return atom_type
        if z == 35:
            if graph.degree(idx) == 1:
                atom_type = 13
            elif graph.degree(idx) == 0:
                atom_type = 91
            return atom_type
        if z == 53:
            if graph.degree(idx) == 1:
                atom_type = 14
            return atom_type
        return atom_type

    return by_element()


# ---------------------------------------------------------------------------------
# 6. Hydrogen typing
# ---------------------------------------------------------------------------------


def _set_mmff_hydrogen_type(graph: MMFFGraph, atom_types: list[int], idx: int) -> int:
    atom_type = 0
    for nbr, _b in graph.nbrs[idx]:
        zn = graph.atomic_num[nbr]
        if zn == 6 or zn == 14:
            atom_type = 5
            break
        if zn == 7:
            t = atom_types[nbr]
            if t in (8, 39, 62, 67, 68):
                atom_type = 23
            elif t in (34, 54, 55, 56, 58, 81):
                atom_type = 36
            elif t == 9:
                atom_type = 27
            else:
                atom_type = 28
            break
        if zn == 8:
            t = atom_types[nbr]
            if t == 49:
                atom_type = 50
                break
            if t == 51:
                atom_type = 52
                break
            if t == 70:
                atom_type = 31
                break
            if t == 6:
                is_hocc_or_hocn = False
                is_hoco = False
                is_hop = False
                is_hos = False
                for nbr2, _b2 in graph.nbrs[nbr]:
                    if graph.atomic_num[nbr2] == 6:
                        for nbr3, _b3 in graph.nbrs[nbr2]:
                            if nbr3 == nbr:
                                continue
                            bo = graph.order_between(nbr2, nbr3)
                            if ((graph.atomic_num[nbr3] == 6 or graph.atomic_num[nbr3] == 7)
                                    and (bo == DOUBLE or bo == AROMATIC)):
                                is_hocc_or_hocn = True
                            if graph.atomic_num[nbr3] == 8 and bo == DOUBLE:
                                is_hoco = True
                    if graph.atomic_num[nbr2] == 15:
                        is_hop = True
                    if graph.atomic_num[nbr2] == 16:
                        is_hos = True
                if is_hoco or is_hop:
                    atom_type = 24
                    break
                if is_hocc_or_hocn:
                    atom_type = 29
                    break
                if is_hos:
                    atom_type = 33
                    break
            atom_type = 21
            break
        if zn == 15 or zn == 16:
            atom_type = 71
            break
    return atom_type


# ---------------------------------------------------------------------------------
# 7. MMFF94 formal charges
# ---------------------------------------------------------------------------------


def _compute_mmff_formal_charges(graph: MMFFGraph, rm: RingMembership, atom_types: list[int]) -> list[float]:
    n = graph.n
    f_charges = [0.0] * n

    for idx in range(n):
        atom_type = atom_types[idx]
        f_chg = 0.0

        if atom_type == 32 or atom_type == 72:
            for nbr, _b in graph.nbrs[idx]:
                nbr_atom_type = atom_types[nbr]
                n_sec_n_bonded_to_nbr = 0
                n_term_os_bonded_to_nbr = 0
                for nbr2, _b2 in graph.nbrs[nbr]:
                    if graph.atomic_num[nbr2] == 7 and graph.degree(nbr2) == 2 and not graph.is_aromatic[nbr2]:
                        n_sec_n_bonded_to_nbr += 1
                    if (graph.atomic_num[nbr2] == 8 or graph.atomic_num[nbr2] == 16) and graph.degree(nbr2) == 1:
                        n_term_os_bonded_to_nbr += 1
                if graph.atomic_num[nbr] == 16 and n_term_os_bonded_to_nbr == 2 and n_sec_n_bonded_to_nbr == 1:
                    n_sec_n_bonded_to_nbr = 0
                if graph.atomic_num[nbr] == 6 and n_term_os_bonded_to_nbr:
                    f_chg = -1.0 if (n_term_os_bonded_to_nbr == 1) \
                        else -((n_term_os_bonded_to_nbr - 1) / n_term_os_bonded_to_nbr)
                    break
                if nbr_atom_type == 45 and n_term_os_bonded_to_nbr == 3:
                    f_chg = -1.0 / 3.0
                    break
                if nbr_atom_type == 25 and n_term_os_bonded_to_nbr:
                    f_chg = 0.0 if (n_term_os_bonded_to_nbr == 1) \
                        else -((n_term_os_bonded_to_nbr - 1) / n_term_os_bonded_to_nbr)
                    break
                if nbr_atom_type == 18 and n_term_os_bonded_to_nbr:
                    f_chg = 0.0 if ((n_sec_n_bonded_to_nbr + n_term_os_bonded_to_nbr) == 2) \
                        else -(((n_sec_n_bonded_to_nbr + n_term_os_bonded_to_nbr) - 2) / n_term_os_bonded_to_nbr)
                    break
                if nbr_atom_type == 73 and n_term_os_bonded_to_nbr:
                    f_chg = 0.0 if (n_term_os_bonded_to_nbr == 1) \
                        else -((n_term_os_bonded_to_nbr - 1) / n_term_os_bonded_to_nbr)
                    break
                if nbr_atom_type == 77 and n_term_os_bonded_to_nbr:
                    f_chg = -(1.0 / n_term_os_bonded_to_nbr)
                    break
        elif atom_type == 76:
            ri = next((k for k, r in enumerate(rm.rings) if idx in r), -1)
            if ri >= 0:
                n_nitrogens_in_5_ring = 0
                for u in rm.rings[ri]:
                    if atom_types[u] == 76:
                        n_nitrogens_in_5_ring += 1
                if n_nitrogens_in_5_ring:
                    f_chg = -(1.0 / n_nitrogens_in_5_ring)
        elif atom_type == 55 or atom_type == 56 or atom_type == 81:
            # Share the total formal charge of the conjugated amidinium/guanidinium/imidazolium
            # system across every type-55/56/81 nitrogen it contains.
            f_chg = float(graph.formal_charge[idx])
            n_conj = 1
            old_n_conj = 0
            conj = [0] * n
            conj[idx] = 1
            while n_conj > old_n_conj:
                old_n_conj = n_conj
                for i in range(n):
                    if not conj[i]:
                        continue
                    for nbr, _b in graph.nbrs[i]:
                        nt = atom_types[nbr]
                        if nt != 57 and nt != 80:
                            continue
                        for nbr2, _b2 in graph.nbrs[nbr]:
                            nt2 = atom_types[nbr2]
                            if nt2 != 55 and nt2 != 56 and nt2 != 81:
                                continue
                            if not conj[nbr2]:
                                conj[nbr2] = 1
                                f_chg += graph.formal_charge[nbr2]
                                n_conj += 1
            if n_conj:
                f_chg /= n_conj
        elif atom_type == 61:
            for nbr, _b in graph.nbrs[idx]:
                if atom_types[nbr] == 42:
                    f_chg = 1.0
        elif atom_type in (34, 49, 51, 54, 58, 92, 93, 94, 97):
            f_chg = 1.0
        elif atom_type in (87, 95, 96, 98, 99):
            f_chg = 2.0
        elif atom_type == 88:
            f_chg = 3.0
        elif atom_type in (35, 62, 89, 90, 91):
            f_chg = -1.0

        f_charges[idx] = f_chg
    return f_charges


# ---------------------------------------------------------------------------------
# 8. Public entry point
# ---------------------------------------------------------------------------------


@dataclass
class MMFF94Perception:
    """MMFF94 perception result for one molecular graph."""

    atom_types: list[int]
    type_symbols: list[str]
    formal_charges: list[float]
    aromatic_atoms: list[bool]
    aromatic_bonds: list[bool]
    rings: list[list[int]]


def _perceive_graph_aromaticity(
    atoms: list[dict[str, Any]],
    bonds: list[dict[str, Any]],
    *,
    tolerant: bool = False,
) -> tuple[MMFFGraph, list[list[int]]]:
    graph = MMFFGraph(atoms, bonds, tolerant=tolerant)
    # Aromatic bonds given without an integer order are Kekulized first: aromaticity is
    # re-perceived from a Kekule structure, never taken from an input flag.
    kekulize_aromatic_bonds(graph, atoms)
    rings = perceive_rings(graph)
    input_aromatic_bonds = [1 if b.get("aromatic") else 0 for b in bonds]
    is_sp2 = _assign_hybridization(graph, input_aromatic_bonds)
    set_mmff_aromaticity(graph, rings, is_sp2)
    return graph, rings


def perceive_aromaticity(atoms: list[dict[str, Any]], bonds: list[dict[str, Any]]) -> dict[str, Any]:
    """Perceives ring aromaticity alone, for force fields that only need resonance flags
    (UFF's `C_R` / `N_R` / `O_R` / `S_R`) rather than full MMFF94 atom types.

    Runs the same verified 4n+2 pi-electron model as `assign_mmff94_types`, so a 5-membered
    heteroaromatic such as thiophene, pyrrole, furan, imidazole or oxazole is perceived
    aromatic exactly as a 6-membered ring is.  Elements outside the MMFF94 library are
    tolerated and simply never perceived aromatic.

    Mirror of `perceiveAromaticity` in `viewer/mmff94.mjs`.
    """
    graph, rings = _perceive_graph_aromaticity(atoms, bonds, tolerant=True)
    return {
        "aromatic_atoms": [bool(x) for x in graph.is_aromatic],
        "aromatic_bonds": [bool(x) for x in graph.bond_is_aromatic],
        "rings": rings,
    }


def assign_mmff94_types(atoms: list[dict[str, Any]], bonds: list[dict[str, Any]]) -> MMFF94Perception:
    """Assigns MMFF94 atom types, aromaticity and formal charges from a raw chemical graph.

    `atoms`: [{element, formalCharge?}], all atoms with hydrogens explicit.  No aromatic
    flag is read from atoms: ring aromaticity is re-perceived from the bond orders alone.
    `bonds`: [{i, j, order?, kekuleOrder?, aromatic?}] with Kekule bond orders (1, 2 or 3);
    `kekuleOrder` (or `kekule_order`) wins over `order` when present, so graphs whose
    aromatic bonds carry order 1.5 are handled.

    Raises `MoleculeRefusalError` naming the atom index, element and rule violated.
    """
    graph, rings = _perceive_graph_aromaticity(atoms, bonds)
    rm = RingMembership(graph, rings)

    atom_types = [0] * graph.n
    for i in range(graph.n):
        if graph.atomic_num[i] == 1:
            continue
        atom_types[i] = _set_mmff_heavy_atom_type(graph, rm, i)
        if not atom_types[i]:
            raise MoleculeRefusalError(
                f"Atom {i} ({atoms[i].get('element')}): no MMFF94 atom type for connectivity "
                f"{graph.total_degree(i)}, bond-order sum {graph.valence(i)}, formal charge "
                f"{graph.formal_charge[i]}",
                atom_index=i,
                element=atoms[i].get("element"),
                rule="mmff94_heavy_atom_untypeable",
            )
    for i in range(graph.n):
        if graph.atomic_num[i] != 1:
            continue
        atom_types[i] = _set_mmff_hydrogen_type(graph, atom_types, i)
        if not atom_types[i]:
            attached = ",".join(str(atoms[to].get("element")) for to, _b in graph.nbrs[i]) or "none"
            raise MoleculeRefusalError(
                f"Atom {i} (H): no MMFF94 hydrogen type; attached to [{attached}]",
                atom_index=i,
                element="H",
                rule="mmff94_hydrogen_untypeable",
            )

    formal_charges = _compute_mmff_formal_charges(graph, rm, atom_types)

    return MMFF94Perception(
        atom_types=atom_types,
        type_symbols=[MMFF94_TYPE_SYMBOLS.get(t, str(t)) for t in atom_types],
        formal_charges=formal_charges,
        aromatic_atoms=[bool(a) for a in graph.is_aromatic],
        aromatic_bonds=[bool(a) for a in graph.bond_is_aromatic],
        rings=rings,
    )
