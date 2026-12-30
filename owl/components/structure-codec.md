# structure-codec

chemical graph parser, valence and aromaticity perceiver, force-field parameterizer, and 3d coordinate serializer running identically in the reference cli and the browser.

## state

- molecular graph: elements, formal charges, hybridizations, aromatic ring memberships, stereocenters (`R`/`S`, `E`/`Z`), and bond orders
- rotatable dihedral bond indices and rigid ring or amide fragment partitions
- 3d coordinate frames in angstroms with per-conformer energy and weight metadata

## capabilities

- parse standard `SDF` / `MOL` (`V2000` and `V3000`), `XYZ`, cropped `PDB` pocket subsets, and canonical `SMILES` strings into typed molecular graphs
- assign Universal Force Field (`UFF`) atom types and Gasteiger-Marsili partial charges natively from raw chemical graphs, and evaluate full Merck Molecular Force Field (`MMFF94`) topologies with exact parity against `RDKit` [partial: zero-backend `UFF` typing with Gasteiger-Marsili charges, standalone `MMFF94` ring, aromaticity, atom-type and formal-charge perception from a raw Kekule graph, and pre-typed `MMFF94` topology evaluation are implemented; standalone `MMFF94` bond-charge-increment partial charges and covalent, torsional and van der Waals parameter assignment still require a pre-typed bundle, because they need the Merck `MMFF94` `*.PAR` numeric tables that this repository does not redistribute]
- perceive `MMFF94` atom types from a raw Kekule chemical graph alone — element symbols, formal charges and integer bond orders, with no aromatic flags, hybridization, ring membership or force-field parameters supplied — by running, in this order, symmetrized smallest-set-of-smallest-rings perception, sigma-bond-plus-lone-pair hybridization over the Kekule structure, the `MMFF94` `4n+2` pi-electron ring aromaticity model iterated to a fixed point, 5-ring alpha and beta heteroatom classification, heavy-atom typing, and finally hydrogen typing from the already-assigned type of the attached heavy atom
- accept an aromatic ring system given only as aromatic bond flags, with no integer bond orders, and Kekulize it by maximum matching over the aromatic subgraph before perceiving `MMFF94` aromaticity, so that lowercase `SMILES`, resonance-averaged `1.5` bond orders and explicit Kekule orders all yield identical atom types
- assign `MMFF94` formal charges per atom type, sharing charge across the `2` or `3` terminal oxygens or sulfurs of a (thio)carboxylate, carbonate, nitrate, phosphate, sulfonate, sulfinate or perchlorate group, across the type-`76` nitrogens of a 5-ring aromatic anion, and across every type-`55`, `56` or `81` nitrogen of a conjugated amidinium, guanidinium or imidazolium system
- perceive Kekule aromaticity for `UFF` typing of ring systems parsed from `SDF`, `XYZ` and `PDB` coordinate records [partial: only 6-membered carbocyclic and azacyclic rings with three alternating double bonds are promoted; 5-membered heteroaromatics such as thiophene, pyrrole and furan parsed from coordinate records keep `C_2` / `S_3_2` / `N_3` / `O_3` instead of `C_R` / `S_R` / `N_R` / `O_R`, while the same rings written as lowercase `SMILES` are flagged correctly]
- extend covalent, SMARTS torsional, and coordination force-field library coverage beyond core organic, halogen, and main-group elements (`H`, `B`, `C`, `N`, `O`, `F`, `Si`, `P`, `S`, `Cl`, `Br`, `I`, and alkali/alkaline-earth/zinc ions) to organometallics, transition-metal warheads, hypervalentchalcogens, and macrocyclic covalent modifiers [not-implemented: parameter tables currently cover core organic/main-group `UFF` types and `MMFF94` organic topologies; out-of-library elements and coordination states are refused by name]
- embed initial 3d coordinates from 2d graphs or `SMILES` via distance-geometry bounds smoothing and chiral volume constraints
- export relaxed conformers and ligand poses as multi-record `SDF` or `PDB` files and shareable `#mol=` url fragments [partial: multi-record `V2000` `SDF` and `#mol=` url fragment export are implemented; ligand-receptor complex `PDB` export is deferred]

## interfaces

exposes:
- typed topology bundles ready for scalar float64 cpu or batched float32 webgpu evaluation
- named refusal diagnostics identifying the atom index, element symbol, and valence or typing rule violated
- `MMFF94` numeric atom types in `1`-`99` paired with their symbolic names (`CR`, `CB`, `NPYL`, `O2CM`, `NGD+`, ...), per-atom `MMFF94` formal charges, and the perceived aromatic atom and ring-bond flags

depends on:
- embedded force-field parameter tables for supported organic and bio-inorganic atom types
- `MMFF94` bond-stretch, angle-bend, stretch-bend, torsion, out-of-plane, van der Waals, partial-bond-charge and bond-charge-increment tables keyed by the perceived atom types [unclear: the only published `MMFF94` parameter tables carry Merck's 1994-1996 copyright with no redistribution grant, so whether this repository embeds them, reads them at run time from a file the user supplies, or fetches them on demand is an open licensing decision; `MMFF94` atom typing and formal charges need none of them and are embedded]

## invariants

- parameter assignment is invariant to input atom numbering: permuting atom order in an `SDF` record permutes force vectors identically and preserves total energy within `1e-11 kcal/mol`
- tetrahedral (`R`/`S`) and double-bond (`E`/`Z`) stereochemistry declared in input `SDF` or `SMILES` is preserved across initial 3d embedding
- standalone `MMFF94` atom types and symmetrized-SSSR ring membership match `RDKit` `MMFF94` exactly, and `MMFF94` formal charges within `1e-12` e, for every atom of all `250` molecules of the differential corpus, in both the reference cli and the browser
- `MMFF94` atom types and formal charges are invariant to input atom numbering: permuting atom order permutes both identically
- `MMFF94` formal charges reproduce the force field's own charge-sharing rules rather than the molecular formal charge, so they need not sum to it: neutral `O=C=O` carries `-0.5` on each oxygen under the terminal-oxygen sharing rule, matching `RDKit`
- `MMFF94` perception never blocks a frame: a `50`-atom ligand types in under `0.2 ms` and a `350`-atom pocket subset in under `3 ms` in the browser
- an atom with no `MMFF94` atom type is refused by name as `mmff94_element_not_in_library`, `mmff94_heavy_atom_untypeable`, `mmff94_hydrogen_untypeable` or `mmff94_kekulization_failed`, carrying the atom index, element symbol and the connectivity, bond-order sum and formal charge that could not be typed, rather than falling back to a neighbouring type
- the reference cli and the browser agree with each other on every perceived `MMFF94` atom type and formal charge without `rdkit` present, so zero-backend typing is verifiable from the two engines alone
- `MMFF94s` planar-nitrogen out-of-plane and torsion parameters are not perceived [not-implemented: only the `MMFF94` variant is typed; `MMFF94s` shares this atom typing but needs its own out-of-plane and torsion tables]
