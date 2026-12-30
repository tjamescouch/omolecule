# structure-codec

chemical graph, biopolymer, macrocycle, metalloprotein, and periodic crystal parser, valence/protonation/tautomer perceiver, force-field parameterizer, and 3d coordinate serializer running identically in the reference cli and the browser.

## state

- molecular graph: elements, isotopes, formal charges, hybridizations, aromaticity & Hückel ring systems, CIP tetrahedral (`R`/`S`), axial/atropisomeric (`M`/`P`), and alkene (`E`/`Z`) stereocenters, and bond orders
- biopolymer & crystal hierarchy: chains, residue numbers, insertion codes, disulfide/covalent cross-links, cofactors, crystallographic waters, space-group symmetry operators, and triclinic `3 x 3` unit-cell parameters `(a, b, c, α, β, γ)`
- rotatable dihedral bond indices, ring-pucker coordinates (Cremer-Pople), and rigid ring or amide fragment partitions
- 3d coordinate frames in angstroms with per-conformer energy, free-energy, and Boltzmann weight metadata

## capabilities

- parse standard `SDF` / `MOL` (`V2000` and `V3000`), `XYZ`, cropped `PDB` pocket subsets, and canonical `SMILES` strings into typed molecular graphs
- parse full multi-chain experimental `mmCIF` / `PDBx`, `MOL2`, periodic crystallographic `CIF` / `POSCAR`, and macromolecular `FASTA` / `HELM` peptide-macrocycle sequences with alternate-location (`altLoc`) occupancy resolution and biological-assembly expansion [not-implemented: `V2000`/`V3000` `SDF`, `XYZ`, cropped `PDB`, and `SMILES` are parsed today; full `mmCIF`, `MOL2`, crystallographic `CIF`, and `HELM` biopolymer codecs are not yet built]
- assign Universal Force Field (`UFF`) atom types and Gasteiger-Marsili partial charges natively from raw chemical graphs, and evaluate full Merck Molecular Force Field (`MMFF94`) topologies with exact parity against `RDKit` [partial: zero-backend `UFF` typing with Gasteiger-Marsili charges and pre-typed `MMFF94` topology evaluation are implemented; standalone in-browser `MMFF94` SMARTS ring and aromaticity perception without pre-typed parameters is deferred]
- assign direct chemical-perception `SMIRNOFF` (`OpenFF Sage 2.x`), `AMBER ff19SB` protein, `TIP3P`/`OPC` water, and `AM1-BCC` / graph-equilibrated bond-charge-increment electrostatics completely zero-backend in the browser [not-implemented: `UFF` and `MMFF94` parameterizations are implemented; zero-backend `OpenFF SMIRNOFF` and `AMBER ff19SB` biopolymer parameterizers are not yet built]
- enumerate physiological microspecies (`pH 2..12`), Henderson-Hasselbalch micro-`pKa` states, keto-enol/prototropic tautomers, and tetrahedral nitrogen inversions ranked by aqueous solvation + tight-binding free energy [not-implemented: input protonation and formal charges are preserved verbatim today; automated microspecies/tautomer enumeration is not yet built]
- extend covalent, SMARTS torsional, and coordination force-field library coverage beyond core organic, halogen, and main-group elements (`H`, `B`, `C`, `N`, `O`, `F`, `Si`, `P`, `S`, `Cl`, `Br`, `I`, and alkali/alkaline-earth/zinc ions) to organometallics, transition-metal warheads (`Fe`, `Cu`, `Pt`, `Ru`, `Pd`), hypervalent chalcogens, boronic acids, and macrocyclic covalent modifiers [not-implemented: parameter tables currently cover core organic/main-group `UFF` types and `MMFF94` organic topologies; out-of-library elements and coordination states are refused by name]
- embed initial 3d coordinates from 2d graphs or `SMILES` via distance-geometry bounds smoothing, ring-closure ETKDG-style torsion preferences, and chiral volume constraints
- export relaxed conformers, trajectories, and ligand-receptor complexes as multi-record `SDF`, `PDB`, `mmCIF`, compressed binary trajectory frames, and shareable `#mol=` url fragments [partial: multi-record `V2000` `SDF` and `#mol=` url fragment export are implemented; full ligand-receptor complex `PDB`/`mmCIF` and binary trajectory exports are deferred]

## interfaces

exposes:
- typed topology bundles ready for scalar float64 cpu or batched float32 webgpu evaluation
- named refusal diagnostics identifying the atom index, residue, element symbol, and valence or typing rule violated

depends on:
- embedded force-field parameter tables (`UFF`, `MMFF94`, and planned `OpenFF`/`AMBER`) for supported organic, biopolymer, and bio-inorganic atom types

## invariants

- parameter assignment is invariant to input atom numbering: permuting atom order in an `SDF` record permutes force vectors identically and preserves total energy within `1e-11 kcal/mol`
- tetrahedral (`R`/`S`) and double-bond (`E`/`Z`) stereochemistry declared in input `SDF` or `SMILES` is preserved across initial 3d embedding
