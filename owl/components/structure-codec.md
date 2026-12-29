# structure-codec

chemical graph parser, valence and aromaticity perceiver, force-field parameterizer, and 3d coordinate serializer running identically in the reference cli and the browser.

## state

- molecular graph: elements, formal charges, hybridizations, aromatic ring memberships, stereocenters (`R`/`S`, `E`/`Z`), and bond orders
- rotatable dihedral bond indices and rigid ring or amide fragment partitions
- 3d coordinate frames in angstroms with per-conformer energy and weight metadata

## capabilities

- parse standard `SDF` / `MOL` (`V2000` and `V3000`), `XYZ`, cropped `PDB` pocket subsets, and canonical `SMILES` strings into typed molecular graphs
- assign Universal Force Field (`UFF`) atom types and Gasteiger-Marsili partial charges natively from raw chemical graphs, and evaluate full Merck Molecular Force Field (`MMFF94`) topologies with exact parity against `RDKit` [partial: zero-backend `UFF` typing with Gasteiger-Marsili charges and pre-typed `MMFF94` topology evaluation are implemented; standalone in-browser `MMFF94` SMARTS ring and aromaticity perception without pre-typed parameters is deferred]
- extend covalent, SMARTS torsional, and coordination force-field library coverage beyond core organic, halogen, and main-group elements (`H`, `B`, `C`, `N`, `O`, `F`, `Si`, `P`, `S`, `Cl`, `Br`, `I`, and alkali/alkaline-earth/zinc ions) to organometallics, transition-metal warheads, hypervalentchalcogens, and macrocyclic covalent modifiers [not-implemented: parameter tables currently cover core organic/main-group `UFF` types and `MMFF94` organic topologies; out-of-library elements and coordination states are refused by name]
- embed initial 3d coordinates from 2d graphs or `SMILES` via distance-geometry bounds smoothing and chiral volume constraints
- export relaxed conformers and ligand poses as multi-record `SDF` or `PDB` files and shareable `#mol=` url fragments [partial: multi-record `V2000` `SDF` and `#mol=` url fragment export are implemented; ligand-receptor complex `PDB` export is deferred]

## interfaces

exposes:
- typed topology bundles ready for scalar float64 cpu or batched float32 webgpu evaluation
- named refusal diagnostics identifying the atom index, element symbol, and valence or typing rule violated

depends on:
- embedded force-field parameter tables for supported organic and bio-inorganic atom types

## invariants

- parameter assignment is invariant to input atom numbering: permuting atom order in an `SDF` record permutes force vectors identically and preserves total energy within `1e-11 kcal/mol`
- tetrahedral (`R`/`S`) and double-bond (`E`/`Z`) stereochemistry declared in input `SDF` or `SMILES` is preserved across initial 3d embedding
