# structure-codec

chemical graph reader, valence and aromaticity perceives, force-field parameterizer, and 3d coordinate serializer running identically in the reference cli and the browser.

## state

- molecular graph: elements, formal charges, hybridizations, aromatic ring memberships, stereocenters (`R`/`S`, `E`/`Z`), and bond orders
- rotatable dihedral bond index and rigid ring or amide fragment partitions
- 3d coordinate frames `X: [N, 3]` in angstroms with per-conformer metadata

## capabilities

- parse standard `SDF` / `MOL` (`V2000` and `V3000`), `XYZ`, `PDB` pocket subsets, and canonical `SMILES` strings into typed molecular graphs
- assign Merck Molecular Force Field (`MMFF94`) or Universal Force Field (`UFF`) atom types, covalent constants, and Gasteiger-Marsili or MMFF94 partial charges deterministically [partial: standalone zero-backend UFF atom typing and Gasteiger-Marsili PEOE charges plus pre-typed MMFF94 JSON topology evaluation implemented; standalone zero-RDKit MMFF94 SMARTS ring/aromaticity typer deferred]
- embed initial 3d coordinates from 2d graphs or `SMILES` via distance-geometry bounds smoothing and chiral volume constraints
- export relaxed conformers and ligand poses as multi-record `SDF` or `PDB` files and shareable `#mol=` url fragments [partial: multi-record V2000 SDF and `#mol=` url fragment export implemented; ligand pose PDB export deferred]

## interfaces

exposes:
- typed topology bundles ready for scalar cpu or batched gpu evaluation
- named refusal diagnostics for unsupported elements, hypervalent states outside parameter tables, or malformed input records

depends on:
- embedded parameter tables for supported organic and bio-inorganic atom types

## invariants

- parameter assignment is invariant to input atom numbering: permuting atom order in an `SDF` record permutes force vectors identically and preserves total energy within `1e-11 kcal/mol`
- tetrahedral (`R`/`S`) and double-bond (`E`/`Z`) stereochemistry declared in input `SDF` or `SMILES` is preserved across initial 3d embedding
