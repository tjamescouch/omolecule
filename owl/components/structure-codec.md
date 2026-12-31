# structure-codec

chemical graph parser, valence and stereocenter perceiver, force-field parameterizer, 3d coordinate embedder, and serializer running with matching semantics in python and the browser.

## state

- molecular graph: elements, atomic numbers, atomic masses (`amu`), formal charges (`e`), hybridizations (`s`, `sp`, `sp2`, `sp3`, `aromatic`), small ring systems, tetrahedral (`@` / `@@`, `R`/`S`) chiral centers, directional (`/` / `\`, `E`/`Z`) alkene stereobonds, and bond orders
- cropped receptor pocket records: atom names, residue names and sequence numbers, chain identifiers, coordinates (`Å`), residue partial charges, van der Waals parameters, and backbone vs side-chain flags
- rotatable dihedral bond definitions with downstream moving-atom partitions
- 3d coordinate frames (`Å`) with per-conformer energy (`kcal/mol`), relative energy `ΔE`, and Boltzmann population metadata

## capabilities

- parse `SMILES`, `SDF` / `MOL` (`V2000` and `V3000`), `XYZ`, pre-typed topology `JSON`, `#mol=` url share fragments, and cropped `PDB` receptor pockets into typed molecular topologies
- parse full multi-chain `mmCIF` / `PDBx`, `MOL2`, periodic crystallographic `CIF` / `POSCAR`, and `FASTA` / `HELM` biopolymer sequences [not-implemented: `SMILES`, `V2000`/`V3000` `SDF`, `XYZ`, and cropped `PDB` are parsed today; `mmCIF`, `MOL2`, periodic `CIF`, and `HELM` parsers are not yet built]
- assign Universal Force Field (`UFF`) atom types, bond/angle/torsion/improper parameters, and permutation-invariant Gasteiger-Marsili (`PEOE`) partial charges natively from raw chemical graphs, and evaluate full Merck Molecular Force Field (`MMFF94`) parameter bundles with exact parity against `RDKit` [partial: native zero-backend `UFF` + `PEOE` parameterization and pre-typed `MMFF94` topology evaluation are implemented; standalone SMARTS-driven `MMFF94` atom typing without pre-typed bundles is deferred]
- assign `OpenFF SMIRNOFF`, `AMBER ff19SB`, and `AM1-BCC` partial charges natively in the browser [not-implemented: `UFF` and `MMFF94` are implemented; `SMIRNOFF` and `AMBER ff19SB` parameterizers are not yet built]
- enumerate pH-dependent protonation microspecies and prototropic tautomers [not-implemented: input protonation states and formal charges are preserved verbatim today]
- cover core organic, halogen, main-group, and bio-inorganic elements (`H`, `B`, `C`, `N`, `O`, `F`, `Na`, `Mg`, `Si`, `P`, `S`, `Cl`, `K`, `Ca`, `Zn`, `Br`, `I`) and refuse out-of-library transition metals or hypervalent states explicitly by name
- embed deterministic 3d coordinates from 2d graphs or `SMILES` via Floyd-Warshall distance-bounds smoothing, metric-matrix spectral embedding, `sp2` planarity restraints, and signed chiral volume plus `1-4` `E`/`Z` distance bounds
- export relaxed conformers and ensembles as multi-record `V2000` `SDF` text and URL-safe `#mol=` share fragments [partial: `V2000` `SDF` and `#mol=` exports are implemented; full complex `mmCIF` and binary trajectory exports are deferred]

## interfaces

exposes:
- `parse_smiles`, `parse_sdf`, `parse_xyz`, `parse_structure`, `from_topology_json`, `write_sdf`, `encode_mol_hash`, and `decode_mol_hash` in `src/omolecule.py` (with matching ES module exports in `viewer/codec.mjs`)
- `parse_pocket_pdb` in `src/pocket.py` and `parsePocketPDB` in `viewer/codec.mjs`
- `MoleculeRefusalError` carrying `atom_index` (`atomIndex`), `element`, and `rule` diagnostics

depends on:
- embedded `ELEMENTS` and `UFF_TYPES` physical parameter tables

## invariants

- parameter assignment and Gasteiger-Marsili partial charges are invariant to input atom and bond ordering: permuting atom order in an `SDF` record permutes partial charges (`< 1e-14 e`) and force vectors (`< 1e-11 kcal/(mol·Å)`) identically while preserving total energy within `1e-11 kcal/mol`
- net Gasteiger-Marsili partial charge equals the sum of formal charges within `1e-10 e` across neutral, cationic, anionic, and zwitterionic molecules
- tetrahedral (`@` vs `@@`) signed chiral volumes and double-bond (`/` vs `\`, `E` vs `Z`) dihedrals declared in `SMILES` retain their stereochemical configuration across both initial 3d embedding and full `L-BFGS` minimization
