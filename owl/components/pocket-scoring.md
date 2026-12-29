# pocket-scoring

differentiable ligand-in-pocket pose relaxation, receptor pocket preparation, and per-atom interaction-energy decomposition against static or side-chain-flexible protein binding sites.

## state

- cropped receptor pocket atoms within `12 A` of the binding site center (coordinates, partial charges, van der waals radii, and hydrogen-bond donor/acceptor geometry)
- precomputed `0.25 A` trilinear 3d electrostatic, dispersion, repulsion, and hydrophobic burial potential grids over the pocket bounding box, plus optional explicit flexible side-chain atoms
- ligand rigid-body pose `(translation, rotation)` plus internal torsional and cartesian coordinates

## capabilities

- extract binding pockets directly from full experimental `PDB` or `mmCIF` co-crystal structures with automated pH-aware histidine/acid/base protonation, missing hydrogen placement, water-bridge retention, and Dunbrack-style discrete side-chain rotamer library packing [not-implemented: expects pre-cropped or hydrogen-ready `PDB` pocket subsets today; full `mmCIF` parsing, automated pKa protonation, and rotamer-library enumeration are not yet built]
- precompute `0.25 A` 3d trilinear receptor interaction grids and differentiate trilinear interpolation symbolically so ligand atoms experience continuous pocket forces alongside intramolecular strain
- relax up to `4,096` randomized initial ligand poses in parallel on webgpu inside the binding pocket, scoring combined intermolecular interaction plus internal ligand strain energy
- decompose converged pose scores per ligand atom and per receptor residue into steric, electrostatic, hydrogen-bond, hydrophobic burial, and internal torsional strain contributions
- co-relax selected pocket side-chain atoms jointly with the ligand coordinates under covalent and rotamer tethers [partial: joint cartesian side-chain co-relaxation with harmonic rotamer tethers is implemented; internal `chi`-angle torsion-space side-chain parameterization is deferred]

## interfaces

exposes:
- pocket loader, trilinear grid builder, parallel pose ensemble relaxer, and per-atom / per-residue energy attribution tables

depends on:
- [potential-energy](potential-energy.md) for intramolecular ligand strain and pairwise receptor-ligand kernels
- [relaxation-and-dynamics](relaxation-and-dynamics.md) for batched pose optimization
- [structure-codec](structure-codec.md) for ligand `SDF`/`SMILES` and receptor pocket parsing

## invariants

- exact pairwise receptor-ligand evaluation and trilinear grid evaluation agree within `0.15 kcal/mol` inside the interior pocket volume away from steric wall clashes (`r > 0.8 * R_vdw`)
- every reported binding pose score separates intermolecular interaction energy from internal ligand conformational strain (`E_strain >= 0` relative to the unbound global conformer minimum)
