# pocket-scoring

differentiable ligand-in-pocket pose relaxation and interaction-energy decomposition against static or sidechain-flexible protein binding pockets.

## state

- cropped receptor pocket atoms within `12 A` of the binding site center (`PDB` coordinates, partial charges, van der waals radii, hydrogen-bond donor and acceptor vectors)
- precomputed trilinear 3d electrostatic, dispersion, repulsion, and desolvation potential grids over the pocket bounding box, plus optional explicit flexible sidechain atoms
- ligand rigid-body pose `(translation, rotation)` plus internal torsional and cartesian coordinates

## capabilities

- precompute 3d trilinear receptor interaction grids (`0.25 A` spacing) and differentiate trilinear interpolation symbolically so ligand atoms feel exact continuous pocket forces alongside intramolecular strain
- relax hundreds of randomized initial ligand poses in parallel on gpu inside the binding pocket, scoring combined intermolecular interaction plus internal ligand strain energy (`dE_strain`)
- decompose converged pose scores per ligand atom and per receptor residue into steric, electrostatic, hydrogen-bond, hydrophobic burial, and internal torsional strain contributions
- allow selected pocket sidechain chi torsions to co-relax jointly with the ligand coordinates [partial: joint cartesian sidechain co-relaxation with covalent and rotamer tethers implemented; internal chi-angle parameterization deferred]

## interfaces

exposes:
- pocket loader, pose ensemble relaxer, and per-atom / per-residue energy attribution tables

depends on:
- [potential-energy](potential-energy.md) for intramolecular ligand strain and pairwise receptor-ligand kernels
- [relaxation-and-dynamics](relaxation-and-dynamics.md) for batched pose optimization
- [structure-codec](structure-codec.md) for ligand `SDF`/`SMILES` and receptor pocket `PDB` parsing

## invariants

- exact pairwise receptor-ligand evaluation and trilinear grid evaluation agree within `0.15 kcal/mol` inside the interior pocket volume away from steric wall clashes (`r > 0.8 * R_vdw`)
- every reported binding pose score explicitly separates intermolecular interaction energy from internal ligand conformational strain (`E_strain >= 0` relative to the unbound global conformer minimum)
