# omolecule

browser-native differentiable molecular mechanics simulator, conformer ensemble solver, and ligand-pocket relaxation workbench whose potential energy surface and atomic forces are derived symbolically from selection calculus.

## components

- [potential-energy](components/potential-energy.md) - symbolic covalent, torsional, and nonbonded energy terms with exact cartesian gradients
- [structure-codec](components/structure-codec.md) - molecular topology parser, atom typer, and coordinate loader or exporter
- [relaxation-and-dynamics](components/relaxation-and-dynamics.md) - geometry minimizer, torsional conformer ensemble search, and langevin dynamics
- [pocket-scoring](components/pocket-scoring.md) - rigid-or-flexible receptor pocket grid, pose relaxation, and per-atom interaction attribution
- [molecular-workbench](components/molecular-workbench.md) - zero-backend 3d molecular viewer, 2d chemical graph with aria dom tree, and energy trace display

## behaviors

- [structure-to-conformer](behaviors/structure-to-conformer.md) - loading a molecule, typing its topology, relaxing conformers in parallel, and inspecting live forces
- [differential-verification](behaviors/differential-verification.md) - holding energies, analytical gradients, and minimized geometries against rdkit and openmm

## constraints

see [constraints.md](constraints.md)
