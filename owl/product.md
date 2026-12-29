# omolecule

browser-native differentiable molecular mechanics simulator, conformer ensemble solver, and ligand-pocket relaxation workbench whose potential energy surface and atomic forces are derived symbolically from selection calculus.

## components

- [potential-energy](components/potential-energy.md) - symbolic covalent, torsional, nonbonded, and solvation energy terms with exact cartesian gradients
- [structure-codec](components/structure-codec.md) - molecular topology parser, atom typer, stereochemistry perceiver, and coordinate serializer
- [relaxation-and-dynamics](components/relaxation-and-dynamics.md) - geometry minimizer, parallel conformer ensemble search, symplectic dynamics, and non-equilibrium free-energy pulls
- [pocket-scoring](components/pocket-scoring.md) - receptor pocket grid, parallel pose relaxation, side-chain flexibility, and per-atom interaction attribution
- [molecular-workbench](components/molecular-workbench.md) - zero-backend 3d molecular viewer, accessible 2d chemical graph, and energy trace scope

## behaviors

- [structure-to-conformer](behaviors/structure-to-conformer.md) - loading a molecule, typing its topology, relaxing conformers in parallel, and inspecting live forces
- [differential-verification](behaviors/differential-verification.md) - holding energies, analytical gradients, energy conservation, and minimized geometries against rdkit and openmm

## constraints

see [constraints.md](constraints.md)
