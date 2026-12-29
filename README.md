# omolecule

Open Molecular Mechanics & Conformer Workbench — a browser-native differentiable molecular mechanics simulator, WebGPU conformer ensemble solver, and ligand-pocket relaxation instrument written on top of [Selection Calculus (`sel`)](https://github.com/tjamescouch/sel).

In traditional molecular mechanics engines, thousands of lines of C++ or CUDA hand-derive chain-rule Cartesian partial derivatives for bond stretches, angle bends, dihedral torsions, out-of-plane inversions, and trilinear receptor grids. In `omolecule`, the scalar potential energy surface lives once in `sel/potentials.sel` and `sel` derives exact analytical atomic forces (`-∇_X E`) symbolically, compiling to standalone browser JavaScript and WebGPU WGSL via [`sel2metal`](https://github.com/tjamescouch/sel2metal) and held against `RDKit` and `OpenMM` in CI.

## Specification (`owl/`)

This repository is specified first in [OWL](https://github.com/tjamescouch/owl):

- [`owl/product.md`](owl/product.md) — system overview, components, and behaviors
- [`owl/components/potential-energy.md`](owl/components/potential-energy.md) — symbolic covalent, torsional, nonbonded, and solvation potentials
- [`owl/components/structure-codec.md`](owl/components/structure-codec.md) — `SMILES` / `SDF` / `PDB` graph parser, `MMFF94` / `UFF` typer, and 3D embedder
- [`owl/components/relaxation-and-dynamics.md`](owl/components/relaxation-and-dynamics.md) — L-BFGS minimization, 4,096-trial WebGPU conformer ensembles, torsion scans, and Langevin dynamics
- [`owl/components/pocket-scoring.md`](owl/components/pocket-scoring.md) — trilinear receptor grids, pose relaxation, and per-atom strain + interaction attribution
- [`owl/components/molecular-workbench.md`](owl/components/molecular-workbench.md) — 3D viewport, accessible ARIA DOM 2D chemical graph, point-to-probe telemetry, and energy/torsion scope
- [`owl/behaviors/structure-to-conformer.md`](owl/behaviors/structure-to-conformer.md) — interactive molecule-to-ensemble loop
- [`owl/behaviors/differential-verification.md`](owl/behaviors/differential-verification.md) — finite-difference, `NVE` conservation, and 250-molecule `RDKit` / `OpenMM` oracle checks
- [`owl/constraints.md`](owl/constraints.md) — single-source `.sel` physics, zero-backend browser stack, scientific honesty, and layout rules

## License

[MIT](LICENSE).
