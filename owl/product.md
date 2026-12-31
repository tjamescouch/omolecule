# omolecule

differentiable molecular mechanics, vibrational spectroscopy, conformer ensemble, and alchemical free-energy workbench whose potentials, forces, Hessians, and thermodynamic derivatives derive from a single symbolic specification.

## components

- [potential-energy](components/potential-energy.md) - covalent, torsional, nonbonded, continuum solvation, and soft-core alchemical potentials with symbolic forces and analytical Hessians
- [quantum-and-spectroscopy](components/quantum-and-spectroscopy.md) - normal-mode infrared spectroscopy, quasi-RRHO thermochemistry, and planned tight-binding electronic structure
- [structure-codec](components/structure-codec.md) - chemical graph parser, valence and stereocenter perceiver, force-field parameterizer, and 3d coordinate embedder
- [relaxation-and-dynamics](components/relaxation-and-dynamics.md) - local geometry and transition-state optimizer, parallel conformer explorer, torsion scanner, and symplectic or Langevin dynamics integrator
- [pocket-scoring](components/pocket-scoring.md) - receptor pocket grid builder, strain-separated pose relaxer, induced-fit side-chain co-relaxer, and alchemical binding free-energy solver
- [generative-design-and-admet](components/generative-design-and-admet.md) - 3d polar surface area and dielectric-transfer permeability profiler with planned inverse R-group and retrosynthetic design
- [molecular-workbench](components/molecular-workbench.md) - interactive 3d molecular and pocket viewport, keyboard-accessible 2d chemical diagram, and calibrated energy and dynamics trace scope

## behaviors

- [structure-to-conformer](behaviors/structure-to-conformer.md) - loading a chemical structure, typing its topology, relaxing its conformer or pocket-pose ensemble, and probing forces and modes
- [alchemical-lead-optimization](behaviors/alchemical-lead-optimization.md) - scoring congeneric analogs across solvent and pocket legs and certifying closed thermodynamic perturbation cycles
- [differential-verification](behaviors/differential-verification.md) - holding energies, analytical forces, Hessians, spectra, symplectic trajectories, and free energies against mathematical identities and external oracles

## constraints

see [constraints.md](constraints.md)
