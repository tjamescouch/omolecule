# omolecule

browser-native omni-scale differentiable quantum, polarizable, and classical molecular biophysics engine, alchemical free-energy perturbation laboratory, spectroscopic predictor, and therapeutic inverse-design workbench whose Hamiltonians, forces, Hessians, and thermodynamic response derivatives are lowered from selection calculus across cpu, webgpu, metal, cuda, and rtl silicon.

## components

- [potential-energy](components/potential-energy.md) - symbolic classical, polarizable multipole, reactive bond-order, and tight-binding electronic Hamiltonians with exact cartesian forces, vibrational Hessians, and virial stress tensors
- [quantum-and-spectroscopy](components/quantum-and-spectroscopy.md) - semiempirical tight-binding (`GFN2-xTB`) and Kohn-Sham DFT self-consistent electronic structure, analytical normal-mode IR/Raman/UV-Vis/NMR spectroscopy, and frontier orbital reactivity fields
- [structure-codec](components/structure-codec.md) - chemical graph, macrocycle, metalloprotein, and periodic crystal parser, valence and tautomer perceiver, SMIRNOFF/MMFF94/UFF parameterizer, and 3d coordinate serializer
- [relaxation-and-dynamics](components/relaxation-and-dynamics.md) - geometry and saddle-point optimizer, 4,096-lane conformer search, symplectic/barostatted explicit-solvent PME dynamics, string-method reaction paths, and Jarzynski/Crooks non-equilibrium free energy
- [pocket-scoring](components/pocket-scoring.md) - experimental `PDB`/`mmCIF`/cryo-EM pocket preparation, induced-fit rotamer and backbone co-relaxation, grand-canonical active-site water thermodynamics, and alchemical free-energy perturbation (`ΔΔG`)
- [generative-design-and-admet](components/generative-design-and-admet.md) - constrained `@` inverse molecular optimization over valid synthetic reaction DAGs, selectivity against off-target anti-pockets, multiparameter ADMET/pKa physics, and retrosynthetic route scoring
- [molecular-workbench](components/molecular-workbench.md) - zero-backend 3d raymarched orbital/electrostatic/pocket viewport, synchronized aria 2d chemical graph, live vibrational/spectral oscilloscope, and WebXR spatial manipulation deck

## behaviors

- [structure-to-conformer](behaviors/structure-to-conformer.md) - loading or editing a ligand or receptor complex, typing its topology, relaxing 4,096 conformers or poses in parallel, and probing live forces, orbitals, and spectra
- [alchemical-lead-optimization](behaviors/alchemical-lead-optimization.md) - mutating a hit series across a congeneric perturbation graph, converging relative binding `ΔΔG` with cycle-closure hysteresis bounds, and ranking synthesizable analogs
- [differential-verification](behaviors/differential-verification.md) - holding energies, analytical gradients, Hessians, symplectic invariants, spectra, and free energies against finite differences, conservation laws, `rdkit`, `openmm`, and `xtb`/`pyscf`

## constraints

see [constraints.md](constraints.md)
