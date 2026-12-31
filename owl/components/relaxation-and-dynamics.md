# relaxation-and-dynamics

local geometry and transition-state optimizer, parallel conformer ensemble explorer, relaxed dihedral scanner, and symplectic or Langevin molecular dynamics engine.

## state

- single-structure or batched `4,096`-trial 3d coordinate ensembles (`Å`), quasi-Newton `L-BFGS` curvature histories, `FIRE` GPU relaxation velocities, and Partitioned Rational Function Optimization (`P-RFO`) eigenvector-following saddle states
- instantaneous atomic velocities (`Å/fs`), fourth-order Yoshida symplectic substep weights, `BAOAB` Langevin friction (`ps^-1`) and target temperature (`K`), and deterministic PRNG streams

## capabilities

- relax 3d molecular geometries to local energy minima (`max ||F_i||_2 < 1e-3 kcal/(mol·Å)`) via bounded `L-BFGS` with automatic 20-step soft-core steric clash relief when initial interatomic distances fall below `0.8 Å`
- sample rotatable-bond torsion seeds across up to `4,096` parallel trials on webgpu (falling back automatically to float64 cpu workers when webgpu is unavailable), certify top conformers in float64, deduplicate by symmetry-aware heavy-atom Kabsch `RMSD < 0.25 Å`, and rank Boltzmann populations at target temperature `T` [partial: `4,096`-trial rotatable-bond torsional search, float64 certification, symmetry-aware `RMSD` deduplication, and Boltzmann ranking are implemented; coupled Cremer-Pople macrocycle ring-pucker sampling is deferred]
- locate first-order transition states (`index-1` saddle points with `n_imaginary == 1` and `max ||F_i||_2 < 1e-5 kcal/(mol·Å)`) via analytical-Hessian Partitioned Rational Function Optimization (`P-RFO`) in Eckart-projected internal coordinates, and compute Eyring activation free energies `ΔG‡(T)` and first-order rate constants `k(T)` (`s^-1`) [partial: single-ended analytical-Hessian `P-RFO` saddle-point optimization and Eyring rate calculation are implemented in `src/spectroscopy.py`; multi-bead Climbing-Image Nudged Elastic Band (`CI-NEB`) pathway optimization is not yet built]
- scan `1d` relaxed dihedral torsion profiles (`-180..180 deg`) via dihedral-constrained `L-BFGS` coordinate minimization [partial: `1d` relaxed torsion profiles are implemented; `2d` Ramachandran contour grid scans are deferred]
- integrate fourth-order Yoshida symplectic Velocity-Verlet dynamics (`NVE`) and `BAOAB` Langevin dynamics (`NVT`) at configurable femtosecond timesteps with zero initial center-of-mass linear momentum
- integrate explicit-solvent isothermal-isobaric (`NPT`) dynamics with `SETTLE`/`RATTLE` holonomic bond constraints and cell-rescaling barostats [not-implemented: unconstrained implicit-solvent/vacuum `NVE` Yoshida and `NVT` `BAOAB` dynamics are implemented; holonomic `RATTLE` constraints and `NPT` barostats are not yet built]
- estimate non-equilibrium Jarzynski/Crooks pulling profiles and `OPES`/metadynamics `2d` free-energy surfaces [not-implemented: equilibrium alchemical `BAR`/`MBAR`/`TI` is implemented in [pocket-scoring](pocket-scoring.md); non-equilibrium pulling `BAR` and metadynamics are not yet built]

## interfaces

exposes:
- `minimize_geometry`, `generate_conformer_ensemble`, `scan_torsion_1d`, `run_dynamics`, `kabsch_rmsd`, and `symmetry_aware_heavy_rmsd` in `src/omolecule.py` (with matching `minimizeGeometry`, `runConformerEnsemble`, `scanTorsion1D`, `createDynamicsState`, `stepDynamics`, and `deduplicateAndRankEnsemble` in `viewer/`)
- `locate_transition_state` and `compute_eyring_rate` in `src/spectroscopy.py`

depends on:
- [potential-energy](potential-energy.md) for scalar energies, symbolic cartesian forces, and analytical `3N x 3N` Hessians
- [structure-codec](structure-codec.md) for rotatable-bond definitions, atomic masses, and heavy-atom graph automorphisms

## invariants

- microcanonical (`NVE`) fourth-order Yoshida symplectic integration at `dt = 0.5 fs` on a relaxed molecule conserves total mechanical energy (`E_pot + E_kin`) within `1e-4` relative drift over `10,000` steps across stiff `C-H` bonds in both Python and browser JS
- Boltzmann conformer ensemble weights are non-negative, sum to `1.0` within `1e-12`, and contain no pair of distinct conformers closer than `rmsd_thresh` (`0.25 Å`) under heavy-atom graph automorphism symmetry
- every converged `P-RFO` transition state satisfies `max ||F_i||_2 < f_tol` and exhibits exactly one negative internal mass-weighted Hessian eigenvalue (`n_imaginary == 1`, `ν̃_1 < 0 cm^-1`)
