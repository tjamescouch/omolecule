# relaxation-and-dynamics

local geometry and transition-state optimizer, 4,096-lane conformer and rare-event explorer, symplectic explicit/implicit-solvent dynamics engine, and non-equilibrium / equilibrium free-energy solver.

## state

- batched conformer, pose, or replica coordinate ensemble across up to `4,096` parallel trials on gpu
- quasi-newton `L-BFGS` curvature history, FIRE inertial state, or eigenvector-following dimer/PRFO saddle-point state per active trial
- instantaneous atomic velocities, Nose-Hoover / `BAOAB` Langevin thermostat variables (`K`, `ps^-1`), Monte-Carlo / Stochastic-Cell-Rescaling barostat tensor (`atm`), and splittable counter-based deterministic RNG streams
- minimum-energy reaction-path string beads (`R_0 .. R_M`), umbrella/metadynamics collective-variable bias potentials, and non-equilibrium work accumulators `W`

## capabilities

- relax 3d molecular geometries to local energy minima (`max ||F_i||_2 < 1e-3 kcal/(mol*A)`) via bounded quasi-newton `L-BFGS` with soft-core initial step capping for steric clashes
- sample rotatable-bond torsion seeds (and Cremer-Pople macrocycle ring-pucker modes) across up to `4,096` parallel trials on webgpu within a universal 6-storage-buffer pipeline, relax all trials simultaneously, deduplicate symmetry-aware heavy-atom `RMSD < 0.25 A` duplicates, and rank the Boltzmann ensemble (`exp(-dE / (k_B * T))`) [partial: 4,096-trial rotatable-bond torsional WebGPU search, float64 certification, symmetry-aware `RMSD` deduplication, and Boltzmann ranking are implemented; coupled macrocycle ring-pucker coordinate sampling is deferred]
- integrate fourth-order Yoshida symplectic composition of Velocity-Verlet dynamics (microcanonical `NVE`) and `BAOAB` Langevin dynamics (canonical `NVT`) at configurable femtosecond timesteps to observe real-time thermal conformational fluctuations
- integrate explicit-solvent isothermal-isobaric (`NPT`) dynamics at `4 fs` timesteps using RATTLE/SETTLE analytical water & `X-H` holonomic bond constraints, hydrogen-mass repartitioning (`HMR`), and Stochastic Cell Rescaling barostats on WebGPU [not-implemented: unconstrained `0.5..1.0 fs` implicit-solvent `NVE` Yoshida and `NVT` `BAOAB` integrators are implemented; `SETTLE`/`RATTLE` holonomic constraints and explicit-water `NPT` barostats are not yet built]
- locate first-order transition states (`index-1` saddle points with exactly one imaginary vibrational frequency) and minimum-energy reaction or conformational switching pathways via Climbing-Image Nudged Elastic Band (`CI-NEB`) and the growing-string method across parallel WebGPU beads, computing Eyring/Kramers activation barriers `ΔG‡` and turnover rates `k(T)` [not-implemented: 1d constrained torsion barrier scans are implemented; multi-dimensional `CI-NEB` saddle-point search and Eyring rate prediction are not yet built]
- estimate Jarzynski and Crooks bidirectional non-equilibrium free-energy profiles (`ΔG` via Bennett Acceptance Ratio `BAR` / `MBAR` across `4,096` parallel WebGPU steered-Langevin forward and reverse pulling trajectories) plus On-the-Fly Probability-Enhanced Sampling (`OPES` / well-tempered metadynamics) 2d free-energy surfaces `F(ξ_1, ξ_2)` [not-implemented: single-trajectory interactive steered atom pulling is implemented; 4,096-path WebGPU Jarzynski/Crooks `BAR` work integration and `OPES`/metadynamics `F(ξ_1, ξ_2)` landscapes are not yet built]
- scan 1d or 2d relaxed dihedral torsion profiles (`0..360 deg`) via constrained coordinate minimization [partial: 1d relaxed `0..360 deg` dihedral torsion profile is implemented; 2d Ramachandran contour grid scan is deferred]
- lower fixed-point neighbor-list pairwise force accumulation and symplectic Verlet leapfrog integration through `sel2rtl` to cycle-accurate Verilog-2005 for FPGA hardware-in-the-loop molecular dynamics acceleration [not-implemented: Tier-1 Python/CPU and Tier-4 WebGPU/JS kernels are lowered today; Tier-3 `sel2rtl` fixed-point MD pipeline is not yet built]

## interfaces

exposes:
- single-structure and batched-ensemble minimization returning converged coordinates, energy trajectories, force norms, and Boltzmann population weights
- streaming `NVE`, `NVT`, and planned `NPT` dynamics stepper emitting frame coordinates, instantaneous kinetic temperature, pressure, and potential plus total mechanical energy traces
- reaction-path `CI-NEB` bead optimizer and `MBAR` / Crooks free-energy estimator with bootstrap statistical uncertainty `±σ_ΔG` [not-implemented: exposed once `CI-NEB` and batched `MBAR` estimators land]

depends on:
- [potential-energy](potential-energy.md) for scalar energies, forces, Hessians, and alchemical derivatives
- [structure-codec](structure-codec.md) for rotatable-bond indices, holonomic constraint graphs, atomic masses, and symmetry groups

## invariants

- microcanonical (`NVE`) fourth-order Yoshida symplectic integration at `dt = 0.5 fs` on a relaxed molecule conserves total mechanical energy (`E_pot + E_kin`) within `1e-4` relative drift over `10,000` steps across stiff `C-H` bonds in both reference and browser engines
- float32 gpu conformer minimizations re-evaluate their top Boltzmann-ranked conformers and energy outliers in float64 so reported relative conformer energies (`dE`) are certified to float64 precision
- canonical `BAOAB` Langevin dynamics in thermal equilibrium samples a mean kinetic temperature within `±3%` of target `T` over `>= 5,000` post-equilibration steps
