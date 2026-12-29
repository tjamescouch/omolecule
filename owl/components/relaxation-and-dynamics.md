# relaxation-and-dynamics

local geometry optimizer, parallel multi-conformer torsional explorer, symplectic and constant-temperature dynamics stepper, and non-equilibrium free-energy engine.

## state

- batched conformer or pose coordinate ensemble across up to `4,096` parallel trials on gpu
- quasi-newton `L-BFGS` curvature history or bounded gradient-descent state per active trial
- instantaneous atomic velocities, target temperature (`K`), friction coefficient (`ps^-1`), and deterministic random-number state for thermal dynamics

## capabilities

- relax 3d molecular geometries to local energy minima (`max ||F_i||_2 < 1e-3 kcal/(mol*A)`) via bounded quasi-newton `L-BFGS` with soft-core initial step capping for steric clashes
- sample rotatable-bond torsion seeds across up to `4,096` parallel trials on webgpu within a universal 6-storage-buffer pipeline, relax all trials simultaneously, deduplicate symmetry-aware heavy-atom `RMSD < 0.25 A` duplicates, and rank the Boltzmann ensemble (`exp(-dE / (k_B * T))`)
- integrate fourth-order Yoshida symplectic composition of Velocity-Verlet dynamics (microcanonical `NVE`) and `BAOAB` Langevin dynamics (canonical `NVT`) at configurable femtosecond timesteps to observe real-time thermal conformational fluctuations
- estimate Jarzynski and steered-Langevin non-equilibrium binding and conformational free-energy profiles (`ΔG = -k_B * T * ln <exp(-W / (k_B * T))>` with Bennett/Crooks bidirectional work reweighting and Kramers barrier-crossing rates) across `4,096` parallel WebGPU pulling trajectories [not-implemented: single-trajectory interactive steered atom pulling and equilibrium `NVT`/`NVE` dynamics are implemented; 4,096-path WebGPU Jarzynski work integration and `ΔG` estimator are not yet built]
- scan 1d or 2d relaxed dihedral torsion profiles (`0..360 deg`) via constrained coordinate minimization [partial: 1d relaxed `0..360 deg` dihedral torsion profile is implemented; 2d Ramachandran contour grid scan is deferred]

## interfaces

exposes:
- single-structure and batched-ensemble minimization returning converged coordinates, energy trajectories, force norms, and Boltzmann population weights
- streaming `NVE` and `NVT` dynamics stepper emitting frame coordinates, instantaneous kinetic temperature, and potential plus total mechanical energy traces

depends on:
- [potential-energy](potential-energy.md) for scalar energies and exact symbolic cartesian forces
- [structure-codec](structure-codec.md) for rotatable-bond indices, atomic masses, and symmetry groups

## invariants

- microcanonical (`NVE`) fourth-order Yoshida symplectic integration at `dt = 0.5 fs` on a relaxed molecule conserves total mechanical energy (`E_pot + E_kin`) within `1e-4` relative drift over `10,000` steps across stiff `C-H` bonds in both reference and browser engines
- float32 gpu conformer minimizations re-evaluate their top Boltzmann-ranked conformers and energy outliers in float64 so reported relative conformer energies (`dE`) are certified to float64 precision
