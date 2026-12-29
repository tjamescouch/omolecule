# relaxation-and-dynamics

local geometry optimizer, parallel multi-conformer torsional explorer, and constant-temperature dynamics stepper.

## state

- conformer coordinate tensor `X_batch: [M, N, 3]` across `M` parallel trials (up to `4,096` conformers on gpu)
- l-bfgs curvature history or fire / conjugate-gradient optimizer state per active conformer
- instantaneous atomic velocities `V: [N, 3]`, target temperature `T` (`K`), friction coefficient `gamma` (`ps^-1`), and deterministic prng state for langevin dynamics

## capabilities

- relax 3d molecular geometries to local energy minima (`max_i ||F_i||_2 < 1e-3 kcal/(mol*A)`) via bounded quasi-newton l-bfgs with initial step capping for steric clashes
- sample rotatable-bond torsion seeds across `M` parallel trials on gpu, relax all `M` conformers simultaneously, deduplicate symmetry-aware heavy-atom `RMSD < 0.25 A` duplicates, and rank the boltzmann ensemble (`exp(-dE / k_B T)`)
- integrate velocity-verlet dynamics (microcanonical `NVE`) and BAOAB langevin dynamics (canonical `NVT`, `dX = V dt`, `dV = -M^-1 grad E(X) dt - gamma V dt + sqrt(2 * gamma * k_B * T * M^-1) dW_t`) at configurable femtosecond timesteps to watch real-time thermal conformational fluctuations
- estimate kramers rare-event barrier-crossing rates and non-equilibrium jarzynski free-energy profiles (`dF = -k_B * T * ln <exp(-W / (k_B * T))>`) across steered langevin conformer or unbinding pulls, paired with 1d Smoluchowski / Fokker-Planck torsional probability density evolution `p(tau, t)` [not-implemented: stochastic free-energy extension]
- scan 1d or 2d relaxed dihedral torsion profiles (`0..360 deg`) via constrained coordinate minimization [partial: 1d relaxed 0..360 deg dihedral torsion scan implemented; 2d ramachandran grid scan deferred]

## interfaces

exposes:
- single-structure and batched-ensemble minimization returning converged coordinates, energy trajectories, force norms, and boltzmann weights
- streaming dynamics stepper emitting frame coordinates, kinetic temperature, and potential plus total energy traces

depends on:
- [potential-energy](potential-energy.md) for scalar energies and exact symbolic cartesian forces
- [structure-codec](structure-codec.md) for rotatable-bond indices, atomic masses, and symmetry groups

## invariants

- microcanonical (`NVE`) velocity-verlet integration at `dt = 0.5 fs` on a relaxed molecule conserves total mechanical energy (`E_pot + E_kin`) within `1e-4` relative drift over `10,000` steps
- float32 gpu conformer minimizations have their top boltzmann-ranked conformers and energy outliers re-evaluated in float64 so reported relative conformer energies (`dE`) are certified to float64 precision
