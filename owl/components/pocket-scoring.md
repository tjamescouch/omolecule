# pocket-scoring

differentiable receptor pocket grid builder, strain-separated ligand pose relaxer, induced-fit side-chain co-relaxer, and soft-core alchemical binding free-energy solver.

## state

- cropped active-site receptor atoms within `12..16 Å` of the binding cavity: coordinates (`Å`), residue labels, chain IDs, partial charges (`e`), `UFF` van der Waals radii and well depths, hydrogen-bond polarity flags, and backbone vs side-chain flags
- precomputed `0.25 Å` 3d trilinear receptor grids factorizing exact `UFF` `1/r^12` repulsion, `-2/r^6` dispersion, distance-screened buffered Coulomb electrostatics, and Gaussian hydrophobic burial over the pocket bounding box
- alchemical perturbation schedules `(λ_elec, λ_vdw) in [0, 1]^2`, window reduced-potential matrices `u_kn`, and congeneric perturbation cycle graphs (`A -> B -> C -> A`)

## capabilities

- parse cropped `PDB` receptor pockets and precompute `0.25 Å` 3d trilinear interaction grids whose trilinear interpolation (`trilinear_eg`) and intra-voxel curvature (`trilinear_hvp`) are differentiated symbolically
- extract pockets from full multi-chain `mmCIF` or cryo-EM structures with automated histidine (`HID`/`HIE`/`HIP`) protonation, Dunbrack rotamer packing, whole-protein cryptic-cavity detection, and `GCMC`/`IFST` explicit active-site water thermodynamics [not-implemented: cropped `PDB` pocket loading and implicit desolvation grids are implemented; automated `mmCIF` `pKa` prep, whole-protein cavity flood-filling, and explicit `GCMC`/`IFST` water thermodynamics are not yet built]
- relax randomized or user-placed ligand poses inside the pocket on cpu or across up to `4,096` parallel webgpu trials, decomposing every pose score per ligand atom and per receptor residue into steric, electrostatic, hydrogen-bond, hydrophobic burial, and internal ligand conformational strain (`E_strain >= 0`)
- co-relax designated flexible receptor side-chain atoms jointly with the ligand under `2.5 kcal/(mol·Å^2)` harmonic `C_α`-anchored side-chain tethers [partial: joint cartesian side-chain co-relaxation is implemented; backbone-loop and internal `χ`-rotamer moves are deferred]
- compute staged electrostatic-then-steric soft-core alchemical decoupling and relative binding free energies (`ΔΔG_bind(A -> B) = ΔG_complex - ΔG_solvent`) via `BAOAB` Langevin `λ`-window sampling integrated with Multistate Bennett Acceptance Ratio (`MBAR`), two-state `BAR`, and Thermodynamic Integration (`TI`), and audit closed congeneric perturbation cycles (`A -> B -> C -> A`) for raw hysteresis before variance-weighted cycle projection [partial: soft-core `λ`-window Langevin `FEP`, `MBAR`/`BAR`/`TI` estimators, double-decoupling `ΔΔG_bind`, and closed-cycle hysteresis certification are implemented in `src/alchemical.py`; batched WebGPU replica-exchange `FEP` UI workflows are not yet built]
- model two-state reversible and irreversible covalent warhead attachment (`k_inact / K_i`) [not-implemented: noncovalent and induced-fit pose relaxation are implemented; covalent bond-forming docking is not yet built]

## interfaces

exposes:
- `parse_pocket_pdb`, `evaluate_pairwise_pocket`, `build_pocket_grid`, `evaluate_grid_pose`, `evaluate_grid_pose_hvp`, and `relax_pose_in_pocket` in `src/pocket.py` (with matching `parsePocketPDB`, `buildPocketGrid`, `evaluatePocketPose`, and `relaxPoseInPocket` in `viewer/`)
- `evaluate_alchemical_energy_forces`, `default_alchemical_schedule`, `estimate_bar_free_energy`, `estimate_mbar_free_energy`, `run_alchemical_fep`, `compute_relative_binding_ddg`, and `audit_thermodynamic_cycle` in `src/alchemical.py` (plus `evaluateAlchemicalEnergyForces` in `viewer/molecule.mjs`)

depends on:
- [potential-energy](potential-energy.md) for intramolecular strain, `trilinear_eg` / `trilinear_hvp`, and soft-core `alchem_vdw_eg` / `alchem_ele_eg` kernels
- [relaxation-and-dynamics](relaxation-and-dynamics.md) for `L-BFGS` minimization, batched WebGPU `FIRE` pose relaxation, and `BAOAB` Langevin sampling
- [structure-codec](structure-codec.md) for ligand topology and `PDB` pocket parsing

## invariants

- `0.25 Å` trilinear grid intermolecular energy agrees with exact pairwise receptor-ligand evaluation within `0.15 kcal/mol` throughout the interior pocket cavity away from steric wall clashes (`r > 1.02 * (R_vdw,lig + R_vdw,rec)`), and symbolic grid forces plus `trilinear_hvp` curvatures match central finite differences within `1e-7 kcal/(mol·Å)` and `1e-6 kcal/(mol·Å^2)`
- every reported binding pose score satisfies `total_score == intermolecular + internal_strain` with `internal_strain >= 0` relative to the unbound ligand global minimum
- every closed 3-edge or 4-edge alchemical perturbation cycle reports raw cycle-closure hysteresis `∮ ΔΔG` before cycle-constrained least-squares projection, certifies cycles with `|∮ ΔΔG| < 0.4 kcal/mol` and `σ_cycle < 0.5 kcal/mol`, and flags any cycle with `|∮ ΔΔG| >= 0.5 kcal/mol` or `σ_cycle >= 0.5 kcal/mol` as unconverged (`flagged_unconverged == True`)
