# alchemical-lead-optimization

thermodynamic workflow for ranking congeneric ligand analogs across receptor pocket and solvent legs with soft-core alchemical free-energy perturbation and closed-cycle hysteresis certification.

## flow

1. caller loads a cropped target receptor `PDB` pocket into [pocket-scoring](../components/pocket-scoring.md) (building `0.25 Å` trilinear grids and optional flexible side-chain tethers) alongside a congeneric ligand series (`A`, `B`, `C`) parsed by [structure-codec](../components/structure-codec.md) [partial: cropped `PDB` pockets and user-supplied congeneric analogs work today; full `mmCIF` `pKa`/water prep and automated reaction-template analog enumeration are not yet built].
2. [pocket-scoring](../components/pocket-scoring.md) relaxes each analog inside the pocket, separating intermolecular interaction energy from internal conformational strain (`E_strain >= 0`), while [generative-design-and-admet](../components/generative-design-and-admet.md) profiles `3D-PSA` and `ΔG_water->membrane` dielectric-transfer cost.
3. for each alchemical transformation edge, `default_alchemical_schedule` stages electrostatic discharging (`λ_elec: 1 -> 0` at `λ_vdw = 1`) ahead of Beutler soft-core steric decoupling (`λ_vdw: 1 -> 0` at `λ_elec = 0`) using symbolic `alchem_vdw_eg` and `alchem_ele_eg` forces and `∂U / ∂λ` derivatives from [potential-energy](../components/potential-energy.md).
4. `run_alchemical_fep` samples each `(λ_elec, λ_vdw)` window via canonical `BAOAB` Langevin dynamics across complex and unbound legs, and integrates window free energies via self-consistent `MBAR`, adjacent-window `BAR`, and trapezoidal `TI` (`compute_relative_binding_ddg`).
5. `audit_thermodynamic_cycle` evaluates every closed 3-edge or 4-edge perturbation cycle (`A -> B -> C -> A`), reports raw cycle-closure hysteresis `∮ ΔΔG` and cycle uncertainty `σ_cycle` before variance-weighted least-squares cycle projection, and certifies converged cycles (`|∮ ΔΔG| < 0.4 kcal/mol` and `σ_cycle < 0.5 kcal/mol`).
6. interactive `FEP` perturbation network graphs and `ESP`/water-displacement overlays render in [molecular-workbench](../components/molecular-workbench.md) [not-implemented: cycle-certified `FEP`/`MBAR` runs in `src/alchemical.py`; browser `FEP` network graph UI rendering is not yet built].

## failure modes

- broken thermodynamic cycle closure (`|∮ ΔΔG| >= 0.5 kcal/mol` or `σ_cycle >= 0.5 kcal/mol`): `audit_thermodynamic_cycle` sets `flagged_unconverged = True` and `certified = False` on the raw hysteresis report before computing least-squares projections so sampling hysteresis is never hidden by smoothing.
- opposite-charge attraction singularity during atom annihilation: staged decoupling discharges `λ_elec -> 0` while `λ_vdw = 1` keeps repulsive van der Waals cores intact, and Beutler soft-core shifts keep `U` and `∂U / ∂λ` finite down to `r = 0 Å`.
- apparent intermolecular affinity gained via high internal ligand distortion: pose scoring reports `internal_strain >= 0` separately from `intermolecular` energy so strained poses never masquerade as unstrained binders.
