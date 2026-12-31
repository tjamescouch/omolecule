# generative-design-and-admet

3d conformer-sensitive polar surface area and water-to-membrane dielectric-transfer permeability profiler, with planned reaction-template-constrained inverse lead design.

## state

- 3d molecular coordinates (`Å`), probe-inflated van der Waals solvation spheres (`R_vdw + 1.4 Å`), polar (`N`, `O`, `S`, `P`, and heteroatom-bound `H`) vs nonpolar surface-area partitions, and aqueous (`ε = 78.5`) vs membrane-interior (`ε = 4.0`) continuum solvation free energies
- medicinal-chemistry bioisostere reaction templates, target vs anti-target pocket ensembles, and `PAINS` structural alert tables [not-implemented: 3d surface-area and dielectric-transfer profiling are active today; automated reaction-template R-group enumeration and structural alert tables are not yet built]

## capabilities

- compute deterministic 3d solvent-accessible surface area (`total_sasa_a2`), 3d polar surface area (`polar_sasa_a2`, `3D-PSA`), and nonpolar surface area (`apolar_sasa_a2`) via Fibonacci-sphere quadrature (`compute_sasa_3d`), capturing conformation-dependent intramolecular shielding
- compute aqueous (`ε = 78.5`, `GBSA`) to low-dielectric membrane-interior (`ε = 4.0`, `GB`) transfer free energies (`ΔG_water->membrane` via `evaluate_dielectric_transfer`) to quantify desolvation cost and passive membrane permeability trends
- optimize R-groups and bioisosteres directly inside a 3d binding pocket against designated off-target anti-pockets over verified medicinal-chemistry reaction templates [not-implemented: manual `SMILES`/`SDF` analog editing, pocket scoring, and alchemical `ΔΔG` evaluation work today; automated discrete-continuous inverse R-group optimization and retrosynthetic DAG generation are not yet built]
- evaluate physiological `pKa` ionization distributions, `CNS MPO` scores, `PAINS` reactive-warhead filters, and tight-binding Fukui `CYP450` metabolic soft spots [not-implemented: structural alert filtering, `pKa` enumeration, and Fukui metabolic soft-spot prediction are not yet built]

## interfaces

exposes:
- `compute_sasa_3d` and `evaluate_dielectric_transfer` in `src/omolecule.py`
- Pareto-ranked reaction-template analog generator and retrosynthetic route tree [not-implemented: exposed once template-constrained generative search lands]

depends on:
- [potential-energy](potential-energy.md) for `GB` and `GBSA` solvation energies across aqueous and low-dielectric media
- [relaxation-and-dynamics](relaxation-and-dynamics.md) for conformer ensemble generation in polar vs low-dielectric media
- [structure-codec](structure-codec.md) for covalent bond connectivity and atomic radii

## invariants

- per-atom `3D-SASA` contributions are non-negative, invariant to rigid 3d translations and proper `SO(3)` rotations (`< 1e-12 Å^2`), and satisfy `polar_sasa_a2 + apolar_sasa_a2 == total_sasa_a2` to machine precision
- folded conformers that form intramolecular polar contacts exhibit lower `3D-PSA` and lower membrane-transfer penalty `ΔG_water->membrane` than extended solvent-exposed conformers of the same topology
