# pocket-scoring

differentiable receptor preparation, cryptic-pocket detection, induced-fit pose relaxation, active-site water thermodynamics, and alchemical binding free-energy perturbation (`ΔΔG`) laboratory.

## state

- full receptor topology and cropped active-site atoms within `12..16 A` of the binding cavity (coordinates, partial charges, van der Waals radii, polarizabilities, B-factors/cryo-EM local resolution, and hydrogen-bond/halogen-bond/π-stacking/cation-π geometry)
- precomputed `0.25 A` trilinear 3d electrostatic, dispersion, repulsion, desolvation, and hydrophobic burial potential grids over the pocket bounding box, plus explicit flexible side-chain, backbone-hinge, and structural-water atoms
- congeneric ligand perturbation graph (`L_a -> L_b` dual-topology / hybrid single-topology atom mapping across `K` alchemical `λ` windows) and optional anti-target off-pocket ensembles (e.g., `COX-1` vs `COX-2`, `hERG` selectivity counter-screen)

## capabilities

- extract binding pockets directly from full experimental `PDB`, `mmCIF`, or cryo-EM density-fitted structures with automated pH-aware histidine (`HID`/`HIE`/`HIP`) and acid/base protonation, hydrogen-bond network optimization, structural water & metal-cofactor retention, and Dunbrack discrete side-chain rotamer library packing [not-implemented: expects pre-cropped or hydrogen-ready `PDB` pocket subsets today; full `mmCIF` parsing, automated `pKa` H-bond network optimization, and Dunbrack rotamer-library packing are not yet built]
- detect druggable orthosteric, allosteric, and transient cryptic pockets across a whole protein surface via differentiable alpha-sphere / grid-probe free-energy flood-filling, ranking candidate cavities by volume, enclosure, hydrophobicity, and druggability score [not-implemented: binding site center is user- or ligand-defined today; whole-protein automated pocket & cryptic-cavity finder is not yet built]
- precompute `0.25 A` 3d trilinear receptor interaction grids and differentiate trilinear interpolation symbolically so ligand atoms experience continuous pocket forces alongside intramolecular strain
- relax up to `4,096` randomized initial ligand poses in parallel on webgpu inside the binding pocket, scoring combined intermolecular interaction plus internal ligand strain energy
- map active-site hydration thermodynamics (`WaterMap` / inhomogeneous fluid solvation theory `IFST` & Grand-Canonical Monte-Carlo `GCMC` water placement) to identify high-energy "unhappy" displaced waters (`ΔH_water`, `-T ΔS_water`) whose displacement by a ligand substituent yields super-additive potency gains [not-implemented: implicit Generalized-Born desolvation is implemented; explicit `GCMC`/`IFST` active-site water thermodynamic profiling is not yet built]
- compute rigorous relative alchemical binding free energies (`ΔΔG_bind(A -> B)` with `< 1.0 kcal/mol` target RMSE against public Wang/Schrödinger `FEP+` benchmark sets) via replica-exchange `λ`-dynamics + Multistate Bennett Acceptance Ratio (`MBAR`) across complex and solvent legs on WebGPU, enforcing closed thermodynamic cycle hysteresis checks (`|∮ ΔΔG| < 0.4 kcal/mol`) [not-implemented: end-point strain-separated enthalpic/GB pocket scoring is implemented; alchemical `λ`-window `FEP`/`MBAR` with cycle-closure certification is not yet built]
- model reversible and irreversible covalent docking (two-state pre-reactive noncovalent pose `K_i` + warhead bond-formation attachment to nucleophilic `CYS`/`SER`/`LYS` residues `k_inact`) [not-implemented: noncovalent pose relaxation is implemented; covalent warhead attachment and two-state `k_inact / K_i` scoring are not yet built]
- decompose converged pose scores per ligand atom and per receptor residue into steric, electrostatic, hydrogen-bond, π-stacking/cation-π, hydrophobic burial, desolvation, and internal torsional strain contributions [partial: steric, electrostatic, hydrogen-bond, hydrophobic, and internal strain decompositions are implemented; explicit directional σ-hole halogen-bond and quadrupole π-stacking/cation-π terms are deferred]
- co-relax selected pocket side-chain and local backbone-hinge atoms jointly with the ligand coordinates under covalent and rotamer tethers [partial: joint cartesian side-chain co-relaxation with harmonic rotamer tethers is implemented; internal `chi`-angle torsion-space and flexible loop/backbone induced-fit sampling are deferred]

## interfaces

exposes:
- pocket loader, cavity detector, trilinear grid builder, parallel pose ensemble relaxer, hydration profiler, alchemical `ΔΔG` perturbation runner, and per-atom / per-residue energy attribution tables

depends on:
- [potential-energy](potential-energy.md) for intramolecular ligand strain, pairwise receptor-ligand kernels, and soft-core alchemical `U(x; λ)`
- [relaxation-and-dynamics](relaxation-and-dynamics.md) for batched pose optimization, replica-exchange `λ` sampling, and `MBAR` integration
- [structure-codec](structure-codec.md) for ligand `SDF`/`SMILES` and receptor `PDB`/`mmCIF` parsing

## invariants

- exact pairwise receptor-ligand evaluation and trilinear grid evaluation agree within `0.15 kcal/mol` inside the interior pocket volume away from steric wall clashes (`r > 0.8 * R_vdw`)
- every reported binding pose score separates intermolecular interaction energy from internal ligand conformational strain (`E_strain >= 0` relative to the unbound global conformer minimum)
- every closed 3-edge or 4-edge alchemical perturbation cycle `A -> B -> C -> A` reports raw cycle-closure hysteresis before cycle-constrained least-squares projection and flags any cycle exceeding `0.5 kcal/mol` uncertainty
