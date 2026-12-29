# potential-energy

scalar molecular potential energy functional written once so every cartesian atomic force and hessian-vector product is derived symbolically rather than hand-coded.

## state

- covalent topology tables: bond pairs `(i, j)` with equilibrium lengths `r0` and spring constants `kb`, angle triples `(i, j, k)` with `theta0` and `ka`, fourier torsion quadruples `(i, j, k, l)` with periodicities `n`, phases `gamma`, and barrier heights `Vn`, and out-of-plane improper quadruples
- nonbonded atom parameters: partial charges `q_i`, lennard-jones well depths `eps_i` and radii `sigma_i`, generalized-born or distance-dependent dielectric screening radii, and `1-2` / `1-3` exclusion plus `1-4` scaling masks

## capabilities

- evaluate harmonic bond-stretch, harmonic or cosine angle-bend, multi-term periodic proper torsion, and out-of-plane improper inversion energies from 3d cartesian coordinates `X: [N, 3]` [not-implemented: greenfield spec]
- evaluate pairwise `1-4` scaled and nonbonded lennard-jones 12-6 dispersion-repulsion and damped coulomb electrostatic energies [not-implemented: greenfield spec]
- evaluate implicit continuum solvation energy for aqueous vs vacuum conformer ranking [not-implemented: greenfield spec]
- derive exact 3d cartesian forces `F = -grad_X E(X)` and stress/virial sensitivities symbolically without hand-authored derivative code [not-implemented: greenfield spec]

## interfaces

exposes:
- scalar total energy, per-term energy breakdown (`bond`, `angle`, `torsion`, `improper`, `vdw`, `electrostatic`, `solvation`), per-atom strain energy, and exact cartesian force vectors `F: [N, 3]`
- batched gpu energy-and-gradient kernels evaluating `M` conformers or ligand poses simultaneously

depends on:
- [structure-codec](structure-codec.md) for atom types, covalent bond graph, exclusion masks, and partial charges

## invariants

- symbolic cartesian forces agree with central finite differences of total scalar energy within `1e-7 kcal/(mol*A)` in float64 across arbitrary 3d perturbations
- total potential energy and internal force norms are invariant to rigid 3d translations (`< 1e-12 kcal/mol`) and proper 3d rotations (`< 1e-11 kcal/mol`), and net internal force plus net internal torque sum to zero (`< 1e-11`)
