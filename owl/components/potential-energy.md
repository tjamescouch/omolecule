# potential-energy

scalar molecular potential energy functional written once so every cartesian atomic force is derived symbolically rather than hand-coded.

## state

- covalent topology tables: bond pairs with equilibrium lengths, spring constants, and cubic anharmonicity; angle triples with equilibrium angles, bending constants, and stretch-bend couplings; fourier torsion quadruples with periodicities, phases, and barrier heights; and out-of-plane improper inversion quadruples
- nonbonded atom parameters: partial charges, van der waals radii and well depths (buffered 14-7 for `MMFF94` and Lennard-Jones 12-6 for `UFF`), Generalized-Born effective solvation radii, and `1-2` / `1-3` exclusion plus `1-4` scaling masks

## capabilities

- evaluate cubic or harmonic bond-stretch, cubic or fourier-cosine angle-bend, stretch-bend coupling, multi-term periodic proper torsion, and out-of-plane improper inversion energies from 3d cartesian coordinates
- evaluate pairwise `1-4` scaled and nonbonded buffered 14-7 (`MMFF94`) or Lennard-Jones 12-6 (`UFF`) dispersion-repulsion and buffered Coulomb electrostatic energies
- evaluate Still Generalized-Born implicit continuum solvation energy for aqueous versus vacuum conformer ranking
- derive exact 3d cartesian forces as the negative symbolic gradient of total scalar energy without hand-authored derivative code [partial: exact 3d cartesian forces are derived symbolically; periodic unit-cell stress and virial tensors are not implemented]

## interfaces

exposes:
- scalar total energy, per-term energy breakdown (`bond`, `angle`, `torsion`, `improper`, `vdw`, `electrostatic`, `solvation`), per-atom strain energy, and exact 3d cartesian force vectors
- batched gpu energy-and-gradient kernels evaluating up to `4,096` conformers or ligand poses simultaneously within the universal 6-storage-buffer layout

depends on:
- [structure-codec](structure-codec.md) for atom types, covalent bond graph, exclusion masks, and partial charges

## invariants

- symbolic cartesian forces agree with central finite differences of total scalar energy within `1e-7 kcal/(mol*A)` in float64 across arbitrary 3d perturbations
- total potential energy and internal force norms are invariant to rigid 3d translations (`< 1e-12 kcal/mol`) and proper 3d rotations (`< 1e-11 kcal/mol`), and net internal force plus net internal torque sum to zero (`< 1e-11`)
