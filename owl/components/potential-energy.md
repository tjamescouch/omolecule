# potential-energy

single-source molecular potential energy and electronic-classical hybrid Hamiltonian written once in selection calculus so every cartesian atomic force, Hessian curvature, multipole torque, and unit-cell virial stress tensor is derived symbolically without hand-coded derivatives.

## state

- covalent topology tables: bond pairs with equilibrium lengths, harmonic/Morse spring constants, and cubic/quartic anharmonicity; angle triples with equilibrium angles, bending constants, Urey-Bradley `1-3` couplings, and stretch-bend couplings; Fourier torsion quadruples with periodicities, phases, barrier heights, and 2d `CMAP` backbone spline grids; and out-of-plane Wilson-Decius improper inversion quadruples
- nonbonded & continuum parameters: partial charges, atomic dipole polarizabilities, quadrupole moments, van der Waals radii and well depths (buffered `14-7` for `MMFF94` and Lennard-Jones `12-6` for `UFF`), Still/OBC2 Generalized-Born effective solvation radii, solvent-accessible surface area (`SASA`) atomic tensions, and `1-2`/`1-3` exclusion plus `1-4` scaling masks
- periodic & long-range state: triclinic `3 x 3` Bravais lattice vectors, reciprocal-space Ewald/Smooth Particle-Mesh Ewald (`SPME`) B-spline charge-spreading grids, and continuous alchemical coupling coordinates `λ_elec, λ_vdw in [0, 1]`

## capabilities

- evaluate cubic or harmonic bond-stretch, cubic or Fourier-cosine angle-bend, stretch-bend coupling, multi-term periodic proper torsion, and out-of-plane improper inversion energies from 3d cartesian coordinates
- evaluate pairwise `1-4` scaled and nonbonded buffered `14-7` (`MMFF94`) or Lennard-Jones `12-6` (`UFF`) dispersion-repulsion and buffered Coulomb electrostatic energies
- evaluate Still Generalized-Born implicit continuum solvation energy for aqueous versus vacuum conformer ranking
- derive exact 3d cartesian forces as the negative symbolic gradient of total scalar energy without hand-authored derivative code
- derive exact analytical second-derivative `3N x 3N` cartesian Hessian matrices and directional Hessian-vector products (`H v`) from nested `.sel` symbolic differentiation for Newton-Raphson saddle searches, harmonic vibrational normal modes, and rigid-rotor-harmonic-oscillator (`RRHO`) conformational entropy [not-implemented: first-order symbolic cartesian gradients are lowered today; nested second-order Hessian and Hessian-vector kernels in `sel/potentials.sel` are not yet emitted]
- evaluate self-consistent induced-dipole polarizable electrostatics and anisotropic atomic multipoles (`charge + dipole + quadrupole`, AMOEBA/HIPPO style) with Thole short-range damping solved via `@` polarization energy minimization at each geometry step [not-implemented: fixed-charge buffered Coulomb and Generalized-Born electrostatics are implemented; inducible atomic dipoles and higher multipoles are not yet built]
- evaluate Smooth Particle-Mesh Ewald (`SPME`) long-range periodic electrostatics, dispersion Ewald sums, and exact `3 x 3` analytical virial stress tensors `σ_αβ = (1 / V) ∂E / ∂ε_αβ` under triclinic periodic boundary conditions on WebGPU [not-implemented: isolated/implicit-solvent cluster potentials are implemented; periodic triclinic `SPME` FFT meshes and virial stress tensors are not yet built]
- evaluate continuous bond-order reactive potentials (`ReaxFF` / empirical valence bond `EVB`) and soft-core alchemically coupled `U(x; λ)` potentials allowing smooth covalent bond formation, proton transfer, and singularity-free atom creation/annihilation at `λ -> 0` and `λ -> 1` [not-implemented: fixed-topology covalent bonds are implemented; reactive bond-order switching and soft-core `λ`-coupled Hamiltonians are not yet built]

## interfaces

exposes:
- scalar total energy, per-term energy breakdown (`bond`, `angle`, `torsion`, `improper`, `vdw`, `electrostatic`, `solvation`), per-atom strain energy, and exact 3d cartesian force vectors
- batched gpu energy-and-gradient kernels evaluating up to `4,096` conformers or ligand poses simultaneously within the universal 6-storage-buffer layout
- directional Hessian-vector product operator, virial stress tensor, and alchemical `∂U / ∂λ` derivative stream [not-implemented: exposed once nested second-derivative, periodic, and alchemical `.sel` kernels land]

depends on:
- [structure-codec](structure-codec.md) for atom types, covalent bond graph, exclusion masks, lattice vectors, and partial charges

## invariants

- symbolic cartesian forces agree with central finite differences of total scalar energy within `1e-7 kcal/(mol*A)` in float64 across arbitrary 3d perturbations
- total potential energy and internal force norms are invariant to rigid 3d translations (`< 1e-12 kcal/mol`) and proper 3d rotations (`< 1e-11 kcal/mol`), and net internal force plus net internal torque sum to zero (`< 1e-11`)
- wherever analytical Hessians or alchemical `∂U / ∂λ` derivatives are enabled, `H_ij == H_ji` to machine precision and `H v` agrees with central finite differences of cartesian forces within `1e-6 kcal/(mol*A^2)`
