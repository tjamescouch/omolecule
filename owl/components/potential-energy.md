# potential-energy

single-source molecular potential energy surface written once in selection calculus so every cartesian force, analytical Hessian curvature, continuum solvation force, and alchemical coupling derivative is derived symbolically.

## state

- covalent topology tables: bond pairs `(i, j)` with equilibrium length `r_0` (`Å`), spring constant `k_b` (`kcal/(mol·Å^2)`), and cubic anharmonicity `c_s` (`Å^-1`); angle triples `(i, j, k)` with equilibrium angle `θ_0` (`deg`), bending constant `k_a`, cubic factor `c_b`, linear flag, and stretch-bend couplings `(k_ba,ij, k_ba,kj)` or Fourier coefficients `(c_0..c_4)`; proper torsion quadruples `(i, j, k, l)` with Fourier barriers `(V_1, V_2, V_3, V_6)` (`kcal/mol`); and Wilson out-of-plane improper quadruples `(i, j, k, l)` with inversion constant `k_oop`
- nonbonded and continuum solvation parameters: atomic partial charges `q_i` (`e`), van der Waals radii `R^*` (`Å`) and well depths `ε` (`kcal/mol`) for buffered `14-7` (`MMFF94`) and Lennard-Jones `12-6` (`UFF`), `1-2`/`1-3` exclusions and `1-4` scaling factors (`0.75` electrostatic, `0.5` `UFF` `1-4` steric), Still Generalized-Born effective radii `R_i^Born` (`Å`), solvent dielectric `ε_solv`, and probe-inflated nonpolar `SASA` radii `R_vdw,i + 1.4 Å` with surface tension `γ = 0.0054 kcal/(mol·Å^2)`
- soft-core alchemical state: continuous electrostatic and steric coupling coordinates `λ_elec, λ_vdw in [0, 1]` and Beutler soft-core regularization parameters `(α_sc, β_sc)`
- periodic and polarizable state: triclinic `3 x 3` Bravais lattice vectors and inducible atomic multipoles [not-implemented: isolated and continuum-solvated molecular and pocket topologies are active today; periodic lattice meshes and inducible dipoles are not yet built]

## capabilities

- evaluate quartic anharmonic (`MMFF94`, `c_s = -2.0 Å^-1`) or harmonic (`UFF`, `c_s = 0`) bond-stretch potential energy and exact symbolic cartesian gradients:

```math
E_{\text{bond}}(\mathbf{r}_i, \mathbf{r}_j) = \frac{1}{2} k_b \Delta r^2 \left(1 + c_s \Delta r + \frac{7}{12} c_s^2 \Delta r^2\right), \qquad \Delta r = \|\mathbf{r}_i - \mathbf{r}_j\| - r_0, \qquad \mathbf{g}_i = \frac{\partial E_{\text{bond}}}{\partial \mathbf{r}_i}
```

```sel
bond_e(ix, iy, iz, jx, jy, jz, kb, r0, cs) =
  0.5 * kb * dr * dr * (1.0 + cs * dr + (7.0 * cs * cs * dr * dr) / 12.0)
  where r = dist3(ix - jx, iy - jy, iz - jz)
        dr = r - r0

bond_gix(ix, iy, iz, jx, jy, jz, kb, r0, cs) = '[ix] bond_e(ix, iy, iz, jx, jy, jz, kb, r0, cs)
```

- evaluate cubic angle-bend plus stretch-bend coupling (`MMFF94`), linear `sp` bend `k_a (1 + cos θ)`, Fourier cosine angle-bend (`UFF`, `n = 1..4`), branch-cut-free Chebyshev 4-body dihedral torsions (`n = 1, 2, 3, 6`), and Wilson out-of-plane improper inversions:

```math
E_{\text{torsion}}(\phi) = \frac{1}{2}\Bigl[V_1 (1 + \cos\phi) + V_2 (1 - \cos 2\phi) + V_3 (1 + \cos 3\phi) + V_6 (1 - \cos 6\phi)\Bigr], \qquad \cos\phi = \frac{(\mathbf{b}_1 \times \mathbf{b}_2)\cdot(\mathbf{b}_2 \times \mathbf{b}_3)}{\|\mathbf{b}_1 \times \mathbf{b}_2\|\,\|\mathbf{b}_2 \times \mathbf{b}_3\|}
```

```sel
torsion_e(ix, iy, iz, jx, jy, jz, kx, ky, kz, lx, ly, lz, v1, v2, v3, v6) =
  0.5 * (v1 * (1.0 + cp) + v2 * (1.0 - c2p) + v3 * (1.0 + c3p) + v6 * (1.0 - c6p))
```

- evaluate pairwise `1-4` scaled and nonbonded buffered `14-7` (`MMFF94`) or Lennard-Jones `12-6` (`UFF`) dispersion-repulsion and buffered Coulomb electrostatics (`δ = 0.05 Å`)
- evaluate polar Still Generalized-Born continuum solvation across configurable solvent dielectrics (`ε_solv = 78.5` water to `ε_solv = 4.0` membrane interior) together with smooth Gaussian-overlap nonpolar cavity surface-area (`SASA`) burial (`GBSA`):

```math
E_{\text{GB}, ik}(r) = -\frac{1}{2}\left(1 - \frac{1}{\varepsilon_{\text{solv}}}\right)\frac{332.0716\, q_i q_k}{\sqrt{r^2 + R_i R_k \exp\!\left(-r^2 / (4 R_i R_k)\right)}}, \qquad \Delta E_{\text{SASA}, ik}(r) = -w_{ik} \exp\!\left(-\frac{r^2}{\sigma_{ik}^2}\right)
```

```sel
gb_pair_e(ix, iy, iz, kx, ky, kz, q_prod, ri_born, rk_born, gb_prefac) =
  ((gb_prefac * q_prod) * 830179.0) / (2500.0 * f_gb)

sasa_pair_e(ix, iy, iz, kx, ky, kz, w_burial, inv_sigma2) =
  (0.0 - w_burial) * exp((0.0 - r2) * inv_sigma2)
```

- derive exact analytical directional Hessian-vector products (`H(X) v`) and full `3N x 3N` cartesian Hessian matrices via nested forward-over-reverse symbolic differentiation across all covalent, torsional, out-of-plane, van der Waals, Coulomb, Generalized-Born, `SASA`, and trilinear pocket-grid kernels:

```math
\bigl(\mathbf{H}(\mathbf{X})\,\mathbf{v}\bigr)_{i\alpha} = \left.\frac{\partial}{\partial t}\left(\frac{\partial E(\mathbf{X} + t\,\mathbf{v})}{\partial X_{i\alpha}}\right)\right|_{t = 0}
```

```sel
bond_gix_dt(t, ix, iy, iz, jx, jy, jz, kb, r0, cs, dvx, dvy, dvz) =
  '[t] bond_gix(ix + t * dvx, iy + t * dvy, iz + t * dvz, jx, jy, jz, kb, r0, cs)
bond_hvp_ix(ix, iy, iz, jx, jy, jz, kb, r0, cs, dvx, dvy, dvz) =
  bond_gix_dt(0.0, ix, iy, iz, jx, jy, jz, kb, r0, cs, dvx, dvy, dvz)
```

- evaluate Beutler soft-core alchemically coupled van der Waals and buffered Coulomb potentials `U(X; λ_elec, λ_vdw)` together with exact symbolic coupling derivatives `∂U / ∂λ` for singularity-free atom creation and annihilation across `λ in [0, 1]`:

```math
E_{\text{vdw}}^{\text{alch}}(r; \lambda) = \lambda \varepsilon \left[\left(\frac{R^{*6}}{r^6 + \alpha_{\text{sc}}(1 - \lambda) R^{*6}}\right)^2 - 2\left(\frac{R^{*6}}{r^6 + \alpha_{\text{sc}}(1 - \lambda) R^{*6}}\right)\right], \qquad \frac{\partial E_{\text{vdw}}^{\text{alch}}}{\partial \lambda}
```

```sel
alchem_vdw_gix(ix, iy, iz, kx, ky, kz, r_star, eps, mode, lam, alpha_sc) =
  '[ix] alchem_vdw_e(ix, iy, iz, kx, ky, kz, r_star, eps, mode, lam, alpha_sc)
alchem_vdw_dl(ix, iy, iz, kx, ky, kz, r_star, eps, mode, lam, alpha_sc) =
  '[lam] alchem_vdw_e(ix, iy, iz, kx, ky, kz, r_star, eps, mode, lam, alpha_sc)
```

- evaluate self-consistent induced-dipole polarizable electrostatics and anisotropic atomic multipoles (`AMOEBA`/`HIPPO` style) with Thole short-range damping [not-implemented: fixed-charge buffered Coulomb and `GBSA` continuum electrostatics are implemented; inducible multipoles are not yet built]
- evaluate Smooth Particle-Mesh Ewald (`SPME`) periodic electrostatics and `3 x 3` analytical virial stress tensors under triclinic periodic boundary conditions [not-implemented: non-periodic cluster and pocket-grid potentials are implemented; periodic `SPME` meshes and virials are not yet built]
- evaluate continuous bond-order reactive covalent potentials (`ReaxFF` / `EVB`) for covalent bond breaking and proton transfer [not-implemented: fixed-topology covalent bonds and soft-core alchemical nonbonded coupling are implemented; reactive bond-order switching is not yet built]

## interfaces

exposes:
- scalar total energy, per-term breakdown (`bond`, `angle`, `torsion`, `improper`, `vdw`, `electrostatic`, `solvation`, `polar_solvation`, `sasa`), per-atom strain energy, and exact 3d cartesian force vectors (`-∇_X E`)
- exact directional Hessian-vector product operator (`H(X) v`) and full `3N x 3N` analytical cartesian Hessian matrix (`∇_X^2 E`)
- soft-core alchemical energy, cartesian forces, and exact symbolic coupling derivatives (`∂U / ∂λ_elec`, `∂U / ∂λ_vdw`)
- batched gpu energy-and-gradient kernels evaluating up to `4,096` conformers or ligand poses simultaneously
- periodic virial stress tensor `σ_αβ` [not-implemented: requires periodic triclinic `SPME` kernels]

depends on:
- [structure-codec](structure-codec.md) for atom types, covalent bond graph, topological exclusions, atomic radii, and partial charges

## invariants

- symbolic cartesian forces agree with central finite differences (`ε = 1e-6 Å`) of total scalar energy within `1e-7 kcal/(mol·Å)` in float64 across all `12` energy-and-gradient kernel bundles and full molecular topologies (vacuum, `GB`, and `GBSA`)
- total potential energy is invariant to rigid 3d translations (`< 1e-12 kcal/mol`) and proper `SO(3)` rotations (`< 1e-11 kcal/mol`), force vectors covary under rotation (`< 1e-10 kcal/(mol·Å)`), and net internal force plus net internal torque vanish (`< 1e-11`)
- analytical `3N x 3N` cartesian Hessians are symmetric (`max |H_ab - H_ba| < 1e-11 kcal/(mol·Å^2)` without post-hoc symmetrization), and directional Hessian-vector products `H(X) v` agree with central finite differences of analytical forces within `1e-6 kcal/(mol·Å^2)` across all `10` second-order kernel bundles
- soft-core alchemical potentials vanish identically at `λ = 0` (`|E| < 1e-15 kcal/mol` even at `r = 0 Å` zero-distance overlap), match the unperturbed nonbonded potential at `λ = 1` within `1e-12 kcal/mol`, and satisfy central finite differences on `∂U / ∂λ` within `1e-7 kcal/mol`
