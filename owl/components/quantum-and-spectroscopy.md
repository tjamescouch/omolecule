# quantum-and-spectroscopy

differentiable semiempirical tight-binding and density-functional electronic-structure solver, QM/MM boundary coupler, and analytical vibrational, electronic, and magnetic-resonance spectroscopy predictor written in selection calculus.

## state

- valence atomic-orbital basis set (`STO-3G` / minimal multipole-expanded Slater-type shells), overlap matrix `S`, core Hamiltonian `H_0`, self-consistent atomic/shell monopoles, dipoles, and quadrupoles, and Fermi-level electronic temperature (`K`)
- converged molecular orbital coefficient matrix `C`, orbital eigenvalues `ε_i`, Mulliken/CM5/Wiberg bond-order matrices, and frontier `HOMO`/`LUMO` volumetric density grids
- mass-weighted cartesian Hessian eigenmodes, Born effective dipole-derivative tensors `∂μ / ∂R`, polarizability-derivative tensors `∂α / ∂R`, and gauge-including atomic-orbital (`GIAO`) nuclear magnetic shielding tensors

## capabilities

- solve self-consistent extended tight-binding electronic structure (`GFN2-xTB` Hamiltonian expressed as an `@` variational electronic free-energy minimization in `.sel` subject to `C^T S C = I` with Anderson/DIIS charge mixing and D4 London dispersion) for systems up to `500` atoms directly on WebGPU, Metal, and CUDA, deriving exact Hellmann-Feynman + Pulay nuclear forces via implicit differentiation of the SCF fixed point [not-implemented: classical `MMFF94`/`UFF` force fields are implemented; `.sel` variational `GFN2-xTB` SCF solver and implicit Pulay gradients are not yet built]
- couple a quantum-mechanical active site (`QM` ligand + catalytic residues/cofactors/metal center) electrostatically and mechanically to a surrounding classical protein/solvent environment (`QM/MM` electrostatic embedding with hydrogen link-atom Jacobian projection) [not-implemented: pure classical receptor-ligand mechanics is implemented; `QM/MM` electrostatic embedding and link-atom force projection are not yet built]
- compute analytical harmonic infrared (`IR`) absorption and Raman scattering spectra (wavenumbers `cm^-1`, IR intensities from `||∂μ / ∂Q_k||^2`, Raman activities, and zero-point vibrational energies) and animate any selected normal mode live in 3d [not-implemented: requires nested `.sel` Hessian and dipole-derivative kernels]
- predict `1H` and `13C` chemical shifts (`ppm` relative to `TMS`) and scalar `J`-coupling multiplets via semiempirical/DFT shielding tensors or differentiable graph-field chemical-environment descriptors, mapping every simulated NMR peak bidirectionally onto its symmetry-equivalent atoms in the 2d and 3d views [not-implemented: NMR shielding and `J`-coupling prediction is not yet built]
- compute conceptual-DFT reactivity fields—Fukui nucleophilic/electrophilic attack functions `f^+(r)`, `f^-(r)`, dual descriptor `Δf(r)`, molecular electrostatic potential (`ESP`) surfaces on the `0.001 e/bohr^3` isodensity contour, and `HOMO`/`LUMO` isosurfaces—to pinpoint metabolic soft spots and covalent warhead electrophilicity [not-implemented: Gasteiger partial charges are displayed today; volumetric `ESP`, `HOMO`/`LUMO`, and Fukui field raymarching are not yet built]

## interfaces

exposes:
- single-point and batched `QM` / `QM/MM` energy, Hellmann-Feynman + Pulay cartesian forces, Wiberg bond orders, CM5 partial charges, and spin-state diagnostics
- simulated `IR`, Raman, `UV-Vis` (`sTDA-xTB`), and `1H`/`13C` `NMR` spectral peak tables and Lorentzian/Gaussian line-broadened curves
- 3d volumetric scalar grids (`HOMO`, `LUMO`, total electron density, `ESP`, and Fukui reactivity) for GPU isosurface and raymarched rendering

depends on:
- [structure-codec](structure-codec.md) for atomic numbers, total formal charge, spin multiplicity, and `QM`/`MM` region partitions
- [potential-energy](potential-energy.md) for classical outer-region `MM` terms and dispersion couplings

## invariants

- implicit-differentiated SCF nuclear forces agree with central finite differences of converged variational electronic free energy within `1e-5 Eh/bohr` (`~0.012 kcal/(mol*A)`) whenever SCF density convergence reaches `||Δq||_inf < 1e-7`
- translational and rotational acoustic modes (`6` modes, or `5` for linear molecules) separate cleanly near `0 cm^-1` (`|ω| < 5 cm^-1`) at any converged stationary geometry (`max ||F|| < 1e-5 kcal/(mol*A)`)
