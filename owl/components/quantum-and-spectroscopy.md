# quantum-and-spectroscopy

analytical normal-mode vibrational spectroscopy, quasi-RRHO molecular thermochemistry, and planned tight-binding electronic-structure predictor.

## state

- analytical `3N x 3N` cartesian and mass-weighted Hessian matrices `H^(mw) = M^(-1/2) H M^(-1/2)`, principal moments of inertia `(I_a, I_b, I_c)` (`amu·Å^2`), and orthonormal Eckart translational-rotational basis `D` plus internal vibrational subspace `B_int`
- normal-mode wavenumbers `ν̃_k` (`cm^-1`), reduced masses `μ_k` (`amu`), force constants (`mdyne/Å`), Born partial-charge dipole-derivative vectors `∂μ / ∂Q_k` (`D/(Å·amu^(1/2))`), molar integrated infrared intensities `I_k` (`km/mol`), and Grimme quasi-RRHO thermodynamic functions (`ZPVE`, `H(T)`, `S(T)`, `G(T)`)
- valence atomic-orbital basis, overlap matrix `S`, converged `GFN2-xTB` molecular orbitals `C`, and `GIAO` nuclear magnetic shielding tensors [not-implemented: classical force-field analytical Hessians and Born-charge dipole derivatives are active today; self-consistent tight-binding electronic orbitals and `NMR` shielding tensors are not yet built]

## capabilities

- compute analytical harmonic infrared (`IR`) vibrational spectra from the nested symbolic Hessian—extracting Eckart-projected wavenumbers (`cm^-1`), reduced masses, Cartesian eigenmode displacements, Born-charge `IR` absorption intensities (`km/mol`) from `||∂μ / ∂Q_k||^2`, and Lorentzian line-broadened absorbance curves across `400..4000 cm^-1` [partial: analytical harmonic `IR` wavenumbers, intensities, eigenmodes, and Lorentzian spectra are implemented in both Python and browser JS; quantum polarizability-derivative Raman activities are not yet built]
- compute zero-point vibrational energy (`ZPVE`), Grimme free-rotor-damped quasi-`RRHO` vibrational entropy (`cutoff = 100 cm^-1`), rigid-rotor rotational entropy, Sackur-Tetrode translational entropy, enthalpy `H(T)`, and Gibbs free energy `G(T)` at configurable temperature and pressure
- solve self-consistent extended tight-binding electronic structure (`GFN2-xTB` with `D4` dispersion) and derive implicit Hellmann-Feynman plus Pulay nuclear forces [not-implemented: classical `MMFF94` and `UFF` Hamiltonians are active today; self-consistent `GFN2-xTB` SCF solver is not yet built]
- couple a quantum active site electrostatically and mechanically to a surrounding classical receptor (`QM/MM` electrostatic embedding with link-atom projection) [not-implemented: pure classical receptor-ligand mechanics is implemented; `QM/MM` boundary coupling is not yet built]
- predict `1H` and `13C` `NMR` chemical shifts (`ppm` vs `TMS`) and `sTDA-xTB` `UV-Vis` excitation spectra [not-implemented: `IR` vibrational spectroscopy is implemented; `NMR` shielding and `UV-Vis` excited states are not yet built]
- compute volumetric `HOMO`/`LUMO`, molecular electrostatic potential (`ESP`), and Fukui reactivity fields (`f^+`, `f^-`, `Δf`) [not-implemented: atomic partial charges and dipole moments are computed today; volumetric orbital and Fukui grids are not yet built]

## interfaces

exposes:
- `compute_vibrational_spectrum` (`src/spectroscopy.py`) and `computeVibrationalSpectrum` (`viewer/molecule.mjs`) returning linearity classification, raw acoustic wavenumbers, internal normal-mode tables (`wavenumber_cm1`, `ir_intensity_km_mol`, `reduced_mass_amu`, `force_constant_mdyne_a`, `cartesian_displacement`), Lorentzian absorbance curves, and quasi-`RRHO` thermochemistry
- single-point `GFN2-xTB` electronic energies, Wiberg bond orders, `NMR` shifts, and volumetric orbital grids [not-implemented: exposed once tight-binding SCF and shielding solvers land]

depends on:
- [potential-energy](potential-energy.md) for analytical `3N x 3N` cartesian Hessians, scalar energies, and forces
- [structure-codec](structure-codec.md) for atomic masses, coordinates, covalent topology, and partial charges

## invariants

- translational and rotational acoustic modes (`6` modes for nonlinear molecules, `5` for linear molecules, `3` for single atoms) of the unprojected mass-weighted Hessian separate cleanly near `0 cm^-1` (`max |ν̃_acoustic| < 5 cm^-1`) at any converged stationary geometry (`max ||F_i||_2 < 1e-5 kcal/(mol·Å)`)
- every Eckart-projected internal normal mode is orthogonal to all rigid center-of-mass translations and rigid infinitesimal rotations (`||D^T e_k||_2 < 1e-12`)
- centrosymmetric stretching modes whose displacement preserves zero dipole change (`∂μ / ∂Q_k = 0`, such as the symmetric `O=C=O` stretch of linear `CO_2`) yield zero infrared absorption intensity (`I_k < 1e-10 km/mol`), while antisymmetric and bending modes yield strictly positive `IR` intensity
- reference Python (`src/spectroscopy.py`) and browser JavaScript (`viewer/molecule.mjs`) normal-mode wavenumbers and `IR` intensities agree within `1e-5 cm^-1` and `1e-5 km/mol` on identical coordinates
