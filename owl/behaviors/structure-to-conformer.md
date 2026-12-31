# structure-to-conformer

end-to-end flow from entering a chemical structure to inspecting its relaxed 3d conformer ensemble, atomic forces, and vibrational spectrum.

## flow

1. user selects one of the `10` benchmark presets, opens a `#mol=` share URL, or inputs a `SMILES`, `SDF` (`V2000`/`V3000`), or `XYZ` structure (with optional cropped `PDB` receptor pocket).
2. [structure-codec](../components/structure-codec.md) parses the chemical graph, validates valences and supported elements, assigns `UFF` + Gasteiger-Marsili (`PEOE`) or `MMFF94` parameters, preserves `@`/`@@` and `E`/`Z` stereocenters, updates the 2d ARIA diagram, and embeds initial 3d coordinates.
3. [potential-energy](../components/potential-energy.md) evaluates the initial per-term energy breakdown and symbolic cartesian forces (`-∇_X E`), highlighting high-strain bonds and force vectors immediately.
4. [relaxation-and-dynamics](../components/relaxation-and-dynamics.md) relaxes a single conformer via `L-BFGS` or launches up to `4,096` parallel torsion-seeded conformer or [pocket-scoring](../components/pocket-scoring.md) pose trials on WebGPU (with automatic float64 CPU worker fallback).
5. top conformers and energy outliers are re-evaluated in float64, deduplicated by symmetry-aware heavy-atom Kabsch `RMSD < 0.25 Å`, and ranked by Boltzmann weight at `298.15 K`.
6. at any stationary minimum or `P-RFO` saddle point, [quantum-and-spectroscopy](../components/quantum-and-spectroscopy.md) evaluates the analytical `3N x 3N` Hessian to report Eckart-projected harmonic `IR` wavenumbers (`cm^-1`), dipole intensities (`km/mol`), and quasi-`RRHO` Gibbs free energy `G(T)`.
7. user probes atoms, bonds, or rotatable torsions across the synchronized 2d/3d views in [molecular-workbench](../components/molecular-workbench.md) or exports a multi-record `V2000` `SDF` or `#mol=` share link.

## failure modes

- invalid `SMILES` syntax, unclosed ring, broken valence, or unsupported element: [structure-codec](../components/structure-codec.md) raises `MoleculeRefusalError` naming the exact atom index, element symbol, and violated rule while keeping the previous valid molecule active in the UI.
- severe initial 3d steric overlap (`r_ij < 0.8 Å`): `L-BFGS` runs a 20-step soft-core clash-relief schedule (`soft_r` ramped from `0.65 Å` to `0.0 Å` with `0.08 Å` displacement caps) before switching to exact potentials so forces never overflow to `NaN`.
- WebGPU adapter unavailable in the host browser: `viewer/gpu_ensemble.mjs` falls back seamlessly to float64 Web Worker conformer sampling and reports the active CPU backend.
