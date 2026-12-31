# omolecule

[![omolecule live molecular mechanics, 360° torsion barrier scan, 4,096-conformer Boltzmann ensemble, 300 K Langevin dynamics, and COX active-site pocket docking](viewer/hero.gif)](https://tjamescouch.github.io/omolecule/)

**[Launch Live Zero-Backend Workbench (`tjamescouch.github.io/omolecule`) →](https://tjamescouch.github.io/omolecule/)** · **[HD Clip (`viewer/hero.mp4`)](viewer/hero.mp4)**

Open Molecular Mechanics, Vibrational Spectroscopy & Free-Energy Workbench — a browser-native differentiable molecular mechanics simulator, analytical normal-mode infrared (`IR`) and quasi-`RRHO` thermochemistry solver, `4,096`-lane WebGPU conformer ensemble explorer, and soft-core alchemical free-energy perturbation (`FEP` / `MBAR`) instrument built on [Selection Calculus (`sel`)](https://github.com/tjamescouch/sel) within the [Thoughtscape](https://github.com/tjamescouch/thoughtscape) open scientific ecosystem.

In traditional molecular simulation engines, thousands of lines of C++ or CUDA hand-derive chain-rule Cartesian partial derivatives for bond stretches, angle bends, 4-body dihedral torsions, Wilson out-of-plane inversions, vibrational Hessians, alchemical soft-core coupling derivatives, and trilinear receptor grids. In `omolecule`, the scalar potential energy surface lives once in [`sel/potentials.sel`](sel/potentials.sel); `sel` derives exact analytical forces, nested second-order Hessian-vector products, and alchemical derivatives symbolically, lowering via [`sel2metal`](https://github.com/tjamescouch/sel2metal) into `22` standalone browser JavaScript, WebGPU WGSL, and Python kernel bundles held differentially against `RDKit`.

## Physics in Selection Calculus (`sel/potentials.sel`)

Every force, analytical Hessian action, and alchemical free-energy derivative is compiled directly from [`sel/potentials.sel`](sel/potentials.sel):

1. **Quartic / Harmonic Covalent Bond Stretch & Symbolic Cartesian Force**

```math
E_{\text{bond}}(\mathbf{r}_i, \mathbf{r}_j) = \frac{1}{2} k_b \Delta r^2 \left(1 + c_s \Delta r + \frac{7}{12} c_s^2 \Delta r^2\right), \qquad \Delta r = \|\mathbf{r}_i - \mathbf{r}_j\| - r_0, \qquad F_{ix} = -\frac{\partial E_{\text{bond}}}{\partial x_i}
```

```sel
bond_e(ix, iy, iz, jx, jy, jz, kb, r0, cs) =
  0.5 * kb * dr * dr * (1.0 + cs * dr + (7.0 * cs * cs * dr * dr) / 12.0)
  where r = dist3(ix - jx, iy - jy, iz - jz)
        dr = r - r0

bond_gix(ix, iy, iz, jx, jy, jz, kb, r0, cs) = '[ix] bond_e(ix, iy, iz, jx, jy, jz, kb, r0, cs)
```

2. **Nested Forward-over-Reverse Directional Hessian-Vector Product (`H v`) for Normal-Mode `IR` Spectroscopy & `P-RFO` Saddle Search**

```math
\bigl(\mathbf{H}(\mathbf{X})\,\mathbf{v}\bigr)_{ix} = \left.\frac{\partial}{\partial t}\left(\frac{\partial E(\mathbf{X} + t\,\mathbf{v})}{\partial x_i}\right)\right|_{t = 0}
```

```sel
bond_gix_dt(t, ix, iy, iz, jx, jy, jz, kb, r0, cs, dvx, dvy, dvz) =
  '[t] bond_gix(ix + t * dvx, iy + t * dvy, iz + t * dvz, jx, jy, jz, kb, r0, cs)
bond_hvp_ix(ix, iy, iz, jx, jy, jz, kb, r0, cs, dvx, dvy, dvz) =
  bond_gix_dt(0.0, ix, iy, iz, jx, jy, jz, kb, r0, cs, dvx, dvy, dvz)
```

3. **Beutler Soft-Core Alchemical Coupling & Exact Symbolic `∂U / ∂λ` for `MBAR` / `BAR` / `TI` Free-Energy Perturbation**

```math
E_{\text{ele}}^{\text{alch}}(r; \lambda) = \frac{332.0716\,\lambda\,s_{14}\,q_i q_k}{\varepsilon_r\!\left(\sqrt{r^2 + \beta_{\text{sc}}(1 - \lambda)^2} + \delta\right)}, \qquad \frac{\partial E_{\text{ele}}^{\text{alch}}}{\partial \lambda}
```

```sel
alchem_ele_e(ix, iy, iz, kx, ky, kz, q_prod, scale_14, diel, delta, lam, beta_sc) =
  ((lam * scale_14 * q_prod) * 830179.0) / (2500.0 * diel * (r_sc + delta))
  where dx = ix - kx
        dy = iy - ky
        dz = iz - kz
        oml = 1.0 - lam
        r_sc = sqrt(dx * dx + dy * dy + dz * dz + beta_sc * oml * oml + 1e-24)

alchem_ele_dl(ix, iy, iz, kx, ky, kz, q_prod, scale_14, diel, delta, lam, beta_sc) =
  '[lam] alchem_ele_e(ix, iy, iz, kx, ky, kz, q_prod, scale_14, diel, delta, lam, beta_sc)
```

## Quick Start

```bash
python3 src/run.py            # serve zero-backend workbench locally at http://127.0.0.1:8768
python3 src/live.py --check   # verify all 22 lowered JS / WGSL / Python kernel bundles match sel/potentials.sel
pytest -n 4                   # run symbolic FD, Hessian/IR, alchemical MBAR, WebGPU, and 250-molecule RDKit oracle suite
```

## Specification (`owl/`)

This repository is specified first in [OWL](https://github.com/tjamescouch/owl):

- [`owl/product.md`](owl/product.md) — system overview, components, behaviors, and constraints
- [`owl/components/potential-energy.md`](owl/components/potential-energy.md) — symbolic covalent, torsional, nonbonded, `GBSA` continuum solvation, soft-core alchemical, and nested Hessian potentials
- [`owl/components/quantum-and-spectroscopy.md`](owl/components/quantum-and-spectroscopy.md) — analytical mass-weighted normal-mode `IR` spectroscopy, dipole intensities, and Grimme quasi-`RRHO` thermochemistry
- [`owl/components/structure-codec.md`](owl/components/structure-codec.md) — `SMILES` / `SDF` (`V2000`/`V3000`) / `XYZ` / `PDB` parser, `UFF` + `PEOE` / `MMFF94` typer, and chiral/`E`-`Z` 3D embedder
- [`owl/components/relaxation-and-dynamics.md`](owl/components/relaxation-and-dynamics.md) — `L-BFGS` minimization, `P-RFO` `index-1` transition-state search, `4,096`-trial WebGPU conformer ensembles, torsion scans, and Yoshida `NVE` / `BAOAB` Langevin dynamics
- [`owl/components/pocket-scoring.md`](owl/components/pocket-scoring.md) — `0.25 Å` trilinear receptor grids, strain-separated pose relaxation, flexible side-chain co-relaxation, and soft-core alchemical `MBAR`/`BAR`/`TI` binding `ΔΔG`
- [`owl/components/generative-design-and-admet.md`](owl/components/generative-design-and-admet.md) — `3D-SASA` / `3D-PSA` surface quadrature, `ΔG_water->membrane` dielectric-transfer profiling, and planned inverse lead design
- [`owl/components/molecular-workbench.md`](owl/components/molecular-workbench.md) — zero-backend 3D viewport, keyboard-accessible ARIA 2D chemical diagram, bilateral telemetry, and phosphor trace scope
- [`owl/behaviors/structure-to-conformer.md`](owl/behaviors/structure-to-conformer.md) — end-to-end structure-to-ensemble and vibrational analysis loop
- [`owl/behaviors/alchemical-lead-optimization.md`](owl/behaviors/alchemical-lead-optimization.md) — staged soft-core `λ`-window `FEP`/`MBAR` and closed thermodynamic cycle hysteresis certification
- [`owl/behaviors/differential-verification.md`](owl/behaviors/differential-verification.md) — first- and second-order finite-difference, `NVE` conservation, spectroscopy, `MBAR`, WebGPU, and `250`-molecule `RDKit` oracle checks
- [`owl/constraints.md`](owl/constraints.md) — single-source `.sel` physics, `TeX`-above-`SEL` documentation law, WebGPU `6`-buffer portability, units, and scientific scope

## License

[MIT](LICENSE).
