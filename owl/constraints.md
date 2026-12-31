# constraints

## single source of molecular physics

> write all covalent, torsional, out-of-plane, nonbonded, continuum solvation, soft-core alchemical, and receptor-grid potential energy equations once in `sel/potentials.sel`; never hand-author first-order cartesian force derivatives, second-order Hessian derivatives, or alchemical coupling derivatives in python, javascript, or wgsl.

- lower `sel/potentials.sel` via `sel2metal` (`python3 src/live.py`) into committed standalone artifacts (`src/_potentials_gen.py`, `viewer/potentials.sel.mjs`, and `viewer/potentials.wgsl.mjs`) so tests and browsers run without compiling `sel2metal` first
- fail verification (`python3 src/live.py --check`) whenever any committed `.mjs`, `.wgsl`, or `.py` kernel artifact drifts from `sel/potentials.sel`
- display the equivalent rendered `TeX` (` ```math ... ``` `) equation immediately above or beside every Selection Calculus (`.sel`) snippet in documentation and specifications

## stack and webgpu portability

- reference engine and verification suite: python 3 (`>= 3.10`), `numpy`, `scipy`, and `pytest`, using `rdkit` strictly inside `tests/` as a differential verification oracle (`0` runtime `rdkit` imports in `src/`)
- browser workbench: vanilla es modules, static `viewer/index.html`, web workers, canvas 2d / webgl2 rendering, and webgpu wgsl compute with zero server backend
- keep every webgpu compute pipeline within a `6`-storage-buffer layout (`<= 8` storage buffers per shader stage) so default webgpu adapter limits succeed across desktop, mobile, and software-vulkan drivers

## units and physical constants

- express distances in angstroms (`Å`), angles in degrees (`deg`), atomic masses in unified atomic mass units (`amu`), partial charges in elementary charges (`e`), energies in `kcal/mol`, forces in `kcal/(mol·Å)`, Hessian curvatures in `kcal/(mol·Å^2)`, timesteps in femtoseconds (`fs`), temperatures in kelvin (`K`), vibrational wavenumbers in `cm^-1`, dipole moments in `Debye` (`1 e·Å = 4.80320471257 D`), and integrated infrared intensities in `km/mol`
- use the exact IEEE-754 Coulomb conversion constant `332.0716 kcal·Å/(mol·e^2)` (`830179 / 2500`) and `1 mdyne·Å = 143.9325 kcal/mol` across all force-field kernels

## safety and scientific scope

- target biophysical simulation, molecular mechanics, vibrational spectroscopy, conformer thermodynamics, and benign public therapeutic benchmark structures within the [Thoughtscape](https://github.com/tjamescouch/thoughtscape) open scientific instrument ecosystem
- exclude datasets, presets, or optimization objectives targeting toxins, chemical weapons, illicit controlled substances, or dangerous pathogens
- state every physical approximation explicitly: classical fixed-charge mechanics does not model covalent bond breaking, electronic charge transfer, or quantum polarizability, and every binding pose score separates internal ligand strain from intermolecular interaction energy
- refuse unsupported elements, hypervalent valence violations, or malformed structure records by naming the exact atom index, element symbol, and rule violated rather than substituting zero parameters

## layout and style

- keep repository root minimal (`LICENSE`, `README.md`, `pyproject.toml`, `requirements.txt`, `owl/`, `sel/`, `src/`, `viewer/`, `tests/`)
- maintain the monochrome `o`-series bench-instrument aesthetic (`#0a0a0a` ground, high-contrast structural typography, phosphor trace plots, and full keyboard and aria accessibility on the 2d chemical graph)
- license all original code, `.sel` potentials, and documentation under `MIT` (`LICENSE`)
