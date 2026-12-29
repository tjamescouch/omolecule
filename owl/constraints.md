# constraints

## single source of molecular physics

> write all covalent, torsional, nonbonded, solvation, and pocket-grid potential energy equations once in `sel/potentials.sel`; never hand-author cartesian force derivatives or dihedral jacobians in python, javascript, or wgsl.

- compile `sel/potentials.sel` via `sel2metal` into committed standalone browser and python modules so contributors and ci run without building `sel2metal` first
- regenerate committed `.mjs`, `.wgsl`, and python kernel artifacts whenever any `.sel` potential equation changes

## stack & webgpu portability

- reference engine and verification suite: python 3, numpy, scipy, and pytest, using `rdkit` (and optional `openmm`) strictly as differential test oracles
- browser workbench: vanilla es modules, single static `viewer/index.html`, web workers, webgl2 / canvas 2d rendering, and webgpu wgsl compute
- keep every webgpu conformer and pose compute pipeline within a universal `6`-storage-buffer layout (`<= 8` storage buffers per shader stage) so default webgpu adapter limits succeed across desktop, mobile, and software-vulkan drivers without elevated device limits
- zero runtime python or server backend: run the entire interactive workbench client-side from static files

## safety & scientific scope

- target biophysical simulation, molecular mechanics, conformer thermodynamics, and benign public therapeutic benchmark structures
- exclude datasets, presets, or generative optimization objectives targeting toxins, chemical weapons, illicit controlled substances, or dangerous pathogens
- report every physical approximation honestly: classical fixed-charge mechanics does not model covalent bond breaking, electronic polarization, or quantum charge transfer, and pocket scores always report internal ligand strain alongside intermolecular interaction energy
- refuse unsupported elements, missing force-field atom types, or malformed structure records explicitly by name rather than substituting zero parameters

## layout & style

- keep repository root minimal (`LICENSE`, `README.md`, `pyproject.toml`, `requirements.txt`, `sel/`, `src/`, `viewer/`, `docs/`, `examples/`, `tests/`, `owl/`)
- maintain the monochrome `o`-series bench-instrument aesthetic (`#0a0a0a` ground, high-contrast structural typography, phosphor trace plots, and full keyboard and aria accessibility on the 2d chemical graph)
- license all original code, `.sel` potentials, and documentation under mit (`LICENSE`)
