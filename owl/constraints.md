# constraints

## single source of molecular physics

> write all covalent, torsional, nonbonded, solvation, and pocket-grid potential energy equations once in `sel/potentials.sel`; never hand-author cartesian force derivatives (`dE/dx`, `dE/dy`, `dE/dz`) or dihedral jacobians in python, javascript, or wgsl.

- compile `sel/potentials.sel` via `sel2metal` into committed standalone browser modules (`viewer/potentials.sel.mjs` and `viewer/potentials.wgsl.mjs`) so contributors and ci can run and test without building `sel2metal` first.
- regenerate committed `.mjs` and `.wgsl` artifacts from `sel/*.sel` whenever any energy equation changes.

## stack

- reference engine and verification suite: python 3, numpy, scipy, pytest, with `rdkit` (and optional `openmm`) used strictly as differential test oracles in `tests/`.
- browser workbench: vanilla es modules (`viewer/*.mjs`), single static `viewer/index.html`, web workers, webgl2 / three.js or canvas 2d rendering, and webgpu wgsl compute.
- zero runtime python or server backend: the entire interactive workbench runs client-side from static files on github pages.

## safety & scientific scope

- target legitimate biophysical simulation, molecular mechanics, conformer thermodynamics, and benign public therapeutic benchmark structures (such as standard pdb co-crystal complexes).
- do not include datasets, presets, or generative optimization objectives targeting toxins, chemical weapons, illicit controlled substances, or dangerous pathogens.
- report every physical approximation honestly in the ui and docs (classical fixed-charge mechanics cannot model covalent bond breaking, electronic polarization, or quantum charge transfer; report internal ligand strain alongside pocket scores rather than hiding strained poses).
- refuse unsupported elements, missing force-field atom types, or malformed structure records explicitly by name rather than substituting silent zero parameters.

## layout & style

- keep repository root minimal (`LICENSE`, `README.md`, `pyproject.toml`, `requirements.txt`, `sel/`, `src/`, `viewer/`, `docs/`, `examples/`, `tests/`, `owl/`), matching `ospice` and `owavefront`.
- maintain the restrained monochrome `o`-series bench-instrument aesthetic (`#0a0a0a` ground, high-contrast structural typography, phosphor trace plots, and full keyboard/aria dom accessibility on the 2d chemical graph).
- license all original code, `.sel` potentials, and documentation under mit (`LICENSE`).
