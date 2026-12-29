# structure-to-conformer

interactive loop from entering or editing a chemical structure to inspecting its relaxed 3d conformer ensemble and live atomic forces.

## flow

1. user selects a benchmark molecule preset, opens a `#mol=` share link, pastes a `SMILES` / `SDF` record (and optional pocket `PDB`), or edits a functional group.
2. structure codec parses the molecular graph, validates valences and stereocenters, assigns force-field atom types and partial charges, renders the accessible 2d dom diagram, and embeds an initial 3d geometry.
3. background worker evaluates initial potential energy breakdown and exact symbolic cartesian forces, rendering force vectors and high-strain bond/torsion highlights immediately.
4. pressing `RELAX` or `ENSEMBLE` dispatches single-conformer l-bfgs minimization on cpu or 1,024-to-4,096 parallel torsional conformer relaxations on webgpu.
5. top conformers and energy outliers are certified in float64, deduplicated by symmetry-aware heavy-atom rmsd, and sorted by boltzmann population at `298.15 K`.
6. user hovers, clicks, or tabs across atoms, bonds, or rotatable dihedrals (or drags an atom interactively in 3d) to inspect bond lengths, dihedral angles, per-atom strain, pocket contacts, and torsion-scan barriers on the trace scope.

## failure modes

- invalid `SMILES`, broken valence, or unparameterized element: codec refuses the structure by naming the exact atom index, element, and valence rule violated while keeping the previous valid molecule on screen.
- severe initial 3d steric overlap (`r_ij < 0.2 A`): minimizer activates soft-core distance clamping and step-size capping during the first 20 steps before switching to exact `1/r^12` potentials so forces never overflow to `NaN`.
- webgpu unavailable in browser: workbench falls back seamlessly to multi-conformer float64 cpu worker execution and reports cpu compute mode in the status bar.
