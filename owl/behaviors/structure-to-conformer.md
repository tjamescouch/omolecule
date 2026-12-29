# structure-to-conformer

interactive loop from entering or editing a chemical structure to inspecting its relaxed 3d conformer ensemble and live atomic forces.

## flow

1. user selects a benchmark molecule preset, opens a `#mol=` share link, pastes a `SMILES` or `SDF` record (with optional pocket `PDB`), or edits a functional group.
2. [structure-codec](../components/structure-codec.md) parses the molecular graph, validates valences and stereocenters, assigns force-field atom types and partial charges, updates the accessible 2d chemical diagram, and embeds an initial 3d geometry.
3. background worker evaluates the initial potential energy breakdown and exact symbolic cartesian forces via [potential-energy](../components/potential-energy.md), rendering force vectors and high-strain bond or torsion highlights immediately.
4. starting single-conformer relaxation or parallel ensemble search dispatches `L-BFGS` minimization on cpu or up to `4,096` concurrent torsional conformer or pocket-pose relaxations on webgpu via [relaxation-and-dynamics](../components/relaxation-and-dynamics.md) and [pocket-scoring](../components/pocket-scoring.md).
5. top conformers and energy outliers are certified in float64, deduplicated by symmetry-aware heavy-atom `RMSD < 0.25 A`, and ranked by Boltzmann population at `298.15 K`.
6. user hovers, clicks, or tabs across atoms, bonds, or rotatable dihedrals—or drags an atom interactively in 3d—in [molecular-workbench](../components/molecular-workbench.md) to inspect bond lengths, dihedral angles, per-atom strain, pocket contacts, and torsion barriers on the trace scope.

## failure modes

- invalid `SMILES`, broken valence, or unparameterized element: codec refuses the input by naming the exact atom index, element, and rule violated while keeping the previous valid molecule on screen.
- severe initial 3d steric overlap (`r_ij < 0.2 A`): minimizer activates soft-core distance clamping and step-size capping during the first 20 steps before switching to exact repulsive potentials so forces never overflow to `NaN`.
- webgpu unavailable in browser: workbench falls back automatically to multi-conformer float64 cpu worker execution and reports cpu compute mode in the status bar.
