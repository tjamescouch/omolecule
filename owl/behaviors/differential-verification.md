# differential-verification

continuous oracle verification holding both the python reference engine and the browser javascript / webgpu engine against finite differences, conservation laws, `rdkit`, and `openmm`.

## flow

1. symbolic gradient referee perturbs random 3d molecular geometries across all covalent, torsional, electrostatic, lennard-jones, solvation, and pocket-grid terms and checks symbolic forces against central finite differences (`< 1e-7 kcal/(mol*A)` in float64).
2. symmetry and conservation referee verifies translation/rotation energy invariance, zero net force and torque, atom-permutation invariance, and `10,000`-step microcanonical (`NVE`) velocity-verlet total energy conservation.
3. seeded differential molecule corpus (`>= 250` diverse drug-like organic molecules from public benchmarks spanning rings, macrocycles, chiral centers, charged groups, halogens, sulfonamides, and rotatable chains) runs single-point energies, analytical forces, and l-bfgs minimizations in `rdkit` (`MMFF94` / `UFF`), `src/omolecule.py`, and `viewer/molecule.mjs`.
4. single-point total and per-term (`bond`, `angle`, `torsion`, `oop`, `vdw`, `ele`) energies on identical typed coordinates must match `rdkit` / `openmm` within `1e-5 kcal/mol` in float64, and minimized heavy-atom conformer geometries from identical starts must match within `0.02 A` rmsd.
5. public protein-ligand benchmark corpus (curated benign therapeutic targets such as kinase, protease, and cyclooxygenase co-crystal complexes from the pdb) checks pocket pose relaxation, internal strain accounting, and float32-vs-float64 webgpu ensemble agreement on software vulkan in ci.

## failure modes

- force-field atom-typing discrepancy on ambiguous aromatic or tautomer rings against `rdkit`: test harness isolates atom-typing parity (`type_table` diff) separately from energy-kernel parity (`same-params, same-coords` diff) so typing bugs never masquerade as force-equation bugs.
- multiple local conformer minima on flexible chains: geometry minimization oracle compares identical initial 3d coordinates first, and compares global boltzmann minimum energy (`< 0.1 kcal/mol`) across torsional ensembles separately.
