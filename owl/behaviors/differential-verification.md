# differential-verification

continuous oracle verification holding both the python reference engine and the browser javascript and webgpu engines against finite differences, conservation laws, `rdkit`, and `openmm`.

## flow

1. symbolic gradient checks perturb random 3d molecular geometries across all covalent, torsional, electrostatic, van der waals, Generalized-Born solvation, and trilinear pocket-grid terms and compare symbolic forces against central finite differences (`< 1e-7 kcal/(mol*A)` in float64).
2. symmetry and conservation checks verify translation and rotation energy invariance, zero net force and torque, atom-permutation invariance, and `10,000`-step microcanonical (`NVE`) Yoshida symplectic energy conservation (`< 1e-4` relative drift at `dt = 0.5 fs` in both python and javascript).
3. seeded `250`-molecule differential corpus spanning aromatic rings, macrocycles, chiral centers, charged groups, halogens, sulfonamides, and flexible chains runs single-point energies, analytical forces, and `L-BFGS` minimizations across `rdkit` (`MMFF94` and `UFF`), the python reference engine, and the browser engine.
4. standalone atom-typing parity over the same `250`-molecule corpus is checked on typing alone, with no energy evaluated: from a raw chemical graph carrying only elements, formal charges and bond orders, `MMFF94` numeric atom types and symmetrized-SSSR ring membership must equal `rdkit`'s exactly and `MMFF94` formal charges must agree within `1e-12` e, in the python reference engine and the browser engine, both through their own `SDF` parsers and through the typer called directly.
5. single-point total and per-term (`bond`, `angle`, `torsion`, `improper`, `vdw`, `electrostatic`) energies on identical typed coordinates agree with `rdkit` within `1e-5 kcal/mol` in float64, and minimized heavy-atom conformer geometries from identical starts agree within `0.02 A` `RMSD`.
6. headless browser tests under software vulkan verify zero WebGPU validation warnings, confirm the shader pipeline uses `6` storage buffers (`<= 8` universal limit), and check pocket pose relaxation, internal strain accounting, and float32-vs-float64 ensemble parity.

## failure modes

- force-field atom-typing discrepancy against `rdkit`: test suite separates atom-typing parity from energy-kernel parity on identical typed parameters so typing mismatches never mask force-equation bugs.
- aromaticity model disagreement: `MMFF94` aromaticity is re-perceived from the Kekule structure on every run and never read from an input aromatic flag, so a parser whose own aromaticity perception is incomplete cannot change a perceived `MMFF94` atom type.
- oracle-free parameter drift: where a typing scheme has no third-party oracle, as `UFF` has none, the two engines are compared against each other over the same corpus on atom types and on the derived parameters themselves, not on types alone; a shared rule transcribed differently in the two engines yields identical types and divergent rest lengths, and is caught only by comparing the parameters.
- multiple local conformer minima on flexible chains: geometry minimization checks compare single-start `L-BFGS` convergence from identical initial 3d coordinates separately from global Boltzmann minimum energy (`< 0.1 kcal/mol`) across torsional ensembles.
