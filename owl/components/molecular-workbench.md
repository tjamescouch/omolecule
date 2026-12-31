# molecular-workbench

zero-backend browser instrument pairing an interactive 3d molecular and receptor-pocket viewport, a keyboard-accessible 2d chemical diagram, and a multi-mode energy, torsion, ensemble, and dynamics phosphor scope.

## state

- canonical structure input (`SMILES`, `SDF`, `XYZ`, or topology `JSON`, plus optional cropped `PDB` pocket and flexible residue selection) and `#mol=` URL hash state
- active conformer or docked pose index, hovered or selected atom/bond/ring/torsion index, 3d camera and steered-drag anchor state, and active simulation mode (`relax`, `ensemble`, `torsion scan`, `NVE`/`NVT` dynamics, or `pocket docking`)
- live telemetry streams: per-term energies, `max ||F||`, `1d` torsion barrier profiles, `4,096`-trial Boltzmann conformer histograms, `NVE`/`NVT` energy and temperature traces, and per-residue pocket contact attributions

## capabilities

- render 3d ball-and-stick, licorice, van der Waals sphere, receptor pocket surface, atomic force vectors, and noncovalent contact dashes (hydrogen bonds, steric clashes, electrostatic contacts) on a monochrome bench canvas [partial: all ligand, force, contact, and cropped-pocket representations are implemented; full-protein spline ribbon/cartoon rendering for multi-chain `mmCIF` receptors is deferred]
- raymarch volumetric `HOMO`/`LUMO`, `ESP`, and cryo-EM electron-density isosurfaces on WebGPU/WebGL2 [not-implemented: geometric atom and pocket rendering is active today; volumetric orbital and density raymarching is not yet built]
- render a synchronized 2d skeletal chemical diagram (`viewer/diagram2d.mjs`) where every `[data-atom]`, `[data-bond]`, `[data-ring]`, and `[data-torsion]` node is keyboard-focusable (`role="button"`, `tabindex="0"`, `aria-label`, `aria-pressed`) with an `aria-live="polite"` status region [partial: accessible synchronized 2d diagram is implemented; interactive 2d bond/ring drawing sketcher is deferred]
- probe bilaterally across the 2d diagram and 3d viewport so hovering, clicking, or tabbing any atom, bond, or rotatable dihedral highlights both views simultaneously and displays live geometric and energetic telemetry (`element`, `UFF`/`MMFF94` type, `charge`, `bond length Å`, `dihedral deg`, `strain kcal/mol`, `||F||`)
- drag any atom interactively in 3d via symbolic harmonic steering tethers (`bond_eg`) or scrub rotatable dihedrals while off-thread workers relax the structure [partial: desktop 3d steered atom dragging and dihedral scrubbing are implemented; WebXR stereoscopic hand-tracking mode is not yet built]
- plot calibrated `L-BFGS` convergence curves, `0..360 deg` torsion barrier profiles, `NVE`/`NVT` dynamics traces, and `4,096`-conformer Boltzmann histograms on the phosphor scope [partial: convergence, 1d torsion, dynamics, and Boltzmann ensemble scopes are implemented in the UI; interactive `IR` spectrum and `FEP` cycle-graph UI tabs are not yet wired into `viewer/index.html`]

## interfaces

exposes:
- static browser application at `viewer/index.html` backed by `viewer/worker.mjs`, `viewer/molecule.mjs`, `viewer/gpu_ensemble.mjs`, `viewer/codec.mjs`, `viewer/diagram2d.mjs`, `viewer/viewport3d.mjs`, and `10` therapeutic/biophysical presets (`viewer/presets.mjs`)

depends on:
- [structure-codec](structure-codec.md), [potential-energy](potential-energy.md), [quantum-and-spectroscopy](quantum-and-spectroscopy.md), [relaxation-and-dynamics](relaxation-and-dynamics.md), and [pocket-scoring](pocket-scoring.md)

## invariants

- focusing, hovering, or clicking any `[data-atom]` or `[data-bond]` element in the 2d ARIA DOM tree addresses the exact same `0`-based canonical atom or bond index as the 3d viewport and topology arrays across all presets
- minimization, dynamics stepping, torsion scans, and `4,096`-trial WebGPU/CPU conformer searches run inside `viewer/worker.mjs` off the main UI thread
- `viewer/index.html` loads zero external CDN scripts or stylesheets at runtime
