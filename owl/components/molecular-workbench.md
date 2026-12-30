# molecular-workbench

zero-backend browser instrument pairing an interactive 3d raymarched molecular/orbital/pocket viewport, a keyboard-accessible 2d chemical graph and R-group sketcher, a multi-channel spectral & thermodynamic phosphor scope, and a WebXR spatial drug-design deck.

## state

- canonical molecular input (`SMILES`, `SDF`, `PDB`, or `mmCIF`, plus optional target/anti-target pockets and congeneric series table) as sole source of truth
- active conformer, pose, normal-mode, or alchemical `λ` window index; hovered or focused atom, bond, angle, dihedral, residue, water, or spectral peak selection; and live camera/VR state
- streaming minimization, torsion-scan, 2d Ramachandran/metadynamics free-energy landscape, `4,096`-conformer Boltzmann histogram, `NVE`/`NVT`/`NPT` dynamics, alchemical `ΔΔG` perturbation network, and simulated `IR`/`Raman`/`NMR` spectral traces

## capabilities

- render 3d ball-and-stick, licorice, van der Waals sphere, cartoon/ribbon secondary structure, pocket surface, atomic force vectors, and noncovalent contact dashes (hydrogen bonds, steric clashes, salt bridges) on a monochrome bench canvas [partial: ball-and-stick, licorice, van der Waals spheres, pocket surfaces, force vectors, and contact dashes are implemented; spline protein ribbon/cartoon rendering for full `mmCIF` receptors is deferred]
- raymarch real-time translucent 3d volumetric `HOMO`/`LUMO` phase lobes, `0.001 e/bohr^3` molecular electrostatic potential (`ESP`) surfaces, Fukui reactivity clouds, cryo-EM / `2mFo-DFc` electron-density meshes, and `IFST` active-site hydration thermodynamics spheres on WebGPU/WebGL2 [not-implemented: geometric pocket/atom rendering is implemented; GPU volumetric orbital, `ESP`, and electron-density isosurface raymarching is not yet built]
- render a synchronized 2d skeletal chemical diagram and interactive medicinal-chemistry R-group editor where every atom, bond, ring, and rotatable torsion is a keyboard-focusable element with complete aria roles, labels, and polite live status announcements [partial: synchronized ARIA 2d chemical diagram is implemented; point-and-click 2d ring/atom/R-group drawing canvas mutating the live 3d simulation in place is deferred]
- probe bilaterally across the 2d diagram, 3d structure, sequence strip, and spectral scope: hovering or tabbing over an atom, bond, dihedral, or `IR`/`NMR` peak highlights all views simultaneously, opens a telemetry card (`element`, `type`, `partial charge`, `bond length A`, `dihedral deg`, `strain kcal/mol`, `||F||`), and animates the corresponding vibrational eigenmode or torsion coordinate
- drag an atom in 3d for interactive desktop steered mechanics—or step into **WebXR stereoscopic `immersive-vr` hand-tracking mode** to reach into a room-scale active site with both hands, physically twist torsions, feel steric/electrostatic resistance through visual force-field halos and controller haptics, and dock a ligand into `ARG120`/`SER530` by hand while background WebGPU workers relax surrounding side chains at `60 FPS` [partial: desktop 3d steered atom dragging and dihedral wheel scrubbing are implemented; WebXR stereoscopic hand-tracked molecular manipulation is not yet built]
- plot calibrated convergence curves (`E` and `max ||F||` vs step), `0..360 deg` torsion energy profiles, 2d Ramachandran / `OPES` free-energy contour heatmaps, `NVE`/`NVT` thermal energy traces, `4,096`-conformer Boltzmann histograms, congeneric `FEP` perturbation graphs with cycle-closure badges, and interactive `IR`/`Raman`/`1H`/`13C` `NMR` spectra [partial: convergence curves, 1d torsion profiles, dynamics traces, and 4,096-conformer Boltzmann histograms are implemented; 2d free-energy contour maps, `FEP` network graphs, and `IR`/`NMR` spectral scopes are not yet built]

## interfaces

exposes:
- static browser application at `viewer/index.html` with off-thread web-worker and webgpu execution, reproducible `#mol=` share URLs, and client-side figure/trajectory/report export

depends on:
- [structure-codec](structure-codec.md), [potential-energy](potential-energy.md), [quantum-and-spectroscopy](quantum-and-spectroscopy.md), [relaxation-and-dynamics](relaxation-and-dynamics.md), [pocket-scoring](pocket-scoring.md), and [generative-design-and-admet](generative-design-and-admet.md)

## invariants

- hovering, clicking, or tabbing any atom or bond in the 2d diagram and the 3d viewport always addresses the exact same canonical atom or bond index
- steered atom dragging, thermal dynamics, electronic SCF, and ensemble gpu runs execute off the main thread so viewport rotation and probing stay within a `< 16 ms` frame render budget
