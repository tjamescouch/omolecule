# molecular-workbench

zero-backend browser instrument pairing an interactive 3d molecular viewport, a keyboard-accessible 2d chemical structure diagram, and a monochrome bench-instrument energy and torsion trace scope.

## state

- canonical molecular input (`SMILES` or `SDF` text, plus optional receptor pocket `PDB`) as sole source of truth
- active conformer or pose index, hovered or focused atom, bond, angle, or dihedral selection, and live camera and measurement state
- streaming minimization, torsion-scan, Boltzmann-ensemble, and `NVE`/`NVT` dynamics telemetry traces

## capabilities

- render 3d ball-and-stick, licorice, van der waals sphere, pocket surface, atomic force vectors, and noncovalent contact dashes (hydrogen bonds, steric clashes, salt bridges) on a monochrome bench canvas
- render a synchronized 2d skeletal chemical diagram where every atom, bond, ring, and rotatable torsion is a keyboard-focusable element with complete aria roles, labels, and polite live status announcements
- probe bilaterally across the 2d diagram and 3d structure: hovering or tabbing over an atom, bond, or dihedral highlights both views simultaneously, opens a telemetry card (`element`, `type`, `partial charge`, `bond length A`, `dihedral deg`, `strain kcal/mol`, `||F||`), and isolates that coordinate on the trace scope
- drag an atom in 3d for interactive steered mechanics or scrub a rotatable dihedral wheel while background workers relax remaining coordinates in real time
- plot calibrated convergence curves (`E` and `max ||F||` vs step), `0..360 deg` torsion energy profiles, `NVE`/`NVT` thermal energy traces, and `4,096`-conformer Boltzmann histograms [partial: convergence curves, 1d torsion energy profiles, dynamics traces, and 4,096-conformer Boltzmann histograms are implemented; 2d Ramachandran contour heatmaps are deferred]

## interfaces

exposes:
- static browser application at `viewer/index.html` with off-thread web-worker and webgpu execution

depends on:
- [structure-codec](structure-codec.md), [potential-energy](potential-energy.md), [relaxation-and-dynamics](relaxation-and-dynamics.md), and [pocket-scoring](pocket-scoring.md)

## invariants

- hovering, clicking, or tabbing any atom or bond in the 2d diagram and the 3d viewport always addresses the exact same canonical atom or bond index
- steered atom dragging, thermal dynamics, and ensemble gpu runs execute off the main thread so viewport rotation and probing stay within a `< 16 ms` frame render budget
