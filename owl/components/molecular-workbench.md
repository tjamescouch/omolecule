# molecular-workbench

zero-backend browser instrument pairing an interactive 3d ball-and-stick / surface viewport, an accessible 2d chemical structure diagram, and a monochrome bench-instrument energy and torsion trace display.

## state

- canonical molecular input (`SMILES` or `SDF` text, plus optional cropped pocket `PDB`) as sole source of truth
- active conformer or pose index, hovered/probed atom, bond, angle, or dihedral selection, and live camera / measurement cursor state
- streaming minimization, torsion-scan, boltzmann-ensemble, and thermal-dynamics telemetry traces

## capabilities

- render crisp 3d ball-and-stick, licorice, van der waals sphere, pocket surface, force-vector arrows, and noncovalent contact dashes (hydrogen bonds, steric clashes, salt bridges) on a dark monochrome bench canvas
- render a synchronized 2d skeletal chemical diagram where every atom (`[data-atom]`), bond (`[data-bond]`), ring (`[data-ring]`), and rotatable torsion (`[data-torsion]`) is a keyboard-focusable dom element with full aria roles, labels, and polite live status announcements
- point-to-probe directly on either the 2d chemical diagram or 3d structure: hovering or tabbing over an atom, bond, or dihedral highlights both views simultaneously, opens a telemetry popover (`element`, `type`, `partial charge q`, `bond length A`, `dihedral deg`, `strain kcal/mol`, `||F||`), and isolates that coordinate's trace on the energy/torsion scope
- drag an atom in 3d (interactive steered mechanics) or scrub a rotatable dihedral wheel while background workers relax the remaining coordinates in real time
- plot calibrated convergence curves (`E` and `max ||F||` vs step), 1d/2d ramachandran-style torsion energy landscapes, and 4,096-conformer gpu boltzmann histograms [partial: convergence curves, 1d 0..360 deg torsion energy profiles, thermal dynamics traces, and 4,096-conformer boltzmann histograms implemented; 2d ramachandran contour heatmap deferred]

## interfaces

exposes:
- static browser application served from `viewer/index.html` with off-thread web-worker and webgpu execution

depends on:
- [structure-codec](structure-codec.md), [potential-energy](potential-energy.md), [relaxation-and-dynamics](relaxation-and-dynamics.md), and [pocket-scoring](pocket-scoring.md)

## invariants

- hovering, clicking, or tabbing any atom or bond in the 2d accessible dom diagram and the 3d viewport always addresses the exact same canonical atom/bond index
- steered atom dragging and ensemble gpu runs execute off the ui thread so viewport rotation and probing stay responsive (`< 16 ms` frame render budget)
