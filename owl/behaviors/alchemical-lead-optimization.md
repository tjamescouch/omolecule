# alchemical-lead-optimization

end-to-end medicinal-chemistry workflow from an experimental receptor crystal structure and hit molecule to a Pareto-ranked, cycle-certified congeneric lead series with physical ADMET and forward synthesis routes.

## flow

1. user loads an experimental target structure (`PDB`/`mmCIF`, plus optional anti-target counter-screen structure) and a starting hit molecule (`SMILES` or co-crystal ligand) into [molecular-workbench](../components/molecular-workbench.md) [partial: cropped `PDB` pocket + `SMILES`/`SDF` hit loading and `4,096`-pose WebGPU docking work today; full `mmCIF` protonation/water prep and automated alchemical series execution in steps 2–6 are not yet built].
2. [pocket-scoring](../components/pocket-scoring.md) protonates catalytic residues at target `pH`, resolves hydrogen-bond networks, retains structural waters, maps high-energy replaceable active-site hydration sites (`IFST`/`GCMC`), and builds `0.25 A` receptor grids alongside flexible induced-fit side chains.
3. user pins a core scaffold or selects a growth vector in the 2d/3d view, and [generative-design-and-admet](../components/generative-design-and-admet.md) enumerates or `@`-optimizes reaction-template-valid analogs designed to displace unstable active-site waters, satisfy unoccupied H-bond/π-stacking subpockets, and clash with designated anti-target residues.
4. [pocket-scoring](../components/pocket-scoring.md) constructs a closed-cycle perturbation graph (`A -> B -> C -> A`) across top candidates and dispatches batched replica-exchange alchemical `λ`-dynamics or `4,096`-path Crooks/Jarzynski bidirectional work sweeps on WebGPU via [relaxation-and-dynamics](../components/relaxation-and-dynamics.md).
5. Multistate Bennett Acceptance Ratio (`MBAR`) integrates complex and solvent legs into relative binding free energies `ΔΔG_bind ± σ` and enforces closed-cycle hysteresis bounds (`|∮ ΔΔG| < 0.4 kcal/mol`), while [quantum-and-spectroscopy](../components/quantum-and-spectroscopy.md) evaluates `GFN2-xTB` electronic reorganization, Fukui `CYP450` metabolic soft spots, and micro-`pKa` shifts.
6. [molecular-workbench](../components/molecular-workbench.md) renders the Pareto lead table, side-by-side 3d `ESP`/water-displacement overlays, per-residue `ΔΔG` attribution, chameleonic `3D-PSA` permeability shifts, and forward synthesis steps, exporting a reproducible `#mol=` bundle or multi-record `SDF`/`PDB` report.

## failure modes

- broken thermodynamic cycle closure (`|∮ ΔΔG| >= 0.5 kcal/mol`) due to slow protein side-chain flip or ring-pucker barrier: perturbation edge is flagged visibly as unconverged rather than hidden by least-squares smoothing, and suggests intermediate bridging `λ` windows or explicit rotamer rest sampling.
- ligand substituent gains apparent intermolecular affinity only by paying excessive internal torsional/steric strain (`E_strain > 3.0 kcal/mol`) or desolvation penalty: strain and desolvation columns surface the penalty explicitly so strained decoys never masquerade as true potency gains.
- proposed edit violates valence rules, introduces a reactive/PAINS structural alert, or lacks a valid template reaction path: [generative-design-and-admet](../components/generative-design-and-admet.md) rejects the candidate with a named diagnostic before spending GPU free-energy cycles.
