# generative-design-and-admet

physics-grounded `@` inverse molecular design, multi-target selectivity optimizer, physical ADMET/pharmacokinetic profiler, and template-verified retrosynthetic planner operating strictly within benign therapeutic chemistry.

## state

- active lead scaffold, user-pinned R-group / bioisostere attachment vectors, and target vs. anti-target receptor pocket ensembles (`ΔG_target`, `ΔG_off_target`)
- curated library of medicinal-chemistry bioisostere replacements, ring morphs, and robust click/amide/Suzuki/Buchwald-Hartwig/reductive-amination reaction templates over commercially purchasable building-block fragments
- multiparameter Pareto frontier over binding affinity, target selectivity (`ΔΔG_selectivity`), internal conformational pre-organization (`-T ΔS_conf`), aqueous solubility, membrane permeability, metabolic stability, and synthetic accessibility

## capabilities

- optimize R-groups, linkers, and bioisosteres directly inside a 3d binding pocket via Selection Calculus (`@`) discrete-continuous relaxation—jointly minimizing target binding energy + internal conformational strain while maximizing repulsion/mismatch against designated off-target anti-pockets (e.g., selective `COX-2` over `COX-1`, kinase isoform selectivity, or `hERG` / `CYP3A4` liability avoidance) [not-implemented: manual R-group editing and forward pocket scoring are possible via `SMILES`/`SDF`; automated `@` bioisostere/scaffold optimization and anti-target selectivity design are not yet built]
- enforce 100% chemical validity and forward synthetic feasibility by restricting every generative mutation step to verified bi-molecular or uni-molecular medicinal-chemistry reaction templates over benign building blocks, outputting an explicit multi-step retrosynthetic / forward synthesis DAG alongside every proposed analog [not-implemented: reaction-template-constrained synthesis DAG generation is not yet built]
- compute first-principles physical ADMET & physchem profiles from the molecule's 3d Boltzmann conformer ensemble rather than black-box 2d fingerprints alone:
  - **Chameleonic 3d polar surface area (`3D-PSA`) & radius of gyration** across aqueous (`ε = 78.4`) vs. membrane-interior (`ε = 4.0`) Generalized-Born ensembles (capturing intramolecular H-bond shielding in macrocycles and beyond-Rule-of-5 oral drugs) [not-implemented: aqueous vs. vacuum GB conformer ensembles work today; dielectric-transfer `ΔG_water->membrane` permeability and chameleonic `3D-PSA` profiling are not yet built]
  - **Thermodynamic crystal-lattice vs. hydration solubility estimate**, ionization state distribution at `pH 1.5 / 6.5 / 7.4`, blood-brain-barrier (`CNS MPO`) multiparameter score, and PAINS / reactive-alert structural filters [not-implemented: structural alert filtering and 3d ensemble ADMET/pKa profiling are not yet built]
- highlight per-atom synthetic disconnection bonds and metabolic oxidation soft spots (`CYP450` H-atom abstraction barrier estimates from tight-binding Fukui radical susceptibility) directly on the synchronized 2d/3d workbench [not-implemented: depends on [quantum-and-spectroscopy](quantum-and-spectroscopy.md) Fukui reactivity and reaction-template engine]

## interfaces

exposes:
- constrained bioisostere & R-group `@` lead-optimization engine returning Pareto-ranked candidate structures, 3d docked poses, selectivity margins, physical ADMET scorecards, and step-by-step forward reaction trees

depends on:
- [pocket-scoring](pocket-scoring.md) for target and anti-target binding evaluation
- [relaxation-and-dynamics](relaxation-and-dynamics.md) for aqueous vs. low-dielectric conformer ensemble Boltzmann weights
- [quantum-and-spectroscopy](quantum-and-spectroscopy.md) for Fukui metabolic reactivity and micro-`pKa` energetics
- [structure-codec](structure-codec.md) for valence validation, stereocenter preservation, and SMARTS reaction transforms

## invariants

- every generated candidate passes valence, aromaticity, 3d steric-clash, PAINS/reactive-warhead filtering, and therapeutic safety screening before being surfaced or scored
- zero ungrounded hallucinated molecules: every proposed analog carries a valid forward reaction-template derivation from known starting fragments and separates target affinity from internal ligand strain
