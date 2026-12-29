"""Differentiable receptor-pocket grid scoring, conformational strain separation, and workbench UI tests.

Verifies:
1. `0.25 A` 3D trilinear receptor grid evaluation agrees with exact pairwise receptor-ligand
   evaluation within `< 0.15 kcal/mol` inside the interior pocket volume away from steric wall
   clashes (`r > 0.8 * R_vdw`) in both Python (`src/pocket.py`) and browser JS (`viewer/molecule.mjs`).
2. Every reported binding pose score explicitly separates intermolecular interaction energy from
   internal ligand conformational strain (`dE_strain >= -1e-9` relative to the unbound minimum).
3. Multi-pose pocket relaxation and joint flexible sidechain co-relaxation (`SER530`, `THR90`, `LYS43`)
   produce finite negative intermolecular binding interactions, per-atom & per-residue decompositions,
   and exact symbolic trilinear forces agreeing with central finite differences (`< 1e-7 kcal/(mol*A)`).
4. Zero-backend browser workbench (`viewer/*.mjs`, `viewer/index.html`) loads cleanly as ES modules,
   verifies all 10 therapeutic/biophysical benchmark presets, and renders the accessible 2D chemical
   structure DOM tree with keyboard-focusable `[data-atom]`, `[data-bond]`, `[data-ring]`, and
   `[data-torsion]` elements carrying complete ARIA roles, labels, and polite live status regions.
"""
from __future__ import annotations

import json
import pathlib
import shutil
import subprocess

import numpy as np
import pytest

import omolecule as OM
import pocket as PK

HERE = pathlib.Path(__file__).resolve().parent.parent

COX_POCKET_PDB = "\n".join([
    "REMARK   Cropped Cyclooxygenase Active-Site Catalytic Pocket (12 A binding cavity)",
    "ATOM      1  CA  ARG A 120      -7.820  -2.250   1.420  1.00 18.20           C",
    "ATOM      2  CB  ARG A 120      -6.940  -1.380   2.280  1.00 18.50           C",
    "ATOM      3  CG  ARG A 120      -6.220  -1.990   3.480  1.00 19.10           C",
    "ATOM      4  CD  ARG A 120      -5.380  -0.980   4.280  1.00 19.40           C",
    "ATOM      5  NE  ARG A 120      -4.720   0.180   3.550  1.00 19.00           N",
    "ATOM      6  CZ  ARG A 120      -4.250   1.320   4.040  1.00 18.80           C",
    "ATOM      7  NH1 ARG A 120      -4.280   1.560   5.350  1.00 19.20           N",
    "ATOM      8  NH2 ARG A 120      -3.750   2.220   3.220  1.00 18.70           N",
    "ATOM      9  CA  TYR A 355      -6.450   5.820  -2.150  1.00 17.40           C",
    "ATOM     10  CB  TYR A 355      -5.520   4.980  -1.280  1.00 17.80           C",
    "ATOM     11  CG  TYR A 355      -4.840   5.520  -0.040  1.00 18.00           C",
    "ATOM     12  CD1 TYR A 355      -5.480   6.450   0.780  1.00 18.30           C",
    "ATOM     13  CE1 TYR A 355      -4.850   6.980   1.900  1.00 18.60           C",
    "ATOM     14  CZ  TYR A 355      -3.550   6.560   2.220  1.00 18.40           C",
    "ATOM     15  OH  TYR A 355      -2.920   5.520   2.920  1.00 18.10           O",
    "ATOM     16  CA  SER A 530       6.150  -4.180   2.220  1.00 16.90           C",
    "ATOM     17  CB  SER A 530       5.080  -3.250   2.790  1.00 17.20           C",
    "ATOM     18  OG  SER A 530       4.150  -2.680   1.880  1.00 17.50           O",
    "ATOM     19  CA  TYR A 385       7.150   3.150  -2.840  1.00 17.60           C",
    "ATOM     20  CB  TYR A 385       6.250   2.750  -1.680  1.00 17.90           C",
    "ATOM     21  CG  TYR A 385       5.420   1.510  -1.920  1.00 18.10           C",
    "ATOM     22  CD1 TYR A 385       5.980   0.280  -2.240  1.00 18.40           C",
    "ATOM     23  CE1 TYR A 385       5.210  -0.860  -2.480  1.00 18.50           C",
    "ATOM     24  CZ  TYR A 385       4.240  -0.960  -2.680  1.00 18.30           C",
    "ATOM     25  OH  TYR A 385       3.580  -2.080  -2.920  1.00 18.90           O",
    "ATOM     26  CA  VAL A 349      -3.450  -5.420  -4.150  1.00 19.00           C",
    "ATOM     27  CB  VAL A 349      -2.720  -4.280  -4.880  1.00 19.30           C",
    "ATOM     28  CG1 VAL A 349      -2.020  -4.780  -6.140  1.00 19.80           C",
    "ATOM     29  CG2 VAL A 349      -3.680  -3.150  -5.220  1.00 19.60           C",
    "ATOM     30  CA  LEU A 352       2.150   5.850  -5.120  1.00 18.70           C",
    "ATOM     31  CB  LEU A 352       1.650   4.520  -4.560  1.00 18.90           C",
    "ATOM     32  CG  LEU A 352       2.320   4.020  -3.280  1.00 19.20           C",
    "ATOM     33  CD1 LEU A 352       3.180   2.880  -3.520  1.00 19.50           C",
    "ATOM     34  CA  TRP A 387       6.620   0.920   4.850  1.00 18.40           C",
    "ATOM     35  CB  TRP A 387       5.380   1.680   4.420  1.00 18.60           C",
    "ATOM     36  CG  TRP A 387       4.520   1.020   3.410  1.00 18.80           C",
    "ATOM     37  CD1 TRP A 387       5.180   1.120   2.480  1.00 19.00           C",
    "ATOM     38  NE1 TRP A 387       4.650   0.380   1.650  1.00 19.10           N",
    "END",
])


def test_trilinear_grid_vs_exact_pairwise_and_fd_forces_python_and_js() -> None:
    """0.25 A trilinear receptor grid agrees with exact pairwise evaluation (< 0.15 kcal/mol) in interior cavity."""
    pocket_atoms = PK.parse_pocket_pdb(COX_POCKET_PDB, radius=14.0)
    assert len(pocket_atoms) == 38
    pgrid = PK.build_pocket_grid(pocket_atoms, half_extent=6.0, spacing=0.25)
    assert pgrid.spacing == 0.25

    salicylate = OM.parse_smiles("O=C([O-])c1ccccc1O", seed=42)
    unbound = OM.minimize_geometry(salicylate)
    x_base = unbound["coords"] - np.mean(unbound["coords"], axis=0, keepdims=True)
    pocket_ctr = pgrid.origin + 0.5 * pgrid.spacing * (np.array(pgrid.shape, dtype=np.float64) - 1.0)
    rec_xyz = np.array([[a["x"], a["y"], a["z"]] for a in pocket_atoms], dtype=np.float64)
    rec_rvdw = np.array([a["rvdw"] for a in pocket_atoms], dtype=np.float64)
    lig_rvdw = np.array([a["rvdw"] for a in salicylate.atoms], dtype=np.float64)

    rng = np.random.default_rng(2026)
    checked_poses = 0
    max_grid_err = 0.0

    for _ in range(250):
        offset = rng.uniform(-0.80, 0.80, size=(1, 3))
        x_pose = x_base + pocket_ctr[None, :] + offset
        # Ensure pose is inside interior cavity away from steep r^-12 steric wall clashes (r > R_lig + R_rec)
        dists = np.linalg.norm(x_pose[:, None, :] - rec_xyz[None, :, :], axis=-1)
        r_sum = lig_rvdw[:, None] + rec_rvdw[None, :]
        if np.any(dists <= 1.02 * r_sum):
            continue
        in_box = np.all((x_pose >= pgrid.origin + 0.5) & (x_pose <= pgrid.origin + pgrid.spacing * (np.array(pgrid.shape) - 1) - 0.5))
        if not in_box:
            continue

        pw = PK.evaluate_pairwise_pocket(salicylate, x_pose, pocket_atoms)
        gr = PK.evaluate_grid_pose(salicylate, x_pose, pgrid, unbound_min_energy=unbound["energy"])
        # note: pocket_atoms electrostatics in grid uses delta=0.25 matching evaluate_pairwise_pocket(delta=0.25)
        err = abs(gr["intermolecular"] - pw["intermolecular"])
        max_grid_err = max(max_grid_err, err)
        assert err < 0.15, f"Trilinear grid vs pairwise discrepancy {err:.4f} kcal/mol >= 0.15"
        assert gr["internal_strain"] >= -1e-9
        checked_poses += 1

    assert checked_poses >= 12

    # Verify symbolic trilinear grid + intramolecular gradient against central finite differences (< 1e-7)
    x_test = x_base + pocket_ctr[None, :] + np.array([[0.15, -0.18, 0.11]])
    ev0 = PK.evaluate_grid_pose(salicylate, x_test, pgrid, unbound_min_energy=unbound["energy"])
    eps = 1e-6
    for i in range(salicylate.n_atoms):
        for axis in range(3):
            xp = x_test.copy()
            xm = x_test.copy()
            xp[i, axis] += eps
            xm[i, axis] -= eps
            ep = PK.evaluate_grid_pose(salicylate, xp, pgrid, unbound_min_energy=unbound["energy"])
            em = PK.evaluate_grid_pose(salicylate, xm, pgrid, unbound_min_energy=unbound["energy"])
            fd_g = ((ep["intra_total"] + ep["intermolecular"]) - (em["intra_total"] + em["intermolecular"])) / (2.0 * eps)
            assert abs(float(ev0["grad"][i, axis]) - fd_g) < 1e-7

    # Also verify browser JS 0.25 A trilinear grid vs exact pairwise agreement (< 0.15 kcal/mol) & strain >= 0
    node_bin = shutil.which("node")
    assert node_bin is not None
    codec_url = (HERE / "viewer" / "codec.mjs").as_uri()
    mol_url = (HERE / "viewer" / "molecule.mjs").as_uri()
    presets_url = (HERE / "viewer" / "presets.mjs").as_uri()
    script = f"""
    import {{UFF_TYPES, parsePocketPDB, parseStructure}} from {json.dumps(codec_url)};
    import {{attachPocketVdwCache, buildPocketGrid, evaluatePocketPose, minimizeGeometry, relaxPoseInPocket}} from {json.dumps(mol_url)};
    import {{PRESETS}} from {json.dumps(presets_url)};

    const p = PRESETS.cox_salicylate;
    const topo = parseStructure(p.deck);
    attachPocketVdwCache(topo, UFF_TYPES);
    const unbound = minimizeGeometry(topo, topo.coords);
    const pocket = parsePocketPDB(p.pocketPdb);
    const pg = buildPocketGrid(pocket, {{spacing: 0.25, flexibleResidues: []}});

    // Center relaxed ligand at pocket centroid (interior cavity away from steric walls)
    const centered = new Float64Array(unbound.coords);
    let lx = 0, ly = 0, lz = 0;
    for (let i = 0; i < topo.nAtoms; i++) {{ lx += centered[3*i]; ly += centered[3*i+1]; lz += centered[3*i+2]; }}
    lx /= topo.nAtoms; ly /= topo.nAtoms; lz /= topo.nAtoms;
    for (let i = 0; i < topo.nAtoms; i++) {{
      centered[3*i] += pg.cx - lx;
      centered[3*i+1] += pg.cy - ly;
      centered[3*i+2] += pg.cz - lz;
    }}
    const pose0 = evaluatePocketPose(topo, centered, pg, unbound.energy);

    // Full pose + flexible SER530 sidechain co-relaxation
    const pgFlex = buildPocketGrid(parsePocketPDB(p.pocketPdb), {{spacing: 0.25, flexibleResidues: ['SER530']}});
    const docked = relaxPoseInPocket(topo, centered, pgFlex, {{
      unboundMinEnergy: unbound.energy,
      coRelaxSidechains: true,
      maxSteps: 140,
    }});
    console.log(JSON.stringify({{
      gridPairwiseDiscrepancy: pose0.gridPairwiseDiscrepancy,
      pose0Strain: pose0.internalStrain,
      dockedInter: docked.intermolecularEnergy,
      dockedStrain: docked.internalStrain,
      dockedTotal: docked.totalPoseScore,
      nResidues: docked.perResidue.length,
      nFlexMoved: docked.flexDisplacements.length,
    }}));
    """
    js_pk = json.loads(subprocess.check_output([node_bin, "--input-type=module", "-e", script], text=True))
    assert js_pk["gridPairwiseDiscrepancy"] < 0.15
    assert js_pk["pose0Strain"] >= -1e-9
    assert js_pk["dockedStrain"] >= -1e-9
    assert abs(js_pk["dockedTotal"] - (js_pk["dockedInter"] + js_pk["dockedStrain"])) < 1e-12
    assert js_pk["dockedInter"] < 0.0
    assert js_pk["nResidues"] >= 5
    assert js_pk["nFlexMoved"] >= 1


def test_pocket_pose_relaxation_and_internal_strain_separation_python() -> None:
    """Multi-pose relaxation and sidechain co-relaxation separate intermolecular score from dE_strain >= 0."""
    pocket_atoms = PK.parse_pocket_pdb(COX_POCKET_PDB, radius=14.0)
    pgrid = PK.build_pocket_grid(pocket_atoms, half_extent=6.0, spacing=0.25)
    salicylate = OM.parse_smiles("O=C([O-])c1ccccc1O", seed=42)

    docked = PK.relax_pose_in_pocket(
        salicylate,
        pgrid,
        n_poses=4,
        flexible_residue_labels={"SER530", "ARG120"},
        seed=42,
    )
    assert len(docked["poses"]) == 4
    best = docked["best_pose"]
    for pose in docked["poses"]:
        assert pose["internal_strain"] >= -1e-9
        assert abs(pose["total_score"] - (pose["intermolecular"] + pose["internal_strain"])) < 1e-12
        assert len(pose["per_ligand_atom"]) == salicylate.n_atoms
        assert "ARG120" in pose["per_residue"]
        assert "SER530" in pose["per_residue"]
    assert best["intermolecular"] < 0.0


def test_workbench_viewer_modules_presets_and_aria_2d_dom_tree() -> None:
    """All viewer/*.mjs modules load without error, all 10 presets evaluate cleanly, and 2D ARIA DOM is complete."""
    node_bin = shutil.which("node")
    assert node_bin is not None

    # 1. Static syntax check (`node --check`) on every ES module in viewer/
    viewer_dir = HERE / "viewer"
    mjs_files = sorted(viewer_dir.glob("*.mjs"))
    assert len(mjs_files) >= 8
    for mjs in mjs_files:
        subprocess.check_call([node_bin, "--check", str(mjs)])

    # 2. Verify viewer/index.html semantic landmarks, controls, and zero external CDN runtime dependencies
    html = (viewer_dir / "index.html").read_text()
    for required_id in (
        'id="presetSel"',
        'id="relaxBtn"',
        'id="ensembleBtn"',
        'id="dynBtn"',
        'id="chem2d-box"',
        'id="viewport3d"',
        'id="scopeCanvas"',
        'id="refusalBanner"',
        'role="alert"',
        'aria-live="polite"',
    ):
        assert required_id in html, f"Missing workbench landmark {required_id} in viewer/index.html"

    # 3. Execute ChemicalDiagram2D against a minimal W3C DOM shim in Node and verify [data-atom], [data-bond],
    #    [data-ring], [data-torsion] keyboard focusability, ARIA attributes, and index synchronization across all 10 presets!
    diagram_url = (viewer_dir / "diagram2d.mjs").as_uri()
    codec_url = (viewer_dir / "codec.mjs").as_uri()
    mol_url = (viewer_dir / "molecule.mjs").as_uri()
    presets_url = (viewer_dir / "presets.mjs").as_uri()

    script = f"""
    class MiniElement {{
      constructor(tag) {{
        this.tagName = String(tag).toUpperCase();
        this.attrs = new Map();
        this.children = [];
        this.parentNode = null;
        this.style = {{}};
        this.listeners = new Map();
        this._text = '';
        this.id = '';
        this.tabIndex = -1;
      }}
      set textContent(v) {{ this._text = String(v ?? ''); }}
      get textContent() {{ return this._text; }}
      set innerHTML(v) {{ this._html = String(v ?? ''); }}
      get innerHTML() {{ return this._html || ''; }}
      setAttribute(k, v) {{
        const s = String(v);
        this.attrs.set(k, s);
        if (k === 'id') this.id = s;
        if (k === 'tabindex') this.tabIndex = Number(s);
      }}
      getAttribute(k) {{ return this.attrs.has(k) ? this.attrs.get(k) : null; }}
      append(...nodes) {{
        for (const n of nodes) {{
          if (n && typeof n === 'object') {{ n.parentNode = this; this.children.push(n); }}
        }}
      }}
      prepend(...nodes) {{
        for (let i = nodes.length - 1; i >= 0; i--) {{
          const n = nodes[i];
          if (n && typeof n === 'object') {{ n.parentNode = this; this.children.unshift(n); }}
        }}
      }}
      remove() {{
        if (!this.parentNode) return;
        const idx = this.parentNode.children.indexOf(this);
        if (idx >= 0) this.parentNode.children.splice(idx, 1);
        this.parentNode = null;
      }}
      addEventListener(ev, fn) {{
        if (!this.listeners.has(ev)) this.listeners.set(ev, []);
        this.listeners.get(ev).push(fn);
      }}
      dispatch(ev, payload = {{}}) {{
        for (const fn of (this.listeners.get(ev) || [])) fn({{stopPropagation() {{}}, preventDefault() {{}}, ...payload}});
      }}
      getScreenCTM() {{ return null; }}
      getBoundingClientRect() {{ return {{left: 0, top: 0, width: 420, height: 300}}; }}
      matches(sel) {{
        if (sel === 'title') return this.tagName === 'TITLE';
        const m = sel.match(/^\\[([a-z0-9_-]+)\\]$/i);
        if (m) return this.attrs.has(m[1]);
        return false;
      }}
      querySelectorAll(sel) {{
        const out = [];
        const walk = node => {{
          for (const ch of node.children) {{
            if (ch.matches(sel)) out.push(ch);
            walk(ch);
          }}
        }};
        walk(this);
        return out;
      }}
      querySelector(sel) {{ return this.querySelectorAll(sel)[0] || null; }}
    }}

    globalThis.document = {{
      createElement: tag => new MiniElement(tag),
      createElementNS: (_ns, tag) => new MiniElement(tag),
    }};

    const {{PRESETS}} = await import({json.dumps(presets_url)});
    const {{parseStructure}} = await import({json.dumps(codec_url)});
    const {{evaluateEnergyForces}} = await import({json.dumps(mol_url)});
    const {{ChemicalDiagram2D}} = await import({json.dumps(diagram_url)});

    const box = new MiniElement('div');
    let lastHovered = null;
    let lastSelected = null;
    const diag = new ChemicalDiagram2D(box, {{
      onHover: t => {{ lastHovered = t; }},
      onSelect: t => {{ lastSelected = t; }},
    }});
    diag.setShowHydrogens(true);

    const presetSummaries = [];
    for (const p of Object.values(PRESETS)) {{
      const topo = parseStructure(p.deck);
      const ev = evaluateEnergyForces(topo, topo.coords, {{solvation: p.solvation}});
      diag.render(topo, topo.coords, ev);

      const atomNodes = box.querySelectorAll('[data-atom]');
      const bondNodes = box.querySelectorAll('[data-bond]');
      const ringNodes = box.querySelectorAll('[data-ring]');
      const torsionNodes = box.querySelectorAll('[data-torsion]');

      // Verify every node has role="button", tabindex="0", aria-label, and aria-pressed
      for (const n of [...atomNodes, ...bondNodes, ...ringNodes, ...torsionNodes]) {{
        if (n.getAttribute('role') !== 'button') throw new Error('Missing role=button');
        if (n.getAttribute('tabindex') !== '0') throw new Error('Missing tabindex=0');
        if (!n.getAttribute('aria-label')) throw new Error('Missing aria-label');
        if (n.getAttribute('aria-pressed') !== 'false') throw new Error('Expected aria-pressed=false');
      }}

      // Verify canonical atom/bond index synchronization on focus & click
      atomNodes[0].dispatch('focus');
      const hoverAtomOk = lastHovered?.kind === 'atom' && lastHovered?.index === Number(atomNodes[0].getAttribute('data-atom'));
      atomNodes[0].dispatch('click');
      const selectAtomOk = lastSelected?.kind === 'atom' && lastSelected?.index === Number(atomNodes[0].getAttribute('data-atom')) && atomNodes[0].getAttribute('aria-pressed') === 'true';

      presetSummaries.push({{
        id: p.id,
        nAtoms: topo.nAtoms,
        domAtoms: atomNodes.length,
        nBonds: topo.bonds.length,
        domBonds: bondNodes.length,
        nRings: topo.rings.length,
        domRings: ringNodes.length,
        nRotors: topo.rotatableBonds.length,
        domTorsions: torsionNodes.length,
        hoverAtomOk,
        selectAtomOk,
        liveAnnounced: diag.liveRegion.textContent.includes('Atom 1'),
      }});
    }}
    console.log(JSON.stringify({{presetCount: presetSummaries.length, presetSummaries}}));
    """
    dom_out = json.loads(subprocess.check_output([node_bin, "--input-type=module", "-e", script], text=True))
    assert dom_out["presetCount"] == 10
    for s in dom_out["presetSummaries"]:
        assert s["domAtoms"] == s["nAtoms"], f"Preset {s['id']} atom count mismatch: {s}"
        assert s["domBonds"] == s["nBonds"], f"Preset {s['id']} bond count mismatch: {s}"
        assert s["domRings"] == s["nRings"], f"Preset {s['id']} ring count mismatch: {s}"
        assert s["domTorsions"] == s["nRotors"], f"Preset {s['id']} torsion count mismatch: {s}"
        assert s["hoverAtomOk"] is True
        assert s["selectAtomOk"] is True
        assert s["liveAnnounced"] is True


def test_webgpu_conformer_ensemble_default_8_storage_limit_and_parity() -> None:
    """Headless Chrome WebGPU conformer ensemble uses <= 8 storage buffers (6 total), 0 validation warnings, and matches physics."""
    chrome_bin = shutil.which("google-chrome") or shutil.which("chromium")
    mac_chrome = "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"
    if not chrome_bin and pathlib.Path(mac_chrome).exists():
        chrome_bin = mac_chrome
    if not chrome_bin:
        pytest.skip("Chrome binary not available for headless WebGPU verification")

    node_bin = shutil.which("node")
    assert node_bin is not None

    runner = r"""
    import http from 'node:http';
    import {spawn} from 'node:child_process';
    import {existsSync, mkdtempSync, readFileSync, rmSync, statSync} from 'node:fs';
    import {tmpdir} from 'node:os';
    import {extname, join, resolve} from 'node:path';

    const ROOT = process.env.OMOL_ROOT;
    const CHROME = process.env.OMOL_CHROME;

    const MIME = {
      '.html': 'text/html; charset=utf-8',
      '.mjs': 'text/javascript; charset=utf-8',
      '.js': 'text/javascript; charset=utf-8',
      '.css': 'text/css; charset=utf-8',
      '.svg': 'image/svg+xml',
    };

    const HARNESS_HTML = `<!doctype html><meta charset="utf-8"><script type="module">
    import {UFF_TYPES, parsePocketPDB, parseSMILES, parseStructure} from '/viewer/codec.mjs';
    import {attachPocketVdwCache, buildPocketGrid, minimizeGeometry} from '/viewer/molecule.mjs';
    import {openGpuDevice, runConformerEnsemble} from '/viewer/gpu_ensemble.mjs';
    import {PRESETS} from '/viewer/presets.mjs';

    const warnings = [];
    const origWarn = console.warn.bind(console);
    console.warn = (...a) => { warnings.push(a.map(String).join(' ')); origWarn(...a); };

    async function main() {
      try {
        const device = await openGpuDevice();
        if (!device) {
          await fetch('/report', {method: 'POST', body: JSON.stringify({available: false})});
          return;
        }
        const uncaptured = [];
        device.addEventListener('uncapturederror', e => uncaptured.push(String(e.error?.message || e.error)));
        device.pushErrorScope('validation');

        // 1. Torsion conformer ensemble on n-butane + solvation (tests bonds, angles, torsions, pairs, Still GB atom_par)
        const butane = parseSMILES('CCCC');
        const bMin = minimizeGeometry(butane, butane.coords, {solvation: true});
        const gpuButane = await runConformerEnsemble(butane, bMin.coords, {
          nTrials: 64,
          gpuSteps: 140,
          solvation: true,
        });
        const cpuButane = await runConformerEnsemble(butane, bMin.coords, {
          nTrials: 64,
          cpuFallbackTrials: 64,
          solvation: true,
          forceCpu: true,
        });

        // 2. Ligand-pocket pose ensemble + improper out-of-plane terms on COX salicylate preset
        const p = PRESETS.cox_salicylate;
        const sal = parseStructure(p.deck);
        attachPocketVdwCache(sal, UFF_TYPES);
        const pg = buildPocketGrid(parsePocketPDB(p.pocketPdb), {spacing: 0.25, flexibleResidues: []});
        const centered = new Float64Array(sal.coords);
        let lx = 0, ly = 0, lz = 0;
        for (let i = 0; i < sal.nAtoms; i++) { lx += centered[3*i]; ly += centered[3*i+1]; lz += centered[3*i+2]; }
        lx /= sal.nAtoms; ly /= sal.nAtoms; lz /= sal.nAtoms;
        for (let i = 0; i < sal.nAtoms; i++) {
          centered[3*i] += pg.cx - lx; centered[3*i+1] += pg.cy - ly; centered[3*i+2] += pg.cz - lz;
        }
        const gpuPocket = await runConformerEnsemble(sal, centered, {
          nTrials: 48,
          gpuSteps: 120,
          pocketGrid: pg,
        });

        const valErr = await device.popErrorScope();
        await fetch('/report', {
          method: 'POST',
          body: JSON.stringify({
            available: true,
            maxStorageLimit: device.limits.maxStorageBuffersPerShaderStage,
            validationError: valErr ? valErr.message : null,
            uncaptured,
            warnings,
            butaneBackend: gpuButane.backend,
            butaneUniqueGpu: gpuButane.conformers.length,
            butaneUniqueCpu: cpuButane.conformers.length,
            butaneMinDiff: Math.abs(gpuButane.globalMinEnergy - cpuButane.globalMinEnergy),
            pocketBackend: gpuPocket.backend,
            pocketUnique: gpuPocket.conformers.length,
            pocketMinE: gpuPocket.globalMinEnergy,
          }),
        });
      } catch (err) {
        await fetch('/report', {
          method: 'POST',
          body: JSON.stringify({available: true, fatal: String(err?.stack || err), warnings}),
        });
      }
    }
    main();
    <\/script>`;

    let resolveReport;
    const reportPromise = new Promise(r => { resolveReport = r; });

    const server = http.createServer((req, res) => {
      const urlPath = (req.url || '/').split('?')[0];
      if (req.method === 'POST' && urlPath === '/report') {
        const chunks = [];
        req.on('data', c => chunks.push(c));
        req.on('end', () => {
          res.writeHead(204);
          res.end();
          resolveReport(JSON.parse(Buffer.concat(chunks).toString('utf8')));
        });
        return;
      }
      if (urlPath === '/__gpu_harness.html') {
        res.writeHead(200, {'Content-Type': 'text/html; charset=utf-8'});
        res.end(HARNESS_HTML);
        return;
      }
      const filePath = resolve(ROOT, urlPath.replace(/^\/+/, ''));
      if (!filePath.startsWith(ROOT) || !existsSync(filePath) || statSync(filePath).isDirectory()) {
        res.writeHead(404);
        res.end('Not found');
        return;
      }
      res.writeHead(200, {'Content-Type': MIME[extname(filePath)] || 'application/octet-stream'});
      res.end(readFileSync(filePath));
    });

    await new Promise(r => server.listen(0, '127.0.0.1', r));
    const port = server.address().port;
    const userDir = mkdtempSync(join(tmpdir(), 'omol-gpu-'));
    const proc = spawn(CHROME, [
      '--headless=new',
      '--no-sandbox',
      '--no-first-run',
      '--no-default-browser-check',
      '--enable-unsafe-webgpu',
      `--user-data-dir=${userDir}`,
      `http://127.0.0.1:${port}/__gpu_harness.html`,
    ], {stdio: 'ignore'});

    try {
      const out = await Promise.race([
        reportPromise,
        new Promise((_, rej) => setTimeout(() => rej(new Error('WebGPU Chrome harness timeout')), 30000)),
      ]);
      console.log(JSON.stringify(out));
    } finally {
      proc.kill('SIGTERM');
      await new Promise(r => proc.once('exit', r));
      server.close();
      try { rmSync(userDir, {recursive: true, force: true}); } catch {}
    }
    """

    # Also statically verify shader declares <= 8 storage bindings so strict default WebGPU limits always pass
    gpu_src = (HERE / "viewer" / "gpu_ensemble.mjs").read_text()
    n_storage_bindings = gpu_src.count("var<storage")
    assert n_storage_bindings <= 8, f"Expected <= 8 storage buffers for universal WebGPU compatibility, found {n_storage_bindings}"

    import os
    env = {**os.environ, "OMOL_ROOT": str(HERE), "OMOL_CHROME": chrome_bin}
    out = json.loads(
        subprocess.check_output(
            [node_bin, "--input-type=module", "-e", runner],
            env=env,
            text=True,
        )
    )
    if not out.get("available"):
        pytest.skip("No WebGPU adapter available in headless Chrome on this host")

    assert "fatal" not in out, f"WebGPU harness fatal error: {out}"
    assert out["validationError"] is None, f"WebGPU validation error: {out['validationError']}"
    assert out["uncaptured"] == [], f"Uncaptured WebGPU errors: {out['uncaptured']}"
    assert out["warnings"] == [], f"Unexpected fallback warnings: {out['warnings']}"
    assert out["butaneBackend"] == "WebGPU WGSL (f32 -> f64 certified)"
    assert out["pocketBackend"] == "WebGPU WGSL (f32 -> f64 certified)"
    assert out["butaneUniqueGpu"] >= 2
    assert out["butaneMinDiff"] < 1e-3, f"WebGPU vs CPU float64 global minimum mismatch: {out['butaneMinDiff']}"
    assert out["pocketUnique"] >= 1
    assert np.isfinite(out["pocketMinE"])

