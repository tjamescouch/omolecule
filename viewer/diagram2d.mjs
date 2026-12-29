// Accessible 2D skeletal chemical diagram (`SVG` + semantic ARIA DOM tree) matching
// `owl/components/molecular-workbench.md` and `ospice/viewer/schematic.mjs`:
//   - Every atom (`[data-atom]`), bond (`[data-bond]`), ring (`[data-ring]`), and rotatable torsion
//     (`[data-torsion]`) is a keyboard-focusable (`tabindex="0"`) DOM/SVG element with `role="button"`,
//     `aria-roledescription`, descriptive `aria-label`, `aria-pressed`, and polite `aria-live` announcements.
//   - Hovering, `Tab`-focusing, or clicking any element highlights both the 2D diagram and 3D viewport
//     simultaneously, opens a crisp floating monochrome telemetry popover, and routes dihedral/atom probes!

import {measureBondLength, measureDihedralDeg} from './codec.mjs';

const SVG_NS = 'http://www.w3.org/2000/svg';

function elSvg(tag, attrs = {}, text = null) {
  const n = document.createElementNS(SVG_NS, tag);
  for (const [k, v] of Object.entries(attrs)) n.setAttribute(k, String(v));
  if (text !== null) n.textContent = text;
  return n;
}

function escHtml(s) {
  return String(s ?? '').replace(/[&<>"]/g, c => ({'&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;'}[c]));
}

export class ChemicalDiagram2D {
  constructor(box, {onHover = null, onSelect = null, onScanTorsion = null, onSay = null} = {}) {
    this.box = box;
    this.onHover = onHover;
    this.onSelect = onSelect;
    this.onScanTorsion = onScanTorsion;
    this.onSay = onSay;

    this.topo = null;
    this.coords = null;
    this.evalData = null;
    this.showHydrogens = false;
    this.hovered = null;   // {kind: 'atom'|'bond'|'ring'|'torsion', index}
    this.selected = null;  // {kind: 'atom'|'bond'|'ring'|'torsion', index}

    box.tabIndex = 0;
    box.style.outline = 'none';
    if (!box.getAttribute('role')) box.setAttribute('role', 'region');
    if (!box.getAttribute('aria-label')) box.setAttribute('aria-label', 'Accessible 2D chemical structure diagram');

    this.liveRegion = document.createElement('div');
    this.liveRegion.setAttribute('role', 'status');
    this.liveRegion.setAttribute('aria-live', 'polite');
    this.liveRegion.setAttribute('aria-atomic', 'true');
    this.liveRegion.style.cssText = 'position:absolute;width:1px;height:1px;overflow:hidden;clip:rect(0,0,0,0);white-space:nowrap;border:0;padding:0';

    this.tip = document.createElement('div');
    this.tip.id = 'chem2d-inspector-tip';
    this.tip.setAttribute('role', 'tooltip');
    this.tip.setAttribute('aria-hidden', 'true');
    this.tip.style.cssText = [
      'position:absolute;display:none;pointer-events:none;z-index:20;max-width:280px',
      'background:rgba(8,8,10,0.95);border:1px solid #52525b;border-radius:4px',
      'padding:6px 9px;color:#e4e4e7;font:10.5px/1.44 ui-monospace,SFMono-Regular,Menlo,Consolas,monospace',
      'box-shadow:0 8px 24px rgba(0,0,0,0.84);backdrop-filter:blur(6px)',
    ].join(';');

    box.append(this.liveRegion, this.tip);
  }

  announce(msg) {
    if (msg && this.liveRegion && this.liveRegion.textContent !== msg) {
      this.liveRegion.textContent = msg;
    }
  }

  setShowHydrogens(flag) {
    this.showHydrogens = Boolean(flag);
    if (this.topo) this.render(this.topo, this.coords, this.evalData);
  }

  // External synchronization from 3D viewport hover/click
  setExternalHighlight(target, {lock = false} = {}) {
    if (lock) this.selected = target;
    else this.hovered = target;
    this.#applyHighlights();
    if (target) {
      const pt = this.#svgAnchorForTarget(target);
      if (pt) this.#showTipAtSvgPoint(pt[0], pt[1], this.#popoverHtml(target));
    } else if (!this.selected) {
      this.#hideTip();
    }
  }

  updateTelemetry(coords, evalData) {
    this.coords = coords;
    this.evalData = evalData;
    if (!this.svg || !this.topo) return;
    // Live-refresh ARIA labels & strain halos without tearing down keyboard focus!
    this.svg.querySelectorAll('[data-atom]').forEach(g => {
      const idx = Number(g.getAttribute('data-atom'));
      const lbl = this.#atomAriaLabel(idx);
      g.setAttribute('aria-label', lbl);
      const t = g.querySelector('title');
      if (t) t.textContent = lbl;
      const halo = g.querySelector('[data-strain-halo]');
      if (halo && evalData?.atomStrain) {
        const st = Math.max(0, evalData.atomStrain[idx]);
        const alpha = Math.min(0.45, st / 5.5);
        halo.setAttribute('opacity', alpha > 0.04 ? alpha.toFixed(2) : '0');
      }
    });
    this.svg.querySelectorAll('[data-bond]').forEach(g => {
      const bi = Number(g.getAttribute('data-bond'));
      const lbl = this.#bondAriaLabel(bi);
      g.setAttribute('aria-label', lbl);
      const t = g.querySelector('title');
      if (t) t.textContent = lbl;
    });
    this.svg.querySelectorAll('[data-torsion]').forEach(g => {
      const ri = Number(g.getAttribute('data-torsion'));
      const lbl = this.#torsionAriaLabel(ri);
      g.setAttribute('aria-label', lbl);
      const t = g.querySelector('title');
      if (t) t.textContent = lbl;
    });
    const active = this.hovered || this.selected;
    if (active && this.tip.style.display === 'block') {
      const pt = this.#svgAnchorForTarget(active);
      if (pt) this.#showTipAtSvgPoint(pt[0], pt[1], this.#popoverHtml(active));
    }
  }

  render(topo, coords = topo.coords, evalData = null) {
    this.topo = topo;
    this.coords = coords;
    this.evalData = evalData;
    this.hovered = null;
    this.selected = null;
    this.#hideTip();
    this.svg?.remove();

    const SCALE = 38.0; // Angstrom-like layout units -> crisp SVG pixels
    const n = topo.nAtoms;
    const visAtom = i => this.showHydrogens || topo.atoms[i].element !== 'H' || n <= 6 || topo.atoms[i].parentHeavy === null;

    // Count implicit-display H attached to heavy atoms when skeletal H are hidden
    const attachedH = new Int32Array(n);
    for (const b of topo.bonds) {
      if (!visAtom(b.i) && visAtom(b.j) && topo.atoms[b.i].element === 'H') attachedH[b.j]++;
      if (!visAtom(b.j) && visAtom(b.i) && topo.atoms[b.j].element === 'H') attachedH[b.i]++;
    }

    let minX = Infinity, minY = Infinity, maxX = -Infinity, maxY = -Infinity;
    for (let i = 0; i < n; i++) {
      if (!visAtom(i)) continue;
      const x = topo.coords2d[2 * i] * SCALE;
      const y = topo.coords2d[2 * i + 1] * SCALE;
      minX = Math.min(minX, x); minY = Math.min(minY, y);
      maxX = Math.max(maxX, x); maxY = Math.max(maxY, y);
    }
    if (!Number.isFinite(minX)) { minX = -60; maxX = 60; minY = -60; maxY = 60; }
    const pad = 42;
    const vw = Math.max(220, maxX - minX + 2 * pad);
    const vh = Math.max(170, maxY - minY + 2 * pad);
    const vx0 = (minX + maxX) / 2 - vw / 2;
    const vy0 = (minY + maxY) / 2 - vh / 2;

    const svg = this.svg = elSvg('svg', {
      viewBox: `${vx0.toFixed(1)} ${vy0.toFixed(1)} ${vw.toFixed(1)} ${vh.toFixed(1)}`,
      width: '100%',
      height: '100%',
      role: 'group',
      'aria-roledescription': 'Interactive 2D chemical structure diagram',
      'aria-label': `${topo.name}: ${topo.nAtoms} atoms, ${topo.bonds.length} bonds, ${topo.rings.length} rings, ${topo.rotatableBonds.length} rotatable torsions. Tab or point to probe atomic charges, lengths, dihedrals, and SEL forces.`,
    });
    svg.style.cssText = 'display:block;background:#000;user-select:none;touch-action:none;font-family:ui-monospace,SFMono-Regular,Menlo,Consolas,monospace';
    svg.append(
      elSvg('title', {}, `${topo.name} 2D Chemical Structure`),
      elSvg('desc', {}, 'Every atom, bond, ring, and rotatable dihedral is keyboard-focusable and synchronized with the 3D viewport and energy/torsion scope.'),
    );

    const gRings = elSvg('g', {role: 'group', 'aria-label': 'Chemical rings'});
    const gTorsions = elSvg('g', {role: 'group', 'aria-label': 'Rotatable dihedral torsions'});
    const gBonds = elSvg('g', {role: 'group', 'aria-label': 'Covalent bonds'});
    const gAtoms = elSvg('g', {role: 'group', 'aria-label': 'Atoms'});
    svg.append(gRings, gBonds, gTorsions, gAtoms);
    this.box.prepend(svg);

    // 1. Rings (`[data-ring]`)
    topo.rings.forEach((ring, ri) => {
      const pts = ring.map(u => [topo.coords2d[2 * u] * SCALE, topo.coords2d[2 * u + 1] * SCALE]);
      const cx = pts.reduce((s, p) => s + p[0], 0) / pts.length;
      const cy = pts.reduce((s, p) => s + p[1], 0) / pts.length;
      const isArom = ring.every(u => topo.atoms[u].aromatic);
      const polyPts = pts.map(([x, y]) => `${(cx + 0.72 * (x - cx)).toFixed(1)},${(cy + 0.72 * (y - cy)).toFixed(1)}`).join(' ');
      const rAria = this.#ringAriaLabel(ri);

      const rg = elSvg('g', {
        'data-ring': ri,
        role: 'button',
        tabindex: '0',
        'aria-roledescription': isArom ? 'Aromatic ring' : 'Aliphatic ring',
        'aria-label': rAria,
        'aria-pressed': 'false',
        'aria-describedby': 'chem2d-inspector-tip',
      });
      rg.style.cursor = 'pointer';
      rg.style.outline = 'none';
      rg.append(
        elSvg('title', {}, rAria),
        elSvg('polygon', {points: polyPts, fill: 'rgba(255,255,255,0.015)', stroke: 'transparent', 'stroke-width': '6', 'data-ring-poly': ri}),
      );
      if (isArom) {
        let avgR = 0;
        for (const [x, y] of pts) avgR += Math.hypot(x - cx, y - cy);
        avgR /= pts.length;
        rg.append(elSvg('circle', {
          cx: cx.toFixed(1), cy: cy.toFixed(1), r: (avgR * 0.56).toFixed(1),
          fill: 'none', stroke: '#52525b', 'stroke-width': '1.2', 'stroke-dasharray': '3.2 2.4',
          'data-ring-circle': ri,
        }));
      }
      this.#bindInteractive(rg, {kind: 'ring', index: ri}, [cx, cy]);
      gRings.append(rg);
    });

    // Map rotatable bond index -> rotIndex
    const rotByBond = new Map();
    topo.rotatableBonds.forEach((rb, ri) => rotByBond.set(rb.bondIndex, ri));

    // 2. Covalent Bonds (`[data-bond]`) + Rotatable Torsion Badges (`[data-torsion]`)
    topo.bonds.forEach((b, bi) => {
      if (!visAtom(b.i) || !visAtom(b.j)) return;
      const x1 = topo.coords2d[2 * b.i] * SCALE, y1 = topo.coords2d[2 * b.i + 1] * SCALE;
      const x2 = topo.coords2d[2 * b.j] * SCALE, y2 = topo.coords2d[2 * b.j + 1] * SCALE;
      const mx = 0.5 * (x1 + x2), my = 0.5 * (y1 + y2);
      const dx = x2 - x1, dy = y2 - y1;
      const len = Math.hypot(dx, dy) || 1;
      const nx = -dy / len, ny = dx / len;

      const bAria = this.#bondAriaLabel(bi);
      const bg = elSvg('g', {
        'data-bond': bi,
        role: 'button',
        tabindex: '0',
        'aria-roledescription': b.aromatic ? 'Aromatic bond' : `${b.order === 3 ? 'Triple' : b.order === 2 ? 'Double' : 'Single'} covalent bond`,
        'aria-label': bAria,
        'aria-pressed': 'false',
        'aria-describedby': 'chem2d-inspector-tip',
      });
      bg.style.cursor = 'pointer';
      bg.style.outline = 'none';
      bg.append(
        elSvg('title', {}, bAria),
        elSvg('line', {x1, y1, x2, y2, stroke: 'transparent', 'stroke-width': '13'}),
      );

      if (b.order === 2 && !b.aromatic) {
        const off = 2.6;
        bg.append(
          elSvg('line', {x1: x1 + nx * off, y1: y1 + ny * off, x2: x2 + nx * off, y2: y2 + ny * off, stroke: '#d4d4d8', 'stroke-width': '1.45', 'stroke-linecap': 'round', 'data-bond-line': bi}),
          elSvg('line', {x1: x1 - nx * off, y1: y1 - ny * off, x2: x2 - nx * off, y2: y2 - ny * off, stroke: '#d4d4d8', 'stroke-width': '1.45', 'stroke-linecap': 'round', 'data-bond-line': bi}),
        );
      } else if (b.order === 3) {
        const off = 3.4;
        bg.append(
          elSvg('line', {x1, y1, x2, y2, stroke: '#e4e4e7', 'stroke-width': '1.45', 'stroke-linecap': 'round', 'data-bond-line': bi}),
          elSvg('line', {x1: x1 + nx * off, y1: y1 + ny * off, x2: x2 + nx * off, y2: y2 + ny * off, stroke: '#a1a1aa', 'stroke-width': '1.25', 'stroke-linecap': 'round', 'data-bond-line': bi}),
          elSvg('line', {x1: x1 - nx * off, y1: y1 - ny * off, x2: x2 - nx * off, y2: y2 - ny * off, stroke: '#a1a1aa', 'stroke-width': '1.25', 'stroke-linecap': 'round', 'data-bond-line': bi}),
        );
      } else {
        bg.append(
          elSvg('line', {x1, y1, x2, y2, stroke: '#d4d4d8', 'stroke-width': '1.55', 'stroke-linecap': 'round', 'data-bond-line': bi}),
        );
      }

      this.#bindInteractive(bg, {kind: 'bond', index: bi}, [mx, my]);
      gBonds.append(bg);

      // Rotatable torsion ring-arc control (`[data-torsion]`) around bond midpoint!
      if (rotByBond.has(bi)) {
        const ri = rotByBond.get(bi);
        const tAria = this.#torsionAriaLabel(ri);
        const tg = elSvg('g', {
          'data-torsion': ri,
          role: 'button',
          tabindex: '0',
          'aria-roledescription': 'Rotatable dihedral torsion',
          'aria-label': tAria,
          'aria-pressed': 'false',
          'aria-describedby': 'chem2d-inspector-tip',
        });
        tg.style.cursor = 'pointer';
        tg.style.outline = 'none';
        tg.append(
          elSvg('title', {}, tAria),
          elSvg('circle', {cx: mx.toFixed(1), cy: my.toFixed(1), r: '8.5', fill: 'rgba(10,10,12,0.72)', stroke: '#71717a', 'stroke-width': '1.1', 'stroke-dasharray': '2.8 2.0', 'data-torsion-ring': ri}),
          elSvg('text', {x: mx.toFixed(1), y: (my + 2.9).toFixed(1), fill: '#d4d4d8', 'font-size': '8.2', 'text-anchor': 'middle', 'aria-hidden': 'true'}, '↻'),
        );
        this.#bindInteractive(tg, {kind: 'torsion', index: ri}, [mx, my], () => {
          this.onScanTorsion?.(ri);
        });
        gTorsions.append(tg);
      }
    });

    // 3. Atoms (`[data-atom]`)
    const heavyDeg = new Int32Array(n);
    for (const b of topo.bonds) {
      if (visAtom(b.i) && visAtom(b.j)) {
        heavyDeg[b.i]++;
        heavyDeg[b.j]++;
      }
    }

    topo.atoms.forEach((a, i) => {
      if (!visAtom(i)) return;
      const x = topo.coords2d[2 * i] * SCALE;
      const y = topo.coords2d[2 * i + 1] * SCALE;
      const aAria = this.#atomAriaLabel(i);

      const ag = elSvg('g', {
        'data-atom': i,
        role: 'button',
        tabindex: '0',
        'aria-roledescription': `${a.element} atom`,
        'aria-label': aAria,
        'aria-pressed': 'false',
        'aria-describedby': 'chem2d-inspector-tip',
      });
      ag.style.cursor = 'pointer';
      ag.style.outline = 'none';
      ag.append(elSvg('title', {}, aAria));

      // Strain glow halo (monochrome white halo proportional to per-atom strain energy)
      const st = Math.max(0, evalData?.atomStrain?.[i] ?? 0);
      const stAlpha = Math.min(0.45, st / 5.5);
      ag.append(elSvg('circle', {
        cx: x.toFixed(1), cy: y.toFixed(1), r: '13',
        fill: '#ffffff', opacity: stAlpha > 0.04 ? stAlpha.toFixed(2) : '0',
        'data-strain-halo': i, 'aria-hidden': 'true',
      }));

      // Show heteroatoms, charged carbons, chiral centers, or terminal isolated carbons explicitly;
      // skeletal vertices on uncharged C show a crisp interactive bench vertex node!
      const showLabel = a.element !== 'C' || a.formalCharge !== 0 || Boolean(a.chiral) || heavyDeg[i] === 0;
      const nh = attachedH[i];
      let textStr = a.element;
      if (showLabel && nh > 0 && a.element !== 'H') {
        textStr += nh > 1 ? `H${nh}` : 'H';
      }
      if (a.formalCharge !== 0) {
        textStr += a.formalCharge > 0 ? (a.formalCharge > 1 ? `+${a.formalCharge}` : '+') : (a.formalCharge < -1 ? `${a.formalCharge}` : '−');
      }

      if (showLabel) {
        const w = Math.max(15, 6.8 * textStr.length + 5);
        ag.append(
          elSvg('rect', {
            x: (x - w / 2).toFixed(1), y: (y - 7.5).toFixed(1), width: w.toFixed(1), height: '15', rx: '3',
            fill: '#000000', stroke: '#27272a', 'stroke-width': '1', 'data-atom-bg': i,
          }),
          elSvg('text', {
            x: x.toFixed(1), y: (y + 3.6).toFixed(1),
            fill: a.element === 'O' ? '#ffffff' : a.element === 'N' ? '#e4e4e7' : '#d4d4d8',
            'font-size': '10.2', 'font-weight': a.element !== 'H' ? '700' : '400',
            'text-anchor': 'middle', 'aria-hidden': 'true',
          }, textStr),
        );
      } else {
        // Skeletal carbon vertex with generous invisible hit target
        ag.append(
          elSvg('circle', {cx: x.toFixed(1), cy: y.toFixed(1), r: '9.5', fill: 'transparent'}),
          elSvg('circle', {cx: x.toFixed(1), cy: y.toFixed(1), r: '2.4', fill: '#a1a1aa', stroke: '#000', 'stroke-width': '0.8', 'data-atom-dot': i}),
        );
      }

      this.#bindInteractive(ag, {kind: 'atom', index: i}, [x, y]);
      gAtoms.append(ag);
    });

    this.#applyHighlights();
  }

  #bindInteractive(el, target, svgPt, onDoubleOrActivate = null) {
    const enter = () => {
      this.hovered = target;
      this.#applyHighlights();
      this.#showTipAtSvgPoint(svgPt[0], svgPt[1], this.#popoverHtml(target));
      this.onHover?.(target);
      this.onSay?.(this.#statusSummary(target));
    };
    const leave = () => {
      if (this.hovered && this.hovered.kind === target.kind && this.hovered.index === target.index) {
        this.hovered = null;
        this.#applyHighlights();
        if (this.selected) {
          const pt = this.#svgAnchorForTarget(this.selected);
          if (pt) this.#showTipAtSvgPoint(pt[0], pt[1], this.#popoverHtml(this.selected));
        } else {
          this.#hideTip();
        }
        this.onHover?.(null);
      }
    };
    const activate = e => {
      e.stopPropagation();
      const same = this.selected && this.selected.kind === target.kind && this.selected.index === target.index;
      this.selected = same ? null : target;
      this.#applyHighlights();
      const msg = this.#statusSummary(target);
      this.announce(msg);
      this.onSelect?.(this.selected, target);
      if (target.kind === 'torsion' && !same) {
        onDoubleOrActivate?.();
      }
    };

    el.addEventListener('pointerenter', enter);
    el.addEventListener('focus', enter);
    el.addEventListener('pointerleave', leave);
    el.addEventListener('blur', leave);
    el.addEventListener('click', activate);
    el.addEventListener('keydown', e => {
      if (e.key === 'Enter' || e.key === ' ') {
        e.preventDefault();
        activate(e);
      } else if (e.key === 'Escape') {
        this.selected = null;
        this.hovered = null;
        this.#applyHighlights();
        this.#hideTip();
        this.onSelect?.(null, null);
      }
    });
  }

  #svgAnchorForTarget(t) {
    if (!this.topo || !t) return null;
    const S = 38.0;
    if (t.kind === 'atom') {
      const i = t.index;
      return [this.topo.coords2d[2 * i] * S, this.topo.coords2d[2 * i + 1] * S];
    }
    if (t.kind === 'bond') {
      const b = this.topo.bonds[t.index];
      if (!b) return null;
      return [
        0.5 * (this.topo.coords2d[2 * b.i] + this.topo.coords2d[2 * b.j]) * S,
        0.5 * (this.topo.coords2d[2 * b.i + 1] + this.topo.coords2d[2 * b.j + 1]) * S,
      ];
    }
    if (t.kind === 'torsion') {
      const rb = this.topo.rotatableBonds[t.index];
      if (!rb) return null;
      return [
        0.5 * (this.topo.coords2d[2 * rb.j] + this.topo.coords2d[2 * rb.k]) * S,
        0.5 * (this.topo.coords2d[2 * rb.j + 1] + this.topo.coords2d[2 * rb.k + 1]) * S,
      ];
    }
    if (t.kind === 'ring') {
      const r = this.topo.rings[t.index];
      if (!r?.length) return null;
      const cx = r.reduce((s, u) => s + this.topo.coords2d[2 * u] * S, 0) / r.length;
      const cy = r.reduce((s, u) => s + this.topo.coords2d[2 * u + 1] * S, 0) / r.length;
      return [cx, cy];
    }
    return null;
  }

  #applyHighlights() {
    if (!this.svg || !this.topo) return;
    const active = this.hovered || this.selected;
    const activeAtoms = new Set();
    const activeBonds = new Set();
    let activeRing = -1;
    let activeTorsion = -1;

    if (active) {
      if (active.kind === 'atom') activeAtoms.add(active.index);
      else if (active.kind === 'bond') {
        activeBonds.add(active.index);
        const b = this.topo.bonds[active.index];
        if (b) { activeAtoms.add(b.i); activeAtoms.add(b.j); }
      } else if (active.kind === 'torsion') {
        activeTorsion = active.index;
        const rb = this.topo.rotatableBonds[active.index];
        if (rb) {
          activeBonds.add(rb.bondIndex);
          rb.quartet.forEach(a => activeAtoms.add(a));
        }
      } else if (active.kind === 'ring') {
        activeRing = active.index;
        const r = this.topo.rings[active.index];
        if (r) {
          const rs = new Set(r);
          r.forEach(a => activeAtoms.add(a));
          this.topo.bonds.forEach((b, bi) => { if (rs.has(b.i) && rs.has(b.j)) activeBonds.add(bi); });
        }
      }
    }

    this.svg.querySelectorAll('[data-atom]').forEach(g => {
      const idx = Number(g.getAttribute('data-atom'));
      const on = activeAtoms.has(idx);
      const locked = this.selected?.kind === 'atom' && this.selected.index === idx;
      g.setAttribute('aria-pressed', String(locked));
      const bg = g.querySelector('[data-atom-bg]');
      if (bg) {
        bg.setAttribute('stroke', on ? '#ffffff' : '#27272a');
        bg.setAttribute('stroke-width', on ? '1.8' : '1');
      }
      const dot = g.querySelector('[data-atom-dot]');
      if (dot) {
        dot.setAttribute('r', on ? '4.4' : '2.4');
        dot.setAttribute('fill', on ? '#ffffff' : '#a1a1aa');
      }
    });

    this.svg.querySelectorAll('[data-bond]').forEach(g => {
      const bi = Number(g.getAttribute('data-bond'));
      const on = activeBonds.has(bi);
      const locked = this.selected?.kind === 'bond' && this.selected.index === bi;
      g.setAttribute('aria-pressed', String(locked));
      g.querySelectorAll('[data-bond-line]').forEach(ln => {
        ln.setAttribute('stroke', on ? '#ffffff' : '#d4d4d8');
        ln.setAttribute('stroke-width', on ? '2.6' : '1.5');
      });
    });

    this.svg.querySelectorAll('[data-torsion]').forEach(g => {
      const ri = Number(g.getAttribute('data-torsion'));
      const on = activeTorsion === ri;
      const locked = this.selected?.kind === 'torsion' && this.selected.index === ri;
      g.setAttribute('aria-pressed', String(locked));
      const c = g.querySelector('[data-torsion-ring]');
      if (c) {
        c.setAttribute('stroke', on ? '#ffffff' : '#71717a');
        c.setAttribute('stroke-width', on ? '1.9' : '1.1');
      }
    });

    this.svg.querySelectorAll('[data-ring]').forEach(g => {
      const ri = Number(g.getAttribute('data-ring'));
      const on = activeRing === ri;
      const locked = this.selected?.kind === 'ring' && this.selected.index === ri;
      g.setAttribute('aria-pressed', String(locked));
      const poly = g.querySelector('[data-ring-poly]');
      if (poly) poly.setAttribute('fill', on ? 'rgba(255,255,255,0.10)' : 'rgba(255,255,255,0.015)');
    });
  }

  #atomMetrics(i) {
    const a = this.topo?.atoms?.[i];
    if (!a) return {a: {element: 'C', type: 'C_3', hybridization: 'sp3', charge: 0, chiral: ''}, fNorm: 0, strain: 0};
    const f = this.evalData?.forces;
    const fNorm = (f && 3 * i + 2 < f.length) ? Math.hypot(f[3 * i], f[3 * i + 1], f[3 * i + 2]) : 0;
    const strain = this.evalData?.atomStrain?.[i] ?? 0;
    return {a, fNorm, strain};
  }

  #atomAriaLabel(i) {
    const {a, fNorm, strain} = this.#atomMetrics(i);
    const chgStr = `${a.charge >= 0 ? '+' : ''}${a.charge.toFixed(3)} e`;
    return `Atom ${i + 1}: ${a.element} (type ${a.type}, ${a.hybridization}), partial charge ${chgStr}, local strain ${strain.toFixed(2)} kcal/mol, force norm ${fNorm.toFixed(3)} kcal/(mol·Å)`;
  }

  #bondAriaLabel(bi) {
    const b = this.topo.bonds[bi];
    const ai = this.topo.atoms[b.i], aj = this.topo.atoms[b.j];
    const r = this.coords ? measureBondLength(this.coords, b.i, b.j) : b.r0;
    const eb = this.evalData?.bondEnergies?.[bi] ?? 0;
    const ordLbl = b.aromatic ? 'aromatic' : (b.order === 3 ? 'triple' : b.order === 2 ? 'double' : 'single');
    return `Bond ${bi + 1}: ${ai.element}${b.i + 1}–${aj.element}${b.j + 1} (${ordLbl}), length ${r.toFixed(3)} Å (equilibrium ${b.r0.toFixed(3)} Å), stretch energy ${eb.toFixed(3)} kcal/mol`;
  }

  #torsionAriaLabel(ri) {
    const rb = this.topo.rotatableBonds[ri];
    const [a, j, k, d] = rb.quartet;
    const phi = this.coords ? measureDihedralDeg(this.coords, a, j, k, d) : 0;
    return `Rotatable dihedral ${ri + 1}: ${this.topo.atoms[a].element}${a + 1}–${this.topo.atoms[j].element}${j + 1}–${this.topo.atoms[k].element}${k + 1}–${this.topo.atoms[d].element}${d + 1}, angle ${phi.toFixed(1)} degrees. Activate to scan 360 degree relaxed torsion profile.`;
  }

  #ringAriaLabel(ri) {
    const r = this.topo.rings[ri];
    const isArom = r.every(u => this.topo.atoms[u].aromatic);
    const elems = r.map(u => `${this.topo.atoms[u].element}${u + 1}`).join('-');
    return `${r.length}-membered ${isArom ? 'aromatic' : 'aliphatic'} ring ${ri + 1} (${elems})`;
  }

  #statusSummary(target) {
    if (!target || !this.topo) return '';
    if (target.kind === 'atom') return this.#atomAriaLabel(target.index);
    if (target.kind === 'bond') return this.#bondAriaLabel(target.index);
    if (target.kind === 'torsion') return this.#torsionAriaLabel(target.index);
    if (target.kind === 'ring') return this.#ringAriaLabel(target.index);
    return '';
  }

  #popoverHtml(target) {
    if (target.kind === 'atom') {
      const {a, fNorm, strain} = this.#atomMetrics(target.index);
      const qStr = `${a.charge >= 0 ? '+' : ''}${a.charge.toFixed(4)} e`;
      const x = this.coords?.[3 * target.index] ?? 0;
      const y = this.coords?.[3 * target.index + 1] ?? 0;
      const z = this.coords?.[3 * target.index + 2] ?? 0;
      return [
        `<div style="display:flex;justify-content:space-between;gap:8px;margin-bottom:2px"><b style="color:#fff">ATOM #${target.index + 1} · ${escHtml(a.element)}</b><span style="color:#a1a1aa">UFF ${escHtml(a.type)} (${escHtml(a.hybridization)})</span></div>`,
        `<div style="color:#d4d4d8">q = <b style="color:#fff">${qStr}</b> · strain = <b style="color:#fff">${strain.toFixed(3)}</b> kcal/mol</div>`,
        `<div style="color:#d4d4d8">‖F‖ = <b style="color:#fff">${fNorm.toFixed(4)}</b> kcal/(mol·Å)</div>`,
        `<div style="color:#71717a;font-size:9.6px;margin-top:2px">XYZ: (${x.toFixed(2)}, ${y.toFixed(2)}, ${z.toFixed(2)}) Å${a.chiral ? ` · Stereo ${a.chiral}` : ''}</div>`,
      ].join('');
    }
    if (target.kind === 'bond') {
      const b = this.topo.bonds[target.index];
      const ai = this.topo.atoms[b.i], aj = this.topo.atoms[b.j];
      const r = this.coords ? measureBondLength(this.coords, b.i, b.j) : b.r0;
      const dr = r - b.r0;
      const eb = this.evalData?.bondEnergies?.[target.index] ?? 0;
      return [
        `<div style="display:flex;justify-content:space-between;gap:8px;margin-bottom:2px"><b style="color:#fff">BOND ${escHtml(ai.element)}${b.i + 1}–${escHtml(aj.element)}${b.j + 1}</b><span style="color:#a1a1aa">BO ${b.boEff.toFixed(2)}</span></div>`,
        `<div style="color:#d4d4d8">r = <b style="color:#fff">${r.toFixed(4)} Å</b> (r₀ = ${b.r0.toFixed(3)} Å, Δr = ${dr >= 0 ? '+' : ''}${dr.toFixed(4)} Å)</div>`,
        `<div style="color:#d4d4d8">E_stretch = <b style="color:#fff">${eb.toFixed(4)}</b> kcal/mol · k_b = ${b.kb.toFixed(0)}</div>`,
      ].join('');
    }
    if (target.kind === 'torsion') {
      const rb = this.topo.rotatableBonds[target.index];
      const [a, j, k, d] = rb.quartet;
      const phi = this.coords ? measureDihedralDeg(this.coords, a, j, k, d) : 0;
      return [
        `<div style="display:flex;justify-content:space-between;gap:8px;margin-bottom:2px"><b style="color:#fff">DIHEDRAL ↻ #${target.index + 1}</b><span style="color:#a1a1aa">φ = ${phi.toFixed(1)}°</span></div>`,
        `<div style="color:#d4d4d8">Quartet: <b style="color:#fff">${this.topo.atoms[a].element}${a + 1}–${this.topo.atoms[j].element}${j + 1}–${this.topo.atoms[k].element}${k + 1}–${this.topo.atoms[d].element}${d + 1}</b></div>`,
        `<div style="color:#888;font-size:9.5px;margin-top:3px;border-top:1px solid #222;padding-top:2px">Click / Enter to scan 0..360° relaxed torsion barrier</div>`,
      ].join('');
    }
    if (target.kind === 'ring') {
      const r = this.topo.rings[target.index];
      const isArom = r.every(u => this.topo.atoms[u].aromatic);
      let ringStrain = 0;
      for (const u of r) ringStrain += (this.evalData?.atomStrain?.[u] ?? 0);
      return [
        `<div style="display:flex;justify-content:space-between;gap:8px;margin-bottom:2px"><b style="color:#fff">${r.length}-RING #${target.index + 1}</b><span style="color:#a1a1aa">${isArom ? 'AROMATIC' : 'ALIPHATIC'}</span></div>`,
        `<div style="color:#d4d4d8">Ring strain sum = <b style="color:#fff">${ringStrain.toFixed(3)}</b> kcal/mol</div>`,
      ].join('');
    }
    return '';
  }

  #showTipAtSvgPoint(svgX, svgY, html) {
    if (!this.tip || !this.svg) return;
    this.tip.innerHTML = html;
    this.tip.style.display = 'block';
    this.tip.setAttribute('aria-hidden', 'false');
    const ctm = this.svg.getScreenCTM();
    if (!ctm) return;
    const pt = new DOMPoint(svgX, svgY).matrixTransform(ctm);
    const home = this.box.getBoundingClientRect();
    const tw = this.tip.offsetWidth || 225, th = this.tip.offsetHeight || 72;
    let lx = pt.x - home.left + 14;
    let ly = pt.y - home.top - th - 10;
    if (lx + tw > home.width - 6) lx = Math.max(6, pt.x - home.left - tw - 12);
    if (ly < 6) ly = Math.min(home.height - th - 6, pt.y - home.top + 16);
    this.tip.style.left = `${Math.round(lx)}px`;
    this.tip.style.top = `${Math.round(ly)}px`;
  }

  #hideTip() {
    if (this.tip) {
      this.tip.style.display = 'none';
      this.tip.setAttribute('aria-hidden', 'true');
    }
  }
}
