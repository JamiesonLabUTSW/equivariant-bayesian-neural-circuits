/* Equivariant Probabilistic Neural Circuits — Living Paper Interactive Controller (v1.1)
 * Pure-light Nature / Distill.pub canvases powered by real BioHPC receipts + live Circuit Bench engine.js/readout.js.
 */
'use strict';
(() => {
  const $ = id => document.getElementById(id);
  const D = globalThis.PAPER_DATA;
  const B = globalThis.Bench;
  const R = globalThis.Readout;
  const REF = globalThis.referenceStudy;

  const COL = {
    ink: '#141c27', ink2: '#364354', muted: '#546478', grid: '#e5ebf2', axis: '#cbd5e1',
    teal: '#0f766e', verm: '#b54822', cobalt: '#24558c', ochre: '#8f5e0a', plum: '#6d4c8f', slate: '#5d6b7d', bg: '#ffffff'
  };

  function prep(id, fixedH) {
    const c = $(id);
    if (!c) return null;
    const w = Math.max(240, c.clientWidth || 480);
    const h = fixedH || c.height || 260;
    const dpr = Math.min(2, window.devicePixelRatio || 1);
    if (c.width !== Math.round(w * dpr) || c.height !== Math.round(h * dpr)) {
      c.width = Math.round(w * dpr);
      c.height = Math.round(h * dpr);
      c.style.height = h + 'px';
    }
    const g = c.getContext('2d');
    g.setTransform(dpr, 0, 0, dpr, 0, 0);
    g.fillStyle = COL.bg;
    g.fillRect(0, 0, w, h);
    return { g, w, h, c };
  }

  function txt(g, x, y, s, color = COL.ink2, align = 'left', size = 11.5, bold = false, mono = false) {
    g.font = (bold ? '600 ' : '400 ') + size + 'px ' + (mono ? 'ui-monospace,SFMono-Regular,Menlo,monospace' : '-apple-system,BlinkMacSystemFont,Inter,sans-serif');
    g.fillStyle = color;
    g.textAlign = align;
    g.textBaseline = 'middle';
    g.fillText(s, x, y);
  }

  function setPressed(ids, activeId) {
    ids.forEach(id => { const el = $(id); if (el) el.setAttribute('aria-pressed', id === activeId); });
  }

  function drawColorbar(g, x, y, w, h, rampFn, loLabel, hiLabel) {
    for (let i = 0; i < w; i++) {
      g.fillStyle = rampFn(i / Math.max(1, w - 1));
      g.fillRect(x + i, y, 1.5, h);
    }
    g.strokeStyle = COL.axis; g.lineWidth = 0.8; g.strokeRect(x, y, w, h);
    txt(g, x - 4, y + h / 2, loLabel, COL.muted, 'right', 9, false, true);
    txt(g, x + w + 4, y + h / 2, hiLabel, COL.muted, 'left', 9, false, true);
  }

  /* =========================================================================
   * 0. READING DEPTH (CONCEPT vs FULL MATH) & SCROLL-SPY TOC
   * ========================================================================= */
  $('modeConcept').onclick = () => { document.body.className = 'mode-concept'; setPressed(['modeConcept', 'modeMath'], 'modeConcept'); };
  $('modeMath').onclick = () => { document.body.className = 'mode-math'; setPressed(['modeConcept', 'modeMath'], 'modeMath'); };

  const tocLinks = [...document.querySelectorAll('.toc-list a')];
  const sections = tocLinks.map(a => document.querySelector(a.getAttribute('href'))).filter(Boolean);
  if ('IntersectionObserver' in window && sections.length) {
    const obs = new IntersectionObserver(entries => {
      for (const e of entries) {
        if (e.isIntersecting) tocLinks.forEach(a => a.classList.toggle('active', a.getAttribute('href') === '#' + e.target.id));
      }
    }, { rootMargin: '-20% 0px -65% 0px' });
    sections.forEach(s => obs.observe(s));
  }

  /* =========================================================================
   * 0B. HERO LIVE MINI-RING (center white disk mask + pause + offscreen suspend)
   * ========================================================================= */
  let heroSuper = false, heroRun = null, heroFrame = 0, heroPaused = matchMedia('(prefers-reduced-motion: reduce)').matches, heroVisible = true;
  if ('IntersectionObserver' in window && $('heroCanvas')) {
    new IntersectionObserver(es => { heroVisible = es[0].isIntersecting; }).observe($('heroCanvas'));
  }
  function buildHeroRun() {
    heroRun = B.simulate({ world: 'step', count: 1, split: 0.9, prior: false, angle: 76, recurrent: heroSuper ? 1.28 : 0.65, noise: 0.35, drive: 0, seed: 428 });
    $('heroStatus').textContent = heroSuper ? 'Persistent Memory (g = 1.28 > gc)' : 'Driven Sensory (g = 0.65 < gc)';
    $('heroStatus').style.color = heroSuper ? COL.verm : COL.teal;
  }
  function paintHero() {
    const p = prep('heroCanvas', 220);
    if (!p || !heroRun) return;
    const { g, w, h } = p;
    const f = heroRun.frames[heroFrame], ring = f.rings[0];
    const col = heroSuper ? COL.verm : COL.teal;
    const cx = Math.min(w * 0.34, 110), cy = h * 0.52, R0 = 38, R1 = 74;

    [R0, (R0 + R1) / 2, R1].forEach(r => { g.beginPath(); g.arc(cx, cy, r, 0, Math.PI * 2); g.strokeStyle = COL.grid; g.lineWidth = 1; g.stroke(); });
    for (let deg = 0; deg < 360; deg += 45) {
      const a = deg * Math.PI / 180;
      g.beginPath(); g.moveTo(cx + R0 * Math.cos(a), cy - R0 * Math.sin(a)); g.lineTo(cx + R1 * Math.cos(a), cy - R1 * Math.sin(a));
      g.strokeStyle = COL.grid; g.stroke();
    }
    g.beginPath();
    for (let i = 0; i < B.N; i++) {
      const a = B.X[i] * Math.PI / 180;
      const rad = R0 + (R1 - R0) * Math.min(1, ring.rate[i] / 42);
      const x = cx + rad * Math.cos(a), y = cy - rad * Math.sin(a);
      i ? g.lineTo(x, y) : g.moveTo(x, y);
    }
    g.closePath();
    g.fillStyle = heroSuper ? 'rgba(181,72,34,0.15)' : 'rgba(15,118,110,0.15)';
    g.fill(); g.strokeStyle = col; g.lineWidth = 1.8; g.stroke();

    const ta = f.theta * Math.PI / 180;
    g.fillStyle = COL.ochre; g.beginPath(); g.arc(cx + (R1 + 8) * Math.cos(ta), cy - (R1 + 8) * Math.sin(ta), 4, 0, Math.PI * 2); g.fill();
    if (ring.phase !== null) {
      const pa = ring.phase * Math.PI / 180;
      g.beginPath(); g.moveTo(cx + 32 * Math.cos(pa), cy - 32 * Math.sin(pa)); g.lineTo(cx + R1 * 0.94 * Math.cos(pa), cy - R1 * 0.94 * Math.sin(pa));
      g.strokeStyle = col; g.lineWidth = 2.2; g.stroke();
      g.fillStyle = col; g.beginPath(); g.arc(cx + R1 * 0.94 * Math.cos(pa), cy - R1 * 0.94 * Math.sin(pa), 3.4, 0, Math.PI * 2); g.fill();
    }
    // White center disk guarantees needle never crosses centered text
    g.fillStyle = '#ffffff'; g.beginPath(); g.arc(cx, cy, 31, 0, Math.PI * 2); g.fill();
    g.strokeStyle = COL.grid; g.lineWidth = 1; g.stroke();
    txt(g, cx, cy - 6, ring.phase === null ? '—' : Math.round(ring.phase) + '°', col, 'center', 14, true, true);
    txt(g, cx, cy + 11, 't=' + f.t.toFixed(1) + ' τ', COL.muted, 'center', 9.8, false, true);

    const rx0 = cx + R1 + 30, rx1 = w - 14, ry0 = 24, ry1 = h - 26;
    if (rx1 - rx0 > 80) {
      const xOf = i => rx0 + (rx1 - rx0) * i / (heroRun.frames.length - 1);
      const yOf = deg => ry0 + (ry1 - ry0) * (120 - deg) / 200;
      [-40, 0, 76].forEach(d => {
        g.beginPath(); g.moveTo(rx0, yOf(d)); g.lineTo(rx1, yOf(d));
        g.strokeStyle = COL.grid; g.lineWidth = 1; g.stroke();
        txt(g, rx0 - 5, yOf(d), d + '°', COL.muted, 'right', 9.5, false, true);
      });
      g.setLineDash([4, 3]); g.beginPath();
      heroRun.frames.forEach((fr, i) => i ? g.lineTo(xOf(i), yOf(fr.theta)) : g.moveTo(xOf(i), yOf(fr.theta)));
      g.strokeStyle = COL.ochre; g.lineWidth = 1.4; g.stroke(); g.setLineDash([]);
      g.beginPath(); let pen = false;
      heroRun.frames.forEach((fr, i) => {
        if (fr.rings[0].phase === null) { pen = false; return; }
        const x = xOf(i), y = yOf(fr.rings[0].phase);
        pen ? g.lineTo(x, y) : g.moveTo(x, y); pen = true;
      });
      g.strokeStyle = col; g.lineWidth = 2; g.stroke();
      g.beginPath(); g.moveTo(xOf(heroFrame), ry0); g.lineTo(xOf(heroFrame), ry1);
      g.strokeStyle = 'rgba(20,28,39,0.28)'; g.lineWidth = 1; g.stroke();
      txt(g, rx0, 11, 'Step tracking (−38° → +76°)', COL.ink2, 'left', 10.5, true);
      txt(g, rx1, h - 10, '0 → 16 τ', COL.muted, 'right', 9.5, false, true);
    }
  }
  $('heroToggleRegime').onclick = () => { heroSuper = !heroSuper; buildHeroRun(); heroFrame = 0; paintHero(); };
  $('heroPause').onclick = () => { heroPaused = !heroPaused; $('heroPause').textContent = heroPaused ? '▶' : '⏸'; };
  $('heroPause').textContent = heroPaused ? '▶' : '⏸';
  buildHeroRun();
  if (heroPaused) { heroFrame = 280; paintHero(); }
  let heroLast = 0;
  function heroLoop(ts) {
    if (!heroPaused && heroVisible && !document.hidden && ts - heroLast > 45) {
      heroLast = ts;
      heroFrame = (heroFrame + 2) % heroRun.frames.length;
      paintHero();
    }
    requestAnimationFrame(heroLoop);
  }
  requestAnimationFrame(heroLoop);

  /* =========================================================================
   * 1. CHAPTER 1: EXP 4 WORKSPACE HUB BAR CHART + CACHED 500 MS RASTER
   * ========================================================================= */
  let exp4Eta = 0.05, exp4Metric = 'recall', exp4Selected = 'Star4_empty_hub_buf';
  let exp4Idx = 87, exp4Playing = false, exp4Timer = 0, exp4HitBoxes = [], exp4RasterCache = null;

  function exp4Rows() { return D.exp4.conditions.filter(c => Math.abs(c.eta - exp4Eta) < 1e-6); }
  function syncExp4Select() {
    const sel = $('exp4Select');
    if (!sel) return;
    const rows = exp4Rows();
    if (!sel.options.length) {
      rows.forEach(r => { const o = document.createElement('option'); o.value = r.id; o.textContent = r.label; sel.appendChild(o); });
    }
    sel.value = exp4Selected;
  }
  $('exp4Select').onchange = e => { exp4Selected = e.target.value; paintExp4Bars(); };

  function paintExp4Bars() {
    syncExp4Select();
    const p = prep('exp4BarCanvas', 305);
    if (!p) return;
    const { g, w, h } = p;
    const rows = exp4Rows();
    const padL = Math.min(152, Math.max(118, w * 0.34)), padR = 54, padT = 16, padB = 28;
    const plotW = w - padL - padR, plotH = h - padT - padB, rowH = plotH / rows.length;
    const isRecall = exp4Metric === 'recall';
    const xMin = isRecall ? 0 : -40, xMax = isRecall ? 100 : 45;
    const xOf = v => padL + (v - xMin) / (xMax - xMin) * plotW;

    $('exp4LeftTitle').textContent = isRecall
      ? `3-Cued-Ring Recall (Target 321 at 2 s · η=${exp4Eta})`
      : `Jamming Inversion Index (3-Cycle − 321, pp · η=${exp4Eta})`;

    const ticks = isRecall ? [0, 25, 50, 75, 100] : [-40, -20, 0, 20, 40];
    ticks.forEach(t => {
      const x = xOf(t);
      g.beginPath(); g.moveTo(x, padT); g.lineTo(x, h - padB);
      g.strokeStyle = t === 0 && !isRecall ? COL.ink2 : COL.grid;
      g.lineWidth = t === 0 && !isRecall ? 1.4 : 1; g.stroke();
      txt(g, x, h - 12, isRecall ? t + '%' : (t > 0 ? '+' + t : t) + '', COL.muted, 'center', 10, false, true);
    });

    exp4HitBoxes = [];
    const groupCol = { hub: COL.teal, cycle: COL.cobalt, p3: COL.slate, line: COL.verm };
    rows.forEach((r, i) => {
      const y = padT + (i + 0.5) * rowH, sel = r.id === exp4Selected;
      exp4HitBoxes.push({ row: r, y0: y - rowH / 2, y1: y + rowH / 2 });
      if (sel) { g.fillStyle = '#eff8f6'; g.fillRect(2, y - rowH * 0.44, w - 4, rowH * 0.88); }
      txt(g, padL - 9, y, r.label, sel ? COL.ink : COL.ink2, 'right', 11, sel);
      const stat = isRecall ? r.recall321 : r.inversionPP;
      const c = groupCol[r.group] || COL.slate;
      const x0 = xOf(0), xv = xOf(stat.mean), xLo = xOf(stat.lo), xHi = xOf(stat.hi);
      const bh = rowH * 0.46;
      g.fillStyle = sel ? c : c + 'cc';
      if (Math.abs(xv - x0) > 0.5) g.fillRect(Math.min(x0, xv), y - bh / 2, Math.abs(xv - x0), bh);
      g.beginPath(); g.moveTo(xLo, y); g.lineTo(xHi, y);
      g.moveTo(xLo, y - 3.5); g.lineTo(xLo, y + 3.5);
      g.moveTo(xHi, y - 3.5); g.lineTo(xHi, y + 3.5);
      g.strokeStyle = COL.ink; g.lineWidth = 1.25; g.stroke();
      const valStr = isRecall ? stat.mean.toFixed(1) + '%' : (stat.mean > 0 ? '+' : '') + stat.mean.toFixed(1);
      txt(g, w - 6, y, valStr, c, 'right', 10.8, true, true);
    });

    const cur = rows.find(r => r.id === exp4Selected) || rows[0];
    const strictStr = cur.recall321Strict?.mean != null ? `${cur.recall321Strict.mean.toFixed(1)}%` : '—';
    $('exp4Kpis').innerHTML = `
      <div class="kpi"><span>3 Cues Correct (321)</span><strong class="${cur.recall321.mean >= 70 ? 'teal' : cur.recall321.mean <= 30 ? 'verm' : ''}">${cur.recall321.mean.toFixed(1)}%</strong></div>
      <div class="kpi"><span>Strict Hub Vacant</span><strong>${strictStr} (CTMC ${cur.ctmc321 != null ? cur.ctmc321.toFixed(1) + '%' : '—'})</strong></div>
      <div class="kpi"><span>Jamming Inversion</span><strong class="${cur.inversionPP.mean > 10 ? 'verm' : 'teal'}">${cur.inversionPP.mean > 0 ? '+' : ''}${cur.inversionPP.mean.toFixed(1)} pp</strong></div>`;
    $('exp4Hover').textContent = `${cur.label} (${cur.nEdges} edges, η=${cur.eta}): 3-cued recall ${cur.recall321.mean.toFixed(1)}% [95% CI ${cur.recall321.lo.toFixed(1)}–${cur.recall321.hi.toFixed(1)}%] · strict hub-vacant ${strictStr} · inversion ${cur.inversionPP.mean > 0 ? '+' : ''}${cur.inversionPP.mean.toFixed(1)} pp`;
  }

  $('exp4BarCanvas').onclick = e => {
    const y = e.clientY - e.target.getBoundingClientRect().top;
    const hit = exp4HitBoxes.find(b => y >= b.y0 && y <= b.y1);
    if (hit) { exp4Selected = hit.row.id; paintExp4Bars(); }
  };
  $('exp4BarCanvas').onmousemove = e => {
    const y = e.clientY - e.target.getBoundingClientRect().top;
    const hit = exp4HitBoxes.find(b => y >= b.y0 && y <= b.y1);
    if (hit) {
      const r = hit.row, st = r.recall321Strict?.mean != null ? r.recall321Strict.mean.toFixed(1) + '%' : '—';
      $('exp4Hover').textContent = `${r.label} (${r.nEdges} edges): 321 recall ${r.recall321.mean.toFixed(1)}% [CI ${r.recall321.lo.toFixed(1)}–${r.recall321.hi.toFixed(1)}%] · strict ${st} · CTMC ${r.ctmc321?.toFixed(1) || '—'}% · inv ${r.inversionPP.mean > 0 ? '+' : ''}${r.inversionPP.mean.toFixed(1)} pp`;
    }
  };

  function rasterRampRGB(t) {
    let r, gr, b;
    if (t < 0.35) { const u = t / 0.35; r = 248 - u * 95; gr = 250 - u * 4; b = 252 - u * 24; }
    else if (t < 0.72) { const u = (t - 0.35) / 0.37; r = 153 - u * 138; gr = 246 - u * 128; b = 228 - u * 118; }
    else { const u = (t - 0.72) / 0.28; r = 15 - u * 5; gr = 118 - u * 52; b = 110 - u * 18; }
    return [Math.round(r), Math.round(gr), Math.round(b)];
  }
  function getExp4RasterStrips() {
    if (exp4RasterCache) return exp4RasterCache;
    const hr = D.exp4.heroRaster, nT = hr.tMs.length, nA = hr.nAngles;
    const lut = new Uint8ClampedArray(256 * 3);
    for (let v = 0; v < 256; v++) { const [r, gr, b] = rasterRampRGB(v / 255); lut[v * 3] = r; lut[v * 3 + 1] = gr; lut[v * 3 + 2] = b; }
    exp4RasterCache = Array.from({ length: 4 }, (_, m) => {
      const off = document.createElement('canvas'); off.width = nT; off.height = nA;
      const octx = off.getContext('2d'), img = octx.createImageData(nT, nA);
      for (let ti = 0; ti < nT; ti++) {
        const row = hr.ringQ[ti][m];
        for (let ai = 0; ai < nA; ai++) {
          const v = row[nA - 1 - ai], k = (ai * nT + ti) * 4;
          img.data[k] = lut[v * 3]; img.data[k + 1] = lut[v * 3 + 1]; img.data[k + 2] = lut[v * 3 + 2]; img.data[k + 3] = 255;
        }
      }
      octx.putImageData(img, 0, 0);
      return off;
    });
    return exp4RasterCache;
  }

  function paintExp4Raster() {
    const p = prep('exp4RasterCanvas', 288);
    if (!p) return;
    const { g, w, h } = p;
    const hr = D.exp4.heroRaster, strips = getExp4RasterStrips();
    const padL = 52, padR = 14, padT = 30, padB = 34, gap = 6;
    const nRings = 4, nT = hr.tMs.length;
    const plotW = w - padL - padR, trackH = (h - padT - padB - gap * (nRings - 1)) / nRings;
    const xMs = ms => padL + (ms / 500) * plotW;

    // Relay activation ribbon above M0
    txt(g, padL - 7, 13, 'Relay', COL.muted, 'right', 9.5, true);
    (hr.relays || []).forEach(rel => {
      const x0 = xMs(rel.startMs), x1 = xMs(Math.min(500, rel.endMs));
      g.fillStyle = COL.teal; g.fillRect(x0, 5, Math.max(16, x1 - x0), 16);
      txt(g, (x0 + x1) / 2, 13, `0↔${rel.leaf}`, '#ffffff', 'center', 9, true, true);
    });

    const labels = ['M0 Hub', 'M1', 'M2', 'M3'];
    for (let m = 0; m < nRings; m++) {
      const y0 = padT + m * (trackH + gap);
      g.imageSmoothingEnabled = false;
      g.drawImage(strips[m], padL, y0, plotW, trackH);
      g.strokeStyle = COL.axis; g.lineWidth = 1; g.strokeRect(padL, y0, plotW, trackH);
      txt(g, padL - 7, y0 + trackH / 2, labels[m], m === 0 ? COL.teal : COL.ink2, 'right', 10.5, true);

      // Exact checkpoint vertical gold guide at 435 ms
      const chkX = xMs(hr.checkpointMs);
      g.beginPath(); g.moveTo(chkX, y0); g.lineTo(chkX, y0 + trackH);
      g.strokeStyle = 'rgba(143,94,10,0.65)'; g.lineWidth = 1.1; g.stroke();

      // Exact dashed target cues on cued rings M1-M3 (307.8°, 252.2°, 158.3°)
      if (m > 0) {
        const ty = y0 + trackH * (1 - hr.targetDeg[m] / 360);
        g.setLineDash([4, 3]); g.beginPath(); g.moveTo(padL, ty); g.lineTo(padL + plotW, ty);
        g.strokeStyle = COL.verm; g.lineWidth = 1.35; g.stroke(); g.setLineDash([]);
      }
    }

    // Time ticks + axis title + colorbar
    const axisY = h - padB;
    [0, 100, 200, 300, 400, 500].forEach(ms => {
      const x = xMs(ms);
      g.beginPath(); g.moveTo(x, axisY); g.lineTo(x, axisY + 4); g.strokeStyle = COL.axis; g.stroke();
      txt(g, x, axisY + 13, ms + '', COL.muted, ms === 500 ? 'right' : 'center', 9.5, false, true);
    });
    txt(g, padL, h - 7, 'Time (ms) · Phase 0–360° ↑', COL.muted, 'left', 9.5);
    drawColorbar(g, w - 120, h - 11, 56, 7, t => { const [r, gr, b] = rasterRampRGB(t); return `rgb(${r},${gr},${b})`; }, '0', hr.rmax.toFixed(2));

    const curMs = hr.tMs[exp4Idx], cx = xMs(curMs);
    g.beginPath(); g.moveTo(cx, padT - 2); g.lineTo(cx, axisY + 2);
    g.strokeStyle = COL.ink; g.lineWidth = 1.6; g.stroke();

    $('exp4Out').textContent = curMs.toFixed(0) + ' ms';
    $('exp4Scrub').setAttribute('aria-valuetext', curMs.toFixed(0) + ' ms');
    const ph = hr.phasesDeg[exp4Idx];
    const angErr = (a, b) => Math.abs(((a - b + 540) % 360) - 180);
    const e1 = angErr(ph[1], hr.targetDeg[1]), e2 = angErr(ph[2], hr.targetDeg[2]), e3 = angErr(ph[3], hr.targetDeg[3]);
    const note = curMs < 75 ? `Relay 0↔3 moving M3 to Hub`
      : curMs < 245 ? `M3 regrows supercritical noise bump (M1 err ${e1.toFixed(0)}°)`
      : curMs < 430 ? `Relays 0↔1 & 0↔3 finishing (errs ${e1.toFixed(0)}°, ${e2.toFixed(0)}°, ${e3.toFixed(0)}°)`
      : `Aligned at ${curMs.toFixed(0)} ms (errs ${e1.toFixed(1)}°, ${e2.toFixed(1)}°, ${e3.toFixed(1)}°; hub occupied)`;
    $('exp4TimeLabel').textContent = `t = ${curMs.toFixed(0)} ms · ${note}`;
  }

  $('exp4Eta05').onclick = () => { exp4Eta = 0.05; setPressed(['exp4Eta05', 'exp4Eta15'], 'exp4Eta05'); paintExp4Bars(); };
  $('exp4Eta15').onclick = () => { exp4Eta = 0.15; setPressed(['exp4Eta05', 'exp4Eta15'], 'exp4Eta15'); paintExp4Bars(); };
  $('exp4MetricRecall').onclick = () => { exp4Metric = 'recall'; setPressed(['exp4MetricRecall', 'exp4MetricInv'], 'exp4MetricRecall'); paintExp4Bars(); };
  $('exp4MetricInv').onclick = () => { exp4Metric = 'inv'; setPressed(['exp4MetricRecall', 'exp4MetricInv'], 'exp4MetricInv'); paintExp4Bars(); };
  $('exp4Scrub').oninput = e => { exp4Idx = Math.round(+e.target.value / 5); paintExp4Raster(); };
  $('exp4Play').onclick = () => {
    exp4Playing = !exp4Playing;
    $('exp4Play').textContent = exp4Playing ? '⏸ Pause' : '▶ Play';
    if (exp4Playing) {
      if (exp4Idx >= D.exp4.heroRaster.tMs.length - 1) exp4Idx = 0;
      exp4Timer = setInterval(() => {
        exp4Idx++;
        if (exp4Idx >= D.exp4.heroRaster.tMs.length) { exp4Idx = D.exp4.heroRaster.tMs.length - 1; clearInterval(exp4Timer); exp4Playing = false; $('exp4Play').textContent = '▶ Play'; }
        $('exp4Scrub').value = exp4Idx * 5;
        paintExp4Raster();
      }, 40);
    } else clearInterval(exp4Timer);
  };

  /* =========================================================================
   * 2. CHAPTER 2: LIVE engine.js PHASE REGIME + REAL OPTOTAGGED MOUSE V1 + 6A/FPR
   * ========================================================================= */
  let exp6RightMode = 'ood', exp6Subset = 'all', exp6AlignedCache = new Map(), exp6HoverTargets = [];

  function getAlignedRun(gVal, cont) {
    const key = gVal.toFixed(2) + '_' + (cont ? '1' : '0');
    if (!exp6AlignedCache.has(key)) {
      exp6AlignedCache.set(key, B.simulate({ world: 'conflict', count: 1, split: 0.5, angle: 0, recurrent: gVal, noise: 0, drive: 0, seed: 1 }, { continuum: cont }).frames.at(-1).rings[0]);
    }
    return exp6AlignedCache.get(key);
  }

  function paintExp6Live() {
    const gVal = +$('exp6Gain').value, ang = +$('exp6Angle').value, cont = $('exp6Continuum').checked;
    $('exp6GainOut').textContent = gVal.toFixed(2);
    $('exp6AngleOut').textContent = ang + '°';

    const reg = B.regime({ recurrent: gVal }, cont);
    const pill = $('exp6RegimePill');
    pill.textContent = `${reg.label} · gc=${reg.gc.toFixed(2)}`;
    pill.className = 'regime-pill' + (reg.state === 'memory' ? ' memory' : '');

    const f0 = getAlignedRun(gVal, cont);
    const f1 = ang === 0 ? f0 : B.simulate({ world: 'conflict', count: 1, split: 0.5, angle: ang, recurrent: gVal, noise: 0, drive: 0, seed: 1 }, { continuum: cont }).frames.at(-1).rings[0];
    const massDrop = f0.mass > 1e-6 ? 100 * (f1.mass - f0.mass) / f0.mass : 0;
    const peakDrop = f0.peak > 1e-6 ? 100 * (f1.peak - f0.peak) / f0.peak : 0;

    const p = prep('exp6LiveCanvas', 215);
    if (!p) return;
    const { g, w, h } = p;
    const padL = 44, padR = 14, padT = 18, padB = 28, plotW = w - padL - padR, plotH = h - padT - padB;
    const yMax = Math.max(12, f0.peak * 1.16, f1.peak * 1.16);
    const xOf = deg => padL + (deg + 180) / 360 * plotW;
    const yOf = val => padT + plotH * (1 - val / yMax);

    [0, 0.5, 1].forEach(frac => {
      const y = padT + plotH * (1 - frac);
      g.beginPath(); g.moveTo(padL, y); g.lineTo(w - padR, y); g.strokeStyle = COL.grid; g.stroke();
      txt(g, padL - 6, y, Math.round(yMax * frac) + '', COL.muted, 'right', 9.5, false, true);
    });
    [-180, -90, 0, 90, 180].forEach(d => txt(g, xOf(d), h - 10, d + '°', COL.muted, 'center', 9.5, false, true));

    g.setLineDash([4, 3]); g.beginPath();
    for (let i = 0; i < B.N; i++) i ? g.lineTo(xOf(B.X[i]), yOf(f0.rate[i])) : g.moveTo(xOf(B.X[i]), yOf(f0.rate[i]));
    g.strokeStyle = COL.slate; g.lineWidth = 1.5; g.stroke(); g.setLineDash([]);

    const col = reg.state === 'memory' ? COL.verm : COL.teal;
    g.beginPath(); g.moveTo(xOf(B.X[0]), yOf(0));
    for (let i = 0; i < B.N; i++) g.lineTo(xOf(B.X[i]), yOf(f1.rate[i]));
    g.lineTo(xOf(B.X[B.N - 1]), yOf(0)); g.closePath();
    g.fillStyle = reg.state === 'memory' ? 'rgba(181,72,34,0.14)' : 'rgba(15,118,110,0.14)';
    g.fill();
    g.beginPath();
    for (let i = 0; i < B.N; i++) i ? g.lineTo(xOf(B.X[i]), yOf(f1.rate[i])) : g.moveTo(xOf(B.X[i]), yOf(f1.rate[i]));
    g.strokeStyle = col; g.lineWidth = 2.2; g.stroke();

    [0, ang].forEach((d, idx) => {
      g.beginPath(); g.moveTo(xOf(d), padT); g.lineTo(xOf(d), padT + 8);
      g.strokeStyle = idx === 0 ? COL.cobalt : COL.ochre; g.lineWidth = 2.2; g.stroke();
    });
    txt(g, padL + 4, 9, `Model rate · ${cont ? 'Continuum Δθ=2°' : 'Discrete'} · Dashed=0° · Solid=${ang}°`, COL.muted, 'left', 9.8);

    $('exp6LiveKpis').innerHTML = `
      <div class="kpi"><span>Radial Mass Δ</span><strong class="${massDrop < -15 ? 'teal' : 'verm'}">${massDrop.toFixed(1)}%</strong></div>
      <div class="kpi"><span>Peak Rate Δ</span><strong class="${peakDrop < -25 ? 'teal' : 'verm'}">${peakDrop.toFixed(1)}%</strong></div>
      <div class="kpi"><span>Order R</span><strong>${f1.order.toFixed(3)}</strong></div>`;
  }

  function drawShape(g, shape, x, y, r, col) {
    g.fillStyle = col; g.beginPath();
    if (shape === 'dot') g.arc(x, y, r, 0, Math.PI * 2);
    else if (shape === 'diamond') { g.moveTo(x, y - r); g.lineTo(x + r, y); g.lineTo(x, y + r); g.lineTo(x - r, y); g.closePath(); }
    else if (shape === 'square') g.rect(x - r * 0.85, y - r * 0.85, r * 1.7, r * 1.7);
    else { g.moveTo(x, y - r); g.lineTo(x + r, y + r * 0.85); g.lineTo(x - r, y + r * 0.85); g.closePath(); }
    g.fill();
    if (shape === 'dot') { g.strokeStyle = '#ffffff'; g.lineWidth = 1.4; g.stroke(); }
  }

  function paintExp6Real() {
    const p = prep('exp6RealCanvas', 238);
    if (!p) return;
    const { g, w, h } = p;
    const d6b = D.exp6.exp6b, d6a = D.exp6.exp6a;
    $('exp6SubsetToggle').hidden = exp6RightMode !== 'ood';
    exp6HoverTargets = [];

    if (exp6RightMode === 'ood') {
      $('exp6RightTitle').textContent = exp6Subset === 'all'
        ? 'Real Optotagged Mouse VISp · Cross-Contrast OOD (c ≥ 0.08)'
        : 'Real Optotagged Mouse VISp · Exact c = 1 Spike-Matched';
      const targets = [
        { k: 'dots', label: 'Dot motion' }, { k: 'shuffled', label: 'Shuffled movie' },
        { k: 'coherent', label: 'Coherent movie' }, { k: 'flash', label: 'Full-field flash' }, { k: 'blank', label: 'Spontaneous' }
      ];
      const scores = [
        { k: 'residual', label: 'Subspace residual (n=5)', col: COL.teal, shape: 'dot', r: 6 },
        { k: 'entropy', label: 'Decoder entropy (n=5)', col: COL.cobalt, shape: 'diamond', r: 5.2 },
        { k: 'low_broad_E/tag_PV', label: 'Low E / tag PV+ (n=2)', col: COL.verm, shape: 'square', r: 4.8 },
        { k: 'low_E', label: 'Low raw E (n=5)', col: '#94a3b8', shape: 'tri', r: 4.6 }
      ];
      $('exp6Legend').innerHTML = scores.map(sc => `<span><i class="${sc.shape}" style="background:${sc.col};color:${sc.col}"></i>${sc.label}</span>`).join('');

      const padL = 108, padR = 56, padT = 12, padB = 26, plotW = w - padL - padR, plotH = h - padT - padB;
      const xOf = v => padL + (v - 0.2) / 0.85 * plotW;

      [0.25, 0.5, 0.75, 1.0].forEach(t => {
        const x = xOf(t);
        g.beginPath(); g.moveTo(x, padT); g.lineTo(x, h - padB);
        g.strokeStyle = t === 0.5 ? COL.ink2 : COL.grid;
        if (t === 0.5) g.setLineDash([3, 3]);
        g.stroke(); g.setLineDash([]);
        txt(g, x, h - 10, t.toFixed(2), COL.muted, 'center', 9.5, false, true);
      });

      const rowH = plotH / targets.length;
      let resDots = null, pvDots = null;
      targets.forEach((tg, i) => {
        const y = padT + (i + 0.5) * rowH;
        g.beginPath(); g.moveTo(padL, y); g.lineTo(w - padR, y); g.strokeStyle = '#f1f5f9'; g.stroke();
        txt(g, padL - 9, y, tg.label, COL.ink, 'right', 10.8, true);

        const rowVals = {};
        let bestRes = null;
        scores.forEach(sc => {
          const rec = d6b.ood.find(r => r.target === tg.k && r.subset === exp6Subset && r.score === sc.k);
          if (!rec || rec.auroc == null) return;
          rowVals[sc.k] = rec;
          if (sc.k === 'residual') bestRes = rec.auroc;
          if (tg.k === 'dots' && sc.k === 'residual') resDots = rec;
          if (tg.k === 'dots' && sc.k === 'low_broad_E/tag_PV') pvDots = rec;
          drawShape(g, sc.shape, xOf(rec.auroc), y, sc.r, sc.col);
        });
        exp6HoverTargets.push({ y0: y - rowH / 2, y1: y + rowH / 2, label: tg.label, vals: rowVals });
        txt(g, w - 6, y, bestRes != null ? bestRes.toFixed(3) : 'n/a', bestRes != null ? COL.teal : COL.muted, 'right', 10.5, true, true);
      });

      const same = d6b.samePvDotsMatched || {};
      $('exp6RealKpis').innerHTML = `
        <div class="kpi"><span>Dot Motion Residual (n=${resDots?.nSessions || 5})</span><strong class="teal">${resDots ? resDots.auroc.toFixed(3) : '—'} AUROC</strong></div>
        <div class="kpi"><span>Same-2 PV Sessions (c=1)</span><strong class="teal">${same.residual?.toFixed(3) || '0.980'} vs ${same['low_broad_E/tag_PV']?.toFixed(3) || '0.337'}</strong></div>
        <div class="kpi"><span>Subspace Contrast CV</span><strong class="teal">${d6b.driftCV.projection_fraction?.toFixed(3) || '0.020'} (5–8× flat)</strong></div>`;
      $('exp6Hover').textContent = exp6Subset === 'all'
        ? 'Hover any stimulus row for exact AUROCs. Reference = held-out gratings (c ≥ 0.08).'
        : 'Exact c=1 spike-matched controls are defined for dot motion & movies (flash/spontaneous have no c=1 grating match).';
    } else if (exp6RightMode === 'contrast') {
      $('exp6RightTitle').textContent = 'Optotagged Mouse VISp · 9-Contrast Rates (Hz)';
      const c = d6b.counts;
      const pops = [
        { k: 'tag_PV', label: `PV+ (${c.tag_PV})`, col: COL.teal },
        { k: 'tag_SOM', label: `SOM+ (${c.tag_SOM})`, col: COL.cobalt },
        { k: 'broad_E', label: `Broad-E (${c.broad_E})`, col: COL.ink },
        { k: 'tag_VIP', label: `VIP+ (${c.tag_VIP})`, col: COL.ochre }
      ];
      $('exp6Legend').innerHTML = pops.map(pop => `<span><i class="dot" style="background:${pop.col}"></i>${pop.label}</span>`).join('');
      const cs = d6b.contrasts;
      const padL = 44, padR = 16, padT = 12, padB = 28, plotW = w - padL - padR, plotH = h - padT - padB;
      const xOf = i => padL + i / (cs.length - 1) * plotW;
      const yOf = v => padT + plotH * (1 - v / 16.5);

      [0, 4, 8, 12, 16].forEach(v => {
        g.beginPath(); g.moveTo(padL, yOf(v)); g.lineTo(w - padR, yOf(v)); g.strokeStyle = COL.grid; g.stroke();
        txt(g, padL - 6, yOf(v), v + ' Hz', COL.muted, 'right', 9.5, false, true);
      });
      cs.forEach((cv, i) => txt(g, xOf(i), h - 10, cv < 0.1 ? cv.toFixed(2).slice(1) : cv + '', COL.muted, 'center', 8.8, false, true));

      pops.forEach(pop => {
        const arr = d6b.curves[pop.k] || [];
        g.beginPath(); arr.forEach((pt, i) => i ? g.lineTo(xOf(i), yOf(pt.rateHz)) : g.moveTo(xOf(i), yOf(pt.rateHz)));
        g.strokeStyle = pop.col; g.lineWidth = 2.1; g.stroke();
        arr.forEach((pt, i) => { g.fillStyle = pop.col; g.beginPath(); g.arc(xOf(i), yOf(pt.rateHz), 3.3, 0, Math.PI * 2); g.fill(); });
      });

      const f1 = d6b.pvFits[0], f2 = d6b.pvFits[1];
      $('exp6RealKpis').innerHTML = `
        <div class="kpi"><span>PV+ Linear vs Quad (n=${f1.nPV})</span><strong class="teal">${f1.linearRmse} vs ${f1.quadraticRmse} Hz</strong></div>
        <div class="kpi"><span>PV+ Linear vs Quad (n=${f2.nPV})</span><strong class="teal">${f2.linearRmse} vs ${f2.quadraticRmse} Hz</strong></div>
        <div class="kpi"><span>Linear PV Advantage</span><strong class="teal">−48% RMSE</strong></div>`;
      $('exp6Hover').textContent = '9 uneven display contrasts (0.01 to 1.0, equally spaced index axis). Linear PV beats quadratic PV across both measurable Pvalb sessions.';
    } else {
      // 6A Rings (100x contrast TPR) + 6B Contrast-Stratified FPR calibration
      $('exp6RightTitle').textContent = 'Exp 6A (100× Contrast Rings) & Exp 6B FPR Calibration';
      $('exp6Legend').innerHTML = `<span><i class="dot" style="background:${COL.verm}"></i>Scalar Total E/PV</span><span><i class="dot" style="background:${COL.cobalt}"></i>1st-Harmonic E/PV</span><span><i class="dot" style="background:${COL.teal}"></i>E Coherence / 6B FPR</span>`;
      const halfW = w / 2;
      // Left subpanel: Exp 6A linear model TPR @ 5% FPR
      const lin = d6a.filter(r => r.model === 'linear');
      const items6a = [
        { label: 'Scalar E/PV', val: lin.find(r => r.detector === 'epv')?.tprPct || 0, col: COL.verm },
        { label: '1st-Harm E/PV', val: lin.find(r => r.detector === 'harmonic_epv')?.tprPct || 0, col: COL.cobalt },
        { label: 'E Coherence', val: lin.find(r => r.detector === 'one_minus_R1')?.tprPct || 0, col: COL.teal }
      ];
      txt(g, 6, 10, '6A Linear Ring TPR @ 5% FPR', COL.ink, 'left', 10.2, true);
      const lx0 = Math.min(86, Math.max(66, Math.round(halfW * 0.40))), lx1 = halfW - 38;
      const x6a = v => lx0 + v / 100 * (lx1 - lx0);
      [0, 50, 76.25, 100].forEach(t => {
        g.beginPath(); g.moveTo(x6a(t), 28); g.lineTo(x6a(t), h - 24);
        g.strokeStyle = t === 76.25 ? COL.verm : COL.grid;
        if (t === 76.25) g.setLineDash([3, 2]);
        g.stroke(); g.setLineDash([]);
        if (t !== 76.25) txt(g, x6a(t), h - 10, t + '%', COL.muted, 'center', 9, false, true);
      });
      txt(g, x6a(76.25) - 3, 24, '76% ceil', COL.verm, 'right', 8.5, true, true);
      items6a.forEach((it, i) => {
        const y = 58 + i * 52;
        txt(g, lx0 - 6, y, it.label, COL.ink2, 'right', 9.6, true);
        g.fillStyle = it.col; g.fillRect(lx0, y - 9, Math.max(2, x6a(it.val) - lx0), 18);
        txt(g, halfW - 4, y, it.val.toFixed(1) + '%', it.col, 'right', 9.6, true, true);
      });

      // Right subpanel: Exp 6B contrast-stratified FPR
      const rx0 = halfW + 38, rx1 = w - 14, ry0 = 26, ry1 = h - 28;
      const fprs = d6b.fprByContrast;
      txt(g, halfW + 8, 10, '6B Residual Held-Out FPR by Contrast', COL.ink, 'left', 10.2, true);
      const xF = i => rx0 + i / Math.max(1, fprs.length - 1) * (rx1 - rx0);
      const yF = v => ry1 - v / 16 * (ry1 - ry0);
      [0, 5, 10, 15].forEach(v => {
        g.beginPath(); g.moveTo(rx0, yF(v)); g.lineTo(rx1, yF(v));
        g.strokeStyle = v === 5 ? COL.ink2 : COL.grid;
        if (v === 5) g.setLineDash([3, 3]);
        g.stroke(); g.setLineDash([]);
        txt(g, rx0 - 5, yF(v), v + '%', COL.muted, 'right', 9, false, true);
      });
      g.beginPath(); fprs.forEach((pt, i) => i ? g.lineTo(xF(i), yF(pt.fprPct)) : g.moveTo(xF(i), yF(pt.fprPct)));
      g.strokeStyle = COL.teal; g.lineWidth = 2.1; g.stroke();
      fprs.forEach((pt, i) => {
        g.fillStyle = COL.teal; g.beginPath(); g.arc(xF(i), yF(pt.fprPct), 3.4, 0, Math.PI * 2); g.fill();
        txt(g, xF(i), h - 10, pt.contrast + '', COL.muted, 'center', 8.8, false, true);
      });
      $('exp6RealKpis').innerHTML = `
        <div class="kpi"><span>6A Scalar vs Harm E/PV</span><strong class="teal">5.55% → 73.4%</strong></div>
        <div class="kpi"><span>6B FPR at Low c=0.08</span><strong class="verm">${fprs[0]?.fprPct.toFixed(1)}%</strong></div>
        <div class="kpi"><span>6B FPR at High c=1.0</span><strong class="teal">${fprs.at(-1)?.fprPct.toFixed(1)}% (5.0% avg)</strong></div>`;
      $('exp6Hover').textContent = 'Left: 100×-contrast linear ring (4-class ceiling 76.25%). Right: pooled 5% threshold yields 13.3% FPR at c=0.08 → variance stabilization needed.';
    }
  }

  $('exp6RealCanvas').onmousemove = e => {
    if (exp6RightMode !== 'ood') return;
    const y = e.clientY - e.target.getBoundingClientRect().top;
    const hit = exp6HoverTargets.find(t => y >= t.y0 && y <= t.y1);
    if (!hit) return;
    const fmtRec = (k, lbl) => hit.vals[k] ? `${lbl}: ${hit.vals[k].auroc.toFixed(3)} (n=${hit.vals[k].nSessions})` : `${lbl}: n/a`;
    $('exp6Hover').textContent = `${hit.label} — ${fmtRec('residual', 'Residual')} · ${fmtRec('entropy', 'Entropy')} · ${fmtRec('low_broad_E/tag_PV', 'Low E/PV+')} · ${fmtRec('low_E', 'Raw E')}`;
  };

  $('exp6Gain').oninput = paintExp6Live;
  $('exp6Angle').oninput = paintExp6Live;
  $('exp6Continuum').onchange = paintExp6Live;
  $('exp6ViewOod').onclick = () => { exp6RightMode = 'ood'; setPressed(['exp6ViewOod', 'exp6ViewContrast', 'exp6View6AFpr'], 'exp6ViewOod'); paintExp6Real(); };
  $('exp6ViewContrast').onclick = () => { exp6RightMode = 'contrast'; setPressed(['exp6ViewOod', 'exp6ViewContrast', 'exp6View6AFpr'], 'exp6ViewContrast'); paintExp6Real(); };
  $('exp6View6AFpr').onclick = () => { exp6RightMode = 'fpr'; setPressed(['exp6ViewOod', 'exp6ViewContrast', 'exp6View6AFpr'], 'exp6View6AFpr'); paintExp6Real(); };
  $('exp6SubAll').onclick = () => { exp6Subset = 'all'; setPressed(['exp6SubAll', 'exp6SubMatched'], 'exp6SubAll'); paintExp6Real(); };
  $('exp6SubMatched').onclick = () => { exp6Subset = 'exact_contrast=1+spikes'; setPressed(['exp6SubAll', 'exp6SubMatched'], 'exp6SubMatched'); paintExp6Real(); };

  /* =========================================================================
   * 3. CHAPTER 3: TASK LAB 2.0 LIVE POLAR RING & PETER-WEYL IRREPS
   * ========================================================================= */
  let tlArm = 'intact', tlMode = 'dir', tlTrial = 0;

  function paintTaskLab() {
    const row = REF.rows[tlTrial];
    const simRun = tlArm === 'intact' ? R.sim(row, REF.noise, false)
      : tlArm === 'cut' ? R.sim(row, REF.noise, true)
      : R.simUniform(row, REF.noise);
    const snap = simRun.frames[R.readIndex].rings[0];
    const pred = R.predict(REF.weights, snap.rate);
    const ev = R.evaluate(pred, row.angle);
    const col = tlArm === 'intact' ? COL.teal : tlArm === 'cut' ? COL.ochre : COL.verm;

    $('tlRingTitle').textContent = `12 τ Snapshot · Trial ${tlTrial + 1} · Cue ${row.angle > 0 ? '+' : ''}${row.angle}° (Gate ${row.targetGate})`;
    $('tlRingMass').textContent = `Mass = ${snap.mass.toFixed(1)} (shared log scale)`;
    $('tlTrialMeta').textContent = tlMode === 'dir'
      ? `Trial ${tlTrial + 1} / 24 · Error ${ev.error.toFixed(1)}°`
      : `Trial ${tlTrial + 1} / 24 · Gate ${pred.gate || '—'} (${ev.correct === 1 ? 'Correct' : 'Incorrect'})`;

    const p = prep('tlPolarCanvas', 278);
    if (p) {
      const { g, w, h } = p;
      const cx = w / 2, cy = h / 2, R0 = 48, R1 = Math.min(w, h) * 0.40;
      const pt = (deg, r) => [cx + r * Math.cos(deg * Math.PI / 180), cy - r * Math.sin(deg * Math.PI / 180)];

      if (tlMode === 'gate') {
        for (let q = 0; q < 4; q++) {
          const letter = q % 2 ? 'B' : 'A', on = pred.gate === letter;
          g.beginPath(); g.arc(cx, cy, R1 + 11, -(q + 1) * Math.PI / 2 + 0.04, -q * Math.PI / 2 - 0.04);
          g.strokeStyle = on ? col : '#e2e8f0'; g.lineWidth = 10; g.stroke();
          txt(g, ...pt(45 + q * 90, R1 + 11), letter, on ? '#ffffff' : COL.muted, 'center', 9.5, true);
        }
      }
      [R0, R0 + (R1 - R0) * 0.5, R1].forEach(r => { g.beginPath(); g.arc(cx, cy, r, 0, Math.PI * 2); g.strokeStyle = COL.grid; g.stroke(); });
      [0, 90, 180, -90].forEach(d => {
        g.beginPath(); g.moveTo(...pt(d, R0)); g.lineTo(...pt(d, R1)); g.strokeStyle = COL.grid; g.stroke();
        if (tlMode === 'dir') txt(g, ...pt(d, R1 + 14), d + '°', COL.muted, 'center', 10, false, true);
      });

      g.beginPath();
      for (let i = 0; i < B.N; i++) {
        const rr = R0 + Math.min(R1 - R0, (R1 - R0) * Math.log1p(snap.rate[i]) / Math.log(83.15));
        const [x, y] = pt(B.X[i], rr);
        i ? g.lineTo(x, y) : g.moveTo(x, y);
      }
      g.closePath();
      g.fillStyle = tlArm === 'intact' ? 'rgba(15,118,110,0.14)' : tlArm === 'cut' ? 'rgba(143,94,10,0.16)' : 'rgba(181,72,34,0.16)';
      g.fill(); g.strokeStyle = col; g.lineWidth = 1.6; g.stroke();

      g.setLineDash([4, 3]); g.beginPath(); g.moveTo(...pt(row.angle, R0)); g.lineTo(...pt(row.angle, R1 + 6));
      g.strokeStyle = COL.ochre; g.lineWidth = 1.6; g.stroke(); g.setLineDash([]);
      const [dx, dy] = pt(row.angle, R1 + 4);
      g.save(); g.translate(dx, dy); g.rotate(Math.PI / 4); g.fillStyle = COL.ochre; g.fillRect(-4, -4, 8, 8); g.restore();

      if (tlMode === 'dir' && pred.angle != null) {
        g.beginPath(); g.moveTo(...pt(pred.angle, R0 * 0.72)); g.lineTo(...pt(pred.angle, R1 * 0.96));
        g.strokeStyle = col; g.lineWidth = 2.4; g.stroke();
        g.fillStyle = col; g.beginPath(); g.arc(...pt(pred.angle, R1 * 0.96), 4, 0, Math.PI * 2); g.fill();
      }
      g.fillStyle = '#ffffff'; g.beginPath(); g.arc(cx, cy, R0 - 6, 0, Math.PI * 2); g.fill();
      txt(g, cx, cy - 6, tlMode === 'gate' ? (pred.gate || '—') : (pred.angle == null ? '—' : pred.angle.toFixed(1) + '°'), col, 'center', tlMode === 'gate' ? 24 : 16, true, true);
      txt(g, cx, cy + 14, tlMode === 'gate' ? 'PREDICTED GATE' : 'ESTIMATE', COL.muted, 'center', 9, true);
      txt(g, 8, h - 9, 'Radial scale: log(1 + rate), 0–82', COL.muted, 'left', 9, false, true);
    }

    const pb = prep('tlBarCanvas', 175);
    if (pb) {
      const { g, w, h } = pb;
      const sc = REF.scores;
      const bars = [
        { label: 'Intact (trained)', err: sc.intact.error, acc: sc.intact.accuracy * 100, col: COL.teal },
        { label: 'SO(2) Fourier ridge (cut)', err: sc.equivariant.error, acc: sc.equivariant.accuracy * 100, col: COL.cobalt },
        { label: 'Feedback off (same w)', err: sc.cut.error, acc: sc.cut.accuracy * 100, col: COL.ochre },
        { label: 'Unconstrained refit (cut)', err: sc.refit.error, acc: sc.refit.accuracy * 100, col: COL.slate },
        { label: 'Uniform drive (+8)', err: sc.uniform.error, acc: sc.uniform.accuracy * 100, col: COL.verm }
      ];
      const padL = Math.min(156, Math.max(108, w * 0.36)), padR = 46, padT = 10, padB = 22, plotW = w - padL - padR, rowH = (h - padT - padB) / bars.length;
      const isDir = tlMode === 'dir';
      const xOf = v => padL + v / 100 * plotW;

      [0, 50, 100].forEach(t => {
        g.beginPath(); g.moveTo(xOf(t), padT); g.lineTo(xOf(t), h - padB); g.strokeStyle = COL.grid; g.stroke();
        txt(g, xOf(t), h - 9, isDir ? t + '°' : t + '%', COL.muted, 'center', 9.5, false, true);
      });
      bars.forEach((b, i) => {
        const y = padT + (i + 0.5) * rowH, val = isDir ? b.err : b.acc;
        txt(g, padL - 7, y, b.label, COL.ink2, 'right', 10, i === 0 || i === 1 || i === 4);
        g.fillStyle = b.col; g.fillRect(padL, y - rowH * 0.28, Math.max(0, xOf(val) - padL), rowH * 0.56);
        txt(g, w - 5, y, isDir ? val.toFixed(1) + '°' : val.toFixed(0) + '%', b.col, 'right', 10.2, true, true);
      });
    }

    const al = REF.irreps.alignment;
    const card = (id, title, a) => `
      <div class="irrep-card ${tlArm === id ? 'active' : ''}">
        <h5>${title}</h5>
        <div class="irrep-bar-row">k=1 Dipole <b>${a.k1.toFixed(2)}</b><div class="bar-track"><i style="width:${Math.max(0, a.k1 * 100).toFixed(0)}%"></i></div></div>
        <div class="irrep-bar-row">k=2 Quadrupole <b>${a.k2.toFixed(2)}</b><div class="bar-track k2"><i style="width:${Math.max(0, a.k2 * 100).toFixed(0)}%"></i></div></div>
      </div>`;
    $('tlIrrepCards').innerHTML = card('intact', 'Intact Ring', al.intact) + card('cut', 'Feedback Off', al.cut) + card('uniform', 'Uniform Drive', al.uniform);
  }

  $('tlArmIntact').onclick = () => { tlArm = 'intact'; setPressed(['tlArmIntact', 'tlArmCut', 'tlArmUniform'], 'tlArmIntact'); paintTaskLab(); };
  $('tlArmCut').onclick = () => { tlArm = 'cut'; setPressed(['tlArmIntact', 'tlArmCut', 'tlArmUniform'], 'tlArmCut'); paintTaskLab(); };
  $('tlArmUniform').onclick = () => { tlArm = 'uniform'; setPressed(['tlArmIntact', 'tlArmCut', 'tlArmUniform'], 'tlArmUniform'); paintTaskLab(); };
  $('tlModeDir').onclick = () => { tlMode = 'dir'; setPressed(['tlModeDir', 'tlModeGate'], 'tlModeDir'); paintTaskLab(); };
  $('tlModeGate').onclick = () => { tlMode = 'gate'; setPressed(['tlModeDir', 'tlModeGate'], 'tlModeGate'); paintTaskLab(); };
  $('tlPrev').onclick = () => { tlTrial = (tlTrial + 23) % 24; paintTaskLab(); };
  $('tlNext').onclick = () => { tlTrial = (tlTrial + 1) % 24; paintTaskLab(); };

  /* =========================================================================
   * 4. CHAPTER 4: EXP 5 LAG-CURVE TRIAD (Poisson likelihood_rad2 + VISp psth_replay)
   * ========================================================================= */
  let exp5Regime = 'high', exp5Brain = 'foraging', exp5RealGeom = null;

  function paintExp5() {
    const ps = prep('exp5SynthCanvas', 255);
    if (ps) {
      const { g, w, h } = ps;
      const lags = D.exp5.synthLags;
      const isHigh = exp5Regime === 'high';
      const mechs = [
        { k: 'time_clock_1/u', title: '1. Pure Clock', sub: isHigh ? '20/240: 0.34→0.18' : 'Poisson: fit as sweep' },
        { k: 'precision_1/u', title: '2. Precision 1/u', sub: isHigh ? 'Q5/Q1 = 0.42×' : 'Spurious 0.683 dip' },
        { k: 'underdamped_sweep_+u', title: '3. Sweep (+u)', sub: isHigh ? '100 ms peak' : 'Attenuated 3×' }
      ];
      $('exp5LeftTitle').textContent = isHigh
        ? 'Synthetic Triad · 33.6 spk/split (Population Vector vs Exact)'
        : 'Synthetic Triad · 3.36 spk/split (Trained Poisson Decoder)';
      const subW = w / 3;
      mechs.forEach((m, idx) => {
        const x0 = idx * subW + 36, x1 = (idx + 1) * subW - 8, y0 = 32, y1 = h - 36;
        const dat = D.exp5.synth[exp5Regime][m.k];
        const q1Arr = isHigh ? dat.q1Dec : dat.q1Pois;
        const q5Arr = isHigh ? dat.q5Dec : dat.q5Pois;
        const allVals = [...q1Arr, ...q5Arr, ...(isHigh ? [...dat.q1Exact, ...dat.q5Exact] : [])].filter(v => v != null);
        const yMin = Math.min(0, ...allVals) * 1.15;
        const yMax = Math.max(0.045, ...allVals) * 1.12;
        const xOf = lag => x0 + (lag - 20) / 220 * (x1 - x0);
        const yOf = val => y1 - (val - yMin) / (yMax - yMin) * (y1 - y0);

        txt(g, (x0 + x1) / 2, 11, m.title, COL.ink, 'center', 10.5, true);
        txt(g, (x0 + x1) / 2, 23, m.sub, isHigh ? COL.teal : COL.verm, 'center', 9, true, true);
        g.strokeStyle = COL.grid; g.lineWidth = 1; g.strokeRect(x0, y0, x1 - x0, y1 - y0);
        if (yMin < 0) { g.beginPath(); g.moveTo(x0, yOf(0)); g.lineTo(x1, yOf(0)); g.strokeStyle = COL.axis; g.stroke(); }
        [20, 120, 240].forEach(l => txt(g, xOf(l), y1 + 11, l + '', COL.muted, 'center', 8.8, false, true));
        txt(g, x0 - 4, y0 + 3, yMax.toFixed(2), COL.muted, 'right', 8.5, false, true);
        txt(g, x0 - 4, yOf(0), '0', COL.muted, 'right', 8.5, false, true);

        const drawLine = (vals, col, dash) => {
          if (dash) g.setLineDash([3, 3]);
          g.beginPath();
          vals.forEach((v, i) => { if (v != null) i ? g.lineTo(xOf(lags[i]), yOf(v)) : g.moveTo(xOf(lags[i]), yOf(v)); });
          g.strokeStyle = col; g.lineWidth = dash ? 1.1 : 2; g.stroke(); g.setLineDash([]);
          if (!dash) vals.forEach((v, i) => { if (v != null) { g.fillStyle = col; g.beginPath(); g.arc(xOf(lags[i]), yOf(v), 2.4, 0, Math.PI * 2); g.fill(); } });
        };
        if (isHigh) { drawLine(dat.q1Exact, COL.verm + '99', true); drawLine(dat.q5Exact, COL.teal + '99', true); }
        drawLine(q1Arr, COL.verm, false);
        drawLine(q5Arr, COL.teal, false);
      });
      txt(g, w / 2, h - 8, 'Lag h (ms) · Y = split covariance (rad²) · Solid = decoded · Dashed = exact boxcar', COL.muted, 'center', 9.2);
      $('exp5SynthKpis').innerHTML = isHigh
        ? `<div class="kpi"><span>Tested High Yield</span><strong class="teal">33.6 spk/split</strong></div><div class="kpi"><span>Model Recovery</span><strong class="teal">3 / 3 Exact</strong></div><div class="kpi"><span>Quadrature Match</span><strong>7.8 × 10⁻¹⁶</strong></div>`
        : `<div class="kpi"><span>Allen V1 Yield</span><strong class="verm">3.36 spk/split</strong></div><div class="kpi"><span>Poisson / Pop-Vec ID</span><strong class="verm">1/3 Pois · 2/3 PV</strong></div><div class="kpi"><span>Precision 240/120</span><strong class="verm">0.683 Pois / 0.647 PV</strong></div>`;
    }

    const pr = prep('exp5RealCanvas', 232);
    if (pr) {
      const { g, w, h } = pr;
      const padL = 48, padR = 16, padT = 12, padB = 28, plotW = w - padL - padR, plotH = h - padT - padB;
      const isVisp = exp5Brain === 'visp';
      const lags = isVisp ? D.exp5.vispLags : D.exp5.mecLags;
      const series = isVisp ? D.exp5.visp : D.exp5.mec[exp5Brain];
      const baseArr = isVisp ? series.q0Replay : series.q0;
      const unit = isVisp ? '10⁻³ rad²' : 'cm²';

      $('exp5RightTitle').textContent = exp5Brain === 'foraging' ? 'Real Gardner MEC · Open-Field Foraging (Excess Above Replay)'
        : exp5Brain === 'sleep' ? 'Real Gardner MEC · Strict Tracked-Zero Sleep (Observed)'
        : 'Real Allen VISp · Stationary High-Contrast (c = 0.8)';
      $('exp5RightMeta').textContent = exp5Brain === 'foraging' ? '9 module-days · 3 rats weighted equally'
        : exp5Brain === 'sleep' ? '6 module-days · 3 rats · 0 cm motion over 280 ms'
        : '5 NWB sessions · Mean |speed| < 2 cm/s';
      $('exp5Legend').innerHTML = isVisp
        ? `<span><i class="dot" style="background:${COL.teal}"></i>Q5 high gain (${unit})</span><span><i class="dot" style="background:${COL.verm}"></i>Q1 low gain</span><span><i style="height:2px;width:14px;border-top:2px dashed ${COL.ink}"></i>All-gain PSTH replay null</span>`
        : `<span><i class="dot" style="background:${COL.ink}"></i>All gains (${unit})</span><span><i class="dot" style="background:${COL.teal}"></i>Q5 high gain</span><span><i class="dot" style="background:${COL.verm}"></i>Q1 low gain</span>`;

      const allV = [...baseArr, ...series.q1, ...series.q5].filter(v => v != null);
      const yMin = Math.min(0, ...allV) * 1.18, yMax = Math.max(5, ...allV) * 1.15;
      const xOf = lag => padL + (lag - lags[0]) / (lags.at(-1) - lags[0]) * plotW;
      const yOf = v => padT + plotH * (1 - (v - yMin) / (yMax - yMin));
      exp5RealGeom = { lags, baseArr, q1: series.q1, q5: series.q5, unit, isVisp, xOf };

      [yMin, 0, yMax * 0.5, yMax].forEach(v => {
        g.beginPath(); g.moveTo(padL, yOf(v)); g.lineTo(w - padR, yOf(v));
        g.strokeStyle = Math.abs(v) < 1e-6 ? COL.ink2 : COL.grid; g.stroke();
        txt(g, padL - 6, yOf(v), v.toFixed(1), COL.muted, 'right', 9.5, false, true);
      });
      lags.forEach((l, i) => { if (i % 2 === 0 || i === lags.length - 1) txt(g, xOf(l), h - 10, l + ' ms', COL.muted, 'center', 9.5, false, true); });

      const plotS = (arr, col, width, dash = false) => {
        if (dash) g.setLineDash([5, 3]);
        g.beginPath();
        arr.forEach((v, i) => { if (v != null) i ? g.lineTo(xOf(lags[i]), yOf(v)) : g.moveTo(xOf(lags[i]), yOf(v)); });
        g.strokeStyle = col; g.lineWidth = width; g.stroke(); g.setLineDash([]);
        if (!dash) arr.forEach((v, i) => { if (v != null) { g.fillStyle = col; g.beginPath(); g.arc(xOf(lags[i]), yOf(v), 3.1, 0, Math.PI * 2); g.fill(); } });
      };
      plotS(baseArr, COL.ink, isVisp ? 1.7 : 2.2, isVisp);
      plotS(series.q5, COL.teal, 2.0, false);
      plotS(series.q1, COL.verm, 2.0, false);

      $('exp5RealKpis').innerHTML = exp5Brain === 'foraging'
        ? `<div class="kpi"><span>All-Gain Peak</span><strong class="teal">60 ms (Theta)</strong></div><div class="kpi"><span>240 / 120 ms Ratio</span><strong class="teal">0.767 (Overshoot)</strong></div><div class="kpi"><span>40 ms Q5 &gt; Q1</span><strong>9 / 9 modules</strong></div>`
        : exp5Brain === 'sleep'
        ? `<div class="kpi"><span>All-Gain Peak</span><strong class="teal">100 ms</strong></div><div class="kpi"><span>240 / 120 ms Ratio</span><strong>1.065 (Flat)</strong></div><div class="kpi"><span>Cohort</span><strong>6 module-days</strong></div>`
        : `<div class="kpi"><span>40 ms Q5 − Q1</span><strong>+0.0036 rad²</strong></div><div class="kpi"><span>240 ms Q5 − Q1</span><strong>−0.0027 rad²</strong></div><div class="kpi"><span>Tested Clean Yield</span><strong class="verm">33.6 spk (10×)</strong></div>`;
    }
  }

  $('exp5RealCanvas').onmousemove = e => {
    if (!exp5RealGeom) return;
    const x = e.clientX - e.target.getBoundingClientRect().left;
    const { lags, baseArr, q1, q5, unit, isVisp, xOf } = exp5RealGeom;
    let best = 0, dist = Infinity;
    lags.forEach((l, i) => { const d = Math.abs(x - xOf(l)); if (d < dist) { dist = d; best = i; } });
    const bLbl = isVisp ? 'PSTH replay' : 'All gains';
    $('exp5Hover').textContent = `Lag ${lags[best]} ms — Q5 high: ${q5[best]?.toFixed(2)} ${unit} · Q1 low: ${q1[best]?.toFixed(2)} ${unit} · ${bLbl}: ${baseArr[best]?.toFixed(2)} ${unit}`;
  };

  $('exp5High').onclick = () => { exp5Regime = 'high'; setPressed(['exp5High', 'exp5Low'], 'exp5High'); paintExp5(); };
  $('exp5Low').onclick = () => { exp5Regime = 'low'; setPressed(['exp5High', 'exp5Low'], 'exp5Low'); paintExp5(); };
  $('exp5Foraging').onclick = () => { exp5Brain = 'foraging'; setPressed(['exp5Foraging', 'exp5Sleep', 'exp5Visp'], 'exp5Foraging'); paintExp5(); };
  $('exp5Sleep').onclick = () => { exp5Brain = 'sleep'; setPressed(['exp5Foraging', 'exp5Sleep', 'exp5Visp'], 'exp5Sleep'); paintExp5(); };
  $('exp5Visp').onclick = () => { exp5Brain = 'visp'; setPressed(['exp5Foraging', 'exp5Sleep', 'exp5Visp'], 'exp5Visp'); paintExp5(); };

  /* =========================================================================
   * 5. CHAPTER 5: EXP 3 24x24 MAZE (Shared HT/SR scale + Colorbar + Cell Hover)
   * ========================================================================= */
  let exp3Layer = 'ht', exp3Rep = 'full', exp3MazeGeom = null;

  function paintExp3() {
    const pm = prep('exp3MazeCanvas', 296);
    if (pm) {
      const { g, w, h } = pm;
      const mz = D.exp3.maze, S = mz.size;
      const cell = Math.floor(Math.min(w - 30, h - 36) / S);
      const ox = Math.floor((w - cell * S) / 2), oy = 8;
      const isViol = exp3Layer === 'z' || exp3Layer === 'ent';
      const walls = isViol ? mz.wallViol : mz.wallBase;
      const grid = exp3Layer === 'ht' ? mz.ht32 : exp3Layer === 'sr' ? mz.sr32 : exp3Layer === 'z' ? mz.negLogZ : mz.entropy;

      $('exp3LeftTitle').textContent = exp3Layer === 'ht' ? '24×24 Held-Out Maze · Half-Time Place Field (τ = 32)'
        : exp3Layer === 'sr' ? '24×24 Held-Out Maze · Discounted SR (τ = 32)'
        : exp3Layer === 'z' ? 'Base-Map Surprise at τ = 64 · Trivial-Irrep −log Z(y)'
        : 'Base-Map Uncertainty at τ = 64 · Orientation Entropy';

      // Shared probability scale across HT & SR so true sharpness differences stay honest!
      let gmin = Infinity, gmax = -Infinity;
      const scanGrids = isViol ? [grid] : [mz.ht32, mz.sr32];
      for (const gr of scanGrids) {
        for (let r = 0; r < S; r++) for (let c = 0; c < S; c++) {
          if (!walls[r][c] && gr[r][c] != null) { gmin = Math.min(gmin, gr[r][c]); gmax = Math.max(gmax, gr[r][c]); }
        }
      }
      const span = Math.max(1e-6, gmax - gmin);
      const doorSet = new Set(mz.doorCells.map(([r, c]) => r + ',' + c));
      exp3MazeGeom = { ox, oy, cell, S, walls, grid, doorSet, isViol };

      const ramp = t => isViol
        ? `rgb(${Math.round(252 - t * 71)},${Math.round(248 - t * 176)},${Math.round(244 - t * 210)})`
        : `rgb(${Math.round(248 - t * 233)},${Math.round(250 - t * 132)},${Math.round(252 - t * 142)})`;

      for (let r = 0; r < S; r++) for (let c = 0; c < S; c++) {
        const x = ox + c * cell, y = oy + r * cell;
        if (walls[r][c]) { g.fillStyle = '#1e293b'; g.fillRect(x, y, cell, cell); }
        else {
          const t = Math.max(0, Math.min(1, (grid[r][c] - gmin) / span));
          g.fillStyle = ramp(t); g.fillRect(x, y, cell, cell);
        }
        if (doorSet.has(r + ',' + c)) {
          g.strokeStyle = COL.ochre; g.lineWidth = 1.6; g.strokeRect(x + 0.8, y + 0.8, cell - 1.6, cell - 1.6);
        }
      }
      g.strokeStyle = COL.ink; g.lineWidth = 1.4; g.strokeRect(ox, oy, cell * S, cell * S);
      const [sr, sc] = mz.startRC;
      g.fillStyle = COL.cobalt; g.beginPath(); g.arc(ox + (sc + 0.5) * cell, oy + (sr + 0.5) * cell, cell * 0.36, 0, Math.PI * 2); g.fill();
      txt(g, ox + (sc + 0.5) * cell, oy + (sr + 0.5) * cell + 0.5, 'S', '#ffffff', 'center', 8.5, true);

      const cbY = oy + cell * S + 11;
      const loLbl = isViol ? gmin.toFixed(1) : '0%';
      const hiLbl = isViol ? gmax.toFixed(1) + ' nat' : (gmax * 100).toFixed(1) + '%';
      drawColorbar(g, Math.floor(w / 2 - 48), cbY, 96, 8, ramp, loLbl, hiLbl);
    }

    const ps = prep('exp3StatsCanvas', 296);
    if (ps) {
      const { g, w, h } = ps;
      const hz = D.exp3.horizons[exp3Rep], ood = D.exp3.ood[exp3Rep];
      const padL = 128, padR = 46, topH = 128, plotW = w - padL - padR;
      txt(g, 8, 12, `A. Half-Time Win Rate (${exp3Rep === 'full' ? 'Full State' : '64 Landmarks'})`, COL.ink, 'left', 10.6, true);
      const taus = [8, 32, 128], xOf = pct => padL + pct / 100 * plotW;
      [0, 50, 100].forEach(t => {
        g.beginPath(); g.moveTo(xOf(t), 24); g.lineTo(xOf(t), topH - 12);
        g.strokeStyle = t === 50 ? COL.ink2 : COL.grid; g.stroke();
        txt(g, xOf(t), topH - 3, t + '%', COL.muted, 'center', 9, false, true);
      });
      taus.forEach((tau, i) => {
        const y = 38 + i * 28, fWin = hz.fixed[i].htWinPct, gWin = hz.geometric[i].htWinPct;
        txt(g, padL - 8, y, `τ = ${tau}`, COL.ink2, 'right', 10.5, true, true);
        if (fWin > 0) { g.fillStyle = COL.teal; g.fillRect(padL, y - 9, xOf(fWin) - padL, 8); }
        if (gWin > 0) { g.fillStyle = COL.ochre; g.fillRect(padL, y + 1, xOf(gWin) - padL, 8); }
        txt(g, w - 4, y - 4, fWin.toFixed(0) + '%', COL.teal, 'right', 9.2, true, true);
        txt(g, w - 4, y + 6, gWin.toFixed(0) + '%', COL.ochre, 'right', 9.2, true, true);
      });
      txt(g, w - 4, 12, 'Teal=Fixed · Ochre=Geom', COL.muted, 'right', 9.2);

      const botY = 152;
      txt(g, 8, botY, 'B. Opened-Door OOD TPR @ 5% Validation FPR (Unknown C₄)', COL.ink, 'left', 10.6, true);
      const xOod = v => padL + v / 35 * plotW;
      [0, 10, 20, 30].forEach(t => {
        g.beginPath(); g.moveTo(xOod(t), botY + 14); g.lineTo(xOod(t), h - 20); g.strokeStyle = COL.grid; g.stroke();
        txt(g, xOod(t), h - 8, t + '%', COL.muted, 'center', 9, false, true);
      });
      ood.forEach((row, i) => {
        const y = botY + 28 + i * 25;
        const c = row.id === 'neg_log_Z' ? COL.verm : row.id === 'entropy' ? COL.cobalt : COL.slate;
        txt(g, padL - 8, y, row.label, COL.ink2, 'right', 10, row.id === 'neg_log_Z');
        if (row.tprPct > 0) { g.fillStyle = c; g.fillRect(padL, y - 7, xOod(row.tprPct) - padL, 14); }
        txt(g, w - 4, y, row.tprPct.toFixed(1) + '%', c, 'right', 10.2, true, true);
      });
    }
  }

  $('exp3MazeCanvas').onmousemove = e => {
    if (!exp3MazeGeom) return;
    const rect = e.target.getBoundingClientRect();
    const { ox, oy, cell, S, walls, grid, doorSet, isViol } = exp3MazeGeom;
    const c = Math.floor((e.clientX - rect.left - ox) / cell), r = Math.floor((e.clientY - rect.top - oy) / cell);
    if (r < 0 || r >= S || c < 0 || c >= S) return;
    const isDoor = doorSet.has(r + ',' + c);
    if (walls[r][c]) {
      $('exp3Hover').textContent = `Cell (${r}, ${c}) — Wall${isDoor ? ' (test-only shortcut door cell)' : ''}`;
    } else {
      const val = grid[r][c];
      const fmt = isViol ? val.toFixed(3) + ' nat' : (val * 100).toFixed(3) + '% prob';
      $('exp3Hover').textContent = `Cell (${r}, ${c}) — ${isDoor ? 'Opened shortcut door · ' : 'Corridor · '}Value: ${fmt}`;
    }
  };

  $('exp3LayerHT').onclick = () => { exp3Layer = 'ht'; setPressed(['exp3LayerHT', 'exp3LayerSR', 'exp3LayerZ', 'exp3LayerEnt'], 'exp3LayerHT'); paintExp3(); };
  $('exp3LayerSR').onclick = () => { exp3Layer = 'sr'; setPressed(['exp3LayerHT', 'exp3LayerSR', 'exp3LayerZ', 'exp3LayerEnt'], 'exp3LayerSR'); paintExp3(); };
  $('exp3LayerZ').onclick = () => { exp3Layer = 'z'; setPressed(['exp3LayerHT', 'exp3LayerSR', 'exp3LayerZ', 'exp3LayerEnt'], 'exp3LayerZ'); paintExp3(); };
  $('exp3LayerEnt').onclick = () => { exp3Layer = 'ent'; setPressed(['exp3LayerHT', 'exp3LayerSR', 'exp3LayerZ', 'exp3LayerEnt'], 'exp3LayerEnt'); paintExp3(); };
  $('exp3RepFull').onclick = () => { exp3Rep = 'full'; setPressed(['exp3RepFull', 'exp3Rep64'], 'exp3RepFull'); paintExp3(); };
  $('exp3Rep64').onclick = () => { exp3Rep = '64_landmark'; setPressed(['exp3RepFull', 'exp3Rep64'], 'exp3Rep64'); paintExp3(); };

  /* =========================================================================
   * 6. 15-SLIDE DECK VIEWER (SCOPED KEYBOARD), FIGURE LIGHTBOX & BIBTEX COPY
   * ========================================================================= */
  let slideIdx = 1;
  const totalSlides = 15, thumbBox = $('slideThumbs');
  for (let i = 1; i <= totalSlides; i++) {
    const num = String(i).padStart(2, '0');
    const btn = document.createElement('button');
    btn.setAttribute('aria-pressed', i === 1); btn.title = 'Slide ' + i;
    btn.innerHTML = `<img src="assets/slides/slide-${num}.png" alt="Slide ${i}" loading="lazy">`;
    btn.onclick = () => setSlide(i);
    thumbBox.appendChild(btn);
  }
  function setSlide(i) {
    slideIdx = ((i - 1 + totalSlides) % totalSlides) + 1;
    const num = String(slideIdx).padStart(2, '0');
    $('slideImg').src = `assets/slides/slide-${num}.png`;
    $('slideImg').alt = `Slide ${slideIdx} of ${totalSlides}`;
    $('slideCounter').textContent = `Slide ${slideIdx} / ${totalSlides}`;
    thumbBox.querySelectorAll('button').forEach((b, k) => b.setAttribute('aria-pressed', k + 1 === slideIdx));
  }
  $('slidePrev').onclick = () => setSlide(slideIdx - 1);
  $('slideNext').onclick = () => setSlide(slideIdx + 1);
  // Scope ArrowLeft/ArrowRight strictly inside .slide-stage so page scrolling & dialogs are never hijacked
  $('slideStage').addEventListener('keydown', e => {
    if (e.metaKey || e.ctrlKey || e.altKey) return;
    if (e.key === 'ArrowLeft') { e.preventDefault(); setSlide(slideIdx - 1); }
    if (e.key === 'ArrowRight') { e.preventDefault(); setSlide(slideIdx + 1); }
  });

  const figs = [
    { tag: 'Architecture', title: 'Algebraic–Bayesian Unification Map', src: 'assets/figures/fig1_unification_architecture.png' },
    { tag: 'BioHPC Fig 0', title: 'Validation & Falsification Suite Overview', src: 'assets/figures/fig_biohpc_0_setup_overview.png' },
    { tag: 'BioHPC Exp 1', title: '4-Ring Cortical WM Lesion & Saddle Trap', src: 'assets/figures/fig_biohpc_1_four_ring_lesion.png' },
    { tag: 'BioHPC Exp 2', title: 'All-Rat MEC Torus Replay & Macaque WM', src: 'assets/figures/fig_biohpc_2_real_data_discovery.png' },
    { tag: 'BioHPC Exp 3', title: 'Hidden-Horizon Mazes & Trivial-Irrep −log Z', src: 'assets/figures/fig_biohpc_3_maze_and_evidence.png' },
    { tag: 'BioHPC Exp 4', title: 'Workspace Hub Unjams Working Memory', src: 'assets/figures/fig_biohpc_4_wm_jamming_workspace.png' },
    { tag: 'BioHPC Exp 5', title: '20–240 ms Lag-Curve Triad & V1 Spike Floor', src: 'assets/figures/fig_biohpc_5_lag_curve_triad.png' },
    { tag: 'BioHPC Exp 6', title: '100×-Contrast Rings & Optotagged Mouse V1', src: 'assets/figures/fig_biohpc_6_epv_manifold_ood.png' }
  ];
  const fg = $('figGrid'), lb = $('lightbox');
  figs.forEach(f => {
    const btn = document.createElement('button');
    btn.className = 'fig-thumb';
    btn.innerHTML = `<img src="${f.src}" alt="${f.title}" loading="lazy"><div><span>${f.tag}</span><strong>${f.title}</strong></div>`;
    btn.onclick = () => { $('lbTitle').textContent = f.tag + ' — ' + f.title; $('lbImg').src = f.src; $('lbImg').alt = f.title; lb.showModal(); };
    fg.appendChild(btn);
  });
  $('lbClose').onclick = () => lb.close();
  lb.onclick = e => { if (e.target === lb) lb.close(); };

  $('copyBib').onclick = async () => {
    try { await navigator.clipboard.writeText($('bibText').textContent); $('copyBib').textContent = 'Copied ✓'; setTimeout(() => $('copyBib').textContent = 'Copy BibTeX', 1800); }
    catch { $('copyBib').textContent = 'Select & Copy'; }
  };

  /* =========================================================================
   * 7. WEBMCP AGENT TOOLS ON THE LIVING PAPER
   * ========================================================================= */
  if (typeof document.modelContext?.registerTool === 'function') {
    const reg = (name, description, inputSchema, execute) => {
      try { Promise.resolve(document.modelContext.registerTool({ name, description, inputSchema, execute, annotations: { readOnlyHint: true } })).catch(console.warn); } catch {}
    };
    reg('query_paper_findings', 'Return verified headline quantitative findings across BioHPC Exp 1-6B and Task Lab 2.0.', { type: 'object', properties: {}, additionalProperties: false }, async () => ({
      exp4_workspace_hub: { p3_jammed_321_pct: 28.12, p3_inversion_pp: 23.44, star4_hub_cued_321_pct: 75.0, star4_hub_strict_vacant_pct: 0.0, p4_line_321_pct: 6.25 },
      exp5_lag_triad: { mec_foraging_peak_ms: 60, mec_sleep_peak_ms: 100, visp_spikes_per_split: 3.36, tested_clean_spikes_per_split: 33.6 },
      exp6_optotagged_v1: { pv_linear_vs_quad_rmse_reduction_pct: 48, subspace_dot_motion_auroc_matched: 0.986, same_2pv_sessions_dots_matched: D.exp6.exp6b.samePvDotsMatched },
      task_lab_2: { intact_err_deg: 4.42, cut_err_deg: 30.35, uniform_activity_matched_err_deg: 90.68, equivariant_fourier_refit_deg: 28.99, unconstrained_refit_deg: 56.99 }
    }));
    reg('run_live_conflict_probe', 'Run Circuit Bench engine.js on conflicting cues (0 deg vs angle) at chosen recurrent gain g and continuum mode.', {
      type: 'object',
      properties: { recurrent: { type: 'number', minimum: 0, maximum: 2 }, angle: { type: 'number', minimum: 0, maximum: 180 }, continuum: { type: 'boolean' } },
      required: ['recurrent', 'angle'], additionalProperties: false
    }, async ({ recurrent, angle, continuum = false }) => {
      const f0 = getAlignedRun(recurrent, continuum);
      const f1 = B.simulate({ world: 'conflict', count: 1, split: 0.5, angle, recurrent, noise: 0, drive: 0 }, { continuum }).frames.at(-1).rings[0];
      return { regime: B.regime({ recurrent }, continuum), massAligned: f0.mass, massConflict: f1.mass, massDropPct: 100 * (f1.mass - f0.mass) / f0.mass, orderConflict: f1.order };
    });
    reg('inspect_biohpc_experiment', 'Return packed BioHPC dataset summary for exp3, exp4, exp5, or exp6.', {
      type: 'object', properties: { exp: { type: 'string', enum: ['exp3', 'exp4', 'exp5', 'exp6'] } }, required: ['exp'], additionalProperties: false
    }, async ({ exp }) => exp === 'exp4' ? { ...D.exp4, heroRaster: { tMsLen: D.exp4.heroRaster.tMs.length, targetDeg: D.exp4.heroRaster.targetDeg, checkpointMs: D.exp4.heroRaster.checkpointMs } } : D[exp]);
  }

  function paintAll() {
    paintHero();
    paintExp4Bars();
    paintExp4Raster();
    paintExp6Live();
    paintExp6Real();
    paintTaskLab();
    paintExp5();
    paintExp3();
  }
  paintAll();
  let rTimer = 0;
  const scheduleRepaint = () => { clearTimeout(rTimer); rTimer = setTimeout(paintAll, 80); };
  addEventListener('resize', scheduleRepaint);
  if ('ResizeObserver' in window) {
    const ro = new ResizeObserver(scheduleRepaint);
    document.querySelectorAll('.shell, .hero-card').forEach(el => ro.observe(el));
  }
})();
