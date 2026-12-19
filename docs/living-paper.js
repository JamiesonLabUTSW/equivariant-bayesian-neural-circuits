/* Equivariant Probabilistic Neural Circuits — Living Paper Interactive Controller (v5.0)
 * Pure-light Nature / Distill.pub canvases powered by real BioHPC receipts + live Circuit Bench v3.2 engine.js/readout.js.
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
        <div class="kpi"><span>Dot motion · ${resDots.nTarget} ${exp6Subset === 'all' ? 'trials' : 'pairs'}</span><strong class="teal">${resDots ? resDots.auroc.toFixed(3) : '—'} AUROC</strong></div>
        <div class="kpi"><span>E/PV vs residual · ${same.nPairs} pairs</span><strong class="teal">${same['low_broad_E/tag_PV'].toFixed(3)} vs ${same.residual.toFixed(3)}</strong></div>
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
        <div class="kpi"><span>PV RMSE reductions</span><strong class="teal">${f1.reductionPct}% / ${f2.reductionPct}%</strong></div>`;
      $('exp6Hover').textContent = '9 uneven display contrasts (0.01 to 1.0, equally spaced index axis). Mean RMSE reduction was about 48% across the two evaluable Pvalb sessions.';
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
      const padL = 48, padR = 36, padT = 12, padB = 28, plotW = w - padL - padR, plotH = h - padT - padB;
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

      [...new Set([yMin, 0, yMax * 0.5, yMax])].forEach(v => {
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
      const padL = 116, padR = 84, topH = 128, plotW = w - padL - padR;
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

      const botY = 148;
      txt(g, 8, botY, 'B. Shortcut detection · AUROC / TPR at 5% validation FPR', COL.ink, 'left', 10.6, true);
      const xOod = v => padL + v / 35 * plotW;
      [0, 10, 20, 30].forEach(t => {
        g.beginPath(); g.moveTo(xOod(t), botY + 14); g.lineTo(xOod(t), h - 20); g.strokeStyle = COL.grid; g.stroke();
        txt(g, xOod(t), h - 8, t + '%', COL.muted, 'center', 9, false, true);
      });
      ood.forEach((row, i) => {
        const y = botY + 24 + i * 22;
        const c = row.id === 'neg_log_Z' ? COL.verm : row.id === 'bg_lr' ? COL.teal : row.id === 'entropy' ? COL.cobalt : COL.slate;
        txt(g, padL - 8, y, row.label, COL.ink2, 'right', 10, row.id === 'neg_log_Z');
        if (row.tprPct > 0) { g.fillStyle = c; g.fillRect(padL, y - 7, xOod(row.tprPct) - padL, 14); }
        txt(g, w - 4, y, row.auroc.toFixed(4) + ' / ' + row.tprPct.toFixed(1) + '%', c, 'right', 9.3, true, true);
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
   * 5B. WAVE-3 INTERACTIVE BENCH (EXP 7, EXP 8, EXP 9 & LIVE COUNTEREXAMPLES)
   * ========================================================================= */
  let w3Tab = 'exp7';
  let w3Exp7Key = 'vacancy_gain|subcritical_bistable|0.05';
  let w3Exp8Qc = 'full_qc';
  let w3Exp9Mode = 'high';
  let w3CxMode = 'clock';
  const CX = globalThis.Counterexamples;
  let cxCache = null;
  function getCxData() {
    if (cxCache) return cxCache;
    if (!CX) return null;
    cxCache = {
      flash: CX.twoFlashRing(),
      gauss: CX.gaussianPooling(),
      clock: CX.harmonicClockWalk({ seed: 713, steps: 40000 }),
      sink: CX.threeSlotSinkhorn(),
      vac213: CX.monotoneVacancyRoute({ target: '213' }),
      vac321: CX.monotoneVacancyRoute({ target: '321' }),
    };
    return cxCache;
  }

  function renderW3SubControls() {
    const box = $('w3SubControls');
    if (!box) return;
    let items = [];
    if (w3Tab === 'exp7') {
      items = [
        { id: 'vacancy_gain|subcritical_bistable|0.05', label: 'Bistable κ_vac=23.31 (η=0.05)' },
        { id: 'vacancy_gain|subcritical_bistable|0.15', label: 'Bistable κ_vac=23.31 (η=0.15)' },
        { id: 'exp4_fixed_k6|subcritical_bistable|0.05', label: 'Bistable fixed κ=6' },
        { id: 'exp4_fixed_k6|supercritical_exp4|0.05', label: 'Supercritical Exp 4' },
      ];
    } else if (w3Tab === 'exp8') {
      items = [
        { id: 'full_qc', label: 'Standard QC (5 sess.)' },
        { id: 'good_only', label: "Strict 'good' QC" },
      ];
    } else if (w3Tab === 'exp9') {
      items = [
        { id: 'high', label: 'Fast (45 cm/s)' },
        { id: 'mid', label: 'Mid (14 cm/s)' },
        { id: 'immobile', label: 'Immobile (<2.5)' },
      ];
    } else {
      items = [
        { id: 'clock', label: 'Harmonic Clock' },
        { id: 'sink', label: '3-Slot Sinkhorn' },
        { id: 'gauss', label: 'Gaussian Pooling' },
        { id: 'vac', label: 'P4 213 vs 321' },
      ];
    }
    box.innerHTML = '';
    items.forEach(it => {
      const b = document.createElement('button');
      const active = (w3Tab === 'exp7' && w3Exp7Key === it.id)
        || (w3Tab === 'exp8' && w3Exp8Qc === it.id)
        || (w3Tab === 'exp9' && w3Exp9Mode === it.id)
        || (w3Tab === 'cx' && w3CxMode === it.id);
      b.setAttribute('aria-pressed', active ? 'true' : 'false');
      if (active) b.className = 'teal-active';
      b.textContent = it.label;
      b.onclick = () => {
        if (w3Tab === 'exp7') w3Exp7Key = it.id;
        else if (w3Tab === 'exp8') w3Exp8Qc = it.id;
        else if (w3Tab === 'exp9') w3Exp9Mode = it.id;
        else w3CxMode = it.id;
        renderW3SubControls();
        paintWave3();
      };
      box.appendChild(b);
    });
  }

  function paintWave3() {
    if (!$('w3LeftCanvas') || !D.exp7) return;
    const L = prep('w3LeftCanvas', 275), R = prep('w3RightCanvas', 275);
    if (!L || !R) return;
    const gl = L.g, gr = R.g;

    if (w3Tab === 'exp7') {
      const e7 = D.exp7;
      $('w3Title').textContent = 'Exp 7 · Subcritical Bistable Physical Vacancy & Common-Neighbor Routing';
      $('w3LeftTitle').textContent = 'Strict Physical-Vacancy Recall (%) Across 4 Topologies × 6 Permutations';
      $('w3LeftMeta').textContent = `${e7.nSeeds} Blackwell GPU seeds · ★ = common vacant neighbor`;
      $('w3RightTitle').textContent = 'Hub (Ring 0) Peak Firing Rate Over 2,000 ms (Log Scale)';
      $('w3RightMeta').textContent = 'Star4 target 321 · ~2,869× endpoint rate ratio in this illustrated trace';

      const mat = e7.matrix[w3Exp7Key];
      const padL = 118, padT = 18, padR = 12, padB = 34;
      const cw = (L.w - padL - padR) / e7.perms.length;
      const ch = (L.h - padT - padB) / e7.topologies.length;
      e7.topologies.forEach((t, ti) => {
        const y = padT + ti * ch;
        txt(gl, padL - 8, y + ch / 2 + 4, t.label.replace(' (deg 3)', '').replace(' (deg 2)', ''), COL.ink, 'right', 10.5, true);
        e7.perms.forEach((perm, pi) => {
          const x = padL + pi * cw;
          const cell = mat[t.id][perm];
          const val = cell.strict ?? 0;
          const f = Math.max(0, Math.min(1, val / 100));
          const r = Math.round(244 - f * 226), g = Math.round(247 - f * 124), b = Math.round(236 - f * 120);
          gl.fillStyle = `rgb(${r},${g},${b})`;
          gl.fillRect(x + 1.5, y + 1.5, cw - 3, ch - 3);
          const star = (['132', '213', '321'].includes(perm) && cell.common) ? '★' : '';
          txt(gl, x + cw / 2, y + ch / 2 + 4, `${val.toFixed(0)}%${star}`, f > 0.55 ? '#ffffff' : COL.ink, 'center', 10.5, true, true);
        });
      });
      e7.perms.forEach((perm, pi) => {
        txt(gl, padL + pi * cw + cw / 2, L.h - 12, perm, COL.ink2, 'center', 10.5, true, true);
      });

      const tr = e7.hubTrace;
      const pL = 54, pR = 28, pT = 20, pB = 34, pw = R.w - pL - pR, ph = R.h - pT - pB;
      const logMin = -4, logMax = 0.25;
      const sx = ms => pL + (ms / 2000) * pw;
      const sy = v => pT + (1 - (Math.log10(Math.max(v, 1e-4)) - logMin) / (logMax - logMin)) * ph;
      [-4, -3, -2, -1, 0].forEach(e => {
        const y = sy(Math.pow(10, e));
        gr.strokeStyle = COL.grid; gr.lineWidth = 1;
        gr.beginPath(); gr.moveTo(pL, y); gr.lineTo(R.w - pR, y); gr.stroke();
        txt(gr, pL - 6, y + 3.5, `10^${e}`, COL.muted, 'right', 9.5, false, true);
      });
      const yTh = sy(e7.rOffThresh);
      gr.save(); gr.setLineDash([5, 4]); gr.strokeStyle = COL.ink2; gr.lineWidth = 1.2;
      gr.beginPath(); gr.moveTo(pL, yTh); gr.lineTo(R.w - pR, yTh); gr.stroke(); gr.restore();
      txt(gr, R.w - pR - 4, yTh - 6, 'Vacancy thresh (0.10)', COL.ink2, 'right', 9.5, true);

      const drawCurve = (arr, col) => {
        gr.strokeStyle = col; gr.lineWidth = 2.2; gr.beginPath();
        arr.forEach((v, i) => {
          const x = sx(tr.tMs[i]), y = sy(v);
          if (i === 0) gr.moveTo(x, y); else gr.lineTo(x, y);
        });
        gr.stroke();
      };
      drawCurve(tr.supercritical, COL.verm);
      drawCurve(tr.bistable, COL.teal);
      [0, 500, 1000, 1500, 2000].forEach(ms => txt(gr, sx(ms), R.h - 12, `${ms} ms`, COL.muted, 'center', 9.5, false, true));
      txt(gr, R.w - pR - 6, yTh + 24, '— Supercritical Exp 4 (0.958 at 2 s)', COL.verm, 'right', 9.8, true);
      txt(gr, R.w - pR - 6, yTh + 39, '— Subcritical Bistable (0.0003 at 2 s)', COL.teal, 'right', 9.8, true);

      const cStats = e7.contrasts[w3Exp7Key];
      const s321 = mat.Star4_empty_hub_buf['321'].strict ?? 0;
      const p213 = mat.P4_center_empty_buf['213'].strict ?? 0;
      const p321 = mat.P4_center_empty_buf['321'].strict ?? 0;
      $('w3Readout').textContent = w3Exp7Key.includes('supercritical')
        ? 'Supercritical Exp 4 rings spontaneously re-ignite ghost bumps in the vacated hub → 0/64 (0%) strict physical vacancy across all topologies.'
        : `Maximum OFF rate ${e7.maxOffRate} (<0.014). Star4 321 = ${s321.toFixed(1)}%, P4 center 213 = ${p213.toFixed(1)}% vs 321 = ${p321.toFixed(1)}% (paired interaction +${cStats.strictInteraction.toFixed(1)} pp, 95% CI [+${cStats.strictInteractionLo.toFixed(1)}, +${cStats.strictInteractionHi.toFixed(1)}]).`;
      $('w3Kpis').innerHTML = `
        <div class="kpi"><span>Star4 · 321 Strict</span><strong>${s321.toFixed(1)}%</strong></div>
        <div class="kpi"><span>P4 Center · 213</span><strong>${p213.toFixed(1)}%</strong></div>
        <div class="kpi"><span>P4 Center · 321</span><strong>${p321.toFixed(1)}%</strong></div>
        <div class="kpi"><span>Interaction (321−213)</span><strong>+${cStats.strictInteraction.toFixed(1)} pp</strong></div>`;
    } else if (w3Tab === 'exp8') {
      const e8 = D.exp8, qc = w3Exp8Qc;
      $('w3Title').textContent = 'Exp 8 · Variance-Stabilized Subspace OOD Calibration on Real Mouse V1';
      $('w3LeftTitle').textContent = `Contrast-Stratified FPR Across 6 Contrasts (${qc === 'full_qc' ? 'Standard QC' : "Strict 'good' QC"})`;
      $('w3LeftMeta').textContent = 'Nominal 5% calibration dashed · lower tilt = flatter';
      $('w3RightTitle').textContent = 'Exact c=1 and spike-matched macro AUROC and TPR';

      const cf = e8.contrastFpr[qc], cs = e8.contrasts;
      const pL = 44, pR = 14, pT = 22, pB = 34, pw = L.w - pL - pR, ph = L.h - pT - pB;
      const logC = cs.map(c => Math.log10(c));
      const sx = c => pL + ((Math.log10(c) - logC[0]) / (logC.at(-1) - logC[0])) * pw;
      const sy = v => pT + (1 - v / 16) * ph;
      [0, 5, 10, 15].forEach(v => {
        const y = sy(v);
        gl.strokeStyle = v === 5 ? COL.verm : COL.grid;
        gl.save(); if (v === 5) gl.setLineDash([4, 4]);
        gl.beginPath(); gl.moveTo(pL, y); gl.lineTo(L.w - pR, y); gl.stroke(); gl.restore();
        txt(gl, pL - 6, y + 3.5, `${v}%`, v === 5 ? COL.verm : COL.muted, 'right', 9.5, v === 5, true);
      });
      const lines = [
        ['raw_residual', 'Raw count', COL.muted, true],
        ['poisson_z_residual', 'Poisson-z', COL.cobalt, false],
        ['anscombe_residual', 'Anscombe', COL.teal, false],
        ['anscombe_residual_centered', 'Centered Ans.', COL.plum, true],
      ];
      lines.forEach(([sc, lab, col, dash], li) => {
        const vals = cf[sc];
        gl.save(); if (dash) gl.setLineDash([4, 3]);
        gl.strokeStyle = col; gl.lineWidth = 2.1; gl.beginPath();
        vals.forEach((v, i) => {
          const x = sx(cs[i]), y = sy(v);
          if (i === 0) gl.moveTo(x, y); else gl.lineTo(x, y);
        });
        gl.stroke(); gl.restore();
        vals.forEach((v, i) => {
          gl.fillStyle = col; gl.beginPath(); gl.arc(sx(cs[i]), sy(v), 3.3, 0, Math.PI * 2); gl.fill();
        });
        txt(gl, L.w - pR - 4, pT + 12 + li * 13, `● ${lab}`, col, 'right', 9.5, true);
      });
      cs.forEach(c => txt(gl, sx(c), L.h - 12, String(c), COL.muted, 'center', 9, false, true));

      const mo = e8.macroOod[qc]['exact_contrast=1+spikes'];
      $('w3RightMeta').textContent = `${mo.anscombe_residual.nSupported} targets · ${mo.anscombe_residual.nTarget} pairs · Anscombe FPR ${mo.anscombe_residual.fprPct}%`;
      const rows = [
        ['anscombe_residual', 'Anscombe (sqrt)', COL.teal],
        ['rate_conditioned_quantile_anscombe', 'Rate-q95 Ans.', COL.ochre],
        ['raw_residual', 'Raw count', COL.slate],
        ['poisson_z_residual', 'Poisson-z', COL.cobalt],
        ['scalar_epv_high', 'Scalar E/PV', COL.verm],
      ];
      const bL = 108, bR = 46, bT = 26, bB = 20, bw = R.w - bL - bR, bh = (R.h - bT - bB) / rows.length;
      txt(gr, bL, 14, 'Dark = AUROC · Light = TPR at validation threshold', COL.muted, 'left', 9.5, true);
      rows.forEach(([sc, lab, col], i) => {
        const y = bT + i * bh;
        const au = mo[sc].auroc ?? 0, tp = (mo[sc].tprPct ?? 0) / 100;
        txt(gr, bL - 8, y + bh / 2 + 3, lab, COL.ink, 'right', 10, true);
        gr.fillStyle = col;
        gr.fillRect(bL, y + 5, bw * au, (bh - 12) * 0.52);
        gr.globalAlpha = 0.42;
        gr.fillRect(bL, y + 5 + (bh - 12) * 0.55, bw * tp, (bh - 12) * 0.45);
        gr.globalAlpha = 1;
        txt(gr, bL + bw * au + 5, y + 5 + (bh - 12) * 0.42, au.toFixed(3), COL.ink, 'left', 9.5, true, true);
        txt(gr, bL + bw * tp + 5, y + 5 + (bh - 12) * 0.96, `${(tp * 100).toFixed(0)}%`, COL.muted, 'left', 9, false, true);
      });

      const fl = e8.flatness[qc];
      $('w3Readout').textContent = `Poisson-z reduces FPR spread from ${fl.raw_residual.flatness.toFixed(2)} to ${fl.poisson_z_residual.flatness.toFixed(2)} pp. Exp 11 NB-z (EB) reaches ${D.exp11.vispPareto[qc].find(r => r.id === 'nb_z_eb_residual').tiltPP.toFixed(2)} pp. Anscombe detection reaches ${mo.anscombe_residual.auroc.toFixed(3)} AUROC and ${mo.anscombe_residual.tprPct.toFixed(1)}% TPR. The scalar E/PV comparator uses only tagged-PV sessions.`;
      $('w3Kpis').innerHTML = `
        <div class="kpi"><span>Raw Tilt</span><strong>${fl.raw_residual.flatness.toFixed(1)} pp</strong></div>
        <div class="kpi"><span>Poisson-z Tilt</span><strong>${fl.poisson_z_residual.flatness.toFixed(2)} pp</strong></div>
        <div class="kpi"><span>Anscombe AUROC</span><strong>${mo.anscombe_residual.auroc.toFixed(3)}</strong></div>
        <div class="kpi"><span>Rate-q95 TPR</span><strong>${mo.rate_conditioned_quantile_anscombe.tprPct.toFixed(1)}%</strong></div>`;
    } else if (w3Tab === 'exp9') {
      const e9 = D.exp9, sk = `open_field_1|${w3Exp9Mode}`, st = e9.states[sk], sm = e9.summary[sk];
      $('w3Title').textContent = 'Exp 9 · Real Gardner MEC 60 ms Peak: Collective Reversing Sweep vs Momentum';
      $('w3LeftTitle').textContent = `Cross-Split Excess vs Theta-Phase Excess (${w3Exp9Mode.toUpperCase()}, ${sm.speedCmS} cm/s)`;
      $('w3LeftMeta').textContent = `Pop. 1/(2 f_θ) = ${sm.halfPeriodMs} ms · peak ${sm.peakMs} ms`;
      $('w3RightTitle').textContent = 'Disjoint Adjacent Velocity Autocorrelation r(Δ₁, Δ₂)';
      $('w3RightMeta').textContent = 'Momentum > 0 (green) vs Reversing Sweep < 0 (red)';

      const pL = 46, pR = 24, pT = 22, pB = 34, pw = L.w - pL - pR, ph = L.h - pT - pB;
      const maxY = 28;
      const sx = ms => pL + ((ms - 10) / 230) * pw;
      const sy = v => pT + (1 - (v + 2) / (maxY + 2)) * ph;
      [0, 10, 20].forEach(v => {
        const y = sy(v);
        gl.strokeStyle = COL.grid; gl.beginPath(); gl.moveTo(pL, y); gl.lineTo(L.w - pR, y); gl.stroke();
        txt(gl, pL - 6, y + 3.5, `${v}`, COL.muted, 'right', 9.5, false, true);
      });
      const xHalf = sx(sm.halfPeriodMs);
      gl.save(); gl.setLineDash([4, 4]); gl.strokeStyle = COL.verm; gl.lineWidth = 1.4;
      gl.beginPath(); gl.moveTo(xHalf, pT); gl.lineTo(xHalf, L.h - pB); gl.stroke(); gl.restore();
      const plotL = (arr, col, dash) => {
        gl.save(); if (dash) gl.setLineDash([5, 3]);
        gl.strokeStyle = col; gl.lineWidth = 2.2; gl.beginPath();
        arr.forEach((v, i) => {
          const x = sx(e9.lagsMs[i]), y = sy(v);
          if (i === 0) gl.moveTo(x, y); else gl.lineTo(x, y);
        });
        gl.stroke(); gl.restore();
      };
      plotL(st.excess, COL.ink, false);
      plotL(st.thetaExcess, COL.teal, true);
      plotL(st.thetaContrib, COL.ochre, false);
      [20, 60, 120, 180, 240].forEach(ms => txt(gl, sx(ms), L.h - 12, `${ms} ms`, COL.muted, 'center', 9.5, false, true));
      txt(gl, L.w - pR - 4, pT + 12, '— Path-only excess', COL.ink, 'right', 9.5, true);
      txt(gl, L.w - pR - 4, pT + 25, '-- Theta-phase excess', COL.teal, 'right', 9.5, true);
      txt(gl, L.w - pR - 4, pT + 38, '— Indep. θ replay Δ', COL.ochre, 'right', 9.5, true);

      const rL = 52, rR = 24, rT = 20, rB = 34, rw = R.w - rL - rR, rh = R.h - rT - rB;
      const sx2 = ms => rL + ((ms - 20) / 100) * rw;
      const sy2 = v => rT + (1 - (v + 0.045) / 0.068) * rh;
      const y0 = sy2(0);
      gr.fillStyle = 'rgba(15,118,110,0.08)'; gr.fillRect(rL, rT, rw, y0 - rT);
      gr.fillStyle = 'rgba(181,72,34,0.08)'; gr.fillRect(rL, y0, rw, R.h - rB - y0);
      gr.strokeStyle = COL.ink; gr.lineWidth = 1.2; gr.beginPath(); gr.moveTo(rL, y0); gr.lineTo(R.w - rR, y0); gr.stroke();
      [-0.04, -0.02, 0, 0.02].forEach(v => txt(gr, rL - 6, sy2(v) + 3.5, v.toFixed(2), COL.muted, 'right', 9, false, true));
      const plotR = (arr, col, dash) => {
        gr.save(); if (dash) gr.setLineDash([4, 3]);
        gr.strokeStyle = col; gr.lineWidth = 2.2; gr.beginPath();
        arr.forEach((v, i) => {
          const x = sx2(e9.deltasMs[i]), y = sy2(v);
          if (i === 0) gr.moveTo(x, y); else gr.lineTo(x, y);
        });
        gr.stroke(); gr.restore();
        arr.forEach((v, i) => { gr.fillStyle = col; gr.beginPath(); gr.arc(sx2(e9.deltasMs[i]), sy2(v), 3.4, 0, Math.PI * 2); gr.fill(); });
      };
      plotR(e9.states['open_field_1|high'].signedCorr, COL.verm, false);
      if (w3Exp9Mode !== 'high') plotR(st.signedCorr, COL.cobalt, false);
      plotR(st.thetaNullCorr, COL.teal, true);
      e9.deltasMs.forEach(d => txt(gr, sx2(d), R.h - 12, `${d} ms`, COL.muted, 'center', 9.5, false, true));
      txt(gr, R.w - rR - 4, rT + 13, 'Ballistic momentum (>0)', COL.teal, 'right', 9.5, true);
      txt(gr, R.w - rR - 4, R.h - rB - 8, 'Reversing sweep (<0)', COL.verm, 'right', 9.5, true);

      const r60 = st.signedCorr[2];
      $('w3Readout').textContent = `Gardner MEC reanalysis at ${sm.speedCmS} cm/s. Excess was ${sm.excess60} cm² at 60 ms (${sm.thetaExcess60} cm² after theta replay) and ${st.excess[e9.lagsMs.indexOf(160)].toFixed(2)} cm² at 160 ms. Adjacent velocity r at 60 ms was ${r60.toFixed(4)}.`;
      $('w3Kpis').innerHTML = `
        <div class="kpi"><span>Peak Lag</span><strong>${sm.peakMs} ms</strong></div>
        <div class="kpi"><span>θ-Replay Removed</span><strong>${sm.fracRemoved60.toFixed(1)}%</strong></div>
        <div class="kpi"><span>Signed r(60 ms)</span><strong>${r60.toFixed(4)}</strong></div>
        <div class="kpi"><span>240/120 Ratio</span><strong>${sm.ratio240_120.toFixed(2)}</strong></div>`;
    } else {
      const cx = getCxData();
      $('w3Title').textContent = 'Live Browser Counterexamples · Executed Directly via counterexamples.js';
      if (!cx) { $('w3Readout').textContent = 'Counterexamples module not loaded.'; return; }
      if (w3CxMode === 'clock') {
        const c = cx.clock;
        $('w3LeftTitle').textContent = '32-State Reversible Harmonic Clock Walk (Seed 713, Live JS)';
        $('w3LeftMeta').textContent = 'Target π vs Wall-Clock vs 1/U Corrected vs Wrong-Sign ×U';
        $('w3RightTitle').textContent = 'Total Variation Error Against Target Stationary Law π';
        $('w3RightMeta').textContent = 'Exact 1/U removes wall-clock distortion completely';
        const pL = 36, pR = 16, pT = 22, pB = 30, pw = L.w - pL - pR, ph = L.h - pT - pB;
        const maxP = Math.max(...c.target, ...c.wall, ...c.wrong) * 1.48;
        const drawD = (arr, col, dash) => {
          gl.save(); if (dash) gl.setLineDash([4, 3]);
          gl.strokeStyle = col; gl.lineWidth = 2.0; gl.beginPath();
          arr.forEach((v, i) => {
            const x = pL + (i / (arr.length - 1)) * pw, y = pT + (1 - v / maxP) * ph;
            if (i === 0) gl.moveTo(x, y); else gl.lineTo(x, y);
          });
          gl.stroke(); gl.restore();
        };
        drawD(c.target, COL.ink, false);
        drawD(c.corrected, COL.teal, true);
        drawD(c.wall, COL.ochre, false);
        drawD(c.wrong, COL.verm, false);
        txt(gl, L.w - pR - 4, pT + 12, '— Target π / -- 1/U corrected', COL.teal, 'right', 9.5, true);
        txt(gl, L.w - pR - 4, pT + 25, '— Wall-clock (biased)', COL.ochre, 'right', 9.5, true);
        txt(gl, L.w - pR - 4, pT + 38, '— Wrong-sign ×U', COL.verm, 'right', 9.5, true);
        txt(gl, pL + pw / 2, L.h - 10, 'Ring state θ (32 discrete sites)', COL.muted, 'center', 9.5);
        const bars = [
          ['1/U Corrected', c.tv.corrected, COL.teal],
          ['Wall-Clock', c.tv.wall, COL.ochre],
          ['Wrong-Sign ×U', c.tv.wrong, COL.verm],
        ];
        const bL = 104, bR = 46, bT = 40, bh = 54, bw = R.w - bL - bR;
        bars.forEach(([lab, v, col], i) => {
          const y = bT + i * bh;
          txt(gr, bL - 8, y + 20, lab, COL.ink, 'right', 10.5, true);
          gr.fillStyle = col; gr.fillRect(bL, y + 6, bw * (v / 0.4), 24);
          txt(gr, bL + bw * (v / 0.4) + 6, y + 22, v.toFixed(4), COL.ink, 'left', 10.5, true, true);
        });
        $('w3Readout').textContent = `Live 40k-step reversible walk (exact stationary 1/U TV = ${c.tv.exactCorrected.toFixed(4)}): 1/U reweighting drops finite-sample TV from ${c.tv.wall.toFixed(4)} to ${c.tv.corrected.toFixed(4)}, while wrong-sign ×U inflates error to ${c.tv.wrong.toFixed(4)}.`;
        $('w3Kpis').innerHTML = `
          <div class="kpi"><span>Wall-Clock TV</span><strong>${c.tv.wall.toFixed(4)}</strong></div>
          <div class="kpi"><span>1/U Corrected TV</span><strong>${c.tv.corrected.toFixed(4)}</strong></div>
          <div class="kpi"><span>Wrong-Sign ×U</span><strong>${c.tv.wrong.toFixed(4)}</strong></div>
          <div class="kpi"><span>Exact 1/U TV</span><strong>0.0000</strong></div>`;
      } else if (w3CxMode === 'sink') {
        const s = cx.sink;
        $('w3LeftTitle').textContent = '2-Slot vs 3-Slot Marginal Calibration Gap (Live Sinkhorn Solver)';
        $('w3LeftMeta').textContent = 'Doubling log-weights fixes n=2 exactly, fails for n=3';
        $('w3RightTitle').textContent = 'Rescaled 3×3 Sinkhorn Matrix vs Exact Permanent Posterior';
        $('w3RightMeta').textContent = `Residual ${s.doubled.residual.toExponential(1)}`;
        const items = [
          ['2-Slot Bayes', s.twoSlot.posterior, COL.ink],
          ['2-Slot Sink(e^2L)', s.twoSlot.doubled.matrix[0][0], COL.teal],
          ['3-Slot Bayes', s.posterior, COL.ink],
          ['3-Slot Sink(e^L)', s.unit.matrix[0][0], COL.ochre],
          ['3-Slot Sink(e^2L)', s.doubled.matrix[0][0], COL.verm],
        ];
        const bL = 122, bR = 50, bT = 26, bw = L.w - bL - bR, bh = (L.h - bT - 20) / items.length;
        items.forEach(([lab, v, col], i) => {
          const y = bT + i * bh;
          txt(gl, bL - 8, y + bh / 2 + 3, lab, COL.ink, 'right', 10, true);
          gl.fillStyle = col; gl.fillRect(bL, y + 6, bw * v, bh - 14);
          txt(gl, bL + bw * v + 6, y + bh / 2 + 3, v.toFixed(4), COL.ink, 'left', 10, true, true);
        });
        const M = s.doubled.matrix;
        const pad = 54, cw = (R.w - pad * 2) / 3, ch = (R.h - 60) / 3;
        M.forEach((row, r) => row.forEach((v, c) => {
          const x = pad + c * cw, y = 30 + r * ch;
          gr.fillStyle = (r === 0 && c === 0) ? '#FEE2E2' : '#F1F5F9';
          gr.fillRect(x + 2, y + 2, cw - 4, ch - 4);
          txt(gr, x + cw / 2, y + ch / 2 + 4, v.toFixed(4), (r === 0 && c === 0) ? COL.verm : COL.ink, 'center', 11, true, true);
        }));
        $('w3Readout').textContent = `Doubling log-weights makes 2-slot Sinkhorn exact (${s.twoSlot.doubled.matrix[0][0].toFixed(4)} = ${s.twoSlot.posterior.toFixed(4)}), but freezing that rescaling leaves a strict 3-slot gap: ${s.doubled.matrix[0][0].toFixed(6)} vs exact Bayesian ${s.posterior.toFixed(6)} (+${s.gap.toFixed(4)}).`;
        $('w3Kpis').innerHTML = `
          <div class="kpi"><span>3-Slot Exact Bayes</span><strong>${s.posterior.toFixed(4)}</strong></div>
          <div class="kpi"><span>3-Slot Sink(e^2L)</span><strong>${s.doubled.matrix[0][0].toFixed(4)}</strong></div>
          <div class="kpi"><span>Gap (n=3)</span><strong>+${s.gap.toFixed(4)}</strong></div>
          <div class="kpi"><span>Gap (n=2)</span><strong>0.0000</strong></div>`;
      } else if (w3CxMode === 'gauss') {
        const g = cx.gauss;
        $('w3LeftTitle').textContent = 'Equal Pooled Posterior N(0, 1/2), Different Evidence Ratio (5/3)';
        $('w3LeftMeta').textContent = 'Route A (p=1,q=1) vs Route B (p=0.2,q=1.8)';
        $('w3RightTitle').textContent = 'Control Audit: Broken Sign-Flip vs Corrected Allocation Shuffle';
        $('w3RightMeta').textContent = 'Sign-flipping (p−q) leaves pq intact; full shuffle yields 0 bits';
        const barsL = [
          ['Route A Z(y)', g.A.Z, COL.teal],
          ['Route B Z(y)', g.B.Z, COL.verm],
          ['Posterior P(A|y)', g.posteriorA, COL.cobalt],
          ['Posterior P(B|y)', g.posteriorB, COL.ochre],
        ];
        const bL = 112, bR = 46, bT = 30, bw = L.w - bL - bR, bh = (L.h - bT - 20) / barsL.length;
        barsL.forEach(([lab, v, col], i) => {
          const y = bT + i * bh;
          txt(gl, bL - 8, y + bh / 2 + 3, lab, COL.ink, 'right', 10, true);
          gl.fillStyle = col; gl.fillRect(bL, y + 8, bw * v, bh - 18);
          txt(gl, bL + bw * v + 6, y + bh / 2 + 3, v.toFixed(4), COL.ink, 'left', 10, true, true);
        });
        const barsR = [
          ['Intact route gain', g.expectedGain, COL.teal],
          ['Sign-flip (broken!)', g.signFlip.gain, COL.verm],
          ['Full shuffle (fixed)', g.allocationShuffle.gain, COL.cobalt],
        ];
        const rL = 124, rW = R.w - rL - 54;
        barsR.forEach(([lab, v, col], i) => {
          const y = 42 + i * 64;
          txt(gr, rL - 8, y + 20, lab, COL.ink, 'right', 10, true);
          gr.fillStyle = col; gr.fillRect(rL, y + 6, Math.max(2, rW * (v / 0.06)), 24);
          txt(gr, rL + Math.max(2, rW * (v / 0.06)) + 6, y + 22, `${v.toFixed(5)} bits`, COL.ink, 'left', 10, true, true);
        });
        $('w3Readout').textContent = `Both Gaussian routes yield the identical posterior N(0, 1/2), yet evidence Z differs by 5/3 (${g.expectedGain.toFixed(6)} bits). Sign-flipping (p−q) leaves pq = [(p+q)²−(p−q)²]/4 intact (${g.signFlip.gain.toFixed(5)} bits); full allocation shuffle correctly erases it (${g.allocationShuffle.gain.toFixed(5)} bits).`;
        $('w3Kpis').innerHTML = `
          <div class="kpi"><span>Bayes Factor</span><strong>${g.ratio.toFixed(3)} (5/3)</strong></div>
          <div class="kpi"><span>Route Gain</span><strong>${g.expectedGain.toFixed(4)} bits</strong></div>
          <div class="kpi"><span>Broken Sign-Flip</span><strong>${g.signFlip.gain.toFixed(4)} bits</strong></div>
          <div class="kpi"><span>Fixed Shuffle</span><strong>0.0000 bits</strong></div>`;
      } else {
        const v213 = cx.vac213, v321 = cx.vac321;
        $('w3LeftTitle').textContent = 'Monotone 3-Step Vacancy Route Scores (1+2x → 1+x+h → 2+h → 3)';
        $('w3LeftMeta').textContent = 'Monotone iff x ≤ h ≤ 1 (zero barrier when buffer is shared)';
        $('w3RightTitle').textContent = 'Archived Exp 4 Verification: P4 vs Star4 on 213 & 321';
        $('w3RightMeta').textContent = 'Common vacant neighbor explains P4 213 = 79.7%';
        const pL = 46, pR = 20, pT = 28, pB = 34, pw = L.w - pL - pR, ph = L.h - pT - pB;
        const sx = i => pL + (i / 3) * pw, sy = s => pT + (1 - (s + 0.5) / 4.0) * ph;
        gl.strokeStyle = COL.teal; gl.lineWidth = 2.6; gl.beginPath();
        v321.scores.forEach((s, i) => { if (i === 0) gl.moveTo(sx(i), sy(s)); else gl.lineTo(sx(i), sy(s)); });
        gl.stroke();
        v321.scores.forEach((s, i) => {
          gl.fillStyle = COL.teal; gl.beginPath(); gl.arc(sx(i), sy(s), 5, 0, Math.PI * 2); gl.fill();
          txt(gl, sx(i), sy(s) - 10, s.toFixed(2), COL.ink, 'center', 10, true, true);
          txt(gl, sx(i), L.h - 12, v321.states[i], COL.muted, 'center', 9.5, true, true);
        });
        const comp = [
          ['Star4 · 213', v213.Star4.recall * 100, COL.teal],
          ['P4 center · 213', v213.P4.recall * 100, COL.cobalt],
          ['Star4 · 321', v321.Star4.recall * 100, COL.teal],
          ['P4 center · 321', v321.P4.recall * 100, COL.verm],
        ];
        const rL = 114, rW = R.w - rL - 52;
        comp.forEach(([lab, val, col], i) => {
          const y = 34 + i * 52;
          txt(gr, rL - 8, y + 18, lab, COL.ink, 'right', 10.5, true);
          gr.fillStyle = col; gr.fillRect(rL, y + 4, rW * (val / 100), 24);
          txt(gr, rL + rW * (val / 100) + 6, y + 20, `${val.toFixed(1)}%`, COL.ink, 'left', 10.5, true, true);
        });
        $('w3Readout').textContent = `A 3-step vacancy swap is strictly monotone iff x ≤ h ≤ 1. On 213, P4's central vacant node is adjacent to both 1 and 2 (available=${v213.P4.available}, 51/64=79.7%); on 321, it is not (available=${v321.P4.available}, 4/64=6.25%), whereas Star4 is pair-universal.`;
        $('w3Kpis').innerHTML = `
          <div class="kpi"><span>P4 · 213 (Shared)</span><strong>79.7%</strong></div>
          <div class="kpi"><span>Star4 · 213</span><strong>79.7%</strong></div>
          <div class="kpi"><span>P4 · 321 (Jammed)</span><strong>6.25%</strong></div>
          <div class="kpi"><span>Star4 · 321</span><strong>75.0%</strong></div>`;
      }
    }
  }

  ['Exp7', 'Exp8', 'Exp9', 'Cx'].forEach(tag => {
    const el = $('w3Tab' + tag);
    if (!el) return;
    el.onclick = () => {
      w3Tab = tag.toLowerCase();
      setPressed(['w3TabExp7', 'w3TabExp8', 'w3TabExp9', 'w3TabCx'], 'w3Tab' + tag);
      renderW3SubControls();
      paintWave3();
    };
  });
  renderW3SubControls();

  /* =========================================================================
   * 5C. WAVE-4 INTERACTIVE BENCH (EXP 10, EXP 11 & EXP 12)
   * ========================================================================= */
  let w4Tab = 'exp10';
  let w4Exp10State = 'high';
  let w4Exp11Mode = 'matched';
  let w4Exp12Part = 'partA';

  function renderW4SubControls() {
    const box = $('w4SubControls');
    if (!box) return;
    let items = [];
    if (w4Tab === 'exp10') {
      items = [
        { id: 'high', label: 'Fast (45 cm/s)' },
        { id: 'running', label: 'All Running (36)' },
        { id: 'immobile', label: 'Immobile (<2.5)' },
      ];
    } else if (w4Tab === 'exp11') {
      items = [
        { id: 'matched', label: '8 Areas (N=50)' },
        { id: 'full', label: '8 Areas (Full)' },
        { id: 'pareto', label: 'VISp NB Pareto' },
      ];
    } else {
      items = [
        { id: 'partA', label: 'Part A · Spiking M' },
        { id: 'partB', label: 'Part B · 6-Ring DH6' },
      ];
    }
    box.innerHTML = '';
    items.forEach(it => {
      const b = document.createElement('button');
      const active = (w4Tab === 'exp10' && w4Exp10State === it.id)
        || (w4Tab === 'exp11' && w4Exp11Mode === it.id)
        || (w4Tab === 'exp12' && w4Exp12Part === it.id);
      b.setAttribute('aria-pressed', active ? 'true' : 'false');
      if (active) b.className = 'teal-active';
      b.textContent = it.label;
      b.onclick = () => {
        if (w4Tab === 'exp10') w4Exp10State = it.id;
        else if (w4Tab === 'exp11') w4Exp11Mode = it.id;
        else w4Exp12Part = it.id;
        renderW4SubControls();
        paintWave4();
      };
      box.appendChild(b);
    });
  }

  function paintWave4() {
    if (!$('w4LeftCanvas') || !D.exp10) return;
    const L = prep('w4LeftCanvas', 275), R = prep('w4RightCanvas', 275);
    if (!L || !R) return;
    const gl = L.g, gr = R.g;

    if (w4Tab === 'exp10') {
      const e10 = D.exp10, st = e10.states[w4Exp10State], fit = e10.fit;
      $('w4Title').textContent = 'Exp 10 · Heading-Aligned Two-Axis MEC Sweeps (8.16 Hz Forward vs 4.1 Hz Lateral)';
      $('w4LeftTitle').textContent = `Theta-Excess Lag Curves: Parallel ∥ vs Perpendicular ⊥ (${w4Exp10State.toUpperCase()}, ${st.speedCmS} cm/s)`;
      $('w4LeftMeta').textContent = '∥ peaks 60/160 ms (trough 120 ms) · ⊥ peaks 100–120 ms';
      $('w4RightTitle').textContent = 'Subset-A Theta-Phase Forward Sweep e∥(φ_θ) & Cycle Rebound';
      $('w4RightMeta').textContent = `Fast fit · in-sample R² ${fit.oscR2.toFixed(3)} · boundary damping ${fit.damping.toFixed(3)}`;

      const pL = 46, pR = 20, pT = 22, pB = 34, pw = L.w - pL - pR, ph = L.h - pT - pB;
      const sx = ms => pL + ((ms - 10) / 230) * pw;
      const sy = v => pT + (1 - v / 32) * ph;
      [0, 10, 20, 30].forEach(v => {
        const y = sy(v);
        gl.strokeStyle = COL.grid; gl.beginPath(); gl.moveTo(pL, y); gl.lineTo(L.w - pR, y); gl.stroke();
        txt(gl, pL - 6, y + 3.5, `${v}`, COL.muted, 'right', 9.5, false, true);
      });
      [60, 120].forEach((ms, idx) => {
        gl.save(); gl.setLineDash([4, 3]); gl.strokeStyle = idx === 0 ? COL.verm : COL.cobalt; gl.lineWidth = 1.2;
        gl.beginPath(); gl.moveTo(sx(ms), pT); gl.lineTo(sx(ms), L.h - pB); gl.stroke(); gl.restore();
      });
      const drawLag = (arr, col) => {
        gl.strokeStyle = col; gl.lineWidth = 2.3; gl.beginPath();
        arr.forEach((v, i) => { const x = sx(e10.lagsMs[i]), y = sy(v); i ? gl.lineTo(x, y) : gl.moveTo(x, y); });
        gl.stroke();
        arr.forEach((v, i) => { gl.fillStyle = col; gl.beginPath(); gl.arc(sx(e10.lagsMs[i]), sy(v), 3.1, 0, Math.PI * 2); gl.fill(); });
      };
      drawLag(st.parThetaExcess, COL.verm);
      drawLag(st.perpThetaExcess, COL.cobalt);
      [20, 60, 120, 180, 240].forEach(ms => txt(gl, sx(ms), L.h - 12, `${ms} ms`, COL.muted, 'center', 9.5, false, true));
      txt(gl, L.w - pR - 4, pT + 12, '● Parallel ∥ (8.16 Hz)', COL.verm, 'right', 9.5, true);
      txt(gl, L.w - pR - 4, pT + 26, '● Perpendicular ⊥ (~4.1 Hz)', COL.cobalt, 'right', 9.5, true);

      const rL = 46, rR = 20, rT = 22, rB = 34, rw = R.w - rL - rR, rh = R.h - rT - rB;
      const sxp = deg => rL + ((deg + 180) / 360) * rw;
      const syp = cm => rT + (1 - (cm + 1.0) / 5.0) * rh;
      [-1, 0, 1, 2, 3, 4].forEach(v => {
        const y = syp(v);
        gr.strokeStyle = v === 0 ? COL.ink2 : COL.grid; gr.beginPath(); gr.moveTo(rL, y); gr.lineTo(R.w - rR, y); gr.stroke();
        txt(gr, rL - 6, y + 3.5, `${v}`, COL.muted, 'right', 9.5, false, true);
      });
      const drawPh = (arr, col, dash) => {
        gr.save(); if (dash) gr.setLineDash([4, 3]);
        gr.strokeStyle = col; gr.lineWidth = dash ? 1.8 : 2.2; gr.beginPath();
        arr.forEach((v, i) => { const x = sxp(st.phaseDeg[i]), y = syp(v); i ? gr.lineTo(x, y) : gr.moveTo(x, y); });
        gr.stroke(); gr.restore();
        if (!dash) arr.forEach((v, i) => { gr.fillStyle = col; gr.beginPath(); gr.arc(sxp(st.phaseDeg[i]), syp(v), 3.1, 0, Math.PI * 2); gr.fill(); });
      };
      drawPh(st.phaseParNull, COL.muted, true);
      drawPh(st.phaseParB, COL.verm, false);
      drawPh(st.phaseParC, COL.ochre, true);
      [-180, -90, 0, 90, 180].forEach(d => txt(gr, sxp(d), R.h - 12, `${d}°`, COL.muted, 'center', 9, false, true));
      txt(gr, R.w - rR - 4, rT + 12, `● Split B / -- Split C (r=${st.profileCorrPar.toFixed(2)})`, COL.verm, 'right', 9.2, true);
      txt(gr, R.w - rR - 4, rT + 25, `-- θ-replay null (${st.forwardNullAmpCm} cm)`, COL.muted, 'right', 9.2, true);

      const idx120 = e10.lagsMs.indexOf(120);
      const ratio120 = st.perpThetaExcess[idx120] / Math.max(0.01, st.parThetaExcess[idx120]);
      const cyc = st.cycleObsPerp;
      $('w4Readout').textContent = `In ${w4Exp10State} (${st.speedCmS} cm/s): forward theta sweep spans ${st.forwardAmpCm} cm (null ${st.forwardNullAmpCm} cm); at 120 ms perpendicular excess is ${ratio120.toFixed(2)}× parallel (${st.perpThetaExcess[idx120]} vs ${st.parThetaExcess[idx120]} cm²), and lateral position correlation shifts ${cyc[0].toFixed(3)} → ${cyc[1].toFixed(3)} (T_θ) → ${cyc[2].toFixed(3)} (2T_θ).`;
      $('w4Kpis').innerHTML = `
        <div class="kpi"><span>Forward Sweep</span><strong class="teal">${st.forwardAmpCm} cm</strong></div>
        <div class="kpi"><span>⊥ / ∥ at 120 ms</span><strong>${ratio120.toFixed(2)}×</strong></div>
        <div class="kpi"><span>2T_θ Lateral r</span><strong>${cyc[1].toFixed(3)}→${cyc[2].toFixed(3)}</strong></div>
        <div class="kpi"><span>2D Osc R²</span><strong class="teal">+${fit.oscR2.toFixed(3)}</strong></div>`;
    } else if (w4Tab === 'exp11') {
      const e11 = D.exp11;
      $('w4Title').textContent = 'Exp 11 · Gamma–Poisson Calibration Trade-Off & 8-Area Visual Hierarchy';
      if (w4Exp11Mode === 'pareto') {
        const rows = e11.vispPareto.full_qc;
        $('w4LeftTitle').textContent = 'VISp Calibration vs OOD Power Pareto (Exact c=1 + Spikes, 5 Sessions)';
        $('w4LeftMeta').textContent = 'Lower tilt (left) + higher AUROC (top) = better';
        $('w4RightTitle').textContent = 'VISp Exact-Matched AUROC & held-out TPR by Detector';
        $('w4RightMeta').textContent = 'Quadratic NB-z flattens FPR but shrinks high-rate OOD';

        const pL = 48, pR = 24, pT = 22, pB = 34, pw = L.w - pL - pR, ph = L.h - pT - pB;
        const sx = tilt => pL + (tilt / 14) * pw;
        const sy = au => pT + (1 - (au - 0.62) / 0.43) * ph;
        [0.65, 0.75, 0.85, 0.95].forEach(v => {
          const y = sy(v);
          gl.strokeStyle = COL.grid; gl.beginPath(); gl.moveTo(pL, y); gl.lineTo(L.w - pR, y); gl.stroke();
          txt(gl, pL - 6, y + 3.5, v.toFixed(2), COL.muted, 'right', 9.5, false, true);
        });
        [2, 5, 8, 11, 14].forEach(v => txt(gl, sx(v), L.h - 12, `${v} pp`, COL.muted, 'center', 9, false, true));
        const colMap = { raw_residual: COL.muted, poisson_z_residual: COL.cobalt, nb_z_pop_residual: COL.plum, nb_z_eb_residual: COL.verm, anscombe_residual: COL.teal, nb_vs_residual: COL.ochre, rate_conditioned_quantile_nb_vs: COL.ink };
        const offMap = {
          anscombe_residual: [-8, -10, 'right', false],
          poisson_z_residual: [-8, 3, 'right', false],
          rate_conditioned_quantile_nb_vs: [-8, 12, 'right', false],
          raw_residual: [-8, 28, 'right', true],
          nb_vs_residual: [-8, 43, 'right', true],
          nb_z_eb_residual: [9, -6, 'left', false],
          nb_z_pop_residual: [9, 9, 'left', false],
        };
        rows.forEach(r => {
          const x = sx(r.tiltPP), y = sy(r.aurocC1), c = colMap[r.id] || COL.ink;
          gl.fillStyle = c; gl.beginPath(); gl.arc(x, y, 4.8, 0, Math.PI * 2); gl.fill();
          const [dx, dy, al, leader] = offMap[r.id] || [8, 3, 'left', false];
          if (leader) {
            gl.save(); gl.strokeStyle = c; gl.globalAlpha = 0.55; gl.lineWidth = 1;
            gl.beginPath(); gl.moveTo(x, y + 4); gl.lineTo(x + dx + 2, y + dy - 3); gl.stroke(); gl.restore();
          }
          txt(gl, x + dx, y + dy, r.label, c, al, 8.9, true);
        });

        const bL = 108, bR = 46, bT = 22, bB = 16, bw = R.w - bL - bR, bh = (R.h - bT - bB) / rows.length;
        txt(gr, bL, 12, 'Dark = AUROC · Light = held-out TPR', COL.muted, 'left', 9.2, true);
        rows.forEach((r, i) => {
          const y = bT + i * bh, c = colMap[r.id] || COL.ink;
          txt(gr, bL - 6, y + bh / 2 + 2, r.label, COL.ink, 'right', 9.4, true);
          gr.fillStyle = c; gr.fillRect(bL, y + 3, bw * r.aurocC1, (bh - 8) * 0.52);
          gr.globalAlpha = 0.40; gr.fillRect(bL, y + 3 + (bh - 8) * 0.56, bw * (r.tprC1Pct / 100), (bh - 8) * 0.44); gr.globalAlpha = 1;
          txt(gr, bL + bw * r.aurocC1 + 4, y + 3 + (bh - 8) * 0.42, r.aurocC1.toFixed(3), COL.ink, 'left', 8.8, true, true);
          txt(gr, bL + bw * (r.tprC1Pct / 100) + 4, y + 3 + (bh - 8) * 0.96, `${r.tprC1Pct.toFixed(0)}%`, COL.muted, 'left', 8.5, false, true);
        });
        $('w4Readout').textContent = 'NB-z (EB) cuts contrast-FPR tilt 3.04× (12.33 → 4.06 pp; 1.87 pp at N=50) but quadratic variance standardization drops OOD AUROC to 0.681; concave Anscombe (0.971 / 70.4% TPR) and Rate-q95 NB-VS (0.953 / 72.7% TPR) retain more detection power.';
        $('w4Kpis').innerHTML = `
          <div class="kpi"><span>NB-z EB Tilt</span><strong class="teal">4.06 pp</strong></div>
          <div class="kpi"><span>NB-z EB AUROC</span><strong class="verm">0.681</strong></div>
          <div class="kpi"><span>Anscombe AUROC</span><strong class="teal">0.971</strong></div>
          <div class="kpi"><span>Rate-q95 NB-VS</span><strong class="teal">72.7% TPR</strong></div>`;
      } else {
        const mode = w4Exp11Mode, areas = e11.areas[mode];
        const spC1 = e11.spearman[`${mode}|nb_vs_residual_exact_contrast=1+spikes_auroc`];
        const spAll = e11.spearman[`${mode}|nb_vs_residual_all_auroc`];
        $('w4LeftTitle').textContent = `Subspace OOD AUROC Along 8-Area Visual Hierarchy (${mode === 'matched' ? 'N=50 Matched' : 'Full Populations'})`;
        $('w4LeftMeta').textContent = `NB-VS c=1 ρ = +${spC1.rho.toFixed(3)} (p = ${spC1.pExact.toFixed(4)})`;
        $('w4RightTitle').textContent = 'Gamma–Poisson Shape α̂ = 1/φ > 1 & NB-z EB Tilt Across All 8 Areas';
        $('w4RightMeta').textContent = 'Fitted shapes exceed 1 · exploratory analysis';

        const pL = 46, pR = 20, pT = 22, pB = 34, pw = L.w - pL - pR, ph = L.h - pT - pB;
        const sx = sc => pL + ((sc + 0.58) / 1.08) * pw;
        const sy = au => pT + (1 - (au - 0.60) / 0.42) * ph;
        [0.65, 0.75, 0.85, 0.95].forEach(v => {
          const y = sy(v);
          gl.strokeStyle = COL.grid; gl.beginPath(); gl.moveTo(pL, y); gl.lineTo(L.w - pR, y); gl.stroke();
          txt(gl, pL - 6, y + 3.5, v.toFixed(2), COL.muted, 'right', 9.5, false, true);
        });
        const drawH = (key, col, dash) => {
          gl.save(); if (dash) gl.setLineDash([4, 3]);
          gl.strokeStyle = col; gl.lineWidth = 2.1; gl.beginPath();
          areas.forEach((a, i) => { const x = sx(a.score), y = sy(a[key]); i ? gl.lineTo(x, y) : gl.moveTo(x, y); });
          gl.stroke(); gl.restore();
          areas.forEach(a => {
            const x = sx(a.score), y = sy(a[key]);
            gl.fillStyle = col; gl.beginPath(); gl.arc(x, y, 3.6, 0, Math.PI * 2); gl.fill();
          });
        };
        drawH('ansC1', COL.teal, false);
        drawH('nbVsC1', COL.cobalt, true);
        drawH('ansAll', COL.ochre, false);
        areas.forEach(a => {
          const below = (a.area === 'VISrl' || a.area === 'LP');
          const yLab = below ? sy(Math.min(a.ansAll, a.nbVsC1)) + 15 : sy(a.ansC1) - 10;
          const xOff = a.area === 'VISrl' ? 4 : (a.area === 'VISal' ? -4 : 0);
          txt(gl, sx(a.score) + xOff, yLab, a.area, COL.ink, 'center', 8.8, true);
        });
        [-0.5, -0.2, 0.1, 0.4].forEach(v => txt(gl, sx(v), L.h - 12, v.toFixed(1), COL.muted, 'center', 9, false, true));
        txt(gl, L.w - pR - 4, L.h - pB - 28, '● Anscombe c=1', COL.teal, 'right', 9.0, true);
        txt(gl, L.w - pR - 4, L.h - pB - 16, '-- NB-VS c=1', COL.cobalt, 'right', 9.0, true);
        txt(gl, L.w - pR - 4, L.h - pB - 4, '● Anscombe all', COL.ochre, 'right', 9.0, true);

        const bL = 56, bR = 46, bT = 22, bB = 18, bw = R.w - bL - bR, bh = (R.h - bT - bB) / areas.length;
        txt(gr, bL, 12, 'Teal = Implied Gamma α̂ (all > 1) · Right = NB-z EB tilt', COL.muted, 'left', 9.0, true);
        areas.forEach((a, i) => {
          const y = bT + i * bh;
          txt(gr, bL - 6, y + bh / 2 + 2, a.area, COL.ink, 'right', 9.5, true);
          gr.fillStyle = (a.area === 'LGd' || a.area === 'LP') ? COL.slate : COL.teal;
          gr.fillRect(bL, y + 4, bw * (a.alpha / 11.5), bh - 9);
          txt(gr, bL + bw * (a.alpha / 11.5) + 5, y + bh / 2 + 2, `α=${a.alpha.toFixed(1)}`, COL.ink, 'left', 8.8, true, true);
          txt(gr, R.w - 4, y + bh / 2 + 2, `${a.nbEbTilt.toFixed(1)}pp`, COL.cobalt, 'right', 8.8, true, true);
        });
        const lgd = areas.find(a => a.area === 'LGd'), am = areas.find(a => a.area === 'VISam');
        $('w4Readout').textContent = `Across 8 visual areas (${mode === 'matched' ? 'N=50 count-matched' : 'full populations'}), subspace OOD AUROC climbs from thalamus LGd (${lgd.ansAll} all / ${lgd.ansC1} c=1) to higher cortex VISam (${am.ansAll} / ${am.ansC1}; NB-VS c=1 Spearman ρ = +${spC1.rho.toFixed(3)}, p = ${spC1.pExact.toFixed(4)}). Exploratory among ${e11.nCorrelations} correlations, superseded by Exp 13 and 16.`;
        $('w4Kpis').innerHTML = `
          <div class="kpi"><span>LGd Thalamus</span><strong>${lgd.ansC1.toFixed(3)}</strong></div>
          <div class="kpi"><span>VISam AUROC</span><strong class="teal">${am.ansC1.toFixed(3)}</strong></div>
          <div class="kpi"><span>Spearman c=1</span><strong class="teal">ρ=+${spC1.rho.toFixed(3)}</strong></div>
          <div class="kpi"><span>Spearman All</span><strong>ρ=+${spAll.rho.toFixed(3)}</strong></div>`;
      }
    } else {
      const e12 = D.exp12;
      $('w4Title').textContent = 'Exp 12 · Spiking Bistable Phase Boundaries (M=1..1024) & 6-Ring DoubleHub DH6';
      if (w4Exp12Part === 'partA') {
        const pa = e12.partA, ms = pa.mValues;
        $('w4LeftTitle').textContent = 'Two Spiking Boundaries: OFF Barrier (M≥4) vs Goldstone Drift (1/√M)';
        $('w4LeftMeta').textContent = '40 Hz peak + 0.5 Hz bg · 128×M neurons/ring · 64 seeds';
        $('w4RightTitle').textContent = '4-Ring Spiking Strict Recall: Star4 vs P4 Center on 213 & 321';
        $('w4RightMeta').textContent = `M=1024: +${pa.gap1024PP.toFixed(1)} pp gap · +${pa.inter1024PP.toFixed(1)} pp interaction`;

        const pL = 44, pR = 20, pT = 22, pB = 34, pw = L.w - pL - pR, ph = L.h - pT - pB;
        const sx = i => pL + (i / (ms.length - 1)) * pw;
        const sy = v => pT + (1 - v / 134) * ph;
        [0, 25, 50, 75, 100].forEach(v => {
          const y = sy(v);
          gl.strokeStyle = COL.grid; gl.beginPath(); gl.moveTo(pL, y); gl.lineTo(L.w - pR, y); gl.stroke();
          txt(gl, pL - 6, y + 3.5, `${v}`, COL.muted, 'right', 9.2, false, true);
        });
        const drawM = (arr, col, dash) => {
          gl.save(); if (dash) gl.setLineDash([4, 3]);
          gl.strokeStyle = col; gl.lineWidth = 2.2; gl.beginPath();
          arr.forEach((v, i) => { const x = sx(i), y = sy(v); i ? gl.lineTo(x, y) : gl.moveTo(x, y); });
          gl.stroke(); gl.restore();
          arr.forEach((v, i) => { gl.fillStyle = col; gl.beginPath(); gl.arc(sx(i), sy(v), 3.3, 0, Math.PI * 2); gl.fill(); });
        };
        drawM(pa.offIgnPct, COL.verm, false);
        drawM(pa.relayStrictPct, COL.teal, false);
        drawM(pa.driftDeg, COL.cobalt, true);
        ms.forEach((m, i) => txt(gl, sx(i), L.h - 12, `M=${m}`, COL.muted, 'center', 9, false, true));
        txt(gl, pL + pw * 0.48, pT + 8, '● OFF ignitions (%)', COL.verm, 'center', 8.9, true);
        txt(gl, pL + pw * 0.48, pT + 20, '● 2 s relay recall (%)', COL.teal, 'center', 8.9, true);
        txt(gl, pL + pw * 0.48, pT + 32, '-- 2 s drift (°)', COL.cobalt, 'center', 8.9, true);

        const rL = 44, rR = 20, rT = 22, rB = 34, rw = R.w - rL - rR, rh = R.h - rT - rB;
        const sxr = i => rL + (i / (ms.length - 1)) * rw;
        const syr = v => rT + (1 - v / 110) * rh;
        [0, 25, 50, 75, 100].forEach(v => {
          const y = syr(v);
          gr.strokeStyle = COL.grid; gr.beginPath(); gr.moveTo(rL, y); gr.lineTo(R.w - rR, y); gr.stroke();
          txt(gr, rL - 6, y + 3.5, `${v}%`, COL.muted, 'right', 9.2, false, true);
        });
        const drawR = (arr, col, dash) => {
          gr.save(); if (dash) gr.setLineDash([4, 3]);
          gr.strokeStyle = col; gr.lineWidth = 2.2; gr.beginPath();
          arr.forEach((v, i) => { const x = sxr(i), y = syr(v); i ? gr.lineTo(x, y) : gr.moveTo(x, y); });
          gr.stroke(); gr.restore();
          arr.forEach((v, i) => { gr.fillStyle = col; gr.beginPath(); gr.arc(sxr(i), syr(v), 3.3, 0, Math.PI * 2); gr.fill(); });
        };
        drawR(pa.star321, COL.teal, false);
        drawR(pa.star213, '#14b8a6', true);
        drawR(pa.p4_213, COL.cobalt, false);
        drawR(pa.p4_321, COL.verm, false);
        ms.forEach((m, i) => txt(gr, sxr(i), R.h - 12, `M=${m}`, COL.muted, 'center', 9, false, true));
        txt(gr, rL + 6, rT + 12, '● Star4 321 (98.4%)', COL.teal, 'left', 9.0, true);
        txt(gr, rL + 6, rT + 25, '● P4 213 (89.1%)', COL.cobalt, 'left', 9.0, true);
        txt(gr, rL + 6, rT + 38, '● P4 321 (6.2%)', COL.verm, 'left', 9.0, true);

        $('w4Readout').textContent = `At tested M ≥ 4 we saw 0/64 OFF ignitions, with ${pa.offViolations[pa.mValues.indexOf(4)]}/64 OFF violations at M=4. Meanwhile, Goldstone drift falls as 1/√M (74.8° → 4.5°). At M=1024, Star4 hits 98.4% on both 213 and 321 vs P4 89.1% (213) / 6.25% (321) (+${pa.inter1024PP.toFixed(1)} pp interaction; P4 213 missed the specified analysis criterion of 90% by 1 seed: 57/64).`;
        $('w4Kpis').innerHTML = `
          <div class="kpi"><span>OFF ignitions · M ≥ 4</span><strong class="teal">0/64</strong></div>
          <div class="kpi"><span>M=1024 Drift</span><strong>4.54°</strong></div>
          <div class="kpi"><span>Star4 · 321</span><strong class="teal">98.4%</strong></div>
          <div class="kpi"><span>Interaction</span><strong class="teal">+${pa.inter1024PP.toFixed(1)} pp</strong></div>`;
      } else {
        const pb = e12.partB, tr = pb.traces, gs = pb.graphs;
        $('w4LeftTitle').textContent = '6-Ring Double-Swap (23)(45) Hub Traces: DH6 (164 ms) vs Star6 (374 ms)';
        $('w4LeftMeta').textContent = `${pb.speedupVsStar6}× physical speedup via 2 concurrent hubs`;
        $('w4RightTitle').textContent = 'All 23 Non-Identity S₄ Permutations: Intact vs Hub-0 Lesion';
        $('w4RightMeta').textContent = 'DH6 retains 100% survival vs 0% for Star6';

        const pL = 42, pR = 16, pT = 22, pB = 34, pw = L.w - pL - pR, ph = L.h - pT - pB;
        const sx = ms => pL + (ms / 500) * pw;
        const sy = v => pT + (1 - v / 1.15) * ph;
        [0, 0.5, 1.0].forEach(v => {
          const y = sy(v);
          gl.strokeStyle = COL.grid; gl.beginPath(); gl.moveTo(pL, y); gl.lineTo(L.w - pR, y); gl.stroke();
          txt(gl, pL - 6, y + 3.5, v.toFixed(1), COL.muted, 'right', 9.2, false, true);
        });
        const drawTr = (arr, col, dash) => {
          gl.save(); if (dash) gl.setLineDash([4, 3]);
          gl.strokeStyle = col; gl.lineWidth = 2.1; gl.beginPath();
          arr.forEach((v, i) => { const x = sx(tr.tMs[i]), y = sy(v); i ? gl.lineTo(x, y) : gl.moveTo(x, y); });
          gl.stroke(); gl.restore();
        };
        drawTr(tr.star6Hub0, COL.verm, false);
        drawTr(tr.dh6Hub0, COL.teal, false);
        drawTr(tr.dh6Hub1, COL.cobalt, true);
        [[164, COL.teal, 'DH6 164ms'], [374, COL.verm, 'Star6 374ms']].forEach(([ms, col, lab]) => {
          gl.save(); gl.setLineDash([3, 3]); gl.strokeStyle = col; gl.beginPath(); gl.moveTo(sx(ms), pT); gl.lineTo(sx(ms), L.h - pB); gl.stroke(); gl.restore();
          txt(gl, sx(ms) + 4, pT + 14, lab, col, 'left', 9.0, true);
        });
        [0, 100, 200, 300, 400, 500].forEach(ms => txt(gl, sx(ms), L.h - 12, `${ms} ms`, COL.muted, 'center', 9, false, true));

        const bL = 94, bR = 64, bT = 26, bB = 20, bw = R.w - bL - bR, bh = (R.h - bT - bB) / gs.length;
        txt(gr, bL, 14, '5 targets · intact / Hub-0 lesion · lock time', COL.muted, 'left', 9.0, true);
        gs.forEach((g0, i) => {
          const y = bT + i * bh;
          txt(gr, bL - 8, y + bh / 2 + 2, `${g0.topology} (ν=${g0.matchingNumber})`, COL.ink, 'right', 10, true);
          gr.fillStyle = COL.ink; gr.fillRect(bL, y + 6, bw * (g0.intactPct / 100), (bh - 14) * 0.46);
          gr.fillStyle = g0.lesionPct > 0 ? COL.teal : COL.verm;
          gr.fillRect(bL, y + 6 + (bh - 14) * 0.54, Math.max(4, bw * (g0.lesionPct / 100)), (bh - 14) * 0.46);
          txt(gr, R.w - 4, y + bh / 2 - 4, `${g0.lesionPct.toFixed(0)}% surv`, g0.lesionPct > 0 ? COL.teal : COL.verm, 'right', 9.2, true, true);
          txt(gr, R.w - 4, y + bh / 2 + 10, `${g0.doubleSwapMs.toFixed(0)} ms`, COL.ochre, 'right', 9.2, true, true);
        });
        $('w4Readout').textContent = `6-ring bistable S₄ routing (64 seeds × 24 permutations): intact Star6, DH6, and C6 all reach 100% strict recall. On commuting double-swap (23)(45), DH6 parallelizes across both hubs (164 vs 374 ms = ${pb.speedupVsStar6}× faster) and survives Hub-0 silencing at 100% (23/23 vs 0% for Star6).`;
        $('w4Kpis').innerHTML = `
          <div class="kpi"><span>DH6 Speedup</span><strong class="teal">${pb.speedupVsStar6}×</strong></div>
          <div class="kpi"><span>DH6 Lock</span><strong class="teal">164 ms</strong></div>
          <div class="kpi"><span>Star6 Lesion</span><strong class="verm">0.0%</strong></div>
          <div class="kpi"><span>DH6 Lesion</span><strong class="teal">100.0%</strong></div>`;
      }
    }
  }

  ['Exp10', 'Exp11', 'Exp12'].forEach(tag => {
    const el = $('w4Tab' + tag);
    if (!el) return;
    el.onclick = () => {
      w4Tab = tag.toLowerCase();
      setPressed(['w4TabExp10', 'w4TabExp11', 'w4TabExp12'], 'w4Tab' + tag);
      renderW4SubControls();
      paintWave4();
    };
  });
  renderW4SubControls();

  /* =========================================================================
   * 5D. WAVE-5 INTERACTIVE BENCH (EXP 13, EXP 14 & EXP 15)
   * ========================================================================= */
  let w5Tab = 'exp13';
  let w5Exp13View = 'thalamo';
  let w5Exp14View = 'locking';
  let w5Exp15View = 'lif';

  function renderW5SubControls() {
    const box = $('w5SubControls');
    if (!box) return;
    let items = [];
    if (w5Tab === 'exp13') {
      items = [
        { id: 'thalamo', label: 'Thalamocortical & Thinned' },
        { id: 'timecourse', label: '50 ms Wave & Running' },
      ];
    } else if (w5Tab === 'exp14') {
      items = [
        { id: 'locking', label: '7-Pair Locking & Rebound' },
        { id: 'turns', label: 'Turn Control & CAN Pacing' },
      ];
    } else {
      items = [
        { id: 'lif', label: 'Part A · Conductance LIF' },
        { id: 'bptt', label: 'Part B · Zero-Relay BPTT' },
      ];
    }
    box.innerHTML = '';
    items.forEach(it => {
      const b = document.createElement('button');
      const active = (w5Tab === 'exp13' && w5Exp13View === it.id)
        || (w5Tab === 'exp14' && w5Exp14View === it.id)
        || (w5Tab === 'exp15' && w5Exp15View === it.id);
      b.setAttribute('aria-pressed', active ? 'true' : 'false');
      if (active) b.className = 'teal-active';
      b.textContent = it.label;
      b.onclick = () => {
        if (w5Tab === 'exp13') w5Exp13View = it.id;
        else if (w5Tab === 'exp14') w5Exp14View = it.id;
        else w5Exp15View = it.id;
        renderW5SubControls();
        paintWave5();
      };
      box.appendChild(b);
    });
  }

  function paintWave5() {
    if (!$('w5LeftCanvas') || !D.exp13) return;
    const L = prep('w5LeftCanvas', 275), R = prep('w5RightCanvas', 275);
    if (!L || !R) return;
    const gl = L.g, gr = R.g;

    if (w5Tab === 'exp13') {
      const e13 = D.exp13, areas = e13.areas;
      $('w5Title').textContent = 'Exp 13 · 15-Session Allen Visual Pathway: Thalamocortical Step & Spike-Thinned Timing';
      if (w5Exp13View === 'thalamo') {
        $('w5LeftTitle').textContent = 'Anscombe OOD AUROC · session counts below each area';
        $('w5LeftMeta').textContent = `${e13.nPairedFull} paired sessions · full p=${e13.cortexMinusThalFullP.toFixed(6)} · N=30 p=${e13.cortexMinusThalM30P.toFixed(6)}`;
        $('w5RightTitle').textContent = 'Binomial-Thinned ΔAUROC (80–130 minus 30–80 ms · 0 Spike-Count Gap)';
        $('w5RightMeta').textContent = 'Thinned change · all trials and c=1 plus spikes';

        const pL = 42, pR = 12, pT = 28, pB = 34, pw = L.w - pL - pR, ph = L.h - pT - pB;
        const bw = pw / areas.length, sy = v => pT + (1 - (v - 0.55) / 0.50) * ph;
        [0.6, 0.7, 0.8, 0.9, 1.0].forEach(v => {
          const y = sy(v); gl.strokeStyle = COL.grid; gl.beginPath(); gl.moveTo(pL, y); gl.lineTo(L.w - pR, y); gl.stroke();
          txt(gl, pL - 6, y + 3.5, v.toFixed(1), COL.muted, 'right', 9.2, false, true);
        });
        const xDiv = pL + 2 * bw;
        gl.save(); gl.setLineDash([4, 3]); gl.strokeStyle = COL.muted; gl.beginPath(); gl.moveTo(xDiv, pT); gl.lineTo(xDiv, L.h - pB); gl.stroke(); gl.restore();
        areas.forEach((a, i) => {
          const x = pL + i * bw + 4, cw = (bw - 8) / 2;
          gl.fillStyle = i < 2 ? COL.slate : COL.ink;
          gl.fillRect(x, sy(a.fullC1), cw - 1, L.h - pB - sy(a.fullC1));
          gl.fillStyle = i < 2 ? '#94a3b8' : COL.teal;
          gl.fillRect(x + cw, sy(a.m30C1), cw - 1, L.h - pB - sy(a.m30C1));
          txt(gl, x + cw, L.h - 21, a.area, COL.ink2, 'center', 8.6, true);
          txt(gl, x + cw, L.h - 8, `${a.nSessFull}/${a.nSessM30}`, COL.muted, 'center', 8.5, false, true);
        });
        txt(gl, pL + 4, 13, 'Full / N=30 matched · c=1 + spikes', COL.teal, 'left', 9.0, true);

        const rL = 46, rR = 12, rT = 26, rB = 34, rw = R.w - rL - rR, rh = R.h - rT - rB;
        const rbw = rw / areas.length, syr = v => rT + (1 - (v + 0.06) / 0.21) * rh;
        [-0.04, 0, 0.05, 0.10, 0.14].forEach(v => {
          const y = syr(v); gr.strokeStyle = v === 0 ? COL.ink2 : COL.grid; gr.beginPath(); gr.moveTo(rL, y); gr.lineTo(R.w - rR, y); gr.stroke();
          txt(gr, rL - 5, y + 3.5, v.toFixed(2), COL.muted, 'right', 8.8, false, true);
        });
        const y0 = syr(0);
        areas.forEach((a, i) => {
          const x = rL + i * rbw + 4, cw = (rbw - 8) / 2;
          const drawB = (val, x0, col) => {
            const yv = syr(val);
            gr.fillStyle = col;
            gr.fillRect(x0, Math.min(y0, yv), cw - 1, Math.abs(yv - y0));
          };
          drawB(a.thinDeltaAll, x, COL.teal);
          drawB(a.thinDeltaC1, x + cw, COL.cobalt);
          txt(gr, x + cw, R.h - 12, a.area, COL.ink2, 'center', 8.6, true);
        });
        txt(gr, rL + 4, 12, '■ All trials (thinned)   ■ c=1+spikes (thinned)', COL.cobalt, 'left', 9.0, true);
        const { full, matched_30: m30 } = e13.independent;
        const am = areas.find(a => a.area === 'VISam');
        $('w5Readout').textContent = `After excluding the five pilot sessions, cortex − thalamus was +${full.delta.toFixed(3)} full and +${m30.delta.toFixed(3)} at N=30, both ${full.nPositive}/${full.nSessions} positive (p=${full.p.toFixed(5)}). Thinned VISam increased in both analyses (p=${am.thinPC1.toFixed(6)}). Timing cannot establish a recurrent mechanism.`;
        $('w5Kpis').innerHTML = `
          <div class="kpi"><span>Cortex − thalamus</span><strong class="teal">+${e13.cortexMinusThalFull.toFixed(3)} / +${e13.cortexMinusThalM30.toFixed(3)}</strong></div>
          <div class="kpi"><span>Thinned VISam</span><strong class="teal">+${am.thinDeltaC1.toFixed(3)} / +${am.thinDeltaAll.toFixed(3)}</strong></div>
          <div class="kpi"><span>LP · full / N=30</span><strong>${areas[1].nSessFull} / ${areas[1].nSessM30}</strong></div>
          <div class="kpi"><span>Independent replication</span><strong class="teal">${full.nPositive} / ${full.nSessions}</strong></div>`;
      } else {
        $('w5LeftTitle').textContent = 'Equal-Duration 50 ms Time-Course (c=1+spikes): Thalamus Early vs HVA Surge';
        $('w5LeftMeta').textContent = '30–80 → 80–130 → 130–180 → 180–230 ms';
        $('w5RightTitle').textContent = 'Behavioral State: Stationary vs Running Anscombe OOD (All 8 Areas)';
        $('w5RightMeta').textContent = 'Descriptive cortical trend · n=4–5 · p=0.0625–0.125';

        const pL = 44, pR = 30, pT = 26, pB = 34, pw = L.w - pL - pR, ph = L.h - pT - pB;
        const sx = i => pL + (i / 3) * pw, sy = v => pT + (1 - (v - 0.56) / 0.44) * ph;
        [0.6, 0.7, 0.8, 0.9, 1.0].forEach(v => {
          const y = sy(v); gl.strokeStyle = COL.grid; gl.beginPath(); gl.moveTo(pL, y); gl.lineTo(L.w - pR, y); gl.stroke();
          txt(gl, pL - 6, y + 3.5, v.toFixed(1), COL.muted, 'right', 9.2, false, true);
        });
        [['LGd', COL.verm, true], ['LP', COL.ochre, true], ['VISp', COL.ink, false], ['VISal', COL.cobalt, false], ['VISam', COL.teal, false]].forEach(([nm, col, dash]) => {
          const a = areas.find(x => x.area === nm);
          gl.save(); if (dash) gl.setLineDash([4, 3]);
          gl.strokeStyle = col; gl.lineWidth = 2.1; gl.beginPath();
          a.winC1.forEach((v, i) => { i ? gl.lineTo(sx(i), sy(v)) : gl.moveTo(sx(i), sy(v)); });
          gl.stroke(); gl.restore();
          a.winC1.forEach((v, i) => { gl.fillStyle = col; gl.beginPath(); gl.arc(sx(i), sy(v), 3.1, 0, Math.PI * 2); gl.fill(); });
        });
        e13.windows.forEach((wl, i) => txt(gl, sx(i), L.h - 12, wl, COL.muted, 'center', 8.5, false, true));
        txt(gl, L.w - pR - 2, 12, '— VISam/VISal/VISp   -- LGd/LP', COL.teal, 'right', 8.8, true);

        const rL = 44, rR = 12, rT = 26, rB = 34, rw = R.w - rL - rR, rh = R.h - rT - rB;
        const rbw = rw / areas.length, syr = v => rT + (1 - (v - 0.70) / 0.34) * rh;
        [0.75, 0.85, 0.95, 1.0].forEach(v => {
          const y = syr(v); gr.strokeStyle = COL.grid; gr.beginPath(); gr.moveTo(rL, y); gr.lineTo(R.w - rR, y); gr.stroke();
          txt(gr, rL - 5, y + 3.5, v.toFixed(2), COL.muted, 'right', 8.8, false, true);
        });
        areas.forEach((a, i) => {
          const x = rL + i * rbw + 4, cw = (rbw - 8) / 2;
          gr.fillStyle = COL.slate; gr.fillRect(x, syr(a.statAuroc), cw - 1, R.h - rB - syr(a.statAuroc));
          gr.fillStyle = COL.verm; gr.fillRect(x + cw, syr(a.runAuroc), cw - 1, R.h - rB - syr(a.runAuroc));
          txt(gr, x + cw, R.h - 12, a.area, COL.ink2, 'center', 8.6, true);
        });
        txt(gr, rL + 4, 12, '■ Stationary   ■ Running (6/6 cortical areas ↑)', COL.verm, 'left', 9.0, true);
        $('w5Readout').textContent = 'Equal-duration 50 ms wave separates thalamus (peaking at 30–80 ms) from higher visual cortex (surging at 80–130 ms: VISam 0.846 → 0.954, VISal 0.872 → 0.949). Running AUROC was descriptively higher in six cortical areas (VISp 0.911 → 0.948, VISam 0.959 → 0.997) while LGd remains flat.';
        $('w5Kpis').innerHTML = `
          <div class="kpi"><span>VISam 30→130</span><strong class="teal">0.846→0.954</strong></div>
          <div class="kpi"><span>VISal 30→130</span><strong class="teal">0.872→0.949</strong></div>
          <div class="kpi"><span>Running VISam</span><strong class="teal">0.997</strong></div>
          <div class="kpi"><span>Running LGd</span><strong>0.800→0.788</strong></div>`;
      }
    } else if (w5Tab === 'exp14') {
      const e14 = D.exp14;
      $('w5Title').textContent = 'Exp 14 · Simultaneous Multi-Module MEC Locking (7 dependent pairs, 2 rats), Turn Control & 2D Grid CAN';
      if (w5Exp14View === 'locking') {
        $('w5LeftTitle').textContent = 'Zero-Shared-Neuron Cross-Module PLV (7 Simultaneous Anatomical Pairs)';
        $('w5LeftMeta').textContent = `PLV_⊥ = ${e14.locking.highObs.plvPerp.toFixed(3)} (8.4× null) · max 0.821`;
        $('w5RightTitle').textContent = 'Cross-Module Lateral Correlation Rebound (0 → 120 → 240 ms)';
        $('w5RightMeta').textContent = '3.35× 2T_θ rebound (0.048 → 0.162) across disjoint modules';

        const pL = 44, pR = 30, pT = 26, pB = 34, pw = L.w - pL - pR, ph = L.h - pT - pB;
        const cats = [
          ['Fast Obs', e14.locking.highObs.plvPar, e14.locking.highObs.plvPerp],
          ['Immobile', e14.locking.immObs.plvPar, e14.locking.immObs.plvPerp],
          ['θ-Replay Null', e14.locking.highNull.plvPar, e14.locking.highNull.plvPerp],
        ];
        const bw = pw / cats.length, sy = v => pT + (1 - v / 0.82) * ph;
        [0, 0.2, 0.4, 0.6, 0.8].forEach(v => {
          const y = sy(v); gl.strokeStyle = COL.grid; gl.beginPath(); gl.moveTo(pL, y); gl.lineTo(L.w - pR, y); gl.stroke();
          txt(gl, pL - 6, y + 3.5, v.toFixed(1), COL.muted, 'right', 9.2, false, true);
        });
        cats.forEach(([lab, vp, vq], i) => {
          const x = pL + i * bw + 14, cw = (bw - 28) / 2;
          gl.fillStyle = COL.verm; gl.fillRect(x, sy(vp), cw - 2, L.h - pB - sy(vp));
          gl.fillStyle = COL.cobalt; gl.fillRect(x + cw, sy(vq), cw - 2, L.h - pB - sy(vq));
          txt(gl, x + cw / 2 - 1, sy(vp) - 7, vp.toFixed(2), COL.verm, 'center', 8.8, true, true);
          txt(gl, x + cw * 1.5 - 1, sy(vq) - 7, vq.toFixed(2), COL.cobalt, 'center', 8.8, true, true);
          txt(gl, x + cw, L.h - 12, lab, COL.ink2, 'center', 9.0, true);
        });
        txt(gl, L.w - pR - 2, 12, '■ PLV ∥ (8.16 Hz)   ■ PLV ⊥ (~4.1 Hz)', COL.cobalt, 'right', 8.8, true);

        const rL = 46, rR = 18, rT = 24, rB = 34, rw = R.w - rL - rR, rh = R.h - rT - rB;
        const sx = ms => rL + (ms / 240) * rw, syr = v => rT + (1 - v / 0.42) * rh;
        [0, 0.1, 0.2, 0.3, 0.4].forEach(v => {
          const y = syr(v); gr.strokeStyle = COL.grid; gr.beginPath(); gr.moveTo(rL, y); gr.lineTo(R.w - rR, y); gr.stroke();
          txt(gr, rL - 6, y + 3.5, v.toFixed(1), COL.muted, 'right', 9.0, false, true);
        });
        const drawC = (arr, col, dash) => {
          gr.save(); if (dash) gr.setLineDash([4, 3]);
          gr.strokeStyle = col; gr.lineWidth = 2.2; gr.beginPath();
          arr.forEach((v, i) => { i ? gr.lineTo(sx(e14.cycLagsMs[i]), syr(v)) : gr.moveTo(sx(e14.cycLagsMs[i]), syr(v)); });
          gr.stroke(); gr.restore();
          if (!dash) arr.forEach((v, i) => { gr.fillStyle = col; gr.beginPath(); gr.arc(sx(e14.cycLagsMs[i]), syr(v), 3.4, 0, Math.PI * 2); gr.fill(); });
        };
        drawC(e14.cycFast, COL.teal, false);
        drawC(e14.cycNull, COL.ochre, true);
        drawC(e14.cycImm, COL.slate, true);
        e14.cycLagsMs.forEach(ms => txt(gr, sx(ms), R.h - 12, `${ms} ms`, COL.muted, 'center', 9.0, false, true));
        txt(gr, R.w - rR - 4, rT + 12, '● Fast obs (3.35× 2T_θ rebound)', COL.teal, 'right', 9.0, true);
        txt(gr, R.w - rR - 4, rT + 25, '-- θ-replay null / Immobile', COL.ochre, 'right', 9.0, true);
        $('w5Readout').textContent = `Gardner reanalysis of ${e14.nPairs} dependent pairs from ${e14.nRats} rats. Disjoint modules showed lateral phase locking. Lateral excess was ${e14.ratio120.toFixed(2)}× forward at 120 ms. Correlation rebounded 3.35× at 2T_θ.`;
        $('w5Kpis').innerHTML = `
          <div class="kpi"><span>Cross-Mod PLV_⊥</span><strong class="teal">0.611 (8.4×)</strong></div>
          <div class="kpi"><span>Max Pair PLV_⊥</span><strong class="teal">0.821</strong></div>
          <div class="kpi"><span>120 ms ⊥ / ∥</span><strong>${e14.ratio120.toFixed(2)}×</strong></div>
          <div class="kpi"><span>240 ms Rebound</span><strong class="teal">3.35×</strong></div>`;
      } else {
        const tr = e14.turns, cp = e14.canPacing;
        $('w5LeftTitle').textContent = 'Behavioral Control: Open-Field Lateral Sweep vs Future Turn Horizon τ';
        $('w5LeftMeta').textContent = 'No positive same-side turn bias (movement partial r = −0.055 at 200 ms)';
        $('w5RightTitle').textContent = '2D Toroidal E–PV–Adaptation Grid CAN: 6 / 8 / 10 Hz Pacing Prediction';
        $('w5RightMeta').textContent = 'Rate model · see Exp 17 for the spiking comparison';

        const pL = 48, pR = 24, pT = 24, pB = 34, pw = L.w - pL - pR, ph = L.h - pT - pB;
        const sx = t => pL + ((t - 60) / 340) * pw, sy = v => pT + (1 - (v + 0.08) / 0.16) * ph;
        [-0.06, -0.03, 0, 0.03, 0.06].forEach(v => {
          const y = sy(v); gl.strokeStyle = v === 0 ? COL.ink2 : COL.grid; gl.beginPath(); gl.moveTo(pL, y); gl.lineTo(L.w - pR, y); gl.stroke();
          txt(gl, pL - 6, y + 3.5, v.toFixed(2), COL.muted, 'right', 8.8, false, true);
        });
        const drawT = (arr, col, dash) => {
          gl.save(); if (dash) gl.setLineDash([4, 3]);
          gl.strokeStyle = col; gl.lineWidth = 2.1; gl.beginPath();
          arr.forEach((v, i) => { i ? gl.lineTo(sx(tr.tausMs[i]), sy(v)) : gl.moveTo(sx(tr.tausMs[i]), sy(v)); });
          gl.stroke(); gl.restore();
        };
        drawT(tr.azRaw, COL.ochre, true);
        drawT(tr.movNull, COL.slate, true);
        drawT(tr.azPart, COL.teal, false);
        drawT(tr.movPart, COL.verm, false);
        [60, 150, 200, 300, 400].forEach(t => txt(gl, sx(t), L.h - 12, `${t} ms`, COL.muted, 'center', 8.8, false, true));
        txt(gl, L.w - pR - 4, pT + 10, '-- Azimuth raw / θ-null', COL.ochre, 'right', 8.8, true);
        txt(gl, L.w - pR - 4, L.h - pB - 8, '— Movement partial r (−0.055)', COL.verm, 'right', 8.8, true);

        const rL = 48, rR = 36, rT = 24, rB = 34, rw = R.w - rL - rR, rh = R.h - rT - rB;
        const sxp = i => rL + (i / 2) * rw, syp = v => rT + (1 - (v - 0.5) / 5.5) * rh;
        [1, 2, 3, 4, 5].forEach(v => {
          const y = syp(v); gr.strokeStyle = v === 4 ? COL.ochre : COL.grid;
          gr.save(); if (v === 4) gr.setLineDash([3, 3]);
          gr.beginPath(); gr.moveTo(rL, y); gr.lineTo(R.w - rR, y); gr.stroke(); gr.restore();
          txt(gr, rL - 6, y + 3.5, `${v} Hz`, COL.muted, 'right', 8.8, false, true);
        });
        gr.save(); gr.setLineDash([4, 3]); gr.strokeStyle = COL.cobalt; gr.lineWidth = 1.4;
        gr.beginPath(); gr.moveTo(sxp(0), syp(3)); gr.lineTo(sxp(2), syp(5)); gr.stroke(); gr.restore();
        const drawP = (arr, col, dash) => {
          gr.save(); if (dash) gr.setLineDash([4, 3]);
          gr.strokeStyle = col; gr.lineWidth = 2.3; gr.beginPath();
          arr.forEach((v, i) => { i ? gr.lineTo(sxp(i), syp(v)) : gr.moveTo(sxp(i), syp(v)); });
          gr.stroke(); gr.restore();
          arr.forEach((v, i) => { gr.fillStyle = col; gr.beginPath(); gr.arc(sxp(i), syp(v), 4.0, 0, Math.PI * 2); gr.fill(); });
        };
        drawP(cp.adaptPeakHz, COL.teal, false);
        drawP(cp.ablatePeakHz, COL.slate, true);
        cp.hz.forEach((f, i) => {
          txt(gr, sxp(i), R.h - 12, `${f} Hz θ`, COL.ink2, 'center', 9.0, true);
          txt(gr, sxp(i), syp(cp.adaptPeakHz[i]) - 11, `${cp.adaptPeakHz[i].toFixed(2)} Hz`, COL.teal, 'center', 8.8, true, true);
        });
        txt(gr, rL + 6, rT + 10, '● Adaptive CAN (g=0.078)  -- f_θ/2 & g=0', COL.teal, 'left', 8.8, true);
        $('w5Readout').textContent = 'Raw azimuth r ranged from +0.043 to −0.009 over 60–400 ms. After controlling for past curvature, movement partial r was −0.055 at 200 ms. The ~4 Hz floor belongs to this rate model. The Exp 17 spiking CAN supersedes it.';
        $('w5Kpis').innerHTML = `
          <div class="kpi"><span>Turn Partial r</span><strong class="verm">−0.055</strong></div>
          <div class="kpi"><span>CAN @ 8 Hz</span><strong class="teal">4.00 Hz</strong></div>
          <div class="kpi"><span>CAN @ 10 Hz</span><strong class="teal">4.97 Hz (f/2)</strong></div>
          <div class="kpi"><span>CAN @ 6 Hz</span><strong>4.03 Hz floor</strong></div>`;
      }
    } else {
      const e15 = D.exp15;
      $('w5Title').textContent = 'Exp 15 · Dale’s-Law Conductance LIF (NMDA-like filtering) & Zero-Relay BPTT Emergent Hubs';
      if (w5Exp15View === 'lif') {
        const lf = e15.lif;
        $('w5LeftTitle').textContent = 'Conductance LIF 4-Ring Routing: NMDA-like (M=16) Matches AMPA (M=256)';
        $('w5LeftMeta').textContent = '16× fewer at endpoint · 4× with continuous vacancy';
        $('w5RightTitle').textContent = 'Conductance-LIF 6-Ring DH6 vs Star6 (M=64, 32 seeds)';
        $('w5RightMeta').textContent = `${lf.dh6Speedup}× faster (${lf.dh6LockMs} vs ${lf.star6LockMs} ms) · ${lf.dh6Lesion}% lesion survival`;

        const pL = 44, pR = 30, pT = 26, pB = 34, pw = L.w - pL - pR, ph = L.h - pT - pB;
        const sx = i => pL + (i / 3) * pw, sy = v => pT + (1 - v / 115) * ph;
        [0, 25, 50, 75, 100].forEach(v => {
          const y = sy(v); gl.strokeStyle = COL.grid; gl.beginPath(); gl.moveTo(pL, y); gl.lineTo(L.w - pR, y); gl.stroke();
          txt(gl, pL - 6, y + 3.5, `${v}%`, COL.muted, 'right', 9.0, false, true);
        });
        const drawL = (arr, col) => {
          gl.strokeStyle = col; gl.lineWidth = 2.4; gl.beginPath();
          arr.forEach((v, i) => { i ? gl.lineTo(sx(i), sy(v)) : gl.moveTo(sx(i), sy(v)); });
          gl.stroke();
          arr.forEach((v, i) => { gl.fillStyle = col; gl.beginPath(); gl.arc(sx(i), sy(v), 3.8, 0, Math.PI * 2); gl.fill(); });
        };
        drawL(lf.routeNmda, COL.teal);
        drawL(lf.routeAmpa, COL.verm);
        lf.mA2.forEach((m, i) => txt(gl, sx(i), L.h - 12, `M=${m}`, COL.ink2, 'center', 9.0, true, true));
        txt(gl, pL + 6, pT + 10, '● NMDA-like (80 ms): 96.9% at M=16', COL.teal, 'left', 9.0, true);
        txt(gl, pL + 6, pT + 23, '● AMPA (5 ms): 21.9% at M=16 → 96.9% at M=256', COL.verm, 'left', 9.0, true);

        const rL = 86, rR = 64, rT = 30, rB = 26, rw = R.w - rL - rR, rh = (R.h - rT - rB) / 2;
        txt(gr, rL, 14, '5 targets · intact / Hub-0 lesion · lock time', COL.muted, 'left', 9.0, true);
        [['Star6 (ν=1)', lf.star6Intact, lf.star6Lesion, lf.star6LockMs], ['DH6 (ν=2)', lf.dh6Intact, lf.dh6Lesion, lf.dh6LockMs]].forEach(([lab, vi, vl, ms], i) => {
          const y = rT + i * rh;
          txt(gr, rL - 8, y + rh / 2, lab, COL.ink, 'right', 10.2, true);
          gr.fillStyle = COL.ink; gr.fillRect(rL, y + 10, rw * (vi / 100), rh * 0.34);
          gr.fillStyle = vl > 0 ? COL.teal : COL.verm; gr.fillRect(rL, y + 14 + rh * 0.38, Math.max(4, rw * (vl / 100)), rh * 0.34);
          txt(gr, R.w - 4, y + rh / 2 - 6, `${vl.toFixed(2)}%`, vl > 0 ? COL.teal : COL.verm, 'right', 9.2, true, true);
          txt(gr, R.w - 4, y + rh / 2 + 10, `${ms} ms`, COL.ochre, 'right', 9.2, true, true);
        });
        $('w5Readout').textContent = `With NMDA-like slow filtering, endpoint M fell from ${lf.criticalM.AMPA.joint90} to ${lf.criticalM.NMDA.joint90}. Continuous vacancy required M=${lf.criticalM.NMDA.continuous90}. DoubleHub retained ${lf.lesionSuccesses}/${lf.lesionTrials} = ${lf.dh6Lesion}% after Hub-0 lesion across ${lf.nTargets} selected targets.`;
        $('w5Kpis').innerHTML = `
          <div class="kpi"><span>Endpoint / continuous</span><strong class="teal">16× / 4×</strong></div>
          <div class="kpi"><span>M=16 Drift</span><strong class="teal">1.17° vs 21.0°</strong></div>
          <div class="kpi"><span>LIF DH6 Speedup</span><strong class="teal">${lf.dh6Speedup}×</strong></div>
          <div class="kpi"><span>DH6 Survival</span><strong class="teal">${lf.dh6Lesion}%</strong></div>`;
      } else {
        const bp = e15.bptt;
        $('w5LeftTitle').textContent = 'Three- and four-ring 321 recall';
        $('w5LeftMeta').textContent = 'Intact · angular and amplitude-supported';
        $('w5RightTitle').textContent = 'Six rings · dominant-hub lesion';
        $('w5RightMeta').textContent = 'S₄ dropout comparison · sil=0';
        function pairedBars({ g, w, h }, rows, angular, supported) {
          const pL = 116, pR = 62, pT = 27, pw = w - pL - pR, rowH = (h - pT - 5) / rows.length;
          txt(g, pL, 11, '■ Angular', COL.cobalt, 'left', 10, true);
          txt(g, pL + 67, 11, '■ Supported', COL.teal, 'left', 10, true);
          rows.forEach(([label, cell], i) => {
            const y = pT + i * rowH + rowH / 2;
            txt(g, pL - 7, y, label, COL.ink2, 'right', 10, true);
            [angular, supported].forEach((key, k) => {
              const val = cell[key], color = k ? COL.teal : COL.cobalt;
              const cy = y + (k ? 8 : -8);
              g.fillStyle = color;
              g.fillRect(pL, cy - 6, pw * val / 100, 12);
              txt(g, w - 6, cy, val.toFixed(1) + '%', color, 'right', 10, true, true);
            });
          });
        }
        pairedBars(L, [
          ['3 local', bp.jamLocal], ['3 all-to-all', bp.jamAll],
          ['4 local', bp.freeLocal0], ['4 local, sil=0.1', bp.freeLocalSil],
          ['4 all-to-all', bp.freeAll0], ['4 all, sil=0.1', bp.freeAllSil]
        ], 'acc321', 'supportedAcc321');
        pairedBars(R, [
          ['Local', bp.s4Local0], ['Local + drop', bp.s4LocalDrop],
          ['All-to-all', bp.s4All0], ['All + drop', bp.s4AllDrop]
        ], 'domLesionPct', 'domSupPct');
        const drop = bp.s4LocalDrop, gap = drop.domLesionPct - drop.domSupPct;
        $('w5Readout').textContent = `At K=N=3, cycles beat 321. A fourth ring restored angular recall, but local sil=0.1 yielded ${bp.freeLocalSil.supportedAcc321.toFixed(1)}% supported. Under six-ring local dropout, ~${Math.round(drop.domSupPct)}% succeeded with amplitude support (${gap.toFixed(1)} pp gap). Exp 18A adds bistability and tests buffer clearance.`;
        $('w5Kpis').innerHTML = `
          <div class="kpi"><span>Local · angular</span><strong>${drop.domLesionPct}%</strong></div>
          <div class="kpi"><span>Local · supported</span><strong>${drop.domSupPct}%</strong></div>
          <div class="kpi"><span>Angular gain</span><strong>+${(drop.domLesionPct - bp.s4Local0.domLesionPct).toFixed(1)} pp</strong></div>
          <div class="kpi"><span>Angular − supported</span><strong>${gap.toFixed(1)} pp</strong></div>`;
      }
    }
  }

  ['Exp13', 'Exp14', 'Exp15'].forEach(tag => {
    const el = $('w5Tab' + tag);
    if (!el) return;
    el.onclick = () => {
      w5Tab = tag.toLowerCase();
      setPressed(['w5TabExp13', 'w5TabExp14', 'w5TabExp15'], 'w5Tab' + tag);
      renderW5SubControls();
      paintWave5();
    };
  });
  renderW5SubControls();

  /* =========================================================================
   * 9. WAVE 6 — ALLEN, MEC, BISTABLE RECALL AND MACAQUE PFC
   * ========================================================================= */
  const w6Views = {
    Exp16: ['Laminar Depth & RS/FS', '5 Stimuli & Intact vs Shuffled'],
    Exp17: ['cm vs rad Scale & Wall Control', 'Natural θ Tertiles & Spiking CAN'],
    Exp18: ['Bistable BPTT & 4-Ring Rescue', 'LIF Capacity K=3..5 & Macaque PFC']
  };
  let w6Tab = 'Exp16', w6View = 0;
  const w6Tabs = Object.keys(w6Views).map(tag => 'w6Tab' + tag);
  function selectWave6(tag) {
    w6Tab = tag;
    w6View = 0;
    setPressed(w6Tabs, 'w6Tab' + tag);
    const box = $('w6SubControls');
    box.replaceChildren(...w6Views[tag].map((name, i) => {
      const button = document.createElement('button');
      button.textContent = name;
      button.setAttribute('aria-pressed', i === w6View);
      button.onclick = () => {
        w6View = i;
        [...box.children].forEach((el, j) => el.setAttribute('aria-pressed', j === i));
        paintWave6();
      };
      return button;
    }));
  }
  w6Tabs.forEach(id => {
    $(id).onclick = () => { selectWave6(id.slice('w6Tab'.length)); paintWave6(); };
  });
  selectWave6(w6Tab);

  // Keep the same series and units in the canvas, keyboard readout and data table.
  const num = (v, d = 2) => v.toLocaleString('en-US', {
    minimumFractionDigits: d, maximumFractionDigits: d, useGrouping: false
  }).replace('-', '−');
  const signed = (v, d) => (v > 0 ? '+' : '') + num(v, d);
  const pct = v => num(v * 100, 1) + '%';
  const ratio = v => num(v) + '×';
  const pValue = v => v < .0001 ? v.toExponential(1) : String(+v.toPrecision(2));

  function wavePlot(side, spec) {
    const { title, meta, labels, series, ticks, format, xs, caption, note } = spec;
    const id = 'w6' + side;
    $(id + 'Title').textContent = title;
    $(id + 'Meta').textContent = meta;
    const legend = $(id + 'Legend');
    legend.innerHTML = series.map(s => {
      const shape = s.dash ? 'line' : s.shape || (s.line ? 'dot' : 'square');
      return `<span><i class="${shape}" style="color:${s.color};background:${s.color}"></i>${s.name}</span>`;
    }).join('');
    const { g, w, h, c } = prep(id + 'Canvas', 250);
    const pL = 54, pR = 38, pT = 18, pB = 50;
    const width = w - pL - pR, height = h - pT - pB;
    const step = width / labels.length;
    const x = i => pL + (xs ? width * (xs[i] - xs[0]) / (xs.at(-1) - xs[0]) : (i + .5) * step);
    const y = v => pT + height * (ticks.at(-1) - v) / (ticks.at(-1) - ticks[0]);
    const segment = (x0, y0, x1, y1, color, weight = 1) => {
      g.strokeStyle = color; g.lineWidth = weight;
      g.beginPath(); g.moveTo(x0, y0); g.lineTo(x1, y1); g.stroke();
    };
    ticks.forEach(v => {
      segment(pL, y(v), w - pR, y(v), v === 0 ? COL.axis : COL.grid);
      txt(g, pL - 8, y(v), spec.tick ? spec.tick(v) : String(v).replace('-', '−'), COL.muted, 'right', 10, false, true);
    });
    const axisTicks = spec.axisTicks || labels.map((_, i) => i);
    axisTicks.forEach(i => {
      labels[i].split('\n').forEach((line, j) => {
        txt(g, x(i), h - pB + 14 + j * 13, line, COL.ink2, 'center', width / axisTicks.length < 54 ? 9 : 11, true, !!xs);
      });
    });
    if (caption) txt(g, w / 2, h - 8, caption, COL.muted, 'center', 10, true);

    const slots = spec.slots || series.filter(s => !s.line).length;
    const slotWidth = Math.min(44, .84 * step / Math.max(1, slots));
    series.forEach((s, j) => {
      const offset = s.line ? 0 : ((s.slot ?? j) - (slots - 1) / 2) * slotWidth;
      if (s.sem) {
        g.fillStyle = s.color + '24';
        g.beginPath();
        s.values.forEach((v, i) => g.lineTo(x(i), y(v + s.sem[i])));
        for (let i = s.values.length - 1; i >= 0; --i) g.lineTo(x(i), y(s.values[i] - s.sem[i]));
        g.closePath(); g.fill();
      }
      if (s.line) {
        g.save();
        if (s.dash) g.setLineDash([5, 4]);
        g.strokeStyle = s.color; g.lineWidth = s.dash ? 1.6 : 2.4;
        g.beginPath();
        if (!xs) g.moveTo(pL, y(s.values[0]));
        s.values.forEach((v, i) => g.lineTo(x(i), y(v)));
        if (!xs) g.lineTo(w - pR, y(s.values.at(-1)));
        g.stroke(); g.restore();
      }
      s.values.forEach((v, i) => {
        const cx = x(i) + offset, cy = y(v);
        const bar = !s.line && !s.shape;
        if (bar) {
          g.fillStyle = s.color;
          g.fillRect(cx - slotWidth * .44, cy, slotWidth * .88, y(0) - cy);
          if (v === 0) segment(cx - slotWidth * .44, cy, cx + slotWidth * .44, cy, s.color, 2);
        } else if (!s.dash) {
          if (s.ci) {
            const [a, b] = s.ci[i].map(y);
            segment(cx, a, cx, b, s.color, 1.7);
            [a, b].forEach(end => segment(cx - 4, end, cx + 4, end, s.color, 1.7));
          } else if (!s.line && s.slot == null) {
            segment(cx, y(ticks[0]), cx, cy, s.color + '55', 2.5);
          }
          drawShape(g, s.shape || 'dot', cx, cy, s.sem ? 2.8 : 5, s.color);
        }
        if (s.annotate && (s.line || slotWidth >= 38)) {
          const inside = bar && y(0) - cy >= 32;
          const ty = cy + (inside || s.line ? 17 : -12);
          const align = s.line && i === 0 ? 'left' : s.line && i === labels.length - 1 ? 'right' : 'center';
          txt(g, cx, ty, s.annotate(v), inside ? '#fff' : s.color, align, 10, true, true);
        }
      });
    });

    const value = (s, i) => {
      const v = format(s.values[i]);
      if (s.n) return `${v} (n=${s.n[i]})`;
      if (s.ci) return `${v} [${s.ci[i].map(format).join(', ')}]`;
      if (s.sem) return `${v} ± ${format(s.sem[i])}`;
      return v;
    };
    const rowName = i => labels[i].replace('\n', ' ');
    const read = i => rowName(i) + ' · ' + series.map(s => s.name + ' ' + value(s, i)).join(' · ');
    let current = 0;
    c.tabIndex = 0;
    const show = i => {
      current = Math.max(0, Math.min(i, labels.length - 1));
      $(id + 'Meta').textContent = read(current);
    };
    c.onpointermove = c.onpointerdown = event => {
      const px = event.clientX - c.getBoundingClientRect().left;
      show(labels.reduce((best, _, i) => Math.abs(x(i) - px) < Math.abs(x(best) - px) ? i : best, 0));
    };
    c.onfocus = () => show(current);
    c.onblur = c.onpointerleave = () => { $(id + 'Meta').textContent = meta; };
    c.onkeydown = event => {
      if (event.key === 'ArrowRight' || event.key === 'ArrowLeft') {
        event.preventDefault();
        show(current + (event.key === 'ArrowRight' ? 1 : -1));
      }
    };
    const table = document.createElement('table');
    table.innerHTML = `<caption>${title} · ${meta}${note ? ' · ' + note : ''}</caption>
      <thead><tr><th scope="col">${spec.axis || 'Group'}</th>${series.map(s => `<th scope="col">${s.name}</th>`).join('')}</tr></thead>
      <tbody>${labels.map((_, i) => `<tr><th scope="row">${rowName(i)}</th>${series.map(s => `<td>${value(s, i)}</td>`).join('')}</tr>`).join('')}</tbody>`;
    $('w6DataTables').appendChild(table);
  }

  function paintWave6() {
    $('w6DataTables').replaceChildren();
    $('w6Title').textContent = w6Views[w6Tab][w6View];
    const show = (readout, kpis) => {
      $('w6Readout').textContent = readout;
      $('w6Kpis').innerHTML = kpis.map(([label, value]) =>
        `<div class="kpi"><span>${label}</span><strong class="teal">${value}</strong></div>`).join('');
    };
    const left = spec => wavePlot('Left', spec);
    const right = spec => wavePlot('Right', spec);
    const recall = { ticks: [0, .25, .5, .75, 1], tick: v => v * 100 + '%', format: pct };
    const auroc = { ticks: [.5, .6, .7, .8, .9, 1], format: v => num(v, 3) };
    const wiring = (local, all) => [
      { name: 'Local', color: COL.teal, values: local, annotate: v => num(v * 100, 1) },
      { name: 'All-to-all', color: COL.cobalt, values: all, annotate: v => num(v * 100, 1) }
    ];

    if (w6Tab === 'Exp16') {
      const e = D.exp16, deep = e.deepMinusMid, fs = e.fsMinusRs;
      if (!w6View) {
        const areas = ['VISp', 'HVA', 'cortex'];
        const byArea = (data, names) => names.map((name, j) => ({
          name, shape: ['square', 'dot', 'diamond'][j], color: [COL.cobalt, COL.teal, COL.verm][j],
          values: areas.map(a => data[a].auroc[j]), n: areas.map(a => data[a].nSessions[j])
        }));
        const common = { ...auroc, labels: areas, axis: 'Area', note: 'n counts sessions' };
        left({ ...common, title: 'Depth thirds · matched AUROC',
          meta: `N=${e.nUnits} units per group · c=1 and spike matched`,
          series: byArea(e.layers, ['L2/3', 'L4', 'L5/6']) });
        right({ ...common, title: 'Waveform class · matched AUROC',
          meta: `N=${e.nUnits} units · regular (RS) and fast (FS) spiking`,
          series: byArea(e.cells, ['RS', 'FS']) });
        show(`Cortical L5/6 exceeded L4 (p=${pValue(deep.p)}). FS exceeded RS (p=${pValue(fs.p)}). The superficial group had ${e.layers.cortex.nSessions[0]} sessions. Pvalb validation covered ${e.pv.n} units. The RMSE ratios compare linear with quadratic fits across full waveform classes.`, [
          ['Cortex · L5/6 − L4', signed(deep.delta, 3)], ['Cortex · FS − RS', signed(fs.delta, 3)],
          ['Pvalb sensitivity / specificity', pct(e.pv.sensitivity) + ' / ' + pct(e.pv.specificity)],
          ['RMSE ratio · RS / FS', num(e.rmseRatio.RS, 3) + ' / ' + num(e.rmseRatio.FS, 3)]
        ]);
      } else {
        const shifts = e.movieShift, areas = Object.keys(shifts), cortex = shifts.cortex;
        const labels = { dots: 'Dots', gabor: 'Gabor', movie_intact: 'Intact\nmovie', movie_shuffled: 'Shuffled\nmovie', flash: 'Flash' };
        left({ ...auroc, title: 'Stimulus vs gratings · AUROC', meta: 'All trials · full populations', axis: 'Stimulus',
          labels: e.stimuli.map(t => labels[t]), series: Object.entries(e.movieOod).map(([name, r], j) => ({
            name, color: [COL.slate, COL.cobalt, COL.teal][j], shape: ['square', 'dot', 'diamond'][j],
            values: r.auroc, n: r.nSessions
          })) });
        right({ title: 'Residual shift · shuffled − intact', meta: 'Exact spike matching · 95% session intervals',
          labels: areas, ticks: [-.03, -.02, -.01, 0], format: v => num(v, 4), axis: 'Area',
          series: [{ name: 'Paired change', color: COL.verm, shape: 'dot',
            values: areas.map(a => shifts[a].delta), ci: areas.map(a => shifts[a].ci95) }] });
        show('The left panel compares each stimulus with gratings. The right panel compares movies directly. A negative change means the shuffled movie left less residual activity. Different recording blocks could contribute to the effect.', [
          ['Cortex · mean shift', num(cortex.delta, 4)], ['Sessions lower', `${cortex.nLower} / ${cortex.nSessions}`],
          ['Sign-flip p', pValue(cortex.p)], ['Max spike-count gap', e.maxMovieGap]
        ]);
      }
    } else if (w6Tab === 'Exp17') {
      const { scale, wall, natural, can } = D.exp17;
      if (!w6View) {
        left({ title: 'Sweep amplitude · large / small module', meta: `${scale.nPairs} dependent pairs · ${scale.nRats} rats · paired means`,
          labels: ['Forward ∥', 'Lateral ⊥'], ticks: [0, .5, 1, 1.5, 2], format: ratio, tick: v => v + '×',
          series: [
            { name: 'cm', values: scale.cm, color: COL.teal, annotate: v => num(v) },
            { name: 'rad', values: scale.rad, color: COL.cobalt, annotate: v => num(v) },
            { name: 'λ large / λ small', values: [scale.lambdaRatio, scale.lambdaRatio], color: COL.ochre, line: true, dash: true }
          ] });
        right({ title: 'Bias toward the nearest wall · cm', meta: 'Equal-rat mean · positive points toward wall',
          labels: ['Near, parallel', 'Center'], ticks: [0, .2, .4, .6, .8, 1], format: v => num(v, 3),
          caption: `Center · ${wall.turnMs} ms turn partial r = ${num(wall.partialR.center, 3)}`,
          series: [{ name: 'Wallward displacement', color: COL.verm, values: [wall.nearCm, wall.centerCm], annotate: v => num(v) }] });
        show(`The forward and lateral ratios follow grid spacing in centimeters and stay near unity in radians. The wall contrast compares parallel travel near the wall with the arena center. The negative movement-frame turn association persists in the center.`, [
          ['Grid spacing ratio', ratio(scale.lambdaRatio)], ['Near − center', signed(wall.towardCm) + ' cm'],
          ['Shift-test p', wall.p], ['Center · turn partial r', num(wall.partialR.center, 3)]
        ]);
      } else {
        const pacing = (data, name) => ({
          xs: data.thetaHz, labels: data.thetaHz.map(v => num(v) + ' Hz'), ticks: [2.5, 3, 3.5, 4, 4.5, 5, 5.5],
          axis: 'Theta', format: v => num(v) + ' Hz', caption: 'Theta frequency (Hz)',
          series: [
            { name: 'fθ / 2', color: COL.ochre, values: data.thetaHz.map(v => v / 2), line: true, dash: true },
            { name, color: COL.teal, values: data.perpHz, line: true, annotate: v => num(v) }
          ]
        });
        left({ ...pacing(natural, 'Recorded f⊥'), title: 'Natural theta tertiles · lateral peak (Hz)',
          meta: `${natural.nDays} module-days · ${natural.slope.n_rats} rats weighted equally` });
        right({ ...pacing(can, 'Spiking f⊥'), title: 'Paced 2D spiking grid CAN · lateral peak (Hz)',
          meta: `${can.nCells} conductance-LIF cells · ${can.seeds[0]} seeds per drive` });
        show(`The slope was fitted within each module-day before averaging (95% interval ${natural.slope.ci95.map(v => num(v)).join(' to ')}). Natural pacing is inconclusive. The spiking model tracks fθ/2 at all three drives, superseding the rate model’s 4 Hz floor in Exp 14.`, [
          ['Natural slope', num(natural.slope.mean)], ...can.thetaHz.map((v, i) => [`CAN at ${v} Hz`, num(can.perpHz[i]) + ' Hz'])
        ]);
      }
    } else {
      const { bptt, nSeeds, lif, pfc } = D.exp18;
      if (!w6View) {
        const { local, all } = bptt;
        const strict = wiring(local.map(r => r.strict), all.map(r => r.strict));
        left({ ...recall, title: 'Six rings · S₄ dominant-hub lesion', meta: `${nSeeds} seeds · bars strict, diamonds angular`,
          labels: ['Smooth', 'Bistable\nno dropout', 'Bistable\n+ dropout'], slots: 2,
          series: [
            ...strict.map(s => ({ ...s, name: s.name + ' strict' })),
            ...[local, all].map((rows, slot) => ({ name: strict[slot].name + ' angle', slot, shape: 'diamond',
              color: slot ? COL.plum : COL.verm, values: rows.map(r => r.angular) }))
          ] });
        const rescue = rows => [rows[2].jam321, rows[2].jamCycles, rows[0].strict321, rows[2].strict321];
        right({ ...recall, title: 'Three-ring jamming and four-ring rescue', meta: 'Strict recall · bistable with dropout where possible',
          labels: ['3 rings\n321', '3 rings\ncycles', '4 smooth\n321', '4 bistable\n321'], series: wiring(rescue(local), rescue(all)) });
        show(`Strict recall requires a correct angle, amplitude support and cleared buffers. Local / all-to-all strict lesion recall rose from ${pct(local[0].strict)} / ${pct(all[0].strict)} to ${pct(local[1].strict)} / ${pct(all[1].strict)} without dropout, then ${pct(local[2].strict)} / ${pct(all[2].strict)} with dropout. At K=N=3, cycles still beat 321.`, [
          ['Strict lesion · local', pct(local[2].strict)], ['Strict lesion · all-to-all', pct(all[2].strict)],
          ['4-ring 321 · local', pct(local[2].strict321)], ['4-ring 321 · all-to-all', pct(all[2].strict321)]
        ]);
      } else {
        const cap = lif.capacity, swap = pfc.swapMinusStay;
        left({ ...recall, title: 'Conductance-LIF · Hub-0 lesion recall',
          meta: `M=${lif.m} · ${lif.nSeeds} seeds · ${cap.map(r => r.nTargets).join(' / ')} targets by load`,
          labels: cap.map(r => 'K=' + r.k), series: [
            { name: 'DoubleHub', color: COL.teal, values: cap.map(r => r.doubleHub), annotate: v => num(100 * v, 1) },
            { name: 'Star', color: COL.verm, values: cap.map(r => r.star), annotate: v => num(100 * v, 1) }
          ] });
        right({ title: 'Alleman macaque PFC · held-out cue priority', meta: `${pfc.nSessions} sessions · ${pfc.nValid} trials · cue at 0 s`,
          xs: pfc.timeS, labels: pfc.timeS.map(t => num(t || 0)), axisTicks: pfc.timeS.flatMap((t, i) => i % 5 ? [] : [i]),
          caption: 'Time from cue (s)', axis: 'Time (s)', ticks: [-.02, 0, .02, .04, .06, .08, .1], format: v => num(v, 4),
          series: [{ name: 'Session mean ± SEM', color: COL.cobalt, values: pfc.priority, sem: pfc.sem, line: true }] });
        show(`The ${ratio(lif.speedup)} double-swap speedup uses ${lif.nPaired} paired K=4 locks. In PFC, early and late cue priority rose in every session (each p=${pfc.early.p}). A separate matched residual test found no clear swap − stay effect (n=${swap.n}, p=${swap.p}).`, [
          ['K=5 · DoubleHub', pct(cap.at(-1).doubleHub)], ['K=4 · lock speedup', ratio(lif.speedup)],
          ['Priority increased', `${pfc.early.nPositive} / ${pfc.early.n}`], [`Swap − stay · n=${swap.n}`, 'p=' + swap.p]
        ]);
      }
    }
  }

  // 10. Slide deck and figure gallery
  let slideIdx = 1;
  const totalSlides = D.slideCount || 24, thumbBox = $('slideThumbs');
  for (let i = 1; i <= totalSlides; i++) {
    const num = String(i).padStart(2, '0');
    const btn = document.createElement('button');
    btn.setAttribute('aria-pressed', i === 1); btn.title = 'Slide ' + i;
    btn.innerHTML = `<img src="assets/slides/slide-${num}.png?v=5" alt="Slide ${i}" loading="lazy">`;
    btn.onclick = () => setSlide(i);
    thumbBox.appendChild(btn);
  }
  function setSlide(i) {
    slideIdx = ((i - 1 + totalSlides) % totalSlides) + 1;
    const num = String(slideIdx).padStart(2, '0');
    $('slideImg').src = `assets/slides/slide-${num}.png?v=5`;
    $('slideImg').alt = `Slide ${slideIdx} of ${totalSlides}`;
    $('slideCounter').textContent = `Slide ${slideIdx} / ${totalSlides}`;
    thumbBox.querySelectorAll('button').forEach((b, k) => b.setAttribute('aria-pressed', k + 1 === slideIdx));
  }
  document.querySelectorAll('[data-slide-count]').forEach(el => { el.textContent = totalSlides; });
  setSlide(1);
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
    { tag: 'BioHPC Exp 2', title: 'MEC Replay & Held-Out Macaque WM Calibration', src: 'assets/figures/fig_biohpc_2_real_data_discovery.png' },
    { tag: 'BioHPC Exp 3', title: 'Hidden-Horizon Mazes & Trivial-Irrep −log Z', src: 'assets/figures/fig_biohpc_3_maze_and_evidence.png' },
    { tag: 'BioHPC Exp 4', title: 'Workspace Hub Unjams Working Memory', src: 'assets/figures/fig_biohpc_4_wm_jamming_workspace.png' },
    { tag: 'BioHPC Exp 5', title: '20–240 ms Lag-Curve Triad & V1 Spike Floor', src: 'assets/figures/fig_biohpc_5_lag_curve_triad.png' },
    { tag: 'BioHPC Exp 6', title: '100×-Contrast Rings & Optotagged Mouse V1', src: 'assets/figures/fig_biohpc_6_epv_manifold_ood.png' },
    { tag: 'Wave-3 Exp 7', title: 'Subcritical Bistable Physical Vacancy (100% Star4)', src: 'assets/figures/fig_biohpc_7_bistable_vacancy.png' },
    { tag: 'Wave-3 Exp 8', title: 'Variance-Stabilized V1 OOD & Strict good-Only QC', src: 'assets/figures/fig_biohpc_8_v1_calibrated_ood.png' },
    { tag: 'Wave-3 Exp 9', title: 'MEC 60 ms Peak: Collective Reversing Sweep vs Momentum', src: 'assets/figures/fig_biohpc_9_mec_theta_vs_momentum.png' },
    { tag: 'Wave-4 Exp 10', title: 'Two-Axis MEC Sweeps (8.16 Hz Forward vs 4.1 Hz Lateral)', src: 'assets/figures/fig_biohpc_10_mec_heading_sweeps.png' },
    { tag: 'Wave-4 Exp 11', title: 'Gamma–Poisson Calibration & 8-Area Visual Hierarchy', src: 'assets/figures/fig_biohpc_11_gamma_poisson_hierarchy.png' },
    { tag: 'Wave-4 Exp 12', title: 'Spiking Phase Boundaries (M=1..1024) & 6-Ring DoubleHub DH6', src: 'assets/figures/fig_biohpc_12_spiking_and_dh6.png' },
    { tag: 'Wave-5 Exp 13', title: 'Allen Visual Pathway · Thalamocortical Step & Spike-Thinned Timing', src: 'assets/figures/fig_biohpc_13_allen_recurrence.png' },
    { tag: 'Wave-5 Exp 14', title: '7 Dependent MEC Pairs in 2 Rats · Turns & Rate CAN', src: 'assets/figures/fig_biohpc_14_mec_multimodule_can.png' },
    { tag: 'Wave-5 Exp 15', title: 'NMDA-like Filtering & Angular vs Supported Recall', src: 'assets/figures/fig_biohpc_15_lif_and_bptt_hubs.png' },
    { tag: 'Wave-6 Exp 16', title: 'Allen Depth, Waveform Class & Movie Order', src: 'assets/figures/fig_biohpc_16_allen_laminar.png' },
    { tag: 'Wave-6 Exp 17', title: 'MEC Scale, Wall Bias & Spiking CAN Pacing', src: 'assets/figures/fig_biohpc_17_mec_pacing_scale_can.png' },
    { tag: 'Wave-6 Exp 18', title: 'Bistable BPTT, LIF Capacity & Macaque Cue Priority', src: 'assets/figures/fig_biohpc_18_bistable_bptt_capacity_pfc.png' }
  ];
  const fg = $('figGrid'), lb = $('lightbox');
  figs.forEach(f => {
    const btn = document.createElement('button');
    btn.className = 'fig-thumb';
    btn.innerHTML = `<img src="${f.src}?v=5" alt="${f.title}" loading="lazy"><div><span>${f.tag}</span><strong>${f.title}</strong></div>`;
    btn.onclick = () => { $('lbTitle').textContent = f.tag + ' — ' + f.title; $('lbImg').src = f.src + '?v=5'; $('lbImg').alt = f.title; lb.showModal(); };
    fg.appendChild(btn);
  });
  $('lbClose').onclick = () => lb.close();
  lb.onclick = e => { if (e.target === lb) lb.close(); };

  $('copyBib').onclick = async () => {
    try { await navigator.clipboard.writeText($('bibText').textContent); $('copyBib').textContent = 'Copied ✓'; setTimeout(() => $('copyBib').textContent = 'Copy BibTeX', 1800); }
    catch { $('copyBib').textContent = 'Select & Copy'; }
  };

  /* =========================================================================
   * 11. WEBMCP AGENT TOOLS ON THE LIVING PAPER
   * ========================================================================= */
  const modelContext = document.modelContext || navigator.modelContext;
  if (typeof modelContext?.registerTool === 'function') {
    const reg = (name, description, inputSchema, execute) => {
      try { Promise.resolve(modelContext.registerTool({ name, description, inputSchema, execute, annotations: { readOnlyHint: true } })).catch(console.warn); } catch {}
    };
    const experiments = Object.keys(D).filter(key => /^exp(?:2b|[0-9]+)$/.test(key));
    reg('query_paper_findings', 'Quantitative results for Exp 2B and Exp 3–18 (Waves 1–6), Task Lab and Plasticity Lab. Wave 6 recall is a fraction. Pct fields are percentages.', {
      type: 'object', properties: {}, additionalProperties: false
    }, async () => {
      const match = 'exact_contrast=1+spikes';
      const lowNoise = D.exp4.conditions.filter(c => c.eta === D.exp4.heroRaster.eta);
      const peak = curve => D.exp5.mecLags[curve.indexOf(Math.max(...curve))];
      const v1 = D.exp6.exp6b;
      const vacancy = 'vacancy_gain|subcritical_bistable|';
      const fast = 'open_field_1|high';
      const { high } = D.exp10.states;
      const lag = D.exp10.lagsMs.indexOf(120);
      const { partA, partB } = D.exp12;
      const { areas, ...step } = D.exp13;
      const { locking, nPairs, nRats, ratio120, turns, canPacing } = D.exp14;
      const bp = D.exp15.bptt;
      const { deepMinusMid, fsMinusRs, pv, rmseRatio, movieShift } = D.exp16;
      const { pfc, lif, bptt } = D.exp18;
      return {
        version: D.version, slideCount: D.slideCount,
        exp2b: D.exp2b,
        exp3: { nTestMazes: D.exp3.nTestMazes, ood: D.exp3.ood.full, compressedGeometric: D.exp3.horizons['64_landmark'].geometric },
        exp4_workspace_hub: lowNoise.map(c => ({ id: c.id, recall321Pct: c.recall321.mean,
          strictPct: c.recall321Strict.mean, recall213Pct: c.targets['213'].mean, inversionPP: c.inversionPP.mean })),
        exp5_lag_triad: { mec_foraging_peak_ms: peak(D.exp5.mec.foraging.q0), mec_sleep_peak_ms: peak(D.exp5.mec.sleep.q0) },
        exp6_optotagged_v1: { rmseReductionsPct: v1.pvFits.map(r => r.reductionPct),
          dots: v1.ood.filter(r => r.score === 'residual' && r.target === 'dots'), samePvDotsMatched: v1.samePvDotsMatched },
        exp7_bistable_vacancy: { kappaVac: D.exp7.kappaVac, maxOffRate: D.exp7.maxOffRate,
          illustratedEndpointRatio: D.exp7.heroEndpointRatio, strictByNoise: Object.entries(D.exp7.matrix)
            .filter(([key]) => key.startsWith(vacancy)).map(([key, row]) => ({
              eta: key.slice(vacancy.length), star321Pct: row.Star4_empty_hub_buf['321'].strict,
              p4Center321Pct: row.P4_center_empty_buf['321'].strict, interactionPP: D.exp7.contrasts[key].strictInteraction })) },
        exp8_calibrated_v1_ood: { poissonTiltPP: D.exp8.flatness.full_qc.poisson_z_residual.flatness,
          anscombe: D.exp8.macroOod.full_qc[match].anscombe_residual, goodOnly: D.exp8.macroOod.good_only[match].anscombe_residual },
        exp9_mec_theta_vs_momentum: { ...D.exp9.summary[fast], excess160Cm2: D.exp9.states[fast].excess[D.exp9.lagsMs.indexOf(160)],
          r60: D.exp9.states[fast].signedCorr[D.exp9.deltasMs.indexOf(60)] },
        exp10_mec_two_axis: { forwardAmpCm: high.forwardAmpCm, thetaHz: high.thetaHz,
          ratio120: high.perpThetaExcess[lag] / high.parThetaExcess[lag], inSampleFit: D.exp10.fit },
        exp11_gamma_poisson_hierarchy: { pareto: D.exp11.vispPareto.full_qc, exploratory: D.exp11.spearman, nCorrelations: D.exp11.nCorrelations },
        exp12_spiking_and_dh6: { m: partA.mValues, offIgnPct: partA.offIgnPct, offViolations: partA.offViolations,
          star321: partA.star321, dh6: partB.graphs, speedup: partB.speedupVsStar6 },
        exp13_allen_15sess_recurrence: { ...step, areaCounts: areas.map(({ area, nSessFull, nSessM30 }) => ({ area, nSessFull, nSessM30 })),
          visam: areas.find(r => r.area === 'VISam'), descriptiveRunning: areas.map(({ area, nBeh, runP }) => ({ area, nBeh, runP })) },
        exp14_mec_multimodule_can: { nPairs, nRats, dependentPairs: true, locking: locking.highObs,
          ratio120, azimuthRaw: turns.azRaw, rateModel: canPacing, spikingModel: D.exp17.can },
        exp15_lif_and_bptt_hubs: { lif: D.exp15.lif, freeLocalSil: bp.freeLocalSil, local: bp.s4Local0, dropout: bp.s4LocalDrop },
        exp16: { deepMinusMid, fsMinusRs, pv, rmseRatio, movieShift: movieShift.cortex },
        exp17: D.exp17,
        exp18: { bptt, lif, cuePriority: { early: pfc.early, late: pfc.late }, swapMinusStay: pfc.swapMinusStay },
        plasticity_lab_indep_2x2: D.plasticity,
        task_lab_2: REF.scores
      };
    });
    reg('run_live_conflict_probe', 'Run Circuit Bench engine.js on conflicting cues (0 deg vs angle) at chosen recurrent gain g and continuum mode.', {
      type: 'object',
      properties: { recurrent: { type: 'number', minimum: 0, maximum: 2 }, angle: { type: 'number', minimum: 0, maximum: 180 }, continuum: { type: 'boolean' } },
      required: ['recurrent', 'angle'], additionalProperties: false
    }, async ({ recurrent, angle, continuum = false }) => {
      const f0 = getAlignedRun(recurrent, continuum);
      const f1 = B.simulate({ world: 'conflict', count: 1, split: 0.5, angle, recurrent, noise: 0, drive: 0 }, { continuum }).frames.at(-1).rings[0];
      return { regime: B.regime({ recurrent }, continuum), massAligned: f0.mass, massConflict: f1.mass, massDropPct: 100 * (f1.mass - f0.mass) / f0.mass, orderConflict: f1.order };
    });
    reg('inspect_biohpc_experiment', 'Return the packed BioHPC dataset for exp2b or exp3 through exp18. Exp 4 omits the large firing raster.', {
      type: 'object', properties: { exp: { type: 'string', enum: experiments } }, required: ['exp'], additionalProperties: false
    }, async ({ exp }) => {
      if (!experiments.includes(exp)) throw new Error('Unknown experiment');
      if (exp !== 'exp4') return D[exp];
      const { tMs, targetDeg, checkpointMs } = D.exp4.heroRaster;
      return { ...D.exp4, heroRaster: { tMsLen: tMs.length, targetDeg, checkpointMs } };
    });
    reg('run_counterexample', 'Execute one of the five live browser counterexamples from counterexamples.js.', {
      type: 'object', properties: { which: { type: 'string', enum: ['twoFlashRing', 'gaussianPooling', 'harmonicClockWalk', 'threeSlotSinkhorn', 'monotoneVacancyRoute'] } }, required: ['which'], additionalProperties: false
    }, async ({ which }) => {
      if (!CX) return { error: 'Counterexamples module unavailable' };
      if (which === 'harmonicClockWalk') { const r = CX.harmonicClockWalk({ seed: 713, steps: 40000 }); return { tv: r.tv, steps: r.steps, seed: r.seed }; }
      if (which === 'monotoneVacancyRoute') return { target213: CX.monotoneVacancyRoute({ target: '213' }), target321: CX.monotoneVacancyRoute({ target: '321' }) };
      return CX[which]();
    });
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
    paintWave3();
    paintWave4();
    paintWave5();
    paintWave6();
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
