/* Circuit Bench: full-trial scores and seed-level paired inference.
 * No access to hidden axes, individual unit arrays, display state or simulation RNG.
 * See METRICS.md for the analysis choices, interpretation and limits.
 */
(function (root) {
  'use strict';
  const rad = Math.PI / 180;
  const absAngle = (a, b) => Math.abs(((a - b + 540) % 360) - 180);
  const finite = Number.isFinite;
  const clamp01 = x => Math.min(1, Math.max(0, x));
  const tieTolerance = 1e-9;

  // Compare all proposed lags on exactly one 12-tau sweep cycle.
  // The response is compared to *earlier* cues, so positive lag means late.
  function sweepLag(frames, j) {
    const h = frames[1].t - frames[0].t;
    const max = Math.round(4 / h);
    if (max < 1 || frames.length <= max + 1) return null;
    const points = [];
    let x = 0, y = 0;
    for (let i = max; i < frames.length - 1; ++i) {
      const phase = frames[i].rings[j].phase;
      if (!finite(phase)) continue;
      x += Math.cos(phase * rad);
      y += Math.sin(phase * rad);
      points.push(i);
    }
    if (points.length < (frames.length - 1 - max) / 2 ||
        Math.hypot(x, y) >= points.length * (1 - 1e-8)) return null;
    let best = -Infinity, worst = Infinity, delay = 0;
    for (let k = 0; k <= max; ++k) {
      let dot = 0;
      for (const i of points) {
        dot += Math.cos((frames[i].rings[j].phase - frames[i - k].theta) * rad);
      }
      if (dot > best + 1e-10) {
        best = dot;
        delay = k * h;
      }
      worst = Math.min(worst, dot);
    }
    return best - worst > points.length * 1e-8 ? delay : null;
  }

  function score(run, { burnIn = 0 } = {}) {
    const { c, frames: allFrames } = run;
    if (!c || !Number.isInteger(c.count) || c.count < 1 || !Array.isArray(allFrames) || allFrames.length < 2)
      throw new Error('Expected a complete simulation with a population and saved frames.');
    const frames = burnIn > 0 ? allFrames.filter(f => f.t >= burnIn - 1e-10) : allFrames;
    if (frames.length < 2) throw new Error('Burn-in leaves fewer than two frames.');
    const n = frames.length, j = c.count - 1, pursuit = c.world === 'pursuit';
    let active = 0, errors = 0, order = 0, activity = 0, bearing = 0;
    let nSync = 0, sx = 0, sy = 0, matched = 0, hold = 0;
    let start = null, recovery = null;
    const changed = c.world === 'step' && c.sensor && c.angle !== 0;
    for (const f of frames) {
      if (f.rings.length !== c.count || !finite(f.theta) || !finite(f.t))
        throw new Error('Invalid frame, target or ring count.');
      for (const r of f.rings) {
        if (!finite(r.mass) || r.mass < 0 || !finite(r.order) ||
            (r.phase !== null && !finite(r.phase))) throw new Error('Invalid ring state.');
        activity += r.mass;
      }
      const output = f.rings[j], phase = output.phase;
      const error = phase === null ? null : absAngle(phase, f.theta);
      order += output.order;
      bearing += Math.abs(f.theta);
      if (error !== null) {
        active++;
        errors += error;
        const first = f.rings[0].phase;
        if (j > 0 && first !== null) {
          const angle = (phase - first) * rad;
          sx += Math.cos(angle);
          sy += Math.sin(angle);
          nSync++;
        }
      }
      if (changed && f.t >= 5 && recovery === null) {
        if (error === null || error > 15) start = null;
        else {
          if (start === null) start = f.t;
          if (f.t - start >= .5 - 1e-10) recovery = start - 5;
        }
      }
      if (c.world === 'hold' && c.sensor && f.t >= 6) {
        hold++;
        if (error !== null) matched += Math.cos(error * rad);
      }
    }
    const decodingLoss = (errors + 90 * (n - active)) / n;
    return {
      loss: pursuit ? bearing / n : decodingLoss,
      coverage: active / n,
      error: active ? errors / active : null,
      decodingLoss,
      bearingError: pursuit ? bearing / n : null,
      order: clamp01(order / n),
      energy: activity / n / c.count,
      totalActivity: activity / n,
      lag: c.world === 'sweep' && c.sensor && c.angle !== 0 ? sweepLag(frames, j) : null,
      recovery,
      retention: hold ? matched / hold : null,
      phaseLock: nSync >= 2 ? clamp01(Math.hypot(sx, sy) / nSync) : null,
      syncCoverage: j > 0 ? nSync / n : null
    };
  }

  // Equal-tailed paired percentile bootstrap. Sort by seed for invariant ordering.
  function quantile(sorted, p) {
    const h = (sorted.length - 1) * p, i = Math.floor(h);
    return sorted[i] + (sorted[Math.ceil(h)] - sorted[i]) * (h - i);
  }
  function bootstrap(deltas) {
    let state = 0x76d301a5;
    const n = deltas.length, means = new Float64Array(4096);
    for (let i = 0; i < means.length; ++i) {
      let sum = 0;
      for (let j = 0; j < n; ++j) {
        state ^= state << 13;
        state ^= state >>> 17;
        state ^= state << 5;
        sum += deltas[Math.floor((state >>> 0) * n / 4294967296)];
      }
      means[i] = sum / n;
    }
    means.sort();
    return [quantile(means, .025), quantile(means, .975)];
  }
  // Compute a two-sided binomial tail by recurrence in log space.
  function signP(wins, losses) {
    const n = wins + losses;
    if (!n) return null;
    let logProb = -n * Math.LN2, tail = Math.exp(logProb);
    for (let k = 1; k <= Math.min(wins, losses); ++k) {
      logProb += Math.log(n - k + 1) - Math.log(k);
      tail += Math.exp(logProb);
    }
    return Math.min(1, 2 * tail);
  }
  function paired(rows) {
    if (!Array.isArray(rows) || !rows.length)
      throw new Error('Supply at least one matched seed pair.');
    const ids = new Set();
    for (const { seed, baseline, treatment } of rows) {
      if (!Number.isSafeInteger(seed) || seed < 1 || seed > 2147483646 || ids.has(seed))
        throw new Error('Each row needs a distinct valid simulator seed.');
      if (!finite(baseline?.loss) || !finite(treatment?.loss))
        throw new Error('Each seed needs finite baseline and treatment losses.');
      ids.add(seed);
    }
    const sorted = rows.slice().sort((a,b) => a.seed - b.seed);
    const ds = sorted.map(row => row.treatment.loss - row.baseline.loss);
    const n = ds.length, mean = ds.reduce((a,b) => a+b, 0) / n;
    const wins = ds.filter(d => d < -tieTolerance).length;
    const ties = ds.filter(d => Math.abs(d) <= tieTolerance).length;
    const sd = n > 1 ? Math.sqrt(ds.reduce((a,d) => a + (d-mean)**2, 0) / (n-1)) : null;
    const [lo, hi] = n > 1 ? bootstrap(ds) : [null, null];
    function change(key) {
      let sum = 0;
      for (const row of sorted) {
        if (!finite(row.treatment[key]) || !finite(row.baseline[key])) return null;
        sum += row.treatment[key] - row.baseline[key];
      }
      return sum / n;
    }
    return { n, mean, lo, hi, wins, ties, sd, median: quantile(ds.sort((a,b) => a-b), .5),
      p: signP(wins, n-wins-ties), coverageDelta: change('coverage'),
      activityDelta: change('totalActivity') };
  }

  function suggest(c, s) {
    if (c.lesion === c.count) return 'Restore the output ring and repeat with the same seed to test readout loss.';
    if (!c.sensor && !c.prior) return 'Enable the sensor alone and check whether the last ring becomes active.';
    if (s.coverage < .5)
      return c.count === 1 ? 'Restore the sensor and check whether the input supplies enough drive.'
        : 'Try parallel input with the same seed. Does output coverage recover when the relay is bypassed?';
    if (c.world === 'pursuit')
      return c.motor > 0 ? 'Disable steering on the same path. Compare absolute bearing separately from decoding error.'
        : 'Restore steering on the same path. Does absolute bearing fall across fresh seeds?';
    if (c.world === 'aligned') return 'Offset the cue from the prior, then repeat the split swap. Compare whole trajectories.';
    if (c.world === 'hold') return 'Reduce local recurrence and retest alignment after cue removal across seeds.';
    if (c.world === 'sweep' && s.lag !== null && s.lag >= 3.99)
      return 'The lag estimate reached the search boundary. Test a shorter relay before interpreting the delay.';
    if (c.world === 'step' && s.recovery === null && c.sensor && c.angle !== 0)
      return 'Vary recurrence alone. Does the output reach the new cue for at least half a time constant?';
    if (c.drive > 0) return 'Turn off the shared rhythm. Compare phase locking and loss at the same seeds.';
    return 'Change only the sensor share and compare loss, coverage and total activity on new seeds.';
  }
  const api = { score, paired, suggest };
  if (typeof module !== 'undefined' && module.exports) module.exports = api;
  else root.Measures = api;
})(globalThis);
