'use strict';
// Run with node circuit-bench/test/counterexamples.cjs from the checkout.
const assert = require('node:assert/strict');
const test = require('node:test');
const fs = require('node:fs');
const path = require('node:path');
const vm = require('node:vm');
const C = require('../dist/counterexamples.js');

const pi = Math.PI, rad = pi / 180;
const sum = xs => xs.reduce((a, b) => a + b, 0);
const readData = name => fs.readFileSync(path.join(__dirname, '../../data/biohpc', name), 'utf8');
function close(x, y, tolerance = 1e-12) {
  assert.ok(Math.abs(x - y) <= tolerance, x + ' vs ' + y + ' at tolerance ' + tolerance);
}

test('CommonJS, classic browser script and AMD agree without a DOM or unseeded draws', () => {
  const source = fs.readFileSync(require.resolve('../dist/counterexamples.js'), 'utf8');
  function load(context) {
    vm.createContext(context);
    vm.runInContext('Math.random = () => { throw new Error("unseeded draw"); }', context);
    vm.runInContext(source, context);
    return context.Counterexamples;
  }
  const classic = load({});
  let amd;
  function define(deps, factory) {
    assert.equal(deps.length, 0);
    amd = factory();
  }
  define.amd = {};
  load({ define });
  function sample(api) {
    assert.ok(Object.isFrozen(api));
    return JSON.stringify([
      Object.keys(api), api.twoFlashRing().q(.1), api.gaussianPooling(),
      api.harmonicClockWalk({ steps: 256, seed: 0 }).counts,
      api.windowCovariance(.01, .02, .045), api.threeSlotSinkhorn(),
      api.monotoneVacancyRoute(), api.safeBarScale(16, 11)
    ]);
  }
  assert.equal(sample(classic), sample(C));
  assert.equal(sample(amd), sample(C));
});

test('4,182 Fourier and rotation cases from direct 360-point sums', () => {
  let count = 0;
  for (let angle = -180; angle <= 180; angle += 9) {
    for (let j = -25; j <= 25; ++j) {
      for (const square of [false, true]) {
        const h = j / 100, profile = C.ringProfile(angle, h, square);
        const expected = square ? [1 + .245 + h*h/2, .7 + .35*h, h + .1225] : [1, .35, h/2];
        assert.equal(profile.y.length, 360);
        assert.ok(Math.min(...profile.y) > 0);
        assert.equal(profile.c.length, 3);
        profile.c.forEach(({ re, im, abs }, k) => {
          close(re, expected[k] * Math.cos(angle * rad * k));
          close(im, expected[k] * Math.sin(angle * rad * k));
          close(abs, Math.abs(expected[k]));
        });
        ++count;
      }
    }
  }
  assert.equal(count, 4182);
});

test('180 two-flash settings by quadrature, reconstruction, rotation and rescaling', () => {
  let count = 0;
  for (const alpha of [0, 30, 89, 180, 230, 360]) {
    for (const delta of [0, 30, 60, 90, 160, 180]) {
      for (const t of [.05, .1, .215, .4, .6]) {
        const m = C.twoFlashRing({ alpha, delta, t });
        const rotated = C.twoFlashRing({ alpha: alpha + 41, delta, t });
        const half = C.twoFlashRing({ alpha, delta, t: t / 2 });
        const moments = Array(6).fill(0);
        for (let i = 0; i < 128; ++i) {
          const u = 2 * pi * i / 128;
          for (const p of [m.L(u), m.R(u)]) assert.ok(p >= 0 && p <= 1);
          const f = m.L(u) * m.R(u);
          [f, m.q(u), f*Math.cos(u), f*Math.sin(u), f*Math.cos(2*u), f*Math.sin(2*u)]
            .forEach((v, k) => { moments[k] += v / 128; });
          close(m.q(u), half.q(u));
          close(m.f(u), rotated.f(u + 41 * rad));
          close(m.Z + 2 * (m.x1*Math.cos(u) + m.y1*Math.sin(u) +
                           m.x2*Math.cos(2*u) + m.y2*Math.sin(2*u)), f);
        }
        [m.Z, 1, m.x1, m.y1, m.x2, m.y2].forEach((v, k) => close(v, moments[k]));
        close(m.Z, rotated.Z);
        close(m.Z, 2 * half.Z);
        ++count;
      }
    }
  }
  assert.equal(count, 180);
  close(C.twoFlashRing().Z, .1792);
  close(C.twoFlashRing({ t: .2 }).Z, .0896);
});

test('2,296 gain and evidence settings, including indistinguishable amplified signals', () => {
  let count = 0;
  for (let s = 5; s <= 45; ++s) {
    for (let g = 25; g <= 300; g += 5) {
      const { calibration: c } = C.twoFlashRing({ s: s / 100, gain: g / 100 });
      close(c.p, s / (s + 20));
      close(c.bf, s / 20);
      close(c.apparent, s * g / (s * g + 2000));
      ++count;
    }
  }
  assert.equal(count, 2296);
  const high = C.twoFlashRing(), low = C.twoFlashRing({ s: .2, gain: 2 });
  close(high.calibration.measuredZ, low.calibration.measuredZ);
  close(high.calibration.apparent, low.calibration.apparent);
  close(high.calibration.p, 2 / 3);
  close(low.calibration.p, 1 / 2);
  for (let j = 0; j < 360; ++j) {
    close(high.gain * high.f(j * rad), low.gain * low.f(j * rad));
    close(high.q(j * rad), low.q(j * rad));
  }
});

test('dropping k=2 changes the square and can lose a future predictive probability', () => {
  const { full, truncated } = C.twoFlashRing().leakage;
  for (const k of [0, 1]) {
    close(full.before[k].re, truncated.before[k].re);
    close(full.before[k].im, truncated.before[k].im);
  }
  close(truncated.before[1].abs, .35);
  close(truncated.before[2].abs, 0);
  close(full.before[2].abs, .1);
  close(truncated.squared[1].abs, .700);
  close(full.squared[1].abs, .770);
  const m = C.twoFlashRing({ alpha: 0, delta: 180, a: .8, b: .8 });
  close(m.amp1, 0);
  close(m.amp2, .16 / .68);
  assert.ok(m.q(0) < m.q(pi / 2));
  let next = 0;
  for (let i = 0; i < 360; ++i) next += m.q(i * rad) * .5 * (1 + Math.cos(2*i*rad)) / 360;
  close(next, .5 * (1 + m.x2 / m.Z));
  assert.ok(Math.abs(next - .5) > .1);
});

test('Gaussian pooling retains N(0,1/2) and loses 0.045566 bits of route information', () => {
  const m = C.gaussianPooling();
  for (const route of [m.A, m.B]) {
    assert.deepEqual(route.posterior, { mean: 0, variance: .5 });
    close(route.Z, 1 / Math.sqrt(2 * pi * (1 / route.p + 1 / route.q)));
  }
  close(m.ratio, 5 / 3);
  close(m.posteriorA, 5 / 8);
  close(m.posteriorB, 3 / 8);
  close(m.splitBits, .954434002924965);
  close(m.expectedGain, .045565997075035);
  assert.equal(m.pooledBits, 1);
});

test('sign flips preserve pq and the informed forecast for both assignments', () => {
  for (const p of [.2, .23, .45, .6, .92, 1]) {
    const m = C.gaussianPooling({ p });
    const { rows, gain } = m.signFlip;
    assert.equal(rows.length, 4);
    for (const order of ['AB', 'BA']) {
      const pair = rows.filter(row => row.order === order);
      assert.deepEqual(pair.map(r => r.sign), [1, -1]);
      for (const [side, key] of [['left', order[0]], ['right', order[1]]]) {
        const original = m[key];
        close(pair[0][side].difference, -pair[1][side].difference);
        for (const row of pair) {
          const revealed = row[side];
          close(revealed.difference, row.sign * (original.p - original.q));
          close(revealed.product, ((original.p + original.q)**2 - revealed.difference**2) / 4);
          close(revealed.product, original.p * original.q);
          close(revealed.Z, original.Z);
          close(row.forecast, row.truth);
        }
      }
    }
    close(gain, m.expectedGain);
  }
});

test('full allocation shuffle erases the advantage while a frozen reader overpredicts', () => {
  for (const p of [.2, .45, .92, 1]) {
    const m = C.gaussianPooling({ p });
    const { rows, gain, bits, frozenBits } = m.allocationShuffle;
    assert.equal(rows.length, 4);
    for (const cue of ['AB', 'BA']) {
      const group = rows.filter(r => r.cue === cue);
      assert.deepEqual(group.map(r => r.order).sort(), ['AB', 'BA']);
      close(sum(group.map(r => r.truth)) / group.length, .5);
      for (const row of group) {
        close(row.truth, row.order === 'AB' ? m.posteriorA : m.posteriorB);
        close(row.frozenForecast, cue === 'AB' ? m.posteriorA : m.posteriorB);
        assert.equal(row.forecast, .5);
      }
    }
    assert.equal(gain, 0);
    assert.equal(bits, 1);
    close(frozenBits, -.5 * Math.log2(m.posteriorA * m.posteriorB));
    if (p === .2) close(frozenBits, 1.0465547021957409);
    if (p === 1) {
      assert.equal(m.expectedGain, 0);
      assert.equal(m.signFlip.gain, 0);
      assert.equal(frozenBits, 1);
    }
  }
});

const indices = Array.from({ length: 32 }, (_, i) => i);
function pmf(p) {
  assert.equal(p.length, 32);
  assert.ok(p.every(x => x >= 0 && x <= 1));
  close(sum(p), 1);
}

test('12 pairs of reversible chains have the predicted stationary laws and move rates', () => {
  for (const a of [0, .33, .6, .8]) for (const b of [0, .7, 1.5]) {
    const m = C.harmonicClockModel({ a, b });
    const theta = indices.map(i => pi * i / 16);
    const U = theta.map(t => 1 + a * Math.cos(t));
    const rho = theta.map(t => Math.exp(b * Math.cos(t - pi / 2)));
    const wall = rho.map((p, i) => p * U[i]), wrong = wall.map((p, i) => p * U[i]);
    for (const p of [m.target, m.exactWall, m.exactCorrected, m.exactWrong]) pmf(p);
    for (const i of indices) {
      close(m.theta[i], theta[i]);
      close(m.gain[i], U[i]);
      close(m.target[i], rho[i] / sum(rho));
      close(m.exactWall[i], wall[i] / sum(wall));
      close(m.exactCorrected[i], m.target[i]);
      close(m.exactWrong[i], wrong[i] / sum(wrong));
      for (const [P, p] of [[m.base, m.target], [m.transition, m.exactWall]]) {
        pmf(P[i]);
        assert.ok(P[i][i] >= .1 - 1e-12);
        close(sum(indices.map(j => p[j] * P[j][i])), p[i]);
        for (const j of indices) close(p[i] * P[i][j], p[j] * P[j][i]);
      }
      for (const j of indices) if (i !== j) {
        const adjacent = [1, 31].includes(Math.abs(i - j));
        const move = adjacent ? .09 * Math.min(1, rho[j] / rho[i]) : 0;
        close(m.base[i][j], move);
        close(m.transition[i][j], move / U[i]);
      }
    }
  }
});

test('seed 713 replay, 500,000 ticks after burn-in, 1/U and wrong-sign controls', () => {
  const r = C.harmonicClockWalk();
  assert.equal(r.steps, 500000);
  assert.equal(r.seed, 713);
  assert.equal(r.burn, 8192);
  assert.equal(r.path.length, r.steps);
  assert.deepEqual(r.counts, [
    26743, 26374, 25284, 22823, 20943, 19757, 17668, 15853,
    13964, 12464, 11427, 9636, 8402, 7834, 6645, 6408,
    6301, 6173, 6439, 7166, 7961, 9604, 11261, 13734,
    15304, 18239, 21189, 22874, 24966, 25440, 25278, 25846
  ]);
  close(r.tv.wall, .209804);
  close(r.tv.corrected, .029735194107778144);
  close(r.tv.wrong, .34361197741457844);
  for (const [p, odds] of [[r.exactWall, 4], [r.exactCorrected, 1], [r.exactWrong, 16]]) {
    close(p[0] / p[16], odds);
  }
  for (const name of ['wall', 'corrected', 'wrong', 'exactWall', 'exactCorrected', 'exactWrong']) {
    pmf(r[name]);
    close(r.tv[name], sum(r[name].map((p, i) => Math.max(0, p - r.target[i]))));
  }
});

test('seeded prefixes agree and every tick contributes even when the state holds', () => {
  const opts = { a: .72, b: 1.03, steps: 30000, seed: 0 };
  const r = C.harmonicClockWalk(opts);
  assert.deepEqual(r, C.harmonicClockWalk(opts));
  assert.deepEqual(C.harmonicClockWalk({ ...opts, steps: 1000 }).path, r.path.slice(0, 1000));
  assert.notDeepEqual(C.harmonicClockWalk({ ...opts, seed: 1 }).path, r.path);
  const counts = Array(32).fill(0), inverse = Array(32).fill(0), direct = Array(32).fill(0);
  for (const i of r.path) {
    assert.ok(Number.isInteger(i) && i >= 0 && i < 32);
    const u = 1 + opts.a * Math.cos(pi * i / 16);
    ++counts[i];
    inverse[i] += 1 / u;
    direct[i] += u;
  }
  assert.deepEqual(r.counts, counts);
  for (const [name, weights] of [['wall', counts], ['corrected', inverse], ['wrong', direct]]) {
    for (const i of indices) close(r[name][i], weights[i] / sum(weights));
  }
  const flat = C.harmonicClockWalk({ a: 0, b: 1.5, steps: 1000 });
  assert.deepEqual(flat.wall, flat.corrected);
  assert.deepEqual(flat.wall, flat.wrong);
  close(flat.tv.exactWall, 0);
  const single = C.harmonicClockWalk({ steps: 1, seed: 0xffffffff });
  close(single.tv.corrected, 31/32);
});

test('observed transitions and occupancies in two million-tick replays', () => {
  // Fixed regression bounds for correlated paths.
  for (const opts of [{ a: .6, b: 0, seed: 713 }, { a: .8, b: 1.5, seed: 0 }]) {
    const r = C.harmonicClockWalk({ ...opts, steps: 1000000 });
    const moves = indices.map(() => new Uint32Array(32));
    for (let t = 1; t < r.steps; ++t) ++moves[r.path[t-1]][r.path[t]];
    for (const i of indices) for (const j of indices) {
      const n = sum(moves[i]), p = r.transition[i][j];
      close(moves[i][j], n * p, 7 * Math.sqrt(n * p * (1 - p)));
    }
    for (const [empirical, exact] of [[r.wall, r.exactWall], [r.corrected, r.target], [r.wrong, r.exactWrong]]) {
      assert.ok(sum(empirical.map((p, i) => Math.max(0, p - exact[i]))) < .05);
    }
  }
});

test('the second primitive agrees with independent triangular quadrature, including overlap', () => {
  // Integrate over the offset in units of W. Simpson panels end at both cusps.
  const n = 1000;
  for (const W of [.02, .04]) for (const tau of [.01, .025, .045, .2]) {
    for (const h of [0, .01, .02, .04, .06, .1, .24]) {
      const V = .025;
      let integral = 0;
      for (let k = -n + 1; k < n; ++k) {
        const y = k / n;
        integral += (k % 2 ? 4 : 2) * (1 - Math.abs(y)) * V * Math.exp(-Math.abs(h + W*y) / tau);
      }
      const actual = C.windowCovariance(h, W, tau, V);
      close(actual, integral / (3*n));
      close(actual, C.windowCovariance(-h, W, tau, V));
      const F = t => V * tau**2 * (Math.exp(-Math.abs(t)/tau) - 1 + Math.abs(t)/tau);
      close(actual, (F(h + W) - 2*F(h) + F(h - W)) / W**2);
    }
  }
});

test('window attenuation is stable from the short-window limit to disjoint distant lags', () => {
  close(C.windowVarianceRatio(0), 1);
  close(C.windowVarianceRatio(1e-10), 1 - 1e-10/3);
  // At x=.01 subtracting nearly equal doubles costs four significant
  // digits. Use the value of the closed form evaluated at 60 digits.
  close(C.windowVarianceRatio(.01), .99667498336107147812, 2e-14);
  for (const x of [.1, .5, 1, 5, 20, 1e8]) {
    close(C.windowVarianceRatio(x), 2 * (x - 1 + Math.exp(-x)) / x**2);
    close(C.windowCovariance(0, x, 1, 5) / 5, C.windowVarianceRatio(x));
  }
  close(C.windowCovariance(10, 1e-10, 2), Math.exp(-5));
  close(C.windowCovariance(1e5, .02, .045), 0);
  close(C.windowCovariance(.5, 1, 1e-308) / 1e-308, 1);
  const h = 1 - Number.EPSILON, x = 1e10, d = (1-h) * x;
  close(C.windowCovariance(h, 1, 1/x) * x**2, 2*d + Math.exp(-d));
  assert.ok(C.windowCovariance(0, .02, .045) < C.windowCovariance(0, .02, .09));
});

function doublyStochastic({ matrix, residual, iterations }) {
  assert.ok(Number.isInteger(iterations) && iterations > 0);
  assert.ok(residual < 1e-12);
  matrix.forEach((row, i) => {
    assert.ok(row.every(x => x > 0 && x <= 1));
    close(sum(row), 1);
    close(sum(matrix.map(r => r[i])), 1);
  });
}

test('two slots obey logistic(d/2), doubling log weights recovers logistic(d)', () => {
  const pair = C.threeSlotSinkhorn().twoSlot;
  assert.equal(pair.orders.length, 2);
  close(pair.posterior, 2 / 3);
  close(pair.gap, 0);
  assert.ok(pair.unit.matrix[0][0] < pair.posterior);
  for (const d of [-6, -3, -.1, 0, .1, 2, 6]) {
    // Row and column factors cancel in the odds of the two assignments.
    const W = [[6 * Math.exp(d), 3], [2, 1]], saved = W.map(row => row.slice());
    const posterior = W[0][0] * W[1][1] / (W[0][0] * W[1][1] + W[0][1] * W[1][0]);
    const unit = C.sinkhorn(W), doubled = C.sinkhorn(W, 2);
    assert.deepEqual(W, saved);
    doublyStochastic(unit);
    doublyStochastic(doubled);
    close(unit.matrix[0][0], 1 / (1 + Math.exp(-d / 2)));
    close(doubled.matrix[0][0], posterior);
    close(posterior, 1 / (1 + Math.exp(-d)));
  }
});

test('three slots retain a gap after the two-slot calibration is frozen', () => {
  const m = C.threeSlotSinkhorn();
  assert.deepEqual(m.weights, [[2, 1, 1], [1, 1, 1], [1, 1, 1]]);
  assert.equal(new Set(m.orders.map(r => r.order.join(''))).size, 6);
  for (const { order, weight } of m.orders) {
    assert.deepEqual([...order].sort(), [0, 1, 2]);
    assert.equal(weight, order[0] === 0 ? 2 : 1);
  }
  assert.equal(m.posterior, .5);
  doublyStochastic(m.unit);
  doublyStochastic(m.doubled);
  assert.ok(m.doubled.iterations > 1);
  const x = m.doubled.matrix[0][0];
  close(m.closedForm, (9 - Math.sqrt(33)) / 6);
  close(x, m.closedForm);
  close(x * (1 + x) / (1 - x)**2, 4);
  close(m.gap, .0425728922436619);
  for (const [scaled, ratio] of [[m.unit, 2], [m.doubled, 4]]) {
    const p = scaled.matrix;
    for (let i = 1; i < 3; ++i) for (let j = 1; j < 3; ++j) {
      close(p[i][j], (1 + p[0][0]) / 4);
      close(p[0][j], (1 - p[0][0]) / 2);
      close(p[0][0] * p[i][j] / (p[0][j] * p[i][0]), ratio);
    }
  }
  // The posterior would require cross-ratio 3. The two-slot fit forces 4.
  close(m.posterior * (1 + m.posterior) / (1 - m.posterior)**2, 3);
});

test('three hub swaps score 1+2x, 1+x+h, 2+h, 3 and are monotone iff x <= h <= 1', () => {
  assert.deepEqual(C.monotoneVacancyRoute().states, ['0123', '3120', '1320', '0321']);
  assert.deepEqual(C.monotoneVacancyRoute({ target: '213' }).states, ['0123', '2103', '1203', '0213']);
  for (const target of ['213', '321']) {
    for (let i = -16; i <= 16; ++i) for (let j = -20; j <= 20; ++j) {
      const x = i/16, h = j/16;
      const route = C.monotoneVacancyRoute({ x, h, target });
      assert.deepEqual(route.scores, [1 + 2*x, 1 + x + h, 2 + h, 3]);
      const differences = route.scores.slice(1).map((s, k) => s - route.scores[k]);
      assert.deepEqual(route.increments, differences);
      assert.equal(route.monotone, differences.every(d => d >= 0));
      assert.equal(route.monotone, x <= h && h <= 1);
    }
  }
});

// Independent breadth-first search over all reachable permutations of 0123.
function shortest(edges, target, monotone) {
  const score = state => sum([...target].map((t, j) => {
    const v = state[j+1];
    return v === '0' ? .75 : v === t ? 1 : -.5;
  }));
  const queue = ['0123'], dist = new Map([['0123', 0]]);
  for (const state of queue) {
    if (state === '0' + target) return dist.get(state);
    for (const [i, j] of edges) {
      const next = [...state];
      [next[i], next[j]] = [next[j], next[i]];
      const key = next.join('');
      if (dist.has(key) || (monotone && score(key) < score(state))) continue;
      queue.push(key);
      dist.set(key, dist.get(state) + 1);
    }
  }
  return Infinity;
}

test('P4 provides a monotone path for 213 alone, Star4 for both, verified against all 64 panels', () => {
  const archive = JSON.parse(readData('exp4/exp4_jamming_results.json'));
  for (const target of ['213', '321']) {
    const r = C.monotoneVacancyRoute({ target });
    const idx = archive.target_order.indexOf(target);
    assert.ok(idx >= 0);
    for (const [graph, name, hits321] of [
      [r.P4, 'P4_center_empty_buf', 4], [r.Star4, 'Star4_empty_hub_buf', 48]
    ]) {
      const row = archive.conditions.find(c => c.condition === name && c.eta === .05);
      assert.deepEqual(graph.edges, row.edges);
      const available = target === '213' || graph === r.Star4;
      assert.equal(graph.available, available);
      assert.equal(shortest(graph.edges, target, false), available ? 3 : 5);
      assert.equal(shortest(graph.edges, target, true), available ? 3 : Infinity);
      const panels = row.neural_cued_only.final_by_target_seed[idx];
      assert.equal(panels.length, 64);
      assert.equal(graph.trials, panels.length);
      assert.equal(graph.hits, target === '213' ? 51 : hits321);
      assert.equal(graph.hits, panels.filter(Boolean).length);
      assert.equal(graph.recall, graph.hits / 64);
      assert.equal(row.neural.final_by_target_seed[idx].filter(Boolean).length, 0);
    }
  }
});

test('bar widths remain bounded on the nine archived MSE pairs and extreme inputs', () => {
  const [head, ...rows] = readData('exp2a/exp2a_all_rats_summary.csv').trim().split(/\r?\n/);
  const names = head.split(',');
  assert.equal(rows.length, 9);
  let found = false;
  for (const line of rows) {
    const values = line.split(',');
    const get = name => values[names.indexOf(name)];
    const inv = Number(get('mse_inv_u')), constant = Number(get('mse_const'));
    for (const [value, limit] of [[inv, 11], [constant, 11], [inv / constant, 8]]) {
      const width = C.safeBarScale(value, limit);
      assert.ok(width >= 0 && width <= 100);
      close(width, Math.min(100, value * 100 / limit));
    }
    if (get('recording') === 'rat_r_day2' && get('module') === 'spikes_mod3') {
      found = true;
      close(inv, 16.023252180888463);
      close(inv * 100 / 11, 145.67, .005);
      assert.equal(C.safeBarScale(inv, 11), 100);
    }
  }
  assert.ok(found);
  assert.equal(C.safeBarScale(16.023, 11), 100);
  assert.equal(C.safeBarScale(1, 8), 12.5);
  assert.equal(C.safeBarScale(Number.MAX_VALUE, Number.MIN_VALUE), 100);
  for (const bad of [-Infinity, -1, 0, Infinity, NaN, undefined, '16']) {
    assert.equal(C.safeBarScale(bad, 11), 0);
    assert.equal(C.safeBarScale(2, bad), 0);
  }
});

test('out-of-domain inputs fail before simulation or scaling', () => {
  for (const opts of [{ s: 0 }, { b: -1 }, { t: .8 }, { a: 2 }, { gain: 0 }, { delta: NaN }]) {
    assert.throws(() => C.twoFlashRing(opts), RangeError);
  }
  assert.throws(() => C.ringProfile(0, .3), RangeError);
  for (const p of [0, .199, 1.01, NaN, '0.2', Infinity]) {
    assert.throws(() => C.gaussianPooling({ p }), RangeError);
  }
  for (const opts of [{ steps: 0 }, { steps: 1.3 }, { steps: 1e8 }, { seed: -1 }, { seed: 2**32 },
                      { a: .81 }, { a: -1 }, { b: 1.6 }, { b: NaN }]) {
    assert.throws(() => C.harmonicClockWalk(opts), RangeError);
  }
  for (const args of [[0, 0, 1], [0, 1, -1], [Infinity, 1, 1], [0, 1, 1, -1]]) {
    assert.throws(() => C.windowCovariance(...args), RangeError);
  }
  for (const w of [[], [[1, 1]], [[0]], [[NaN]], [[Infinity]], [[-1]], [Array(1)]]) {
    assert.throws(() => C.sinkhorn(w), RangeError);
  }
  assert.throws(() => C.monotoneVacancyRoute({ target: '312' }), RangeError);
  assert.throws(() => C.monotoneVacancyRoute({ h: NaN }), RangeError);
});
