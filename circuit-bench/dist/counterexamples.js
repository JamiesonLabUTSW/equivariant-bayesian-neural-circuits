/* Executable examples for Circuit Bench. No DOM, network, or package dependencies.
 * Load as a classic script (Counterexamples) or require('./counterexamples.js').
 * All demos have paper defaults. Ring angles are in degrees. The functions
 * L, R, f, q take radians and use the probability measure dθ/(2π).
 *
 * Counterexamples.twoFlashRing({ t: .2 }).Z
 * Counterexamples.gaussianPooling().allocationShuffle.gain
 * Counterexamples.harmonicClockWalk({ seed: 713 }).tv
 * Counterexamples.threeSlotSinkhorn().doubled.matrix[0][0]
 * Counterexamples.monotoneVacancyRoute({ target: '213' }).P4.recall
 */
(function (root, factory) {
  if (typeof module === 'object' && module && module.exports) module.exports = factory();
  else if (typeof define === 'function' && define.amd) define([], factory);
  else root.Counterexamples = factory();
})(typeof globalThis !== 'undefined' ? globalThis : this, function () {
  'use strict';

  const rad = Math.PI / 180;
  const sum = xs => xs.reduce((a, b) => a + b, 0);

  function range(name, value, min, max) {
    if (!Number.isFinite(value) || value < min || value > max) {
      throw new RangeError(name + ' outside [' + min + ', ' + max + ']');
    }
  }

  /** Return 360 samples y and the positive-sign circular moments c[0..2].
   * A missing second mode is invisible to c0,c1 until a nonlinear update.
   */
  function ringProfile(angle, h = 0, square = false) {
    range('angle', angle, -Infinity, Infinity);
    range('h', h, -.25, .25);
    const y = Array.from({ length: 360 }, (_, j) => {
      const t = (j - 180 - angle % 360) * rad;
      const f = 1 + .7 * Math.cos(t) + h * Math.cos(2 * t);
      return square ? f * f : f;
    });
    const c = [0, 1, 2].map(k => {
      let re = 0, im = 0;
      y.forEach((value, j) => {
        const phase = k * (j - 180) * rad;
        re += value * Math.cos(phase);
        im += value * Math.sin(phase);
      });
      re /= y.length;
      im /= y.length;
      return { re, im, abs: Math.hypot(re, im) };
    });
    return { y, c };
  }

  /** Two conditionally independent flashes, with peaks at alpha and alpha+delta.
   * Compare to a second model with the same shape and s=.2 at equal prior odds.
   * The amplifier acts on the first model alone. Its observed integral gain*Z
   * cannot identify Z unless the gain is known. The leakage example compares
   * profiles 1 + .7 cos(θ) with and without h cos(2θ) in their rotating frame.
   */
  function twoFlashRing({ alpha = 30, delta = 60, s = .4, t = .4, a = .8, b = .6,
                          gain = 1, h = .2 } = {}) {
    range('alpha', alpha, -Infinity, Infinity);
    range('delta', delta, -Infinity, Infinity);
    range('a', a, 0, 1);
    range('b', b, 0, 1);
    range('s', s, Number.MIN_VALUE, 1 / (1 + a));
    range('t', t, Number.MIN_VALUE, 1 / (1 + b));
    range('gain', gain, Number.MIN_VALUE, Infinity);
    const A = (alpha % 360) * rad, D = (delta % 360) * rad, B = A + D;
    const L = theta => s * (1 + a * Math.cos(theta - A));
    const R = theta => t * (1 + b * Math.cos(theta - B));
    const f = theta => L(theta) * R(theta);
    const Z = s * t * (1 + a * b * Math.cos(D) / 2);
    if (!(Z > 0)) throw new RangeError('Evidence underflow');
    const x1 = s * t / 2 * (a * Math.cos(A) + b * Math.cos(B));
    const y1 = s * t / 2 * (a * Math.sin(A) + b * Math.sin(B));
    const m2 = s * t * a * b / 4;
    const x2 = m2 * Math.cos(A + B), y2 = m2 * Math.sin(A + B);
    const calibration = {
      bf: s / .2, p: s / (s + .2), apparent: gain * s / (gain * s + .2),
      measuredZ: gain * Z
    };
    const modes = coefficient => ({
      before: ringProfile(alpha, coefficient).c,
      squared: ringProfile(alpha, coefficient, true).c
    });
    return {
      alpha, delta, s, t, a, b, gain, L, R, f, Z, q: theta => f(theta) / Z,
      x1, y1, x2, y2, amp1: Math.hypot(x1, y1) / Z, amp2: m2 / Z,
      phase1: Math.atan2(y1, x1), phase2: A + B, calibration,
      leakage: { h, truncated: modes(0), full: modes(h) }
    };
  }

  // The source is a centered Gaussian with precision p, the noise precision q.
  // Conditioning on zero removes the split from the position posterior.
  function gaussian(p, q) {
    const total = p + q;
    return {
      p, q, total, difference: p - q, product: p * q,
      posterior: { mean: 0, variance: 1 / total },
      Z: Math.sqrt(p * q / (2 * Math.PI * total))
    };
  }

  function logLoss(truth, forecast) {
    return -truth * Math.log2(forecast) - (1 - truth) * Math.log2(1 - forecast);
  }

  /** Balanced AB and BA layouts with precision pairs (1,1) and (p,2-p).
   * posteriorA and posteriorB give P(left | 0) when A or B is on the left.
   * Every row within a control has equal mass. "gain" is the
   * decrease in optimal route log loss in bits per trial relative to pooling.
   * The sign control reveals the magnitude of each difference. The shuffle
   * crosses each true layout with each possible revealed layout independently.
   */
  function gaussianPooling({ p = .2 } = {}) {
    range('p', p, .2, 1);
    const A = gaussian(1, 1), B = gaussian(p, 2 - p);
    const ratio = A.Z / B.Z;
    const posteriorA = A.Z / (A.Z + B.Z), posteriorB = 1 - posteriorA;
    const layouts = [
      { order: 'AB', left: A, right: B, truth: posteriorA },
      { order: 'BA', left: B, right: A, truth: posteriorB }
    ];
    const pooledBits = logLoss(.5, .5);
    const meanLoss = rows => sum(rows.map(r => logLoss(r.truth, r.forecast))) / rows.length;
    const splitBits = sum(layouts.map(r => logLoss(r.truth, r.truth))) / layouts.length;

    function reveal(route, sign) {
      const difference = sign * route.difference;
      const product = (route.total ** 2 - difference ** 2) / 4;
      return { difference, product, Z: Math.sqrt(product / (2 * Math.PI * route.total)) };
    }
    // A has difference zero, so only the sign on B can affect a cue.
    const flipped = layouts.flatMap(layout => [1, -1].map(sign => {
      const left = reveal(layout.left, sign), right = reveal(layout.right, sign);
      return { order: layout.order, sign, left, right, truth: layout.truth,
        forecast: left.Z / (left.Z + right.Z) };
    }));
    const signBits = meanLoss(flipped);

    // Enumerate both permutations of the pair of layouts. Swapping every
    // trial deterministically would leave a perfectly decodable anticorrelation.
    const shuffled = layouts.flatMap(({ order, truth }) => layouts.map(cue =>
      ({ order, truth, cue: cue.order, frozenForecast: cue.truth })));
    for (const r of shuffled) {
      const group = shuffled.filter(s => s.cue === r.cue);
      r.forecast = sum(group.map(s => s.truth)) / group.length;
    }
    const shuffleBits = meanLoss(shuffled);
    // A reader frozen at the aligned forecast incurs an extra penalty after
    // shuffling. This cross entropy differs from the best achievable loss.
    const frozenBits = sum(shuffled.map(r => logLoss(r.truth, r.frozenForecast))) / shuffled.length;
    return {
      A, B, ratio, posteriorA, posteriorB, pooledBits, splitBits, expectedGain: pooledBits - splitBits,
      signFlip: { rows: flipped, bits: signBits, gain: pooledBits - signBits },
      allocationShuffle: { rows: shuffled, bits: shuffleBits, gain: pooledBits - shuffleBits, frozenBits }
    };
  }

  const N = 32, BURN = 8192;
  const sectors = fn => Array.from({ length: N }, (_, i) => fn(i));
  const left = i => (i + N - 1) % N;
  const right = i => (i + 1) % N;

  function normalize(weights) {
    const total = sum(weights);
    if (!(total > 0 && Number.isFinite(total))) throw new RangeError('Invalid total weight');
    return weights.map(x => x / total);
  }

  function occupancy(counts, gain) {
    return {
      wall: normalize(counts),
      corrected: normalize(counts.map((n, i) => n / gain[i])),
      wrong: normalize(counts.map((n, i) => n * gain[i]))
    };
  }

  /** Lazy Metropolis chain on 32 sectors, before and after the clock change.
   * The move mass is at most .18. Dividing by U >= .2 leaves >= .1 to hold.
   * For i != j, π_i U_i P_ij = π_i base_ij, so detailed balance transfers.
   */
  function harmonicClockModel({ a = .6, b = 0 } = {}) {
    range('a', a, 0, .8);
    range('b', b, 0, 1.5);
    const theta = sectors(i => 2 * Math.PI * i / N);
    const gain = theta.map(t => 1 + a * Math.cos(t));
    const target = normalize(theta.map(t => Math.exp(b * Math.sin(t))));
    const base = sectors(i => {
      const row = Array(N).fill(0);
      for (const j of [left(i), right(i)]) row[j] = .09 * Math.min(1, target[j] / target[i]);
      row[i] = 1 - row[left(i)] - row[right(i)];
      return row;
    });
    const transition = base.map((row, i) => {
      const changed = row.map(p => p / gain[i]);
      changed[i] = 1 - changed[left(i)] - changed[right(i)];
      return changed;
    });
    const stationary = occupancy(target.map((p, i) => p * gain[i]), gain);
    return {
      a, b, theta, gain, target, base, transition,
      exactWall: stationary.wall, exactCorrected: stationary.corrected, exactWrong: stationary.wrong
    };
  }

  // Mulberry32 with private state. Preserve the initial draw and all holds.
  function randomSource(seed) {
    return () => {
      seed = (seed + 0x6D2B79F5) >>> 0;
      let x = Math.imul(seed ^ (seed >>> 15), seed | 1);
      x ^= x + Math.imul(x ^ (x >>> 7), x | 61);
      return ((x ^ (x >>> 14)) >>> 0) / 4294967296;
    };
  }

  /** Replay wall ticks, including holds, after discarding 8192 transitions.
   * All six TV distances compare to the same target π. The exact laws use
   * stationary probabilities, the three other laws use the sampled histogram.
   */
  function harmonicClockWalk({ a, b, steps = 500000, seed = 713 } = {}) {
    range('steps', steps, 1, 10000000);
    range('seed', seed, 0, 0xffffffff);
    if (!Number.isInteger(seed) || !Number.isInteger(steps)) {
      throw new RangeError('seed and steps must be integers');
    }
    const model = harmonicClockModel({ a, b });
    const random = randomSource(seed);
    const path = new Uint8Array(steps), counts = Array(N).fill(0);
    let i = Math.floor(random() * N);
    for (let k = -BURN; k < steps; ++k) {
      const u = random(), row = model.transition[i];
      if (u < row[left(i)]) i = left(i);
      else if (u < row[left(i)] + row[right(i)]) i = right(i);
      if (k >= 0) {
        path[k] = i;
        ++counts[i];
      }
    }
    const laws = occupancy(counts, model.gain);
    const result = { ...model, ...laws, steps, seed, burn: BURN, path, counts, tv: {} };
    for (const key of ['wall', 'corrected', 'wrong', 'exactWall', 'exactCorrected', 'exactWrong']) {
      result.tv[key] = sum(result[key].map((p, j) => Math.abs(p - model.target[j]))) / 2;
    }
    return result;
  }

  /** C_W(0)/V for x = W/tau. Include the removable limit at zero. */
  function windowVarianceRatio(x) {
    range('x', x, 0, Infinity);
    if (x < .001) return 1 + x * (-1/3 + x * (1/12 + x * (-1/60 + x/360)));
    return (x + Math.expm1(-x)) / x * (2 / x);
  }

  /** Average the stationary covariance V exp(-|h|/tau) over two windows.
   * h, W and tau share a time unit. F(t) = V tau² (exp(-|t|/tau)-1+|t|/tau)
   * has F'' = C. Its central difference works even for overlapping windows.
   */
  function windowCovariance(h, W, tau, V = 1) {
    range('h', h, -Infinity, Infinity);
    range('W', W, Number.MIN_VALUE, Infinity);
    range('tau', tau, Number.MIN_VALUE, Infinity);
    range('V', V, 0, Infinity);
    const x = W / tau;
    const lag = Math.abs(h);
    if (x === 0) return V * Math.exp(-lag / tau);
    if (!Number.isFinite(x)) return 0;
    if (lag >= W) {
      // The linear terms cancel. Factor first to avoid subtracting large values.
      return V * Math.exp(-(lag - W) / tau) * (Math.expm1(-x) / x) ** 2;
    }
    if (x > 2) {
      // Combine the linear terms before division when the window is long.
      // This preserves the small overlap when h approaches W from below.
      const y = lag / tau, overlap = W - lag;
      const exponentials = Math.exp(-x-y) - 2 * Math.exp(-y) + Math.exp(-overlap / tau);
      return V / x * (2 * (overlap / W) + exponentials / x);
    }
    // Measure t in units of W, so F below is the primitive divided by V W².
    const r = lag / W;
    const F = t => t * t / 2 * windowVarianceRatio(Math.abs(t) * x);
    return V * (F(r + 1) - 2 * F(r) + F(r - 1));
  }

  /** Sinkhorn-Knopp scaling of a positive square matrix. Multiplying the
   * log weights by two squares each weight before the first row update.
   */
  function sinkhorn(weights, logScale = 1) {
    range('logScale', logScale, Number.MIN_VALUE, Infinity);
    if (!Array.isArray(weights) || !weights.length) throw new RangeError('Expected a square matrix');
    const n = weights.length;
    const matrix = Array.from(weights, row => {
      if (!Array.isArray(row) || row.length !== n) throw new RangeError('Expected a square matrix');
      return Array.from(row, value => {
        range('weight', value, Number.MIN_VALUE, Infinity);
        const powered = value ** logScale;
        range('scaled weight', powered, Number.MIN_VALUE, Infinity);
        return powered;
      });
    });
    const columnSum = j => matrix.reduce((s, row) => s + row[j], 0);
    for (let iterations = 1; iterations <= 10000; ++iterations) {
      for (let i = 0; i < n; ++i) matrix[i] = normalize(matrix[i]);
      for (let j = 0; j < n; ++j) {
        const total = columnSum(j);
        if (!(total > 0)) throw new RangeError('Column weight underflow');
        for (const row of matrix) row[j] /= total;
      }
      let residual = 0;
      for (let i = 0; i < n; ++i) {
        residual = Math.max(residual, Math.abs(sum(matrix[i]) - 1), Math.abs(columnSum(i) - 1));
      }
      if (residual < 1e-14) return { matrix, iterations, residual };
    }
    throw new Error('Sinkhorn scaling did not converge');
  }

  function assignmentExample(n) {
    const weights = Array.from({ length: n }, () => Array(n).fill(1));
    weights[0][0] = 2;
    const orders = [];
    function enumerate(order, weight) {
      const i = order.length;
      if (i === n) orders.push({ order, weight });
      else for (let j = 0; j < n; ++j) {
        if (!order.includes(j)) enumerate(order.concat(j), weight * weights[i][j]);
      }
    }
    enumerate([], 1);
    const total = sum(orders.map(r => r.weight));
    const posterior = sum(orders.filter(r => r.order[0] === 0).map(r => r.weight)) / total;
    const unit = sinkhorn(weights), doubled = sinkhorn(weights, 2);
    return { weights, orders, posterior, unit, doubled, gap: doubled.matrix[0][0] - posterior };
  }

  /** With two slots, a scaled matrix has cross-ratio (x/(1-x))². Thus
   * doubling the log odds d enforces x = logistic(d) for every d. Freeze
   * that scale at three slots. Symmetry now gives x(1+x)/(1-x)² = 4, which
   * the enumerated posterior x = 1/2 cannot satisfy.
   */
  function threeSlotSinkhorn() {
    return { ...assignmentExample(3), closedForm: (9 - Math.sqrt(33)) / 6,
      twoSlot: assignmentExample(2) };
  }

  /** Swap two cued items through an initially vacant, uncued slot 0.
   * x scores a mismatch and h a vacancy. The increments h-x, 1-x, 1-h
   * are all nonnegative exactly when x <= h <= 1. Availability refers to
   * this three-swap route only. Counts are archived cued-only recall at
   * 2 s, eta=.05, h=.75 (Exp 4), independent of the chosen analytic scores.
   */
  function monotoneVacancyRoute({ x = -.5, h = .75, target = '321' } = {}) {
    range('x', x, -1, 1);
    range('h', h, -Infinity, Infinity);
    if (target !== '213' && target !== '321') throw new RangeError('Expected target 213 or 321');
    const outer = Number(target[0]);
    const swaps = [[0, outer], [0, 1], [0, outer]];
    const items = [0, 1, 2, 3];
    const states = [items.join('')];
    for (const [i, j] of swaps) {
      [items[i], items[j]] = [items[j], items[i]];
      states.push(items.join(''));
    }
    const scores = states.map(state => sum([...target].map((match, i) => {
      const item = state[i + 1];
      return item === '0' ? h : item === match ? 1 : x;
    })));
    const increments = [h - x, 1 - x, 1 - h];
    function graph(edges, hits321) {
      const available = swaps.every(([a, b]) => edges.some(e => e.includes(a) && e.includes(b)));
      const hits = target === '213' ? 51 : hits321;
      return { edges, available, hits, trials: 64, recall: hits / 64 };
    }
    return {
      target, x, h, states, swaps, scores, increments,
      monotone: increments.every(d => d >= 0),
      P4: graph([[1, 0], [0, 2], [2, 3]], 4),
      Star4: graph([[0, 1], [0, 2], [0, 3]], 48)
    };
  }

  /** Numeric CSS width in percent. Missing data or an invalid scale gives
   * an empty bar. Keep the original value for labels and tooltips.
   */
  function safeBarScale(value, limit) {
    if (!Number.isFinite(value) || !Number.isFinite(limit) || value <= 0 || limit <= 0) return 0;
    return 100 * Math.min(1, value / limit);
  }

  return Object.freeze({
    twoFlashRing, ringProfile, gaussianPooling, harmonicClockModel, harmonicClockWalk,
    windowVarianceRatio, windowCovariance, sinkhorn, threeSlotSinkhorn,
    monotoneVacancyRoute, safeBarScale
  });
});
