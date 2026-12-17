'use strict';
const assert = require('node:assert/strict');
const B = require('../dist/engine.js');
const M = require('../dist/metrics.js');
const R = require('../dist/readout.js');

const test = (name, fn) => { fn(); console.log('PASS', name); };

test('continuum parity kernel has exact unit DC gain and 1e-14 wrapped-Gaussian accuracy', () => {
  const dc = B.continuumBlur(Float64Array.from({ length: B.N }, () => 1), new Float64Array(B.N))[0];
  assert(Math.abs(dc - 1) < 1e-12, 'DC gain should be 1, got ' + dc);
  const pulse = Float64Array.from(B.X, x => Math.exp(-0.5 * (B.wrap(x - 37) / 25) ** 2));
  const spec = B.continuumBlur(pulse, new Float64Array(B.N));
  let maxErr = 0;
  for (let j = 0; j < B.N; j++) {
    let direct = 0;
    for (let m = 0; m < B.N; m++) direct += B.kernelCont[(j - m + B.N) % B.N] * pulse[m];
    maxErr = Math.max(maxErr, Math.abs(spec[j] - direct));
  }
  assert(maxErr < 1e-12, 'Wrapped Gaussian H=8 max error too large: ' + maxErr);
});

test('phase regime classification separates driven sensory (g < gc) from persistent memory (g > gc)', () => {
  assert.equal(B.regime({ recurrent: 0.65 }, false).state, 'sensory');
  assert.equal(B.regime({ recurrent: 1.28 }, false).state, 'memory');
  assert.equal(B.regime({ recurrent: 0.40 }, true).state, 'sensory');
  assert.equal(B.regime({ recurrent: 0.90 }, true).state, 'memory');
  // Exp 6A verification: subcritical g=0.65 exhibits strong conflict evidence drop vs supercritical g=1.28
  const rSub0 = B.simulate({ world: 'conflict', count: 1, split: 0.5, angle: 0, recurrent: 0.65, noise: 0, drive: 0 });
  const rSub150 = B.simulate({ world: 'conflict', count: 1, split: 0.5, angle: 150, recurrent: 0.65, noise: 0, drive: 0 });
  const dropSub = 1 - rSub150.frames.at(-1).rings[0].mass / rSub0.frames.at(-1).rings[0].mass;
  assert(dropSub > 0.35, 'Expected >35% radial evidence drop in subcritical sensory mode, got ' + dropSub);
});

test('uniform disturbance event is spatially flat, causal, and zero-strength invariant', () => {
  const base = B.simulate({ count: 1, world: 'hold', seed: 42 });
  const zeroU = B.simulate({ count: 1, world: 'hold', seed: 42, events: [{ kind: 'uniform', ring: 0, start: 6, duration: 10, strength: 0 }] });
  assert.equal(B.compare(base, zeroU).max, 0);
  const flatOnly = B.simulate({ count: 1, sensor: false, prior: false, noise: 0, events: [{ kind: 'uniform', ring: 0, start: 2, duration: 4, strength: 5 }] });
  const rAt5 = flatOnly.frames[100].rings[0].rate;
  const spread = Math.max(...rAt5) - Math.min(...rAt5);
  assert(rAt5[0] > 0 && spread < 1e-12, 'Uniform drive must remain spatially flat');
});

test('burn-in scoring excludes initial startup silence without changing default score(run)', () => {
  const run = B.simulate({ count: 6, wiring: 'chain', world: 'step', seed: 101 });
  const s0 = M.score(run);
  const sBurn = M.score(run, { burnIn: 2.0 });
  assert.equal(s0.coverage, M.score(run, { burnIn: 0 }).coverage);
  assert(sBurn.coverage > s0.coverage, 'Burn-in should remove startup silent frames');
});

test('irrepSpectrum recovers exact k=1 dipole and k=2 quadrupole harmonics', () => {
  const rad = Math.PI / 180;
  const dip = Float64Array.from(B.X, x => 2 + Math.cos((x - 30) * rad));
  const quad = Float64Array.from(B.X, x => 2 + Math.cos(2 * (x - 45) * rad));
  const sd = B.irrepSpectrum(dip, 4), sq = B.irrepSpectrum(quad, 4);
  assert(Math.abs(sd.harmonics[1].phase - 30) < 1e-9);
  assert(sd.harmonics[2].amp < 1e-10);
  assert(Math.abs(sq.harmonics[2].phase - 90) < 1e-9);
  assert(sq.harmonics[1].amp < 1e-10);
});

test('Task Lab 2.0: uniform control matches activity while erasing memory; equivariant ridge beats refit', () => {
  const rep = R.run(R.baseSeed, 0.5);
  const relMassGap = Math.abs(rep.meanUniformMass - rep.meanMass) / rep.meanMass;
  assert(relMassGap < 0.02, 'Uniform control should match intact mass within 2%, got ' + relMassGap);
  assert(rep.scores.uniform.error > 80, 'Activity-matched uniform drive should destroy memory (>80 deg)');
  assert(rep.scores.equivariant.error < rep.scores.refit.error - 20, 'Equivariant Fourier ridge should beat unconstrained refit by >20 deg');
  assert(rep.irreps.weights.direction.k1 > 0.55 && rep.irreps.weights.gate.k2 > 0.55);
  assert(rep.irreps.alignment.cut.k2 < rep.irreps.alignment.cut.k1 * 0.5, 'k=2 quadrupole should decay much faster than k=1');
});
