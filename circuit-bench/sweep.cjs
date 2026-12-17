#!/usr/bin/env node
/* Circuit Bench paired screening and holdout experiments. No external dependencies. */
'use strict';
const fs = require('node:fs');
const { createHash } = require('node:crypto');
const { availableParallelism } = require('node:os');
const { Worker, isMainThread, parentPort, workerData } = require('node:worker_threads');
const B = require('./dist/engine.js');
const Measures = require('./dist/metrics.js');
const hash = bytes => createHash('sha256').update(bytes).digest('hex');
const mean = values => values.reduce((sum, x) => sum + x, 0) / values.length;
const slots = Math.min(4, availableParallelism());

function check(ok, message) { if (!ok) throw new Error(message); }
function object(input, label, allowed) {
  check(input && typeof input === 'object' && !Array.isArray(input), 'Expected ' + label);
  if (allowed) for (const key of Object.keys(input)) {
    check(allowed.includes(key), 'Unknown ' + label + ' field ' + key);
  }
}
function split(study, field, min, max) {
  const all = new Set();
  for (const stage of [study.screen, study.holdout]) {
    const items = stage[field];
    check(Array.isArray(items) && items.length >= min && items.length <= max,
      'Each stage needs ' + min + '–' + max + ' ' + field);
    for (const item of items) {
      check(!all.has(item), 'Duplicate or overlapping ' + field);
      B.config({ [field === 'seeds' ? 'seed' : 'angle']: item });
      all.add(item);
    }
  }
}
// Two distinct seed labels can still reuse noise. Reject a shared start or
// any stream starting inside another ring's Box–Muller draw interval. Mirror
// gaussianStream in engine.js, which advances xorshift32 once per normal draw.
// The small bitmap avoids nearly all Map lookups in the inner loop.
function checkNoise(seeds, count) {
  const length = B.N * Math.round(B.T / B.dt);
  const starts = new Map(), mask = (1 << 20) - 1, bitmap = new Uint8Array(mask+1);
  function collision(a,b) { throw Error('Noise stream overlap between '+a+' and '+b+'. Use fresh seeds.'); }
  for (const seed of seeds) for (let ring=0; ring<count; ring++) {
    const id = 'seed '+seed+' R'+(ring+1), z = (seed+Math.imul(ring,2654435761))>>>0 || 123;
    if (starts.has(z)) collision(starts.get(z), id);
    starts.set(z,id);
    bitmap[z & mask] = 1;
  }
  for (const [start,id] of starts) {
    let z = start;
    for (let i=1; i<length; i++) {
      z ^= z<<13; z ^= z>>>17; z ^= z<<5;
      if (bitmap[z & mask] && starts.has(z>>>0)) collision(starts.get(z>>>0),id);
    }
  }
}

function validate(study) {
  object(study, 'study', ['prediction', 'baseline', 'candidates', 'screen', 'holdout', 'sham', 'limits', 'strict']);
  check(typeof study.prediction === 'string' && study.prediction.trim(), 'Write a prediction first');
  object(study.baseline, 'baseline');
  check(!('seed' in study.baseline), 'Supply seeds in screen and holdout');
  const baseline = B.config(study.baseline);
  check(study.strict === undefined || typeof study.strict === 'boolean', 'Expected a boolean strict flag');
  check(study.sham === undefined || typeof study.sham === 'boolean', 'Expected a boolean sham flag');
  check(!study.sham || baseline.events.length, 'Sham control requires baseline events');
  if (study.limits !== undefined) {
    object(study.limits, 'limits', ['minCoverage', 'minImprovement', 'maxActivityIncrease']);
    for (const [k,v] of Object.entries(study.limits)) {
      check(Number.isFinite(v) && v >= 0 && (k !== 'minCoverage' || v <= 1), 'Invalid ' + k);
    }
  }
  for (const stage of [study.screen, study.holdout]) object(stage, 'stage', ['seeds', 'angles']);
  split(study, 'seeds', 2, 128);
  if ('angles' in study.screen || 'angles' in study.holdout) {
    check(baseline.world !== 'aligned', 'Aligned inputs ignore angle');
    split(study, 'angles', 1, 16);
  }
  check(Array.isArray(study.candidates) && study.candidates.length && study.candidates.length <= 32,
    'Supply 1–32 candidates');
  const names = new Set();
  for (const option of study.candidates) {
    object(option, 'candidate', ['name', 'change']);
    check(typeof option.name === 'string' && option.name.trim() && !names.has(option.name),
      'Use distinct candidate names');
    names.add(option.name);
    object(option.change, 'change');
    check(Object.keys(option.change).length, 'Empty candidate change');
    for (const key of ['world', 'angle', 'seed', 'count', ...(study.sham ? ['events'] : [])]) {
      check(!(key in option.change), 'Cannot change ' + key + ' inside a pair');
    }
    B.config({ ...baseline, ...option.change });
  }
  const n = stage => stage.seeds.length * (stage.angles?.length || 1);
  const simulations = (n(study.screen) * (1 + names.size) + n(study.holdout) * 2) * (study.sham ? 2 : 1);
  check(simulations <= 8192, 'Split the study into smaller runs (limit 8192 simulations)');
  checkNoise([...study.screen.seeds, ...study.holdout.seeds], baseline.count);
  return { baseline, simulations };
}

// Keep a seed's paired interventions on one worker to reuse the noise stream.
function runChunk({ baseline, candidates, seeds, angles, sham, strict }) {
  function score(config) {
    const metrics = Measures.score(B.simulate(config, { summary:true, strict }));
    check(Number.isFinite(metrics.loss), 'No finite primary loss');
    return metrics;
  }
  function condition(config) {
    const measured = score(config);
    if (!sham) return measured;
    const clean = score({ ...config, events:[] });
    return { ...measured, sham:clean, excess:measured.loss - clean.loss };
  }
  return seeds.map(seed => ({ seed, conditions: angles.map(angle => {
    const config = { ...baseline, angle, seed };
    return { angle, baseline:condition(config),
      treatments:candidates.map(({ change }) => condition({ ...config, ...change })) };
  }) }));
}

async function evaluate(batch, jobs) {
  const count = Math.min(jobs, batch.seeds.length);
  if (count === 1) return runChunk(batch);
  const pool = [];
  try {
    const chunks = await Promise.all(Array.from({ length:count }, (_, job) => new Promise((resolve, reject) => {
      const seeds = batch.seeds.filter((_, i) => i % count === job);
      const worker = new Worker(__filename, { workerData:{ ...batch, seeds } });
      pool.push(worker);
      worker.once('message', resolve);
      worker.once('error', reject);
      worker.once('exit', code => reject(new Error('Worker exited before returning scores (' + code + ')')));
    })));
    const bySeed = new Map(chunks.flat().map(row => [row.seed, row]));
    return batch.seeds.map(seed => bySeed.get(seed));
  } finally {
    await Promise.all(pool.map(worker => worker.terminate()));
  }
}

// Average equally over prescribed angles WITHIN a seed, never treating frames or
// replays of the same noise draw under different angles as independent trials.
function comparison(rows, index, metric) {
  function collapse(observations) {
    const value = key => mean(observations.map(m =>
      metric === 'excess' ? m[key] - m.sham[key] : m[key]));
    return { loss:value('loss'), coverage:value('coverage'), totalActivity:value('totalActivity') };
  }
  const pairs = rows.map(({ seed, conditions }) => ({
    seed, baseline:collapse(conditions.map(x => x.baseline)),
    treatment:collapse(conditions.map(x => x.treatments[index]))
  }));
  return { controlMean:mean(pairs.map(x => x.baseline.loss)),
    candidateMean:mean(pairs.map(x => x.treatment.loss)), ...Measures.paired(pairs) };
}
// Check practical constraints per angle, so one easy trajectory cannot hide
// total loss of the output or a cost overrun on another.
function summarize(rows, name, index, study) {
  const limits = study.limits || {};
  const paths = rows[0].conditions.map(({ angle }, k) => {
    const controls = rows.map(r => r.conditions[k].baseline);
    const arms = rows.map(r => r.conditions[k].treatments[index]);
    const avg = (x, field) => mean(x.map(m => m[field]));
    const controlMean = avg(controls,'loss'), candidateMean = avg(arms,'loss');
    const coverage = avg(arms,'coverage'), activityIncrease = avg(arms,'totalActivity') - avg(controls,'totalActivity');
    const failed = [];
    if (coverage < limits.minCoverage) failed.push('minCoverage');
    if (activityIncrease > limits.maxActivityIncrease) failed.push('maxActivityIncrease');
    if (controlMean - candidateMean < limits.minImprovement) failed.push('minImprovement');
    return { angle, controlMean, candidateMean, coverage, activityIncrease, failed };
  });
  return { name, paths, meetsLimits:paths.every(p => p.failed.length === 0),
    loss:comparison(rows, index, 'loss'),
    ...(study.sham ? { excess:comparison(rows, index, 'excess') } : {}) };
}
async function sweep(study, jobs = Math.min(2, slots)) {
  check(Number.isInteger(jobs) && jobs >= 1 && jobs <= 4, 'Use --jobs 1 through 4');
  study = structuredClone(study); // Lock the protocol before launching asynchronous workers.
  const { baseline, simulations } = validate(study);
  const hashes = { protocol:hash(JSON.stringify(study)) };
  for (const key of ['./dist/engine.js', './dist/metrics.js', './sweep.cjs']) {
    hashes[key] = hash(fs.readFileSync(require.resolve(key)));
  }
  async function stage(plan, candidates) {
    const rows = await evaluate({ baseline, candidates, sham:study.sham, strict:study.strict === true,
      seeds:plan.seeds, angles:plan.angles || [baseline.angle] }, Math.min(jobs, slots));
    const scores = candidates.map(({ name }, index) => summarize(rows, name, index, study));
    return { scores, rows };
  }
  const screen = await stage(study.screen, study.candidates);
  const winner = screen.scores.filter(r => r.meetsLimits)
    .reduce((best, x) => !best || x.loss.mean < best.loss.mean ? x : best, null);
  const selected = study.candidates.find(c => c.name === winner?.name);
  const holdout = selected ? await stage(study.holdout, [selected]) : null;
  const skipped = selected ? 0 : study.holdout.seeds.length * (study.holdout.angles?.length || 1) * 2 * (study.sham ? 2 : 1);
  const {seed, ...baselineDefaultsApplied} = baseline; // Actual seeds vary by row.
  return { version:2, strict:study.strict === true, node:process.version, sha256:hashes, simulations:simulations - skipped, protocol:study,
    baselineDefaultsApplied, selected:selected?.name ?? null, screen, holdout };
}

if (require.main === module) {
  if (!isMainThread) parentPort.postMessage(runChunk(workerData));
  else (async () => {
    const args = process.argv.slice(2);
    check(!args.length || (args.length === 2 && args[0] === '--jobs'), 'Usage: node sweep.cjs [--jobs 1..4] < study.json');
    const spec = JSON.parse(fs.readFileSync(0, 'utf8'));
    const result = await sweep(spec, args.length ? Number(args[1]) : undefined);
    process.stdout.write(JSON.stringify(result, null, 2) + '\n');
  })().catch(error => { console.error(error.message); process.exitCode = 1; });
}
module.exports = { sweep, validate };
