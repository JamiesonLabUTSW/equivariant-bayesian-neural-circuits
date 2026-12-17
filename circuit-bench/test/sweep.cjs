'use strict';
const assert = require('node:assert/strict');
const { sweep, validate } = require('../sweep.cjs');
const protocol = {
  prediction:'Silencing the output should decrease coverage.',
  baseline:{ world:'step', count:1, events:[{kind:'kick',ring:0,start:5,duration:.5,strength:3,angle:50}] },
  sham:true,
  candidates:[{ name:'silent', change:{lesion:1} },{ name:'active',change:{split:.9} }],
  screen:{seeds:[12,13],angles:[40]},
  holdout:{seeds:[35,36],angles:[60,-95]},
  limits:{minCoverage:.5}
};
async function test() {
  for (const patch of [
    {prediction:''}, {strict:1}, {holdout:{seeds:[13,36],angles:[35]}},
    {holdout:{seeds:[35,36],angles:[40]}}, {screen:{seeds:[12,13]}},
    {limits:{minCoverage:1.1}}, {baseline:{count:2}}, {mystery:1},
    ...['angle','seed','world','count','events'].map(k => ({candidates:[{name:k,change:{[k]:1}}]}))
  ]) assert.throws(() => validate({...protocol,...patch}));
  // The next xorshift32 state after seed 1 is 270369. Distinct labels,
  // but nearly all the same draws. Use these two IDs in different splits.
  assert.throws(() => validate({...protocol,screen:{seeds:[1,12]},holdout:{seeds:[270369,35]}}), /stream overlap/);
  await assert.rejects(sweep(protocol,5));
  const a = await sweep(protocol,1), input=structuredClone(protocol), parallel = sweep(input,2);
  input.holdout.seeds[0] = 12; // An external caller cannot change a running protocol.
  const b = await parallel;
  assert.deepEqual(a,b,'serial and parallel results must agree');
  assert.equal(a.selected,'active');
  assert.deepEqual(a.screen.scores[0].paths[0].failed,['minCoverage']);
  assert.equal(a.holdout.scores.length,1);
  assert.equal(a.holdout.scores[0].name,a.selected);
  assert.equal(a.holdout.scores[0].loss.n,2,'one contrast per seed, not per angle');
  assert.equal(a.simulations,28);
  const rows = a.holdout.rows.flatMap(r => r.conditions);
  assert(rows.every(r => r.treatments.length === 1));
  const delta = rows.reduce((sum,r) => sum+r.treatments[0].excess-r.baseline.excess,0)/rows.length;
  assert(Math.abs(delta-a.holdout.scores[0].excess.mean) < 1e-10);
  // Changing all reserved conditions must leave screening and selection untouched.
  const changed = await sweep({...protocol,holdout:{seeds:[51,52],angles:[-130]}},1);
  assert.deepEqual(changed.screen,a.screen);
  assert.equal(changed.selected,a.selected);
  const stopped = await sweep({...protocol, limits:{minCoverage:1}},1);
  assert.equal(stopped.selected,null);
  assert.equal(stopped.holdout,null);
  assert.equal(stopped.simulations,12);
  const strict = await sweep({...protocol,strict:true,limits:{minCoverage:1}},2);
  assert.equal(strict.strict,true);
  const ref = require('../dist/engine.js').simulate({...protocol.baseline,seed:12,angle:40},{strict:true});
  const score = require('../dist/metrics.js').score(ref);
  assert.equal(strict.screen.rows[0].conditions[0].baseline.loss,score.loss);
  console.log('PASS paired screening, bounds, worker reproducibility, sham, coverage and holdout isolation');
}
test().catch(err => { console.error(err); process.exitCode=1; });
