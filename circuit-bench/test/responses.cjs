'use strict';
const assert=require('node:assert/strict'),B=require('../dist/engine.js');
const R=require('../dist/responses.js'),plan=require('../dist/jobs.js');
const {validate}=require('../sweep.cjs');
const control=B.simulate({count:4,wiring:'chain'});
const disturbed=B.simulate({...control.c,events:[{kind:'silence',ring:1,start:5,duration:2}]});
const result=R.response(control,disturbed);
assert.equal(result.pre,0);
assert.equal(result.rows[0].peak,0);
assert.equal(result.rows[1].onset,5);
assert(result.rows[2].onset>=5.3);
assert(result.rows[3].onset>=5.6);
assert.equal(result.reached,3);
assert.equal(R.response(control,control).reached,0);
assert.equal(R.response(control,control).rows[0].recovery,null);
assert.throws(()=>R.response(control,{...control,c:{...control.c,seed:55}}));
assert.throws(()=>R.response(control,B.simulate(control.c,{summary:true})),/saved unit rates/);
assert.equal(R.compact(result).rings[3].ring,4);
assert.equal(R.compact(result).rings[0].values,undefined);
// Synthetic late relapse. Exactly 0.50 τ remaining is sufficient, 0.45 is not.
function trace(last){
 const r=B.simulate({count:1});
 const s=structuredClone(r);
 s.c.events=[{start:5,duration:2}];
 s.frames[last].rings[0].rate.fill(2000);
 return R.response(r,s).rows[0].recovery;
}
assert.equal(trace(309),8.5);assert.equal(trace(310),null);
console.log('PASS response propagation, pre-event null, pairing, sustained return and unresolved trials');
// Check the accelerated browser scheduler against the independent linear scanner.
for(const origin of [428,2147483646]){
 const seeds=plan(origin,16,32,288000);
 assert.equal(seeds.length,32);assert(!seeds.includes(origin));
 assert.deepEqual(plan(origin,16,8,288000),seeds.slice(0,8));
 validate({prediction:'check',baseline:{count:16},candidates:[{name:'off',change:{sensor:false}}],
  screen:{seeds:[origin,...seeds.slice(0,16)]},holdout:{seeds:seeds.slice(16)}});
}
console.log('PASS large-batch noise schedules against independent overlap checks');
const row=R.scorePair(control.c,disturbed.c);
assert.deepEqual(row.treatment,require('../dist/metrics.js').score(disturbed));
assert.equal(row.output.peak,result.rows.at(-1).peak);
assert.equal(row.output.onset,result.rows.at(-1).onset);
assert.equal(row.output.recovery,result.rows.at(-1).recovery);
assert.equal(row.output.pre,0);
assert.equal(R.scorePair(control.c,control.c).output,undefined);
console.log('PASS repeated perturbation scores with output-only snapshot storage');
