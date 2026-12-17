'use strict';
const assert = require('node:assert/strict');
const B = require('../dist/engine.js');
const ref = require('./reference.cjs');
const M = require('../dist/metrics.js');
const check = (name, fn) => { fn(); console.log('PASS', name); };
const near = (a,b,tol=1e-9) => assert(Math.abs(a-b)<=tol, String(a)+' != '+String(b));
const ring = phase => ({ phase, mass:phase===null ? 0 : 4, order:phase===null ? 0 : .6 });
const example = (world,theta,phase) => ({
  c:{count:1, world, sensor:true, angle:90},
  frames:Array.from({length:321}, (_,i)=>({ t:i/20,theta:theta(i),rings:[ring(phase(i))] }))
});

check('angular wrap, active-only score, missing penalty and cost',()=>{
  const run = example('conflict',()=>179,i=>i%2===0?-179:null);
  let s = M.score(run);
  near(s.error,2); near(s.coverage,161/321); near(s.loss,(2*161+90*160)/321);
  near(s.order,.6*161/321); near(s.energy,4*161/321);
  assert.equal(s.bearingError,null);
  assert.equal(s.phaseLock,null);
  const silent = M.score(example('step',()=>8,()=>null));
  assert.equal(silent.loss,90); assert.equal(silent.error,null);
  assert.equal(silent.coverage,0); assert.equal(silent.recovery,null);
  assert.throws(()=>M.score(example('step',()=>8,()=>NaN)),/Invalid/);
});
check('output readout and action error can disagree',()=>{
  const run = example('pursuit',()=>50,()=>50);
  const s = M.score(run);
  near(s.error,0); near(s.decodingLoss,0); near(s.bearingError,50);
  near(s.loss,50);
});
check('step must stay within threshold for the full dwell time',()=>{
  const target = i=>i<100?-45:90;
  const trial = example('step',target,i=>i<100?-45:i<110?90:i<120?70:75);
  near(M.score(trial).recovery,1);
  near(M.score(example('step',target,target)).recovery,0);
  assert.equal(M.score(example('step',target,i=>i<311?-45:90)).recovery,null);
  trial.c.sensor=false; assert.equal(M.score(trial).recovery,null);
});
check('hold alignment treats opposite reports as -1 and silence as 0',()=>{
  for (const [p,v] of [[90,1],[-90,-1],[0,0],[null,0]]) {
    const run = example('hold',()=>90,i=>i<120?0:p);
    near(M.score(run).retention,v);
  }
});
check('sweep lag recovers known shifts and rejects silent or flat series',()=>{
  const y = i=>108*Math.sin(i*Math.PI/120);
  for(const k of [0,25,80])near(M.score(example('sweep',y,i=>y(i-k))).lag,k/20);
  for(const p of [0,null])assert.equal(M.score(example('sweep',y,()=>p)).lag,null);
});
check('summary-only and full runs use the same observable quantities',()=>{
  const cfg = {world:'pursuit',count:4,wiring:'fork',seed:3041};
  const full = B.simulate(cfg), small = B.simulate(cfg,{summary:true});
  const s = M.score(full), t = M.score(small);
  for(const key in s) {
    if(s[key]===null)assert.equal(t[key],null);
    else near(s[key],t[key]);
  }
  const fullStats = B.stats(full,3);
  near(s.error,fullStats.meanAbsoluteError);
  near(s.bearingError,fullStats.meanBearingError);
  near(s.order,fullStats.meanOrder); near(s.phaseLock,fullStats.phaseLock);
  near(s.totalActivity,Array.from({length:4},(_,i)=>B.stats(full,i).meanMass).reduce((a,b)=>a+b));
  near(s.totalActivity,4*s.energy);
  assert.equal(typeof M.suggest(full.c,s),'string');
});
check('v1 trajectory scoring reproduces the pursuit protocol',()=>{
  const spec = require('../pursuit.json');
  const expected = require('../pursuit-results.json').rows[0];
  for(const key of ['baseline','treatment']) {
    const cfg = {...spec.baseline, ...(key==='treatment'?spec.change:{}), seed:spec.seeds[0]};
    const before = M.score(ref.simulate(cfg));
    near(before.loss,expected[key].meanBearingError,1e-8);
    near(M.score(B.simulate(cfg)).loss,before.loss,1e-5);
  }
});
check('paired intervals are reproducible, directional and seed-level',()=>{
  const rows = Array.from({length:8},(_,i)=>({seed:i+1, baseline:{loss:10,coverage:1,totalActivity:5},
    treatment:{loss:9-i,coverage:.75,totalActivity:7}}));
  let s = M.paired(rows);
  assert.deepEqual(s,M.paired(rows.slice().reverse()));
  assert.equal(s.n,8);assert.equal(s.wins,8);assert.equal(s.ties,0);
  near(s.p,2/256);near(s.mean,-4.5);near(s.median,-4.5);near(s.sd,Math.sqrt(6));
  near(s.coverageDelta,-.25); near(s.activityDelta,2);
  assert(s.lo < s.mean && s.hi > s.mean && s.hi < 0);
  const reverse = M.paired(rows.map(r=>({seed:r.seed,baseline:r.treatment,treatment:r.baseline})));
  near(reverse.lo,-s.hi); near(reverse.hi,-s.lo);near(reverse.p,s.p);
  assert.equal(M.paired(rows.slice(0,1)).lo,null);
  const tie = M.paired(rows.map(r=>({...r,treatment:r.baseline})));
  assert.equal(tie.p,null);assert.equal(tie.ties,8);assert.equal(tie.hi,0);
  assert.throws(()=>M.paired([rows[0],rows[0]]),/distinct/);
  assert.throws(()=>M.paired([{seed:1,baseline:{loss:null},treatment:{loss:4}}]),/finite/);
  assert.throws(()=>M.paired([]),/least one/);
});
