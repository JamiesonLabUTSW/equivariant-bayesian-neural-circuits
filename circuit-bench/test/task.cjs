'use strict';
// From the Circuit Bench directory, run node test/task.cjs.
const assert = require('node:assert/strict');
const B = require(process.cwd() + '/dist/engine.js');
const R = require(process.cwd() + '/dist/readout.js');
const { sin, cos, abs, atan2, PI } = Math, rad = PI/180;
const gate = angle => sin(2*rad*angle)>0 ? 'A' : 'B';
const distance = (u,v) => abs(atan2(sin((u-v)*rad), cos((u-v)*rad))/rad);
const byTime = (r,t) => r.frames[Math.round(t/B.h)].rings[0];
const rateAtTest = run => byTime(run,12).rate.slice();
const test = (name, run) => { run(); console.log('PASS',name); };
const plan = R.examples(R.baseSeed);
function verifyPlan({train,test}) {
  const training = [-157.5,-112.5,-67.5,-22.5,22.5,67.5,112.5,157.5];
  const evaluation = [-150,-120,-60,-30,30,60,120,150];
  for (const [rows,grid] of [[train,training],[test,evaluation]]) {
    assert.equal(rows.length,24);
    for (const theta of grid) assert.equal(rows.filter(r=>r.angle===theta).length,3);
    assert.equal(rows.filter(r=>gate(r.angle)==='A').length,12);
    // A constant guess has exactly 90° average absolute error on an antipodal grid.
    assert(abs(rows.reduce((s,r)=>s+distance(73,r.angle),0)/rows.length-90)<1e-8);
  }
  // Independent linear overlap check. Even distinct xorshift32 seeds may be
  // near each other in the generator's orbit. Each ring consumes one draw
  // per cell per solver step, including both halves of every Box–Muller pair.
  const starts = new Set(), mask = (1<<18)-1, bitmap = new Uint8Array(mask+1);
  for (const {seed} of [...train,...test]) {
    assert(Number.isInteger(seed) && seed>=1 && seed<=2147483646);
    assert(!starts.has(seed),'duplicate noise seed');
    starts.add(seed);
    bitmap[seed & mask] = 1;
  }
  for (let z of starts) for(let i=1;i<B.N*Math.round(B.T/B.dt);i++) {
    z ^= z<<13; z ^= z>>>17; z ^= z<<5;
    if (bitmap[z & mask]) assert(!starts.has(z>>>0),'overlap between noise segments');
  }
}
test('reproducible, balanced, disjoint angles and noise segments',()=>{
  assert.deepEqual(plan,R.examples());
  assert.notDeepEqual(plan,R.examples(2027));
  verifyPlan(plan);
  verifyPlan(R.examples(2027));
  assert.throws(()=>R.examples(0));
  assert.throws(()=>R.examples(1.5));
  assert.throws(()=>R.examples(2147483647));
});

test('same observations through cue offset and no external evidence during retention',()=>{
  const ex = plan.test[0], a = R.sim(ex,.5,false), b = R.sim(ex,.5,true);
  for (const r of [a,b]) {
    assert.equal(r.c.world,'hold');
    assert.equal(r.c.angle,ex.angle);
    assert.equal(r.c.count,1);
    assert.equal(r.c.noise,.5);
    assert.equal(r.c.seed,ex.seed);
    assert.equal(r.edges.length,0);
    assert(r.frames.every(f=>f.p===0 && (f.t<6 ? f.q>0 : f.q===0)));
  }
  assert.deepEqual({...a.c,events:[]},{...b.c,events:[]});
  assert.equal(a.c.events.length,0);
  assert.equal(b.c.events.length,1);
  const e = b.c.events[0];
  assert(e.kind==='gain' && e.strength===0 && e.start===6 && e.duration>=6);
  for(let i=0;i<a.frames.length && a.frames[i].t<=6;i++)
    assert.deepEqual(a.frames[i].rings[0].rate,b.frames[i].rings[0].rate);
  assert(byTime(a,6).mass>0);
  assert.notDeepEqual(rateAtTest(a),rateAtTest(b));
  assert.deepEqual(rateAtTest(a),rateAtTest(R.sim(ex,.5,false)));
});

test('zero-noise control preserves direction while passive activity decays',()=>{
  const ex = plan.test[0];
  for(const cut of [false,true]){
    const sim = R.sim(ex,0,cut);
    assert.equal(sim.c.noise,0);
    const begin=byTime(sim,6), end=byTime(sim,12);
    assert(begin.phase!==null && end.phase!==null);
    assert(distance(end.phase,ex.angle)<1e-5);
    assert(distance(begin.phase,end.phase)<1e-5);
    if(cut) assert(end.mass<begin.mass*.01,'expected passive decay after removing recurrence');
  }
});

test('prediction uses the supplied weights and only current rates, with silence explicit',()=>{
  const W = Array.from({length:3},()=>new Float64Array(B.N));
  const x = new Float32Array(B.N);
  const silent = R.predict(W,x);
  assert.equal(silent.angle,null); assert.equal(silent.gate,null);
  // The two nonzero features need not indicate the correct preferred angle.
  // Swapping just gate weights must reverse the decision at identical angle.
  x[50]=2; x[70]=3;
  W[0][50]=-2; W[1][70]=1; W[2][50]=1; W[2][70]=-1;
  const p = R.predict(W,x);
  assert(Number.isFinite(p.angle) && distance(p.angle,atan2(3,-4)/rad)<1e-6);
  assert.equal(p.gate,'B');
  W[2][70]=1;
  const q = R.predict(W,x);
  assert(distance(q.angle,p.angle)<1e-6);
  assert.equal(q.gate,'A');
  const missing = R.predict(W,new Float32Array(B.N));
  assert.equal(missing.angle,null); assert.equal(missing.gate,null);
});

test('training follows relabelled data, including the half-turn gate symmetry',()=>{
  const angles = [...new Set(plan.train.map(r=>r.angle))];
  const rows = plan.train.map(({angle})=>{
    const rates = new Float32Array(B.N);
    rates[angles.indexOf(angle)]=10;
    return {angle,rates};
  });
  const weights = R.fit(rows);
  const rotated = R.fit(rows.map(({rates,angle})=>({rates,angle:(angle+270+360)%360-180})));
  for(const W of [weights,rotated]){
    assert.equal(W.length,3);
    for(const v of W) assert(v.length===B.N && v.every(Number.isFinite));
  }
  for(const {angle,rates} of rows){
    for(const [W,t] of [[weights,angle],[rotated,angle+90]]) {
      const prediction=R.predict(W,rates);
      assert(Number.isFinite(prediction.angle) && distance(prediction.angle,t)<1e-4);
      assert.equal(prediction.gate,gate(t));
      assert.equal(gate(t),gate(t+180));
    }
  }
});


// The dual solver should also solve the primal normal equations for the
// *training* data. This catches leaked test labels or an unintended intercept.
const dot=(a,b)=>a.reduce((s,x,i)=>s+x*b[i],0);
function verifyWeights(rows,weights){
  const lambda=Math.max(1e-12,.01*rows.reduce((s,r)=>s+dot(r.rates,r.rates),0)/rows.length);
  const targets=[a=>cos(a*rad),a=>sin(a*rad),a=>gate(a)==='A'?1:-1];
  assert.equal(weights.length,3);
  weights.forEach((w,k)=>{
    assert.equal(w.length,B.N);
    const grad=Float64Array.from(w,x=>x*lambda);
    for(const {rates,angle} of rows){
      const residual=dot(w,rates)-targets[k](angle);
      for(let j=0;j<B.N;j++)grad[j]+=residual*rates[j];
    }
    assert(Math.max(...grad.map(abs))<1e-7,'ridge normal equation residual too large');
  });
}
test('wrapped loss, missing prediction and balanced gate scoring',()=>{
  assert.equal(R.evaluate({angle:-179,gate:'A'},179).error,2);
  const absent=R.evaluate({angle:null,gate:null},-30);
  assert.equal(absent.error,90);
  assert.equal(absent.correct,.5);
  assert.throws(()=>R.fit([]));
  assert.throws(()=>R.predict([],new Float32Array(B.N-1)));
});
test('independent replay of training, held-out predictions, six score summaries and coverage',()=>{
  const result=R.run(R.baseSeed,.5);
  assert.deepEqual(result.train,plan.train);
  assert.equal(result.readAt,12);
  assert.equal(result.rows.length,plan.test.length);
  const keys=['intact','cut','refit','phase','offPhase','blank'];
  const tallies=Object.fromEntries(keys.map(k=>[k,{error:0,accuracy:0,angleCoverage:0,gateCoverage:0}]));
  const train=cut=>plan.train.map(ex=>({rates:rateAtTest(R.sim(ex,.5,cut)),angle:ex.angle}));
  verifyWeights(train(false),result.weights);
  verifyWeights(train(true),result.refit);
  const vector=q=>({angle:q.phase,gate:q.phase==null?null:gate(q.phase)});
  const frozen=structuredClone([result.weights,result.refit]);
  let mass=0,offMass=0;
  for(const [i,ex] of plan.test.entries()){
    const row=result.rows[i];
    assert.equal(row.seed,ex.seed);
    assert.equal(row.angle,ex.angle);
    assert.equal(row.targetGate,gate(ex.angle));
    const intact=byTime(R.sim(ex,.5,false),12),cut=byTime(R.sim(ex,.5,true),12);
    const predicted={
      intact:R.predict(result.weights,intact.rate.slice()),
      cut:R.predict(result.weights,cut.rate.slice()),
      refit:R.predict(result.refit,cut.rate.slice()),
      phase:vector(intact),offPhase:vector(cut),blank:{angle:0,gate:'A'}
    };
    assert.equal(row.mass,intact.mass);
    assert.equal(row.offMass,cut.mass);
    mass+=intact.mass; offMass+=cut.mass;
    for(const k of keys){
      const {angle,gate:action}=predicted[k];
      const error=angle===null?90:distance(angle,ex.angle);
      const hit=action===null?.5:Number(action===gate(ex.angle));
      assert.equal(row[k].angle,angle);
      assert.equal(row[k].gate,action);
      assert(abs(row[k].error-error)<1e-8);
      assert.equal(row[k].correct,hit);
      tallies[k].error+=error; tallies[k].accuracy+=hit;
      tallies[k].angleCoverage+=Number(angle!==null); tallies[k].gateCoverage+=Number(action!==null);
    }
  }
  const n=plan.test.length;
  assert(abs(mass/n-result.meanMass)<1e-8);
  assert(abs(offMass/n-result.meanOffMass)<1e-8);
  for(const k of keys) for(const field of Object.keys(tallies[k]))
    assert(abs(result.scores[k][field]-tallies[k][field]/n)<1e-8,k+' '+field);
  assert.deepEqual([result.weights,result.refit],frozen,'test data changed the model');
  assert.equal(result.scores.blank.error,90);
  assert.equal(result.scores.blank.accuracy,.5);
  assert(result.scores.intact.error<90 && result.scores.intact.accuracy>.5);
  console.log({seed:result.seed,trials:n,meanErrorDegrees:result.scores.intact.error,
    gateCorrect:tallies.intact.accuracy,offErrorDegrees:result.scores.cut.error});
});
