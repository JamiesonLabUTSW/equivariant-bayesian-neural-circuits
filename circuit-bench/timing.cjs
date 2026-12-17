#!/usr/bin/env node
/* Fixed-design fork perturbation. JSON goes to stdout. Use --check to replay. */
'use strict';
const assert = require('node:assert/strict');
const fs = require('node:fs');
const {createHash} = require('node:crypto');
const {Worker, isMainThread, parentPort, workerData} = require('node:worker_threads');
const B = require('./dist/engine.js');
const M = require('./dist/metrics.js');
const R = require('./dist/responses.js');
const mean = xs => xs.reduce((s,x) => s+x,0)/xs.length;
const rms = xs => Math.sqrt(mean(xs.map(x => x*x)));
const median = xs => {
  const a = xs.filter(x => x !== null).sort((a,b) => a-b);
  return a.length ? (a[Math.floor((a.length-1)/2)] + a[Math.floor(a.length/2)])/2 : null;
};
const base = {world:'step',count:6,wiring:'fork',split:.9,drive:0};
const seeds = Array.from({length:16},(_,i) => 862475+i), angles=[76,-76];
const duration=2, windowTau=8, output=5;
const schedule = {
  before:[3,[1]], at:[5,[1]], after:[7,[1]], sham:[5,[1]], all:[5,[1,2,3,4]]
};

// Check stream intervals before observing any trajectories. Reject any pair
// where the start of one xorshift32 segment lies inside the other.
function verifyStreams() {
  const earlier = [428,429,430,431,432,433,434,435,1351,1352,1353,1354,2871,2872,2873,2874,2875,2876,2877,2878];
  const starts=new Set(), n=B.N*Math.round(B.T/B.dt);
  for (const seed of [...earlier,...seeds]) for (let j=0;j<base.count;j++) {
    const z=(seed+Math.imul(j,2654435761))>>>0 || 123;
    assert(!starts.has(z),'Duplicate noise stream');
    starts.add(z);
  }
  const hint=new Uint8Array(1<<20), mask=hint.length-1;
  for (const z of starts) hint[z & mask]=1;
  for (let z of starts) for (let i=1;i<n;i++) {
    z^=z<<13;z^=z>>>17;z^=z<<5;
    if (hint[z & mask]) assert(!starts.has(z>>>0),'Overlapping noise streams');
  }
}
function trial(seed,angle) {
  const run = events => B.simulate({...base,seed,angle,events},{strict:true});
  const clean=run([]), control=M.score(clean);
  const out={seed,angle,clean:{loss:control.loss,coverage:control.coverage}};
  for (const [name,[start,relays]] of Object.entries(schedule)) {
    const arm=run(relays.map(ring=>({kind:name==='sham'?'gain':'silence',strength:1,ring,start,duration})));
    const scored=M.score(arm);
    const first=Math.round(start/B.h), end=Math.round((start+windowTau)/B.h);
    const clip=x=>({...x,frames:x.frames.slice(0,end+1)});
    const matched=R.response(clip(clean),clip(arm));
    const row=matched.rows[output], full=R.response(clean,arm);
    assert.equal(full.pre,0,'Mismatch before intervention');
    assert.equal(full.rows[0].peak,0,'Unexpected upstream propagation');
    if (name==='sham') assert.equal(full.max,0,'Unit gain changed a rate');
    if (name==='all') assert(row.peak>=R.threshold,'Positive control failed');
    for (let k=first;k<=first+Math.round(arm.c.delay/B.h);k++)
      assert.equal(row.values[k],0,'Output changed before synaptic delay elapsed');
    out[name]={
      rms:rms(row.values.slice(first)), fullRms:rms(full.rows[output].values),
      latency:row.onset===null?null:row.onset-start, recovery:row.recovery,
      loss:scored.loss, coverage:scored.coverage
    };
  }
  return out;
}
function slice(ids) { return ids.map(seed => angles.map(a=>trial(seed,a))); }
function aggregate(groups) {
  const all=groups.flat();
  function contrast(a,b) {
    const pairs=groups.map(g=>({seed:g[0].seed,baseline:{loss:mean(g.map(a))},treatment:{loss:mean(g.map(b))}}));
    const {mean:delta,lo,hi}=M.paired(pairs);
    return {mean:delta,lo,hi};
  }
  const report={};
  for (const name of Object.keys(schedule)) {
    const z=all.map(r=>r[name]);
    const detected=z.filter(x=>x.latency!==null);
    const branch=(field,angle)=>mean(all.filter(r=>r.angle===angle).map(r=>r[name][field]));
    report[name]={
      rms:contrast(()=>0,r=>r[name].rms),
      fullRms:mean(z.map(x=>x.fullRms)), rmsByAngle:angles.map(a=>branch('rms',a)),
      deltaLoss:contrast(r=>r.clean.loss,r=>r[name].loss),
      deltaByAngle:angles.map(a=>branch('loss',a)-mean(all.filter(r=>r.angle===a).map(r=>r.clean.loss))),
      coverage:mean(z.map(x=>x.coverage)), crossings:detected.length, noCrossing:z.length-detected.length,
      unresolved:detected.filter(x=>x.recovery===null).length,
      medianLatency:median(detected.map(x=>x.latency)), medianRecovery:median(detected.map(x=>x.recovery))
    };
  }
  const timing = field=>contrast(r=>(r.before[field]+r.after[field])/2,r=>r.at[field]);
  return {clean:{loss:mean(all.map(r=>r.clean.loss)),coverage:mean(all.map(r=>r.clean.coverage))},
          conditions:report, atMinusFlanks:{rms:timing('rms'),loss:timing('loss')}};
}
async function main() {
  verifyStreams();
  const jobs = [seeds.slice(0,8),seeds.slice(8)].map(ids => new Promise((resolve,reject)=>{
    const w=new Worker(__filename,{workerData:ids});
    w.once('message',resolve);w.once('error',reject);
    w.once('exit',code=>reject(Error('Worker exited without a result ('+code+')')));
  }));
  const groups=(await Promise.all(jobs)).flat();
  assert.deepEqual(groups.map(x=>x[0].seed),seeds);
  const sha256={};
  for(const f of ['./dist/engine.js','./dist/metrics.js','./dist/responses.js','./timing.cjs'])
    sha256[f]=createHash('sha256').update(fs.readFileSync(require.resolve(f))).digest('hex');
  const {seed,angle,...fixed}=B.config(base);
  const result = {sha256,fixed,strict:true,seeds,angles,schedule,duration,windowTau,
    threshold:R.threshold,hold:R.hold,simulations:groups.flat().length*6, ...aggregate(groups),rows:groups.flat()};
  // Keep the artifact compact. All aggregation above uses unrounded values.
  const bytes=JSON.stringify(result,(_,v)=>typeof v==='number'?Number(v.toFixed(8)):v,2)+'\n';
  if(process.argv[2]==='--check'){
    const ref=JSON.parse(fs.readFileSync(__dirname+'/protocols/timing-results.json','utf8'));
    const cur=JSON.parse(bytes);
    let maxDelta=0;
    function compareNum(a,b,path){
      if(typeof a==='number'&&typeof b==='number'){
        const d=Math.abs(a-b);if(d>maxDelta)maxDelta=d;
        assert(d<=1e-5,path+' delta '+d);
      }else if(Array.isArray(a)&&Array.isArray(b)){
        assert.equal(a.length,b.length,path+' length');
        for(let i=0;i<a.length;i++)compareNum(a[i],b[i],path+'['+i+']');
      }else if(a&&b&&typeof a==='object'&&typeof b==='object'){
        const ka=Object.keys(a).filter(k=>k!=='sha256').sort(),kb=Object.keys(b).filter(k=>k!=='sha256').sort();
        assert.deepEqual(ka,kb,path+' keys');
        for(const k of ka)compareNum(a[k],b[k],path+'.'+k);
      }else assert.deepEqual(a,b,path);
    }
    compareNum(cur,ref,'root');
    console.log('PASS fork timing, control assertions, stream guard and cross-platform replay (maxDelta='+maxDelta.toExponential(2)+')');
  } else process.stdout.write(bytes);
}
if(!isMainThread) parentPort.postMessage(slice(workerData));
else main().catch(err=>{console.error(err);process.exitCode=1});
