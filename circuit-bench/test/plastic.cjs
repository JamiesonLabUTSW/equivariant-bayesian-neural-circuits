'use strict';
// Run from the Circuit Bench directory with Node.js.
const assert = require('node:assert/strict');
const fs = require('node:fs'),path = require('node:path'),vm=require('node:vm');
const source=name=>fs.readFileSync(path.join(__dirname,'../dist',name),'utf8');
const {abs, max, hypot, sin, cos, PI, atan2} = Math;
const rad = PI/180;
const wrap = x => atan2(sin(x*rad),cos(x*rad))/rad;
const distance = (a,b) => abs(wrap(a-b));
function test(name,fn) {fn(); console.log('PASS',name)}
function close(actual,expected,tol,label) {
 assert(abs(actual-expected)<=tol, label+' · got '+actual+', expected '+expected);
}
function phase(rates) {
 // The decoder here knows only the angular grid and rates of the last ring.
 let x=0,y=0;
 for(let i=0;i<rates.length;i++) {
  const angle = (i*360/rates.length-180)*rad;
  x+=rates[i]*cos(angle);
  y+=rates[i]*sin(angle);
 }
 return hypot(x,y)>1e-10 ? atan2(y,x)/rad : null;
}
function checkRates(rates) {
 assert.equal(rates.length,180);
 let total=0;
 for(const r of rates){
  assert(Number.isFinite(r)&&r>=0);
  total+=r;
 }
 // Divisive normalization constrains each population sum (Float32 tolerance).
 assert(total<=2000.001);
}
const P=require('../dist/plastic.js');
const B=require('../dist/engine.js');
require('../dist/learned-examples.js');
const independent='steer_indep',examples=globalThis.learnedExamples;
const seed=713, task='select', split=P.dataset(task,seed);
const train=split.train, q=train.find(e=>e.rule===1);
const init=P.start(task,seed);
const states=(p,e)=>P.run(p,e,{dt:.1,trace:true});
const separation=e=>Math.round(distance(e.a,e.b)*1e6);
const pair=e=>[e.a,e.b].join('/');
const rotated=(e,delta)=>({...e,a:wrap(e.a+delta),b:wrap(e.b+delta),target:wrap(e.target+delta)});
const four=P.dataset(independent,seed),fitted=examples.find(r=>r.task===independent).history.at(-1).params;
const tolerance=1e-6;

test('deterministic splits, paired instructions and unseen relative separations',()=>{
 assert.deepEqual(split,P.dataset(task,seed));
 assert.deepEqual(init,P.start(task,seed));
 assert.equal(init.length,18);
 assert.equal(P.start('turn',seed).length,2);
 for(const mode of ['select','steer']){
  const d=P.dataset(mode,seed);
  for(const rows of [d.train,d.validation,d.test]){
   assert(rows.length>0);
   for(const e of rows){
    assert([1,-1].includes(e.rule));
    assert(separation(e)>0);
    const other=rows.find(t=>pair(t)===pair(e)&&t.rule===-e.rule);
    assert(other,'missing opposite query on the same sensory pair');
    const offset=mode==='steer'?45*e.rule:0;
    assert(distance(e.target,(e.rule===1?e.a:e.b)+offset)<1e-7);
   }
  }
  const cues=rows=>new Set(rows.flatMap(e=>[e.a,e.b]));
  const earlier=cues([...d.train,...d.validation]);
  for(const c of cues(d.test))assert(!earlier.has(c),'test angle reused');
  const seen = new Set([...d.train,...d.validation].map(separation));
  assert(d.test.every(e=>!seen.has(separation(e))),'test separation reused');
 }
});

test('independent 2×2 design balances all four targets at each pair and held-out time',()=>{
 assert.deepEqual(P.tasks,['turn','select','steer',independent]);
 assert.deepEqual(P.start(independent,seed).slice(0,18),init);
 assert.equal(fitted.length,23);
 const old=P.dataset('steer',seed);
 for(const [name,times,count] of [['train',[6.5,7.5],128],['validation',[6.5,7.5],32],['test',[6,7,8],192]]){
  const rows=four[name];
  assert.equal(rows.length,count);
  assert.deepEqual([...new Set(rows.map(e=>e.readout))],times);
  for(const t of times){
   const queries=rows.filter(e=>e.readout===t);
   const pairs=[...new Set(old[name].map(pair))];
   assert.deepEqual([...new Set(queries.map(pair))],pairs);
   for(const p of pairs){
    const quartet=queries.filter(e=>pair(e)===p);
    assert.deepEqual(quartet.map(e=>[e.rule,e.turn]),[[1,1],[1,-1],[-1,1],[-1,-1]]);
    for(const e of quartet){
     assert(distance(e.target,(e.rule===1?e.a:e.b)+45*e.turn)<tolerance);
     assert.equal(e.noiseSeed,rows.find(r=>pair(r)===p).noiseSeed);
    }
   }
  }
 }
 const early=[...four.train,...four.validation];
 const angles=new Set(early.flatMap(e=>[e.a,e.b])),seen=new Set(early.map(separation));
 assert(four.test.every(e=>!angles.has(e.a)&&!angles.has(e.b)&&!seen.has(separation(e))));
});

test('zero leakage before 4 tau, fixed cue and gate times, no target or deadline in dynamics',()=>{
 const quartet=four.test.slice(0,4),e=quartet[0];
 for(const noise of [0,.25]){
  const run=(trial,options)=>P.run(fitted,trial,{trace:true,noise,...options});
  const base=run(e);
  assert.equal(base.frames.length,61);
  for(const other of quartet.slice(1)){
   const changed=run(other);
   assert.deepEqual(base.frames.slice(0,41),changed.frames.slice(0,41));
   assert(distance(base.phase,changed.phase)>1);
  }
  const relabeled=run({...e,target:wrap(e.target+83)});
  assert.deepEqual(relabeled.frames,base.frames);
  assert.notEqual(relabeled.loss,base.loss);
  for(const readout of [6.5,7,7.5,8]){
   const later=run(e,{readout});
   assert.equal(later.frames.length,readout*10+1);
   assert.deepEqual(later.frames.slice(0,61),base.frames);
  }
  assert(base.frames[40].rings.slice(2).every(r=>r.mass===0));
  assert(base.frames[41].rings[2].mass>0);
  assert.equal(base.frames[41].rings[4].mass,0);
  assert(base.frames[42].rings[4].mass>0);
  if(noise)assert.notEqual(base.phase,run(e,{noiseSeed:e.noiseSeed+1}).phase);
 }
 assert.throws(()=>P.run(fitted,e,{grad:true,noise:.25}),/evaluation-only/);
});

test('2×2 symmetry under memory exchange and reflection with the turn sign reversed',()=>{
 const swapped=fitted.slice(),mirrored=fitted.slice();
 for(const [i,j] of [[0,2],[1,3],[10,11],[12,13]])[swapped[i],swapped[j]]=[swapped[j],swapped[i]];
 for(const i of [16,17])swapped[i]*=-1;
 // Reflection negates the unconditioned odd kernels. A simultaneous sign
 // flip negates the conditional odd kernels, so reverse only the sign biases.
 for(const i of [1,3,5,7,9,18,19])mirrored[i]*=-1;
 for(const e of four.test.slice(0,4)){
  const original=P.run(fitted,e);
  const exchange=P.run(swapped,{...e,a:e.b,b:e.a,rule:-e.rule});
  const mirror=P.run(mirrored,{...e,a:-e.a,b:-e.b,turn:-e.turn,target:-e.target});
  assert(distance(original.phase,exchange.phase)<tolerance);
  assert(distance(original.phase,-mirror.phase)<tolerance);
  assert(distance(original.phase+46,P.run(fitted,rotated(e,46)).phase)<tolerance);
 }
});

test('removing either instruction bit makes its matched queries indistinguishable',()=>{
 const rows=four.test.slice(0,4);
 for(const [mode,other] of [['sign',1],['cue',2],['rule',3]]){
  const w=P.intervene(fitted,mode);
  const a=states(w,rows[0]),b=states(w,rows[other]);
  assert.deepEqual(a.frames,b.frames);
  assert(a.error+b.error+tolerance>=distance(rows[0].target,rows[other].target));
  if(mode==='rule')assert.deepEqual(a.frames,P.run(fitted,rows[0],{blind:true,trace:true}).frames);
 }
 const zero=P.intervene(fitted,'skew');
 for(const i of [1,3,5,7,9,20,21,22])assert.equal(zero[i],0);
});

test('rates, time grid, causal instruction, and a fixed circular readout',()=>{
 const opposite=train.find(t=>pair(t)===pair(q)&&t.rule!==q.rule);
 const a=states(init,q), b=states(init,opposite);
 assert.equal(a.frames.length,81);
 for(let k=0;k<a.frames.length;k++){
  const f=a.frames[k];
  close(f.t,k*.1,1e-10,'step');
  assert.equal(f.rings.length,5);
  for(let j=0;j<5;j++){
   const r=f.rings[j];
   checkRates(r.rate);
   close(r.mass,r.rate.reduce((s,t)=>s+t,0),.0002,'mass');
   if(k===0)assert.equal(r.mass,0);
   // Inputs remain sealed until the common gate opens at t=4. With a
   // simultaneous Euler update, R5 must wait one further step for R3/R4.
   if((k<=40&&j>=2)||(k===41&&j===4))assert.equal(r.mass,0);
   if(k===40&&j<2)assert(r.mass>0);
   if(k===41&&(j===2||j===3))assert(r.mass>0);
   if(k===42&&j===4)assert(r.mass>0);
   if(k<=40 || j<2)assert.deepEqual(r.rate,b.frames[k].rings[j].rate);
  }
 }
 const predicted=phase(a.frames.at(-1).rings.at(-1).rate);
 assert(Number.isFinite(predicted));
 assert(distance(predicted,a.phase)<1e-4);
 close(a.error,distance(predicted,q.target),1e-4,'angle error');
 // Before computing the supervised loss, no dynamics may consult the target.
 const relabel=states(init,{...q,target:wrap(q.target+73)});
 assert.deepEqual(a.frames,relabel.frames);
 assert.notEqual(a.loss,relabel.loss);
 assert.deepEqual(a,states(init,q));
});

test('rotating a cue pair and target rotates all activity by the same number of cells',()=>{
 const k=23;
 const a=states(init,q), b=states(init,rotated(q,2*k));
 close(a.loss,b.loss,1e-7,'equivariant loss');
 assert(distance(a.phase+2*k,b.phase)<1e-6);
 let worst=0;
 for(let i=0;i<a.frames.length;i++)for(let j=0;j<5;j++){
  const x=a.frames[i].rings[j].rate,y=b.frames[i].rings[j].rate;
  for(let m=0;m<x.length;m++)worst=max(worst,abs(x[m]-y[(m+k)%180]));
 }
 assert(worst<1e-4,'unexpected equivariance error '+worst);
});

test('cutting the rule and severing the final afferents give distinct controls',()=>{
 const other=train.find(t=>pair(t)===pair(q)&&t.rule!==q.rule);
 const blind=init.slice(); blind[16]=blind[17]=0;
 const x=states(blind,q), y=states(blind,other);
 assert.deepEqual(x.frames,P.run(init,q,{blind:true,trace:true}).frames);
 assert.deepEqual(x.frames,y.frames);
 // A single response to paired queries cannot beat half the cue separation.
 assert((x.error+y.error)+1e-6>=distance(q.a,q.b));
 const cut=init.slice(); cut[14]=cut[15]=0;
 const silent=states(cut,q);
 assert(silent.frames.every(f=>f.rings.at(-1).mass===0));
 assert.equal(silent.phase,null);
 assert(Number.isFinite(silent.loss));
});

test('BPTT against central differences for every parameter, both bits and all scales',()=>{
 let worst=0, checked=0;
 for(const mode of P.tasks){
  const p=P.start(mode,seed).map((x,i)=>x+.008*cos(1.8*i+1));
  const cases=P.dataset(mode,seed).train;
  const samples=cases.slice(0,mode==='turn'?1:mode===independent?4:2);
  const active=new Set();
  for(const e of samples)for(const scale of mode===independent?[600,1200,1800]:[1200]){
   const old=p.slice(), result=P.run(p,e,{scale,grad:true});
   const g=result.gradient;
   assert(g.length===p.length);
   assert.deepEqual(old,p);
   for(let j=0;j<p.length;j++){
    const delta=1e-5;
    const minus=p.slice(),plus=p.slice();
    minus[j]-=delta; plus[j]+=delta;
    const fd=(P.run(plus,e,{scale}).loss-P.run(minus,e,{scale}).loss)/(2*delta);
    if(abs(fd)>1e-7)active.add(j);
    const relative=abs(g[j]-fd)/max(.01,abs(g[j]),abs(fd));
    assert(relative<tolerance,mode+' parameter '+j+' · BPTT '+g[j]+' vs finite difference '+fd);
    worst=max(worst,relative); checked++;
   }
  }
  assert.equal(active.size,p.length,'untested or inactive derivatives for '+mode);
 }
 console.log({checked,worstScaledDiscrepancy:worst});
});

test('checkpoint replay, parameter ownership and test-set replay',()=>{
 const n=4,r=P.train(task,seed,n);
 const checkpoints=r.history;
 assert.equal(checkpoints[0].step,0);
 assert.equal(checkpoints.at(-1).step,n);
 assert.deepEqual(checkpoints[0].params,init);
 assert.notDeepEqual(checkpoints.at(-1).params,init);
 for(let j=0;j<checkpoints.length;j++){
  const point=checkpoints[j];
  assert(point.params.every(Number.isFinite));
  if(j){
   assert(point.step>checkpoints[j-1].step);
   assert.notEqual(point.params,checkpoints[j-1].params);
  }
 }
 assert.deepEqual(checkpoints.map(c=>c.params),P.train(task,seed,n).history.map(c=>c.params));
 const saved=structuredClone(checkpoints);
 const params=checkpoints.at(-1).params;
 const control=params.slice();control[16]=control[17]=0;
 for(const [w,score] of [[init,r.baseline],[params,r.final],[control,r.control]]){
  let loss=0,error=0,coverage=0,hit=0,mass=0;
  const trials=split.test;
  for(const ex of trials){
   const a=states(w,ex), rates=a.frames.at(-1).rings.at(-1).rate;
   const pred=phase(rates);
   const delta = pred===null?90:distance(pred,ex.target);
   error+=delta;coverage+=Number(pred!==null);
   hit+=Number(pred!==null&&delta<=15);
   let x=0,y=0;
   for(let j=0;j<180;j++){
    x+=rates[j]*cos((2*j-180)*rad);
    y+=rates[j]*sin((2*j-180)*rad);
    mass+=rates[j];
   }
   loss+=.5*((x/1200-cos(ex.target*rad))**2+(y/1200-sin(ex.target*rad))**2);
  }
  for(const [key,sum] of Object.entries({loss,error,coverage,hit,mass}))
   close(score[key],sum/trials.length,2e-5,'replayed '+key);
 }
 assert.deepEqual(saved,checkpoints);
});

test('changing held-out targets leaves the full update path unchanged',()=>{
 const n=3;
 for(const mode of [task,independent]){
  const path=data=>P.train(mode,seed,n,data).history.map(h=>h.params);
  const flipped=rows=>rows.map(e=>({...e,target:wrap(e.target+77)}));
  const data=P.dataset(mode,seed),before=structuredClone(data);
  const baseline=path(data);
  const held=path({...data,test:flipped(data.test),validation:flipped(data.validation)});
  assert.deepEqual(held,baseline);
  const altered=path({...data,train:flipped(data.train)});
  assert.notDeepEqual(altered,baseline,'optimizer ignored training labels');
  assert.deepEqual(before,data);
 }
});

test('symmetric ring versus public engine at 0.01 tau with F = 0 and 0.25',()=>{
 const example=P.dataset('turn',seed).test[0], gain=1.2;
 for(const noise of [0,.25]){
  const ref=B.simulate({count:1,sensor:false,prior:false,noise,seed,recurrent:gain,
   events:[{kind:'kick',ring:0,angle:example.a,strength:5,start:0,duration:2}]});
  const actual=P.run([gain,0],example,{dt:.01,trace:true,noise,noiseSeed:seed});
  let worst=0;
  // Every original saved sample in the shared window from 0 through 8 tau.
  for(let i=0;i<=160;i++){
   const f=actual.frames[i*5], g=ref.frames[i];
   close(f.t,g.t,1e-10,'saved times');
   for(let j=0;j<180;j++)
    worst=max(worst,abs(f.rings[0].rate[j]-g.rings[0].rate[j]));
  }
  assert(worst<1e-5,'unexpected rate discrepancy '+worst);
 }
});

test('freezing local recurrence leaves only connections and rule projections plastic',()=>{
 for(const mode of P.tasks){
  const saved=P.start(mode,seed);
  const frozen=P.train(mode,seed,4,undefined,true);
  assert.equal(frozen.freeze,true);
  const count=mode==='turn'?2:10;
  for(const row of frozen.history)assert.deepEqual(row.params.slice(0,count),saved.slice(0,count));
  if(mode==='turn')assert.deepEqual(frozen.final,frozen.baseline);
  else {
   const last=frozen.history.at(-1).params;
   assert.notDeepEqual(last.slice(10,16),saved.slice(10,16));
   assert.notDeepEqual(last.slice(16,18),saved.slice(16,18));
   if(mode===independent){
    for(const row of frozen.history)assert.deepEqual(row.params.slice(20),saved.slice(20));
    assert.notDeepEqual(last.slice(18,20),saved.slice(18,20));
   }
  }
  const unfrozen=P.train(mode,seed,4);
  assert.equal(unfrozen.freeze,false);
  assert.notDeepEqual(unfrozen.history.at(-1).params.slice(0,count),saved.slice(0,count));
  if(mode===independent)assert.notDeepEqual(unfrozen.history.at(-1).params.slice(20),saved.slice(20));
 }
});

test('browser worker emits the same independent checkpoints and test scores as Node',()=>{
 const messages=[];
 const context=vm.createContext({
  self:{postMessage:message=>messages.push(structuredClone(message))},
  importScripts:(...names)=>names.forEach(file=>vm.runInContext(source(file),context,{filename:file}))
 });
 vm.runInContext(source('learn-worker.js'),context);
 context.self.onmessage({data:{task:independent,seed,updates:2,freeze:true}});
 assert.deepEqual(messages.map(m=>m.checkpoint?.step),[0,2,undefined]);
 const report=messages.at(-1).report;
 assert.deepEqual(report.history,messages.slice(0,2).map(m=>m.checkpoint));
 const node=P.train(independent,seed,2,undefined,true);
 for(const [i,h] of report.history.entries())
  h.params.forEach((x,j)=>close(x,node.history[i].params[j],tolerance,'worker parameter'));
 close(report.final.error,node.final.error,tolerance,'worker MAE');
 assert.deepEqual(report.data,node.data);
});

test('resultant scale changes the training path but leaves a fixed trajectory intact',()=>{
 const e=four.test[0],a=P.run(fitted,e,{scale:600,trace:true});
 const b=P.run(fitted,e,{scale:1800,trace:true});
 assert.deepEqual(a.frames,b.frames);
 assert.equal(a.error,b.error);
 assert.notEqual(a.loss,b.loss);
 const fit=scale=>P.train('steer',seed,3,undefined,false,{scale});
 const small=fit(600),large=fit(1800);
 assert.deepEqual(small.history[0].params,large.history[0].params);
 assert.notDeepEqual(small.history.at(-1).params,large.history.at(-1).params);
 for(const r of [small,large]){
  const replay=P.score(r.history.at(-1).params,r.data.test,{scale:r.scale});
  close(r.final.loss,replay.loss,tolerance,'scaled test loss');
 }
});

test('reference fits, drift and 24-seed scale summaries agree with the recorded trials',()=>{
 const {rows,referenceMeans,referenceSeeds,sweep}=require('../protocols/training-study.json');
 const mean=xs=>xs.reduce((a,b)=>a+b,0)/xs.length;
 assert.deepEqual(referenceSeeds,[713,1301,2101,3101,4101,5101]);
 assert.equal(rows.length,42);
 assert.equal(referenceMeans.length,7);
 for(const summary of referenceMeans){
  const group=rows.filter(r=>r.task===summary.task&&r.freeze===summary.freeze);
  assert.deepEqual(group.map(r=>r.seed),referenceSeeds);
  for(const [k,x] of Object.entries(summary.testMAE))
   close(x,mean(group.map(r=>r[k].error)),tolerance,summary.task+' '+k);
  for(const key of ['drift','cleanMAE','noisyMAE','cellMAE'])if(summary[key])
   for(const [k,x] of Object.entries(summary[key]))close(x,mean(group.map(r=>r[key][k])),tolerance,key+' '+k);
  if(summary.freeze)continue;
  const example=examples.find(r=>r.task===summary.task),w=example.history.at(-1).params;
  const recorded=group[0];
  close(example.final.error,recorded.final.error,tolerance,'seed 713 test MAE');
  if(!recorded.drift)continue;
  const e=example.data.test[0],memories=states(w,e).frames[40].rings;
  close(wrap(phase(memories[0].rate)-e.a),recorded.drift.A,tolerance,'A drift');
  close(wrap(phase(memories[1].rate)-e.b),recorded.drift.B,tolerance,'B drift');
  if(summary.task===independent){
   for(const r of group){
    close(mean(Object.values(r.cleanMAE)),r.final.error,tolerance,'time mean');
    close(mean(Object.values(r.cellMAE)),r.final.error,tolerance,'condition mean');
    assert(r.noSign.error>=45-tolerance);
   }
  }
 }
 assert.deepEqual(sweep.seeds,Array.from({length:24},(_,i)=>i+1));
 assert.deepEqual(sweep.scales,[600,1200,1800]);
 assert.equal(sweep.failureAboveDegrees,15);
 assert.equal(sweep.results.length,15);
 const html=source('learn.html');
 const docs=fs.readFileSync(path.join(__dirname,'../LEARNING.md'),'utf8');
 for(const task of P.tasks){
  const trained=sweep.results.filter(r=>r.task===task&&!r.freeze);
  assert.deepEqual(trained.map(r=>r.scale),sweep.scales);
  for(const {median,failures,failureRate} of trained){
   const angle=median.toFixed(2)+'°',rate=+(100*failureRate).toFixed(1)+'%';
   assert(html.includes(angle+' <small>'+rate+'</small>'),'stale browser result for '+task);
   assert(docs.includes(angle+' · '+failures+'/24 ('+rate+')'),'stale learning guide for '+task);
  }
 }
 for(const r of sweep.results){
  assert.equal(r.errors.length,24);
  const sorted=r.errors.slice().sort((a,b)=>a-b);
  close((sorted[11]+sorted[12])/2,r.median,tolerance,'median');
  close(mean(sorted),r.mean,tolerance,'mean');
  close(sorted.at(-1),r.max,tolerance,'maximum');
  assert.deepEqual(r.failedSeeds,sweep.seeds.filter((_,i)=>r.errors[i]>15));
  assert.equal(r.failures,r.failedSeeds.length);
  close(r.failures/24,r.failureRate,tolerance,'failure rate');
 }
});
