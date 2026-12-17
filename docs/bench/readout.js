/* Delayed location and action selection. Test labels enter only the evaluator. */
(function(root){
'use strict';
const node=typeof module==='object'&&module.exports;
const B=node?require('./engine.js'):root.Bench;
const plan=node?require('./jobs.js'):repeatSeeds;
const rad=Math.PI/180,readAt=12,readIndex=Math.round(readAt/B.h),uniformStrength=8;
const baseSeed=1729053;
const fixed=Object.freeze({world:'hold',wiring:'chain',count:1,split:.95,prior:false,sensor:true,drive:0,recurrent:1.28});
const gate=angle=>angle==null?null:Math.sin(2*angle*rad)>0?'A':'B';
const difference=(a,b)=>Math.abs(B.wrap(a-b));
function examples(seed=baseSeed){
 if(!Number.isInteger(seed)||seed<1||seed>2147483646)throw Error('Use an integer seed between 1 and 2147483646.');
 const ids=plan(seed,1,48,B.N*Math.round(B.T/B.dt));
 function create(grid,offset){
  const rows=[];
  // Rotate the grid across blocks so seed order does not encode the target.
  for(let b=0;b<3;b++)for(let i=0;i<8;i++){
   const j=(i*5+b*3)%8;
   rows.push({seed:ids[offset+rows.length],angle:grid[j]});
  }
  return rows;
 }
 return {train:create([22.5,67.5,112.5,157.5,-157.5,-112.5,-67.5,-22.5],0),
  test:create([60,120,150,-150,-120,-60,-30,30],24)};
}
function config(example,noise,cut){
 return B.config({...fixed,seed:example.seed,angle:example.angle,noise,
  events:cut?[{kind:'gain',ring:0,start:6,duration:10,strength:0}]:[]});
}
function uniformConfig(example,noise){
 return B.config({...fixed,seed:example.seed,angle:example.angle,noise,
  events:[{kind:'gain',ring:0,start:6,duration:10,strength:0},
   {kind:'uniform',ring:0,start:6,duration:10,strength:uniformStrength}]});
}
const sim=(example,noise,cut)=>B.simulate(config(example,noise,cut));
const simUniform=(example,noise)=>B.simulate(uniformConfig(example,noise));
const snapshot=run=>run.frames[readIndex].rings[0];
function dot(a,b){
 let tot=0;
 for(let i=0;i<a.length;i++)tot+=a[i]*b[i];
 return tot;
}
// Dual ridge, no intercept. Cholesky factorization of K + lambda I.
// The three targets use the same training examples but disjoint weights.
function fit(rows){
 const n=rows.length;
 if(!n||n>128||rows.some(r=>r.rates?.length!==B.N||!Number.isFinite(r.angle)))throw Error('Bad training rows.');
 const L=Array.from({length:n},()=>new Float64Array(n));
 const trace=rows.reduce((v,e)=>v+dot(e.rates,e.rates),0);
 const lambda=Math.max(1e-12,.01*trace/n);
 for(let i=0;i<n;i++)for(let j=0;j<=i;j++){
  let v=dot(rows[i].rates,rows[j].rates)+(i===j?lambda:0);
  for(let k=0;k<j;k++)v-=L[i][k]*L[j][k];
  L[i][j]=i===j?Math.sqrt(v):v/L[j][j];
 }
 const outputs=[a=>Math.cos(rad*a),a=>Math.sin(rad*a),a=>gate(a)==='A'?1:-1];
 return outputs.map(fn=>{
  const z=new Float64Array(n);
  for(let i=0;i<n;i++){
   let v=fn(rows[i].angle);
   for(let j=0;j<i;j++)v-=L[i][j]*z[j];
   z[i]=v/L[i][i];
  }
  const w=new Float64Array(B.N);
  for(let i=n-1;i>=0;i--){
   let v=z[i];
   for(let j=i+1;j<n;j++)v-=L[j][i]*z[j];
   z[i]=v/L[i][i];
   for(let k=0;k<B.N;k++)w[k]+=z[i]*rows[i].rates[k];
  }
  return Array.from(w);
 });
}
// SO(2)-equivariant Fourier-irrep ridge (k=0..4 with Sobolev smoothness penalty).
// Pools rotational symmetry across all 180 neurons instead of memorizing sparse spikes.
function fitEquivariant(rows,maxK=4){
 const n=rows.length,d=1+2*maxK;
 if(!n||n>128||rows.some(r=>r.rates?.length!==B.N||!Number.isFinite(r.angle)))throw Error('Bad training rows.');
 const basis=[Float64Array.from({length:B.N},()=>1/Math.sqrt(B.N))];
 const pen=[1];
 for(let k=1;k<=maxK;k++){
  const scale=Math.sqrt(2/B.N);
  basis.push(Float64Array.from(B.X,x=>Math.cos(k*rad*x)*scale));
  basis.push(Float64Array.from(B.X,x=>Math.sin(k*rad*x)*scale));
  const p=1+.5*k**4;pen.push(p,p);
 }
 const Z=rows.map(r=>Float64Array.from(basis,b=>dot(b,r.rates)));
 const trace=Z.reduce((v,z)=>v+dot(z,z),0);
 const lam=Math.max(1e-12,.05*trace/n);
 const A=Array.from({length:d},()=>new Float64Array(d));
 for(let i=0;i<d;i++)for(let j=0;j<=i;j++){
  let v=i===j?lam*pen[i]:0;
  for(let m=0;m<n;m++)v+=Z[m][i]*Z[m][j];
  for(let k=0;k<j;k++)v-=A[i][k]*A[j][k];
  A[i][j]=i===j?Math.sqrt(v):v/A[j][j];
 }
 const outputs=[a=>Math.cos(rad*a),a=>Math.sin(rad*a),a=>gate(a)==='A'?1:-1];
 return outputs.map(fn=>{
  const rhs=new Float64Array(d);
  for(let m=0;m<n;m++){const y=fn(rows[m].angle);for(let i=0;i<d;i++)rhs[i]+=Z[m][i]*y}
  const z=new Float64Array(d);
  for(let i=0;i<d;i++){let v=rhs[i];for(let j=0;j<i;j++)v-=A[i][j]*z[j];z[i]=v/A[i][i]}
  for(let i=d-1;i>=0;i--){let v=z[i];for(let j=i+1;j<d;j++)v-=A[j][i]*z[j];z[i]=v/A[i][i]}
  const w=new Float64Array(B.N);
  for(let i=0;i<d;i++){const c=z[i],b=basis[i];for(let j=0;j<B.N;j++)w[j]+=c*b[j]}
  return Array.from(w);
 });
}
function harmonicAlignment(samples,k){
 let sum=0,count=0;
 for(const {angle,rates} of samples){
  let c=0,s=0;
  for(let i=0;i<B.N;i++){c+=rates[i]*Math.cos(k*rad*B.X[i]);s+=rates[i]*Math.sin(k*rad*B.X[i])}
  if(Math.hypot(c,s)>1e-10){sum+=Math.cos(Math.atan2(s,c)-k*rad*angle);count++}
 }
 return count?sum/samples.length:0;
}
function weightIrreps(weights){
 const spec=w=>{const s=B.irrepSpectrum(w,4);return {k1:s.harmonics[1].powerFrac,k2:s.harmonics[2].powerFrac}};
 const c=spec(weights[0]),s=spec(weights[1]),g=spec(weights[2]);
 return {direction:{k1:(c.k1+s.k1)/2,k2:(c.k2+s.k2)/2},gate:{k1:g.k1,k2:g.k2}};
}
function predict(weights,rates){
 if(!rates||rates.length!==B.N)throw Error('Input must contain 180 rates.');
 const x=dot(weights[0],rates),y=dot(weights[1],rates),v=dot(weights[2],rates);
 return {angle:Math.hypot(x,y)>1e-10?Math.atan2(y,x)/rad:null,gate:Math.abs(v)>1e-10?(v>0?'A':'B'):null};
}
function evaluate(p,angle){
 return {...p,error:p.angle==null?90:difference(p.angle,angle),correct:p.gate==null?.5:Number(p.gate===gate(angle))};
}
const mean=(rows,f)=>rows.reduce((t,r)=>t+f(r),0)/rows.length;
function summarize(rows){
 const metrics={};
 for(const name of ['intact','cut','refit','equivariant','uniform','uniformPhase','phase','offPhase','blank']){
  if(!rows[0]?.[name])continue;
  metrics[name]={error:mean(rows,r=>r[name].error),accuracy:mean(rows,r=>r[name].correct),
   angleCoverage:mean(rows,r=>Number(r[name].angle!==null)),gateCoverage:mean(rows,r=>Number(r[name].gate!==null))};
 }
 return metrics;
}
function* study(seed=baseSeed,noise=.5){
 const {train,test}=examples(seed),on=[],off=[];
 if(![0,.25,.5,1].includes(noise))throw Error('Unsupported noise setting.');
 for(const e of train){
  for(const cut of [false,true]){
   const {rate}=snapshot(sim(e,noise,cut));
   (cut?off:on).push({angle:e.angle,rates:rate});
  }
  yield {stage:'train',done:on.length,total:train.length};
 }
 const weights=fit(on),refit=fit(off),equivariantWeights=fitEquivariant(off),rows=[];
 const testOn=[],testOff=[],testUni=[];
 // No refitting or model selection is permitted after this point.
 for(const e of test){
  const a=snapshot(sim(e,noise,false)),b=snapshot(sim(e,noise,true)),u=snapshot(simUniform(e,noise));
  testOn.push({angle:e.angle,rates:a.rate});
  testOff.push({angle:e.angle,rates:b.rate});
  testUni.push({angle:e.angle,rates:u.rate});
  const score=p=>evaluate(p,e.angle);
  const vector=q=>score({angle:q.phase,gate:gate(q.phase)});
  rows.push({...e,targetGate:gate(e.angle),mass:a.mass,offMass:b.mass,uniformMass:u.mass,
   intact:score(predict(weights,a.rate)),cut:score(predict(weights,b.rate)),refit:score(predict(refit,b.rate)),
   equivariant:score(predict(equivariantWeights,b.rate)),uniform:score(predict(weights,u.rate)),
   uniformPhase:vector(u),phase:vector(a),offPhase:vector(b),blank:score({angle:0,gate:'A'})});
  yield {stage:'test',done:rows.length,total:test.length};
 }
 const irreps={
  weights:weightIrreps(weights),
  alignment:{
   intact:{k1:harmonicAlignment(testOn,1),k2:harmonicAlignment(testOn,2)},
   cut:{k1:harmonicAlignment(testOff,1),k2:harmonicAlignment(testOff,2)},
   uniform:{k1:harmonicAlignment(testUni,1),k2:harmonicAlignment(testUni,2)}
  }
 };
 return {protocol:'cue-recall-v2',seed,noise,fixed,readAt,uniformStrength,train,weights,refit,equivariantWeights,rows,
  scores:summarize(rows),irreps,meanMass:mean(rows,r=>r.mass),meanOffMass:mean(rows,r=>r.offMass),
  meanUniformMass:mean(rows,r=>r.uniformMass)};
}
function run(seed,noise){
 const g=study(seed,noise);
 for(;;){const x=g.next();if(x.done)return x.value}
}
const api={examples,config,uniformConfig,sim,simUniform,fit,fitEquivariant,predict,gate,study,run,baseSeed,readAt,readIndex,uniformStrength,evaluate};
if(node)module.exports=api;else root.Readout=api;
})(globalThis);
