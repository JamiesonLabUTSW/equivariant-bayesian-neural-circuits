'use strict';
const assert=require('node:assert/strict'),B=require('./dist/engine.js');
const test=(title,fn)=>{fn();console.log('PASS',title)};
test('validate configuration, count and lesion',()=>{
 for(const args of [{count:0},{count:1,lesion:2},{seed:0},{drive:NaN},{world:'invalid'},{delay:0},{extra:true}])
  assert.throws(()=>B.config(args));
});
test('Fourier kernel agrees with direct convolution on three fixed profiles',()=>{
 for(const a of [B.X.map((_,i)=>i===12?1:0),B.X.map(x=>Math.exp(-x*x/1000)),B.X.map((_,i)=>i%11)]){
  const filtered=B.blur(a,new Float64Array(B.N));
  for(let i=0;i<B.N;i++){
   const direct=a.reduce((t,x,j)=>t+x*B.kernel[(i-j+B.N)%B.N],0);
   assert(Math.abs(direct-filtered[i])<.00001);
  }
 }
});
test('seed replay, independence and zero-noise limit',()=>{
 const a=B.simulate({});
 assert.equal(B.compare(a,B.simulate({})).max,0);
 assert(B.compare(a,B.simulate({seed:777})).rms>.01);
 assert.equal(B.compare(B.simulate({noise:0}),B.simulate({noise:0,seed:3})).max,0);
});
test('aligned pooled drive invariant, offset control breaks it',()=>{
 for(let count of [1,3]){
  const r=(split,world)=>B.simulate({split,count,world});
  assert.equal(B.compare(r(.5,'aligned'),r(.1,'aligned')).max,0);
  assert(B.compare(r(.5,'conflict'),r(.1,'conflict')).rms>.5);
 }
});
test('lesion, synaptic delay, no input, alternate path',()=>{
 const a=B.simulate({delay:1}),b=B.simulate({lesion:2}),c=B.simulate({wiring:'fan',lesion:2});
 assert(a.frames.every(f=>f.t<=1?f.rings[1].mass===0:true));
 assert(a.frames.at(-1).rings[1].mass>0);
 assert(b.frames.every(f=>f.rings[1].mass===0&&f.rings[2].mass===0));
 assert(c.frames.at(-1).rings[2].mass>0);
 const z=B.simulate({sensor:false,prior:false,wiring:'loop'});
 assert(z.frames.every(f=>f.rings.every(r=>r.mass===0&&r.phase===null)));
 assert.equal(B.stats(z).entropyNats,null);
});
test('closed loop changes future input only after activity',()=>{
 const off=B.simulate({world:'pursuit',motor:0}),on=B.simulate({world:'pursuit',motor:.65});
 assert(off.frames.every(f=>f.heading===0));assert.equal(off.frames[0].theta,on.frames[0].theta);
 assert(on.frames.some(f=>Math.abs(f.heading)>1));assert(on.frames.some((f,i)=>f.theta!==off.frames[i].theta));
});
test('all worlds and graphs, activity bounds, display sampling and summary',()=>{
 for(const [i,world] of B.choices.world.entries()){
  const a=B.simulate({world,wiring:B.choices.wiring[i%4],count:4,recurrent:2,drive:.9,link:2,noise:1});
  assert.equal(a.frames.length,321);assert.equal(a.frames.at(-1).t,16);
  for(const f of a.frames)for(const r of f.rings){
   assert(r.mass>=0&&r.mass<2000.00001);
   assert(r.order>=0&&r.order<=1.00000001);
   assert(r.entropy>=-1e-10&&r.entropy<=Math.log(B.N)+1e-8);
   assert(r.rate.every(v=>Number.isFinite(v)&&v>=0));
  }
  assert.equal(B.stats(a,2,60,160).samples,101);
 }
});
