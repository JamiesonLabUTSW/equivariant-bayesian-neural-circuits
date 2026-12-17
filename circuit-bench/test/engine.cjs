'use strict';
const assert=require('node:assert/strict'),B=require('../dist/engine.js'),v1=require('./reference.cjs');
const {simulate,stats,compare,config,N}=B;
const run=(title,fn)=>{fn();console.log('PASS',title)};
const fail=c=>assert.throws(()=>config(c));
run('topology, delays and protocol bounds',()=>{
 for(let count=1;count<=16;count++)for(const wiring of B.choices.wiring){
  const routes=B.edges({count,wiring});
  config({count,wiring:'custom',connections:routes});
  for(let j=0;j<count;j++){
   const input=routes.filter(e=>e[1]===j);
   if(input.length)assert(Math.abs(input.reduce((a,e)=>a+e[2],0)-B.defaults.link)<1e-12);
  }
 }
 for(const connections of [[[0,0,1,.4]],[[0,1,1,.2],[0,1,0,.3]],[[0,3,1,.2]],
  [[0,1,1,.001]],[[0,1,1,.015]],[[0,1,3,.2]],[[0,1,NaN,.1]],[[0,1,1]],[[.5,1,1,.2]]])
  fail({wiring:'custom',connections});
 fail({count:17});
 const e={kind:'kick',ring:0,start:0,duration:1};
 for(const edit of [{ring:3},{ring:-2},{start:-.1},{duration:0},{start:15.1},{start:.001},
    {kind:'oops'},{strength:25},{angle:181},{kind:'noise',strength:-.1},{kind:'gain',strength:3}])
  fail({events:[{...e,...edit}]});
 fail({events:Array(13).fill(e)});
});
run('folded transform versus every basis vector, including endpoints',()=>{
 const src=new Float64Array(N),strict=new Float64Array(N),fast=new Float64Array(N);
 for(let j=0;j<N;j++){
  src.fill(0);src[j]=1;B.blur(src,strict);B.foldedBlur(src,fast);
  for(let k=0;k<N;k++)assert(Math.abs(strict[k]-fast[k])<1e-14);
 }
});
run('default worlds, every stored rate and output summary versus frozen v1',()=>{
 let maxRate=0,maxRMS=0,maxAngle=0;
 for(const world of B.choices.world){
  const opts={world,count:3,seed:428};
  const reference=v1.simulate(opts),strict=simulate(opts,{strict:true}),fast=simulate(opts);
  assert.equal(compare(reference,strict).max,0);
  assert.deepEqual(stats(reference,2),stats(strict,2));
  const delta=compare(reference,fast);
  maxRMS=Math.max(maxRMS,delta.rms);maxRate=Math.max(maxRate,delta.max);
  maxAngle=Math.max(maxAngle,Math.abs(stats(reference,2).meanAbsoluteError-stats(fast,2).meanAbsoluteError));
 }
 console.log({maxRate,maxRMS,maxAngle});
 assert(maxRMS<.00001&&maxRate<.001&&maxAngle<.001);
});
run('feedback sensitivity sentinel and strict v1 replay',()=>{
 const c={world:'pursuit',count:4,seed:14,wiring:'loop'};
 const ref=v1.simulate(c),fast=simulate(c);
 assert.equal(compare(ref,simulate(c,{strict:true})).max,0);
 const shift=Math.abs(stats(fast,3).meanAbsoluteError-stats(ref,3).meanAbsoluteError);
 const diff=compare(ref,fast);console.log({feedback:diff,shift});
 assert(diff.rms<.01&&shift<.1);
});
run('summary-only result, per-result ownership, cache eviction and comparison',()=>{
 const c={wiring:'mesh',count:6};
 const a=simulate(c),b=simulate(c,{summary:true});
 assert.equal(b.frames[42].rings[2].rate,undefined);
 for(let j=0;j<c.count;j++)assert.deepEqual(stats(a,j),stats(b,j));
 assert.throws(()=>compare(a,b));
 const buffers=new Set(a.frames.flatMap(f=>f.rings.map(r=>r.rate.buffer)));
 assert.equal(buffers.size,B.L*c.count);
 B.clearCache();assert.equal(compare(a,simulate(c)).max,0);
 assert(compare(a,simulate({...c,seed:555})).rms>0);
});
run('custom signed edges, mixed delays and fan-in cancellation',()=>{
 const c={wiring:'custom',count:4,noise:0,connections:[[0,1,1,.2],[0,2,1,.2],[1,3,1,.5],[2,3,-1,.5]]};
 const balanced=simulate(c);
 assert(balanced.frames.every(f=>f.rings[3].mass===0));
 const chain=simulate({...c,connections:c.connections.slice(0,3)});
 assert(chain.frames.every(f=>f.t>.7||f.rings[3].mass===0));
 assert(chain.frames.at(-1).rings[3].mass>0);
 assert.equal(compare(chain,simulate({...c,connections:c.connections.slice(0,3),link:0})).max,0);
 const mixed=simulate({...c,connections:[...c.connections.slice(0,3),[2,3,-1,.2]]});
 assert(compare(mixed,balanced).max>0);
});
run('disturbance windows and matched-noise interventions',()=>{
 const event=(kind,ring=0,strength=1,start=0,duration=16)=>({kind,ring,strength,start,duration,angle:60});
 const one={count:1},ref=simulate(one);
 const paired=(e,other={})=>assert.equal(compare(simulate({...one,events:[e]}),simulate({...one,...other})).max,0);
 paired(event('noise',0,0),{noise:0});paired(event('noise',0,2),{noise:1});
 paired(event('gain',0,0),{recurrent:0});paired(event('blackout'),{sensor:false});
 paired(event('kick',0,0,4,2));paired(event('gain',0,1,4,2));
 const clamp=simulate({...one,events:[event('silence',0,1,2,1)]});
 assert(clamp.frames.every((f,i)=>f.t<2?f.rings[0].mass===ref.frames[i].rings[0].mass:
  f.t<=3?f.rings[0].mass===0:f.rings[0].mass>0));
 const cut=simulate({events:[event('cut',1)]});
 assert(cut.frames.every(f=>f.rings[1].mass===0&&f.rings[2].mass===0));
 const kick=simulate({sensor:false,prior:false,events:[event('kick',1,8,2,1)]});
 assert(kick.frames.at(-1).rings[0].mass===0&&kick.frames.at(-1).rings[2].mass>0);
 const global=simulate({events:[event('silence',-1,1,4,2)]});
 assert(global.frames[100].rings.every(r=>r.mass===0));
});
