#!/usr/bin/env node
'use strict';
// Run on an idle machine. Single-threaded CPU kernel timings only, never UI FPS.
const os=require('node:os'),{performance}=require('node:perf_hooks');
const B=require('./dist/engine.js'),old=require('./test/reference.cjs');
const runs=Number(process.argv[2]||9);
if(!Number.isInteger(runs)||runs<3||runs>101)throw Error('Choose 3–101 repetitions.');
const med=values=>{const x=[...values].sort((a,b)=>a-b);return (x[Math.floor((x.length-1)/2)]+x[Math.floor(x.length/2)])/2};
const round=x=>+x.toFixed(2);
const rows=[];
let checksum=0;
function group(title,c,methods){
 const times=methods.map(()=>[]);
 B.clearCache();
 // Warm the JIT once per method. Each measured replicate uses one seed.
 for(const [,f] of methods)f({...c,seed:428});
 for(let i=0;i<runs;i++){
  // Rotate method order so that scheduling drift affects each configuration.
  for(let pos=0;pos<methods.length;pos++){
   const j=(i+pos)%methods.length,[,f,replay]=methods[j],options={...c,seed:1000+i};
   // Prime the random stream for the matched intervention. Never cache poses
   // or results. A different recurrence ensures a different state trajectory.
   if(replay)B.simulate({...options,recurrent:1.05},{summary:true});
   else B.clearCache();
   const t=performance.now(),run=f(options);
   times[j].push(performance.now()-t);
   checksum+=run.frames.at(-1).rings[0].mass;
  }
 }
 for(const [i,[name]] of methods.entries()){
  const median=med(times[i]),mad=med(times[i].map(x=>Math.abs(x-median)));
  rows.push({workload:title,method:name,median_ms:round(median),mad_ms:round(mad),
   trials_per_s:round(1000/median),vs_v1:methods[0][0]==='v1'?round(med(times[0])/median):null});
 }
}
const fresh=['fresh seed',c=>B.simulate(c)],repeated=['reuse seed',c=>B.simulate(c),true];
group('4-ring chain',{count:4},[
 ['v1',c=>old.simulate(c)],['strict fresh',c=>B.simulate(c,{strict:true})],fresh,repeated
]);
group('16-ring mesh',{count:16,wiring:'mesh'},[
 fresh,repeated,['summary reuse',c=>B.simulate(c,{summary:true}),true]
]);
if(!Number.isFinite(checksum))throw Error('Invalid simulation output');
console.log(JSON.stringify({runtime:process.version,arch:process.arch,platform:os.platform(),processor:os.cpus()[0]?.model,
 repeats:runs,steps:Math.round(B.T/B.dt),clock:'performance.now',rows},null,2));
