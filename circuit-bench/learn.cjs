/* Node 20+. No external dependencies. Redirect --audit to protocols/training-study.json. */
'use strict';
const assert=require('node:assert/strict');
const {Worker,isMainThread,parentPort,workerData}=require('node:worker_threads');
const {availableParallelism}=require('node:os');
const P=require('./dist/plastic.js'),{wrap}=require('./dist/engine.js');
const referenceSeeds=[713,1301,2101,3101,4101,5101];
const sweepSeeds=Array.from({length:24},(_,i)=>i+1);
const scales=[600,1200,1800],updates=48,threshold=15;
const metric=({trials,...rest})=>rest;
const mean=xs=>xs.reduce((a,b)=>a+b,0)/xs.length;
const means=rows=>Object.fromEntries(Object.keys(rows[0]).map(k=>[k,mean(rows.map(r=>r[k]))]));

// Evaluate the memory at the last state untouched by the instruction.
// Count each pair once, independent of how many readouts were requested.
function drift(w,rows){
 const pairs=new Map(rows.map(e=>[[e.a,e.b].join('/'),e]));
 const a=[],b=[];
 for(const e of pairs.values()){
  const {rings}=P.run(w,e,{readout:4,trace:true}).frames.at(-1);
  assert(rings[0].phase!==null&&rings[1].phase!==null,'Undefined memory at 4 tau');
  a.push(wrap(rings[0].phase-e.a));b.push(wrap(rings[1].phase-e.b));
 }
 return {A:mean(a),B:mean(b),absA:mean(a.map(Math.abs)),absB:mean(b.map(Math.abs))};
}

function referenceRow({task,seed,freeze},extended=true){
 const fit=P.train(task,seed,updates,undefined,freeze);
 const w=fit.history.at(-1).params,initial=fit.history[0].params,test=fit.data.test;
 const replay=mode=>P.score(P.intervene(w,mode,initial),test);
 const row={task,seed,updates,freeze,baseline:metric(fit.baseline),final:metric(fit.final),
  control:metric(fit.control),resetLocal:metric(replay('reset')),noDrift:metric(replay('skew')),
  fine:metric(P.score(w,test,{dt:.01}))};
 if(!extended||!task.startsWith('steer'))return row;
 row.drift=drift(w,test);
 const independent=task==='steer_indep';
 if(independent){
  row.noSign=metric(replay('sign'));
  row.noCue=metric(replay('cue'));
 }
 // Match sensory pairs and random streams even across the two steering tasks.
 const grid=P.dataset('steer_indep',seed).test.filter(e=>independent||e.rule===e.turn);
 const noisy=P.score(w,grid,{noise:.25});
 const clean=independent?fit.final:P.score(w,grid);
 row.cleanMAE={};row.noisyMAE={};row.cellMAE={};
 for(const t of P.testTimes){
  const atTime=r=>P.metrics(r.trials.filter((_,i)=>grid[i].readout===t)).error;
  row.cleanMAE[t]=atTime(clean);row.noisyMAE[t]=atTime(noisy);
 }
 for(const rule of [1,-1])for(const turn of [1,-1]){
  if(!independent&&rule!==turn)continue;
  const name=(rule===1?'A':'B')+(turn===1?'+':'-');
  row.cellMAE[name]=P.metrics(clean.trials.filter((_,i)=>grid[i].rule===rule&&grid[i].turn===turn)).error;
 }
 return row;
}

function arms(tasks){
 return tasks.flatMap(task=>(task==='turn'?[false]:[false,true]).map(freeze=>({task,freeze})));
}
function referenceJobs(tasks){
 return referenceSeeds.flatMap(seed=>arms(tasks).map(arm=>({...arm,seed})));
}
const original=referenceJobs(P.tasks.slice(0,3));
function summarizeReference(rows,arm){
 const group=rows.filter(r=>r.task===arm.task&&r.freeze===arm.freeze);
 const errorKeys=['baseline','final','control','resetLocal','noDrift','fine','noSign','noCue'];
 const testMAE=Object.fromEntries(errorKeys.filter(k=>group[0][k]).map(k=>[k,mean(group.map(r=>r[k].error))]));
 const out={...arm,testMAE};
 for(const k of ['drift','cleanMAE','noisyMAE','cellMAE'])if(group[0][k])out[k]=means(group.map(r=>r[k]));
 return out;
}
function sweepFit({task,seed,freeze,scale}){
 const fit=P.train(task,seed,updates,undefined,freeze,{scale});
 assert(Number.isFinite(fit.final.error));
 return fit.final.error;
}
function summarizeSweep(arm,errors){
 const sorted=errors.slice().sort((a,b)=>a-b),mid=sorted.length/2;
 const failedSeeds=sweepSeeds.filter((_,i)=>errors[i]>threshold);
 return {...arm,median:(sorted[mid-1]+sorted[mid])/2,mean:mean(sorted),max:sorted.at(-1),
  failures:failedSeeds.length,failureRate:failedSeeds.length/errors.length,failedSeeds,errors};
}

// A fixed pool keeps model state local and result order independent of scheduling.
async function parallel(jobs){
 const results=new Array(jobs.length);
 let next=0;
 await Promise.all(Array.from({length:Math.min(5,availableParallelism())},()=>new Promise((resolve,reject)=>{
  const worker=new Worker(__filename,{workerData:'audit'});
  function dispatch(){
   if(next===jobs.length){worker.postMessage(null);return}
   const index=next++;
   worker.postMessage({index,job:jobs[index]});
  }
  worker.on('error',reject);
  worker.on('exit',code=>code?reject(Error('Worker exit '+code)):resolve());
  worker.on('message',({index,result})=>{results[index]=result;dispatch()});
  dispatch();
 })));
 return results;
}
async function audit(){
 const refs=[...original,...referenceJobs(['steer_indep'])];
 const conditions=scales.flatMap(scale=>arms(P.tasks)
  .filter(({freeze})=>!freeze||scale===1200).map(arm=>({...arm,scale})));
 const jobs=conditions.flatMap(arm=>sweepSeeds.map(seed=>({...arm,seed})));
 const results=await parallel([...refs,...jobs]),rows=results.slice(0,refs.length);
 const sweep=conditions.map((arm,i)=>{
  const start=refs.length+i*sweepSeeds.length;
  return summarizeSweep(arm,results.slice(start,start+sweepSeeds.length));
 });
 return {version:2,updates,referenceSeeds,scale:1200,instructionTime:4,
  independent:{fitTimes:P.fitTimes,testTimes:P.testTimes,noise:.25},
  referenceMeans:arms(P.tasks).map(arm=>summarizeReference(rows,arm)),
  sweep:{seeds:sweepSeeds,scales,failureAboveDegrees:threshold,results:sweep},rows};
}

function check(actual,expected,path='reference'){
 if(typeof actual==='number')assert(Math.abs(actual-expected)<=1e-6,path+' differs: '+actual+' vs '+expected);
 else if(actual&&typeof actual==='object'){
  assert.deepEqual(Object.keys(actual),Object.keys(expected),path);
  for(const key of Object.keys(actual))check(actual[key],expected[key],path+'.'+key);
 }else assert.equal(actual,expected,path);
}
async function main(args){
 const [task='steer',seed='713',count='48']=args.filter(a=>!['--freeze','--noise'].includes(a));
 const print=data=>console.log(JSON.stringify(data,null,2));
 if(task==='--audit')return print(await audit());
 if(task==='--study')return print(original.map(job=>referenceRow(job,false)));
 if(task==='--reference'||task==='--check'){
  const data=P.tasks.map(t=>P.train(t,713,updates));
  if(task==='--reference')return console.log('globalThis.learnedExamples='+JSON.stringify(data)+';');
  require('./dist/learned-examples.js');
  check(data,globalThis.learnedExamples);
  return console.log('PASS all four reference fits, trajectories, controls and splits');
 }
 const fit=P.train(task,Number(seed),Number(count),undefined,args.includes('--freeze'));
 if(args.includes('--noise')){
  if(task!=='steer_indep')throw Error('--noise requires steer_indep');
  fit.noisy={noise:.25,...P.score(fit.history.at(-1).params,fit.data.test,{noise:.25})};
 }
 print(fit);
}
if(!isMainThread&&workerData==='audit'){
 parentPort.on('message',message=>{
  if(!message){parentPort.close();return}
  const {index,job}=message;
  parentPort.postMessage({index,result:job.scale?sweepFit(job):referenceRow(job)});
 });
}else if(require.main===module)main(process.argv.slice(2)).catch(error=>{console.error(error);process.exitCode=1});
