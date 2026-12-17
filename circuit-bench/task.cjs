/* Replay the public demonstration or generate a fresh matched batch. */
'use strict';
const R=require('./dist/readout.js');
const seed=Number(process.argv[2]??R.baseSeed), noise=Number(process.argv[3]??.5);
const report=R.run(seed,noise);
if(process.argv.includes('--check')){
 const assert=require('node:assert/strict');
 const ref=require('./protocols/readout.json');
 assert.equal(seed,ref.seed);assert.equal(noise,ref.noise);
 for(const arm of Object.keys(report.scores))for(const key of Object.keys(report.scores[arm])){
  assert(Math.abs(report.scores[arm][key]-ref.scores[arm][key])<1e-6,arm+' '+key);
 }
 console.log('PASS public task replay, all summary metrics');
}else console.log(JSON.stringify(report,null,2));
