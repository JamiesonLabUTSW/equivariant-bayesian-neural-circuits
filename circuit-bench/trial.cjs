#!/usr/bin/env node
/* Local agent entry. JSON in, JSON out. No files modified. */
const B=require('./dist/engine.js'),fs=require('node:fs');
function trial(spec){
 const c=B.config(spec.baseline),change=spec.change||{};
 if('seed' in change||'count' in change)throw Error('Use the same count and seed in each pair.');
 const strict=spec.strict??true;
 if(typeof strict!=='boolean')throw Error('Expected boolean strict mode.');
 const seeds=spec.seeds||[c.seed];
 if(!Array.isArray(seeds)||seeds.length>128||!seeds.length||new Set(seeds).size!==seeds.length)throw Error('Supply 1 to 128 distinct seeds.');
 if(typeof spec.prediction!=='string'||!spec.prediction.trim())throw Error('Record a prediction before running.');
 const rows=seeds.map(seed=>{
  const a=B.simulate({...c,seed},{strict}),b=B.simulate({...c,...change,seed},{strict});
  return {seed,baseline:B.stats(a,c.count-1),treatment:B.stats(b,c.count-1),difference:B.compare(a,b)}
 });
 return {engine:2,strict,prediction:spec.prediction,baseline:c,change,seeds,rows};
}
if(require.main===module)console.log(JSON.stringify(trial(JSON.parse(fs.readFileSync(0,'utf8'))),null,2));
module.exports=trial;
