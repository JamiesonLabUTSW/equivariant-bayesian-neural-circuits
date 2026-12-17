/* A message returns either one transferable tray of rates or two compact scores. */
if (!self.Bench) importScripts('engine.js','metrics.js','responses.js');
self.onmessage=({data})=>{
 try {
  const now=performance.now(),transfers=new Set();
  let result;
  if(data.type==='pair'){
   result=Responses.scorePair(data.a,data.b,data.strict,data.continuum);
  }else{
   result=Bench.simulate(data.a,{strict:data.strict,continuum:data.continuum});
   for (const f of result.frames) for(const r of f.rings)transfers.add(r.rate.buffer);
  }
  self.postMessage({result,ms:performance.now()-now},[...transfers]);
 }catch(e){self.postMessage({error:e.message})}
};
