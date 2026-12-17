importScripts('engine.js','jobs.js','readout.js');
self.onmessage=({data})=>{
 try{
  const it=Readout.study(data.seed,data.noise);
  for(;;){
   const step=it.next();
   if(step.done){self.postMessage({report:step.value});return}
   self.postMessage({progress:step.value});
  }
 }catch(e){self.postMessage({error:e.message})}
};
