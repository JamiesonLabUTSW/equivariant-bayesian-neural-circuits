importScripts('engine.js','plastic.js');
self.onmessage=({data})=>{
 try{
  const it=Plastic.session(data.task,data.seed,data.updates,undefined,data.freeze);
  for(;;){
   const next=it.next();
   if(next.done){self.postMessage({report:next.value});break}
   self.postMessage({checkpoint:next.value})
  }
 }catch(e){self.postMessage({error:e.message})}
};
