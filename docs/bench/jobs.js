/* Avoid reusing xorshift draws in exploratory batches. Each ring consumes
   288000 draws. By linearity, a jump of 576 steps takes four table lookups.
   A collision between a short prefix and a jump position detects any two
   streams separated by 0..287999 steps, in either order. */
function repeatSeeds(origin,count,n,draws){
 const width=576;
 const next=z=>{z^=z<<13;z^=z>>>17;return (z^(z<<5))>>>0};
 const table=Uint32Array.from({length:1024},(_,k)=>{
  let z=(k&255)<<(8*(k>>>8));
  for(let i=0;i<width;i++)z=next(z);
  return z;
 });
 const jump=z=>(table[z&255]^table[256+((z>>>8)&255)]^table[512+((z>>>16)&255)]^table[768+(z>>>24)])>>>0;
 const shorts=new Set(),longs=new Set(),seeds=[];
 function add(seed,initial){
  const a=[],b=[];
  for(let ring=0;ring<count;ring++){
   const start=(seed+Math.imul(ring,2654435761))>>>0||123;
   let z=start,clash=false;
   for(let i=0;i<width;i++){
    clash ||= longs.has(z);
    a.push(z);z=next(z);
   }
   // Probing at width-1, 2*width-1, ... covers all offsets, including zero.
   z=a.at(-1);
   for(let i=width-1;i<draws;i+=width){
    clash ||= shorts.has(z);
    b.push(z);z=jump(z);
   }
   if(clash&&!initial){
    for(let i=0;i<ring*width;i++)shorts.delete(a[i]);
    for(let i=0;i<ring*(draws/width);i++)longs.delete(b[i]);
    return false;
   }
   for(let i=ring*width;i<a.length;i++)shorts.add(a[i]);
   for(let i=ring*(draws/width);i<b.length;i++)longs.add(b[i]);
  }
  return true;
 }
 if(draws%width)throw Error('Noise draw count changed. Check the seed schedule.');
 add(origin,true);
 for(let i=1;seeds.length<n&&i<=256;i++){
  const seed=(origin-1+i)%2147483646+1;
  if(add(seed,false))seeds.push(seed);
 }
 if(seeds.length<n)throw Error('Choose another seed to avoid overlapping noise.');
 return seeds;
}
if(typeof module==='object')module.exports=repeatSeeds;
/* Bounded reusable worker queue. A static single-file copy can use Blob workers. */
const Jobs=(()=>{
 let fallback=false,blob=null;
 const max=Math.min(3,Math.max(1,Math.floor((globalThis.navigator?.hardwareConcurrency||4)/2)));
 const slots=[],queue=[];
 function launch(){
  const w=new Worker(blob||'worker.js'),slot={w,task:null};
  w.onmessage=({data})=>{
   const t=slot.task;slot.task=null;
   if(data.error)t.reject(Error(data.error));else t.resolve(data);
   pump();
  };
  w.onerror=e=>{
   e.preventDefault();fallback=true;w.terminate();
   if(slot.task)queue.unshift(slot.task);
   slots.splice(slots.indexOf(slot),1);pump();
  };
  slots.push(slot);
  return slot
 }
 let busyFallback=false;
 function pump(){
  if(!queue.length)return;
  if(fallback||!window.Worker){
   if(busyFallback)return;busyFallback=true;
   setTimeout(()=>{
    const {payload:p,resolve,reject}=queue.shift(),t=performance.now();
    try{
     resolve({result:p.type==='pair'?Responses.scorePair(p.a,p.b,p.strict,p.continuum):B.simulate(p.a,{strict:p.strict,continuum:p.continuum}),ms:performance.now()-t,local:true})
    }catch(e){reject(e)}
    busyFallback=false;pump()
   },8);return
  }
  try{
   const script=document.getElementById('worker-source');
   if(script&&!blob)blob=URL.createObjectURL(new Blob([script.textContent],{type:'text/javascript'}));
   let slot=slots.find(s=>!s.task);
   if(!slot&&slots.length<max)slot=launch();
   if(!slot)return;
   slot.task=queue.shift();slot.w.postMessage(slot.task.payload)
  }catch(e){fallback=true;pump()}
 }
 function submit(payload){
  return new Promise((resolve,reject)=>{queue.push({payload,resolve,reject});pump()})
 }
 async function repeat(a,b,n,progress,check,strict=false,continuum=false){
  const seeds=repeatSeeds(a.seed,a.count,n,B.N*Math.round(B.T/B.dt));
  const rows=Array(n);let j=0,count=0;
  async function one(){
   while(j<n){
    if(!check())return;
    let i=j++,seed=seeds[i];
    const {result}=await submit({type:'pair',strict,continuum,a:{...a,seed},b:{...b,seed}});
    rows[i]=result;if(check())progress(++count);
   }
  }
  await Promise.all(Array.from({length:Math.min(max,n)},()=>one()));
  if(check())return {rows,summary:Measures.paired(rows)}
 }
 return {compute:(c,strict=false,continuum=false)=>submit({type:'full',a:c,strict,continuum}),repeat,max}
})();
