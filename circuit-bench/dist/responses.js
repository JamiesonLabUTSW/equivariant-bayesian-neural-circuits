/* Paired trajectory diagnostics. Pure functions, shared with the headless tests. */
(function(root){
'use strict';
const B=typeof module==='object'?require('./engine.js'):root.Bench;
const threshold=1, hold=.50;
function response(a,b){
 const n=a.c.count;
 if(b.c.count!==n || a.frames.length!==b.frames.length || a.c.seed!==b.c.seed)
   throw Error('Response requires equal-size runs with a common seed.');
 const L=a.frames.length;
 const schedule=[...(a.c.events||[]),...(b.c.events||[])];
 const t0=schedule.length?Math.min(...schedule.map(e=>e.start)):0;
 const end=schedule.length?Math.max(...schedule.map(e=>e.start+e.duration)):0;
 const duration=Math.round(hold/B.h);
 let peak=0,sum=0,pre=0,maximum=0;
 const rows=Array.from({length:n},(_,j)=>{
  const values=new Float64Array(L);
  let top=0,onset=null,peakTime=null,last=-1,area=0;
  for(let k=0;k<L;k++){
   const f=a.frames[k],v=f.rings[j].rate,w=b.frames[k].rings[j].rate;
   if(!v||!w)throw Error('Response needs saved unit rates.');
   let q=0;
   for(let i=0;i<B.N;i++){
    const d=v[i]-w[i];q+=d*d;if(Math.abs(d)>maximum)maximum=Math.abs(d);
   }
   sum+=q;
   const m=values[k]=Math.sqrt(q/B.N);
   if(f.t+1e-8<t0)pre=Math.max(pre,m);
   if(m>top){top=m;peakTime=f.t}
   if(m>=threshold){if(onset==null)onset=f.t;last=k}
   if(k)area+=.5*B.h*(values[k-1]+m);
  }
  peak=Math.max(peak,top);
  // Sustained return, all remaining samples below threshold with >=0.5 tau follow-up.
  const back=Math.max(last+1,Math.ceil((end-1e-8)/B.h));
  const recovery=last>=0&&back+duration<L?Math.max(0,a.frames[back].t-end):null;
  return {values,peak:top,peakTime,onset,recovery,area};
 });
 const reached=rows.filter(r=>r.onset!==null).length;
 return {threshold,hold,rows,peak,pre,t0,end,reached,rms:Math.sqrt(sum/(L*n*B.N)),max:maximum};
}
function compact({rows,...summary}){return {...summary,rings:rows.map(({values,...r},j)=>({ring:j+1,...r}))}}
// Repeated perturbations retain the last population only. All whole-trial
// scores still use moments from every ring. No rate arrays leave the worker.
function scorePair(a,b,strict=false,continuum=false){
 const M=typeof module==='object'?require('./metrics.js'):root.Measures;
 if(a.count!==b.count||a.seed!==b.seed)throw Error('Choose matching counts and seeds.');
 const outputRates=!!(a.events?.length||b.events?.length);
 const opts={summary:true,strict,outputRates,continuum};
 const x=B.simulate(a,opts),y=B.simulate(b,opts);
 const row={seed:x.c.seed,baseline:M.score(x),treatment:M.score(y)};
 if(outputRates){
  const last=r=>({c:{...r.c,count:1},frames:r.frames.map(f=>({t:f.t,rings:[f.rings.at(-1)]}))});
  const m=compact(response(last(x),last(y)));
  const {peak,onset,recovery,area}=m.rings[0];
  row.output={peak,onset,recovery,area,rms:m.rms,pre:m.pre};
 }
 return row;
}
const api={response,compact,threshold,hold,scorePair};
if(typeof module==='object')module.exports=api;else root.Responses=api;
})(globalThis);
