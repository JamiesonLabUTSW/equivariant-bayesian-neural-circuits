/* Circuit Bench v2 · 180-cell recurrent rings. All times in units of tau. */
(function(root){
"use strict";
const N=180,dt=.01,stride=5,T=16,h=dt*stride,L=1+Math.round(T/h),steps=Math.round(T/dt);
const pi=Math.PI,rad=pi/180,cos=Math.cos,sin=Math.sin,arr=n=>new Float64Array(n),
 wrap=x=>((x+180)%360+360)%360-180;
const defaults={world:'step',count:3,wiring:'chain',sensor:true,prior:true,split:.78,angle:76,
 motor:.45,delay:.3,link:.85,recurrent:1.28,noise:.5,drive:.18,freq:.55,lesion:0,seed:428,connections:[],events:[]};
const bounds={motor:[0,1.5],count:[1,16],split:[.05,.95],angle:[-160,160],delay:[.01,2],link:[0,2],
 recurrent:[0,2],noise:[0,1],drive:[0,.9],freq:[.05,2],lesion:[0,16],seed:[1,2147483646]};
const choices={world:['step','sweep','hold','aligned','conflict','pulse','pursuit'],
 wiring:['chain','fan','loop','parallel','mesh','fork','smallworld','custom']};
function config(o={}){
 const c={...defaults,...o};
 for(const k of Object.keys(c)){
  if(!Object.hasOwn(defaults,k))throw Error("Unknown parameter "+k);
  const v=c[k];
  if((bounds[k] && (!Number.isFinite(v)||v<bounds[k][0]||v>bounds[k][1])) ||
    (choices[k]&&!choices[k].includes(v))||typeof v!==typeof defaults[k]||
    (['seed','count','lesion'].includes(k)&&!Number.isInteger(v)))throw Error("Invalid "+k);
 }
 if(c.lesion>c.count)throw Error('Lesion exceeds ring count');
 c.delay=Math.round(100*c.delay)/100;
 if(!Array.isArray(c.connections)||c.connections.length>240)throw Error('Expected at most 240 connections');
 // Preserve inactive custom routes while previewing another topology.
 const limit=c.wiring==='custom'?c.count:16;
 const seen=new Set();
 c.connections=Array.from(c.connections,edge=>{
  if(!Array.isArray(edge)||edge.length!==4)throw Error('Each edge needs source, destination, weight and delay');
  const [a,b,w,d]=edge;
  if(![a,b].every(j=>Number.isInteger(j)&&j>=0&&j<limit)||a===b)
   throw Error('Edges need distinct, existing rings');
  if(!Number.isFinite(w)||Math.abs(w)>2)throw Error('Edge gain outside [-2, 2]');
  if(!Number.isFinite(d)||d<.01||d>2||Math.abs(Math.round(d*100)-d*100)>1e-8)
   throw Error('Edge delay must be 0.01 to 2 in 0.01 steps');
  if(seen.has(a*16+b))throw Error('Duplicate edge');
  seen.add(a*16+b);
  return [a,b,w,Math.round(d*100)/100];
 });
 if(!Array.isArray(c.events)||c.events.length>12)throw Error('Expected at most 12 events');
 c.events=Array.from(c.events,ev=>{
  if(!ev||typeof ev!=='object'||Array.isArray(ev)||Object.keys(ev).some(k=>!['kind','ring','start','duration','strength','angle'].includes(k)))
   throw Error('Unrecognized disturbance parameter');
  const {kind,ring,start,duration,strength=1,angle=0}=ev;
  if(!['kick','silence','cut','blackout','gain','noise','uniform'].includes(kind))throw Error('Unknown disturbance');
  if(!Number.isInteger(ring)||ring< -1||ring>=c.count)throw Error('Disturbance needs an existing ring or -1');
  const tick=x=>Number.isFinite(x)&&x>=0&&x<=T&&Math.abs(x*100-Math.round(x*100))<1e-8;
  if(!tick(start)||!tick(duration)||duration<dt||Math.round(start*100)+Math.round(duration*100)>steps)
   throw Error('Event must fit within 16 tau, on the 0.01 tau grid');
  if(!Number.isFinite(angle)||Math.abs(angle)>180||!Number.isFinite(strength)||
     ((kind==='kick'||kind==='uniform')&&Math.abs(strength)>20)||(kind==='gain'&&(strength<0||strength>2))||
     (kind==='noise'&&(strength<0||strength>5)))throw Error('Invalid event angle or strength');
  return {kind,ring,start:Math.round(start*100)/100,duration:Math.round(duration*100)/100,strength,angle};
 });
 return c;
}
function edges(options){
 const c=config(options),n=c.count;
 if(c.wiring==='custom')return c.connections;
 if(c.wiring==='parallel'||n===1)return [];
 const pairs=[],incoming=new Uint8Array(n);
 const add=(a,b)=>{pairs.push([a,b]);incoming[b]++};
 if(c.wiring==='mesh'){
  const cols=Math.ceil(Math.sqrt(n));
  for(let i=1;i<n;i++){
   if(i%cols!==0){add(i-1,i);add(i,i-1)}
   if(i>=cols){add(i-cols,i);add(i,i-cols)}
  }
 }else if(c.wiring==='fork'&&n>2){
  for(let j=1;j<n-1;j++){add(0,j);add(j,n-1)}
 }else{
  for(let i=1;i<n;i++)add(c.wiring==='fan'?0:i-1,i);
  if(c.wiring==='loop'||c.wiring==='smallworld')add(n-1,0);
  if(c.wiring==='smallworld'&&n>=4){
   for(let j=0;j<n;j+=3)add(j,(j+Math.floor(n/2))%n);
  }
 }
 return pairs.map(([a,b])=>[a,b,c.link/incoming[b],c.delay]);
}
// One noise stream per population. Independent of the schedule and graph.
// Reuse common random numbers (CRNs) across interventions with identical seeds.
// Only cache the latest seed per ring; memory cap = 16 * 1600 * 180 * 8 bytes.
const cache=[];
function clearCache(){cache.length=0}
function gaussianStream(index,seed){
 let z=(seed+Math.imul(index,2654435761))>>>0||123;
 let slot=cache[index];
 if(slot&&slot.start===z)return slot.values;
 const values=slot?slot.values:arr(N*steps);
 cache[index]={start:z,values};
 for(let j=0;j<values.length;j+=2){
  z^=z<<13;z^=z>>>17;z^=z<<5;
  const r=Math.sqrt(-2*Math.log(((z>>>0)+.5)/4294967296));
  z^=z<<13;z^=z>>>17;z^=z<<5;
  const a=2*pi*(((z>>>0)+.5)/4294967296);
  values[j]=r*cos(a);values[j+1]=r*sin(a);
 }
 return values;
}
const X=Float64Array.from({length:N},(_,i)=>2*i-180),cx=X.map(x=>cos(rad*x)),sx=X.map(x=>sin(rad*x));
const G=d=>Math.exp(-.5*(wrap(d)/40)**2),kernel=X.map((_,i)=>G(i*2)/(Math.sqrt(2*pi)*40));
const H=12,C=[],S=[],eig=[];
for(let k=0;k<=H;k++){
 C.push(X.map(x=>cos(k*rad*x)));S.push(X.map(x=>sin(k*rad*x)));
 eig.push(kernel.reduce((a,v,i)=>a+v*cos(2*i*rad*k),0)*(k?2:1)/N);
}
// Match v1 accumulation order, including the twelve nonzero harmonics.
// Pair harmonics for better reuse of the input and output cache lines.
function blur(src,out){
 let total=0;
 for(let j=0;j<N;j++)total+=src[j];
 out.fill(total*eig[0]);
 for(let k=1;k<=H;k+=2){
  let u=0,v=0,p=0,q=0;
  const c=C[k],s=S[k],d=C[k+1],t=S[k+1];
  for(let j=0;j<N;j++){
   const r=src[j];u+=r*c[j];v+=r*s[j];p+=r*d[j];q+=r*t[j];
  }
  u*=eig[k];v*=eig[k];p*=eig[k+1];q*=eig[k+1];
  for(let j=0;j<N;j++)out[j]=(out[j]+(u*c[j]+v*s[j]))+(p*d[j]+q*t[j]);
 }
 return out;
}
// The DFT is equivariant to reflection and half turns. Decompose the ring
// into four symmetry classes. For each class only the independent interior
// sites of a quadrant contribute, plus the four boundary cells. No modes
// are discarded. Reordered sums differ slightly at FP64 precision.
// Scratch arrays are overwritten on every call, never returned or retained.
const Q=N/4,M=N/2;
const cOdd=arr(Q),sOdd=arr(Q),cEven=arr(Q),sEven=arr(Q);
const co=arr(Q),so=arr(Q),ce=arr(Q),se=arr(Q);
function foldedBlur(src,out){
 let total=0;
 for(let j=0;j<Q;j++){
  const a=src[j],b=src[M-j],c=src[M+j],d=src[(N-j)%N];
  const ad=a+d,bc=b+c;
  cOdd[j]=ad-bc; cEven[j]=ad+bc;
  sOdd[j]=(a-d)+(b-c); sEven[j]=(a-d)-(b-c);
  total+=cEven[j];
 }
 // The endpoints at j=0 appear twice. j=Q is handled separately.
 total-=src[0]+src[M];total+=src[Q]+src[3*Q];
 cOdd[0]*=.5;cEven[0]*=.5;
 ce.fill(total*eig[0]);se.fill(0);co.fill(0);so.fill(0);
 let endEven=total*eig[0],endOdd=0;
 for(let k=1;k<=H;k++){
  const c=C[k],s=S[k],e=eig[k],odd=k%2;
  const r=odd?cOdd:cEven,t=odd?sOdd:sEven,w=odd?co:ce,z=odd?so:se;
  const edge=src[Q]+(odd?-1:1)*src[3*Q];
  let u=edge*c[Q],v=edge*s[Q];
  for(let j=0;j<Q;j++){u+=r[j]*c[j];v+=t[j]*s[j]}
  u*=e;v*=e;
  for(let j=0;j<Q;j++){w[j]+=u*c[j];z[j]+=v*s[j]}
  if(odd)endOdd+=u*c[Q]+v*s[Q];else endEven+=u*c[Q]+v*s[Q];
 }
 out[0]=ce[0]+co[0];out[M]=ce[0]-co[0];
 for(let j=1;j<Q;j++){
  out[j]=ce[j]+se[j]+co[j]+so[j];
  out[M-j]=ce[j]-se[j]-co[j]+so[j];
  out[M+j]=ce[j]+se[j]-co[j]-so[j];
  out[N-j]=ce[j]-se[j]+co[j]-so[j];
 }
 out[Q]=endEven+endOdd;out[3*Q]=endEven-endOdd;
 return out;
}
const profile=blur(X.map(x=>G(x)),arr(N));
// Continuum parity mode: periodic wrapped Gaussian (exact dtheta=2 deg unit DC gain)
// with H=8 spectral harmonics (~1e-15 accuracy) and un-widened 40 deg input profile.
const Hc=8,eigC=[];
const kernelCont=X.map((_,i)=>{
 let s=0;for(let m=-2;m<=2;m++)s+=Math.exp(-.5*((2*i+360*m)/40)**2);
 return s*2/(Math.sqrt(2*pi)*40);
});
for(let k=0;k<=Hc;k++){
 eigC.push(kernelCont.reduce((a,v,i)=>a+v*cos(2*i*rad*k),0)*(k?2:1)/N);
}
const profileCont=X.map(x=>{
 let s=0;for(let m=-2;m<=2;m++)s+=Math.exp(-.5*((x+360*m)/40)**2);
 return s;
});
function continuumBlur(src,out){
 let total=0;for(let j=0;j<N;j++)total+=src[j];
 out.fill(total*eigC[0]);
 for(let k=1;k<=Hc;k++){
  let u=0,v=0;const c=C[k],s=S[k],e=eigC[k];
  for(let j=0;j<N;j++){const r=src[j];u+=r*c[j];v+=r*s[j]}
  u*=e;v*=e;
  for(let j=0;j<N;j++)out[j]+=u*c[j]+v*s[j];
 }
 return out;
}
function irrepSpectrum(rates,maxK=6){
 let mass=0,energy=0;
 for(let i=0;i<N;i++){const r=rates[i];mass+=r;energy+=r*r}
 const harmonics=[];
 for(let k=0;k<=maxK;k++){
  let c=0,s=0;const ck=C[k],sk=S[k];
  for(let i=0;i<N;i++){const r=rates[i];c+=r*ck[i];s+=r*sk[i]}
  const amp=k?Math.hypot(c,s):Math.abs(c);
  const norm2=k?(c*c+s*s)/(N/2):(c*c)/N;
  harmonics.push({k,amp,phase:k&&amp>1e-10?Math.atan2(s,c)/rad:null,
   order:mass>1e-10?amp/mass:0,powerFrac:energy>1e-12?norm2/energy:0});
 }
 const k1=harmonics[1]?.order||0,k2=harmonics[2]?.order||0;
 return {mass,energy,harmonics,k1Order:k1,k2Order:k2,k2OverK1:k1>1e-10?k2/k1:0};
}
function regime(o={},continuum=false){
 const c=config(o),gc=continuum?.56:.85,ratio=c.recurrent/gc;
 const state=ratio<.92?'sensory':ratio<=1.08?'critical':'memory';
 const label=state==='sensory'?'Driven sensory (g < gc)':state==='critical'?'Near critical (g ≈ gc)':'Persistent memory (g > gc)';
 return {recurrent:c.recurrent,gc,ratio,state,label};
}
function target(c,t){
 switch(c.world){
 case 'step': return t<5?-c.angle*.5:c.angle;
 case 'pursuit':return c.angle*cos(t*pi/10);
 case 'sweep':return c.angle*sin((t-2)*pi/6);
 case 'aligned':return 0;
 case 'pulse':return (Math.floor(t/4)%2?1:-1)*c.angle;
 default:return c.angle;
 }
}
function measure(a){
 let m=0,x=0,y=0,peak=0,entropy=0;
 for(let i=0;i<N;i++){const r=a[i];m+=r;x+=r*cx[i];y+=r*sx[i];peak=Math.max(r,peak);if(r>0)entropy+=r*Math.log(r)}
 return {mass:m,peak,phase:m&&Math.hypot(x,y)>1e-10?Math.atan2(y,x)/rad:null,
  order:m?Math.hypot(x,y)/m:0,entropy:m?Math.log(m)-entropy/m:0};
}
// Compile the half-open disturbance intervals once. Overlapping gains
// multiply, additive kicks sum, and the state clamp takes precedence.
function compileEvents(events,n){
 const byTick=new Map();
 const perRing=Array.from({length:n},()=>[]);
 for(const ev of events){
  byTick.set(Math.round(ev.start*100),true);
  byTick.set(Math.round((ev.start+ev.duration)*100),true);
  for(let j=0;j<n;j++)if(ev.ring===-1||ev.ring===j)perRing[j].push(ev);
 }
 return [...byTick.keys()].sort((a,b)=>a-b).map(tick=>{
  const states=perRing.map(list=>{
   let silence=false,blackout=false,cut=false,gain=1,noise=1,kick=null,uniform=0;
   for(const e of list){
    if(tick<Math.round(e.start*100)||tick>=Math.round((e.start+e.duration)*100))continue;
    if(e.kind==='silence')silence=true;
    if(e.kind==='cut')cut=true;
    if(e.kind==='blackout')blackout=true;
    if(e.kind==='gain')gain*=e.strength;
    if(e.kind==='noise')noise*=e.strength;
    if(e.kind==='uniform')uniform+=e.strength;
    if(e.kind==='kick'){
     if(!kick)kick=arr(N);
     for(let i=0;i<N;i++)kick[i]+=e.strength*G(X[i]-e.angle);
    }
   }
   return {silence,blackout,cut,gain,noise,kick,uniform};
  });
  return {tick,states};
 });
}
function simulate(options,{summary=false,strict=false,outputRates=false,continuum=false}={}){
 const convolve=continuum?continuumBlur:strict?blur:foldedBlur;
 const prof=continuum?profileCont:profile,divK=continuum?.001:.0005;
 const c=config(options),n=c.count,e=edges(c),parallel=c.wiring==='parallel';
 const send=new Uint8Array(n),targets=Array.from({length:n},()=>[]);
 for(const [a,b,w,delay] of e){
  if(!w||a+1===c.lesion||b+1===c.lesion)continue;
  const d=Math.round(delay*100);
  send[a]=Math.max(send[a],d);
  targets[b].push({a,w,d});
 }
 // No spontaneous firing from the zero state. An unreachable population
 // therefore remains silent exactly, even when intrinsic noise is enabled.
 const active=new Set();
 if(c.sensor||c.prior)for(let j=0;j<n;j++)if((j===0||parallel)&&c.lesion!==j+1)active.add(j);
 for(const ev of c.events)if((ev.kind==='kick'||ev.kind==='uniform')&&ev.strength)
  for(let j=0;j<n;j++)if((ev.ring===-1||ev.ring===j)&&c.lesion!==j+1)active.add(j);
 for(const a of active)for(let b=0;b<n;b++)if(targets[b].some(t=>t.a===a))active.add(b);
 const bank=Array.from({length:n},(_,j)=>{
  const incoming=targets[j].filter(t=>active.has(t.a));
  const hist=Array.from({length:active.has(j)?1+send[j]:1},()=>arr(N));
  return {j,event:null,u:arr(N),rate:arr(N),hist,rec:hist[0],incoming,external:!j||parallel,
   noise:active.has(j)&&c.noise?gaussianStream(j,c.seed):null,
   input:arr(N)};
 });
 const receiving=[...active].map(j=>bank[j]);
 for(const b of receiving)for(const edge of b.incoming)edge.hist=bank[edge.a].hist;
 const schedule=compileEvents(c.events,n),prior=prof.map(v=>8*v*(c.prior?1-c.split:0));
 let scheduledChange=0;
 const source=arr(N),frames=[],gain=dt*c.noise,feedback=c.recurrent;
 let heading=0,lastTheta=NaN,lastQ=NaN;
 for(let a=0;a<=steps;a++){
  if(schedule[scheduledChange]?.tick===a){
   const state=schedule[scheduledChange++].states;
   for(const b of receiving){
    b.event=state[b.j];
    if(b.event.silence)b.u.fill(0);
   }
  }
  const t=a*dt,goal=target(c,t),theta=wrap(goal-heading),q=c.sensor&&!(c.world==='hold'&&t>=6)?c.split:0,
   p=c.prior?1-c.split:0,wave=c.drive*sin(2*pi*c.freq*t);
  if(theta!==lastTheta||q!==lastQ){
   const x=((theta/2)%N+N)%N,offset=Math.floor(x),frac=x-offset;
   for(let i=0;i<N;i++){
    const j=(i-offset+N)%N;
    const sensory=prof[j]*(1-frac)+prof[(j-1+N)%N]*frac;
    source[i]=8*(prof[i]*(q+p)+q*(sensory-prof[i]));
   }
   lastTheta=theta;lastQ=q;
  }
  for(const b of receiving){
   const u=b.u,r=b.rate;
   let norm=1;
   for(let i=0;i<N;i++){const y=Math.max(0,u[i]);r[i]=y*y;norm+=divK*r[i]}
   for(let i=0;i<N;i++)r[i]/=norm;
   b.rec=b.hist[a%b.hist.length];
   if(a<steps&&(feedback||b.hist.length>1))convolve(r,b.rec);
  }
  if(a%stride===0){
   const rings=bank.map(b=>{
    const r=measure(b.rate);
    if(!summary||(outputRates&&b.j===n-1))r.rate=new Float32Array(b.rate);
    return r;
   });
   frames.push({t,theta,goal,heading,wave,p,q,rings});
  }
  if(a===steps)break;
  if(c.world==='pursuit'){
   const last=bank[n-1].rate;
   let y=0,mass=0;
   for(let i=0;i<N;i++){y+=last[i]*sx[i];mass+=last[i]}
   heading=wrap(heading+dt*90*c.motor*y/(mass+100));
  }
  for(const b of receiving){
   const input=b.input,u=b.u,rec=b.rec,noise=b.noise;
   const ev=b.event;
   if(ev&&ev.silence)continue;
   if(b.external)input.set(ev&&ev.blackout?prior:source);else input.fill(0);
   if(!(ev&&ev.cut))for(const {hist,d,w} of b.incoming){
    if(a<d)continue;
    const prev=hist[(a-d)%hist.length];
    for(let i=0;i<N;i++)input[i]+=prev[i]*w;
   }
   if(ev){
    const offset=a*N,localGain=gain*ev.noise,localFeedback=feedback*ev.gain,uni=ev.uniform;
    for(let i=0;i<N;i++){
     const y=u[i];
     u[i]=y+dt*(-y+localFeedback*rec[i]+input[i]*(1+wave)+uni+(ev.kick?ev.kick[i]:0))+
      (noise?Math.sqrt(localGain*Math.max(y,0))*noise[offset+i]:0);
    }
   }else if(noise){
    const offset=a*N;
    for(let i=0;i<N;i++){
     const y=u[i];
     u[i]=y+dt*(-y+feedback*rec[i]+input[i]*(1+wave))+Math.sqrt(gain*Math.max(y,0))*noise[offset+i];
    }
   }else for(let i=0;i<N;i++)u[i]+=dt*(-u[i]+feedback*rec[i]+input[i]*(1+wave));
  }
 }
 return {c,frames,edges:e,continuum};
}
const mean=v=>v.reduce((a,b)=>a+b,0)/v.length;
function stats(run,j=0,start=0,end=L-1){
 const f=run.frames.slice(start,end+1);
 if(!f.length||!f[0].rings[j])throw Error('Invalid analysis window');
 let r=f.map(x=>x.rings[j]),m=r.map(x=>x.mass),u=mean(m),variance=mean(m.map(v=>(v-u)**2)),
 valid=f.filter(x=>x.rings[j].phase!==null),ae=valid.map(x=>Math.abs(wrap(x.rings[j].phase-x.theta))),
 phases=valid.map(x=>x.rings[j].phase*rad), phaseR=valid.length?Math.hypot(mean(phases.map(cos)),mean(phases.map(sin))):null,
 synced=f.filter(x=>x.rings.length>1&&x.rings.at(-1).phase!==null&&x.rings[0].phase!==null)
 .map(x=>(x.rings.at(-1).phase-x.rings[0].phase)*rad);
 const lag=Math.round(.5/h),del=r.slice(lag).map((x,i)=>x.phase===null||r[i].phase===null?null:wrap(x.phase-r[i].phase)).filter(x=>x!==null);
 return {meanBearingError:mean(f.map(x=>Math.abs(x.theta))),samples:f.length,active:valid.length,meanMass:u,sdMass:Math.sqrt(variance),
  meanOrder:mean(r.map(x=>x.order)),entropyNats:valid.length?mean(valid.map(x=>x.rings[j].entropy)):null,
  phaseResultant:phaseR,meanAbsoluteError:ae.length?mean(ae):null,
  phaseLock:synced.length?Math.hypot(mean(synced.map(cos)),mean(synced.map(sin))):null,
  msdHalfTau:del.length?mean(del.map(x=>x*x)):null};
}
function compare(a,b){
 if(a.c.count!==b.c.count)throw Error('Use the same number of rings');
 if(!a.frames[0].rings[0].rate||!b.frames[0].rings[0].rate)throw Error('Compare requires full rates');
 let sum=0,max=0,k=0;
 for(let t=0;t<a.frames.length;t++)for(let j=0;j<a.c.count;j++){
  const x=a.frames[t].rings[j].rate,y=b.frames[t].rings[j].rate;
  for(let i=0;i<N;i++){const d=x[i]-y[i];sum+=d*d;max=Math.max(max,Math.abs(d))}
  k+=N;
 }
 return {rms:Math.sqrt(sum/k),max};
}
const API={config,defaults,bounds,choices,simulate,edges,stats,compare,irrepSpectrum,regime,N,T,dt,h,L,X,wrap,blur,foldedBlur,continuumBlur,kernel,kernelCont,clearCache};
if(typeof module!=="undefined")module.exports=API;else root.Bench=API;
})(globalThis);
