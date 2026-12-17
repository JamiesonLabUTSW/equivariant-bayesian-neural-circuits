/* Circuit Bench | deterministic, headless reference engine. All times in tau. */
(function(root){
"use strict";
const N=180, dt=.01, stride=5, T=16, h=dt*stride, L=1+Math.round(T/h);
const pi=Math.PI,rad=pi/180, cos=Math.cos,sin=Math.sin, arr=n=>new Float64Array(n),
 wrap=x=>((x+180)%360+360)%360-180;
const defaults={world:'step',count:3,wiring:'chain',sensor:true,prior:true,split:.78,angle:76,
 motor:.45,delay:.3,link:.85,recurrent:1.28,noise:.5,drive:.18,freq:.55,lesion:0,seed:428};
const bounds={motor:[0,1.5],count:[1,4],split:[.05,.95],angle:[-160,160],delay:[.01,2],link:[0,2],
 recurrent:[0,2],noise:[0,1],drive:[0,.9],freq:[.05,2],lesion:[0,4],seed:[1,2147483646]};
const choices={world:['step','sweep','hold','aligned','conflict','pulse','pursuit'],wiring:['chain','fan','loop','parallel']};
function config(o={}){
 const c={...defaults,...o};
 for(const k of Object.keys(c)){
  if(!(Object.hasOwn(defaults,k)))throw Error("Unknown parameter "+k);
  const v=c[k];
  if((bounds[k] && (!Number.isFinite(v)||v<bounds[k][0]||v>bounds[k][1])) ||
    (choices[k]&&!choices[k].includes(v))||typeof v!==typeof defaults[k]||
    (['seed','count','lesion'].includes(k)&&!Number.isInteger(v)))throw Error("Invalid "+k);
 }
 if(c.lesion>c.count)throw Error('Lesion exceeds ring count');
 return c;
}
function random(seed){
 let z=seed>>>0, spare=null;
 function uniform(){z^=z<<13;z^=z>>>17;z^=z<<5;return ((z>>>0)+.5)/4294967296}
 return ()=>{if(spare!==null){let t=spare;spare=null;return t}
  const r=Math.sqrt(-2*Math.log(uniform())),a=2*pi*uniform(); spare=r*sin(a);return r*cos(a)};
}
const X=Float64Array.from({length:N},(_,i)=>2*i-180), cx=X.map(x=>cos(rad*x)),sx=X.map(x=>sin(rad*x));
const G=d=>Math.exp(-.5*(wrap(d)/40)**2), kernel=X.map((_,i)=>G(i*2)/(Math.sqrt(2*pi)*40));
// Exact discrete convolution for source profiles. Low rank Fourier expansion for recurrent rates.
const H=12, C=[],S=[],eig=[];
for(let k=0;k<=H;k++){
 C.push(X.map(x=>cos(k*rad*x)));S.push(X.map(x=>sin(k*rad*x)));
 eig.push(kernel.reduce((a,v,i)=>a+v*cos(2*i*rad*k),0)*(k?2:1)/N);
}
function blur(src,out){
 out.fill(0);
 for(let k=0;k<=H;k++){
  let u=0,v=0,c=C[k],s=S[k];
  for(let j=0;j<N;j++){u+=src[j]*c[j];v+=src[j]*s[j]}
  u*=eig[k];v*=eig[k];
  for(let j=0;j<N;j++)out[j]+=u*c[j]+v*s[j];
 }
 return out;
}
const profile=blur(X.map(x=>G(x)),arr(N));
function shift(x){const a=((x/2)%N+N)%N, j=Math.floor(a);return [j,a-j]}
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
function edges(c){
 let links=[];
 for(let i=1;i<c.count;i++) if(c.wiring!=='parallel') links.push([c.wiring==='fan'?0:i-1,i]);
 if(c.wiring==='loop'&&c.count>1)links.push([c.count-1,0]);
 return links;
}
function measure(a){
 let m=0,x=0,y=0,peak=0,entropy=0;
 for(let i=0;i<N;i++){const r=a[i];m+=r;x+=r*cx[i];y+=r*sx[i];peak=Math.max(r,peak);if(r>0)entropy+=r*Math.log(r)}
 return {mass:m,peak,phase:m&&Math.hypot(x,y)>1e-10?Math.atan2(y,x)/rad:null,
  order:m?Math.hypot(x,y)/m:0, entropy:m?Math.log(m)-entropy/m:0};
}
function simulate(options){
 const c=config(options),n=c.count,d=Math.round(c.delay/dt),e=edges(c),parents=Array(n).fill(-1);
 for(const [a,b] of e)parents[b]=a;
 const bank=Array.from({length:n},(_,j)=>({u:arr(N),rate:arr(N),rec:arr(N),
  history:Array.from({length:d+1},()=>arr(N)),normal:random((c.seed+Math.imul(j,2654435761))>>>0||123)}));
 const frames=[];let heading=0;
 for(let a=0;a<=Math.round(T/dt);a++){
  let t=a*dt,goal=target(c,t),theta=wrap(goal-heading),[offset,frac]=shift(theta),q=c.sensor&&!(c.world==='hold'&&t>=6)?c.split:0,
    p=c.prior?1-c.split:0,wave=c.drive*sin(2*pi*c.freq*t),source=arr(N);
  for(let i=0;i<N;i++){
   const j=(i-offset+N)%N;
   const sensory=profile[j]*(1-frac)+profile[(j-1+N)%N]*frac;
   source[i]=8*(profile[i]*(q+p)+q*(sensory-profile[i]));
  }
  // All populations read from the old state. An edge transmits a delayed rate profile.
  for(let j=0;j<n;j++){
   const b=bank[j],u=b.u,r=b.rate;let norm=1;
   for(let i=0;i<N;i++){r[i]=Math.max(0,u[i])**2;norm+=.0005*r[i]}
   for(let i=0;i<N;i++)r[i]/=norm;
   blur(r,b.rec);b.history[a%(d+1)].set(b.rec);
  }
  if(a%stride===0){
   frames.push({t,theta,goal,heading,wave,p,q,rings:bank.map(b=>({...measure(b.rate),rate:Float32Array.from(b.rate)}))});
  }
  if(a===Math.round(T/dt))break;
  if(c.world==='pursuit'){
   // A turn changes the egocentric stimulus at the next integration step.
   const last=bank[n-1].rate;
   let y=0,mass=0;
   for(let i=0;i<N;i++){y+=last[i]*sx[i];mass+=last[i]}
   heading=wrap(heading+dt*90*c.motor*y/(mass+100));
  }
  for(let j=0;j<n;j++){
   if(c.lesion===j+1)continue;
   const b=bank[j],pr=parents[j],prev=pr>=0?bank[pr].history[(a+1)%(d+1)]:null,
    sees=j===0||c.wiring==='parallel';
   for(let i=0;i<N;i++){
    const u=b.u[i],input=(sees?source[i]:0)+(prev?prev[i]*c.link:0);
    b.u[i]=u+dt*(-u+c.recurrent*b.rec[i]+input*(1+wave))+Math.sqrt(dt*c.noise*Math.max(u,0))*b.normal();
   }
  }
 }
 return {c,frames,edges:e};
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
 let sum=0,max=0,k=0;
 a.frames.forEach((f,t)=>f.rings.forEach((r,j)=>r.rate.forEach((x,i)=>{
  let d=x-b.frames[t].rings[j].rate[i];sum+=d*d;max=Math.max(max,Math.abs(d));k++;
 })));
 return {rms:Math.sqrt(sum/k),max};
}
const API={config,defaults,bounds,choices,simulate,edges,stats,compare,N,T,dt,h,L,X,wrap,blur,kernel};
if(typeof module!=="undefined")module.exports=API;else root.Bench=API;
})(globalThis);
