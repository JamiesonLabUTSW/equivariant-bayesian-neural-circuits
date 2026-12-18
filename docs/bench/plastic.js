/* Direction-tuned recurrent network. Shared model for live training and replay. */
(function(root){
'use strict';
const node=typeof module==='object'&&module.exports;
const B=node?require('./engine.js'):root.Bench;
const {N,X,wrap,foldedBlur:blur}=B, rad=Math.PI/180;
const C=X.map(x=>Math.cos(rad*x)),S=X.map(x=>Math.sin(rad*x));
const vec=n=>new Float64Array(n);
const links=[[0,2],[1,2],[0,3],[1,3],[2,4],[3,4]];
const edges=w=>w.length===2?[]:links.map(([a,b],i)=>[a,b,w[10+i]]);
const rng=seed=>()=>{seed=(Math.imul(1664525,seed)+1013904223)>>>0;return seed/4294967296};
const tasks=['turn','select','steer','steer_indep'];
const fitTimes=[6.5,7.5],testTimes=[6,7,8];
function start(task,seed){
 if(!tasks.includes(task))throw Error('Unknown task.');
 const r=rng(seed),sym=()=>r()-.5;
 if(task==='turn')return [1.12+.08*sym(),.10*sym()];
 const w=[1.18,0,1.18,0,.8,0,.8,0,.6,0,.42,.10,.10,.42,.48,.48,0,0]
  .map((v,i)=>v+(i>=16?.35:.065)*sym());
 // Two extra relay biases and three sign-dependent odd kernels start at zero.
 // Memory skews are still free, even before the instruction.
 if(task==='steer_indep')w.push(0,0,0,0,0);
 return w;
}
function dataset(task,seed){
 if(!tasks.includes(task))throw Error('Unknown task.');
 const r=rng(seed^31527),k=Math.floor(r()*60);
 function split(offset,seps,rep){
  const rows=[];
  if(task==='turn'){
   for(let j=0;j<(offset===2?4:12);j++){
    const a=wrap(6*(k+j*5)+offset);
    rows.push({a,b:0,rule:1,target:wrap(a+60)});
   }
  }else for(let h=0;h<rep;h++)for(let i=0;i<seps.length;i++)for(const sign of [1,-1]){
   const a=wrap(6*(k+17*i+9*sign+23*h)+offset),b=wrap(a+sign*seps[i]);
   if(task==='steer_indep'){
    // Share a process-noise stream within a sensory pair across all queries,
    // readout times and interventions. No instruction bits in the random seed.
    const noiseSeed=1+((seed*65537+offset*256+rows.length/4)%2147483646);
    for(const rule of [1,-1])for(const turn of [1,-1])
     rows.push({a,b,rule,turn,noiseSeed,target:wrap((rule===1?a:b)+turn*45)});
   }else for(const rule of [1,-1])rows.push({a,b,rule,target:wrap((rule===1?a:b)+(task==='steer'?rule*45:0))});
  }
  if(task==='steer_indep')return (offset===4?testTimes:fitTimes).flatMap(readout=>rows.map(e=>({...e,readout})));
  return rows;
 }
 return {train:split(0,[48,84,120,156],2),validation:split(2,[66,132],1),test:split(4,[54,102,126,150],2)};
}
// Match the engine's per-ring xorshift32 and Box–Muller draws on demand.
function processNoise(index,seed,Fdt){
 let z=(seed+Math.imul(index,2654435761))>>>0||123;
 function uniform(){
  z^=z<<13;z^=z>>>17;z^=z<<5;
  return ((z>>>0)+.5)/4294967296;
 }
 return (a,b)=>{
  for(let i=index*N;i<(index+1)*N;i+=2){
   const r=Math.sqrt(-2*Math.log(uniform())),angle=2*Math.PI*uniform();
   b[i]+=Math.sqrt(Fdt*Math.max(a[i],0))*(r*Math.cos(angle));
   b[i+1]+=Math.sqrt(Fdt*Math.max(a[i+1],0))*(r*Math.sin(angle));
  }
 };
}
function run(w,e,{dt=.1,trace=false,grad=false,blind=false,scale=1200,
 readout=e.readout??8,noise=0,noiseSeed=e.noiseSeed??1}={}){
 const n=w.length===2?1:5,independent=w.length===23;
 if(![.1,.05,.025,.02,.01].includes(dt)||![2,18,23].includes(w.length)||
    !Number.isFinite(scale)||scale<=0||![4,6,6.5,7,7.5,8].includes(readout))throw Error('Invalid solver setting');
 if(independent&&(![1,-1].includes(e.rule)||![1,-1].includes(e.turn)))throw Error('Expected two instruction bits.');
 if(![0,.25].includes(noise)||!Number.isInteger(noiseSeed)||noiseSeed<1||noiseSeed>2147483646)throw Error('Invalid process noise.');
 if(grad&&noise)throw Error('Process noise is an evaluation-only control.');
 const streams=noise?Array.from({length:n},(_,j)=>processNoise(j,noiseSeed,noise*dt)):null;
 // Absolute times. Changing the readout never moves cue offset or the gate.
 const T=Math.round(readout/dt),cueEnd=Math.round(2/dt),gate=Math.round(4/dt),m=n*N;
 const signAt=t=>independent&&!blind&&t>=gate?e.turn:0;
 // On the relays and output, multiply the learned skew increments (20–22)
 // by the independent turn sign. Use the same kernel in the adjoint.
 const oddGain=(j,sign)=>.5*(sign&&j>=2 ? w[2*j+1]+sign*w[18+j] : w[2*j+1]);
 const u=Array.from({length:grad?T+1:2},()=>vec(m));
 const z=Array.from({length:grad?T:1},()=>Array.from({length:n},()=>vec(N)));
 const r=vec(N),frames=[];
 const sensory=vec(m);
 for(let j=0;j<(n===1?1:2);j++)for(let i=0;i<N;i++)sensory[j*N+i]=5*Math.exp(-.5*(wrap(X[i]-(j?e.b:e.a))/40)**2);
 let x,y,mass;
 for(let t=0;t<=T;t++){
  const a=u[t%u.length],b=u[(t+1)%u.length],q=z[t%z.length],rings=[];
  for(let j=0;j<n;j++){
   const h=j*N;
   let norm=1;
   for(let i=0;i<N;i++){const v=Math.max(0,a[h+i]);r[i]=v*v;norm+=.0005*r[i]}
   for(let i=0;i<N;i++)r[i]/=norm;
   if(trace||t===T&&j===n-1){
    mass=x=y=0;
    for(let i=0;i<N;i++){mass+=r[i];x+=C[i]*r[i];y+=S[i]*r[i]}
    if(trace)rings.push({phase:Math.hypot(x,y)>1e-10?Math.atan2(y,x)/rad:null,mass,rate:new Float32Array(r)});
   }
   if(t<T)blur(r,q[j]);
  }
  if(trace)frames.push({t:t*dt,rings});
  if(t===T)break;
  const rule=t>=gate&&!blind?e.rule:0,sign=signAt(t);
  for(let j=0;j<n;j++){
   const h=j*N,v=q[j],g=w[2*j],s=oddGain(j,sign);
   const bias=j===2||j===3?rule*w[14+j]+(sign?sign*w[16+j]:0):0;
   for(let i=0;i<N;i++){
    const odd=v[i>=15?i-15:i+165]-v[i<165?i+15:i-165];
    b[h+i]=(1-dt)*a[h+i]+dt*(g*v[i]+s*odd+bias+(t<cueEnd?sensory[h+i]:0));
   }
  }
  // The same fixed clock opens every inter-ring edge at the instruction.
  if(n>1&&t>=gate)for(let k=0;k<6;k++){
   const [src,dst]=links[k],v=q[src],h=dst*N,g=w[10+k]*dt;
   for(let i=0;i<N;i++)b[h+i]+=g*v[i];
  }
  if(streams)for(const draw of streams)draw(a,b);
 }
 // The target first enters here. A fixed scale penalizes silent or diffuse answers.
 const dx=x/scale-Math.cos(e.target*rad),dy=y/scale-Math.sin(e.target*rad);
 const phase=Math.hypot(x,y)>1e-10?Math.atan2(y,x)/rad:null;
 const res={loss:.5*(dx*dx+dy*dy),phase,error:phase===null?90:Math.abs(wrap(phase-e.target)),mass};
 if(trace)res.frames=frames;
 if(!grad)return res;
 // Reverse-mode differentiation. K is symmetric; the shifted difference is odd.
 let du=vec(m),prev=vec(m);
 const dq=Array.from({length:n},()=>vec(N)),d=vec(w.length),dr=vec(N);
 function backRate(a,j,dr,to){
  const h=j*N;let norm=1,proj=0;
  for(let i=0;i<N;i++){const y=Math.max(0,a[h+i]);norm+=.0005*y*y;proj+=dr[i]*y*y}
  proj*=.0005/norm;
  for(let i=0;i<N;i++)to[h+i]+=2*Math.max(0,a[h+i])*(dr[i]-proj)/norm;
 }
 for(let i=0;i<N;i++)dr[i]=(dx*C[i]+dy*S[i])/scale;
 backRate(u[T],n-1,dr,du);
 for(let t=T-1;t>=0;t--){
  const q=z[t],sign=signAt(t);
  for(let j=0;j<n;j++){
   const h=N*j,v=q[j],g=w[2*j],s=oddGain(j,sign),l=dq[j];
   let dg=0,ds=0,db=0;
   for(let i=0;i<N;i++){
    const a=i>=15?i-15:i+165,b=i<165?i+15:i-165,err=dt*du[h+i];
    prev[h+i]=(1-dt)*du[h+i];
    dg+=err*v[i];ds+=.5*err*(v[a]-v[b]);db+=err;
    l[i]=g*err+s*dt*(du[h+b]-du[h+a]);
   }
   d[2*j]+=dg;d[2*j+1]+=ds;
   if((j===2||j===3)&&t>=gate&&!blind){
    d[14+j]+=db*e.rule;
    if(sign)d[16+j]+=db*sign;
   }
   if(sign&&j>=2)d[18+j]+=ds*sign;
  }
  // The same fixed clock opens every inter-ring edge at the instruction.
  if(n>1&&t>=gate)for(let k=0;k<6;k++){
   const [src,dst]=links[k],v=q[src],h=dst*N,g=w[10+k]*dt,l=dq[src];
   let dw=0;
   for(let i=0;i<N;i++){dw+=du[h+i]*v[i];l[i]+=g*du[h+i]}
   d[10+k]+=dt*dw;
  }
  for(let j=0;j<n;j++)backRate(u[t],j,blur(dq[j],dr),prev);
  const tmp=du;du=prev;prev=tmp;
 }
 res.gradient=Array.from(d);return res;
}
function metrics(trials){
 const mean=f=>trials.reduce((a,b)=>a+f(b),0)/trials.length;
 return {loss:mean(t=>t.loss),error:mean(t=>t.error),coverage:mean(t=>+(t.phase!=null)),
  hit:mean(t=>+(t.phase!=null&&t.error<=15)),mass:mean(t=>t.mass)};
}
function score(w,rows,options={}){
 const trials=rows.map(e=>run(w,e,options));
 return {...metrics(trials),trials};
}
const local=i=>i<10||i>=20; // Base gains and skews, plus the three conditional skews.
function intervene(params,mode,initial){
 const w=params.slice();
 for(let i=0;i<w.length;i++){
  if(mode==='reset'&&local(i))w[i]=initial[i];
  if(mode==='skew'&&local(i)&&(i%2||i>=20))w[i]=0;
  if(mode==='rule'&&i>=16)w[i]=0;
  if(mode==='cue'&&(i===16||i===17))w[i]=0;
  if(mode==='sign'&&i>=18)w[i]=0;
  if(mode==='lesion'&&i===14)w[i]=0;
 }
 return w;
}
function* session(task,seed=713,updates=48,data=dataset(task,seed),freeze=false,{scale=1200}={}){
 if(!Number.isInteger(seed)||seed<1||seed>2147483646||!Number.isInteger(updates)||updates<1||updates>160)throw Error('Invalid seed or update count.');
 const w=start(task,seed),m=vec(w.length),v=vec(w.length),history=[],rng1=rng(seed+167);
 const size=task==='steer_indep'?4:2,groups=task==='turn'?1:2;
 const order=Array.from({length:data.train.length/size},(_,i)=>i);
 function snapshot(step,loss){
  const {trials,...validation}=score(w,data.validation,{scale});
  const o={step,params:w.slice(),validation,batchLoss:loss};
  history.push(o);return o;
 }
 yield snapshot(0,null);
 let pos=order.length;
 for(let t=1;t<=updates;t++){
  const gradient=vec(w.length);let loss=0;
  for(let i=0;i<groups;i++){
   if(pos===order.length){
    for(let j=pos-1;j>0;j--){const k=Math.floor(rng1()*(j+1));[order[k],order[j]]=[order[j],order[k]]}
    pos=0;
   }
   const id=size*order[pos++];
   for(let k=0;k<size;k++){
    const y=run(w,data.train[id+k],{grad:true,scale});loss+=y.loss;
    for(let j=0;j<w.length;j++)gradient[j]+=y.gradient[j]/(groups*size);
   }
  }
  for(let i=0;i<w.length;i++){
   if(freeze&&local(i))continue;
   const a=gradient[i],gain=i<10&&i%2===0,bias=i>=16&&i<20;
   m[i]=.9*m[i]+.1*a;v[i]=.999*v[i]+.001*a*a;
   const rate=(bias ? .42 : gain ? .035 : .08)*(t<=updates*.65?1:.35);
   const s=rate*m[i]/(1-.9**t)/(Math.sqrt(v[i]/(1-.999**t))+1e-8);
   const high=gain?1.8:local(i)?1.5:bias?8:2;
   w[i]=Math.max(gain?.5:-high,Math.min(high,w[i]-s));
  }
  if(t%2===0||t===updates)yield snapshot(t,loss/(groups*size));
 }
 const baseline=score(history[0].params,data.test,{scale}),final=score(w,data.test,{scale});
 const control=score(intervene(w,w.length>2?'rule':'skew'),data.test,{scale});
 return {version:2,task,seed,updates,freeze,scale,history,baseline,final,control,data};
}
function train(...args){
 const g=session(...args);
 for(;;){const s=g.next();if(s.done)return s.value}
}
const api={tasks,fitTimes,testTimes,start,dataset,run,train,session,score,metrics,edges,intervene};
if(node)module.exports=api;else root.Plastic=api;
})(globalThis);
