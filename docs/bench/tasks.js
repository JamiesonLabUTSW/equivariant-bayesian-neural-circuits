'use strict';
(()=>{
const $=id=>document.getElementById(id),R=Readout,B=Bench;
const angle=a=>a==null?'—':a.toFixed(1)+'°',pct=p=>(100*p).toFixed(1).replace(/\.0$/,'')+'%';
const color=['#77ebd5','#ffae83'],gold='#ffdc84',pi=Math.PI;
const query=new URLSearchParams(location.hash.slice(1));
let trial=Math.max(0,Math.min(23,parseInt(query.get('trial'),10)||0));
let report=referenceStudy,gateTask=query.get('view')==='gate',uniformArm=query.get('control')==='uniform',runs=[],idx=R.readIndex,anim=0;
let busy=false,source='Reference fit',worker=null;
const ring=(id,k)=>{
 const canvas=$(id),size=canvas.clientWidth;
 if(size<1)return;
 const dpr=Math.min(2,devicePixelRatio||1),dim=Math.round(size*dpr);
 if(canvas.width!==dim||canvas.height!==dim){canvas.width=dim;canvas.height=dim}
 const g=canvas.getContext('2d'),scale=dim/360;
 g.setTransform(scale,0,0,scale,dim/2,dim/2);
 g.clearRect(-180,-180,360,360);
 const col=color[k],f=runs[k].frames[idx],s=f.rings[0],p=R.predict(report.weights,s.rate);
 const a=report.rows[trial].angle,visible=idx<120||idx===R.readIndex;
 const point=(deg,r)=>[Math.cos(deg*pi/180)*r,-Math.sin(deg*pi/180)*r];
 function line(from,to,c,w=1){
  g.beginPath();g.moveTo(...from);g.lineTo(...to);g.strokeStyle=c;g.lineWidth=w;g.stroke();
 }
 function arc(r,c,w=1,lo=0,hi=2*pi){g.beginPath();g.arc(0,0,r,lo,hi);g.strokeStyle=c;g.lineWidth=w;g.stroke()}
 function label(x,y,t,c,h,bold=false){
  g.font=(bold?'600 ':'')+h+'px system-ui, sans-serif';g.fillStyle=c;g.textAlign='center';g.textBaseline='middle';g.fillText(t,x,y);
 }
 if(gateTask){
  for(let j=0;j<4;j++){
   const letter=j%2?'B':'A',on=p.gate===letter;
   arc(153,on?col+'50':'#24374b',18,-(j+1)*pi/2+.025,-j*pi/2-.025);
   label(...point(45+j*90,153),letter,on?col:'#b4c5dc',size<240?20:15,true)
  }
 }
 for(let r of [71,94,117,140]) arc(r,'#2a4156',.9);
 for(let i=0;i<360;i+=5){
  if(i%30===0)line(point(i,70),point(i,139),'#253c50');
  line(point(i,140),point(i,i%30===0?148:144),i%30===0?'#a9bbd2':'#53687d',1)
 }
 if(!gateTask){
  for(const a of [0,90,180,-90]) label(...point(a,a===180?159:161),a+'°','#a9bfd4',size<220?17:14)
 }
 // Fixed logarithmic gain allows comparison across time and between arms.
 function end(i){return point(B.X[i],71+Math.min(65,65*Math.log1p(s.rate[i])/Math.log(83.15)))}
 g.beginPath();
 for(let i=0;i<B.N;i++)i?g.lineTo(...end(i)):g.moveTo(...end(i));
 g.closePath();g.fillStyle=col+'1c';g.fill();
 g.lineWidth=1.4;g.strokeStyle=col;g.stroke();
 for(let i=0;i<B.N;i++)line(point(B.X[i],71),end(i),col+'bb',1.4);
 arc(69,col+'78',1.3);
 if(visible){
  g.setLineDash([4,4]);line(point(a,70),point(a,146),gold,1.7);g.setLineDash([]);
  g.save();g.translate(...point(a,141));g.rotate(pi/4);g.fillStyle=gold;g.fillRect(-4.5,-4.5,9,9);g.restore()
 }
 if(!gateTask&&p.angle!=null){
  line(point(p.angle,57),point(p.angle,127),col,2.5);
  g.beginPath();g.arc(...point(p.angle,127),4.5,0,2*pi);g.shadowColor=col;g.shadowBlur=9;g.fillStyle=col;g.fill();g.shadowBlur=0;
 }
 const gradient=g.createRadialGradient(0,0,1,0,0,60);gradient.addColorStop(0,col+'13');gradient.addColorStop(1,'#0e1c2d00');
 g.fillStyle=gradient;g.fillRect(-60,-60,120,120);
 const val=gateTask?(p.gate||'—'):angle(p.angle);
 label(0,-6,val,col,gateTask?43:val.length>6?25:29,true);
 label(0,21,gateTask?'GATE':'ESTIMATE','#b2c4da',size<230?15:12);
 $(k?'offResult':'onResult').textContent=idx===R.readIndex?
  (gateTask?(p.gate==null?'No choice':p.gate===R.gate(a)?'Correct':'Incorrect'):(p.angle==null?'No direction':angle(R.evaluate(p,a).error)+' error')):
  'Mass '+Math.round(s.mass);
 canvas.setAttribute('aria-label',(k?'Feedback cut':'Intact')+' estimate '+val+' at '+f.t.toFixed(2)+' tau');
};
function paint(){
 if(!runs.length)return;
 const row=report.rows[trial],reveal=idx===R.readIndex;
 $('scrub').value=idx;$('scrub').style.setProperty('--fill',100*idx/R.readIndex+'%');
 $('now').textContent=(idx*B.h).toFixed(2)+' τ';
 $('cueLabel').textContent=idx>=120&&!reveal?'Cue hidden':(gateTask?'Gate '+row.targetGate+' · ':'Cue ')+row.angle+'°';
 $('stageText').textContent=idx<120?'Encoding · identical input':reveal?'Final readout · cue revealed':'Retention · no sensory input';
 $('playTask').textContent=anim?'Pause':reveal?'Replay':'Play';
 ring('onRing',0);ring('offRing',1)
}
function pause(){if(anim)cancelAnimationFrame(anim);anim=0}
function play(){
 if(anim){pause();paint();return}
 if(idx>=R.readIndex)idx=0;
 let start=performance.now(),first=idx;
 function step(t){
  const next=Math.min(R.readIndex,first+Math.floor(Math.max(0,t-start)/25));
  anim=next===R.readIndex?0:requestAnimationFrame(step);
  if(next!==idx){idx=next;paint()}
 }
 anim=requestAnimationFrame(step);paint()
}
function select(i){
 pause();trial=(i+24)%24;idx=R.readIndex;
 const row=report.rows[trial];
 runs=[R.sim(row,report.noise,false),uniformArm?R.simUniform(row,report.noise):R.sim(row,report.noise,true)];
 $('counter').textContent='Trial '+(trial+1)+' / 24';
 $('dots').querySelectorAll('button').forEach((btn,k)=>btn.setAttribute('aria-pressed',k===trial));
 $('exploreTrial').href='index.html#task=recall&seed='+report.seed+'&noise='+report.noise+'&trial='+trial+'&view='+(gateTask?'gate':'direction')+(uniformArm?'&control=uniform':'');
 paint();
}
const names={intact:'Trained · intact',cut:'Same weights · feedback off',uniform:'Same weights · activity-matched uniform drive',refit:'Unconstrained ridge refit · feedback off',equivariant:'SO(2)-equivariant Fourier ridge · feedback off',phase:'Population vector · intact',offPhase:'Population vector · feedback off',uniformPhase:'Population vector · uniform drive',blank:'Constant guess'};
function renderIrreps(){
 const el=$('irrepPanel'),ir=report.irreps;
 if(!el||!ir){if(el)el.replaceChildren();return}
 const pct0=x=>Math.round(100*Math.max(0,x))+'%';
 const bar=(label,k1,k2,hint)=>`<div class="irrepRow"><div class="irrepHead"><strong>${label}</strong><span>${hint}</span></div><div class="irrepBars"><span>k=1 dipole <b>${k1.toFixed(2)}</b></span><div class="track"><i style="width:${pct0(k1)}"></i></div><span>k=2 quadrupole <b>${k2.toFixed(2)}</b></span><div class="track k2"><i style="width:${pct0(k2)}"></i></div></div></div>`;
 el.innerHTML=`<div class="irrepTitle"><h3>Peter–Weyl harmonic spectrum (SO(2) irreps)</h3><span>Direction weights use <b>${pct0(ir.weights.direction.k1)}</b> k=1; Gate XOR weights use <b>${pct0(ir.weights.gate.k2)}</b> k=2</span></div><div class="irrepGrid">${bar('Intact ring',ir.alignment.intact.k1,ir.alignment.intact.k2,'Both k=1 & k=2 preserved')}${bar('Feedback off',ir.alignment.cut.k1,ir.alignment.cut.k2,'k=2 decays ~3× harder → gate fails first')}${bar('Uniform drive (activity-matched)',ir.alignment.uniform.k1,ir.alignment.uniform.k2,'Flat k=0 noise wipes out both irreps')}</div>`;
}
function showReport(){
 const s=report.scores,metric=t=>gateTask?pct(t.accuracy):t.error.toFixed(2)+'°';
 const armKey=uniformArm&&s.uniform?'uniform':'cut';
 $('recall').setAttribute('aria-pressed',!gateTask);$('choose').setAttribute('aria-pressed',gateTask);
 $('armCut').setAttribute('aria-pressed',!uniformArm);$('armUniform').setAttribute('aria-pressed',uniformArm);
 $('offTitle').innerHTML='<i></i>'+(uniformArm?'Uniform drive (activity-matched)':'Feedback off at 6 τ');
 $('sOffLabel').textContent=uniformArm?'Uniform drive':'Feedback off';
 $('pointerKey').hidden=gateTask;$('quadKey').hidden=!gateTask;
 $('mission').textContent=gateTask?'The light vanishes at 6 τ. Can the ring select the right gate from memory? Opposite quadrants share a gate (a k=2 quadrupole rule).':'A cue disappears at 6 τ. Can a trained readout recover its direction six time constants later?';
 document.querySelector('h1').textContent=gateTask?'Which gate opens?':'Where was the light?';
 $('sOn').textContent=metric(s.intact);$('sOff').textContent=metric(s[armKey]);
 $('scored').textContent=(gateTask?'Gate accuracy · higher is better.':'Mean angular error · lower is better.')+' Both use the same weights.';
 $('dots').replaceChildren();
 report.rows.forEach((row,i)=>{
  const btn=document.createElement('button'),other=row[armKey]||row.cut;
  const txt=[row.intact,other].map(p=>gateTask?(p.gate==null?'undefined':p.correct?'correct':'incorrect'):p.angle==null?'undefined':angle(p.error));
  btn.title='Trial '+(i+1)+' · intact '+txt[0]+' · '+(uniformArm?'uniform ':'feedback off ')+txt[1];btn.setAttribute('aria-label',btn.title);
  [row.intact,other].forEach((p,k)=>{
   const el=document.createElement('i'),q=gateTask?p.correct:Math.max(0,1-p.error/90);
   el.style.background=color[k];el.style.opacity=.12+.88*q;btn.append(el)
  });
  btn.onclick=()=>select(i);$('dots').append(btn)
 });
 $('dotsKey').textContent='Pick a trial. Top is intact, bottom is '+(uniformArm?'activity-matched uniform drive.':'feedback off.')+' Brighter means '+(gateTask?'a correct choice.':'less error, fading to 90°.');
 $('scoreBody').replaceChildren();
 for(const [key,name] of Object.entries(names)){
  const m=s[key];if(!m)continue;
  const row=document.createElement('tr');
  [name,m.error.toFixed(2)+'°',pct(m.accuracy),pct(m.angleCoverage),pct(m.gateCoverage)].forEach((v,i)=>{
   const el=document.createElement(i?'td':'th');el.textContent=v;row.append(el)
  });$('scoreBody').append(row)
 }
 if(gateTask){
  const drop=100*(s.intact.accuracy-s[armKey].accuracy);
  $('finding').textContent=(Math.abs(drop)<.1?'Gate accuracy matched across both conditions.':(uniformArm?'Activity-matched uniform drive':'Switching off feedback')+(drop>0?' reduced ':' increased ')+'gate accuracy by '+Math.abs(drop).toFixed(1)+' percentage points ('+pct(s.intact.accuracy)+' → '+pct(s[armKey].accuracy)+').')+(report.noise===0?' With noise off, passive decay preserves direction and quadrant symmetry.':' Opposite quadrants rely on the k=2 harmonic, which decays faster than k=1 under noise.');
 }else{
  const d=s[armKey].error-s.intact.error;
  $('finding').textContent=(Math.abs(d)<.01?'Mean errors differed by less than 0.01°.':(uniformArm?'Replacing spatial recurrence with activity-matched uniform drive':'Switching off feedback')+(d>0?' increased':' reduced')+' mean error by '+Math.abs(d).toFixed(2)+'°.')+(report.noise===0?' With noise off, a fading signal can still preserve direction.':' Notice that matching total activity with flat excitation erases the memory ('+s.uniform.error.toFixed(1)+'°), whereas SO(2)-equivariant Fourier ridge cuts interrupted-refit error from '+s.refit.error.toFixed(1)+'° to '+s.equivariant.error.toFixed(1)+'°.');
 }
 $('activity').textContent='Mean summed rate at 12 τ: '+report.meanMass.toFixed(1)+' intact · '+report.meanOffMass.toFixed(2)+' feedback off'+(report.meanUniformMass!=null?' · '+report.meanUniformMass.toFixed(1)+' uniform drive (matched to '+Math.abs(100*(report.meanUniformMass-report.meanMass)/Math.max(1,report.meanMass)).toFixed(1)+'%).':'.');
 renderIrreps();
 $('statusText').textContent=source+' · noise '+report.noise+' · seed '+report.seed;
 select(trial)
}
$('playTask').onclick=play;
$('scrub').oninput=()=>{pause();idx=+$('scrub').value;paint()};
$('next').onclick=()=>select(trial+1);$('previous').onclick=()=>select(trial-1);
$('recall').onclick=()=>{gateTask=false;showReport()};$('choose').onclick=()=>{gateTask=true;showReport()};
$('armCut').onclick=()=>{uniformArm=false;showReport()};$('armUniform').onclick=()=>{uniformArm=true;showReport()};
$('randomSeed').onclick=()=>{$('taskSeed').value=1+Math.floor(Math.random()*2147483646);$('taskSeed').focus()};
$('report').onclick=()=>{
 const link=document.createElement('a');
 link.href=URL.createObjectURL(new Blob([JSON.stringify(report,null,2)],{type:'application/json'}));
 link.download='circuit-readout-'+report.seed+'-F'+report.noise+'.json';link.click();setTimeout(()=>URL.revokeObjectURL(link.href),4000)
};
function setBusy(flag){
 busy=flag;
 for(const id of ['trainTask','noise','taskSeed','randomSeed','choose','recall','report'])$(id).disabled=flag;
 $('progress').hidden=!flag;$('trainTask').textContent=flag?'Training…':'Train & test'
}
function train(){
 if(busy)return;
 const seed=+$('taskSeed').value,noise=+$('noise').value;
 if(!Number.isInteger(seed)||seed<1||seed>2147483646){$('statusText').textContent='Choose a whole seed from 1 to 2147483646.';return}
 setBusy(true);$('progress').value=0;pause();paint();
 const t=performance.now();
 function update({stage,done,total}){
  $('progress').value=(stage==='train'?0:24)+done;
  $('statusText').textContent=(stage==='train'?'Training':'Testing')+' '+done+' / '+total+' · previous scores visible';
  $('trainTask').textContent=stage==='train'?'Training…':'Testing…'
 }
 function finish(r,err){
  if(worker)worker.terminate();worker=null;setBusy(false);
  if(err){$('statusText').textContent='Run failed. '+err;return}
  report=r;source='Fitted here in '+((performance.now()-t)/1000).toFixed(1)+' s';
  showReport();
  if(!matchMedia('(prefers-reduced-motion: reduce)').matches)play();
 }
 function local(){
  if(worker)worker.terminate();worker=null;
  const it=R.study(seed,noise);
  function step(){try{const s=it.next();if(s.done){finish(s.value);return}update(s.value);setTimeout(step,0)}catch(e){finish(null,e.message)}}
  step()
 }
 $('statusText').textContent='Starting local fit…';
 try{
  worker=new Worker('task-worker.js');
  worker.onmessage=({data})=>data.progress?update(data.progress):finish(data.report,data.error);
  worker.onerror=e=>{e.preventDefault();local()};
  worker.postMessage({seed,noise})
 }catch(e){local()}
}
$('trainTask').onclick=train;
$('taskSeed').value=report.seed;$('noise').value=report.noise;
showReport();
if(query.has('seed')&&query.has('noise')&&(Number(query.get('seed'))!==report.seed||Number(query.get('noise'))!==report.noise)){
 $('taskSeed').value=query.get('seed');$('noise').value=query.get('noise');
 if($('noise').value!=='')train()
}
addEventListener('resize',paint);
document.addEventListener('visibilitychange',()=>{if(document.hidden){pause();paint()}});
})();
