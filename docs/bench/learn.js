'use strict';
(()=>{
const P=Plastic,$=s=>document.getElementById(s);
const pct=p=>+(100*p).toFixed(1)+'%',deg=n=>n==null?'—':+n.toFixed(2)+'°';
const configs={
 turn:['Rotate a memory.','A single ring sees a cue for 2 τ. Train its recurrent kernel to move the remembered direction by +60° by the end of the delay.'],
 select:['Which cue mattered?','Two rings store different directions. At 4 τ, after both cues vanish, an instruction selects A or B. Train the network to route the requested memory to the output.'],
 steer:['Can the circuit turn early?','The cue determines the turn. A always means +45° and B always means −45°. Jump to 4 τ to see how far both memories move before the instruction arrives.'],
 steer_indep:['Which memory, which way?','At 4 τ, two independent signals select A or B and a turn of +45° or −45°. Switch just the turn on a cue pair, then watch when the two responses diverge.']
};
let task,run,point=0,time=80,mode='network',trace,weights,sel=4,probe=0,source='',busy=false,timer=0,playing='',worker;
const solo=()=>task==='turn',independent=()=>task==='steer_indep',checkpoint=()=>run.history[point];
const groupSize=()=>solo()?1:independent()?4:2;
// Show each validation input once. The replay spans both validation deadlines.
const probes=()=>independent()?run.data.validation.filter(e=>e.readout===P.fitTimes[0]):run.data.validation;
const names=['Memory A','Memory B','Relay 1','Relay 2','Output'];
const turnText=sign=>sign===1?'+45°':'−45°';
const signed=n=>(n>0?'+':'')+deg(n);
function instruction(e,intervention){
 if(intervention==='rule')return 'No instruction';
 const cue=intervention==='cue'?'?':e.rule===1?'A':'B';
 if(intervention==='sign'||task==='select')return cue;
 return cue+' '+turnText(e.turn??e.rule);
}
function srange(id,val){let el=$(id);el.value=val;el.style.setProperty('--fill',(el.max?100*val/(+el.max||1):0)+'%')}
function curve(){
 const c=$('curve'),w=c.clientWidth,h=c.clientHeight,k=Math.min(2,devicePixelRatio||1);
 if(!w||!h||!run.history.length)return;
 c.width=w*k;c.height=h*k;const g=c.getContext('2d');g.scale(k,k);
 const hi=Math.max(60,Math.ceil(Math.max(...run.history.map(r=>r.validation.error))/20)*20);
 const x=i=>34+(w-46)*i/run.updates,y=v=>9+(hi-v)/hi*(h-36);
 g.font='12px system-ui';g.textAlign='right';
 for(let i=0;i<=3;i++){
  const r=hi*i/3;g.beginPath();g.moveTo(34,y(r));g.lineTo(w-12,y(r));g.strokeStyle='#293e55';g.stroke();g.fillStyle='#9db3c9';g.fillText(Math.round(r)+'°',28,y(r)+4)
 }
 g.textAlign='center';for(let i=0;i<=4;i++){const t=i*run.updates/4;g.fillText(t,x(t),h-6)}
 const path=new Path2D();run.history.forEach((p,i)=>{const a=x(p.step),b=y(p.validation.error);if(i)path.lineTo(a,b);else path.moveTo(a,b)});
 g.lineWidth=2;g.strokeStyle='#74ead7';g.stroke(path);
 path.lineTo(x(run.history.at(-1).step),y(0));path.lineTo(x(0),y(0));path.closePath();
 const grad=g.createLinearGradient(0,0,0,h);grad.addColorStop(0,'#75ebd547');grad.addColorStop(1,'#75ebd504');g.fillStyle=grad;g.fill(path);
 const p=checkpoint(),a=x(p.step),b=y(p.validation.error);
 g.beginPath();g.moveTo(a,5);g.lineTo(a,y(0));g.lineWidth=1;g.strokeStyle='#b6d2d3';g.stroke();
 g.fillStyle='#ffda7e';g.beginPath();g.arc(a,b,4.5,0,2*Math.PI);g.fill();
 c.setAttribute('aria-label','Validation error at update '+p.step+' is '+deg(p.validation.error));
}
function paint(){
 const e=trace.example,f=trace.frames[time],r=f.rings.at(-1);
 LearnVis.draw($('system'),{trace,at:time,mode,params:weights,edges:P.edges(weights),selected:sel,task});
 $('clockOut').textContent=f.t.toFixed(1)+' τ';srange('clockIn',time);
 $('phaseLabel').textContent=time<20?'Cue visible':solo()?'Memory delay':time<40?'Delay · links closed':time===40?'4 τ · gate opens':'Links open · '+trace.instruction;
 $('out').textContent='Output '+deg(r.phase)+(r.phase===null?'':' · '+deg(Math.abs(Bench.wrap(r.phase-e.target)))+' error');
 $('system').setAttribute('aria-label','Selected R'+(sel+1)+' at '+f.t.toFixed(1)+' tau. Phase '+deg(f.rings[sel].phase)+'. '+$('out').textContent)
}
function bars(){
 const init=run.history[0].params;
 for(const [i,button] of Array.from($('ringPicker').children).entries())button.setAttribute('aria-pressed',i===sel);
 const render=(i,label,limit)=>{
  const v=weights[i],end=v/limit*50,col=v>=0?'#80decc':'#f6a082',pos=50+init[i]/limit*50;
  return '<div class="wrow"><span>'+label+'</span><div class="rail"><i style="background:'+col+';left:'+Math.min(50,50+end)+'%;width:'+Math.abs(end)+'%"></i><b style="left:'+pos+'%"></b></div><output>'+v.toFixed(3)+'</output></div>'
 };
 const group=(title,rows)=>'<div class="wcol"><h3>'+title+'</h3>'+rows+'</div>';
 const j=sel*2;
 let rows=group('R'+(sel+1)+' · local kernel',render(j,'Gain',1.8)+render(j+1,'Skew',1.5));
 if(!solo()){
  const links=P.edges(weights);
  rows+=group('Memory to relay',links.slice(0,4).map(([a,b],i)=>render(i+10,'R'+(a+1)+' to R'+(b+1),2)).join(''));
  rows+=group('Output & cue',render(14,'R3 to R5',2)+render(15,'R4 to R5',2)+render(16,'Cue, R3',8)+render(17,'Cue, R4',8));
  if(independent())rows+=group('Turn sign',render(18,'Bias, R3',8)+render(19,'Bias, R4',8)+
   render(20,'Skew, R3',1.5)+render(21,'Skew, R4',1.5)+render(22,'Skew, R5',1.5));
 }
 $('weights').classList.toggle('four',independent());
 $('weights').innerHTML=rows;
 $('inspect').textContent=(solo()?'Skew moves activity around the ring.':independent()?'After 4 τ the turn sign multiplies the last five coefficients. The two memories keep their own learned skews.':'The cue instruction reaches both relays with separately learned weights.')+' '+($('probeMode').value==='none'?'Try an intervention and watch the output.':'Replay intervention active.')
}
function refresh(){
 const p=checkpoint();if(!p)return;
 const rows=probes(),e=rows[probe],probeMode=$('probeMode').value;
 weights=P.intervene(p.params,probeMode,run.history[0].params);
 const noise=independent()&&$('noise').checked ? .25 : 0;
 trace=P.run(weights,e,{trace:true,readout:8,noise});trace.example=e;
 trace.instruction=instruction(e,probeMode);
 $('probeLine').innerHTML='<span>Validation '+(solo()?'cue ':'pair ')+(Math.floor(probe/groupSize())+1)+' / '+rows.length/groupSize()+'</span><span>'+(solo()?'Cue ':'A ')+e.a+'°'+(solo()?'':' · B '+e.b+'°')+'</span>'+(solo()?'':'<span>Ask '+instruction(e)+'</span>')+'<b>Goal '+e.target+'°</b>';
 if(!solo()){
  const delta=(i,angle)=>{
   const phase=trace.frames[40].rings[i].phase;
   return phase===null?'—':signed(Bench.wrap(phase-angle));
  };
  $('drift').textContent='Drift at 4 τ · A '+delta(0,e.a)+' · B '+delta(1,e.b);
 }
 $('flip').textContent=e.rule===1?'Ask for B':'Ask for A';
 if(independent())$('reverse').textContent='Turn '+turnText(-e.turn);
 $('progress').textContent=p.step+' / '+run.updates+' updates';
 $('validation').textContent=deg(p.validation.error);$('hit').textContent=pct(p.validation.hit);
 $('point').max=run.history.length-1;srange('point',point);
 if(!busy)$('status').textContent=source+' · '+(run.freeze?'local kernels frozen':'all weights')+' · seed '+run.seed;
 paint();curve();bars()
}
function results(){
 const ok=!!run.final;
 const design=solo()?'new cue angles':independent()?'16 new pairs × 4 instructions × 3 unseen readout times':'new angles and separations, paired instructions';
 $('testTitle').textContent=ok?run.data.test.length+' trials · '+design+' · mean absolute error after '+run.updates+' updates.':'The test set stays closed until training finishes.';
 $('download').disabled=!ok;
 $('testScores').hidden=!ok;
 $('testScores').innerHTML=ok?[['Initial',run.baseline],['Trained',run.final],[solo()?'Skew removed':'Instruction removed',run.control]].map(([l,s])=>'<div>'+l+'<strong>'+deg(s.error)+'</strong><small>'+pct(s.hit)+' within 15°</small></div>').join(''):'';
 $('nextTest').textContent=ok?(solo()?'An integer cell shift of the input rotates every ring state by construction. This task illustrates drift at a fixed delay.':independent()?'Training and validation used 6.5 and 7.5 τ. The table shows the final noiseless test error for each query and readout.':'Keep the seed fixed and repeat with local kernels frozen. Which part of the task still works when only links and instruction weights can adapt?'):'';
 $('breakdown').replaceChildren();
 if(ok&&independent()){
  const rows=P.testTimes.map(t=>{
   const cells=run.data.test.slice(0,4).map(query=>{
    const trials=run.final.trials.filter((_,i)=>{
     const e=run.data.test[i];
     return e.readout===t&&e.rule===query.rule&&e.turn===query.turn;
    });
    return '<td>'+deg(P.metrics(trials).error)+'</td>';
   });
   return '<tr><th scope="row">'+t+' τ</th>'+cells.join('')+'</tr>';
  });
  const headings=run.data.test.slice(0,4).map(e=>'<th scope="col">'+instruction(e)+'</th>');
  $('breakdown').innerHTML='<table><thead><tr><th scope="col">Time</th>'+headings.join('')+'</tr></thead><tbody>'+rows.join('')+'</tbody></table>';
 }
}
function stop(){
 clearInterval(timer);playing='';$('updates').textContent='Watch learning';$('trial').textContent='Play trial'
}
function display(r,label){
 stop();run=r;source=label;task=run.task;$('task').value=task;$('title').textContent=configs[task][0];$('goal').textContent=configs[task][1];
 $('flip').hidden=solo();$('sample').textContent=solo()?'Next cue':'Next pair';$('init').value=run.seed;
 $('timing').hidden=$('ringPicker').hidden=solo();
 $('reverse').hidden=$('noiseLabel').hidden=!independent();$('noise').checked=false;
 $('probeMode').value='none';
 for(const opt of $('probeMode').options){
  const hidden=['cue','sign'].includes(opt.value)?!independent():solo()&&['rule','lesion'].includes(opt.value);
  opt.hidden=opt.disabled=hidden;
 }
 $('freeze').value=run.freeze?'1':'0';
 point=run.history.length-1;probe=solo()?0:groupSize();sel=solo()?0:2;time=80;
 results();refresh()
}
function reference(){display(learnedExamples.find(t=>t.task===$('task').value),'Reference fit')}
function play(which){
 const prior=playing;stop();if(prior===which)return;
 playing=which;$(which).textContent='Pause';
 if(which==='trial'){
  if(time===80)time=0;paint();
  timer=setInterval(()=>{time++;paint();if(time>=80)stop()},65)
 }else{
  if(point===run.history.length-1)point=0;refresh();
  timer=setInterval(()=>{point++;refresh();if(point>=run.history.length-1)stop()},245)
 }
}
$('updates').onclick=()=>play('updates');$('trial').onclick=()=>play('trial');
$('task').onchange=reference;$('resetLab').onclick=reference;
$('clockIn').oninput=()=>{stop();time=+$('clockIn').value;paint()};
$('point').oninput=()=>{stop();point=+$('point').value;refresh()};
// A+, A−, B+, B− are consecutive. Toggle just the requested bit.
$('flip').onclick=()=>{probe^=(independent()?2:1);refresh()};
$('reverse').onclick=()=>{probe^=1;refresh()};
$('sample').onclick=()=>{probe=(probe+groupSize())%probes().length;refresh()};
$('gate').onclick=()=>{stop();time=40;paint()};
$('noise').onchange=refresh;
names.forEach((name,i)=>{
 const button=document.createElement('button');button.textContent=name;
 button.onclick=()=>{sel=i;paint();bars()};
 $('ringPicker').append(button);
});
$('probeMode').onchange=refresh;
$('curve').onclick=e=>{
 if(busy)return;stop();
 const box=$('curve').getBoundingClientRect();
 point=Math.max(0,Math.min(run.history.length-1,Math.round((e.clientX-box.left-34)/(box.width-46)*(run.history.length-1))));refresh()
};
for(const k of ['network','map'])$(k).onclick=()=>{
 mode=k;for(const v of ['network','map'])$(v).setAttribute('aria-pressed',v===mode);paint()
};
$('system').onclick=e=>{
 const c=$('system'),box=c.getBoundingClientRect(),x=e.clientX-box.left,y=e.clientY-box.top;
 const j=LearnVis.pick(c,x,y),at=LearnVis.pickTime(c,x,y);
 if(j>=0)sel=j;if(at>=0){stop();time=at}paint();bars()
};
function lock(v){
 busy=v;for(const id of ['task','resetLab','freeze','init','fresh','point','updates'])$(id).disabled=v;
 $('train').textContent=v?'Stop training':'Train circuit'
}
let lastFit=null,token=0;
function cancel(){
 token++;if(worker)worker.terminate();worker=null;lock(false);
 if(lastFit)display(lastFit.run,lastFit.source);
}
function fit(){
 if(busy){cancel();return}
 const seed=+$('init').value,updates=48,freeze=$('freeze').value==='1';
 if(!Number.isInteger(seed)||seed<1||seed>2147483646){$('status').textContent='Enter a seed between 1 and 2147483646.';return}
 stop();const id=++token;lastFit={run,source};lock(true);
 const t=performance.now();$('status').textContent='Starting optimizer…';
 $('download').disabled=true;
 function checkpointStep(p){
  if(id!==token)return;
  if(p.step===0){
   run={task,seed,freeze,updates,history:[p],data:P.dataset(task,seed)};
   $('probeMode').value='none';point=0;results()
  }else{run.history.push(p);point=run.history.length-1}
  const count=freeze?(solo()?0:independent()?10:8):p.params.length;
  $('status').textContent=p.step===updates?'Evaluating the final circuit…':'Fitting '+count+' coefficients · seed '+seed;
  refresh()
 }
 function finish(r,error){
  if(id!==token)return;
  if(error){cancel();$('status').textContent=error;return}
  if(worker)worker.terminate();worker=null;lock(false);run=r;point=r.history.length-1;
  source='Trained in '+((performance.now()-t)/1000).toFixed(1)+' s';
  results();refresh()
 }
 function fallback(){
  if(worker)worker.terminate();worker=null;
  const g=P.session(task,seed,updates,undefined,freeze);
  function step(){if(id!==token)return;try{const s=g.next();if(s.done)finish(s.value);else{checkpointStep(s.value);setTimeout(step,1)}}catch(e){finish(null,e.message)}}
  step()
 }
 try{
  worker=new Worker('learn-worker.js');
  worker.onmessage=({data})=>data.checkpoint?checkpointStep(data.checkpoint):finish(data.report,data.error);
  worker.onerror=e=>{e.preventDefault();fallback()};worker.postMessage({task,seed,updates,freeze})
 }catch(e){fallback()}
}
$('fresh').onclick=()=>{$('init').value=1+Math.floor(2147483646*Math.random());$('init').focus()};
$('train').onclick=fit;
$('download').onclick=()=>{
 const link=document.createElement('a');
 link.href=URL.createObjectURL(new Blob([JSON.stringify(run,null,2)],{type:'application/json'}));
 link.download='circuit-'+task+'-'+run.seed+(run.freeze?'-frozen':'')+'.json';link.click();setTimeout(()=>URL.revokeObjectURL(link.href),4000)
};
addEventListener('resize',()=>{paint();curve()});
document.addEventListener('visibilitychange',()=>{if(document.hidden)stop()});
const requested=location.hash.slice(1);
if(configs[requested]&&Object.hasOwn(configs,requested))$('task').value=requested;
reference();
})();
