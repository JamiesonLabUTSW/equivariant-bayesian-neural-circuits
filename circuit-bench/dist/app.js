'use strict';
let run=null,base=null,response=null,measurements=null,costMs=0,localCompute=false,version=0,busy=false,epoch=0,view='spatial',yaw=-.14,tilt=.46,zoom=1,probe=0,idx=155,
 playing=!matchMedia('(prefers-reduced-motion: reduce)').matches,results=[],savedOK=true;
const descriptions={
 robust:'Silence one of four parallel relays. How much of the disturbance reaches the final ring?',
 hub:'Wave-2 Exp 4: A 4-ring Star4 hub couples R1 reciprocally to three peripheral rings (3 undirected edges). Compare against a 1D chain or lesion the hub.',
 sensory:'Wave-2 Exp 6A: Operating strictly below the persistent-attractor threshold (g = 0.65 < gc) restores a 41% radial evidence drop under 150° cue conflict.',
 pursuit:'The last ring turns an observer toward a moving target. Does feedback help or cause overshoot?',
 step:'When the cue jumps at 5 τ, how long does the last ring retain its old position?',
 aligned:'Two input splits give one total drive. Can the ring tell them apart?',
 sweep:'How far does the last population fall behind a moving target?',
 hold:'The sensor goes silent at 6 τ. Does the activity bump persist?',
 pulse:'What happens when a changing cue competes with a global rhythm?',
 conflict:'The sensor and prior disagree. Which one pulls the decoded angle further?'
};
const presets={
 robust:{count:6,wiring:'fork',world:'step',split:.9,drive:0},
 hub:{count:4,wiring:'custom',world:'step',split:.9,drive:0,recurrent:.72,connections:[[0,1,.85,.2],[1,0,.45,.2],[0,2,.85,.2],[2,0,.45,.2],[0,3,.85,.2],[3,0,.45,.2]]},
 sensory:{count:1,wiring:'chain',world:'conflict',angle:150,split:.5,recurrent:.65,drive:0,noise:.35},
 pursuit:{count:2,prior:false,split:.95,angle:100,recurrent:.95,drive:0,link:1.1,motor:.65},step:{},aligned:{angle:0,split:.5,count:1,drive:0},sweep:{angle:108,wiring:'fan',split:.9,count:3},
 hold:{angle:62,prior:false,split:.95,count:2,recurrent:1.45},pulse:{drive:.72,freq:.25,wiring:'loop',count:3},
 conflict:{angle:95,split:.58,wiring:'parallel',count:2}
};
const knobs=[
 ['motorKnobs','motor','Motor gain',.05,''],['inputKnobs','angle','Cue angle',1,'°'],['inputKnobs','split','Sensor share',.01,''],
 ['inputKnobs','delay','Signal delay',.01,' τ'],['driveKnobs','drive','Amplitude',.01,''],
 ['driveKnobs','freq','Frequency',.05,' /τ'],['localKnobs','link','Coupling',.05,''],
 ['localKnobs','recurrent','Recurrence',.01,''],['localKnobs','noise','Noise factor',.01,'']
];
for(const [group,k,title,step,unit] of knobs){
 const [lo,hi]=B.bounds[k];$(group).insertAdjacentHTML('beforeend','<div class="knob"><label for="'+k+'" class="pair">'+title+'<output id="'+k+'Val"></output></label><input type="range" data-conf id="'+k+'" min="'+lo+'" max="'+hi+'" step="'+step+'"></div>');
}
const fields=[...document.querySelectorAll('[data-conf]')];
function fill(el){el.style.setProperty('--fill',100*(+el.value-Number(el.min))/(Number(el.max)-Number(el.min))+'%')}
function knobsUpdate(){
 for(const [,k,,step,unit] of knobs){$(k+'Val').textContent=fmt(+$(k).value,step===1?0:2)+unit;fill($(k))}
 $('angle').disabled=$('preset').value==='aligned';if(run)for(const id of ['link','delay'])$(id).disabled=['custom','parallel'].includes(run.c.wiring)||run.c.count<2;
}
function readConfig(){
 const c={...run.c};
 for(const el of fields)c[el.id]=el.type==='checkbox'?el.checked:el.id==='wiring'?el.value:+el.value;
 if(c.count<c.lesion)c.lesion=0;
 if(c.count<run.c.count){
  if(c.events.some(e=>e.ring>=c.count))throw Error('Clear events on removed populations before decreasing the ring count.');
  c.connections=c.connections.filter(e=>e[0]<c.count&&e[1]<c.count);
 }
 return B.config(c)
}
function setConfig(c){
 const curPreset=$('preset').value;
 if(!(curPreset==='robust'&&c.world==='step')&&!(curPreset==='hub'&&c.wiring==='custom'&&c.count===4)&&!(curPreset==='sensory'&&c.world==='conflict'))$('preset').value=c.world;
 $('motorKnobs').hidden=c.world!=='pursuit';
 const arenaTab=[...document.querySelectorAll('[data-view]')].find(b=>b.dataset.view==='arena');
 arenaTab.hidden=c.world!=='pursuit';
 probe=Math.min(probe,c.count-1);
 $('lesion').innerHTML='<option value="0">None</option>'+ringOptions(c.count);
 for(const el of fields){if(el.type==='checkbox')el.checked=c[el.id];else el.value=c[el.id]}
 $('probe').innerHTML=Array.from({length:c.count},(_,i)=>'<option value="'+i+'">Probe R'+(i+1)+'</option>').join('');
 $('probe').value=probe;$('question').textContent=descriptions[$('preset').value];knobsUpdate();
 for(const id of ['link','delay'])$(id).disabled=c.wiring==='custom'||c.wiring==='parallel'||c.count<2;
 if(view==='arena'&&arenaTab.hidden)switchView('spatial');
}
function chooseProbe(j){if(run&&j>=0&&j<run.c.count){probe=j;$('probe').value=j;updateLabels();paint()}}
function signed(x,p=2){return x==null?'—':(x>0?'+':'')+fmt(x,p)}
function updateLabels(){
 const c=run.c,reg=B.regime(c,continuumMode);
 $('tag').textContent=c.count*B.N+' units  /  '+(c.count===1?'single ring':c.wiring==='fan'?'fan-out':c.wiring)+'  /  '+run.edges.length+(run.edges.length===1?' link':' links');
 const badge=$('regimeBadge');
 if(badge){badge.textContent=reg.label+' · g='+fmt(c.recurrent,2)+(continuumMode?' · Δθ=2°':'');badge.className='regimeBadge '+reg.state}
 const legend=c.count<=6?Array.from({length:c.count},(_,j)=>j):[...new Set([0,probe,c.count-1])];
 $('traces').innerHTML='<span style="color:#a5b3c7">Target</span>'+legend.map(i=>'<span style="color:'+palette[i]+'">R'+(i+1)+'</span>').join('')+
  (base&&base.run.c.count>probe?'<span style="color:#f2cf62">Pinned R'+(probe+1)+'</span>':'');
 $('pin').textContent=base?'Unpin':'Pin baseline';$('comparison').hidden=!base;
 if(base){
  const same=base.run.c.count===run.c.count&&base.run.c.seed===run.c.seed;
  if(same&&base.run!==run&&!response)response=Responses.response(base.run,run);
  $('comparison').textContent=same?'Rate difference (RMS)  '+fmt(response?.rms||0,5)+' · same seed':'Use equal ring counts and seeds for a paired response.';
 }else response=null;
 $('bookCount').textContent=results.length;
 $('eventList').hidden=!c.events.length;
 $('eventList').textContent=c.events.map(eventText).join('  •  ');
 $('lastRing').textContent='R'+c.count;
 const m=measurements;
 const d=base?Measures.score(base.run.c===c?run:base.run):null;
 $('dashboard').innerHTML=statList([['Task loss',fmt(m.loss)+'°'],['Coverage',fmt(100*m.coverage)+'%'],['Total activity',fmt(m.totalActivity,0)],d&&d.loss!=null&&base.run.c.world===c.world?['Loss change',signed(m.loss-d.loss)+'°']:['Output order',fmt(m.order,3)]]);
 $('follow').textContent=response&&run.c.events.length?(response.pre>1e-7?'The runs differ before the intervention. Reset the control before attributing the change to this disturbance.':response.reached===0?'No ring crossed 1 RMS. Check whether the targeted ring had an incoming signal.':'Compare against a different onset or reroute the same drive around the targeted ring. Check the undisturbed network too.'):Measures.suggest(c,m);
 $('perf').textContent=fmt(costMs,0)+' ms '+(continuumMode?'continuum Δθ=2°':strictMode?'reference':'fast')+' solver · '+(localCompute?'local':'worker')+' · '+B.L+' samples · seed '+c.seed;
}
function showMessage(s=''){$('message').hidden=!s;$('message').textContent=s}
function lock(flag){
 busy=flag;for(const el of fields)el.disabled=flag;if(!flag&&run)knobsUpdate();
 for(const id of ['preset','reset','strict','continuum','challenge','pin','edit','disturb','quickDisturb','compare','export','book'])$(id).disabled=flag;
}
function accept(result){
 run=result.result;run.strict=strictMode;run.continuum=continuumMode;measurements=Measures.score(run);epoch++;response=null;costMs=result.ms;localCompute=!!result.local;
 setConfig(run.c);updateLabels();paint()
}
async function compute(c){
 const id=++version;lock(true);showMessage('Simulating '+c.count+' populations…');
 try{
  const solved=await Jobs.compute(c,strictMode,continuumMode);
  if(id!==version)return false;
  showMessage();accept(solved);return true
 }catch(e){if(id===version){showMessage(e.message);if(run)setConfig(run.c)}return false}
 finally{if(id===version)lock(false)}
}
async function refresh(c){
 const cfg=B.config(c);
 if(run&&run.strict===strictMode&&!!run.continuum===continuumMode&&JSON.stringify(run.c)===JSON.stringify(cfg)&&!busy){setConfig(cfg);updateLabels();paint();return true}
 return compute(cfg)
}
async function restore(clearHash=false){
 if(clearHash&&location.hash)history.replaceState(null,'',location.pathname+location.search);
 const choice=$('preset').value;base=null;response=null;epoch++;probe=0;idx=155;
 const preset=presets[choice]||{};
 const next=B.config({world:preset.world||choice,...preset});
 if(await refresh(next)){
  if(next.world==='pursuit')switchView('arena');else if(view==='impact'||view==='arena')switchView('spatial');
  if(choice==='robust')chooseProbe(1)
 }
}
function windowBounds(){
 const span=Math.round(+$('window').value/B.h),s=clamp(idx-Math.floor(span/2),0,B.L-1-span);
 return [s,s+span]
}
function statList(entries){return entries.map(([label,value])=>'<div class="stat">'+label+'<strong>'+value+'</strong></div>').join('')}

let statsCache=null,statId='',lastPanel='';
function paint(){
 if(!run)return;
 $('time').value=idx;fill($('time'));$('clock').textContent=fmt(idx*B.h,2)+' τ';$('play').textContent=playing?'Ⅱ':'▶';
 const f=run.frames[idx],r=f.rings[probe],bounds=windowBounds();
 const {g,w,h}=prep('scene');
 if(view==='spatial')scene3d(g,w,h,f);
 if(view==='map')heatmap(g,w,h);
 if(view==='arena')arena(g,w,h,f);
 if(view==='flow')flow(g,w,h,f);
 if(view==='stats')statistics(g,w,h);
 if(view==='impact')showResponse(g,w,h);
 const key=[epoch,probe,...bounds].join('-');
 if(key!==statId){statsCache=B.stats(run,probe,...bounds);statId=key}
 const info=statsCache;
 if(lastPanel!==key+view){
  if(view==='stats')$('metrics').innerHTML=statList([['Mean mass',fmt(info.meanMass)],['Mass SD',fmt(info.sdMass)],['Mean order R',fmt(info.meanOrder,3)],['Phase locking',fmt(info.phaseLock,3)],['Mean entropy',fmt(info.entropyNats,3)+' nat'],['MSD at 0.5 τ',fmt(info.msdHalfTau)+' °²']]);
  if(view==='impact'){
   const a=response?.rows[probe];
   $('metrics').innerHTML=response?statList([['Rings over threshold',response.reached+' / '+response.rows.length],['R'+(probe+1)+' first crossing',a.onset==null?'—':fmt(a.onset,2)+' τ'],['R'+(probe+1)+' return time',a.onset===null?'No crossing':a.recovery===null?'Unresolved':fmt(a.recovery,2)+' τ']]):'<button class="shock" id="runDisturb">Perturb</button>';
   if(!response)$('runDisturb').onclick=disturbances
  }
  const hint={arena:['Output turns the observer · gain changes feedback','World angles'],spatial:['Drag to orbit · scroll to zoom · tap to probe','Height = firing rate'],map:['Angle × time · white marks show the cue','Rate 0 – 55+'],flow:['Arrows show drive · dashed coral = inhibition','Tap a ring to probe'],stats:['Order R on vertical axis · brighter bins are rarer · empty bins omitted',info.active+' active frames'],impact:['Brighter cells differ more from the control · tap a row to probe','Threshold 1 RMS']};
  $('hint').textContent=hint[view][0];$('key').textContent=hint[view][1];
  $('traceTitle').textContent='Decoded angles  /  '+fmt(bounds[0]*B.h,2)+'–'+fmt(bounds[1]*B.h,2)+' τ';
  lastPanel=key+view;
 }
 const active=run.c.events.filter(e=>e.start<=f.t+1e-8&&e.start+e.duration>f.t+1e-8);
 $('eventRail').hidden=!run.c.events.length;
 $('eventRail').textContent=active.length?active.map(eventText).join(' · '):run.c.events.length+' scheduled · no active disturbance';
 $('eventRail').classList.toggle('now',!!active.length);
 document.querySelector('.miniStats').innerHTML=statList([
  ['R'+(probe+1)+' angle',r.phase===null?'—':fmt(r.phase)+'°'],['Peak rate',fmt(r.peak)],['Order R',fmt(r.order,3)],run.c.world==='pursuit'?['Mean |bearing|',fmt(info.meanBearingError)+'°']:['Window error',info.meanAbsoluteError===null?'—':fmt(info.meanAbsoluteError)+'°']]);
 drawTrace();
 const v=prep('wave'),pts=run.frames.map(f=>[f.t/B.T*v.w,v.h*(.5-.46*f.wave)]);
 stroke(v.g,[[0,v.h/2],[v.w,v.h/2]],line);stroke(v.g,pts,palette[1],1.5);dot(v.g,pts[idx],3,ice);
}
function switchView(v){
 if(!run)return;view=v;document.querySelectorAll('[data-view]').forEach(b=>{b.classList.toggle('active',b.dataset.view===v);b.setAttribute('aria-pressed',b.dataset.view===v)});
 $('metrics').hidden=v!=='stats'&&v!=='impact';$('home').hidden=v!=='spatial';$('plot').classList.toggle('stats',v==='stats');
 $('scene').style.height=v==='stats'?(innerWidth<860?'315px':'235px'):'';
 $('scene').style.cursor=v==='spatial'?'grab':v==='map'?'crosshair':v==='flow'||v==='impact'?'pointer':'default';paint()
}
document.querySelectorAll('[data-view]').forEach(b=>b.onclick=()=>switchView(b.dataset.view));
$('preset').onchange=()=>restore(true);$('reset').onclick=()=>restore(true);
for(const el of fields){
 el.addEventListener('input',knobsUpdate);
 el.addEventListener('change',()=>{try{if(el.id==='wiring'&&el.value==='custom'&&run.c.wiring!=='custom'&&!run.c.connections.length){el.value=run.c.wiring;showGraph();return}refresh(readConfig())}catch(e){setConfig(run.c);alert(e.message)}})
}
$('probe').onchange=()=>{probe=+$('probe').value;updateLabels();paint()};
$('pin').onclick=()=>{base=base?null:{run,ms:costMs,local:localCompute};epoch++;updateLabels();paint()};
for(const id of ['sample','window'])$(id).onchange=paint;
function seek(i){playing=false;idx=clamp(Math.round(i),0,B.L-1);paint()}
$('time').oninput=()=>seek(+$('time').value);
$('play').onclick=()=>{playing=!playing;if(idx===B.L-1&&playing)idx=0;paint()};
$('step').onclick=()=>seek(idx+ +$('sample').value);
$('home').onclick=()=>{yaw=-.14;tilt=.46;zoom=1;paint()};
$('scene').onkeydown=e=>{if(e.key==='ArrowLeft'||e.key==='ArrowRight'){e.preventDefault();seek(idx+(e.key==='ArrowRight'?1:-1)* +$('sample').value)}};
let drag=null;
for(const id of ['trace','scene']){
 const el=$(id);
 function move(e){
  if(!drag)return;
  if(drag.orbit){yaw=drag.yaw+(e.clientX-drag.x)*.008;tilt=clamp(drag.tilt+(e.clientY-drag.y)*.007,-1.4,1.4);paint()}
  else {let [s,end]=drag.bounds;seek(s+(end-s)*clamp((e.clientX-el.getBoundingClientRect().left-49)/(el.clientWidth-67)))}
 }
 el.onpointerdown=e=>{
  if(id==='scene'&&view==='flow'){chooseProbe(pickRing(e.clientX-el.getBoundingClientRect().left,e.clientY-el.getBoundingClientRect().top));return}
  if(id==='scene'&&view==='impact'&&response){
    const box=el.getBoundingClientRect();chooseProbe(Math.floor((e.clientY-box.top-30)*run.c.count/(box.height-72)));
    let [s,end]=windowBounds();seek(s+clamp((e.clientX-box.left-48)/(box.width-68))*(end-s));return
  }
  if(id==='scene'&&!['map','spatial'].includes(view))return;
  el.setPointerCapture(e.pointerId);
  drag={x:e.clientX,y:e.clientY,yaw,tilt,bounds:windowBounds(),orbit:id==='scene'&&view==='spatial'};move(e)
 };el.onpointermove=move;el.onpointerup=e=>{
  if(drag?.orbit&&Math.hypot(e.clientX-drag.x,e.clientY-drag.y)<5){
   const box=el.getBoundingClientRect();chooseProbe(pickRing(e.clientX-box.left,e.clientY-box.top))
  } drag=null
 };el.onpointercancel=()=>drag=null;
}
$('scene').onwheel=e=>{if(view==='spatial'){e.preventDefault();zoom=clamp(zoom*Math.exp(-.001*e.deltaY),.54,2.4);paint()}};
let last=0,rem=0;
function tick(t){
 if(run&&playing&&!document.hidden&&!$('modal').open){
  rem+=Math.min(t-last,100)*.001*(+$('speed').value);
  const skip=+$('sample').value;
  if(rem>=B.h*skip){let k=Math.floor(rem/(B.h*skip));idx+=k*skip;if(idx>=B.L)idx=0;rem-=k*B.h*skip;paint()}
 }
 last=t;requestAnimationFrame(tick)
}
function modal(title,html){
 $('modal').classList.toggle('room',title==='Edit connections'||title==='Trial measurements');
 $('modalTitle').textContent=title;$('body').innerHTML=html;
 if(!$('modal').open)$('modal').showModal();
 $('modal').scrollTop=0
}
$('close').onclick=()=>$('modal').close();
$('methods').onclick=()=>modal('How the bench works',`
<p>A Jamieson Lab simulation inspired by the theoretical work of Wen-Hao Zhang and colleagues on continuous attractor networks. <a href="tasks.html">Try the two memory tasks</a>.</p><p>Start with the pooling challenge. With the two inputs aligned, split a fixed drive equally or 10/90. Predict what changes, then run the pair. Try conflicting inputs to break the symmetry.</p>
<h3>One recurrent population</h3><p>Each ring has 180 units spaced by 2°. A leaky synaptic state receives local Gaussian recurrence, external input and independent state-dependent noise. Rates are squared positive activity divided by 1 + 0.0005 times the sum of squared positive activities. Noise scales with the square root of positive state. We integrate at 0.01 τ and store every 0.05 τ for 16 τ.</p>
<p>Based on <a target="_blank" rel="noopener" href="https://doi.org/10.64898/2026.09.02.748767">Ren et al., equations 2–4 and appendix H</a>. This is an exploratory extension. Gains, source scaling, wiring and the oscillator are bench choices. No fit to neural data or replication of a publication is implied.</p>
<h3>Build and perturb</h3><p>Sensor and prior share a nominal drive of 8. Switching either off removes its share. The prior points at 0°. In parallel both feed every ring. Otherwise they feed R1, and each connection adds a delayed, spatially filtered rate profile. A lesion silences the selected ring for the whole trial. Global drive multiplies external and inter-ring inputs by 1 + A sin(2πft) with f in cycles per τ. The output is the last population’s circular mean.</p>
<h3>Custom graphs and schedules</h3>
<p>Choose a preset, then Edit wiring to set a signed gain and delay for each directed link. Preset graphs split the incoming gain across parents. Custom weights are absolute. Only the first population receives external drive in custom graphs.</p>
<p>Perturb compares a schedule with the same random draws and no scheduled interventions. Each interval includes its start and excludes its end. Pulses add, noise and gain multipliers compound, and clamps take priority. A blackout removes the sensor at a receiver. An input cut blocks arriving links only while active.</p>
<p>Response uses root mean square firing-rate difference across 180 units at every sample. First crossing is the first time at or above 1 rate unit. Return time starts at the end of the last event and requires the difference to stay below 1 through the end of the run with at least 0.5 τ of follow-up. A fresh intervention resets the baseline to the current graph without events.</p>
<h3>Full-trial scores</h3><p>Loss averages absolute bearing in pursuit. Elsewhere it averages decoded angle error with 90° charged for frames without a direction, the expected error of a uniform guess. A silent controller can therefore beat a misdirected one. Check output coverage and activity alongside loss. Activity is a mean summed rate, not a measurement of energy. Intervals resample matched noise seeds on this world. They do not describe performance on new worlds.</p>
<h3>Close the loop</h3><p>In Closed-loop pursuit the orange target follows a prescribed path. The last ring steers the turquoise observer using the sine component of its activity vector. Heading changes the cue at the next step. Compare mean absolute target bearing with the motor enabled and disabled. The time plot shows egocentric bearing, while the Arena shows world angles.</p>
<h3>Read the displays</h3><p>Drag the 3D scene to rotate it. Height encodes rate with a visual cap near the upper end of the display range. In the activity map each row runs from +180° at the top to −180° at the bottom. Signal flow shows the configured connections and activity, with illustrative moving markers. It does not estimate information transfer.</p>
<p>White cue marks show the external stimulus before any local blackout. Orange bars on the trace show timed events. The speed control changes playback only. Sample changes the displayed interval and stepping. The selected window follows the playhead. Statistics always use every saved frame in the window, including transients. Scrub the angle plot or use arrow keys over the scene.</p>
<h3>Statistical quantities</h3><p>Mass is summed rate. Order R is the length of the normalized circular population vector. Entropy uses normalized rates in natural units. Phase locking is the mean resultant length of the phase difference between the first and last rings. MSD is the mean squared wrapped displacement over half a time constant. Error compares decoded angle with target, even while the cue is absent. Silent frames have zero order and undefined phase.</p>
<p>Occupancy uses 24 angle bins. The joint map uses 14 order bins and shows −log of the observed bin fraction, with brightness scaled to log(active sample count). These are correlated time samples, not an equilibrium free energy or independent trials.</p>`);
function persist(){
 try{localStorage.setItem('circuit-bench-1',JSON.stringify(results))}catch{savedOK=false}
 $('bookCount').textContent=results.length
}
try{const old=JSON.parse(localStorage.getItem('circuit-bench-1')||'[]');if(Array.isArray(old))results=old}catch{savedOK=false}
function contrast(c){
 if(c.events.length)return {events:[]};
 if(c.world==='aligned'||c.world==='conflict')return {split:c.split===.1?.5:.1};
 if(c.world==='pursuit')return {motor:c.motor===0?.65:0};
 if(c.world==='step'&&c.count>1&&c.wiring!=='custom'&&c.wiring!=='parallel')return {delay:c.delay===1.2?.05:1.2};
 if(c.world==='sweep'&&c.count>1)return {wiring:c.wiring==='parallel'?'chain':'parallel'};
 if(c.world==='hold'||c.world==='step'||c.world==='sweep')return {recurrent:c.recurrent===0?1.4:0};
 return {drive:c.drive===0?.72:0};
}
const sameConfig=(a,b)=>JSON.stringify(a)===JSON.stringify(b);
function activeRecord(){
 if(!base)return null;
 return results.find(r=>r.version===2&&r.strict===strictMode&&sameConfig(r.baseline,base.run.c)&&sameConfig(r.treatment,run.c));
}
async function recordPair(a,b,prediction,question,saveIt=true){
 const before=B.config(a),after=B.config(b);
 if(before.seed!==after.seed||before.count!==after.count)throw Error('A pair needs matching seeds and ring counts.');
 const id=++version;lock(true);showMessage('Matching random draws and measuring responses…');
 async function get(c){
  if(run&&run.strict===strictMode&&!!run.continuum===continuumMode&&sameConfig(run.c,c))return {result:run,ms:costMs,local:localCompute};
  if(base&&base.run.strict===strictMode&&!!base.run.continuum===continuumMode&&sameConfig(base.run.c,c))return {result:base.run,ms:base.ms||0,local:base.local};
  return Jobs.compute(c,strictMode,continuumMode)
 }
 try{
  const [x,y]=await Promise.all([get(before),get(after)]);
  if(id!==version)return;
  base={run:x.result,ms:x.ms,local:x.local};base.run.strict=strictMode;playing=false;probe=after.count-1;idx=220;
  if(base.run===y.result)base.run={...base.run};
  showMessage();accept(y);
  const rec={version:2,strict:strictMode,at:new Date().toISOString(),question,prediction,baseline:before,treatment:after,
   baselineScore:Measures.score(base.run),treatmentScore:measurements,response:Responses.compact(response)};
  if(saveIt){results.unshift(rec);persist()}
  return rec
 }catch(e){showMessage(e.message)}finally{if(id===version)lock(false)}
}
function changeLabel(a,b){
 const names={events:'Timed disturbances',wiring:'Wiring',split:'Sensor share',motor:'Motor gain',delay:'Signal delay',drive:'Global drive',recurrent:'Recurrence',connections:'Custom routes'};
 return Object.keys(b).filter(k=>!sameConfig(a[k],b[k])).map(k=>{
  const print=v=>Array.isArray(v)?v.length:v;
  return (names[k]||k)+' '+print(a[k])+' → '+print(b[k])
 }).join(' · ')||'Matched control'
}
function description(rec){
 if(!rec.baselineScore)return 'Legacy run · RMS '+fmt(rec.difference?.rms,4);
 const x=rec.baselineScore,y=rec.treatmentScore;
 return 'Task loss '+fmt(x.loss)+'° → '+fmt(y.loss)+'°   ·   '+signed(y.loss-x.loss)+'°\n'+
 'Response '+rec.response.reached+'/'+rec.baseline.count+' rings · mean activity change '+signed(y.totalActivity-x.totalActivity,1)
}
function eventSuggestion(r){
 if(!r.response.reached)return 'No ring exceeded the response threshold. Check the target and input, then try a stronger or later event.';
 if(r.response.pre>1e-7)return 'The runs diverged before the event. Use a matched control before interpreting the change.';
 if(r.treatmentScore.coverage<r.baselineScore.coverage-.02)return 'Output coverage fell. Inspect silence and decoding error separately before interpreting the loss.';
 if(!r.response.rings.at(-1).onset&&r.response.rings.at(-1).onset!==0)return 'The output stayed below threshold. Try the same disturbance downstream or remove a bypass.';
 return 'Move the intervention in time, keeping its duration and strength fixed. Does the output recover at the same rate?';
}
function assess(rec){
 const paired=rec?.repeat?.summary;
 if(!rec)return Measures.suggest(run.c,measurements);
 if(paired){
  const out=rec.repeat.rows.map(r=>r.output).filter(Boolean);
  if(out.some(o=>o.pre>1e-7))return 'The outputs diverged before the disturbance. Match the starting configurations before interpreting this result.';
  if(out.length&&out.every(o=>o.onset===null))return 'No output crossed 1 RMS. Inspect the continuous differences and challenge all parallel relays together.';
  if(out.some(o=>o.onset!==null&&o.recovery===null))return 'Some outputs remained displaced or had too little follow-up. Move the event earlier and check return separately from task loss.';
  if(paired.coverageDelta<-.02)return 'The intervention reduced output coverage. Compare active-frame error and silence separately.';
  if(paired.ties===paired.n)return 'The task loss was unchanged in every pair. Test a stronger intervention or a different output.';
  if(paired.lo<=0&&paired.hi>=0)return 'The noise-seed interval includes zero. Try a new seed set and report how sensitive the direction is.';
  return 'The effect has a consistent direction on this task. Freeze the settings and test a new cue trajectory before generalizing.'
 }
 return rec.treatment.events.length?eventSuggestion(rec):Measures.suggest(rec.treatment,rec.treatmentScore)
}
function repeatText(a){
 return a.n+' pairs · '+signed(a.mean)+'° mean change · 95% interval ['+fmt(a.lo,2)+', '+fmt(a.hi,2)+']° · '+a.wins+' improved · '+a.ties+' tied'
}
function plotBatch(rec){
 const holder=$('batchResult');if(!holder||!rec.repeat)return;
 const {summary:a,rows}=rec.repeat;
 let note='<p>Coverage change '+signed(100*a.coverageDelta,2)+' percentage points · total activity change '+signed(a.activityDelta,1)+'</p>';
 if(rows.every(r=>r.output)){
  const hit=rows.filter(r=>r.output.onset!=null);
  const unresolved=hit.filter(r=>r.output.recovery==null).length;
  note+='<p>Mean output RMS '+fmt(rows.reduce((s,r)=>s+r.output.rms,0)/a.n,3)+' · '+hit.length+'/'+a.n+' crossed threshold · '+unresolved+' unresolved after crossing.</p>';
 }
 holder.innerHTML='<p>'+repeatText(a)+'</p>'+note+'<canvas style="height:138px" id="differences"></canvas><p>Change in loss, in degrees. Each point is one noise seed. Negative values favor the intervention. The interval resamples pairs on this world. The seed list excludes the displayed trial and stays fixed on rerun.</p>';
 const {g,w,h}=prep('differences'),ds=rows.map(t=>t.treatment.loss-t.baseline.loss),limit=Math.max(.1,...ds.map(Math.abs))*1.1;
 stroke(g,[[w/2,4],[w/2,h-23]],mute);
 ds.forEach((v,i)=>{let x=w/2+v/limit*(w/2-32),y=8+i*(h-39)/Math.max(1,ds.length-1);stroke(g,[[w/2,y],[x,y]],line);dot(g,[x,y],3.3,v<0?palette[0]:palette[2])});
 for(let i of [-1,0,1])text(g,w/2+i*(w/2-32),h-10,fmt(i*limit,1),mute,'center',12)
}
function comparisonView(rec=activeRecord()){
 const a=base?Measures.score(base.run):null,b=measurements;
 const field=(label,key,n=2,u='')=>{
  const val=o=>!o||o[key]==null?'—':fmt(o[key]*(u==='%'?100:1),n)+u;
  return '<tr><th>'+label+'</th>'+(a?'<td>'+val(a)+'</td>':'')+'<td>'+val(b)+'</td></tr>'
 };
 let html='<p>All 321 saved frames over 16 τ. The task loss is '+(run.c.world==='pursuit'?'mean absolute target bearing.':'mean absolute decoding error, with 90° for each frame without a direction.')+'</p>';
 html+='<table class="numbers"><thead><tr><th>Full trial</th>'+(a?'<th>Control</th>':'')+'<th>Current</th></tr></thead><tbody>';
 html+=field('Task loss','loss',2,'°')+field('Active-frame error','error',2,'°')+field('Output coverage','coverage',1,'%')+
  field('Total activity','totalActivity',1)+field('Activity per ring','energy',1)+field('Output order R','order',3)+field('First–last locking','phaseLock',3)+field('Locking coverage','syncCoverage',1,'%');
 if(run.c.world==='sweep')html+=field('Alignment lag','lag',2,' τ');
 if(run.c.world==='hold')html+=field('Memory alignment','retention',3);
 if(run.c.world==='step')html+=field('Step settling','recovery',2,' τ');
 html+='</tbody></table><small>Activity is summed firing rate averaged over time. A dash denotes an undefined quantity or a criterion the run never reached.</small>';
 if(response){
  html+='<h3>Response by population</h3><table class="numbers"><thead><tr><th>Ring</th><th>Peak RMS</th><th>Onset (τ)</th><th>Return (τ)</th></tr></thead><tbody>';
  response.rows.forEach((r,j)=>{html+='<tr><th>R'+(j+1)+'</th><td>'+fmt(r.peak,2)+'</td><td>'+fmt(r.onset,2)+'</td><td>'+(r.onset!=null&&r.recovery==null?'Unresolved':fmt(r.recovery,2))+'</td></tr>'});
  html+='</tbody></table><small>Onset is the first crossing of 1 rate unit RMS across cells. Return is measured after the last event, with at least 0.5 τ below threshold through trial end. A dash means no crossing.</small>'
 }
 if(rec)html+='<h3>Repeat with new noise</h3><div class="two"><select aria-label="Pairs" id="repeats"><option value="8">8 pairs</option><option value="16">16 pairs</option><option value="32">32 pairs</option></select><button id="repeat">Run seed pairs</button></div><div id="batchResult"></div>';
 html+='<h3>Next test</h3><p id="nextHint"></p>';
 if(rec)html+='<label>What changed your mind?<textarea rows="2" maxlength="1200" id="revision"></textarea></label><button id="revise" class="accent">Save revision</button>';
 modal('Trial measurements',html);$('nextHint').textContent=assess(rec);
 if(rec){
  $('revision').value=rec.revision||'';
  $('revise').onclick=()=>{rec.revision=$('revision').value;persist();$('modal').close()};
  plotBatch(rec);
  $('repeat').onclick=async()=>{
   const btn=$('repeat'),n=+$('repeats').value,alive=()=>btn.isConnected&&$('modal').open;
   btn.disabled=true;btn.textContent='Starting…';
   try{
    const data=await Jobs.repeat(rec.baseline,rec.treatment,n,i=>btn.textContent=i+' / '+n,alive,rec.strict,!!rec.continuum);
    if(data&&alive()){rec.repeat=data;persist();plotBatch(rec);$('follow').textContent=$('nextHint').textContent=assess(rec);btn.textContent='Replay seed set'}
   }catch(e){if(alive())btn.textContent=e.message}
   finally{btn.disabled=false}
  }
 }
}
function challenge(){
 const c=run.c;
 const pinned=base&&base.run.c.count===c.count&&base.run.c.seed===c.seed&&base.run.c.world===c.world&&!sameConfig(c,base.run.c);
 const a=pinned?base.run.c:c.events.length?B.config({...c,events:[]}):c;
 const b=pinned||c.events.length?c:B.config({...c,...contrast(c)});
 const question=$('question').textContent;
 modal('Paired intervention','<p id="testQuestion"></p><h3 id="intervention"></h3><p>Both trials start from rest with seed '+a.seed+'. The control is shown first. This is an exploratory comparison.</p><label>Prediction<textarea id="prediction" maxlength="1200" rows="3" placeholder="What should change, and why?"></textarea></label><button class="accent" id="runPair">Run and record</button>');
 $('testQuestion').textContent=question;$('intervention').textContent=changeLabel(a,b);
 $('runPair').onclick=async()=>{
  const forecast=$('prediction').value;$('modal').close();
  const rec=await recordPair(a,b,forecast,question);
  if(rec)comparisonView(rec)
 }
}
$('challenge').onclick=challenge;
$('edit').onclick=showGraph;$('disturb').onclick=$('quickDisturb').onclick=disturbances;
$('compare').onclick=()=>comparisonView();
$('book').onclick=()=>{
 modal('Experiment notebook','<small>'+(savedOK?'Stored in this browser. Export to keep a portable record.':'Session only. Export before leaving.')+'</small>');
 if(!results.length){$('body').insertAdjacentHTML('beforeend','<p>Use Perturb or Paired test to record a prediction and a result.</p><button id="startPair">Run paired test</button>');$('startPair').onclick=challenge}
 for(const rec of results){
  const el=document.createElement('div');el.className='entry';
  const lines=[rec.baseline.world+' · '+changeLabel(rec.baseline,rec.treatment)+' · seed '+rec.baseline.seed,...(rec.treatment.events||[]).map(eventText),rec.prediction,description(rec),rec.repeat?.summary?repeatText(rec.repeat.summary):'',rec.revision];
  for(const line of lines)if(line){const p=document.createElement('p');p.textContent=line;el.appendChild(p)}
  const btn=document.createElement('button');btn.textContent='Replay pair';btn.onclick=async()=>{
   $('modal').close();strictMode=rec.version===1?true:!!rec.strict;$('strict').checked=strictMode;base=null;
   const next=await recordPair(rec.baseline,rec.treatment,rec.prediction,rec.question,false);
   if(next){switchView('impact');seek(200)}
  };el.appendChild(btn);$('body').appendChild(el)
 }
};
function save(name,content,mime){const a=document.createElement('a');a.href=URL.createObjectURL(new Blob([content],{type:mime}));a.download=name;a.click();setTimeout(()=>URL.revokeObjectURL(a.href),3500)}
function snapshot(){
 const ir=run?B.irrepSpectrum(run.frames[idx].rings[probe].rate,4):null;
 return {version:3,strict:strictMode,continuum:continuumMode,regime:run?B.regime(run.c,continuumMode):null,parameters:run.c,pinned:base?.run.c,window:windowBounds().map(i=>i*B.h),cursor:idx,probe:probe+1,stats:B.stats(run,probe,...windowBounds()),irrep:ir,score:measurements,response:response?Responses.compact(response):null}
}
$('export').onclick=()=>{
 modal('Export experiment','<p>Protocol JSON includes only the current experiment, control and scores. Notebook JSON includes your predictions, revisions and paired repeats.</p><div class="two"><button id="json">Protocol JSON</button><button id="journal">Notebook JSON</button></div><div class="two wireactions"><button id="csv">Trace CSV</button><button id="rates">Response CSV</button></div><p>Load a saved protocol to restore its settings. Your local notebook is preserved.</p><input id="restore" aria-label="Load JSON protocol" type="file" accept=".json"><p id="fileError"></p>');
 $('json').onclick=()=>save('circuit-protocol.json',JSON.stringify(snapshot(),null,2),'application/json');
 $('journal').onclick=()=>save('circuit-notebook.json',JSON.stringify({version:2,trials:results},null,2),'application/json');
 $('rates').disabled=!response;
 $('rates').onclick=()=>save('response.csv',['time_tau,'+response.rows.map((r,i)=>'R'+(i+1)+'_rms').join(','),...run.frames.map((f,i)=>[fmt(f.t,2),...response.rows.map(r=>r.values[i])].join(','))].join('\n'),'text/csv');
 $('csv').onclick=()=>{
  const lines=['time_tau,ring,bearing_deg,goal_deg,heading_deg,sensor_nominal,prior,global_modulation,mass,peak,phase_deg,order,entropy_nats,events,'+Array.from(B.X,x=>'rate_'+x).join(',')];
  for(const f of run.frames)f.rings.forEach((r,i)=>{
   const events=run.c.events.filter(e=>(e.ring===i||e.ring===-1)&&f.t+1e-8>=e.start&&f.t+1e-8<e.start+e.duration).map(e=>e.kind).join('|');
   lines.push([fmt(f.t,2),i+1,f.theta,f.goal,f.heading,f.q,f.p,f.wave,r.mass,r.peak,r.phase,r.order,r.mass?r.entropy:null,events,...r.rate].join(','))
  });
  save('circuit-traces.csv',lines.join('\n'),'text/csv')
 };
 $('restore').onchange=async e=>{try{
  let src=e.target.files[0];if(!src)return;if(src.size>10000000)throw Error('File too large');
  const data=JSON.parse(await src.text());if(![1,2].includes(data.version)||!data.parameters)throw Error('Load a Circuit Bench protocol, version 1 or 2.');
  const c=B.config(data.parameters),p=data.pinned?B.config(data.pinned):null;
  if(Array.isArray(data.window)&&data.window.length===2&&data.window.every(Number.isFinite)){
   const [lo,hi]=data.window,size=Math.round(hi-lo);if([2,4,8,16].includes(size))$('window').value=size;
   idx=clamp(Math.round((lo+hi)/2/B.h),0,B.L-1)
  }
  if(Number.isInteger(data.cursor))idx=clamp(data.cursor,0,B.L-1);
  probe=Number.isInteger(data.probe)?clamp(data.probe-1,0,c.count-1):0;
  strictMode=data.version===1||!!data.strict;$('strict').checked=strictMode;
  $('modal').close();playing=false;lock(true);base=null;
  if(p){let x=await Jobs.compute(p,strictMode);base={run:x.result,ms:x.ms,local:x.local};base.run.strict=strictMode}
  await compute(c);
 }catch(err){lock(false);if($('modal').open)$('fileError').textContent=err.message;else showMessage(err.message)}}
};
let strictMode=false,continuumMode=false;
async function recomputeSolverMode(){
 const last=base?.run.c,c=run.c;base=null;lock(true);
 try{
  if(last){const x=await Jobs.compute(last,strictMode,continuumMode);base={run:x.result,ms:x.ms,local:x.local};base.run.strict=strictMode;base.run.continuum=continuumMode}
  await compute(c)
 }catch(e){lock(false);showMessage(e.message)}
}
$('strict').onchange=()=>{strictMode=$('strict').checked;recomputeSolverMode()};
$('continuum').onchange=()=>{continuumMode=$('continuum').checked;recomputeSolverMode()};
async function startBench(){
 if(!location.hash){await restore();return}
 const params=new URLSearchParams((location.hash||'').slice(1));
 if(params.get('task')==='recall'){
  const seed=Number(params.get('seed')),noise=Number(params.get('noise')),trial=Number(params.get('trial')),useUniform=params.get('control')==='uniform';
  if(Number.isInteger(trial)&&trial>=0&&trial<24&&Number.isInteger(seed)&&seed>0&&seed<=2147483646&&[0,.25,.5,1].includes(noise)){
   const e=Readout.examples(seed).test[trial];
   const treatment=useUniform?Readout.uniformConfig(e,noise):Readout.config(e,noise,true);
   const rec=await recordPair(Readout.config(e,noise,false),treatment,'','Memory task',false);
   if(rec){
    seek(Readout.readIndex);switchView('map');
    showMessage('Task trial '+(trial+1)+' (derived trial seed '+e.seed+' from batch '+seed+') · Intact control pinned in gold. '+(useUniform?'Feedback off + activity-matched uniform drive (+8)':'Feedback off')+' at 6 τ in visible run. Population phase shown; learned readout is in Task lab.');
    document.querySelectorAll('a[href="tasks.html"]').forEach(a=>a.href='tasks.html#'+params.toString());
    return;
   }
  }
 }
 const preset=params.get('preset');
 if(preset&&Object.hasOwn(presets,preset)){
  $('preset').value=preset;
 }
 await restore();
}
startBench().then(()=>{switchView(view);addEventListener('resize',paint);requestAnimationFrame(tick)});
if(typeof document.modelContext?.registerTool==='function'){
 const register=(name,description,inputSchema,execute,readOnlyHint=false)=>{
  try{Promise.resolve(document.modelContext.registerTool({name,description,inputSchema,execute,annotations:{readOnlyHint}})).catch(console.warn)}catch(e){console.warn(e)}
 };
 register('get_bench_spec','Return valid parameter bounds, worlds, wirings, disturbance kinds, presets, and critical bifurcation threshold gc.',{type:'object',properties:{},additionalProperties:false},async()=>({version:3,bounds:B.bounds,choices:B.choices,eventKinds:Object.keys(eventKinds),presets:Object.keys(presets),gc:{discrete:.85,continuum:.56}}),true);
 register('inspect_circuit','Read the current protocol, phase regime (g/gc), SO(2) irrep spectrum, and measured scores without notebook entries.',{type:'object',properties:{},additionalProperties:false},async()=>snapshot(),true);
 register('configure_circuit','Atomically update Circuit Bench parameters, preset, custom edges, disturbance schedule, or continuum parity mode.',{type:'object',properties:{preset:{type:'string'},patch:{type:'object'},continuum:{type:'boolean'},strict:{type:'boolean'},view:{type:'string'}},additionalProperties:false},async({preset,patch={},continuum,strict,view:nextView})=>{
  if(busy)throw Error('Wait for the active simulation to finish.');
  if(typeof continuum==='boolean'){continuumMode=continuum;$('continuum').checked=continuum}
  if(typeof strict==='boolean'){strictMode=strict;$('strict').checked=strict}
  const baseCfg=preset&&presets[preset]?B.config({world:presets[preset].world||preset,...presets[preset]}):run.c;
  const ok=await refresh({...baseCfg,...patch});
  if(!ok)throw Error('Configuration failed.');
  if(nextView&&['spatial','map','flow','arena','stats','impact'].includes(nextView))switchView(nextView);
  return snapshot();
 });
 register('test_circuit_pair','Simulate the current scheduled perturbations or preset contrast against a control and record the prediction locally.',{type:'object',properties:{prediction:{type:'string',maxLength:1200}},required:['prediction'],additionalProperties:false},async({prediction})=>{
  if(busy||typeof prediction!=='string'||!prediction.trim()||prediction.length>1200)throw Error('Wait for a run, then supply a prediction.');
  const c=run.c;
  return recordPair(c.events.length?{...c,events:[]}:c,c.events.length?c:{...c,...contrast(c)},prediction,descriptions[c.world])
 });
 register('run_bifurcation_scan','Sweep one scalar parameter (recurrent, delay, split, link, motor, noise) on matched seeds and return phase regime & scores.',{type:'object',properties:{parameter:{type:'string',enum:['recurrent','delay','split','link','motor','noise']},values:{type:'array',items:{type:'number'},minItems:2,maxItems:16},burnIn:{type:'number',minimum:0,maximum:12}},required:['parameter','values'],additionalProperties:false},async({parameter,values,burnIn=0})=>{
  const c=run.c;
  return {parameter,seed:c.seed,continuum:continuumMode,rows:values.map(val=>{
   const cfg=B.config({...c,[parameter]:val});
   const simRun=B.simulate(cfg,{summary:true,strict:strictMode,continuum:continuumMode});
   return {value:val,regime:B.regime(cfg,continuumMode),score:Measures.score(simRun,{burnIn})};
  })};
 },true);
 register('audit_irrep_and_evidence','Compute Peter-Weyl SO(2) harmonic magnitudes (k=0..6), k2/k1 ratio, and phase regime across all rings at the current cursor.',{type:'object',properties:{maxK:{type:'integer',minimum:2,maximum:8}},additionalProperties:false},async({maxK=6}={})=>{
  const f=run.frames[idx];
  return {t:f.t,theta:f.theta,regime:B.regime(run.c,continuumMode),rings:f.rings.map((r,i)=>({ring:i+1,mass:r.mass,order:r.order,phase:r.phase,irrep:B.irrepSpectrum(r.rate,maxK)}))};
 },true);
}
