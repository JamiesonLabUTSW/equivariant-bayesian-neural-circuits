'use strict';
const eventKinds={
 kick:['Directional pulse','Inject a spatially tuned drive. Negative strength suppresses activity near the chosen angle.'],
 silence:['Silence','Clamp the population state at zero, then release it.'],
 cut:['Cut incoming links','Block arriving signals from other rings. Delayed activity can reach the ring again when the cut ends.'],
 blackout:['Sensor blackout','Remove the sensory drive. The prior stays connected. Only rings with direct sensory input are affected.'],
 gain:['Recurrent gain','Multiply local recurrent excitation. A factor of 1 leaves the circuit unchanged.'],
 noise:['Noise burst','Multiply the noise variance factor F. The underlying random draws stay matched.'],
 uniform:['Uniform drive','Add spatially flat k=0 excitation across all 180 cells (activity-matched control without spatial tuning).']
};
function eventText(e){return eventKinds[e.kind][0]+' · '+(e.ring<0?'All rings':'R'+(e.ring+1))+' · '+fmt(e.start,2)+'–'+fmt(e.start+e.duration,2)+' τ'+(e.kind==='kick'?' · '+e.strength+' at '+e.angle+'°':e.kind==='uniform'?' · +'+e.strength:['gain','noise'].includes(e.kind)?' · ×'+e.strength:'')}
const ringOptions=n=>Array.from({length:n},(_,i)=>'<option value="'+i+'">R'+(i+1)+'</option>').join('');
function showGraph(){
 const c=run.c,n=c.count;
 if(n<2){modal('Wiring','<p>Choose two or more populations to connect rings. Recurrence within each ring is controlled separately under Local dynamics.</p>');return}
 let edges=B.edges(c).map(x=>x.slice()),pair=[0,1];
 modal('Edit connections',`
  <p>Choose a cell to edit a directed connection. Rows send and columns receive. Each link has its own delay and signed gain.</p>
  <div class="wirelegend"><b class="plus">+ Excitatory</b><b class="minus">− Inhibitory</b><span>· No link</span></div>
  <div id="matrix"></div>
  <div class="gridpair"><label>From<select id="from">${ringOptions(n)}</select></label><label>To<select id="to">${ringOptions(n)}</select></label>
  <label>Signed gain<input id="weight" type="number" min="-2" max="2" step="any" value="0.85"></label><label>Delay (τ)<input id="latency" type="number" min="0.01" max="2" step="0.01" value="0.30"></label></div>
  <div class="two wireactions"><button id="write">Set link</button><button id="erase">Remove</button><button id="clearEdges">Clear links</button></div>
  <div id="graphState" class="notice"></div>
  <p>Only R1 receives the sensor and prior in a custom network. The final ring controls the output. Applying this graph freezes each link at its own gain and delay.</p>
  <button id="apply" class="accent wide">Apply custom network</button>`);
 const cell=(a,b)=>edges.find(([i,j])=>a===i&&b===j);
 function select(a,b){
  pair=[a,b];$('from').value=a;$('to').value=b;
  const edge=cell(a,b);$('weight').value=edge?edge[2]:c.link;$('latency').value=edge?edge[3]:c.delay;draw()
 }
 function draw(){
  let html='<table><thead><tr><th>Src</th>';
  for(let j=0;j<n;j++)html+='<th>R'+(j+1)+'</th>';
  html+='</tr></thead><tbody>';
  for(let i=0;i<n;i++){
   html+='<tr><th>R'+(i+1)+'</th>';
   for(let j=0;j<n;j++){
    const edge=cell(i,j),w=edge?.[2]||0,desc='R'+(i+1)+' to R'+(j+1)+(edge?', gain '+w+', '+edge[3]+' tau':', disconnected');
    html+=i===j?'<td class="self">╱</td>':'<td><button aria-label="'+desc+'" title="'+desc+'" data-i="'+i+'" data-j="'+j+'" class="'+(w<0?'minus':w>0?'plus':'blank')+(pair[0]===i&&pair[1]===j?' picked':'')+'">'+(w>0?'+':w<0?'−':'·')+'</button></td>';
   } html+='</tr>'
  }
  $('matrix').innerHTML=html+'</tbody></table>';
  $('matrix').querySelectorAll('button').forEach(el=>el.onclick=()=>select(+el.dataset.i,+el.dataset.j));
  let seen=new Set([0]);for(let z=0;z<n;z++)for(const [i,j,w] of edges)if(w!==0&&seen.has(i))seen.add(j);
  $('graphState').textContent=edges.length+' links · '+seen.size+'/'+n+' rings reachable from R1 by nonzero edges.'+(seen.has(n-1)?'':' No path to output.');
  $('erase').disabled=!cell(...pair);
  $('write').disabled=pair[0]===pair[1];
 }
 $('from').onchange=$('to').onchange=()=>select(+$('from').value,+$('to').value);
 $('erase').onclick=()=>{edges=edges.filter(e=>e!==cell(...pair));draw()};
 $('write').onclick=()=>{
  const [a,b]=pair,w=+$('weight').value,d=+$('latency').value;
  if(a===b||!$('weight').value||w===0){$('graphState').textContent='Set a nonzero gain or remove the link.';return}
  try{edges=B.config({...c,wiring:'custom',connections:[...edges.filter(e=>e!==cell(a,b)),[a,b,w,d]]}).connections;draw()}
  catch(e){$('graphState').textContent=e.message}
 };
 $('clearEdges').onclick=()=>{edges=[];draw()};
 $('apply').onclick=async()=>{const next=B.config({...c,wiring:'custom',connections:edges});$('modal').close();if(await refresh(next))switchView('flow')};
 select(0,1)
}
function disturbances(){
 const c=run.c;
 let ev=c.events.map(e=>({...e}));
 modal('Disturb the circuit',`
  <p>Choose a target and an interval. Compare the schedule against the same network and random draws with all timed disturbances removed.</p>
  ${c.world==='step'&&c.wiring==='fork'&&c.count===6?`<label>Replace schedule with a relay experiment<select id="relayPlan"><option value="">Choose a schedule…</option><option value="before">Silence R2 before jump · 3–5 τ</option><option value="at">Silence R2 at jump · 5–7 τ</option><option value="after">Silence R2 after jump · 7–9 τ</option><option value="all">Silence R2–R5 · 5–7 τ</option><option value="sham">Control · R2 gain ×1 · 5–7 τ</option></select></label>`:''}
  <div class="gridpair"><label>Intervention<select id="kind">${Object.entries(eventKinds).map(([k,[v]])=>'<option value="'+k+'">'+v+'</option>').join('')}</select></label>
  <label>Population<select id="targetRing"><option value="-1">All rings</option>${ringOptions(c.count)}</select></label></div>
  <p id="explain"></p>
  <div class="gridpair"><label>Onset (τ)<input type="number" id="startAt" min="0" max="15.99" step=".01"></label>
  <label>Duration (τ)<input id="duration" type="number" min=".01" max="16" step=".01" value="0.50"></label>
  <label id="ampBox"><span id="ampTitle">Strength</span><input id="amp" type="number" step=".1" value="12"></label>
  <label id="angleBox">Center (°)<input id="direction" type="number" min="-180" max="180" value="-110"></label></div>
  <div class="two wireactions"><button id="atNow">At playhead</button><button id="addEvent">Add to schedule</button></div>
  <div id="schedule"></div><div id="error" role="status"></div>
  <label>Prediction for this pair<textarea id="forecast" rows="2" maxlength="1200" placeholder="How far will the disturbance travel?"></textarea></label>
  <div class="two wireactions"><button id="clearEvents">Restore control</button><button class="accent" id="inspectEvents">Compare runs</button></div>`);
 $('targetRing').value=probe;$('startAt').value=fmt(Math.min(15.5,idx*B.h),2);
 $('atNow').onclick=()=>$('startAt').value=fmt(Math.min(16-Number($('duration').value),idx*B.h),2);
 function options(){
  const k=$('kind').value;
  $('explain').textContent=eventKinds[k][1];
  $('ampBox').hidden=!['kick','gain','noise','uniform'].includes(k);$('angleBox').hidden=k!=='kick';
  $('ampTitle').textContent=k==='kick'?'Strength (−20 to 20)':k==='uniform'?'Flat drive (−20 to 20)':k==='gain'?'Multiplier (0–2)':'Multiplier (0–5)';
  $('amp').value=k==='kick'?12:k==='uniform'?8:k==='gain'?1.5:4;
  if(k==='blackout')$('targetRing').value=-1
 }
 function list(){
  $('schedule').innerHTML=ev.length?'<p>Scheduled events · '+ev.length+' / 12</p>':'<p>Compare runs will use the event above. To combine events, add each one to the schedule first.</p>';
  ev.forEach((item,i)=>{
   const div=document.createElement('div');div.className='eventrow';
   const label=document.createElement('span');label.textContent=eventText(item);
   const b=document.createElement('button');b.textContent='Remove';b.onclick=()=>{ev.splice(i,1);list()};
   div.appendChild(label);div.appendChild(b);$('schedule').appendChild(div)
  });
  $('inspectEvents').textContent=ev.length?'Run schedule':'Compare runs';
  $('clearEvents').disabled=!c.events.length&&!ev.length
 }
 function appendEvent(){
  const kind=$('kind').value;
  const number=id=>$(id).value===''?NaN:Number($(id).value);
  const item={kind,ring:number('targetRing'),start:number('startAt'),duration:number('duration'),
   strength:$('ampBox').hidden?1:number('amp'),angle:$('angleBox').hidden?0:number('direction')};
  try{ev=B.config({...c,events:[...ev,item]}).events;$('error').textContent='';list();return true}
  catch(err){$('error').textContent=err.message;return false}
 }
 const relay=$('relayPlan');
 if(relay)relay.onchange=()=>{
  const v=relay.value;
  if(!v)return;
  const start=v==='before'?3:v==='after'?7:5,kind=v==='sham'?'gain':'silence';
  ev=B.config({...c,events:(v==='all'?[1,2,3,4]:[1]).map(ring=>({ring,start,kind,duration:2}))}).events;
  $('kind').value=kind;$('startAt').value=start;$('duration').value=2;$('targetRing').value=1;
  options();$('amp').value=1;$('error').textContent='';list();relay.value='';
 };
 $('kind').onchange=options;$('addEvent').onclick=appendEvent;
 $('clearEvents').onclick=async()=>{$('modal').close();base=null;if(await refresh({...c,events:[]}))switchView('spatial')};
 $('inspectEvents').onclick=async()=>{
  if(!ev.length&&!appendEvent())return;
  const forecast=$('forecast').value;$('modal').close();
  const rec=await recordPair({...c,events:[]},{...c,events:ev},forecast,'Timed intervention');
  if(rec){probe=c.count-1;seek((Math.min(...ev.map(e=>e.start))+.5)/B.h);switchView('impact')}
 };
 options();list()
}
function showResponse(g,w,h){
 if(!response){
  text(g,w/2,h*.43,'No paired trajectory yet',ice,'center',17,true);
  text(g,w/2,h*.55,'Choose Perturb to compare two runs.',mute,'center',13);
  return
 }
 const [s,e]=windowBounds(),n=run.c.count,ht=(h-72)/n,left=48,end=w-20,step=(end-left)/(e-s),max=Math.max(.00001,response.peak);
 const x=k=>left+(k-s)*step;
 for(let a=0;a<=4;a++){
  const k=s+a*(e-s)/4;
  text(g,x(k),h-16,fmt(k*B.h,2)+' τ',mute,a===4?'right':'center',12);
 }
 for(let j=0;j<n;j++){
  const y=30+j*ht,color=palette[j],r=response.rows[j];
  text(g,left-9,y+ht/2,'R'+(j+1),j===probe?ice:color,'right',12,true);
  g.fillStyle='#172a3c';g.fillRect(left,y,end-left,ht-2);
  for(let k=s;k<e;k++){
   const v=r.values[k];
   if(v>0){g.fillStyle=rgba(color,Math.sqrt(v/max));g.fillRect(x(k),y,step+.35,ht-2)}
  }
  if(ht>26)stroke(g,Array.from({length:e-s+1},(_,i)=>[x(i+s),y+ht-3-(ht-6)*r.values[i+s]/max]),rgba(ice,.7));
  if(j===probe){g.strokeStyle=ice;g.lineWidth=1;g.strokeRect(left,y,end-left,ht-2)}
 }
 for(const item of run.c.events){
  const lo=clamp(x(item.start/B.h),left,end),hi=clamp(x((item.start+item.duration)/B.h),left,end);
  if(lo<hi){g.fillStyle='#ffaf78';g.fillRect(lo,20,Math.max(1,hi-lo),5);stroke(g,[[lo,26],[lo,h-42]],'#ffaf7899')}
 }
 stroke(g,[[x(idx),12],[x(idx),h-37]],ice,1.2);
 text(g,left,8,'Paired rate RMS (rate units)',mute,'left',12);text(g,end,8,'0 – '+fmt(response.peak,2)+' rate',ice,'right',12)
}
