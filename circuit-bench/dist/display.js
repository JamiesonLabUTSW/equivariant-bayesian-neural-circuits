'use strict';
const B=Bench,$=id=>document.getElementById(id),palette=['#70edda','#ac9bff','#ffaf78','#76c1ff','#ee9ac7','#c1e283','#f6d268','#92b1fd','#80e3a1','#d8a8fb','#ff8c82','#7fdbff','#c8c7f6','#e2c6a5','#9fe4c9','#b3d3f1'],ice='#e4edfa',mute='#a6bbce',line='#24344a',
 TAU=Math.PI*2,cos=Math.cos,sin=Math.sin,clamp=(x,l=0,h=1)=>Math.max(l,Math.min(h,x)),fmt=(x,n=1)=>x==null?'—':x.toFixed(n),
 rgba=(hex,a)=>'rgba('+[1,3,5].map(i=>parseInt(hex.slice(i,i+2),16)).join(',')+','+clamp(a)+')';
function prep(id){
 const c=$(id),w=c.clientWidth,h=c.clientHeight,d=Math.min(devicePixelRatio||1,2);
 if(c.width!==Math.round(w*d)||c.height!==Math.round(h*d)){c.width=Math.round(w*d);c.height=Math.round(h*d)}
 const g=c.getContext('2d');g.setTransform(d,0,0,d,0,0);g.clearRect(0,0,w,h);
 return {g,w,h};
}
function text(g,x,y,s,color=mute,align='left',size=13,bold=false){
 g.font=(bold?'600 ':'')+size+'px '+(bold?'system-ui':'ui-monospace,monospace');g.fillStyle=color;g.textAlign=align;g.textBaseline='middle';g.fillText(s,x,y);
}
function stroke(g,pts,c,width=1){
 g.beginPath();for(let i=0;i<pts.length;i++)g[i?'lineTo':'moveTo'](pts[i][0],pts[i][1]);g.lineWidth=width;g.strokeStyle=c;g.stroke();
}
function dot(g,p,r,c){g.fillStyle=c;g.beginPath();g.arc(p[0],p[1],r,0,TAU);g.fill()}
function glow(g,p,r,c,a){
 let grad=g.createRadialGradient(p[0],p[1],0,p[0],p[1],r);
 grad.addColorStop(0,rgba(c,a));grad.addColorStop(1,rgba(c,0));dot(g,p,r,grad);
}

// Hit testing uses unscaled CSS coordinates, including after a DPR or zoom change.
let ringTargets=[];
function pickRing(x,y){
 let nearest=-1,score=1;
 for(const t of ringTargets){
  const d=((x-t.x)/t.rx)**2+((y-t.y)/t.ry)**2;
  if(d<=score){score=d;nearest=t.i}
 }
 return nearest
}
// Reuse static view layers. Caches hold only the current configuration of each view.
const viewLayers=new Map();
function layer(key,owner,token,w,h,build){
 owner=historyID(owner);
 let v=viewLayers.get(key),ratio=Math.min(devicePixelRatio||1,2);
 if(!v||v.owner!==owner||v.token!==token||v.ratio!==ratio||v.w!==w||v.h!==h){
  const canvas=v?.canvas||document.createElement('canvas');
  canvas.width=Math.max(1,Math.round(w*ratio));canvas.height=Math.max(1,Math.round(h*ratio));
  const g=canvas.getContext('2d');g.setTransform(ratio,0,0,ratio,0,0);
  v={owner,token,w,h,ratio,canvas,values:build(g)};viewLayers.set(key,v)
 }
 return v
}
function projectLayer(g,v){g.drawImage(v.canvas,0,0,v.w,v.h);return v.values}
function dots(g,pts,r,color){
 g.beginPath();for(const p of pts){g.moveTo(p[0]+r,p[1]);g.arc(p[0],p[1],r,0,TAU)}
 g.fillStyle=color;g.fill()
}
function trackGrid(n,w,h,ratio=1){
 let max=-1,cols=1;
 for(let nx=1;nx<=n;nx++){
  if(run.c.wiring==='mesh'&&nx!==Math.ceil(Math.sqrt(n)))continue;
  const ny=Math.ceil(n/nx),value=Math.min(w/(nx*ratio),h/ny)*(1-.15*(1-n/(nx*ny)));
  if(value>max){cols=nx;max=value}
 }
 const rows=Math.ceil(n/cols),dx=w/cols,dy=h/rows;
 function pos(i){
  const row=Math.floor(i/cols),length=Math.min(n-row*cols,cols),col=i%cols;
  const snake=row%2&&['chain','loop','smallworld'].includes(run.c.wiring);
  const cell=snake?length-1-col:col;
  return [(cell+.5+(run.c.wiring==='mesh'?0:(cols-length)/2))*dx,(row+.5)*dy]
 }
 return {cols,rows,pos,dx,dy}
}
const wireNegative='#ff9081';
function incident(i,j){return i===probe||j===probe}
function wireColor(i,weight){return weight<0?wireNegative:palette[i]}
function interrupted(i,time,...kinds){
 return run.c.events?.some(ev=>(ev.ring===-1||ev.ring===i)&&kinds.includes(ev.kind)&&
  time>=ev.start-1e-8&&time<ev.start+ev.duration-1e-8)
}
function pulsePower(i,time){
 if(time<0)return 0;
 // Nearest stored causal frame, without looking ahead to a later sample.
 const frame=run.frames[Math.min(Math.floor(time/B.h+1e-8),B.L-1)];
 return frame?clamp(frame.rings[i].mass/2000):0
}
function scene3d(g,w,h,f){
 const n=run.c.count,small=w<570;
 const staticScene=layer('rings',run,[n,probe,zoom,yaw,tilt].join('/'),w,h,cg=>{
  const grid=trackGrid(n,w,h,n>4?1.16:1.03);
  // Local orthographic projections keep the network legible at high node counts.
  const st=sin(tilt),ct=cos(tilt);
  const baseRadius=Math.max(1,Math.min(grid.dx*.397,(grid.dy-17)/2.74));
  const R=baseRadius*zoom;
  const centers=Array.from({length:n},(_,i)=>{
   let [x,y]=grid.pos(i);
   if(grid.rows===1&&n>1)y+=(i%2?.095:-.065)*h;
   return [x,y+.295*baseRadius]
  });
  const nodes=centers.map((p,i)=>{
   const color=run.c.lesion===i+1?'#8192a4':palette[i],hot=i===probe;
   function pt(a,r=1,b=0){
    return[p[0]+r*R*cos(a+yaw),p[1]+r*R*sin(a+yaw)*st-b*R*ct]
   }
   const foot=Array.from(B.X,d=>pt(d*Math.PI/180)),tips=foot.map(v=>v.slice());
   return {p,i,color,hot,pt,foot,tips}
  });
  const gridSpacing=clamp(R*.47,18,59);
  cg.beginPath();
  for(let y=0;y<h;y+=gridSpacing*.63){cg.moveTo(0,y);cg.lineTo(w,y)}
  for(let x=-w*.28;x<w*1.28;x+=gridSpacing){cg.moveTo(x,h);cg.lineTo(x*.82+w*.09,0)}
  cg.strokeStyle='#37526c35';cg.lineWidth=.9;cg.stroke();
  const links=[];
  for(const [i,j,gain=run.c.link,lag=run.c.delay] of run.edges){
   if(!gain)continue;
   const p=centers[i],q=centers[j],selected=incident(i,j),color=wireColor(i,gain);
   const dx=q[0]-p[0],dy=q[1]-p[1],len=Math.hypot(dx,dy),curve=Math.min(R*.93,len*.13);
   const at=u=>[p[0]+u*dx+curve*(dy/len)*sin(u*Math.PI),p[1]+u*dy-curve*(dx/len)*sin(u*Math.PI)];
   const pts=Array.from({length:31},(_,k)=>at(k/30));
   if(gain<0)cg.setLineDash([4,4]);
   stroke(cg,pts,rgba(color,selected?.14:.03),selected?5:3);
   stroke(cg,pts,rgba(color,selected?.66:run.edges.length<30?.3:run.edges.length<60?.16:.06),selected?1.6:1);
   cg.setLineDash([]);
   if(selected||run.edges.length<=32)links.push({i,j,gain,lag,at,color})
  }
  for(const {p,i,color,hot,pt,foot} of nodes){
   const circle=r=>Array.from({length:81},(_,j)=>pt(j*TAU/80,r));
   glow(cg,p,R*1.59,color,hot?.16:.09);
   for(let j=1;j<6;j++)stroke(cg,circle(.15*j),rgba(color,.12),.8);
   for(const [inner,outer,opacity,skip] of [[.1,1,.11,1],[1.08,1.125,.3,1],[1.08,1.185,.55,3]]){
    cg.beginPath();
    for(let j=0;j<36;j+=skip){
     const a=j*TAU/36;
     cg.moveTo(...pt(a,inner));cg.lineTo(...pt(a,outer));
    }
    cg.strokeStyle=rgba(color,opacity);cg.lineWidth=.95;cg.stroke()
   }
   stroke(cg,circle(1.045),rgba(color,hot?.85:.36),hot?1.4:.85);
   stroke(cg,circle(.965),rgba(color,.38),.95);
   dots(cg,foot,R>70?1.12:.7,rgba(color,.45))
  }
  return {nodes,R,grid,links}
 });
 const {nodes,R,grid,links}=projectLayer(g,staticScene);
 ringTargets=[];
 for(const {i,j,gain,lag,at,color} of links){
  const t=(f.t/lag)%1,power=pulsePower(i,f.t-t*lag);
  if(power>0&&run.c.lesion!==j+1&&!interrupted(j,f.t,'cut','silence')){
   const pos=at(t);glow(g,pos,7,color,power*.65);dot(g,pos,1.85,rgba(ice,power))
  }
 }
 const heightFactor=R*cos(tilt)*1.03,levels=n<=4?9:n<10?4:2;
 for(const {p,i,color,hot,pt,foot,tips} of nodes){
  const r=f.rings[i];ringTargets.push({x:p[0],y:p[1]-.2*R,i,rx:1.14*R,ry:1.12*R});
  const alpha=hot?1:.82;
  for(let k=0;k<B.N;k++)tips[k][1]=foot[k][1]-heightFactor*clamp(r.rate[k]/53,0,1.55);
  g.beginPath();
  for(let k=0;k<B.N;k++){g.moveTo(foot[k][0],foot[k][1]);g.lineTo(tips[k][0],tips[k][1])}
  g.strokeStyle=rgba(color,(R>72?.46:.27)*alpha);g.lineWidth=1;g.stroke();
  for(let l=1;l<=levels;l++){
   const t=l/levels;
   g.beginPath();
   for(let k=0;k<B.N;k++)g.lineTo(foot[k][0],foot[k][1]*(1-t)+tips[k][1]*t);
   g.closePath();g.strokeStyle=rgba(color,(l===levels?.95:.23)*alpha);g.lineWidth=l===levels?1.65:.8;g.stroke()
  }
  if(n<=4||hot){
   const d=R>70?2.45:1.55;
   g.fillStyle=rgba(color,alpha);
   for(const [x,y] of tips)g.fillRect(x-d/2,y-d/2,d,d)
  }
  if(r.phase!==null){
   let tip=pt(r.phase*Math.PI/180);
   stroke(g,[p,tip],color,1.85);dot(g,tip,2.8,ice);glow(g,tip,8,color,.72)
  }
  const basePhase=base?.run?.c?.count===n?base.run.frames[idx]?.rings[i]?.phase:null;
  if(basePhase!==null&&basePhase!==undefined){
   let btip=pt(basePhase*Math.PI/180);
   g.setLineDash([4,3]);stroke(g,[p,btip],'#f2cf62',1.7);g.setLineDash([]);
   dot(g,btip,2.8,'#f2cf62');
  }
  if(hot&&R>=44){
   for(const deg of [0,90,180,-90])text(g,...pt(deg*Math.PI/180,1.28),deg+'°',rgba(mute,.72),'center',10);
  }
  dot(g,p,hot?4:2.8,color);
  const compact=grid.dx<101||grid.dy<100;
  const label='R'+(i+1)+(run.c.lesion===i+1?' OFF':compact?'':r.phase==null?'  —':'  '+fmt(r.phase,0)+'°');
  let y=grid.rows===1?clamp(p[1]+.86*R,20,h-14):grid.pos(i)[1]+grid.dy/2-11;
  const sz=compact?12:small?12:14;
  g.font='600 '+sz+'px system-ui';const wid=g.measureText(label).width+17;
  g.fillStyle=hot?'#132838':'#0a1321d8';g.fillRect(p[0]-wid/2,y-9,wid,18);
  text(g,p[0],y,label,hot?ice:color,'center',sz,true);
  if(hot){stroke(g,[[p[0]-wid/2,y+9],[p[0]+wid/2,y+9]],color,2)}
  ringTargets.push({i,x:p[0],y,rx:wid/2,ry:11})
 }
}

// Stable object keys keep transient simulation histories out of display caches.
const historyIDs=new WeakMap();
let lastHistoryID=0;
function historyID(r){
 if(!r)return 0;
 if(!historyIDs.has(r))historyIDs.set(r,++lastHistoryID);
 return historyIDs.get(r)
}
function xAt(i,w,s,e){return 49+(w-67)*(i-s)/(e-s)}
function timeScale(g,w,h,s,e){
 const divisions=w<380?2:4;
 for(let i=0;i<=divisions;i++){
  const a=s+(e-s)*i/divisions;
  text(g,xAt(a,w,s,e),h-10,fmt(a*B.h,2)+' τ',mute,i===divisions?'right':'center',12)
 }
}
function drawTrace(){
 const {g,w,h}=prep('trace'),[s,e]=windowBounds(),step=+$('sample').value,top=12,bot=h-29;
 const y=a=>top+(180-a)/360*(bot-top),x=i=>xAt(i,w,s,e),n=run.c.count;
 const crowded=n>6,front=j=>j===probe||j===n-1||j===0,baseRun=base?.run;
 const paths=layer('trace',run,[s,e,step,probe,historyID(baseRun)].join('/'),w,h,ctx=>{
  // Disturbance windows mark their actual schedule, before sample decimation.
  for(const ev of run.c.events||[]){
   const a=Math.max(s,ev.start/B.h),b=Math.min(e,(ev.start+ev.duration)/B.h);
   if(b<=a)continue;
   const focused=ev.ring<0||ev.ring===probe;
   ctx.fillStyle=rgba('#ffc579',focused?.105:.035);
   ctx.fillRect(x(a),top,Math.max(1,x(b)-x(a)),bot-top);
   ctx.fillStyle=rgba('#ffc579',focused?.92:.46);
   ctx.fillRect(x(a),top-6,Math.max(1,x(b)-x(a)),3)
  }
  for(const a of [180,0,-180]){
   text(ctx,40,y(a),a+'°',mute,'right',12);stroke(ctx,[[x(s),y(a)],[x(e),y(a)]],line);
  }
  timeScale(ctx,w,h,s,e);
  function lineplot(j,c,source,dash){
   if(dash)ctx.setLineDash([5,5]);
   ctx.beginPath();let last=null;
   for(let i=s;i<=e;i+=step){
    let f=source.frames[i],v=j<0?f.theta:f.rings[j].phase;
    if(v!==null)ctx[last===null||Math.abs(v-last)>180?'moveTo':'lineTo'](x(i),y(v));last=v
   }
   ctx.strokeStyle=c;ctx.lineWidth=j===probe?2.4:crowded&&!front(j)&&j>=0?1.08:1.6;ctx.stroke();ctx.setLineDash([]);
  }
  for(let j=0;j<n;j++)if(!front(j))lineplot(j,rgba(palette[j],crowded?.3:.85),run,false);
  lineplot(-1,'#b9c6da',run,true);
  for(let j=0;j<n;j++)if(front(j)&&j!==probe)lineplot(j,palette[j],run,false);
  lineplot(probe,palette[probe],run,false);
  if(baseRun&&baseRun.c.count>probe)lineplot(probe,'#f2cf62',baseRun,true);
 });
 projectLayer(g,paths);
 stroke(g,[[x(idx),top],[x(idx),bot]],'#839bb5');
 run.frames[idx].rings.forEach((r,i)=>{
  if(r.phase!==null&&i!==probe&&(!crowded||front(i)))dot(g,[x(idx),y(r.phase)],3,palette[i])
 });
 const angle=run.frames[idx].rings[probe].phase;
 if(angle!==null){let p=[x(idx),y(angle)];dot(g,p,5,ice);dot(g,p,3.3,palette[probe])}
}
// Build a single atlas per run. At coarse strides the selected sample is held
// until the next display sample. Scientific metrics continue to use all frames.
let activityAtlas;
function rasterFor(step,offset){
 const owner=historyID(run);
 if(activityAtlas?.owner===owner&&activityAtlas.step===step&&activityAtlas.offset===offset)return activityAtlas.canvas;
 const w=B.L,h=B.N*run.c.count;
 const canvas=activityAtlas?.canvas||document.createElement('canvas');
 canvas.width=w;canvas.height=h;
 const ctx=canvas.getContext('2d'),img=ctx.createImageData(w,h),v=img.data;
 for(let j=0;j<run.c.count;j++){
  const col=[1,3,5].map(i=>parseInt(palette[j].slice(i,i+2),16));
  for(let i=offset;i<w;i+=step){
   const rate=run.frames[i].rings[j].rate,end=Math.min(w-i,step);
   for(let row=0;row<B.N;row++){
    const level=clamp(rate[B.N-1-row]/55)**.66;
    const k=4*((j*B.N+row)*w+i);
    const r=11+level*(col[0]-11),g=23+level*(col[1]-23),b=39+level*(col[2]-39);
    for(let m=0;m<end;m++){
     const z=k+m*4;v[z]=r;v[z+1]=g;v[z+2]=b;v[z+3]=255
    }
   }
  }
 }
 ctx.putImageData(img,0,0);activityAtlas={canvas,owner,step,offset};return canvas;
}
function heatmap(g,w,h){
 const [s,e]=windowBounds(),step=+$('sample').value,n=run.c.count;
 const x=i=>xAt(i,w,s,e);
 const panel=layer('map',run,[s,e,step,probe].join('/'),w,h,ctx=>{
  const atlas=rasterFor(step,s%step),available=h-37,gap=n>8?2:5;
  const availableRows=available-gap*(n-1),extra=n>5?availableRows*.155:0,track=(availableRows-extra)/n;
  const targets=[],cue=[];
  for(let i=s;i<=e;i+=step){
   const f=run.frames[i];if(f.q)cue.push([x(i),(180-f.theta)/360])
  }
  let top=10;
  ctx.imageSmoothingEnabled=false;
  for(let j=0;j<n;j++){
   const hot=j===probe,hh=track+(hot?extra:0),c=palette[j];
   ctx.drawImage(atlas,s,j*B.N,e-s+1,B.N,x(s),top,x(e)-x(s),hh);
   if(hot){ctx.strokeStyle=rgba(c,.8);ctx.lineWidth=1;ctx.strokeRect(x(s),top,x(e)-x(s),hh)}
   text(ctx,40,top+hh/2,'R'+(j+1),c,'right',hh<18?11:13,true);
   targets.push({i:j,x:26,y:top+hh/2,rx:23,ry:hh*.51});
   if(hh>=55)for(const a of [180,-180])text(ctx,42,top+(a>0?7:hh-7),a+'°',mute,'right',11);
   const d=hh>30?2.5:1.7;
   ctx.fillStyle=hot?'#ffffffdb':'#ffffff9b';
   for(const [px,frac] of cue)ctx.fillRect(px-d/2,top+hh*frac-d/2,d,d);
   top+=hh+gap;
  }
  timeScale(ctx,w,h,s,e);return targets;
 });
 ringTargets=projectLayer(g,panel);
 stroke(g,[[x(idx),9],[x(idx),h-26]],ice,1.25);
}

// Topology is persistent. Node arcs encode instantaneous circular order. The
// moving bead is an illustration, gated by source activity at emission time.
function flow(g,w,h,f){
 const n=run.c.count,small=w<650;
 const graph=layer('flow',run,String(probe),w,h,cg=>{
  const pad=small?8:Math.min(100,w*.12),top=small?55:16;
  const grid=trackGrid(n,w-2*pad,h-top-46,1.33);
  const radius=Math.max(1,Math.min(28,grid.dx*.265,grid.dy*.326));
  const positions=Array.from({length:n},(_,i)=>{
   const [x,y]=grid.pos(i);
   return [x+pad,y+top]
  });
  const a=small?[w*.16,21]:[pad*.5,h*.26],b=small?[w*.5,21]:[pad*.5,h*.69],output=small?[w*.84,21]:[w-pad*.5,h*.46];
  const traces=[],details=[];
  function route(p,q,from,to,strength,delay,color,source=false){
   if(!strength)return;
   const dx=q[0]-p[0],dy=q[1]-p[1],len=Math.hypot(dx,dy),dist=Math.max(.0001,len);
   const live=incident(from,to),disabled=(from>=0&&run.c.lesion===from+1)||(to>=0&&run.c.lesion===to+1);
   const dense=run.edges.length>30;
   const alpha=disabled?.13:source?.38:live?.88:!dense?.42:run.edges.length<60?.25:.07;
   const arc=source?0:dist>(Math.max(grid.dx,grid.dy)*1.25)?Math.min(dist*.23,grid.dy*.57):Math.min(.1*dist,12);
   function point(t){
    return [p[0]+dx*t-dy/dist*arc*sin(t*Math.PI),p[1]+dy*t+dx/dist*arc*sin(t*Math.PI)]
   }
   // Only the baked edge shape is cached. Animation uses each edge's own delay.
   const boxEdge=Math.min(34/Math.max(.01,Math.abs(dx)),24/Math.max(.01,Math.abs(dy)));
   const lower=Math.min(.42,from===-1?boxEdge:(radius+2)/dist),upper=1-Math.min(.42,to===-1?boxEdge:(radius+3)/dist);
   const at=t=>point(lower+t*(upper-lower)),pts=Array.from({length:25},(_,i)=>at(i/24));
   if(strength<0)cg.setLineDash([4,3]);
   stroke(cg,pts,rgba(color,alpha),.7+Math.min(2,Math.abs(strength))*(live?1.48:.96));
   cg.setLineDash([]);
   const tip=at(1),pre=at(.92),angle=Math.atan2(tip[1]-pre[1],tip[0]-pre[0]),l=live?8:6;
   cg.beginPath();cg.moveTo(...tip);
   for(const a of [angle-.47,angle+.47])cg.lineTo(tip[0]-l*cos(a),tip[1]-l*sin(a));
   cg.closePath();cg.fillStyle=rgba(color,Math.min(1,alpha*1.7));cg.fill();
   if(!source&&live)details.push({from,to,strength,delay,color});
   if(!source&&!disabled&&(live||!dense))traces.push({from,to,at,color,delay});
  }
  for(let i=0;i<(run.c.wiring==='parallel'?n:1);i++){
   if(run.c.sensor)route(a,positions[i],-1,i,run.c.split,0,palette[0],true);
   if(run.c.prior)route(b,positions[i],-1,i,1-run.c.split,0,palette[1],true)
  }
  if(!small)route(positions[n-1],output,n-1,-1,1,0,ice,true);
  for(const hot of [false,true])for(const [from,to,gain=run.c.link,delay=run.c.delay] of run.edges){
   if(hot!==incident(from,to))continue;
   route(positions[from],positions[to],from,to,gain,delay,wireColor(from,gain))
  }
  if(details.length){
   const capacity=small?1:Math.min(3,Math.floor((w-70)/236)),visible=details.slice(0,capacity);
   const available=w-(details.length>visible.length?56:0);
   for(let i=0;i<visible.length;i++){
    const {from,to,strength,delay,color}=visible[i];
    const label='R'+(from+1)+' → R'+(to+1)+'   '+(strength>0?'+':'')+(Math.abs(strength)<.005?strength.toExponential(1):fmt(strength,2))+'   '+fmt(delay,2)+' τ';
    text(cg,(i+.5)*available/visible.length,h-17,label,color,'center',12)
   }
   if(visible.length<details.length)text(cg,w-16,h-17,'+'+(details.length-visible.length),mute,'right',12);
  }else text(cg,w*.5,h-16,'No inter-ring links at R'+(probe+1),mute,'center',12);
  return {positions,radius,a,b,output,traces}
 });
 const {positions,radius,a,b,output,traces}=projectLayer(g,graph);
 ringTargets=[];
 for(const {from,to,at,color,delay} of traces){
  if(interrupted(to,f.t,'cut','silence'))continue;
  const u=(f.t/delay)%1,power=pulsePower(from,f.t-u*delay),p=at(u);
  if(power>0){glow(g,p,7,color,power*.64);dot(g,p,2.2,rgba(ice,power))}
 }
 for(const [p,label,value,c] of [[a,'Sensor',f.q?fmt(f.theta,0)+'°':'off',palette[0]],[b,'Prior',f.p?'0°':'off',palette[1]],[output,small?'R'+n+' out':'Output',f.rings.at(-1).phase===null?'—':fmt(f.rings.at(-1).phase,0)+'°',ice]]){
  g.fillStyle='#112235';g.fillRect(p[0]-31,p[1]-18,62,39);
  text(g,p[0],p[1]-7,label,c,'center',12,true);text(g,p[0],p[1]+9,value,ice,'center',12)
 }
 f.rings.forEach((r,i)=>{
  const p=positions[i],hot=i===probe,disabled=run.c.lesion===i+1,color=disabled?'#8192a4':palette[i];
  ringTargets.push({i,x:p[0],y:p[1],rx:radius+8,ry:radius+8});
  const showOrder=radius>=21;
  glow(g,p,radius*1.65,color,hot?.38:.15);dot(g,p,radius,hot?'#1b3344':'#0b1826');
  if(hot){g.beginPath();g.arc(...p,radius+4,0,TAU);g.lineWidth=1.2;g.strokeStyle=ice;g.stroke()}
  g.beginPath();g.arc(...p,radius,0,TAU);g.lineWidth=2;g.strokeStyle=rgba(color,.24);g.stroke();
  if(r.order>0){
   g.beginPath();g.arc(...p,radius,-Math.PI/2,TAU*r.order-Math.PI/2);g.lineWidth=3;g.strokeStyle=color;g.stroke()
  }
  text(g,p[0],p[1]-(showOrder?7:0),'R'+(i+1),color,'center',radius<18?11:13,true);
  if(showOrder)text(g,p[0],p[1]+8,disabled?'off':'R '+fmt(r.order,2),mute,'center',10.5);
  if(disabled&&!showOrder)stroke(g,[[p[0]-8,p[1]+8],[p[0]+8,p[1]+8]],wireNegative,2);
  if(run.c.events?.length&&interrupted(i,f.t,'silence','kick','cut','blackout','noise','gain')){
   dot(g,[p[0]+radius*.7,p[1]-radius*.7],3.6,'#ffc579');
  }
 });
}

// Active-frame probabilities. Zero counts remain blank, never pseudocounted.
function statistics(g,w,h){
 const [s,e]=windowBounds(),ringColor=palette[probe],n=24,k=14;
 const panel=layer('statistics',run,[s,e,probe].join('/'),w,h,ctx=>{
  const counts=new Uint16Array(n),joint=new Uint16Array(n*k);
  let active=0;
  for(let index=s;index<=e;index++){
   const r=run.frames[index].rings[probe];if(r.phase===null)continue;
   const col=clamp(Math.floor((r.phase+180)/360*n),0,n-1);
   counts[col]++;active++;joint[col*k+clamp(Math.floor(r.order*k),0,k-1)]++
  }
  const small=w<570&&h>=290,W=small?w:w/2,H=small?h/2:h,high=Math.max(1,...counts);
  for(let l=0;l<2;l++){
   const x=47+(small?0:l*W),y=(small?H*l:0)+43,width=W-64,height=H-75;
   text(ctx,x-26,y-23,l?(W<245?'Surprisal':'Surprisal by angle and order'):'Angle occupancy',ice,'left',W<345?12:14,true);
   for(let a=0;a<=2;a++){
    const yy=y+height*a/2;stroke(ctx,[[x,yy],[x+width,yy]],line);
    text(ctx,x-5,yy,l?fmt(1-a/2,1):fmt(high*(1-a/2)/Math.max(active,1)*100,0)+'%',mute,'right',11);
    text(ctx,x+width*a/2,y+height+16,(a-1)*180+'°',mute,a===0?'left':a===2?'right':'center',12)
   }
   for(let i=0;i<n;i++){
    const left=x+width*i/n;
    if(!l){
     const hh=height*counts[i]/high;ctx.fillStyle=ringColor;ctx.fillRect(left+1,y+height-hh,width/n-2,hh)
    }else for(let j=0;j<k;j++)if(joint[i*k+j]){
     const surprisal=-Math.log(joint[i*k+j]/active);
     ctx.fillStyle=rgba(ringColor,.24+.76*surprisal/Math.max(.001,Math.log(active)));
     ctx.fillRect(left+.5,y+height*(k-1-j)/k,width/n-1,height/k-1)
    }
   }
   if(!active)text(ctx,x+width/2,y+height/2,'No active frames',mute,'center');
   if(l&&active&&W>354){
    const shift=x+width-71;
    for(let j=0;j<12;j++){ctx.fillStyle=rgba(ringColor,.24+.76*j/11);ctx.fillRect(shift+j*2,y-26,2,7)}
    text(ctx,shift+29,y-23,fmt(Math.log(active),1)+' nat',mute,'left',11)
   }
  }
 });
 projectLayer(g,panel)
}
function arena(g,w,h,f){
 const R=Math.min(h*.375,w*.365),center=[w*.5,h*.51],
 at=(deg,p=1)=>[center[0]+p*R*sin(deg*Math.PI/180),center[1]-p*R*cos(deg*Math.PI/180)];
 for(let r=1;r<=4;r++)stroke(g,Array.from({length:121},(_,i)=>at(3*i,r/4)),line);
 for(let i=0;i<360;i+=10){stroke(g,[at(i,.96),at(i,1.01)],mute);if(i%90===0)text(g,...at(i,1.15),B.wrap(i)+'°',mute,'center',12)}
 const [s]=windowBounds();
 for(let i=s+1;i<=idx;i++){
  let p=run.frames[i-1],q=run.frames[i],a=clamp(1-(idx-i)/130,.05,1);
  stroke(g,[at(p.goal),at(q.goal)],rgba('#ffb77c',a),3);
  stroke(g,[at(p.heading,.69),at(q.heading,.69)],rgba(palette[0],a),3);
 }
 const a=at(f.goal),b=at(f.heading,.69);
 stroke(g,[a,center],rgba('#ffb77c',.6),1.2);
 glow(g,a,24,'#ffb77c',.66);dot(g,a,6,'#ffb77c');
 glow(g,b,23,palette[0],.5);dot(g,b,5,palette[0]);
 g.beginPath();g.moveTo(...at(f.heading,.34));g.lineTo(...at(f.heading+137,.19));g.lineTo(...at(f.heading+180,.10));g.lineTo(...at(f.heading-137,.19));g.closePath();g.fillStyle=palette[0];g.fill();
 stroke(g,[at(f.heading,.33),b],palette[0],1.8);
 text(g,14,14,'Target '+fmt(f.goal,0)+'°','#ffb77c','left',13,true);
 text(g,w-14,14,'Heading '+fmt(f.heading,0)+'°',palette[0],'right',13,true);
 text(g,14,h-12,'Bearing '+fmt(f.theta,1)+'°',ice,'left',13);
 text(g,w-14,h-12,'Motor ×'+fmt(run.c.motor,2),mute,'right',13);
}

