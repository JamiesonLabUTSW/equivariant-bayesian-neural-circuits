/* Learning views. All positions in CSS pixels. Rates share a fixed square-root
 * scale, so fading activity survives the same visual mapping at every epoch. */
(function(root){
'use strict';
const pi=Math.PI, tau=2*pi, deg=pi/180, cap=50;
const ink='#edf5ff',muted='#aabed6',goal='#ffda7e',negative='#ff9087';
const colors=['#65ebd3','#b6a0ff','#74caff','#ec9acb','#ffb083'];
const names=['Memory A','Memory B','Relay 1','Relay 2','Output'];
const geometry=new WeakMap(),rasters=new WeakMap();
const clamp=(x,lo,hi)=>Math.max(lo,Math.min(hi,x));
const rateNorm=v=>Math.sqrt(clamp(v/cap,0,1));
const axis=Array.from({length:180},(_,i)=>[Math.cos((i*2-180)*deg),-Math.sin((i*2-180)*deg)]);
const pt=(a,r)=>[r*Math.cos(a*deg),-r*Math.sin(a*deg)];
const tint=(color,a)=>color+Math.round(clamp(a,0,1)*255).toString(16).padStart(2,'0');
const format=x=>x==null?'—':Math.round(x)+'°';
function label(g,x,y,str,c=muted,size=13,align='center',bold=false){
 g.font=(bold?'600 ':'')+size+'px system-ui, sans-serif';
 g.fillStyle=c;g.textAlign=align;g.textBaseline='middle';g.fillText(str,x,y)
}
function line(g,x,y,xx,yy,c,w=1){
 g.beginPath();g.moveTo(x,y);g.lineTo(xx,yy);g.strokeStyle=c;g.lineWidth=w;g.stroke()
}
function dot(g,x,y,r,c,stroke=0){
 g.beginPath();g.arc(x,y,r,0,tau);
 if(stroke){g.strokeStyle=c;g.lineWidth=stroke;g.stroke()}
 else {g.fillStyle=c;g.fill()}
}
function diamond(g,x,y,r){
 g.save();g.translate(x,y);g.rotate(pi/4);g.fillStyle=goal;g.strokeStyle='#544220';
 g.lineWidth=1;g.fillRect(-r,-r,2*r,2*r);g.strokeRect(-r,-r,2*r,2*r);g.restore()
}
function graphLayout(w,h){
 const small=w<500,mid=w<615;
 const r=Math.min(.128*w,.25*h-17,98),left=mid?.15:.16;
 const x=[left,mid?.5:.495,mid?.831:.824],high=Math.max(r+8,h*(small?.20:.25)-8),low=Math.min(h-r-26,h*(small?.76:.75)-8);
 return [[x[0],high],[x[0],low],[x[1],high],[x[1],low],[x[2],h*.5-7]].map(([xx,y],i)=>({
  x:xx*w,y,r:r*(i===4?(small?1.13:1.18):1),i
 }))
}
function edge(g,a,b,w,selected){
 const c=w<0?negative:colors[a.i],thickness=clamp(.85+Math.abs(w)*1.65,.85,4.2);
 const d=Math.hypot(b.x-a.x,b.y-a.y),angle=Math.atan2(b.y-a.y,b.x-a.x),a0=a.r+3,a1=d-b.r-4;
 const hot=selected===a.i||selected===b.i;
 const strength=clamp(Math.abs(w),0,1),opacity=w===0?.17:(hot?.52:.31)+strength*.4;
 const arrow=Math.min(6+thickness,(a1-a0)*.37);
 if(a1-a0<5)return;
 g.save();g.translate(a.x,a.y);g.rotate(angle);
 line(g,a0,0,a1-arrow,0,'#0d1b2b',thickness+4);
 if(w<0||w===0)g.setLineDash(w<0?[5,4]:[1.5,4]);
 line(g,a0,0,a1-arrow*.7,0,tint(c,opacity),thickness);g.setLineDash([]);
 if(w!==0){
  g.beginPath();g.moveTo(a1,0);g.lineTo(a1-arrow,-arrow*.52);g.lineTo(a1-arrow,arrow*.52);g.closePath();
  g.fillStyle=tint(c,opacity);g.fill()
 }
 g.restore();
}
function ring(g,p,state,c,target,selected,big){
 const {x,y,r}=p,k=state.rate;g.save();g.translate(x,y);
 let glow=g.createRadialGradient(0,0,r*.23,0,0,r*1.38);
 glow.addColorStop(0,tint(c,selected?.16:.08));glow.addColorStop(1,tint(c,0));
 dot(g,0,0,r*1.38,glow);
 dot(g,0,0,r,'#0c1a2ae0');
 const foot=r*.445;
 for(const f of [.445,.69,.933])dot(g,0,0,r*f,tint(c,f===.445?.37:.19),.85);
 for(let a=0;a<360;a+=15){
  const base=a%90===0?.935:.97;
  if(a%45===0)line(g,...pt(a,foot),...pt(a,r*.93),tint(c,.14));
  line(g,...pt(a,r*base),...pt(a,r),tint(c,a%90===0?.68:.36),a%90===0?1.4:1)
 }
 dot(g,0,0,r+.4,tint(c,selected?.88:.39),selected?1.65:.9);
 // 180 individual samples preserve the angular extent of the bump.
 g.beginPath();
 for(let i=0;i<180;i++){
  const [u,v]=axis[i],rad=foot+rateNorm(k[i])*r*.486;
  if(i)g.lineTo(u*rad,v*rad);else g.moveTo(u*rad,v*rad)
 }
 g.closePath();g.fillStyle=tint(c,.15);g.fill();g.lineWidth=r>65?1.75:1.25;
 g.strokeStyle=tint(c,.94);g.stroke();
 g.beginPath();
 for(let i=0;i<180;i++){
  const [u,v]=axis[i],rad=foot+rateNorm(k[i])*r*.486;
  g.moveTo(u*foot,v*foot);g.lineTo(u*rad,v*rad)
 }
 g.strokeStyle=tint(c,r<58?.34:.52);g.lineWidth=1;g.stroke();
 dot(g,0,0,foot-1,'#0d1a2b');
 if(state.phase!=null){
  const tip=pt(state.phase,r*.91);
  line(g,...pt(state.phase,foot*.93),...tip,ink,big?2:1.45);
  dot(g,...tip,big?3.7:2.6,ink)
 }
 if(target!=null){
  g.setLineDash([3,3]);line(g,...pt(target,foot),...pt(target,r),goal,1.5);g.setLineDash([]);
  diamond(g,...pt(target,r*1.012),big?4.6:3.45)
 }
 const size=big?Math.min(29,r*.21):clamp(r*.24,10.5,19);
 if(big)label(g,0,r*.112,'PHASE',muted,12);
 label(g,0,big?-r*.05:0,format(state.phase),ink,size,'center',true);
 g.restore();
}
function key(g,w,h,solo,heat=false){
 const tiny=w<465,fs=w<310?11:tiny?12:13,y=h-13;
 const rate=w<320?'√Rate 0–50':'Rate 0–50 (√)';
 const parts=solo?[rate,'Phase','Goal']:[rate,tiny?'+ link':'Positive',tiny?'− link':'Negative','Goal'];
 g.font=fs+'px system-ui, sans-serif';
 const widths=parts.map(t=>g.measureText(t).width+23);
 const total=widths.reduce((a,b)=>a+b,0),gap=clamp((w-total-12)/(parts.length-1),5,24);
 let x=(w-total-gap*(parts.length-1))/2;
 parts.forEach((txt,i)=>{
  if(i===0&&heat){
   const grad=g.createLinearGradient(x,y,x+16,y);grad.addColorStop(0,'#091523');grad.addColorStop(1,colors[0]);
   g.fillStyle=grad;g.fillRect(x,y-5,16,10)
  }
  else if(i===0)for(let k=0;k<5;k++)line(g,x+2+k*3,y+5,x+2+k*3,y+2-k*2,colors[0],1.8);
  else if(i===parts.length-1)diamond(g,x+8,y,3.5);
  else if(i===1&&heat)dot(g,x+8,y,3.1,ink);
  else if(i===1)line(g,x,y,x+16,y,solo?ink:colors[0],1.8);
  else {g.setLineDash([4,2]);line(g,x,y,x+16,y,negative,1.8);g.setLineDash([])}
  label(g,x+23,y,txt,muted,fs,'left');x+=widths[i]+gap
 })
}
function network(g,w,h,opts,hit){
 const {trace,at,edges,selected}=opts,frame=trace.frames[at],nodes=graphLayout(w,h-27);
 g.save();
 if(frame.t<4)g.globalAlpha=.24;
 for(const [i,j,v] of edges)edge(g,nodes[i],nodes[j],v,selected);
 g.restore();
 for(const p of nodes){
  const i=p.i,hot=selected===i,c=colors[i];
  ring(g,p,frame.rings[i],c,i===4?trace.example.target:null,hot,false);
  const text=w<340?['A','B','R3','R4','Output'][i]:w<450?['A','B','Relay 1','Relay 2','Output'][i]:names[i];
  label(g,p.x,p.y+p.r+15,text,c,w<460?13:14,'center',true);
  hit.regions.push({i,x:p.x,y:p.y+6,rx:p.r+4,ry:p.r+18})
 }
 key(g,w,h,false)
}
function graphScale(g,trace,x,y,w,h,hit,solo){
 const T=trace.frames.at(-1).t;
 const toX=t=>x+w*t/T;
 hit.plot={x,y,w,h,n:trace.frames.length};
 const small=w<330;
 const segments=solo?[[0,2,'Cue'],[2,T,'Delay']]:[[0,2,'Cues'],[2,4,'Delay'],[4,T,trace.instruction]];
 for(const [a,b,name] of segments){
  if(a>0){g.setLineDash([3,3]);line(g,toX(a),y-5,toX(a),y+h,muted+'76');g.setLineDash([])}
  label(g,toX((a+b)/2),y-15,name,muted,small?12:13);
 }
 for(let i=0;i<=4;i++){
  const t=T*i/4;label(g,toX(t),y+h+15,i===4?t+' τ':String(t),muted,small?12:13,i===0?'left':i===4?'right':'center')
 }
 return toX
}
function turn(g,w,h,{trace,at,selected},hit){
 const stack=w<540,avail=h-23;
 const r=stack?Math.min(.285*avail,w*.33):Math.min(w*.207,avail*.395);
 const center={x:stack?w/2:w*.241,y:stack?r+16:avail/2,r};
 ring(g,center,trace.frames[at].rings[0],colors[0],trace.example.target,selected===0,true);
 hit.regions.push({...center,i:0,rx:r,ry:r});
 const left=stack?58:w*.49+28,top=stack?r*2+57:avail*.19,xw=w-left-23,ht=(stack?avail-30:avail*.81)-top;
 const toY=a=>top+ht*(180-a)/360,frames=trace.frames;
 const toX=graphScale(g,trace,left,top,xw,ht,hit,true);
 g.fillStyle='#08152190';g.fillRect(left,top,xw,ht);
 for(const a of (ht>135?[180,90,0,-90,-180]:[180,0,-180])){
  line(g,left,toY(a),left+xw,toY(a),'#29435b');
  label(g,left-8,toY(a),String(a)+'°',muted,12,'right')
 }
 const ty=toY(trace.example.target);
 g.setLineDash([4,4]);line(g,left,ty,left+xw,ty,goal+'bb');g.setLineDash([]);diamond(g,left+xw,ty,3.4);
 let prev=null;
 for(let i=0;i<frames.length;i++){
  const f=frames[i],a=f.rings[0].phase;
  if(a!=null&&prev!=null&&Math.abs(a-prev)<180){
   line(g,toX(frames[i-1].t),toY(prev),toX(f.t),toY(a),i<=at?ink:'#68829b69',2)
  }
  prev=a;
 }
 const x=toX(frames[at].t),a=frames[at].rings[0].phase;
 line(g,x,top-4,x,top+ht,colors[0],1.15);
 if(a!=null)dot(g,x,toY(a),4,colors[0]);
 key(g,w,h,true)
}
function atlas(trace,canvas){
 const prior=rasters.get(trace);
 if(prior)return prior;
 const n=trace.frames[0].rings.length,w=trace.frames.length,h=181*n;
 const layer=typeof OffscreenCanvas==='function'?new OffscreenCanvas(w,h):
  typeof document!=='undefined'?document.createElement('canvas'):new canvas.constructor(w,h);
 layer.width=w;layer.height=h;
 const g=layer.getContext('2d'),img=g.createImageData(w,h),d=img.data;
 for(let j=0;j<n;j++){
  const col=colors[j],red=parseInt(col.slice(1,3),16),green=parseInt(col.slice(3,5),16),blue=parseInt(col.slice(5,7),16);
  for(let i=0;i<w;i++){
   const rates=trace.frames[i].rings[j].rate;
   // Duplicate −180° at +180° for the periodic seam.
   for(let a=0;a<=180;a++){
    const v=rateNorm(rates[a%180]),off=((181*j+180-a)*w+i)*4;
    d[off]=9+(red-9)*v;d[off+1]=21+(green-21)*v;d[off+2]=35+(blue-35)*v;d[off+3]=255
   }
  }
 }
 g.putImageData(img,0,0);rasters.set(trace,layer);return layer
}
function map(g,w,h,{trace,at,selected},hit,canvas){
 const n=trace.frames[0].rings.length,single=n===1,small=w<535;
 const left=small?79:132,top=29,right=20,bottom=h-50;
 const W=w-left-right,dh=(bottom-top+6)/n;
 const im=atlas(trace,canvas);
 // Include endpoints with sample centers on the exact time-axis ticks.
 const dx=W/(im.width-1);
 for(let j=0;j<n;j++){
  const y=top+dh*j,ht=dh-6,hot=j===selected;
  hit.regions.push({i:j,top:y,bottom:y+ht});
  g.drawImage(im,0,181*j,im.width,181,left-dx*.5,y-ht/360,W+dx,ht+ht/180);
  g.lineWidth=hot?1.4:.9;g.strokeStyle=hot?colors[j]+'dd':'#30495e';g.strokeRect(left-dx*.5,y,W+dx,ht);
  const labelText=single?'Ring':small?'R'+(j+1):names[j];
  label(g,small?8:15,y+ht/2,labelText,colors[j],small?13:14,'left',true);
  for(const a of (single?[180,90,0,-90,-180]:[180,0,-180])){
   const yy=y+(180-a)/360*ht;
   label(g,left-8,clamp(yy,y+7,y+ht-7),String(a)+'°',muted,12,'right');
   if(Math.abs(a)!==180)line(g,left,yy,left+W,yy,'#7691a94a');
  }
  if(j===n-1)diamond(g,left+W,y+(180-trace.example.target)/360*ht,3.6)
 }
 const toX=graphScale(g,trace,left,top,W,bottom-top,hit,single),frame=trace.frames[at],x=toX(frame.t);
 line(g,x,top-5,x,bottom+2,ink,1.35);
 for(let j=0;j<n;j++){
  const a=frame.rings[j].phase;
  if(a!=null){
   const y=top+dh*j+(dh-6)*(180-a)/360;
   dot(g,x,y,4.6,'#0c1626');dot(g,x,y,3.1,ink);
  }
 }
 key(g,w,h,true,true)
}
function draw(canvas,opts){
 const w=canvas.clientWidth,h=canvas.clientHeight,ratio=Math.min(2,root.devicePixelRatio||1);
 if(!w||!h||!opts.trace?.frames?.length)return;
 const px=Math.round(w*ratio),py=Math.round(h*ratio);
 if(canvas.width!==px||canvas.height!==py){canvas.width=px;canvas.height=py}
 const g=canvas.getContext('2d');g.save();g.setTransform(ratio,0,0,ratio,0,0);
 g.clearRect(0,0,w,h);g.lineCap='round';g.lineJoin='round';
 const hit={regions:[],plot:null};geometry.set(canvas,hit);
 if(opts.mode==='map')map(g,w,h,opts,hit,canvas);
 else if(opts.trace.frames[0].rings.length===1)turn(g,w,h,opts,hit);
 else network(g,w,h,opts,hit);
 g.restore();
}
function pick(canvas,x,y){
 for(const p of geometry.get(canvas)?.regions||[]){
  if(p.top!=null?y>=p.top&&y<=p.bottom:((x-p.x)/p.rx)**2+((y-p.y)/p.ry)**2<=1)return p.i
 }
 return -1
}
function pickTime(canvas,x,y){
 const p=geometry.get(canvas)?.plot;
 return !p||x<p.x-4||x>p.x+p.w+4||y<p.y-5||y>p.y+p.h+5?-1:clamp(Math.round((x-p.x)*(p.n-1)/p.w),0,p.n-1)
}
root.LearnVis={draw,pick,pickTime};
})(globalThis);
