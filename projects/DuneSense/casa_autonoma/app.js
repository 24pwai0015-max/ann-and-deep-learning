/* Desktop controls, fixed-step clock and research readout. */
'use strict'
const by=id=>document.getElementById(id)
function startCasa(){
 const view=Villa.create(by('world'))
 const local=location.origin==='http://127.0.0.1:8767'
 const requested=new URLSearchParams(location.search).get('cnn')
 const mode=local&&['mobile','compare','adaptive','live','multi'].includes(requested)?requested:'compact'
 const batteryMode=new URLSearchParams(location.search).get('battery')
 const sharp=batteryMode==='sharp'?true:batteryMode==='legacy'?false:'balanced'
 const models=MobileFloor.attach(CasaAI.villa(CasaWeights,view,Casa.dock,sharp),view,mode)
 by('modeBox').hidden=by('mobileHelp').hidden=!local
 by('cnnMode').value=mode
 by('cnnMode').onchange=()=>location.href='index.html?cnn='+by('cnnMode').value+(sharp===true?'&battery=sharp':sharp===false?'&battery=legacy':'')+(view.mode===4?'&film=1':'')+'#delivery'
 by('pair').hidden=mode==='compact'
 const describe=p=>!p.rgb?'Outside scope':p.unfamiliar?(p.mobile&&mode==='multi'?'Unknown · '+p.mobile.label+'?':'Unknown · slow'):p.live&&p.support!==null?(p.support<.85?'Unsure · ':'')+p.label+' · '+Math.round(p.support*100)+'%':p.support===null?p.label+' · '+p.mobile.margin.toFixed(2):p.label+' · '+Math.round(p.support*100)+'%'
 let sim=new Casa.Simulation(models),paused=false,speed=1,tab='',timer,placing=false,lastMessage=0,ctxAudio
 const keys=new Set(), names=['Follow rover','First person','Floor plan','Director tracking','Range sensors','Free camera']
 const fmt=n=>n.toFixed(1), point=Casa.pt
 const options=(id,items)=>items.forEach(([key,label])=>by(id).add(new Option(label,key)))
 options('who',sim.people.map(p=>[p.name,p.name]))
 options('item',Object.entries(Casa.goods).map(([key,p])=>[key,p.name]))
 options('room',Casa.rooms.map(([name],i)=>[i,name]))
 function notify(s){
   by('feedback').hidden=false;by('feedback').textContent=s;clearTimeout(timer)
   timer=setTimeout(()=>by('feedback').hidden=true,3000)
 }
 function tone(f=620){
   if(!by('sound').checked)return
   ctxAudio??=new AudioContext()
   const osc=ctxAudio.createOscillator(),amp=ctxAudio.createGain()
   osc.frequency.value=f;amp.gain.value=.047;amp.gain.exponentialRampToValueAtTime(.001,ctxAudio.currentTime+.42)
   osc.connect(amp);amp.connect(ctxAudio.destination);osc.start();osc.stop(ctxAudio.currentTime+.44)
 }
 const button=(id,fn)=>by(id).onclick=fn
 const check=(id,fn)=>by(id).onchange=e=>fn(e.target.checked)
 function panel(name=''){
   tab=name
   by('panel').hidden=!name
   for(const btn of document.querySelectorAll('[data-tab]')){
     const on=btn.dataset.tab===name
     btn.classList.toggle('on',on);by(btn.dataset.tab).hidden=!on
   }
   update()
 }
 document.querySelectorAll('[data-tab]').forEach(btn=>btn.onclick=()=>panel(tab===btn.dataset.tab?'':btn.dataset.tab))
 document.querySelector('.close').onclick=()=>panel()
 function camera(n){
   view.setMode(n);placing=false;panel()
   document.body.classList.toggle('director',n===4)
   Array.from(by('cameras').children).forEach((b,i)=>b.classList.toggle('on',i+1===n))
 }
 names.forEach((name,i)=>{
   const b=document.createElement('button');b.innerHTML='<kbd>0'+(i+1)+'</kbd>'+name
   b.onclick=()=>camera(i+1);by('cameras').append(b);if(!i)b.className='on'
 })
 button('mapButton',()=>camera(view.mode===3?1:3))
 function order(item,person){
   if(sim.manual){notify('Leave manual drive to assign a mission.');return}
   if(!sim.order(item,person,by('urgent').checked)){notify('Request already listed or queue full.');return}
   paused=false;by('urgent').checked=false;tone();panel()
 }
 button('start',()=>order('water','Lorenzo'))
 button('order',()=>order(by('item').value,by('who').value))
 by('who').onchange=()=>by('item').value=sim.people.find(p=>p.name===by('who').value).item
 function command(e){
   e.preventDefault()
   const phrase=by('words').value.trim().toLowerCase().replace(/[.!?]+$/,'')
   if(['charge','return to base','go home'].includes(phrase)){sim.home();panel();return}
   const target=Casa.rooms.find(([name])=>phrase==='go to '+name.toLowerCase()||phrase==='go to the '+name.toLowerCase())
   if(target){by('room').value=Casa.rooms.indexOf(target);by('go').click();return}
   const words=phrase.split(/\s+/),which=Object.keys(Casa.goods).find(k=>words.includes(k))
   const recipient=sim.people.find(p=>words.includes(p.name.toLowerCase()))
   if(!which||!['bring','deliver','get','fetch'].includes(words[0])||!recipient&&!words.includes('me')){notify('Try “Bring Marco coffee” or “Go to kitchen”.');return}
   order(which,recipient?.name||'Lorenzo');by('words').value=''
 }
 by('phrase').onsubmit=command
 button('clear',()=>{sim.queue=[];update()})
 button('relocate',()=>{
   if(!sim.relocate()){notify('Wait for a clear walking path and an active request.');return}
   camera(3);notify(sim.reason)
 })
 button('cancel',()=>{sim.cancel();update()})
 button('speed',()=>{speed=speed===4?1:speed*2;by('speed').textContent=speed+'×'})
 button('pause',()=>{paused=!paused;update()})
 button('manual',()=>{
   if(sim.active||sim.goal||sim.divert){notify('Cancel the current task before taking control.');return}
   sim.manual=!sim.manual;sim.status=sim.manual?'Manual':'Ready'
   sim.brake();camera(1)
 })
 button('go',()=>{
   const [name,x,z]=Casa.rooms[by('room').value]
   if(sim.go(point(x,z))){paused=false;panel()}else notify('Finish the current job or choose a clear destination.')
 })
 button('home',()=>{sim.home();paused=false;panel()})
 button('block',()=>{camera(3);placing=true;update()})
 button('door',()=>{
   if(!sim.door&&[sim.bot,...sim.people].some(p=>Math.abs(p.x+6)<.59&&Math.abs(p.z-2.4)<1.56)){
     notify('Wait until the doorway is clear.');return
   }
   sim.door=!sim.door;sim.route();update()
 })
 button('low',()=>{sim.bot.charge=12;panel();paused=false})
 button('forecastTest',()=>{
   if(sim.manual||sim.divert||sim.fault){notify('Use autonomous drive away from the charger.');return}
   sim.bot.charge=21;sim.log('Charge set to 21% for MLP test');panel();paused=false
 })
 button('fault',()=>{sim.fault=!sim.fault;sim.log(sim.fault?'Drive disabled':'Drive restored');update()})
 check('roaming',v=>sim.roaming=v);check('auto',v=>{sim.autocall=v;sim.nextCall=sim.time+4})
 check('route',v=>view.route=v);check('night',applyEnvironment);check('sound',()=>tone())
 by('quality').onchange=e=>{eco=false;view.quality=e.target.value}
 button('reset',()=>{
   sim=new Casa.Simulation(models);paused=false;speed=1;lastMessage=0;by('speed').textContent='1×'
   by('auto').checked=false;by('roaming').checked=true;by('urgent').checked=false
   camera(1);notify('Simulation reset')
 })
 function save(type){
   const rows=sim.samples,cols=Object.keys(rows[0]||{})
   if(!cols.length){notify('Wait for the first telemetry reading.');return}
   const data=type==='csv'?[cols.join(','),...rows.map(r=>cols.map(k=>r[k]).join(','))].join('\r\n'):
     JSON.stringify({source:'Casa Autonoma 3D simulation',units:'m, s, rad, A, V, Wh',checkpoints:{...CasaWeights.digest,batteryDecoder:sharp==='balanced'?'Phase 2F balanced':sharp?'standard43 T=0.2':'residual44+standard43 T=0.5',requestedCNN:mode,spatialFallback:!!models.unavailable},inputs:'Rendered floor camera and RoboBATT replay',missions:sim.history,events:sim.events,telemetry:rows},null,2)
   const a=document.createElement('a');a.href=URL.createObjectURL(new Blob([data],{type:type==='csv'?'text/csv':'application/json'}))
   a.download='Casa-simulation-'+Date.now()+'.'+type;a.click();setTimeout(()=>URL.revokeObjectURL(a.href),2000)
 }
 button('csv',()=>save('csv'));button('json',()=>save('json'))
 addEventListener('keydown',e=>{
   if(e.target.matches('input,select,textarea')&&e.code!=='Escape')return
   if(e.ctrlKey||e.metaKey||e.altKey)return
   if(e.code==='Space')e.preventDefault()
   keys.add(e.code)
   if(e.repeat)return
   if(/^Digit[1-6]$/.test(e.code))camera(+e.code.slice(-1))
   if(e.code==='KeyH'){by('hud').hidden=!by('hud').hidden;panel()}
   if(e.code==='Escape'){
     if(tab||placing){placing=false;panel();return}
     sim.queue=[];sim.cancel();by('auto').checked=sim.autocall=false;by('hud').hidden=false;update()
   }
   if(e.code==='Space')by('pause').click()
 })
 addEventListener('keyup',e=>keys.delete(e.code));addEventListener('blur',()=>keys.clear())
 let pointer
 const canvas=by('world')
 canvas.onpointerdown=e=>{canvas.setPointerCapture(e.pointerId);pointer={x:e.clientX,y:e.clientY,move:0}}
 canvas.onpointermove=e=>{
   if(!pointer)return
   const x=e.clientX-pointer.x,y=e.clientY-pointer.y
   pointer.move+=Math.hypot(x,y);pointer.x=e.clientX;pointer.y=e.clientY
   if(pointer.move>3)view.drag(x,y)
 }
 canvas.onpointercancel=()=>pointer=null
 canvas.onpointerup=e=>{
   if(!pointer||pointer.move>3){pointer=null;return}
   pointer=null;const hit=view.pick(e.clientX,e.clientY)
   if(!hit)return
   if(typeof hit==='string'){
     by('who').value=hit;by('who').onchange();panel('orders')
   }else if(placing){
     if(!sim.obstacle(hit))notify('Choose clear floor away from people and objects.')
     else notify('Floor plan updated. Press Esc to finish.')
   }else if(view.mode===3&&!tab){
     if(!sim.go(hit))notify('Select clear ground while the rover is idle.')
   }else panel()
 }
 canvas.onwheel=e=>view.zoom(e.deltaY)
 const map=by('map').getContext('2d')
 function drawMap(){
   const g=map,b=sim.bot
   g.setTransform(1,0,0,1,0,0);g.clearRect(0,0,348,348)
   g.translate(174,174);g.scale(12,12);g.translate(-b.x*.28,-b.z*.25)
   for(const f of sim.fixed){
     g.fillStyle=f.kind==='wall'?'#e1bc80':f.kind==='pool'?'#457778':'#876341'
     if(f.radius){g.beginPath();g.arc(f.x,f.z,f.radius,0,2*Math.PI);g.fill()}
     else g.fillRect(f.x-f.w/2,f.z-f.d/2,f.w,f.d)
   }
   function dot(p,c,r){g.fillStyle=c;g.beginPath();g.arc(p.x,p.z,r,0,Math.PI*2);g.fill()}
   for(const p of sim.people)dot(p,'#ffebc5',.19)
   dot(Casa.dock,'#64bcfb',.37)
   if(sim.goal)dot(sim.goal,'#ffbd55',.39)
   g.strokeStyle='#7effdf';g.lineWidth=.145;g.beginPath();g.moveTo(b.x,b.z)
   for(const p of sim.path)g.lineTo(p.x,p.z)
   g.stroke();g.translate(b.x,b.z);g.rotate(-b.yaw)
   g.fillStyle='#90ffde';g.beginPath();g.moveTo(0,.93);g.lineTo(-.58,-.59);g.lineTo(0,-.34);g.lineTo(.58,-.59);g.closePath();g.fill()
 }
 let eco=false,fps=0
 function research(){
   const b=sim.bot
   const {photo,window,start,forecast,reserve,limit}=sim.ai
   const cells=[['Elapsed',fmt(sim.time)+' s'],['Frame rate',fps+' fps'],['Position (x, z)',fmt(b.x)+', '+fmt(b.z)+' m'],
     ['Floor frame #'+photo.id,describe(photo)],
     ['Auto speed target','≤ '+limit.toFixed(2)+' m/s'],
     ['RoboBATT #'+window+' · 5 min',fmt(start)+'% → '+fmt(forecast)+'%'],
     ['Adjusted reserve',sim.charging?'Charging':fmt(reserve)+'%'],
     ['Live power · smoothed',sim.charging?'Charging':fmt(sim.loadWatts)+' W'],
     ['Live reserve · 15 s',sim.liveReserve===null?'Waiting':fmt(sim.liveReserve)+'%'],
     ['Left / right wheel',fmt(b.left)+' / '+fmt(b.right)+' m/s'],['Travel',fmt(sim.metres)+' m'],['Voltage / current',fmt(b.volts)+' V / '+fmt(b.amps)+' A'],
     ['Energy used',sim.energy.toFixed(3)+' Wh'],['Nearest ray hit',Math.min(...Casa.ranges(b,sim.objects)).toFixed(2)+' m'],
     ['Replans / contacts',sim.replans+' / '+sim.contacts],['Completed / cancelled',sim.done+' / '+sim.failed]]
   by('values').innerHTML=cells.map(([k,v])=>'<span>'+k+'</span><b>'+v+'</b>').join('')
   by('log').innerHTML=sim.events.slice(-4).reverse().map(e=>fmt(e.time)+'s  '+e.message).join('<br>')||'No requests yet'
   const g=by('graph').getContext('2d');g.clearRect(0,0,640,144)
   const rows=sim.samples.slice(-100)
   for(const [k,col,max] of [['charge','#85efcf',100],['current','#f3c274',5],['speed','#9abfff',1.5]]){
     g.strokeStyle=col;g.lineWidth=3;g.beginPath()
     rows.forEach((r,i)=>g.lineTo(i*6.42,139-134*Math.abs(r[k])/max));g.stroke()
   }
   const finished=sim.history.filter(row=>row.outcome==='delivered')
   by('summary').textContent=finished.length?finished.length+' delivered · '+
     fmt(finished.reduce((n,j)=>n+j.duration,0)/finished.length)+' s average · '+
     Math.round(finished.length/sim.history.length*100)+'% of closed requests':'No completed deliveries yet'
   const h=by('heat').getContext('2d')
   h.setTransform(14,0,0,14,180,180);h.clearRect(-13,-13,26,26)
   for(const r of sim.fixed){
     h.fillStyle=r.kind==='wall'?'#d4b77f':'#624d3a'
     if(r.w)h.fillRect(r.x-r.w/2,r.z-r.d/2,r.w,r.d)
   }
   h.fillStyle='rgba(246,170,66,.21)'
   for(const p of sim.samples)h.fillRect(Math.floor(p.x*2)/2,Math.floor(p.z*2)/2,.5,.5)
   h.strokeStyle='#72ffe0';h.beginPath();h.lineWidth=.085
   for(const p of sim.trail)h.lineTo(p.x,p.z)
   h.stroke()
 }
 function applyEnvironment(){
   const night=by('night').checked,light=by('lightTest').selectedIndex
   view.night(night)
   view.environment(by('finish').selectedIndex,light?light+1:+night)
   models.invalidate()
 }
 by('finish').onchange=by('lightTest').onchange=applyEnvironment
 let lastPhoto=null
 function update(){
   const b=sim.bot,job=sim.active,active=!!(sim.goal||job||sim.divert||sim.manual)
   const {photo,reserve}=sim.ai
   if(photo!==lastPhoto){
     const g=by('photo').getContext('2d'),img=g.createImageData(32,32)
     for(let i=0;photo.rgb&&i<1024;i++){
       img.data.set(photo.rgb.subarray(i*3,i*3+3),4*i);img.data[4*i+3]=255
     }
     g.putImageData(img,0,0);lastPhoto=photo
     by('vision').textContent=describe(photo)
   }
   if(mode!=='compact'){
     const mobile=(mode==='mobile'||photo.live||photo.unfamiliar)&&!models.unavailable
     by('cnnName').textContent=mobile?'MobileNetV2':'Spatial'
     by('vision').textContent=describe(photo)
     const prior=models.latest
     const pending=prior?'Last #'+prior.id+' · '+(prior.unknown?'Unknown':prior.r.label)+' · '+prior.r.ms.toFixed(0)+' ms':'Comparing…'
     by('pair').textContent=models.unavailable?'Offline · spatial fallback':!photo.rgb?'':!photo.mobile?pending:(mobile?'Spatial '+photo.compact:'MobileNetV2 '+photo.mobile.label)+' · '+photo.mobile.ms.toFixed(1)+' ms (224 px)'
   }
   by('reserve').textContent=sim.charging?'Charging':fmt(reserve)+'% reserve'
   const title='Casa Autonoma 3D · '+(paused?'Paused':sim.status)+' · CNN + MLP'
   if(document.title!==title)document.title=title
   by('title').textContent=job?Casa.goods[job.item].name+' for '+job.who:sim.divert?'Charging bay':sim.manual?'Manual drive':sim.goal?Casa.room(sim.goal):sim.done?'Delivery complete':'Water for Lorenzo'
   const action=sim.status==='Delivered'&&sim.newest?sim.newest.who+' received '+sim.newest.item:
    sim.status==='Ready'?Casa.room(b)+' · Ready for service':sim.charging?'Docked · Charging to 85%':sim.dwell?sim.reason:sim.manual?'WASD · Steer and drive':sim.status+' · '+Casa.room(sim.goal||b)
   by('stage').textContent=paused?'Paused':sim.fault?'Motor fault · Open controls':sim.retry>0?'Waiting for a clear route':action
   by('start').hidden=active
   by('start').innerHTML=sim.done?'New request <span>›</span>':'Start delivery <span>›</span>'
   by('start').onclick=()=>sim.done?panel('orders'):order('water','Lorenzo')
   by('missionDetails').hidden=!active
   by('bar').firstElementChild.style.width=(sim.charging?Math.min(100,b.charge/85*100):sim.cargo?74:sim.dwell?48:25)+'%'
   by('detail').textContent=(sim.cargo?'Carrying '+sim.cargo:Casa.room(b))+'  ·  '+fmt(Math.abs(b.speed))+' m/s'
   by('pause').textContent=paused?'▶':'Ⅱ'
   by('battery').querySelector('span').textContent=Math.round(b.charge)+'%'
   by('battery').querySelector('b').style.width=b.charge+'%'
   by('battery').querySelector('i').style.color=b.charge>20?'#85efcf':'#ffaf64'
   by('location').textContent=Casa.room(b)
   by('count').textContent=sim.queue.length||''
   by('manual').textContent=sim.manual?'Exit manual':'Manual drive'
   by('door').textContent=sim.door?'Open kitchen':'Close kitchen'
   by('fault').textContent=sim.fault?'Repair drive':'Motor fault'
   by('badge').hidden=!placing&&view.mode===1&&!sim.manual
   by('badge').textContent=placing?'Click to add or erase a planter · Esc to finish':sim.manual?'Manual · WASD':names[view.mode-1]
   if(tab==='orders'){
     by('relocate').hidden=!sim.active||!!sim.visitor
     const jobs=by('jobs')
     const markup=(job?'<b>Active · '+job.who+' · '+job.item+'</b>':'')+sim.queue.map((q,i)=>'<div class="row">'+(q.urgent?'Priority · ':'')+q.who+' · '+q.item+'<button data-job="'+i+'">Remove</button></div>').join('')||'No pending requests'
     if(jobs.innerHTML!==markup)jobs.innerHTML=markup
   }
   if(tab==='lab')research()
   if(lastMessage!==sim.events.length){
     lastMessage=sim.events.length
     if(sim.status==='Delivered')tone(870)
     if(['New route selected','Docked · charging to 85%','Charge restored','No route · request assistance'].includes(sim.reason))notify(sim.reason)
   }
   drawMap()
 }
 by('jobs').onclick=e=>{if(e.target.dataset.job!==undefined){sim.queue.splice(+e.target.dataset.job,1);update()}}
 let lastDraw=-Infinity,prev=performance.now(),elapsed=0,frames=0,total=0,acc=0,stamp=0
 const input=(a,b)=>Number(keys.has(a))-Number(keys.has(b))
 function loop(now){
   const real=Math.max(0,(now-prev)/1000),dt=clampTime(real);prev=now;total+=real
   if(total>=1){
     fps=Math.round(frames/total);frames=0;total=0
     if(by('quality').value==='Auto'&&fps<19&&!eco){
       view.quality='Eco';eco=true
     }
   }
   const forward=input('KeyW','KeyS'),left=input('KeyA','KeyD')
   if(view.mode===6)view.fly(forward,-left,dt)
   if(!paused){
     elapsed+=dt;acc+=dt*speed
     const asyncMode=mode==='multi'||mode==='adaptive'||mode==='live'
     // Async inference must not pause the fixed-step controller.
     if(!asyncMode&&models.pending)acc=Math.min(acc,1/30)
     while(acc>=1/30&&(asyncMode||!models.pending)){
       if(!asyncMode&&mode!=='compact'){
         models.evaluate(sim.bot,sim.time+1/30)
         if(models.pending)break
       }
       sim.tick(1/30,view.mode===6?{}:{v:forward*1.1,w:left*2.7})
       acc-=1/30
     }
   }
   if(now-stamp>=110){update();stamp=now}
   if(!models.pending||now-lastDraw>120){view.draw(sim,elapsed);lastDraw=now;frames++
       if(location.search.includes('benchmark=1'))window.dispatchEvent(new CustomEvent('villaFrame',{detail:{done:sim.done,contacts:sim.contacts,water:sim.deliveries.water,failed:sim.failed,offline:!!models.unavailable}}))}
   requestAnimationFrame(loop)
 }
 function clampTime(dt){return Math.max(0,Math.min(.25,dt))}
 if(new URLSearchParams(location.search).has('film'))camera(4)
 if(location.hash==='#delivery')order('water','Lorenzo')
 by('loading').hidden=true;by('hud').hidden=false;update();requestAnimationFrame(loop)
}
try{startCasa()}catch(e){by('loading').textContent='The 3D scene could not start. Check WebGL in Chrome or Edge. '+e.message;console.error(e)}
