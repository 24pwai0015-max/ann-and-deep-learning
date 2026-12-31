/* Deterministic ground-plane simulation. Metres, seconds and radians. No rendering dependencies. */
const Casa = (() => {
  const dist=(a,b)=>Math.hypot(a.x-b.x,a.z-b.z), pt=(x,z)=>({x,z})
  const wrap=a=>Math.atan2(Math.sin(a),Math.cos(a)), clamp=(n,a,b)=>Math.max(a,Math.min(n,b))
  const footprint=.34, space=.415, step=.25, dock=pt(-4.55,5.62)
  const fixtures=[], walls=[]
  function fixture(kind,x,z,w,d,yaw=0) {
    const obj={kind,x,z,w,d,yaw}
    fixtures.push(obj);return obj
  }
  function wall(x,z,w,d){walls.push(fixture('wall',x,z,w,d))}
  // The entrance hall opens into the two wings through 2 m wide arches.
  wall(-7.95,6.6,9.5,.2);wall(5.75,6.6,13.9,.2)
  wall(0,12.6,25.4,.2)
  for(const x of [-6.65,-3.7,4.5]){
    wall(x,7.6,.21,2);wall(x,11.6,.21,2)
  }
  for(const x of [-12.6,12.6])wall(x,9.6,.2,6)
  fixture('wash',-10.2,7.15,3.67,1.05)
  fixture('store',-11.95,10.56,1,3.74,Math.PI/2)
  fixture('workbench',-5.2,12,2.46,.86,Math.PI)
  fixture('entry',.38,12.34,3.26,.26,Math.PI)
  fixture('car',8.8,9.46,4.8,2.15,Math.PI/2)
  fixture('garage',9.02,12.32,6.21,.3,Math.PI)
  for(const x of [-2.6,3.19])fixture('plant',x,11.72,.99,.99)
  for(const sign of [-1,1]){
    wall(sign*12.6,.95,.2,11.3)
    for(const [a,b] of [[-4.6,-3.25],[-1.35,1.35],[3.45,6.6]])wall(sign*6,(a+b)/2,.22,b-a)
    wall(sign*9.32,-4.6,6.65,.2)
    wall(sign*5.45,-4.6,1.1,.2)
    wall(sign*1.45,-4.6,2.9,.2)
    wall(sign*7.15,0,2.3,.17)
    wall(sign*11.4,0,2.2,.17)
  }
  fixture('sofa',-.05,-1.32,3.58,1.02)
  fixture('table',0,.44,2.18,.97)
  fixture('chair',2.67,.49,1.28,1.38,-.64)
  fixture('chair',-2.81,.37,1.25,1.31,.74)
  // The high end of the staircase spans a passage to the dining room.
  fixture('stair',-5.15,.02,1.57,2.78)
  fixture('fireplace',5.53,-.1,.86,2.7,-Math.PI/2)
  fixture('piano',3.9,5.86,2.7,1,Math.PI)
  fixture('console',0,6.17,2.5,.62,Math.PI)
  for(const [x,z] of [[-5.43,4.08],[5.43,4.1],[5.36,-3.82],[-2.25,-4.05],[2.27,-4.05],[-11.9,-3.95],[12,5.95]]) fixture('plant',x,z,.82,.82)
  fixture('kitchen',-11.99,3.35,1,5.8,Math.PI/2)
  fixture('island',-9.42,3.5,1.34,3.15,Math.PI/2)
  fixture('shelf',-8.9,6.25,4.1,.5,Math.PI)
  fixture('dining',-9.6,-2.57,3.64,2.48)
  fixture('shelf',-9.3,-4.32,4.2,.48)
  fixture('shelf',9.2,-4.32,5.92,.48)
  fixture('shelf',12.21,-2.03,.5,3.5,-Math.PI/2)
  fixture('desk',9.55,-2.28,2.72,1.55)
  fixture('bed',11.05,3.89,2.79,2.44,-Math.PI/2)
  fixture('console',8.18,6.21,2.66,.5,Math.PI)
  fixture('fountain',0,-8.5,3.13,3.13)
  fixture('pool',8.57,-8.63,6.5,4.32)
  fixture('terrace',-8.58,-8.4,2.9,2.9)
  const bounds={x:12.45,front:12.45,back:-11.8}
  const rooms=[
    ['Salone',0,2.75],['Kitchen',-7.5,2.5],['Dining hall',-6.95,-2.35],
    ['Library & office',7.46,-2.3],['Guest suite',8.2,3.84],['Garden',-3.5,-7.5],
    ['Pool terrace',4.3,-8.65],['Charging bay',dock.x,dock.z],
    ['Grand entrance',0,10],['Service room',-5.24,10.6],['Laundry',-9.7,8.6],
    ['Storage',-10.42,11.15],['Garage',5.73,9.71]]
  const room=p=>p.z>6.6?p.x>4.5?'Garage':p.x> -3.7?'Grand entrance':p.x> -6.65?'Service room':p.z<9.6?'Laundry':'Storage':
    p.z<-4.6?p.x>3.6?'Pool terrace':'Garden':p.x< -6?p.z>0?'Kitchen':'Dining hall':
    p.x>6?p.z>0?'Guest suite':'Library & office':dist(p,dock)<1.25?'Charging bay':'Salone'
  const goods={
    water:{name:'Water',x:-8.74,z:3.16,y:1.05,stop:pt(-7.97,3.16)},
    coffee:{name:'Coffee',x:-8.74,z:4.4,y:1.05,stop:pt(-7.97,4.4)},
    book:{name:'Book',x:8.5,z:-1.84,y:.89,stop:pt(8.5,-.91)},
    keys:{name:'Keys',x:7.6,z:6.06,y:.89,stop:pt(7.6,5.35)},
    parcel:{name:'Parcel',x:.58,z:6.07,y:.89,stop:pt(.58,5.35)},
    tea:{name:'Tea',x:-9.54,z:1.98,y:1.05,stop:pt(-9.54,1.2)},
    towel:{name:'Towel',x:-9.34,z:7.52,y:1.03,stop:pt(-9.34,8.37)},
    document:{name:'Document',x:9.7,z:-1.89,y:.89,stop:pt(9.7,-.86)}
  }
  const people=[
    ['Lorenzo',2.67,.49,-.64,'water',true],['Isabella',-2.81,.37,.74,'tea',true],
    ['Marco',7.32,-3.37,.46,'keys'],['Sofia',-2.95,-9.7,-.24,'book'],
    ['Antonio',4.76,2.7,-Math.PI/2,'coffee'],['Giovanni',-10.94,4.6,Math.PI/2,'parcel'],
    ['Elena',9.04,1.01,-.97,'water']]
  const rect=(p,r,pad)=>Math.abs(p.x-r.x)<r.w/2+pad&&Math.abs(p.z-r.z)<r.d/2+pad
  function blocked(p,objects,pad=space) {
    return Math.abs(p.x)>bounds.x-pad||p.z>bounds.front-pad||p.z<bounds.back+pad||
      objects.some(r=>r.radius?dist(p,r)<r.radius+pad:rect(p,r,pad))
  }
  function clear(a,b,objects,pad=space){
    const dx=b.x-a.x,dz=b.z-a.z
    for(const r of objects){
      const x=r.x-a.x,z=r.z-a.z
      if(r.radius){
        const t=clamp((dx*x+dz*z)/(dx*dx+dz*dz||1),0,1)
        if(Math.hypot(x-t*dx,z-t*dz)<pad+r.radius)return false
        continue
      }
      const w=r.w/2+pad,d=r.d/2+pad
      if(Math.abs(x-dx/2)>w+Math.abs(dx/2)||Math.abs(z-dz/2)>d+Math.abs(dz/2))continue
      if(Math.abs(x*dz-z*dx)<=w*Math.abs(dz)+d*Math.abs(dx))return false
    }
    return true
  }
  function drag(p){return Math.abs(p.x)<3.85&&Math.abs(p.z-.2)<2.02?1.28:p.z< -4.6?1.16:1}
  function cost(a,b){
    const l=dist(a,b),n=Math.ceil(l*5)||1
    let weight=0
    for(let i=0;i<n;i++){const t=(i+.5)/n;weight+=drag(pt(a.x+t*(b.x-a.x),a.z+t*(b.z-a.z)))}
    return l*weight/n
  }
  // Eight-neighbour A* with a binary heap, swept clearance and line-of-sight simplification.
  function plan(a,b,objects){
    if(blocked(b,objects)||blocked(a,objects,footprint))return null
    const margin=blocked(a,objects)?footprint+.002:space
    if(clear(a,b,objects,margin)&&cost(a,b)<=dist(a,b)*1.01)return [b]
    const queue=[],best=new Map(),key=p=>Math.round(p.x/step)*200+Math.round(p.z/step)
    function push(p,g,prev){
      const k=key(p)
      if(g>=(best.get(k)??Infinity)-1e-8)return
      best.set(k,g)
      const node={p,g,f:g+dist(p,b),prev}
      let i=queue.length
      while(i>0&&queue[(i-1)>>1].f>node.f){queue[i]=queue[(i-1)>>1];i=(i-1)>>1}
      queue[i]=node
    }
    const origin={p:pt(a.x,a.z),g:0}
    for(let i=-1;i<=1;i++)for(let j=-1;j<=1;j++){
      const p=pt((Math.round(a.x/step)+i)*step,(Math.round(a.z/step)+j)*step)
      if(!blocked(p,objects)&&clear(a,p,objects,margin))push(p,cost(a,p),origin)
    }
    while(queue.length){
      const head=queue[0],last=queue.pop()
      if(queue.length){
        let i=0
        while(i*2+1<queue.length){
          let j=i*2+1
          if(j+1<queue.length&&queue[j+1].f<queue[j].f)j++
          if(queue[j].f>=last.f)break
          queue[i]=queue[j];i=j
        }
        queue[i]=last
      }
      const {p,g}=head
      if(g>best.get(key(p)))continue
      if(dist(p,b)<.51&&clear(p,b,objects)){
        let path=[{p:b,g:g+cost(p,b)}]
        for(let h=head;h;h=h.prev)path.push(h)
        path.reverse()
        const out=[]
        for(let i=0;i<path.length-1;){
          let j=path.length-1
          while(j>i+1&&(!clear(path[i].p,path[j].p,objects,i?space:margin)||
            cost(path[i].p,path[j].p)>path[j].g-path[i].g+.045))j--
          out.push(path[j].p);i=j
        }
        return out
      }
      for(let i=-1;i<=1;i++)for(let j=-1;j<=1;j++){
        const q=pt(p.x+i*step,p.z+j*step)
        if((i||j)&&!blocked(q,objects)&&clear(p,q,objects))push(q,g+cost(p,q),head)
      }
    }
    return null
  }
  function ranges(bot,objects){
    return Array.from({length:7},(_,i)=>{
      const a=bot.yaw+(i-3)*Math.PI/9
      for(let k=.35;k<4;k+=.05)if(blocked(pt(bot.x+k*Math.sin(a),bot.z+k*Math.cos(a)),objects,0))return +(k-.35).toFixed(2)
      return 3.65
    })
  }
  class Simulation {
    constructor(models=null){
      this.people=people.map(([name,x,z,yaw,item,seated])=>({name,x,z,yaw,item,seated,radius:.32,walk:0}))
      this.bot={x:-2.4,z:3.55,yaw:1.02,charge:84,speed:0,left:0,right:0,leftDist:0,rightDist:0,volts:11.58,amps:.18}
      this.time=0;this.path=[];this.queue=[];this.cargo=null;this.active=null;this.goal=null
      this.status='Ready';this.reason='Waiting for a request';this.events=[];this.samples=[]
      this.extras=[];this.done=0;this.failed=0;this.replans=0;this.metres=0;this.contacts=0;this.trail=[]
      this.dwell=0;this.retry=0;this.charging=false;this.divert=false;this.fault=false;this.manual=false
      this.roaming=true;this.autocall=false;this.nextCall=10;this.lastSample=0;this.energy=0;this.serial=0
      this.newest=null;this.cartDir=-1;this.deliveries={};this.door=false;this.waitTime=0
      this.history=[];this.visitor=null
      this.models=models
      this.loadWatts=0
      this.loadSeconds=0
      this.liveReserve=null
      this.ai=models?.evaluate(this.bot)
    }
    get fixed(){return fixtures.concat(this.extras,this.door?[{x:-6,z:2.4,w:.2,d:2.18}]:[])}
    get objects(){return this.fixed.concat(this.people.filter(p=>!p.seated))}
    log(msg){this.events.push({time:+this.time.toFixed(2),mission:this.active?.id||0,message:msg});this.reason=msg}
    order(item,who='Lorenzo',urgent=false){
      const person=this.people.find(p=>p.name===who)
      if(!goods[item]||!person||this.queue.length>=12)return false
      if(this.active?.item===item&&this.active.who===who||this.queue.some(q=>q.item===item&&q.who===who))return false
      const job={id:++this.serial,item,who,urgent,created:this.time}
      this.queue.push(job);this.log(who+' requested '+item)
      if(!this.active&&!this.manual&&!this.divert&&!this.fault)this.next()
      return true
    }
    next(){
      if(!this.queue.length||this.divert||this.fault||this.manual||this.active)return
      const score=j=> (j.urgent?25:0)+(this.time-j.created)*.55-dist(this.bot,goods[j.item].stop)
      this.queue.sort((a,b)=>score(b)-score(a))
      this.active=this.queue.shift();this.active.start=this.time;this.active.from=this.metres
      this.active.replans=this.replans;this.active.energyStart=this.energy
      delete this.deliveries[this.active.item]
      this.leg('Collecting',goods[this.active.item].stop)
    }
    leg(stage,target){
      this.goal=target;this.status=stage;this.dwell=0;this.waitTime=0;this.retry=0
      this.log(stage+' · '+room(target));this.route(false)
    }
    route(again=true){
      if(!this.goal)return
      if(again)this.replans++
      const objects=this.objects
      const walker=this.people[4]
      const margin=clamp(Math.min(dist(walker,this.bot),dist(walker,this.goal))-.77,0,.21)
      objects[objects.indexOf(walker)]={...walker,radius:walker.radius+margin}
      this.path=plan(this.bot,this.goal,objects)||[]
      this.retry=this.path.length?0:.9
      if(!this.path.length)this.log('Route blocked · waiting for access')
      else if(again)this.log('New route selected')
    }
    approach(person){
      const objects=this.objects
      for(const angle of [0,.52,-.52,1,-1,1.57,-1.57,Math.PI]){
        const r=person.seated?1.45:1.04,a=person.yaw+angle
        const p=pt(person.x+r*Math.sin(a),person.z+r*Math.cos(a))
        if(!blocked(p,objects))return p
      }
      return null
    }
    cancel(){
      if(this.active){this.log('Request cancelled');this.failed++;this.report('cancelled')}
      this.active=null;this.cargo=null;this.goal=null;this.path=[];this.dwell=0;this.divert=false;this.charging=false
      this.manual=false;this.status='Ready';this.brake()
    }
    report(outcome){
      const job=this.active
      this.history.push({id:job.id,item:job.item,resident:job.who,outcome,
        wait:this.active.start-job.created,duration:this.time-job.start,metres:this.metres-job.from,
        Wh:this.energy-job.energyStart,replans:this.replans-job.replans})
    }
    relocate(){
      if(!this.active||this.visitor||this.dwell)return false
      const p=this.people.find(p=>p.name===this.active.who)
      const where=room(p)==='Library & office'?pt(-3.65,-2.79):pt(10.81,-.93)
      const from=p.seated?this.approach(p):p
      if(!from||dist(from,this.bot)<.88)return false
      const path=plan(from,where,this.objects.filter(o=>o!==p))
      if(!path)return false
      p.seated=false;p.x=from.x;p.z=from.z;p.path=path;p.relocated=true
      this.visitor=p;this.log(p.name+' is walking to the '+room(where))
      return true
    }
    walkToRoom(dt){
      const p=this.visitor
      if(!p)return
      const q=p.path[0],d=dist(q,p)
      p.moving=false
      if(d<.035){
        p.path.shift()
        if(!p.path.length){
          this.visitor=null;p.yaw=-1.18;this.log(p.name+' arrived in the '+room(p))
          if(this.cargo&&this.active?.who===p.name&&!this.divert){
            const spot=this.approach(p)
            if(spot){this.goal=spot;this.route()}
          }
        }
        return
      }
      p.yaw=Math.atan2(q.x-p.x,q.z-p.z)
      const next=pt(p.x+Math.sin(p.yaw)*dt*1.05,p.z+Math.cos(p.yaw)*dt*1.05)
      if(blocked(next,this.fixed,.33)||dist(next,this.bot)<.89&&dist(next,this.bot)<dist(p,this.bot)){
        const path=plan(p,p.path.at(-1),[...this.objects.filter(o=>o!==p),{x:this.bot.x,z:this.bot.z,radius:.41}])
        if(path){p.path=path;return}
        this.visitor=null;this.log(p.name+' stopped to wait');return
      }
      p.x=next.x;p.z=next.z;p.moving=true;p.walk+=dt*6
    }
    brake(){this.bot.left=this.bot.right=this.bot.speed=0}
    go(p){
      if(this.active||this.divert||this.manual||blocked(p,this.objects))return false
      this.leg('Navigating',p);return true
    }
    home(){
      this.manual=false;this.divert=true;this.charging=false;this.leg('Returning',dock)
    }
    obstacle(p){
      const i=this.extras.findIndex(o=>dist(p,o)<.6)
      if(i>=0)this.extras.splice(i,1)
      else {
        if(blocked(p,this.objects,.45)||[this.bot,dock,...Object.values(goods).map(o=>o.stop),this.goal].filter(Boolean).some(t=>dist(p,t)<.92))return false
        this.extras.push({...p,radius:.4})
      }
      if(!this.dwell)this.route()
      return true
    }
    movePeople(dt){
      this.walkToRoom(dt)
      if(this.people[4].relocated)return
      const p=this.people[4];p.moving=false
      if(!this.roaming||this.active?.who===p.name&&this.cargo&&
         (this.dwell||this.time-this.pickupTime>=3||dist(p,this.bot)<1.65)||
         !this.active&&!this.goal&&!this.manual&&!this.done)return
      const x=p.x+this.cartDir*.72*dt, q=pt(x,p.z)
      if(Math.abs(x)>4.8||blocked(q,this.fixed,.33)||dist(q,this.bot)<1.05&&dist(q,this.bot)<dist(p,this.bot)){
        this.cartDir*=-1;return
      }
      p.x=x;p.moving=true;p.walk+=dt*5.2;p.yaw=this.cartDir*Math.PI/2
    }
    arrive(){
      this.brake()
      if(this.divert){
        this.charging=true;this.status='Charging';this.log('Docked · charging to 85%')
        this.goal=null;return
      }
      if(!this.active){this.goal=null;this.status='Ready';this.log('Destination reached');return}
      this.dwell=1.2
      const p=this.cargo?this.people.find(p=>p.name===this.active.who):goods[this.active.item]
      this.bot.yaw=Math.atan2(p.x-this.bot.x,p.z-this.bot.z)
      this.log(this.cargo?'Handing over '+this.cargo:'Loading '+this.active.item)
    }
    transfer(){
      const job=this.active
      if(!this.cargo){
        this.cargo=job.item;this.pickupTime=this.time
        this.leg('Delivering',this.approach(this.people.find(p=>p.name===job.who))||pt(this.bot.x,this.bot.z))
      }else{
        const person=this.people.find(p=>p.name===job.who)
        if(dist(this.bot,person)>1.7){this.status='Delivering';this.path=[];this.retry=.5;return}
        this.report('delivered')
        for(const [key,who] of Object.entries(this.deliveries))if(who===job.who)delete this.deliveries[key]
        this.deliveries[job.item]=job.who;this.done++
        this.newest={...job,duration:this.time-job.start,length:this.metres-job.from}
        this.log(goods[job.item].name+' delivered to '+job.who)
        this.active=null;this.goal=null;this.cargo=null;this.status='Delivered';this.next()
      }
    }
    drive(v,omega,dt){
      const b=this.bot
      const velocity=b.speed+clamp(v-b.speed,-2.6*dt,(this.cargo?1.05:1.65)*dt)
      b.yaw=wrap(b.yaw+omega*dt)
      const q=pt(b.x+Math.sin(b.yaw)*velocity*dt,b.z+Math.cos(b.yaw)*velocity*dt)
      if(blocked(q,this.objects,footprint)){
        this.brake()
        if(!this.manual){this.path=[];this.retry=.4}
        this.reason='Clearance stop';return
      }
      b.speed=velocity;b.left=b.speed+omega*.22;b.right=b.speed-omega*.22
      b.leftDist+=b.left*dt;b.rightDist+=b.right*dt
      this.metres+=dist(b,q);b.x=q.x;b.z=q.z
      if(!this.trail.length||dist(this.trail.at(-1),b)>.18)this.trail.push(q)
    }
    advance(dt,keys){
      const b=this.bot
      if(this.fault||b.charge<=0&&!this.charging){this.brake();this.reason=this.fault?'Motor fault · repair required':'Battery empty · reset required';return}
      if(this.charging){
        b.charge=Math.min(100,b.charge+5*dt)
        if(b.charge>=85){
          this.charging=this.divert=false;this.status='Ready';this.log('Charge restored')
          if(this.active){
            if(this.cargo)this.leg('Delivering',this.approach(this.people.find(p=>p.name===this.active.who))||pt(b.x,b.z))
            else this.leg('Collecting',goods[this.active.item].stop)
          }else this.next()
        }
        return
      }
      if(b.charge<=20&&!this.divert)this.home()
      if(this.manual){this.drive(keys.v||0,keys.w||0,dt);return}
      if(!this.divert&&this.ai?.returnEarly){
        this.log('Residual MLP · reserve '+this.ai.reserve.toFixed(1)+'% · early return')
        this.home()
      }
      if(!this.divert&&this.liveReserve!==null&&this.liveReserve<=20){
        this.log('Live power · 15 s projection at reserve · early return')
        this.home()
      }
      if(!this.active&&!this.goal)this.next()
      if(!this.goal){this.brake();return}
      if(this.dwell>0){this.dwell=Math.max(0,this.dwell-dt);if(!this.dwell)this.transfer();return}
      if(this.cargo&&!this.divert){
        const person=this.people.find(p=>p.name===this.active.who)
        if(dist(this.goal,person)>1.7||dist(this.goal,person)<.76){
          const p=this.approach(person)
          if(p){this.goal=p;this.route()}
          else{this.brake();this.reason='Waiting for handover space';return}
        }
      }
      if(this.retry>0){
        this.brake();this.waitTime+=dt;this.retry-=dt
        if(this.waitTime>18){this.cancel();this.log('No route · request assistance');return}
        if(this.retry<=0)this.route()
        return
      }
      while(this.path.length&&dist(b,this.path[0])<.042)this.path.shift()
      if(!this.path.length){this.arrive();return}
      const q=this.path[0],walker=this.people[4]
      if([walker,this.visitor].some(p=>p&&dist(p,b)<2.4&&!clear(b,q,[p],.369))){
        this.brake();this.route();return
      }
      const d=dist(q,b),err=wrap(Math.atan2(q.x-b.x,q.z-b.z)-b.yaw)
      if(Math.abs(err)>.06)b.speed=0
      const speed=Math.abs(err)>.06?0:Math.min(this.ai?.limit??Infinity,(this.cargo?.91:1.35)/drag(b),Math.sqrt(4.3*d),d/dt)
      this.drive(speed,clamp(err/dt,-2.9,2.9),dt)
      if(Math.abs(b.speed)>.1)this.waitTime=0
    }
    tick(dt=1/30,keys={}){
      this.time+=dt;this.movePeople(dt)
      if(this.autocall&&this.time>=this.nextCall){
        const p=this.people[Math.floor(this.time/28)%this.people.length]
        this.order(p.item,p.name);this.nextCall=this.time+28
      }
      if(this.models){
        const prev=this.ai
        this.ai=this.models.evaluate(this.bot,this.time)
        if(!this.manual&&!this.fault&&!this.charging&&this.ai.limit!==prev.limit){
          this.log('Floor camera · '+this.ai.photo.label+' · target ≤ '+this.ai.limit.toFixed(2)+' m/s')
        }
      }
      this.advance(dt,keys)
      const b=this.bot
      b.amps=this.fault?4.65:.18+(.77*(Math.abs(b.left)+Math.abs(b.right))+(this.cargo?.15:0))*drag(b)
      b.volts=9.4+.026*b.charge-.115*b.amps
      if(!this.charging){
        const watts=b.volts*b.amps
        const wh=watts*dt/3600
        this.energy+=wh;b.charge=Math.max(0,b.charge-wh*24)
        // Match the villa's 24 percentage points per Wh. Never feed
        // accelerated single-pack signals to the two-pack RoboBATT network.
        this.loadWatts+= (watts-this.loadWatts)*(this.loadSeconds ? -Math.expm1(-dt/3) : 1)
        this.loadSeconds+=dt
        this.liveReserve=this.loadSeconds>=3?Math.max(0,b.charge-15*this.loadWatts*24/3600):null
      }else{
        this.loadSeconds=this.loadWatts=0
        this.liveReserve=null
      }
      if(blocked(b,this.objects,footprint-.001))this.contacts++
      if(this.time-this.lastSample>=.5-1e-6){
        this.lastSample=this.time
        const row={t:this.time,id:this.active?.id||0,room:room(b),state:this.status,x:b.x,z:b.z,yaw:b.yaw,
          left:b.left,right:b.right,speed:b.speed,charge:b.charge,voltage:b.volts,current:b.amps,Wh:this.energy,
          metres:this.metres,nearest:Math.min(...ranges(b,this.objects)),replans:this.replans,contacts:this.contacts,
          cargo:this.cargo||'',completed:this.done,discharge_w:this.loadWatts,live_15s:this.liveReserve}
        if(this.ai){
          const {photo,window,start,forecast,reserve,limit,returnEarly}=this.ai
          Object.assign(row,{floor_frame:photo.id,frame_x:photo.x,frame_z:photo.z,frame_time:photo.time,cnn_label:photo.label,cnn_support:photo.support,
            robobatt_window:window,replay_charge:start,mlp_5min:forecast,adjusted_reserve:reserve,
            auto_target_limit:limit,mlp_warning:returnEarly,manual:this.manual,charging:this.charging})
        }
        for(const k in row)if(typeof row[k]==='number')row[k]=+row[k].toFixed(3)
        this.samples.push(row)
      }
    }
  }
  return {Simulation,fixtures,walls,room,rooms,goods,people,dist,pt,wrap,clamp,blocked,clear,plan,ranges,dock,footprint}
})()
if(typeof module!=='undefined')module.exports=Casa
