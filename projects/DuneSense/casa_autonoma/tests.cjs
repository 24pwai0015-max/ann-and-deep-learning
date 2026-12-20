/* Standalone simulation regression checks. Run with node tests.cjs. */
'use strict'
const assert=require('node:assert/strict')
const C=require('./sim.js')
const models=process.argv.includes('--baseline')?null:require('./neural.js').create(require('./neural-data.js'))
const make=()=>new C.Simulation(models)
function run(m,until,max=4500){
  for(let i=0;i<max;i++){
    m.tick()
    assert.equal(m.contacts,0,JSON.stringify([m.status,m.bot.x,m.bot.z,m.reason]))
    if(until(m))return
  }
  assert.fail(JSON.stringify({goal:m.goal,bot:m.bot,reason:m.reason,request:m.active}))
}
let count=0
for(const item of [...Object.keys(C.goods),'detour']){
  for(const [name] of C.people){
    const m=make(),closed=item==='detour'
    assert.ok(m.order(closed?'water':item,name))
    if(closed){m.door=true;m.route()}
    if(count%9===3){
      for(let i=0;i<125;i++)m.tick()
      m.bot.charge=12
    }
    run(m,m=>m.done)
    assert.equal(m.deliveries[closed?'water':item],name)
    assert.equal(m.failed,0)
    count++
  }
}
console.log(count,'delivery trials passed with no contact, including seven detours.')
for(const [name,x,z] of C.rooms){
  const m=make()
  assert.ok(m.go({x,z}),name)
  run(m,m=>!m.goal)
  assert.equal(m.reason,'Destination reached',name)
  assert.ok(C.dist(m.bot,{x,z})<.05)
}
console.log(C.rooms.length,'destinations reached.')
for(const [who] of C.people){
  const m=make()
  m.order('water',who)
  for(let i=0;i<25;i++)m.tick()
  assert.ok(m.relocate())
  run(m,m=>m.done===1)
  const person=m.people.find(p=>p.name===who)
  assert.equal(C.room(person),who==='Marco'?'Salone':'Library & office')
  assert.ok(C.dist(person,m.bot)<1.7)
  assert.equal(m.history[0].outcome,'delivered')
}
console.log('All seven changed delivery destinations passed.')
{
 const m=make()
 for(const p of C.people)assert.ok(m.order(p[4],p[0]))
 run(m,m=>m.done===7,15000)
 assert.equal(m.failed,0)
 assert.equal(m.queue.length,0)
}
{
 const m=make()
 m.order('water','Lorenzo');run(m,m=>m.cargo)
 m.bot.charge=12
 run(m,m=>m.charging)
 assert.ok(C.dist(m.bot,C.dock)<.05)
 assert.equal(m.cargo,'water')
 run(m,m=>!m.charging)
 assert.ok(m.bot.charge>=85)
 run(m,m=>m.done)
 assert.equal(m.deliveries.water,'Lorenzo')
}
{
 const m=make()
 m.order('parcel','Elena')
 m.order('coffee','Isabella')
 m.order('tea','Sofia',true)
 assert.equal(m.order('tea','Sofia'),false)
 m.cancel();m.tick()
 assert.equal(m.active.who,'Sofia')
 m.fault=true
 const before={...m.bot}
 for(let i=0;i<60;i++)m.tick()
 assert.equal(C.dist(before,m.bot),0)
 assert.equal(m.bot.speed,0)
 m.fault=false
 run(m,m=>m.done===2)
 assert.ok(m.samples.length>4)
}
{
 const m=make()
 m.order('water');const path=m.path.slice()
 assert.ok(m.obstacle({x:-4.26,z:2.84}))
 assert.notDeepEqual(m.path,path)
 run(m,m=>m.done)
 assert.ok(m.obstacle({x:-4.26,z:2.84}))
 assert.equal(m.extras.length,0)
}
{
 const m=make()
 assert.equal(m.go({x:0,z:.44}),false)
 assert.equal(m.go({x:28,z:16}),false)
 assert.equal(m.obstacle(C.dock),false)
 assert.equal(m.obstacle(m.bot),false)
 m.manual=true
 for(let i=0;i<400;i++)m.tick(1/30,{v:1,w:0})
 assert.equal(m.contacts,0)
 assert.equal(C.ranges(m.bot,m.objects).length,7)
}
console.log('Queue, urgency, battery diversion, payload, stall, obstacles and manual checks passed.')
