'use strict'
const assert=require('node:assert/strict')
const Casa=require('./sim.js'),data=require('./neural-data.js')
const extra=require('./battery-extra.js')
const ai=require('./neural.js').create(data,null,extra)
const legacy=require('./neural.js').create(data,null,null)
assert.equal(extra.expected.length,data.windows.length)
for(const [i,v] of extra.expected.entries())assert.ok(Math.abs(v-ai.projected(i))<.00002)
const sharpAI=require('./neural.js').create(data,null,extra,true)
const expectedSharp=require('./sharp-reference.json')
assert.equal(expectedSharp.length,data.windows.length)
for(const [i,v] of expectedSharp.entries())assert.ok(Math.abs(v-sharpAI.projected(i))<.00002)
const balanced=require('./neural.js').create(data,null,extra,'balanced')
const reference=require('./balanced-reference.json')
assert.equal(reference.length,data.windows.length)
for(const [i,v] of reference.entries())assert.ok(Math.abs(v-balanced.projected(i))<.00002)
if(process.argv.includes('--keras')){
  const targets=require('../outputs/casa_autonoma/keras.json')
  assert.deepEqual(targets.digest,data.digest)
  assert.ok(targets.photos.length>100)
  assert.equal(targets.forecasts.length,data.windows.length)
  let cnnError=0,mlpError=0
  for(const p of targets.photos){
    const y=ai.visual(Buffer.from(p.rgb,'base64'))
    assert.equal(y.label,data.labels[p.scores[1]*data.carpetWeight>p.scores[0]?1:0])
    cnnError=Math.max(cnnError,...p.scores.map((v,k)=>Math.abs(y.scores[k]-v)))
  }
  for(const [i,y] of targets.forecasts.entries())mlpError=Math.max(mlpError,Math.abs(y-legacy.projected(i)))
  console.log('Maximum absolute errors against Keras',{cnnError,mlpError})
  assert.ok(cnnError<.00002&&mlpError<.00002)
}
function run(m,until){
  for(let i=0;i<6000;i++){
    m.tick()
    assert.equal(m.contacts,0)
    if(until(m))return
  }
  assert.fail(m.reason)
}
// Standalone simulation has no renderer. Exercise the idle camera fallback,
// then use captured frames to test the control loop when available.
assert.equal(ai.evaluate({x:0,z:0,yaw:0,charge:84}).photo.label,'N/A')
let models=ai
if(process.argv.includes('--camera')){
  const fs=require('node:fs')
  const html=fs.readFileSync(require.resolve('../outputs/casa_autonoma/floor-check.html'),'utf8')
  const samples=JSON.parse(html.match(/<pre id="report">(.*?)<\/pre>/)[1])
  let index=0
  models=require('./neural.js').create(data,()=>Buffer.from(samples[index++%samples.length].rgb,'base64'),extra)
}
const m=new Casa.Simulation(models)
m.order('water','Lorenzo')
run(m,s=>s.done)
assert.equal(m.deliveries.water,'Lorenzo')
const caps=new Set(m.samples.map(r=>r.auto_target_limit))
if(models!==ai){
  assert.ok(caps.size>1)
  assert.ok(m.samples.every(r=>r.cnn_support>0))
}
assert.ok(m.samples.every(r=>Number.isFinite(r.mlp_5min)))
console.log('Water for Lorenzo',{seconds:m.time,metres:m.metres,contacts:m.contacts,targets:[...caps],
  frames:new Set(m.samples.map(r=>r.floor_frame)).size,windows:new Set(m.samples.map(r=>r.robobatt_window)).size})
const baseline=new Casa.Simulation()
baseline.order('water')
baseline.bot.charge=21
baseline.tick()
assert.ok(!baseline.divert)
for(const decoder of [ai,balanced]){
const test=new Casa.Simulation(decoder)
test.order('water')
run(test,s=>s.cargo)
test.bot.charge=21
test.tick()
assert.ok(test.divert&&test.bot.charge>20&&test.ai.reserve<=20.25)
assert.ok(test.events.some(e=>e.message.includes('Residual MLP')))
console.log('Early diversion at 21%, forecast',test.ai.forecast)
run(test,s=>s.charging)
assert.equal(test.cargo,'water')
run(test,s=>!s.charging)
assert.ok(test.bot.charge>=85)
run(test,s=>s.done)
assert.equal(test.deliveries.water,'Lorenzo')
assert.equal(test.events.filter(e=>e.message.includes('early return')).length,1)
console.log('Charged, resumed with water and delivered. Contacts:',test.contacts)
}
const live=new Casa.Simulation()
live.order('water')
run(live,s=>s.loadSeconds>3&&s.loadWatts>9)
live.bot.charge=20.5
live.tick()
assert.ok(live.liveReserve<=20)
live.tick()
assert.ok(live.divert&&live.bot.charge>20)
assert.ok(live.events.some(e=>e.message.includes('Live power')))
run(live,s=>s.charging)
assert.equal(live.liveReserve,null)
run(live,s=>s.done)
console.log('Live voltage/current diversion, reset and recovery passed.')
