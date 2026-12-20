/* Grade the live camera test page dumped by headless Edge or Chrome. */
'use strict'
const fs=require('node:fs'),path=require('node:path'),assert=require('node:assert/strict')
const data=require('./neural-data.js'),ai=require('./neural.js').create(data)
const dir=path.join(__dirname,'../outputs/casa_autonoma')
const final=process.argv.includes('--final')
const html=fs.readFileSync(path.join(dir,final?'floor-final.html':'floor-check.html'),'utf8')
const samples=JSON.parse(html.match(/<pre id="report">(.*?)<\/pre>/)[1])
const results={}, rejected=[]
for(const {night,label,rgb,x,z,yaw} of samples){
  const key=(night?'evening':'day')+' '+label
  const p=ai.visual(Buffer.from(rgb,'base64'))
  const group=results[key]??={total:0,correct:0,below70:0}
  group.total++
  if(p.label===label)group.correct++
  else rejected.push({night,label,x,z,yaw,predicted:p.label,support:p.support})
  if(p.support<.7)group.below70++
}
assert.equal(Object.keys(results).length,4)
for(const group of Object.values(results))assert.equal(group.total,32)
const report={digest:data.digest.indoor,carpetWeight:data.carpetWeight,results,accuracy:1-rejected.length/samples.length,rejected}
console.table(results)
console.log('Rendered floor accuracy',report.accuracy)
if(final){
  report.mission=JSON.parse(html.match(/<pre id="mission">(.*?)<\/pre>/)[1])
  assert.equal(report.mission.digest,report.digest)
  assert.equal(report.mission.recipient,'Lorenzo')
  assert.equal(report.mission.contacts,0)
  assert.ok(report.mission.observations>10)
  console.log(report.mission)
}
fs.writeFileSync(path.join(dir,final?'floor-final.json':'floor-results.json'),JSON.stringify(report,null,2))
