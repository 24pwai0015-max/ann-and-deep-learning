'use strict'
const assert=require('node:assert/strict')
const mobile=require('./mobile.js')
const rgb=new Uint8Array(224*224*3)
const outcome={label:'WOOD',margin:.4,confidence:.93,ms:13}
const reply=data=>async()=>({ok:true,json:async()=>data})
async function test(){
 const original=global.fetch,guard=mobile.unfamiliar
 try{
   for(const bad of [{confidence:1.1},{confidence:-.1},{ms:NaN},{label:'GRAVEL'}]){
     global.fetch=reply({...outcome,...bad})
     await assert.rejects(mobile.predict(rgb,'/multi'))
   }
   mobile.unfamiliar=()=>false
   let photo
   const make=()=>({id:1,x:0,z:0,time:0,label:'TILE',support:.99,rgb})
   const ai=mobile.attach({evaluate:()=>({photo,limit:1.35}),invalidate(){}},{floorFrame:()=>rgb},'multi')
   photo=make()
   global.fetch=reply(outcome)
   assert.equal(ai.evaluate({},0).limit,.7)
   await ai.pending
   assert.equal(photo.label,'WOOD')
   assert.equal(photo.support,.93)
   photo=make()
   global.fetch=reply({...outcome,confidence:.84})
   ai.evaluate({},0)
   await ai.pending
   assert.equal(photo.label,'UNKNOWN')
   assert.equal(photo.support,0)
   photo=make()
   global.fetch=reply(outcome)
   ai.evaluate({},0)
   ai.invalidate()
   await ai.pending
   assert.equal(ai.latest,null)
   assert.equal(photo.label,'TILE')
   photo=make()
   global.fetch=async()=>({ok:false})
   ai.evaluate({},0)
   await ai.pending
   assert.equal(ai.unavailable,true)
   assert.equal(ai.evaluate({},0).limit,.7)
   console.log('Three-class labels, calibration rejection, reset and offline limits passed')
 }finally{global.fetch=original;mobile.unfamiliar=guard}
}
test().catch(e=>{console.error(e);process.exitCode=1})
