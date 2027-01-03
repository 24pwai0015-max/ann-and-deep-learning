const {chromium}=require(process.env.PLAYWRIGHT_PATH||'playwright'),fs=require('fs')
;(async()=>{
 const b=await chromium.launch({channel:'chrome',args:['--use-angle=swiftshader','--enable-unsafe-swiftshader']})
 try{
 const p=await b.newPage({viewport:{width:800,height:600}})
 p.on('pageerror',console.error)
 await p.goto('http://127.0.0.1:8767/compare.html')
 await p.waitForFunction(()=>window.failure||window.samples,null,{timeout:360000})
 if(await p.evaluate(()=>window.failure))throw Error(await p.evaluate(()=>window.failure))
 console.log(await p.evaluate(()=>[false,true].flatMap(n=>['TILE','CARPET'].map(t=>{const a=samples.filter(x=>x.night===n&&x.truth===t);return [n,t,...['compact','label'].map(k=>a.filter(r=>r[k]===t).length)]}))))
 await p.waitForFunction(()=>window.failure||window.result,null,{timeout:480000})
 const result=await p.evaluate(()=>window.result||window.failure)
 if(!result.rows)throw Error(result)
 const {rows,missions}=result
 console.log(missions)
 for(const k of ['compactMs','ms','roundtrip']){
   const times=rows.map(r=>r[k]).sort((a,b)=>a-b)
   console.log(k,'median',(times[63]+times[64])/2,'p95',times[121])
 }
 const assert=require('node:assert/strict')
 assert.equal(rows.length,128)
 for(const key of ['compact','label'])console.log(key,rows.filter(r=>r[key]===r.truth).length,'/ 128')
 fs.mkdirSync('../outputs/casa_autonoma',{recursive:true})
 fs.writeFileSync('../outputs/casa_autonoma/paired2b.json',JSON.stringify(result,null,2))
 for(const run of missions){
   assert.equal(run.recipient,'Lorenzo')
   assert.equal(run.contacts,0)
 }
 }finally{await b.close()}
})()
