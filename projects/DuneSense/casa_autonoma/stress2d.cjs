const {chromium}=require(process.env.PLAYWRIGHT_PATH||'playwright'),fs=require('fs')
;(async()=>{
 const b=await chromium.launch({channel:'chrome',args:['--use-angle=swiftshader','--enable-unsafe-swiftshader']})
 try{
 const p=await b.newPage({viewport:{width:800,height:600}})
 p.on('pageerror',console.error)
 await p.goto('http://127.0.0.1:8767/stress.html?multi')
 await p.waitForFunction(()=>window.failure||window.result,null,{timeout:1200000})
 const rows=await p.evaluate(()=>window.result||window.failure)
 if(!Array.isArray(rows))throw Error(rows)
 fs.mkdirSync('../outputs/casa_autonoma',{recursive:true})
 fs.writeFileSync('../outputs/casa_autonoma/stress2d.json',JSON.stringify(rows))
 for(const group of [...new Set(rows.map(r=>r.style+'-'+r.light))]){
 const a=rows.filter(r=>r.style+'-'+r.light===group)
 console.log(group,a.length,...['multi'].map(k=>a.filter(r=>r[k]===r.truth).length))}
 require('node:assert/strict').equal(rows.length,512)
 }finally{await b.close()}
})()