const {chromium}=require(process.env.PLAYWRIGHT_PATH||'playwright'),fs=require('fs')
;(async()=>{
 const b=await chromium.launch({channel:'chrome',args:['--use-angle=swiftshader','--enable-unsafe-swiftshader']})
 try{
 const p=await b.newPage({viewport:{width:800,height:600}})
 const errors=[]
 p.on('pageerror',e=>errors.push(e.message))
 await p.goto('http://127.0.0.1:8767/stress.html?multi')
 await p.waitForFunction(()=>window.failure||window.result,null,{timeout:1200000})
 const rows=await p.evaluate(()=>window.result||window.failure)
 if(!Array.isArray(rows))throw Error(rows)
 fs.mkdirSync('../outputs/casa_autonoma',{recursive:true})
 const assert=require('node:assert/strict')
 assert.deepEqual(errors,[])
 assert.equal(rows.length,512)
 assert.ok(rows.every(r=>Number.isFinite(r.confidence)&&r.confidence>=0&&r.confidence<=1))
 fs.writeFileSync('../outputs/casa_autonoma/stress2e.json',JSON.stringify(rows))
 const summarize=a=>({
    n:a.length, correct:a.filter(r=>r.multi===r.truth).length,
    accepted:a.filter(r=>!r.unknown).length,
    acceptedCorrect:a.filter(r=>!r.unknown&&r.multi===r.truth).length,
    medianMs:a.map(r=>r.ms).sort((x,y)=>x-y)[Math.floor(a.length/2)]
 })
 const report={original:summarize(rows.filter(r=>r.style===0)),alternate:summarize(rows.filter(r=>r.style!==0))}
 for(const group of Object.values(report))assert.equal(group.n,256)
 console.log(report)
 fs.writeFileSync('../phase2d-results/stress2e.json',JSON.stringify(report,null,2))
 for(const group of [...new Set(rows.map(r=>r.style+'-'+r.light))]){
 const a=rows.filter(r=>r.style+'-'+r.light===group)
 console.log(group,a.length,...['multi'].map(k=>a.filter(r=>r[k]===r.truth).length))}
 require('node:assert/strict').equal(rows.length,512)
 }finally{await b.close()}
})()