const {chromium}=require(process.env.PLAYWRIGHT_PATH||'playwright')
const assert=require('node:assert/strict')
const fs=require('node:fs')
;(async()=>{
 fs.mkdirSync("../outputs/casa_autonoma",{recursive:true})
 const browser=await chromium.launch({channel:'chrome',args:['--enable-unsafe-swiftshader','--use-angle=swiftshader']})
 try {
  for(const trial of process.argv.slice(2)){
   const mode=trial.replace('-classic','')
   const variant=trial.endsWith('-classic')?'&classic=1':''
   const page=await browser.newPage({viewport:{width:720,height:460}})
   const errors=[],responses=[]
   page.on('pageerror',e=>errors.push(e.message))
   page.on('response',r=>{if(r.request().method()==='POST')responses.push([r.status(),new URL(r.url()).pathname])})
   await page.addInitScript(()=>{
    window.frames2d=[]
    window.addEventListener('villaFrame',e=>{
     window.frames2d.push(performance.now())
     window.lastFrame=e.detail
     if(e.detail.offline)window.offline=true
    })
   })
   await page.goto('http://127.0.0.1:8767/index.html?benchmark=1&film=1&cnn='+mode+variant+'#delivery',{timeout:120000})
   await page.selectOption('#quality','Eco',{force:true})
   await page.waitForFunction(()=>window.lastFrame?.done||window.lastFrame?.failed,null,{timeout:480000,polling:500})
   const report=await page.evaluate(()=>{
    const a=window.frames2d,sec=(a.at(-1)-a[0])/1000
    return {...window.lastFrame,seconds:sec,frames:a.length,fps:(a.length-1)/sec,offline:!!window.offline,director:document.body.classList.contains('director')}
   })
   report.requests=responses.length
   console.log(trial,report,errors)
   assert.deepEqual(errors,[])
   assert.ok(report.director&&report.water==='Lorenzo'&&!report.contacts&&!report.failed&&!report.offline)
   assert.ok(responses.length>0&&responses.every(([status,path])=>status===200&&path===({multi:'/multi',live:'/predict',adaptive:'/candidate'})[mode]))
   fs.writeFileSync('../outputs/casa_autonoma/mission2g-'+trial+'.json',JSON.stringify(report,null,2))
   await page.close()
  }
 }finally{await browser.close()}
})()
