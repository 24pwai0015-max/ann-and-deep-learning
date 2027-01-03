const {chromium}=require(process.env.PLAYWRIGHT_PATH||'playwright'),assert=require('node:assert/strict')
;(async()=>{
 const b=await chromium.launch({channel:'chrome',args:['--enable-unsafe-swiftshader','--use-angle=swiftshader']})
 try{
 const p=await b.newPage({viewport:{width:720,height:460}})
 const errors=[]
 p.on('pageerror',e=>{console.log(e.message);errors.push(e.message)})
 await p.addInitScript(()=>{
   const raf=window.requestAnimationFrame.bind(window)
   window.requestAnimationFrame=fn=>raf(t=>{if(fn.name!=='loop'||!window.freeze)fn(t)})
   const fetch0=window.fetch
   window.count=0;window.responses=0
   window.fetch=async(...args)=>{window.count++;const r=await fetch0(...args);window.responses++;return r}
 })
 for(const mode of [process.argv[2]||'live']){
   await p.goto('http://127.0.0.1:8767/index.html?cnn='+mode+'&film=1#delivery',{timeout:120000})
   await p.evaluate(()=>{let q=document.querySelector('#quality');q.value='Eco';q.dispatchEvent(new Event('change'))})
   await p.waitForFunction(()=>window.responses>=1&&document.body.classList.contains('director')&&document.getElementById('pair').textContent.includes('ms'),null,{timeout:90000,polling:350}).catch(async e=>{console.log(await p.evaluate(()=>[window.responses,window.count,document.querySelector('#pair').textContent]));throw e})
   console.log(mode,await p.evaluate(()=>{window.freeze=true;return [window.responses,document.getElementById('vision').textContent,document.getElementById('pair').textContent]}))
   if(process.argv.includes("--capture")&&mode==="live")await p.screenshot({path:'../outputs/casa_autonoma/director.png',timeout:90000})
 }
 assert.deepEqual(errors,[])
 }finally{await b.close()}
})()
