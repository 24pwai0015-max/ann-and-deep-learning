const {chromium}=require(process.env.PLAYWRIGHT_PATH||'playwright')
const assert=require('node:assert/strict')
;(async()=>{
 const b=await chromium.launch({channel:'chrome',args:['--enable-unsafe-swiftshader','--use-angle=swiftshader']})
 try{
  const errors=[]
  for(const mode of ['fallback','compact','compare','mobile']){
  const p=await b.newPage({viewport:{width:820,height:560}})
  await p.addInitScript(()=>{
    const raf=window.requestAnimationFrame.bind(window)
    window.requestAnimationFrame=fn=>raf(t=>{if(!window.freezeTest||fn.name!=='loop')fn(t)})
  })
  p.on('pageerror',e=>{errors.push(e.message);console.error(e.message)})

   if(mode==='fallback')await p.addInitScript(()=>{window.fetch=()=>Promise.reject(Error('Offline test'))})
   const url=mode==='compact'?require('url').pathToFileURL(require('path').resolve('index.html')).href:'http://127.0.0.1:8767/index.html?cnn='+(mode==='fallback'?'mobile':mode)
   await p.goto(url+'#delivery',{timeout:90000})
   await p.evaluate(()=>{const q=document.getElementById('quality');q.value='Eco';q.dispatchEvent(new Event('change'))})
   await p.waitForFunction(m=>{
    const pair=document.getElementById('pair')
    return !document.getElementById('hud').hidden&&(m==='compact'?pair.hidden:m==='fallback'?pair.textContent.includes('fallback'):pair.textContent.includes('224 px'))
   },mode,{timeout:120000})
   const result=await p.evaluate(()=>['cnnName','vision','pair'].map(id=>document.getElementById(id).textContent))
   if(mode==='mobile'&&process.argv.includes('--capture')){
     await p.evaluate(()=>{
       for(const [id,index] of [['finish',1],['lightTest',1]]){
         const s=document.getElementById(id);s.selectedIndex=index;s.dispatchEvent(new Event('change'))
       }
     })
     await p.keyboard.press('3');await p.keyboard.press('1')
     await p.waitForFunction(()=>document.getElementById('pair').textContent.includes('224 px'),null,{timeout:90000})
     await p.waitForTimeout(400)
     await p.evaluate(()=>window.freezeTest=true)
     await p.screenshot({timeout:120000,path:'../outputs/casa_autonoma/follow2b.png'})
   }
   console.log(mode,result)
   assert.equal(result[0],{compact:'Indoor CNN',compare:'Spatial',mobile:'MobileNetV2',fallback:'Spatial'}[mode])
   await p.close()
  }
  assert.deepEqual(errors,[])
 }finally{await b.close()}
})()
