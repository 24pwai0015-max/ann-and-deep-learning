/* Offline inference for the selected Keras models. NHWC activations, HWIO kernels. */
'use strict'
const CasaAI=(()=>{
  const bytes=s=>Uint8Array.from(atob(s),c=>c.charCodeAt(0))
  const unpack=({w,b})=>({w:new Float32Array(bytes(w).buffer),b})
  const relu=x=>Math.max(0,x), silu=x=>x/(1+Math.exp(-x))
  function softmax(x){
    const peak=Math.max(...x), p=x.map(v=>Math.exp(v-peak)), sum=p.reduce((a,b)=>a+b)
    return p.map(v=>v/sum)
  }
  function dense(x,{w,b},activation=v=>v){
    const y=b.slice()
    for(let i=0,k=0;i<x.length;i++)
      for(let j=0;j<y.length;j++)y[j]+=x[i]*w[k++]
    return y.map(activation)
  }
  function normalize(x,net){return x.map((v,i)=>(v-net.mean[i])/net.std[i])}

  // Zero-padded 3x3 with inference-time batch normalization folded into the weights.
  function conv(x,n,{w,b}){
    const c=x.length/(n*n), out=b.length, y=new Float32Array(n*n*out)
    for(let i=0;i<n;i++)for(let j=0;j<n;j++){
      const dst=(i*n+j)*out
      for(let u=Math.max(-1,-i);u<=Math.min(1,n-1-i);u++)
        for(let v=Math.max(-1,-j);v<=Math.min(1,n-1-j);v++){
          const src=((i+u)*n+j+v)*c
          let k=((u+1)*3+v+1)*c*out
          for(let a=0;a<c;a++,k+=out){
            const z=x[src+a]
            if(z!==0)for(let t=0;t<out;t++)y[dst+t]+=z*w[k+t]
          }
        }
      for(let t=0;t<out;t++)y[dst+t]=relu(y[dst+t]+b[t])
    }
    return y
  }
  function pool(x,n,size,average=false){
    const c=x.length/(n*n), side=n/size, y=new Float32Array(side*side*c)
    for(let i=0;i<n;i++)for(let j=0;j<n;j++){
      const dst=(Math.floor(i/size)*side+Math.floor(j/size))*c,src=(i*n+j)*c
      for(let k=0;k<c;k++)y[dst+k]=average?y[dst+k]+x[src+k]/(size*size):Math.max(y[dst+k],x[src+k])
    }
    return y
  }
  function summary(x,c){
    const avg=Array(c).fill(0),max=Array(c).fill(0)
    for(let i=0;i<x.length;i++){avg[i%c]+=x[i]*c/x.length;max[i%c]=Math.max(x[i],max[i%c])}
    return avg.concat(max)
  }
  function spatial(rgb,blocks,net){
    let x=Float32Array.from(rgb,v=>v/255),n=32
    const features=[]
    for(const layer of blocks){
      x=conv(x,n,layer)
      features.push(...summary(x,layer.b.length))
      if(n>8){x=pool(x,n,2);n/=2}
    }
    features.push(...pool(x,n,4,true))
    const z=normalize(features,net),[local,a,b,c]=net.layers,quads=[]
    for(let i=224;i<480;i+=64)quads.push(...dense(z.slice(i,i+64),local,relu))
    const joined=z.slice(0,224).concat(summary(quads,32))
    return softmax(dense(dense(dense(joined,a,relu),b,relu),c))
  }
  function residual(x,net){
    const [a,b,c,d,e]=net.layers,skip=dense(normalize(x,net),a,silu)
    const z=dense(dense(skip,b,silu),c).map((v,i)=>v+skip[i])
    return softmax(dense(dense(z,d,silu),e))
  }
  function create(data,readFrame,extra=typeof BatteryExtra==="undefined"?null:BatteryExtra,sharp=false){
    const blocks=data.blocks.map(unpack),{labels,windows}=data
    const head=net=>({...net,layers:net.layers.map(unpack)})
    const cnn=head(data.cnn),mlp=head(data.mlp),second=extra&&head(extra),battery=[]
    let last=null,frame=0
    function visual(rgb){
      if(!(rgb instanceof Uint8Array)||rgb.length!==3072)throw Error('Expected 32×32 RGB floor frame')
      const scores=spatial(rgb,blocks,cnn)
      // Cost-sensitive decision. Keep the displayed support unweighted.
      const k=scores[1]*data.carpetWeight>scores[0]?1:0
      return {rgb,scores,label:labels[k],support:scores[k]}
    }
    function sample(bot,time){
      if(!last||time<last.time||time-last.time>=.19&&
        (Math.hypot(bot.x-last.x,bot.z-last.z)>.045||Math.abs(bot.yaw-last.yaw)>.2)){
        const rgb=readFrame?.(bot)
        const result=rgb?visual(rgb):{label:'N/A',support:0,rgb:null}
        last={...result,id:++frame,time,x:bot.x,z:bot.z,yaw:bot.yaw}
      }
      return last
    }
    function projected(i){
      if(battery[i]!==undefined)return battery[i]
      const {x,ladder}=windows[i]
      return battery[i]=x.reduce((total,pack,j)=>{
        let p=residual(pack,mlp)
        if(second){
          const [a,b,c]=second.layers
          const q=softmax(dense(dense(dense(normalize(pack,second),a,relu),b,relu),c))
          const weights=Array.from(p,(v,k)=>sharp===true?q[k]**5:(v+q[k])**2)
          const sum=weights.reduce((a,b)=>a+b,0)
          p=weights.map(v=>v/sum)
          if(sharp==='balanced'){
            // Least-squares coefficient fitted on the validation tail of routine A.
            const blend=0.12235121017201826
            const peaked=q.map(v=>v**5),mass=peaked.reduce((a,b)=>a+b,0)
            p=p.map((v,k)=>v+blend*(peaked[k]/mass-v))
          }
        }
        return total+p.reduce((sum,v,k)=>sum+v*ladder[j][k],0)/2
      },0)
    }
    function evaluate(bot,time=0){
      const photo=sample(bot,time)
      const i=windows.reduce((best,row,j)=>Math.abs(row.start-bot.charge)<Math.abs(windows[best].start-bot.charge)?j:best,0)
      const start=windows[i].start, forecast=projected(i)
      const reserve=Math.max(0,bot.charge-(start-forecast))
      const terrainLimit=photo.support!==null&&photo.support<.70?.70:photo.label==='CARPET'?.82:1.35
      const limit=Math.min(terrainLimit,reserve<=25?.62:1.35)
      return {photo,window:i,start,forecast,reserve,limit,returnEarly:reserve<=20+data.margin}
    }
    return {visual,projected,evaluate,invalidate:()=>{last=null}}
  }
  function villa(data,view,dock,sharp=false){
    return create(data,b=>{
      // Suppress classification outside the indoor floor domain and over the dock.
      if(b.z< -4.3||Math.abs(b.x-dock.x)<.86&&Math.abs(b.z-dock.z)<.86)return null
      return view.floorFrame(b)
    },undefined,sharp)
  }
  return {create,villa}
})()
if(typeof module!=='undefined')module.exports=CasaAI
