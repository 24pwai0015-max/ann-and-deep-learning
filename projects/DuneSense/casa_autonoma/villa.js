/* Original Casa Autonoma assets. Static meshes are baked into batches for integrated graphics. */
const Villa = (() => {
  const T=THREE, PI=Math.PI, tau=2*PI, {fixtures,goods,pt,dist,clamp}=Casa
  const brass=0xd59b46,bronze=0x734325,cream=0xffedc9,walnut=0x52291c,oak=0x804229,
    ink=0x152127,wine=0x671f19,leaf=0x45602f,jet=0x171717,stone=0xdab98a,teal=0x1ce4cf
  let seed=83
  const rnd=()=>((seed=(seed*1664525+1013904223)>>>0)/4294967296)
  const cache=new Map(),mats=new Map()
  function material(color){
    if(color.isMaterial)return color
    if(!mats.has(color))mats.set(color,new T.MeshPhongMaterial({color,shininess:color===brass?38:12,specular:color===brass?0xf1b461:0x18120e,flatShading:false}))
    return mats.get(color)
  }
  const lit=new T.MeshBasicMaterial({color:0xffefbc}),aqua=new T.MeshBasicMaterial({color:teal})
  function group(parent,x=0,y=0,z=0,yaw=0){
    const g=new T.Group();g.position.set(x,y,z);g.rotation.y=yaw;parent.add(g);return g
  }
  function mesh(g,geo,mat,x,y,z){
    const m=new T.Mesh(geo,material(mat));m.position.set(x,y,z);g.add(m);return m
  }
  const cube=new T.BoxGeometry(),ball=new T.SphereGeometry(1,12,9),low=new T.IcosahedronGeometry(1,0)
  function box(g,x,y,z,w,h,d,c){const m=mesh(g,cube,c,x,y,z);m.scale.set(w,h,d);return m}
  function orb(g,x,y,z,w,h,d,c,simple=false){const m=mesh(g,simple?low:ball,c,x,y,z);m.scale.set(w,h,d);return m}
  function cyl(g,x,y,z,r,h,c,top=r,n=18){
    const k=n+':'+(top/r).toFixed(3)
    if(!cache.has(k))cache.set(k,new T.CylinderGeometry(top/r,1,1,n))
    const m=mesh(g,cache.get(k),c,x,y,z);m.scale.set(r,h,r);return m
  }
  function ring(g,x,y,z,r,t,c){
    const key='ring'+r+'_'+t
    if(!cache.has(key))cache.set(key,new T.TorusGeometry(r,t,6,32))
    const m=mesh(g,cache.get(key),c,x,y,z);m.rotation.x=PI/2;return m
  }
  function rod(g,a,b,r,c,top=r,n=9){
    const v=new T.Vector3(...a),u=new T.Vector3(...b),mid=v.clone().lerp(u,.5)
    const obj=cyl(g,mid.x,mid.y,mid.z,r,u.distanceTo(v),c,top,n)
    obj.quaternion.setFromUnitVectors(new T.Vector3(0,1,0),u.sub(v).normalize());return obj
  }
  function texture(w,h,draw){
    const c=document.createElement('canvas');c.width=w;c.height=h;draw(c.getContext('2d'),w,h)
    const t=new T.CanvasTexture(c);t.colorSpace=T.SRGBColorSpace;t.wrapS=t.wrapT=T.RepeatWrapping;t.anisotropy=4;return t
  }
  const surface=(map,options={})=>new T.MeshPhongMaterial({map,...options})
  const shade=new T.MeshBasicMaterial({map:texture(64,64,g=>{
    const grd=g.createRadialGradient(32,32,0,32,32,32)
    grd.addColorStop(0,'rgba(30,10,3,.62)');grd.addColorStop(.5,'rgba(38,13,4,.39)');grd.addColorStop(1,'rgba(38,13,4,0)')
    g.fillStyle=grd;g.fillRect(0,0,64,64)
  }),transparent:true,depthWrite:false})
  const plane=new T.PlaneGeometry()
  function shadow(g,x,z,w,d,h=.009){const m=mesh(g,plane,shade,x,h,z);m.scale.set(w,d,1);m.rotation.x=-PI/2;return m}
  // Merge by finish, retaining vertex colour. Animated pivots stay independent.
  function bake(g,cast=true,spatial=false){
    g.updateWorldMatrix(true,true)
    const inv=g.matrixWorld.clone().invert(),batches=new Map()
    const pos=new T.Vector3(),norm=new T.Vector3(),matrix=new T.Matrix4(),nm=new T.Matrix3()
    g.traverse(m=>{
      if(!m.isMesh)return
      const mat=m.material,paint=mat.isMeshPhongMaterial&&!mat.map&&!mat.transparent
      // Split static opaque batches so the downward sensor skips distant rooms.
      const cell=spatial?':'+Math.floor(m.matrixWorld.elements[12]/3)+':'+Math.floor(m.matrixWorld.elements[14]/3):''
      const key=paint?'solid'+mat.shininess+cell:mat
      if(!batches.has(key)){
        const finish=paint?mat.clone():mat
        if(paint){finish.color.set(0xffffff);finish.vertexColors=true}
        batches.set(key,{mat:finish,p:[],n:[],c:[],u:[],i:[]})
      }
      const b=batches.get(key),start=b.p.length/3
      matrix.multiplyMatrices(inv,m.matrixWorld);nm.getNormalMatrix(matrix)
      const a=m.geometry.attributes
      for(let i=0;i<a.position.count;i++){
        pos.fromBufferAttribute(a.position,i).applyMatrix4(matrix);norm.fromBufferAttribute(a.normal,i).applyNormalMatrix(nm)
        b.p.push(pos.x,pos.y,pos.z);b.n.push(norm.x,norm.y,norm.z)
        if(paint)b.c.push(mat.color.r,mat.color.g,mat.color.b)
        if(mat.map)b.u.push(a.uv.getX(i),a.uv.getY(i))
      }
      const index=m.geometry.index
      for(let i=0;i<(index?index.count:a.position.count);i++)b.i.push(start+(index?index.getX(i):i))
    })
    g.clear()
    for(const b of batches.values()){
      const geo=new T.BufferGeometry()
      for(const [name,data,n] of [['position',b.p,3],['normal',b.n,3],['color',b.c,3],['uv',b.u,2]])
        if(data.length)geo.setAttribute(name,new T.Float32BufferAttribute(data,n))
      geo.setIndex(b.i)
      const m=mesh(g,geo,b.mat,0,0,0);m.castShadow=cast&&!b.mat.transparent&&!b.mat.isMeshBasicMaterial;m.receiveShadow=true
    }
    return g
  }
  function marble(){
    const t=texture(1024,1024,(g,w,h)=>{
      for(let j=0;j<4;j++)for(let i=0;i<4;i++){
        const x=i*256,y=j*256
        const grad=g.createLinearGradient(x,y,x+252,y+220)
        grad.addColorStop(0,'#e1c5a1');grad.addColorStop(.55,'#fff0d6');grad.addColorStop(1,'#e0c299')
        g.fillStyle=grad;g.fillRect(x,y,256,256)
        g.save();g.beginPath();g.rect(x,y,256,256);g.clip()
        for(let k=0;k<24;k++){
          g.beginPath();let u=x-12,v=y+rnd()*490
          g.moveTo(u,v)
          for(let l=0;l<28;l++){u+=11;v-=rnd()*19;g.lineTo(u,v)}
          g.lineWidth=rnd()*3;g.strokeStyle='rgba(126,93,55,.09)';g.stroke()
        }
        g.restore()
        g.strokeStyle='#987357';g.lineWidth=1.5;g.strokeRect(x,y,256,256)
        g.fillStyle='#48342c';g.beginPath();g.moveTo(x,y-24);g.lineTo(x+24,y);g.lineTo(x,y+24);g.lineTo(x-24,y);g.fill()
      }
    })
    t.repeat.set(6.5,4.5)
    return surface(t,{shininess:55,specular:0xb3956d})
  }
  const brocade=surface(texture(1024,600,(g,w,h)=>{
    g.fillStyle='#641b1b';g.fillRect(0,0,w,h)
    function flower(x,y,r,c){
      g.save();g.translate(x,y);g.strokeStyle=c;g.lineWidth=2
      for(let i=0;i<8;i++){
        g.rotate(PI/4);g.beginPath();g.ellipse(0,r*.6,r*.19,r*.5,0,0,tau);g.stroke()
      }
      g.restore()
    }
    for(let x=40;x<w;x+=48)for(let y=40;y<h;y+=48)flower(x,y,18,'#9d5435')
    for(let i=0;i<6;i++){
      const o=[3,8,18,53,62,67][i];g.strokeStyle=['#e4b671','#92502a','#d59952','#ca9553','#101f2b','#d59952'][i]
      g.lineWidth=i===4?9:4;g.strokeRect(o,o,w-2*o,h-2*o)
    }
    for(let x=36;x<w-25;x+=32)for(const y of [35,h-35])flower(x,y,12,'#e2ad65')
    for(let y=68;y<h-34;y+=32)for(const x of [35,w-35])flower(x,y,12,'#e2ad65')
    for(const r of [195,163,145,103,68,30])flower(w/2,h/2,r,'#efb56a')
    for(let i=0;i<35000;i++){g.fillStyle=rnd()>.5?'#fee2bc18':'#210b061f';g.fillRect(rnd()*w,rnd()*h,2,2)}
  }))
  const painting=surface(texture(512,320,(g,w,h)=>{
    const sky=g.createLinearGradient(0,0,0,h);sky.addColorStop(0,'#444e52');sky.addColorStop(.52,'#fcb976');sky.addColorStop(.65,'#82a6a1');sky.addColorStop(1,'#253c42')
    g.fillStyle=sky;g.fillRect(0,0,w,h)
    g.fillStyle='#ffdfa4';g.beginPath();g.arc(336,129,26,0,tau);g.fill()
    for(let i=0;i<3;i++){
      g.fillStyle=['#776158','#4a4833','#283530'][i];g.beginPath();g.moveTo(0,h)
      for(let x=0;x<=w;x+=4)g.lineTo(x,150+i*56-58*Math.cos(x/96+i*.15)+rnd()*5)
      g.lineTo(w,h);g.fill()
    }
    for(let i=0;i<28;i++){
      const x=rnd()*175,y=155+rnd()*47
      g.fillStyle=i%2?'#e3ab67':'#aa7146';g.fillRect(x,y,26,29);g.fillStyle='#753822';g.fillRect(x-3,y-4,32,6);g.fillStyle='#482821';g.fillRect(x+7,y+6,4,6)
    }
    for(let i=0;i<12;i++){g.fillStyle='#1e2a23';g.beginPath();g.ellipse(5+rnd()*211,206+rnd()*28,6,45+rnd()*35,.06,0,tau);g.fill()}
    for(let i=0;i<11000;i++){g.fillStyle=i%2?'#fff5c91c':'#12050422';g.fillRect(rnd()*w,rnd()*h,4,2)}
  }))
  // A second canvas for the still-life frames in the adjoining rooms.
  const stillLife=surface(texture(420,300,(g,w,h)=>{
    const bg=g.createRadialGradient(172,139,31,210,155,231)
    bg.addColorStop(0,'#74522d');bg.addColorStop(1,'#1a1411')
    g.fillStyle=bg;g.fillRect(0,0,w,h);g.fillStyle='#481e15';g.fillRect(0,213,w,90)
    function oval(x,y,rx,ry,angle,c){
      g.fillStyle=c;g.beginPath();g.ellipse(x,y,rx,ry,angle,0,tau);g.fill()
    }
    oval(234,234,143,19,0,'#210f0c')
    oval(212,199,57,45,0,'#1a373b');oval(196,195,21,30,.3,'#365550')
    for(let i=0;i<15;i++){
      const x=211+(rnd()-.5)*209,y=34+rnd()*89
      g.strokeStyle='#78813f';g.lineWidth=2;g.beginPath();g.moveTo(208,173);g.lineTo(x,y);g.stroke()
      oval(x-16,y+14,24,9,.65,'#475329')
      for(let j=0;j<9;j++)oval(x+11*Math.sin(j*.7),y+11*Math.cos(j*.7),10,16,-j*.7,['#dfb358','#a93519','#f4d6a4'][i%3])
      oval(x,y,9,9,0,'#834e1b')
    }
    for(const x of [101,137,318]){oval(x,225,23,20,0,'#cb6823');oval(x-8,218,10,9,0,'#efac38')}
    for(let i=0;i<9200;i++){g.fillStyle=i%2?'#fff5c91e':'#1205042c';g.fillRect(rnd()*w,rnd()*h,4,2)}
  }))
  function frame(g,x,y,w,h,z,paint=painting){
    for(const [pad,c] of [[.2,walnut],[.15,brass],[.095,bronze],[.053,brass]])box(g,x,y,z+=.017,w+pad,h+pad,.047,c)
    const p=mesh(g,plane,paint,x,y,z+.027);p.scale.set(w,h,1)
  }
  function panel(g,x,y,z,w,h,c=oak){
    box(g,x,y,z,w,h,.056,c)
    for(const s of [-1,1]){
      box(g,x+s*(w/2-.056),y,z+.035,.028,h-.09,.02,brass)
      box(g,x,y+s*(h/2-.055),z+.035,w-.1,.028,.02,brass)
    }
    box(g,x,y,z+.033,w-.19,h-.2,.033,walnut)
  }
  function column(g,x,z){
    cyl(g,x,2.07,z,.153,4.14,stone,.126)
    for(let i=0;i<10;i++){const a=tau*i/10;cyl(g,x+.139*Math.cos(a),2,z+.139*Math.sin(a),.021,3.54,cream,.017,6)}
    for(const [y,r,h,c] of [[.1,.235,.2,cream],[.235,.199,.07,brass],[.32,.17,.1,cream],[3.72,.175,.06,brass],[3.81,.206,.12,cream],[3.96,.241,.16,stone],[4.08,.244,.06,brass]])cyl(g,x,y,z,r,h,c)
  }
  function arch(g,x,z,width,yaw=0,window=false){
    const a=group(g,x,0,z,yaw),r=width/2,base=2.72
    for(let i=0;i<20;i++){
      const angle=PI*(i+.5)/20
      const u=Math.cos(angle),v=Math.sin(angle)
      box(a,u*r,base+v*r,0,r*.17,.23,.3,cream).rotation.z=angle+PI/2
      box(a,u*(r-.124),base+v*(r-.124),0,r*.17,.036,.33,brass).rotation.z=angle+PI/2
      const top=4.25-base-v*r
      if(top>.02)box(a,u*r,4.25-top/2,-.015,Math.max(.027,v*width*.086),top,.16,stone)
    }
    for(const s of [-1,1]){
      box(a,s*r,1.36,0,.22,2.72,.28,cream)
      box(a,s*r,2.67,0,.29,.12,.38,brass)
      box(a,s*r,.13,0,.29,.26,.38,stone)
    }
    if(window){
      for(const k of [-.5,0,.5])box(a,k*r,1.42,0,.045,2.8,.06,walnut)
      for(const y of [.18,1.46,2.72])box(a,0,y,0,width,.052,.075,walnut)
      for(const t of [-.8,0,.8])rod(a,[0,base,0],[r*Math.sin(t),base+r*Math.cos(t),0],.025,walnut)
      for(const s of [-1,1])for(let i=0;i<4;i++)
        cyl(a,s*(r-.04*i),1.94,.18+.04*(i%2),.095,3.88,i%2?0x751f1b:0x862d20,.077,8)
    }
  }
  function chandelier(g,x,z,scale){
    const a=group(g,x,4.45,z);a.scale.setScalar(scale)
    cyl(a,0,-.35,0,.028,.7,bronze);cyl(a,0,-.7,0,.142,.26,brass,.06)
    for(const [y,r] of [[-.86,.61],[-1.18,.94],[-1.39,.52],[-1.6,.25]]){
      ring(a,0,y,0,r,.033,brass)
      const count=Math.round(r*28)
      for(let i=0;i<count;i++){
        const angle=tau*i/count,u=Math.cos(angle)*r,v=Math.sin(angle)*r
        if(i%2===0){
          rod(a,[0,-.65,0],[u,y,v],.014,brass)
          if(r>.53){cyl(a,u,y+.079,v,.037,.16,cream);orb(a,u,y+.19,v,.042,.076,.042,lit)}
        }
        orb(a,u,y-.084,v,.036,.11,.036,i%3?lit:brass,true)
      }
    }
    cyl(a,0,-1.16,0,.085,1.1,brass,.055)
    orb(a,0,-1.78,0,.105,.22,.105,lit,true)
  }
  function plant(g,x,y,z,s=1){
    const a=group(g,x,y,z);a.scale.setScalar(s)
    cyl(a,0,.24,0,.205,.48,0x1f4551,.3)
    for(const y of [.055,.42,.48])ring(a,0,y,0,.205+y*.2,.022,brass)
    for(let i=0;i<17;i++){
      const r=.15+rnd()*.32,ang=i*2.4,v=.67+rnd()*.82
      const q=[r*Math.cos(ang),v,r*Math.sin(ang)]
      rod(a,[0,.4,0],q,.017,leaf,.009,5)
      const l=orb(a,...q,.102,.315,.075,[0x395627,0x668239,0x23422d][i%3],true)
      l.rotation.order='YXZ';l.rotation.y=PI/2-ang;l.rotation.x=.78
      if(i%4===0)orb(a,q[0],v-.09,q[2],.076,.086,.077,0xf2b72b)
    }
  }
  function chair(g,n){
    const w=n*.94+.18
    for(const i of [-1,1])for(const j of [-1,1])cyl(g,i*(w/2-.08),.126,j*.36,.067,.252,walnut,.052)
    box(g,0,.269,0,w+.12,.25,1,walnut)
    box(g,0,.32,0,w+.16,.049,1.02,brass)
    box(g,0,.75,-.39,w+.18,.66,.235,wine)
    for(let i=0;i<n;i++){
      const x=.94*(i-(n-1)/2)
      orb(g,x,.45,.04,.565,.156,.55,0x832e1c)
      orb(g,x,.863,-.33,.605,.403,.173,0x782515)
      for(let j=-1;j<=1;j++)for(let k=0;k<2;k++)orb(g,x+.233*j+.048*k,.82+k*.161,-.164,.02,.02,.018,brass)
    }
    for(const s of [-1,1]){
      const x=s*(w/2+.012)
      box(g,x,.54,.03,.204,.38,.95,wine)
      cyl(g,x,.789,.014,.158,1.048,0x7b271a).rotation.x=PI/2
      orb(g,x,.78,.53,.143,.147,.031,0x581a10)
      for(let j=0;j<9;j++)orb(g,x+.104*Math.cos(j*tau/9),.78+.104*Math.sin(j*tau/9),.567,.014,.014,.014,brass,true)
      if(n>1)box(g,x*.69,.736,-.05,.42,.428,.179,0xc69450).rotation.z=.24*s
    }
  }
  function table(g,w,h,d){
    box(g,0,h-.087,0,w,.116,d,oak)
    box(g,0,h-.03,0,w+.014,.028,d+.014,brass)
    box(g,0,h-.008,0,w-.055,.024,d-.055,0x46241b)
    for(const s of [-1,1])for(const t of [-1,1]){
      const x=s*(w/2-.14),z=t*(d/2-.13)
      cyl(g,x,h/2,z,.044,h-.09,walnut,.097)
      for(const y of [.09,h-.2])orb(g,x,y,z,.092,.081,.092,bronze)
    }
  }
  function flowers(g,x,y,z){
    orb(g,x,y+.14,z,.153,.168,.153,0x204261)
    cyl(g,x,y+.27,z,.083,.07,brass)
    for(let j=0;j<14;j++){
      const a=j*2.4,dx=x+Math.cos(a)*.204,dz=z+Math.sin(a)*.183,h=y+.41+rnd()*.15
      rod(g,[x,y+.26,z],[dx,h,dz],.011,leaf)
      orb(g,dx,h,dz,.092,.083,.086,[cream,0xffc348,0xdc5226][j%3],true)
    }
  }
  function furniture(root,f){
    const {x,z,w,d,kind,yaw}=f,a=group(root,x,0,z,yaw)
    shadow(root,x,z,w*1.61,d*1.61,.027)
    switch(kind){
    case 'wash':
      box(a,0,.505,0,w,1.012,d,cream)
      box(a,0,1.014,0,w+.058,.04,d+.041,stone)
      for(const x of [-1.18,0,1.18]){
        box(a,x,.5,.524,1.09,.97,.05,0xf0ebe3)
        cyl(a,x,.434,.577,.332,.065,ink).rotation.x=PI/2
        cyl(a,x,.434,.62,.255,.042,0x264654).rotation.x=PI/2
        box(a,x,.875,.556,.865,.137,.035,0x30302c)
        box(a,x-.194,.877,.586,.21,.057,.02,aqua)
        cyl(a,x+.312,.88,.591,.051,.061,cream).rotation.x=PI/2
      }break
    case 'store':
      for(let i=0;i<4;i++){
        box(a,0,.124+i*.761,0,3.74,.086,1,walnut)
        for(let j=-2;j<=2;j++){
          const x=j*.69,h=.43+.145*rnd()
          box(a,x,i*.761+.169+h/2,0,.61,h,.803,i%2?0xb27646:0xae815a)
          box(a,x,i*.761+.17+h/2,0,.109,h+.006,.82,0xdeb181)
          box(a,x+.176,i*.761+.39,.417,.141,.095,.011,cream)
        }
      }
      for(const s of [-1,1])for(const j of [-1,1])box(a,s*1.81,1.52,j*.439,.086,3.04,.082,ink)
      break
    case 'workbench':
      table(a,w,.9,d)
      for(const s of [-1,1]){
        box(a,s*.523,1.29,0,.972,.634,.11,ink)
        box(a,s*.523,1.3,.06,.904,.556,.019,0x1c4e58)
        for(let j=0;j<12;j++)box(a,s*.523-.37+j*.066,1.25+.093*Math.cos(j),.076,.051,.025,.016,aqua)
      }
      box(a,0,.944,.243,.64,.071,.192,jet);break
    case 'entry':
      for(const s of [-1,1]){
        panel(a,s*.801,1.604,.154,1.59,3.209)
        panel(a,s*.801,2.19,.24,1.21,1.37,walnut)
        panel(a,s*.801,.738,.24,1.21,.998,walnut)
        cyl(a,s*.159,1.299,.386,.035,.475,brass)
      }break
    case 'garage':
      for(let i=0;i<13;i++)box(a,0,.141+i*.256,.182,6.14,.235,.141,0x504e49)
      for(const x of [-2,-1,0,1,2])box(a,x,2.673,.268,.83,.327,.067,0xb9d4d2)
      break
    case 'car':
      box(a,0,.542,0,1.93,.452,4.42,0x581214)
      orb(a,0,.686,.03,1.068,.45,2.384,0x922328)
      orb(a,0,.878,-.26,.902,.631,1.481,0x1a2a34)
      orb(a,0,1.37,-.34,.734,.155,1.005,0x7b1517)
      for(const s of [-1,1]){
        for(const j of [-1,1]){
          const x=.944*s,z=1.426*j
          cyl(a,x,.353,z,.356,.24,jet,.356,24).rotation.z=PI/2
          cyl(a,x+s*.125,.353,z,.251,.041,stone).rotation.z=PI/2
          cyl(a,x+s*.151,.353,z,.136,.032,ink).rotation.z=PI/2
        }
        orb(a,s*.658,.685,2.132,.219,.118,.12,lit)
        box(a,s*.935,.813,0,.083,.046,1.56,brass)
        orb(a,s*1.015,.956,.754,.134,.071,.071,wine)
      }
      box(a,0,.536,2.256,.934,.217,.134,ink)
      for(let j=0;j<4;j++)box(a,0,.453+j*.054,2.327,.911,.012,.011,stone)
      break
    case 'chair':case 'sofa':chair(a,kind==='chair'?1:3);break
    case 'table':
      table(a,w,.51,d);flowers(a,-.25,.51,-.07)
      for(let j=0;j<3;j++)box(a,.56,.55+j*.072,0,.46,.066,.32,[walnut,brass,0x194237][j]).rotation.y=.13*j
      break
    case 'console':table(a,w,.88,d);flowers(a,-.85,.88,.04);break
    case 'plant':plant(a,0,0,0);break
    case 'fireplace':
      box(a,0,1.63,0,2.67,3.26,.68,walnut)
      box(a,0,.73,.345,2.35,1.46,.04,stone);box(a,0,.6,.38,1.46,1.2,.04,jet)
      box(a,0,1.4,.27,2.79,.16,.57,cream);box(a,0,1.29,.414,2.67,.055,.21,brass)
      frame(a,0,2.39,1.91,1.25,.355)
      for(let i=0;i<15;i++)orb(a,(rnd()-.5)*1.24,.17,.45,.083,.11+rnd()*.35,.114,i%2?lit:0xef690d,true)
      break
    case 'stair':
      a.position.z=-1.48
      for(let i=0;i<20;i++){
        const h=(i+1)*.187,b=2.77-i*.285
        const rise=i<10?h:.216
        box(a,0,h-rise/2,b,w,rise,.291,stone);box(a,0,h,b,w+.053,.048,.318,cream)
        box(a,0,h+.029,b,.94,.018,.312,wine);box(a,0,h-.069,b+.147,.94,.18,.018,wine)
        cyl(a,.7,h+.474,b,.028,.92,jet,.026,8)
        orb(a,.7,h+.5,b,.058,.091,.058,brass,true)
      }
      rod(a,[.7,1.061,2.88],[.7,4.58,-2.57],.068,walnut)
      cyl(a,.7,.608,2.87,.104,1.216,walnut);orb(a,.7,1.286,2.87,.135,.135,.135,brass)
      break
    case 'shelf':
      {const width=yaw===-PI/2?d:w
      box(a,0,1.71,0,width,3.42,.46,walnut)
      for(let j=0;j<6;j++){
        box(a,0,.49+j*.49,.26,width,.055,.136,oak)
        for(let i=0;i<width*7-2;i++){
          const h=.23+rnd()*.18,q=-width/2+.18+i*.142
          box(a,q,.535+j*.49+h/2,.25,.121,h,.15,[0x832820,0x384c37,0xb78e4b,0x253944,0x66311c][Math.floor(rnd()*5)])
          box(a,q,.59+j*.49,.329,.118,.019,.014,brass)
        }
      }}
      break
    case 'desk':table(a,2.72,.88,1.13);flowers(a,.94,.88,-.22);box(a,0,.913,0,.69,.04,.38,cream);break
    case 'dining':
      table(a,3.52,.8,1.27);flowers(a,0,.8,0)
      for(const sign of [-1,1])for(let i=-1;i<=1;i++){
        cyl(a,i,.818,.39*sign,.184,.026,cream)
        box(a,i,.28,sign*.994,.51,.477,.55,walnut)
        box(a,i,.758,1.2*sign,.51,.573,.132,wine)
      }
      break
    case 'kitchen':case 'island':
      {const width=d
      box(a,0,.5,0,width,.996,w-.06,oak)
      for(const sign of [1,-1]){
        const b=group(a,0,0,0,sign===1?0:PI)
        for(let i=0;i<Math.floor(width/.66);i++){
          const u=-width/2+.38+i*.674
          panel(b,u,.509,w/2-.015,.643,.861);orb(b,u,.771,w/2+.072,.035,.032,.031,brass)
        }
      }
      box(a,0,1.001,0,width+.07,.092,w+.05,cream);box(a,0,.936,0,width+.045,.036,w+.022,brass)
      if(kind==='kitchen'){
        for(let i=0;i<7;i++){panel(a,-2.4+i*.8,2.4,.05,.781,1.14);cyl(a,-2.4+i*.8,1.185,.189,.093,.27,i%2?brass:cream)}
        box(a,0,1.765,.064,width,.07,.48,walnut);box(a,0,1.717,.23,width,.018,.066,lit)
        box(a,1.33,1.066,.02,1.24,.027,.65,jet)
        for(const sign of [-1,1])ring(a,1.33+sign*.271,1.083,.02,.205,.015,stone)
      }else{
        cyl(a,-.2,1.125,-.106,.134,.16,0x285270,.285)
        for(let i=0;i<9;i++)orb(a,-.2+.173*Math.sin(i),1.256+rnd()*.084,-.106+.16*Math.cos(i),.089,.091,.09,i%3?0xf4ae16:0xbc3825)
      }}
      break
    case 'bed':
      box(a,0,.315,0,d,.63,w,walnut);box(a,0,.68,0,d,.216,w,cream)
      box(a,0,.77,.46,d+.05,.134,w-.83,0x1c5d5c)
      box(a,0,.81,-1.246,d,1.46,.16,walnut)
      for(const s of [-1,1])orb(a,s*.57,.894,-.813,.505,.135,.322,cream)
      break
    case 'piano':
      box(a,0,.68,0,2.66,1.316,.637,jet);box(a,0,.82,.33,2.62,.16,.35,walnut)
      for(let i=0;i<47;i++){const u=-1.223+i*.053;box(a,u,.917,.387,.05,.036,.23,cream);if(i%7!==2&&i%7!==6)box(a,u+.024,.94,.33,.025,.044,.119,jet)}
      box(a,0,1.33,0,w,.064,.74,brass);break
    case 'pool':
      box(a,0,.048,0,w,.097,d,cream);box(a,0,.104,0,w-.44,.036,d-.44,0x259faf)
      for(let i=0;i<54;i++)box(a,(rnd()-.5)*(w-.95),.129,(rnd()-.5)*(d-.6),.094+rnd()*.41,.004,.013,0x9cffff)
      break
    case 'terrace':
      cyl(a,0,.398,0,.2,.796,stone);cyl(a,0,.81,0,1,.101,cream)
      cyl(a,0,1.7,0,.041,1.8,oak);cyl(a,0,2.6,0,1.73,.438,0xd07d44,.097,16)
      break
    case 'fountain':
      cyl(a,0,.24,0,1.52,.46,stone);cyl(a,0,.482,0,1.4,.065,0x4da29f)
      for(const [y,r] of [[.51,1.5],[1.24,.903],[1.91,.482]]){
        ring(a,0,y,0,r,.073,cream);cyl(a,0,y-.149,0,r*.461,.31,stone,r)
        for(let i=0;i<8;i++)cyl(a,Math.sin(i*PI/4)*r,y-.345,Math.cos(i*PI/4)*r,.017,.69,0x98d5da,.024,5)
      }
      cyl(a,0,1.12,0,.23,2.2,stone,.14);orb(a,0,2.32,0,.184,.193,.187,brass)
    }
  }
  function architecture(scene){
    const g=group(scene),ceiling=group(scene)
    const floor=mesh(scene,plane,marble(),0,0,3.98);floor.rotation.x=-PI/2;floor.scale.set(25.2,17.26,1);floor.receiveShadow=true
    box(g,0,-.107,-8.59,25.5,.2,8,0xc7ab83)
    const lawn=mesh(g,plane,0x768344,0,-.17,0);lawn.rotation.x=-PI/2;lawn.scale.set(72,62,1)
    const rug=mesh(g,plane,brocade,0,.014,.2);rug.rotation.x=-PI/2;rug.scale.set(7.7,4.04,1)
    for(const f of fixtures){
      if(f.kind!=='wall'){furniture(g,f);continue}
      const w=Math.max(f.w,f.d),a=group(g,f.x,0,f.z,f.d>f.w?PI/2:0)
      if(f.z===-4.6&&Math.abs(f.x)<4){arch(g,f.x,f.z,2.88,0,true);continue}
      box(a,0,2.205,0,w,4.41,.2,0xe7bc8c)
      for(const s of [-1,1]){
        const b=group(a,0,0,0,s===1?0:PI)
        box(b,0,.62,.106,w,1.24,.055,walnut)
        for(let i=0;i<Math.floor(w/.96);i++)panel(b,-w/2+.5+i*.97,.61,.14,.935,.99)
        for(const [h,c] of [[.077,walnut],[1.179,oak],[1.245,brass],[3.93,walnut],[4.03,brass],[4.2,oak]])box(b,0,h,.154,w,h===1.245?.032:.094,.135,c)
        if(w>2.52)frame(b,0,2.569,Math.min(w*.66,3),1.54,.13,f.x<0?stillLife:painting)
      }
    }
    for(const s of [-1,1]){
      arch(g,3.9*s,-4.6,2)
      arch(g,s*6,-2.3,1.94,PI/2);arch(g,s*6,2.4,2.13,PI/2)
      arch(g,s*9.3,0,2.04)
      for(const z of [-3.34,1.32,3.49])column(g,s*5.84,z)
      column(g,2.91*s,-4.42)
      for(const k of [0,.115])box(g,s*(5.64-k),.004,.93,.043,.005,10.75,walnut)
      for(const z of [-4.06,6.12])box(g,0,.005,z,.04+11.27,.005,.072,walnut)
    }
    arch(g,-2.2,6.6,2)
    for(const x of [-6.65,-3.7,4.5])arch(g,x,9.6,2,PI/2)
    chandelier(ceiling,0,9.4,.87)
    box(ceiling,0,4.51,4,25.45,.2,17.32,0xf5dbb1)
    for(let i=-4;i<=4;i++)box(ceiling,i*3,4.31,.91,.17,.267,11.3,walnut)
    for(let i=-1;i<3;i++)box(ceiling,0,4.28,i*3,25.14,.221,.156,oak)
    for(const [x,z,s] of [[0,.4,1],[-9,-2,.66],[-9.47,3.55,.58],[9.6,-2,.66],[9.45,3.89,.62]])chandelier(ceiling,x,z,s)
    const {x,z}=Casa.dock
    box(g,x,.026,z,1.24,.046,1.24,ink);box(g,x,.322,z+.55,1.25,.644,.14,walnut)
    for(const s of [-1,1])box(g,x+s*.53,.064,z,.033,.024,1,aqua)
    ring(g,x,.058,z,.412,.019,aqua)
    // Cypress garden and distant ridges beyond the terrace.
    for(let i=-8;i<=8;i++){
      const h=1.36+rnd()*2.24
      for(const [x,z] of [[i*1.73,-12.44],[13.46,i*1.5],[-13.46,i*1.5]]){
        cyl(g,x,.7,z,.125,1.4,walnut)
        orb(g,x,h*.76+.64,z,.45,h*.73,.42,i%3?0x25492c:0x486332)
      }
      orb(g,i*4,-1,-19-rnd()*8,6,3+rnd()*5,5,i%2?0x859180:0x778580,true)
    }
    box(g,0,.31,-12.28,26,.61,.45,stone)
    for(const sign of [-1,1])box(g,sign*12.76,.32,-8.5,.45,.64,8,stone)
    bake(g,true,!new URLSearchParams(location.search).has('classic'));bake(ceiling,false)
    for(const group of [g,ceiling]){
      group.updateMatrixWorld(true)
      group.traverse(obj=>{obj.matrixAutoUpdate=false})
    }
    return {ceiling,floor}
  }
  function robot(scene){
    const root=group(scene),g=group(root),ivory=0xfff7df,wheels=[]
    shadow(g,0,0,1.06,.96,.034)
    cyl(g,0,.187,0,.267,.233,ink,.29,32)
    cyl(g,0,.293,0,.296,.065,brass,.296,32)
    cyl(g,0,.452,0,.298,.27,ivory,.213,32)
    orb(g,0,.54,0,.235,.145,.225,ivory)
    cyl(g,0,.665,0,.139,.09,ink)
    for(const s of [-1,1]){
      const wheel=group(root,.271*s,.142,0),tire=group(wheel,0,0,0)
      cyl(tire,0,0,0,.151,.083,0x202528,.151,24).rotation.z=PI/2
      cyl(tire,.046*s,0,0,.111,.019,brass).rotation.z=PI/2
      cyl(tire,.06*s,0,0,.08,.013,ink).rotation.z=PI/2
      for(let i=0;i<8;i++)box(tire,.072*s,.058*Math.sin(i*PI/4),.058*Math.cos(i*PI/4),.008,.017,.017,stone)
      bake(tire,false);wheels.push(wheel)
      rod(g,[s*.19,.511,.063],[s*.214,.487,.283],.061,ink)
      rod(g,[s*.214,.487,.283],[s*.166,.603,.385],.056,ivory)
      orb(g,s*.21,.488,.278,.065,.065,.065,brass)
      for(let i=0;i<4;i++)box(g,s*.272,.316+i*.023,-.041,.011,.01,.087,ink)
    }
    ring(g,0,.336,0,.293,.008,aqua)
    cyl(g,0,.586,.397,.255,.039,brass,.261,32)
    cyl(g,0,.612,.397,.24,.012,ink,.24,32);ring(g,0,.62,.397,.249,.011,brass)
    orb(g,0,.826,0,.297,.203,.253,ivory)
    orb(g,0,.828,.131,.269,.168,.154,brass)
    orb(g,0,.828,.144,.261,.158,.154,0x091b22)
    cyl(g,0,1.02,0,.117,.07,ink);cyl(g,0,1.056,0,.118,.018,aqua)
    cyl(g,0,1.08,0,.12,.038,brass)
    bake(g,false)
    const eyes=group(root),glow=new T.MeshBasicMaterial({color:teal})
    for(const s of [-1,1])orb(eyes,.092*s,.84,.287,.026,.044,.015,glow)
    return {root,wheels,eyes,glow}
  }
  function human(scene,p,index){
    const root=group(scene),body=group(root),arms=[],legs=[]
    const seated=p.seated,female=[1,3,6].includes(index)
    const skin=[0xc57d51,0xe0aa83,0xc18259,0xeab696,0xae6844,0xd3976b,0xe3a37b][index]
    const hair=[0x91847a,0x48251b,0x241917,0x683b1f,0x2c201b,0x34271c,0x64341f][index]
    const suit=[0x252731,0x165751,0x694431,0x922c28,0x27384b,0xf8ead6,0x545b62][index]
    const pants=female?suit:index===5?ink:suit,hi=seated?.574:.91
    const trunk=group(body,0,hi,0)
    orb(trunk,0,.285,0,.237,.355,.149,suit)
    cyl(trunk,0,.227,0,.19,.424,suit,.225).scale.z=.13
    orb(trunk,0,.429,0,.263,.127,.134,suit)
    cyl(trunk,0,.555,0,.072,.16,skin)
    if(!female){
      box(trunk,0,.377,.125,.129,.218,.032,cream)
      box(trunk,0,.369,.15,.044,.253,.012,index===0?wine:ink)
      for(const s of [-1,1]){
        box(trunk,.111*s,.362,.126,.097,.28,.032,suit).rotation.z=-s*.31
        box(trunk,.049*s,.482,.142,.074,.042,.022,cream).rotation.z=s*.55
      }
      box(trunk,-.151,.39,.134,.07,.024,.014,cream)
    }else{
      ring(trunk,0,.49,0,.109,.011,brass)
      orb(trunk,0,.439,.146,.023,.03,.013,brass)
      cyl(trunk,0,-.041,0,.252,.302,suit,.173).scale.z=.179
    }
    for(let i=0;i<3;i++)orb(trunk,0,.215-i*.062,.151,.011,.011,.009,brass)
    const face=group(trunk,0,.708,.021)
    orb(face,0,0,0,.138,.175,.142,skin)
    orb(face,0,.08,-.038,.15,.139,.153,hair)
    orb(face,-.052,.141,.048,.113,.061,.101,hair)
    if(female){
      orb(face,0,.003,-.119,.177,.241,.136,hair)
      orb(face,.029,.172,-.119,.104,.092,.098,hair)
    }
    for(const s of [-1,1]){
      orb(face,s*.134,-.003,0,.026,.042,.025,skin)
      orb(face,s*.051,.01,.134,.018,.011,.007,0xf0d9ca)
      orb(face,s*.05,.009,.14,.009,.011,.006,0x231b19)
      box(face,s*.052,.038,.133,.052,.012,.009,hair).rotation.z=s*.105
      if(index===0)orb(face,s*.029,-.064,.133,.036,.012,.012,0x59473c)
      if(female)orb(face,s*.137,-.045,.021,.014,.026,.012,brass)
    }
    orb(face,0,-.022,.14,.023,.036,.028,skin)
    orb(face,0,-.084,.118,.037,.005,.006,0x8b483b)
    for(const s of [-1,1]){
      const arm=group(root,s*.225,hi+.42,0)
      const elbow=[s*.087,-.292,seated?.073:-.029],hand=[s*(seated?-.118:.061),seated?-.301:-.548,seated?.312:.101]
      rod(arm,[0,0,0],elbow,.079,suit,.068);orb(arm,...elbow,.068,.07,.068,suit)
      rod(arm,elbow,hand,.068,suit,.051);orb(arm,...hand,.051,.057,.072,skin)
      bake(arm,false);arms.push(arm)
      const leg=group(root,s*.113,hi,0)
      const knee=[0,seated?.025:-.429,seated?.57:.023],foot=[0,-hi+.086,seated?.62:0]
      rod(leg,[0,0,0],knee,.109,pants,.091);orb(leg,...knee,.092,.095,.091,pants)
      rod(leg,knee,foot,.088,pants,.068);orb(leg,0,.079-hi,foot[2]+.042,.084,.072,.159,0x291a17)
      bake(leg,false);legs.push(leg)
    }
    if(!seated)shadow(body,0,0,1.05,.79,.033)
    bake(body,false);root.userData.person=p.name
    root.scale.setScalar(index===3?.914:index===0?1.059:1)
    return {root,legs,arms}
  }
  function item(scene,id){
    const g=group(scene)
    if(id==='water'){
      const glass=new T.MeshPhongMaterial({color:0xc5fcff,transparent:true,opacity:.36,shininess:100,depthWrite:false})
      cyl(g,0,.117,0,.073,.234,glass,.085)
      cyl(g,0,.09,0,.067,.154,0x70c8dd,.076)
      ring(g,0,.235,0,.084,.006,cream);ring(g,0,.012,0,.072,.006,cream)
    }else if(id==='coffee'||id==='tea'){
      cyl(g,0,.014,0,.128,.021,cream);cyl(g,0,.081,0,.06,.127,cream,.091)
      cyl(g,0,.147,0,.083,.007,id==='tea'?0xc57c27:walnut)
      ring(g,.09,.09,0,.044,.009,brass).rotation.x=0
    }else if(id==='keys'){
      ring(g,0,.013,0,.047,.008,brass)
      for(const s of [-1,1])box(g,s*.037,.018,.075,.025,.013,.116,brass)
    }else if(id==='document'||id==='towel'){
      box(g,0,.026,0,.307,.047,.231,id==='towel'?0xa7cdcd:cream)
      box(g,0,.065,0,.272,.035,.208,id==='towel'?cream:0xc18a41)
    }else if(id==='book'){
      box(g,0,.038,0,.228,.076,.275,0x204656);box(g,.01,.039,0,.219,.044,.278,cream)
    }else{
      box(g,0,.122,0,.31,.244,.282,0xc99459)
      box(g,0,.125,0,.053,.254,.289,walnut)
    }
    return bake(g,false)
  }
  function create(canvas){
    const renderer=new T.WebGLRenderer({canvas,antialias:!location.search.includes('film=1'),powerPreference:'high-performance'})
    const scene=new T.Scene(),camera=new T.PerspectiveCamera(60,1,.03,78)
    const blueprint=new T.OrthographicCamera(-20,20,15,-15,.1,64)
    blueprint.position.set(0,32,0)
    const skyTex=texture(16,512,(g,w,h)=>{
      const sky=g.createLinearGradient(0,0,0,h)
      for(const [k,c] of [[0,'#36749d'],[.34,'#86bad6'],[.48,'#ffdf9b'],[.52,'#ffcc93'],[1,'#d69b6c']])sky.addColorStop(k,c)
      g.fillStyle=sky;g.fillRect(0,0,w,h)
    })
    const sky=mesh(scene,new T.SphereGeometry(53,32,16),new T.MeshBasicMaterial({map:skyTex,side:T.BackSide,fog:false}),0,0,0)
    scene.fog=new T.FogExp2(0xffdfbb,.025)
    const hemi=new T.HemisphereLight(0xfff4ea,0xd6b29b,1.53)
    scene.add(hemi)
    const sun=new T.DirectionalLight(0xffdfae,2.33)
    sun.position.set(7,11,-14);sun.castShadow=true
    Object.assign(sun.shadow.camera,{left:-17,right:17,top:16,bottom:-16,near:1,far:47})
    sun.shadow.camera.updateProjectionMatrix()
    sun.shadow.mapSize.set(2048,2048);sun.shadow.normalBias=.016;sun.shadow.bias=-.00024
    scene.add(sun);scene.add(sun.target)
    const fill=new T.DirectionalLight(0xffecd7,.77);fill.position.set(-5,6,7);scene.add(fill)
    const lamp=new T.PointLight(0xffb050,10,8,1.7);lamp.position.set(0,2.82,.4);scene.add(lamp)
    renderer.shadowMap.enabled=true;renderer.shadowMap.type=T.PCFShadowMap
    renderer.shadowMap.autoUpdate=false;renderer.shadowMap.needsUpdate=true
    const {ceiling:roof,floor}=architecture(scene)
    const original=[floor.material.map,brocade.map],finishes=[original]
    function environment(style,light){
      if(!finishes[style])finishes[style]=[false,true].map(rug=>{
        const map=texture(512,512,(ctx,w,h)=>{
          let state=style*100+(rug?11:29)
          const noise=()=>((state=Math.imul(state,1664525)+1013904223>>>0)/4294967296)
          ctx.fillStyle=rug?(style===1?'#204458':'#c6a87d'):(style===1?'#b8bec3':'#604e49')
          ctx.fillRect(0,0,w,h)
          for(let j=0;j<28000;j++){
            ctx.fillStyle=noise()<.5?'#ffffff30':'#100c142e'
            const x=noise()*w,y=noise()*h
            if(rug)ctx.fillRect(x,y,style===1?6:2,style===1?2:7)
            else ctx.fillRect(x,y,noise()*3,noise()*3)
          }
          ctx.strokeStyle=rug?'#ffffff33':'#282323aa'
          ctx.lineWidth=rug?1:3
          const step=rug?8:128
          for(let j=0;j<w;j+=step){
            ctx.beginPath();ctx.moveTo(j,0);ctx.lineTo(j,h);ctx.moveTo(0,j);ctx.lineTo(w,j);ctx.stroke()
          }
        })
        map.repeat.copy(original[+rug].repeat);return map
      })
      ;[floor.material.map,brocade.map]=finishes[style]
      const [a,b,c,d,color]=[[1.53,2.33,.77,10,0xfff4ea],[.57,.22,.77,32,0xfff4ea],[.32,.08,.19,3,0x839dff],[1.7,3.7,.9,28,0xffbb86]][light]
      hemi.intensity=a;sun.intensity=b;fill.intensity=c;lamp.intensity=d;hemi.color.set(color)
    }
    // A reduced-resolution mirrored pass gives polished marble a soft reflection.
    // It is skipped in Eco mode and for overhead views.
    const mirror=new T.PerspectiveCamera(),targetTex=new T.WebGLRenderTarget(384,216)
    const reflection={value:0},viewport={value:new T.Vector2()}
    floor.material.onBeforeCompile=shader=>{
      shader.uniforms.mirrorImage={value:targetTex.texture}
      shader.uniforms.mixAmount=reflection;shader.uniforms.screenSize=viewport
      shader.fragmentShader='uniform sampler2D mirrorImage; uniform float mixAmount; uniform vec2 screenSize;\n'+shader.fragmentShader.replace('#include <opaque_fragment>',`
        vec2 sampleAt=gl_FragCoord.xy/screenSize;
        sampleAt.y=1.0-sampleAt.y;
        float grazing=1.0-abs(dot(normal, normalize(vViewPosition)));
        vec3 reflected=texture2D(mirrorImage,sampleAt).rgb;
        outgoingLight=mix(outgoingLight,reflected,mixAmount*(0.32+grazing*grazing));
        #include <opaque_fragment>`)
    }
    const bot=robot(scene),humans=Casa.people.map((a,i)=>human(scene,{seated:a[5],name:a[0]},i))
    const standing=Casa.people.slice(0,2).map((a,i)=>human(scene,{seated:false,name:a[0]},i))
    const goods3=Object.fromEntries(Object.keys(goods).map(k=>[k,item(scene,k)]))
    const fence=group(scene,-6,0,2.4,PI/2)
    box(fence,0,1.31,0,2.06,2.62,.12,walnut);panel(fence,0,1.31,.06,1.93,2.48)
    bake(fence,false)
    const path=group(scene),rays=group(scene),barriers=group(scene)
    const target=group(scene)
    ring(target,0,.043,0,.394,.022,lit)
    const gem=mesh(target,new T.OctahedronGeometry(.124),new T.MeshBasicMaterial({color:0xffbd37}),0,.59,0)
    const dotGeo=new T.SphereGeometry(.039,6,5),dots=new T.InstancedMesh(dotGeo,aqua,290)
    dots.frustumCulled=false;path.add(dots)
    const accent=new T.MeshBasicMaterial({color:0xf2ba60})
    let oldExtras='',mode=1,orbit=0,zoom=1,height=.41,quality='Auto',topAngle=0,showRoute=true
    const free=new T.Vector3(0,2,4.6),matrix=new T.Matrix4()
    function resize(){
      const ratio=quality==='High'?1.22:quality==='Eco'?.55:.89
      const pixels=quality==='High'?2200000:quality==='Eco'?440000:990000
      renderer.setPixelRatio(Math.min(ratio,Math.sqrt(pixels/(innerWidth*innerHeight))))
      renderer.setSize(innerWidth,innerHeight,false)
      renderer.getDrawingBufferSize(viewport.value)
      camera.aspect=innerWidth/innerHeight;camera.updateProjectionMatrix()
    }
    addEventListener('resize',resize);resize()
    const wallsForCamera=fixtures.filter(f=>['wall','stair','shelf','fireplace','garage','entry','store','cabinet','wardrobe'].includes(f.kind))
    let chase=null
    function setMode(n){chase=null;mode=n;orbit=0;zoom=1;height=.41}
    function positionCamera(m,t){
      const b=m.bot
      const now=performance.now(),dt=chase?clamp((now-chase.now)/1000,0,.12):0
      camera.up.set(0,1,0)
      const focus=new T.Vector3(b.x,.82,b.z),p=focus.clone()
      roof.visible=mode!==3;bot.root.visible=mode!==2
      let fov=60
      if(mode===3){
        const h=Math.max(14/camera.aspect,14.7)*zoom,w=h*camera.aspect
        Object.assign(blueprint,{left:-w,right:w,top:h,bottom:-h})
        blueprint.up.set(Math.sin(topAngle),0,-Math.cos(topAngle))
        blueprint.lookAt(0,0,0);blueprint.updateProjectionMatrix()
        return
      }else if(mode===2){
        p.y=.94;focus.set(b.x+Math.sin(b.yaw+orbit),.78+height-.41,b.z+Math.cos(b.yaw+orbit));fov=78
      }else if(mode===6){
        p.copy(free);focus.set(free.x+Math.sin(orbit),free.y+height-.41,free.z-Math.cos(orbit))
      }else if(mode===1||mode===4){
        const film=mode===4
        const waypoint=m.path.find(q=>Math.hypot(q.x-b.x,q.z-b.z)>.48)
        const heading=waypoint&&!m.manual?Math.atan2(waypoint.x-b.x,waypoint.z-b.z):b.yaw
        const delta=x=>Math.atan2(Math.sin(x),Math.cos(x))
        const beat=m.done?'arrival':m.dwell?'pickup':m.cargo?'return':'approach'
        const bias=film?({arrival:1.95,pickup:1.22,return:-.83,approach:.62})[beat]:.12
        const intended=heading+orbit+bias
        const length=(film?(m.dwell||m.done?2.65:4.05):3.62)*zoom
        const blockers=m.door?[...wallsForCamera,{x:-6,z:2.4,w:.22,d:2.15}]:wallsForCamera
        function roomAt(angle){
          const dx=-Math.sin(angle),dz=-Math.cos(angle)
          let stop=length
          for(const r of blockers){
            const x=r.x-b.x,z=r.z-b.z,w=r.w*.5+.19,d=r.d*.5+.19
            if(Math.abs(x)>length+w||Math.abs(z)>length+d)continue
            const ax=(x-w)/(dx||1e-9),bx=(x+w)/(dx||1e-9)
            const az=(z-d)/(dz||1e-9),bz=(z+d)/(dz||1e-9)
            const enter=Math.max(Math.min(ax,bx),Math.min(az,bz))
            const exit=Math.min(Math.max(ax,bx),Math.max(az,bz))
            if(exit>=Math.max(.02,enter))stop=Math.min(stop,Math.max(.05,enter-.09))
          }
          return stop
        }
        if(!chase||chase.sim!==m||Math.hypot(chase.x-b.x,chase.z-b.z)>2)
          chase={sim:m,yaw:intended,x:b.x,z:b.z,r:length,h:film?1.25:2.1,now,aim:0,guest:0,side:0}
        // Prefer a stable shoulder. Change sides only if the extra sightline warrants it.
        let best=-Infinity,side=0
        for(const offset of [0,.48,-.48,1,-1,1.57,-1.57,2.35,-2.35,Math.PI]){
          const angle=intended+offset
          const score=roomAt(angle)-.65*Math.abs(offset)-.25*Math.abs(delta(angle-chase.yaw))+(offset===chase.side?.32:0)
          if(score>best){best=score;side=offset}
        }
        chase.side=side
        const turn=delta(intended+side-chase.yaw),slew=film?1.32:2.05
        chase.yaw+=clamp(turn*(1-Math.exp(-dt*(film?2.3:4))),-slew*dt,slew*dt)
        const sx=Math.sin(chase.yaw),sz=Math.cos(chase.yaw)
        const clearance=roomAt(chase.yaw)
        const ease=1-Math.exp(-dt*8)
        chase.x+=(b.x-chase.x)*ease;chase.z+=(b.z-chase.z)*ease;chase.now=now
        chase.r=Math.min(clearance,chase.r+(clearance-chase.r)*(1-Math.exp(-dt*2.1)))
        const tight=clamp((2.65-chase.r)/2.4,0,1)
        const desired=clamp((film?(m.done?1.23:1.42):2.1)+(height-.41)*3+1.85*tight,1,3.75)
        chase.h=Math.max(1.1+1.45*tight,chase.h+(desired-chase.h)*(1-Math.exp(-dt*3.8)))
        p.set(b.x-sx*chase.r,chase.h,b.z-sz*chase.r)
        chase.aim+=((m.done||m.dwell?0:Math.min(.72,chase.r*.21))-chase.aim)*ease
        focus.set(chase.x+sx*chase.aim,.65,chase.z+sz*chase.aim)
        const guest=m.done&&m.newest&&m.people.find(person=>person.name===m.newest.who)
        chase.guest+=((guest?.38:0)-chase.guest)*(1-Math.exp(-dt*1.6))
        if(guest){focus.x+=(guest.x-focus.x)*chase.guest;focus.z+=(guest.z-focus.z)*chase.guest;focus.y+=chase.guest*.57}
        fov=(film?43:55)+tight*12
      }else{
        p.set(b.x-Math.sin(b.yaw+orbit)*3.36*zoom,3.62,b.z-Math.cos(b.yaw+orbit)*3.36*zoom)
      }
      camera.position.copy(p);camera.lookAt(focus)
      if(camera.fov!==fov){camera.fov=fov;camera.updateProjectionMatrix()}
    }
    const beams=Array.from({length:7},()=>box(rays,0,0,0,.012,.012,1,accent))
    function draw(m,t){
      const b=m.bot
      bot.root.position.set(b.x,0,b.z);bot.root.rotation.y=b.yaw
      bot.glow.color.set(m.fault?0xff4231:m.charging?0x58ff74:b.charge<=20?0xff9031:teal)
      bot.eyes.scale.y=(t%5<.11)?.94:1
      bot.wheels.forEach((w,i)=>w.rotation.x=(i?b.rightDist:b.leftDist||0)/.151||0)
      const activeWho=m.active?.who
      m.people.forEach((p,i)=>{
        if(standing[i]){humans[i].root.visible=!!p.seated;standing[i].root.visible=!p.seated}
        const h=standing[i]&&!p.seated?standing[i]:humans[i]
        h.root.position.set(p.x,0,p.z);h.root.rotation.y=p.yaw+.019*Math.sin(t*.89+i)
        const receiving=Object.values(m.deliveries).includes(p.name)||activeWho===p.name&&m.dwell&&m.cargo
        for(const side of [0,1]){
          const swing=p.moving?Math.sin(p.walk+side*PI)*.5:0
          h.legs[side].rotation.x=swing
          h.arms[side].rotation.z=receiving&&!p.seated?(side?-.34:.34):0
          h.arms[side].rotation.x=receiving?(p.seated?-.1:-.85):-swing+.033*Math.sin(t+i)
        }
      })
      for(const [name,g] of Object.entries(goods3)){
        const home=goods[name],rec=m.people.find(p=>p.name===(m.cargo===name?activeWho:m.deliveries[name]))
        const pickup=m.cargo===name
        const tray=new T.Vector3(b.x+.39*Math.sin(b.yaw),.63,b.z+.39*Math.cos(b.yaw))
        const hands=rec&&new T.Vector3(rec.x+(rec.seated?.35:.465)*Math.sin(rec.yaw),
          (rec.seated?.735:1.066)*(rec.name==='Sofia'?.914:rec.name==='Lorenzo'?1.059:1),
          rec.z+(rec.seated?.35:.465)*Math.cos(rec.yaw))
        g.position.set(home.x,home.y,home.z)
        if(pickup)g.position.copy(tray)
        else if(rec)g.position.copy(hands)
        if(m.active?.item===name&&m.dwell){
          const u=clamp(1-m.dwell/1.2,0,1)
          g.position.lerp(pickup?hands:tray,u*u*(3-2*u))
          g.position.y+=.22*Math.sin(PI*u)
        }
        g.visible=true
      }
      fence.visible=m.door
      if(oldExtras!==JSON.stringify(m.extras)){
        oldExtras=JSON.stringify(m.extras);barriers.clear()
        for(const o of m.extras){
          cyl(barriers,o.x,.235,o.z,.367,.47,0x924731,.31)
          cyl(barriers,o.x,.467,o.z,.321,.049,brass)
          plant(barriers,o.x,.48,o.z,.6)
        }
      }
      const points=[b,...m.path];let count=0
      for(let j=1;j<points.length;j++){
        const a=points[j-1],q=points[j],l=dist(a,q)
        for(let k=.07+(t*.55)%.206;k<l&&count<290;k+=.206){
          matrix.makeScale(1,.34,1).setPosition(a.x+(q.x-a.x)*k/l,.056,a.z+(q.z-a.z)*k/l)
          dots.setMatrixAt(count++,matrix)
        }
      }
      dots.count=count;dots.instanceMatrix.needsUpdate=true;path.visible=showRoute
      target.visible=!!m.goal&&showRoute
      if(m.goal){target.position.set(m.goal.x,0,m.goal.z);gem.rotation.y=t;gem.position.y=.5+.085*Math.sin(3*t)}
      rays.visible=mode===5
      if(rays.visible)Casa.ranges(b,m.objects).forEach((r,i)=>{
        const a=b.yaw+(i-3)*PI/9,s=beams[i]
        s.rotation.y=a;s.scale.z=r;s.position.set(b.x+Math.sin(a)*(.34+r/2),.145,b.z+Math.cos(a)*(.34+r/2))
      })
      positionCamera(m,t);scene.fog.density=mode===3?.004:.025
      reflection.value=mode===3||quality==='Eco'?0:.24
      if(reflection.value){
        mirror.copy(camera);mirror.position.y*=-1
        const v=camera.getWorldDirection(new T.Vector3());v.y*=-1
        mirror.up.set(0,-1,0);mirror.lookAt(v.add(mirror.position))
        floor.visible=false
        renderer.setRenderTarget(targetTex);renderer.render(scene,mirror)
        renderer.setRenderTarget(null);floor.visible=true
      }
      renderer.render(scene,mode===3?blueprint:camera)
    }
    // Render a 0.56 m square under the chassis, independent of the spectator camera.
    // Use scene lighting and textures but omit route graphics and the robot itself.
    const down=new T.OrthographicCamera(-.28,.28,.28,-.28,.01,.4)
    const sensor=new T.WebGLRenderTarget(32,32,{colorSpace:T.SRGBColorSpace})
    const pixels=new Uint8Array(32*32*4)
    let high
    function floorFrame(b,n=32){
      if(n!==32&&n!==224)throw Error('Unsupported sensor size')
      if(n===224&&!high)high={target:new T.WebGLRenderTarget(n,n,{colorSpace:T.SRGBColorSpace}),buffer:new Uint8Array(n*n*4)}
      const targetBuffer=n===32?sensor:high.target,buf=n===32?pixels:high.buffer
      down.position.set(b.x,.24,b.z)
      down.up.set(Math.sin(b.yaw),0,Math.cos(b.yaw))
      down.lookAt(b.x,0,b.z)
      const overlay=[bot.root,path,target,rays],visible=overlay.map(g=>g.visible)
      const old=renderer.getRenderTarget(),mix=reflection.value
      try{
        overlay.forEach(g=>g.visible=false)
        reflection.value=0
        renderer.setRenderTarget(targetBuffer)
        renderer.render(scene,down)
        renderer.readRenderTargetPixels(targetBuffer,0,0,n,n,buf)
      }finally{
        renderer.setRenderTarget(old)
        reflection.value=mix
        overlay.forEach((g,i)=>g.visible=visible[i])
      }
      const rgb=new Uint8Array(n*n*3)
      for(let y=0;y<n;y++){
        let src=(n-y-1)*n*4,dst=y*n*3
        for(let x=0;x<n;x++,src+=4){
          rgb[dst++]=buf[src];rgb[dst++]=buf[src+1];rgb[dst++]=buf[src+2]
        }
      }
      return rgb
    }
    const ray=new T.Raycaster()
    function pick(x,y){
      ray.setFromCamera({x:x/innerWidth*2-1,y:1-y/innerHeight*2},mode===3?blueprint:camera)
      const hit=ray.intersectObjects([...humans,...standing].map(h=>h.root).filter(g=>g.visible),true)[0]
      if(hit){
        let g=hit.object
        while(g&&!g.userData.person)g=g.parent
        if(g)return g.userData.person
      }
      const q=ray.ray.intersectPlane(new T.Plane(new T.Vector3(0,1,0),0),new T.Vector3())
      return q?pt(q.x,q.z):null
    }
    return {environment,draw,pick,floorFrame,setMode,get mode(){return mode},set quality(q){quality=q;resize()},
      get stats(){return renderer.info.render},set route(v){showRoute=v},
      drag(dx,dy){if(mode===3)topAngle+=dx*.004;else orbit+=(mode===6?1:-1)*dx*.006;height=clamp(height+(mode===2||mode===6?-1:1)*dy*.004,-.28,1.12)},
      zoom(v){zoom=clamp(zoom+v*.001,.47,1.9)},
      fly(v,w,dt){free.x=clamp(free.x+(Math.sin(orbit)*v+Math.cos(orbit)*w)*dt*3,-12,12);free.z=clamp(free.z+(-Math.cos(orbit)*v+Math.sin(orbit)*w)*dt*3,-11.5,12.22)},
      night(on){hemi.intensity=on?.57:1.53;sun.intensity=on?.22:2.33;lamp.intensity=on?32:10;sky.material.color.set(on?0x314874:0xffffff);scene.fog.color.set(on?0x171936:0xffdfbb)}
    }
  }
  return {create}
})()
