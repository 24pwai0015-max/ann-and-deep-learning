import json
from pathlib import Path
import numpy as np
from models.architecture_mlp import risk,bat,keras
from models.optimize_battery import samples,battery_table,H
A=battery_table('a')[1]
folder=Path('outputs/optimization/architectures')
models={p.stem:keras.models.load_model(p,compile=False) for p in sorted(folder.glob('mlp_*.keras'))}
old='mlp_residual_44'
def compute(data,step):
 x,s,u=samples(data,step)
 return {k:m(bat.features(x),training=False).numpy().reshape(-1,2,4).astype(float) for k,m in models.items()},s,u
def evaluate(data,names,temp):
 probs,s,u=data
 p=np.mean([probs[n] for n in names],axis=0)**(1/temp)
 p/=p.sum(-1,keepdims=True)
 pred=(bat.ladder(s)*p).sum(-1).mean(1)
 return dict(names=names,temp=temp,**risk(u.mean(1),s.mean(1),pred))
v=compute(A.iloc[int(len(A)*.8):],100)
groups=[[old]]+[[old,n] for n in models if n!=old]+[[n for n in models if 'residual' in n],list(models)]
grid=[evaluate(v,g,t) for g in groups for t in [1,.95,.9,.8,.7,.6,.5,1.1,1.2]]
base=grid[0]
best=min([r for r in grid if r['alerts']['missed']<=base['alerts']['missed']],key=lambda r:r['score'])
print(base,best)
test=compute(battery_table('b')[1],H)
out=dict(validation=[base,best],test=[evaluate(test,r['names'],r['temp']) for r in [base,best]])
print(out['test'])
Path('outputs/final/battery_phase2b.json').write_text(json.dumps(out,indent=2,default=float))
# Export the validated two-network decoder and independent parity targets.
import subprocess
from casa_autonoma.export_models import head
assert best["names"]==[old,"mlp_standard_43"] and best["temp"]==.5
bundle=head(models["mlp_standard_43"])
w=json.loads(subprocess.check_output(["node","-e","console.log(JSON.stringify(require('./casa_autonoma/neural-data.js').windows))"]))
x=np.array([r['x'] for r in w],dtype='float32').reshape(-1,9)
p=sum(models[n](x,training=False).numpy().astype(float) for n in best["names"])**2
p=p/p.sum(-1,keepdims=True)
expected=(p.reshape(-1,2,4)*np.array([r['ladder'] for r in w])).sum(-1).mean(1)
bundle['expected']=expected.tolist()
Path("casa_autonoma/battery-extra.js").write_text("const BatteryExtra="+json.dumps(bundle,separators=(',',':'))+";if(typeof module!=='undefined')module.exports=BatteryExtra;\n")
