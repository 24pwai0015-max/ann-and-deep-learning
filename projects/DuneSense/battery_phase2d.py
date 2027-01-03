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
def trial(data, weight, exponent):
    probs,s,u=data
    p=(weight*probs[old]+(1-weight)*probs["mlp_standard_43"])**exponent
    p/=p.sum(-1,keepdims=True)
    pred=(bat.ladder(s)*p).sum(-1).mean(1)
    return dict(weight=weight,exponent=exponent,**risk(u.mean(1),s.mean(1),pred))

v=compute(A.iloc[int(len(A)*.8):],100)
baseline=trial(v,.5,2)
grid=[trial(v,w/20,e/4) for w in range(21) for e in range(4,21)]
best=min([r for r in grid if r["alerts"]["missed"]<=baseline["alerts"]["missed"]],key=lambda r:r["score"])
test=compute(battery_table("b")[1],H)
results=dict(validation=[baseline,best],routine_b=[trial(test,r["weight"],r["exponent"]) for r in [baseline,best]])
print(json.dumps(results,indent=2,default=float))
Path("outputs/advanced/phase2d/battery.json").write_text(json.dumps(results,indent=2,default=float))

# Independently check standard-43 decoding on every simulator replay window.
import subprocess
assert best["weight"]==0 and best["exponent"]==5
windows=json.loads(subprocess.check_output(["node","-e","console.log(JSON.stringify(require('./casa_autonoma/neural-data.js').windows))"]))
x=np.array([r["x"] for r in windows],dtype="float32").reshape(-1,9)
p=models["mlp_standard_43"](x,training=False).numpy().astype(float)**5
p/=p.sum(-1,keepdims=True)
expected=(p.reshape(-1,2,4)*np.array([r["ladder"] for r in windows])).sum(-1).mean(1)
Path("casa_autonoma/sharp-reference.json").write_text(json.dumps(expected.tolist()))
