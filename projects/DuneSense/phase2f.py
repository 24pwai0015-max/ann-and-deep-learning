"""Select a two-network decoder on A only. B is a reused regression check."""
import json, subprocess
from pathlib import Path
import numpy as np
from models.architecture_mlp import risk,bat,keras
from models.optimize_battery import samples,battery_table,H

models=[keras.models.load_model(Path("outputs/optimization/architectures")/f"mlp_{name}.keras",compile=False)
        for name in ("residual_44","standard_43")]

def outputs(x):
    return [m(x,training=False).numpy().astype(float) for m in models]

def decode(pair,ladder,weight,power):
    a,b=pair
    p=(weight*a+(1-weight)*b)**power
    p/=p.sum(-1,keepdims=True)
    return (p.reshape(-1,2,4)*ladder).sum(-1).mean(1)

def prepare(data,stride):
    x,s,u=samples(data,stride)
    return outputs(bat.features(x)),bat.ladder(s),s.mean(1),u.mean(1)

def evaluate(data,params):
    pair,ladder,current,truth=data
    pred=decode(pair,ladder,*params)
    return dict(params=params,n=len(pred),**risk(truth,current,pred))

a=battery_table("a")[1]
v=prepare(a.iloc[int(.8*len(a)):],100)
base=[.5,2.]
ref=evaluate(v,base)
grid=[evaluate(v,[i/40,j/20]) for i in range(41) for j in range(10,101)]
def eligible(r):
    return all(r[k]<=ref[k]+1e-10 for k in ("mae","rmse","low_mae")) and all(r["alerts"][k]<=ref["alerts"][k] for k in ("missed","early"))
best=min(filter(eligible,grid),key=lambda r:r["score"])
params=best["params"]
b=battery_table("b")[1]
result=dict(validation=[ref,best],grid=len(grid),eligible=sum(map(eligible,grid)))
for name in ("routine_b","offset_checks"):
    data=prepare(b if name=="routine_b" else b.iloc[H//2:],H)
    result[name]=[evaluate(data,q) for q in [base,[0,5],params]]
print(result)
Path("phase2d-results/phase2f.json").write_text(json.dumps(result,indent=2,default=float))
rows=json.loads(subprocess.check_output(["node","-e","console.log(JSON.stringify(require('./casa_autonoma/neural-data.js').windows))"]))
x=np.array([r["x"] for r in rows],dtype="float32").reshape(-1,9)
# A fixed midpoint between the two operational decoders, assessed on reused data.
def blend(data):
    pair,ladder,current,truth=data
    p=decode(pair,ladder,.5,2)
    q=decode(pair,ladder,0,5)
    return risk(truth,current,(p+q)/2)
report=dict(validation=blend(v),routine_b=blend(prepare(b,H)),offset_checks=blend(prepare(b.iloc[H//2:],H)))
print(report)
Path("phase2d-results/midpoint.json").write_text(json.dumps(report,indent=2,default=float))
# Minimize validation squared error along the segment connecting the two forecasts.
def components(data):
    pair,ladder,current,truth=data
    p=decode(pair,ladder,.5,2)
    q=decode(pair,ladder,0,5)
    return p,q-p,current,truth
p,delta,_,truth=components(v)
weight=float(np.clip(delta@(truth-p)/(delta@delta),0,1))
def score(data):
    p,delta,current,truth=components(data)
    return risk(truth,current,p+weight*delta)
result=dict(weight=weight,validation=score(v),routine_b=score(prepare(b,H)),offset_checks=score(prepare(b.iloc[H//2:],H)))
print(result)
Path("phase2d-results/blend.json").write_text(json.dumps(result,indent=2,default=float))
pair=outputs(x)
ladder=np.array([r["ladder"] for r in rows])
ref=(1-weight)*decode(pair,ladder,.5,2)+weight*decode(pair,ladder,0,5)
Path("casa_autonoma/balanced-reference.json").write_text(json.dumps(ref.tolist()))
