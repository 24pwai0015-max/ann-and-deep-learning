"""Follow-up search, preserving routine B solely as a reused regression check."""
from pathlib import Path
import json, itertools, subprocess
import numpy as np
from models.architecture_mlp import risk,bat,keras
from models.optimize_battery import samples,battery_table,H
from casa_autonoma.export_models import head
models={p.stem:keras.models.load_model(p,compile=False) for p in sorted(Path("outputs/optimization/architectures").glob("mlp_*.keras"))}
def outputs(x):
    return {k:m(x,training=False).numpy().astype(float) for k,m in models.items()}
def decode(pair,ladder,names,power):
    p=np.mean([pair[k] for k in names],axis=0)**power
    p/=p.sum(-1,keepdims=True)
    return (p.reshape(-1,2,4)*ladder).sum(-1).mean(1)
def prepare(data,stride):
    x,s,u=samples(data,stride)
    return outputs(bat.features(x)),bat.ladder(s),s.mean(1),u.mean(1)
def evaluate(data,names,power):
    pair,ladder,current,truth=data
    return dict(names=names,power=power,n=len(truth),**risk(truth,current,decode(pair,ladder,names,power)))
a=battery_table("a")[1]
v=prepare(a.iloc[int(.8*len(a)):],100)
ref=evaluate(v,["mlp_residual_44","mlp_standard_43"],2)
grid=[evaluate(v,g,p/4) for size in [2,3] for g in itertools.combinations(models,size) for p in range(3,17)]
def eligible(r):
    return all(r[k]<=ref[k]+1e-10 for k in ("mae","rmse","low_mae")) and all(r["alerts"][k]<=ref["alerts"][k] for k in ("missed","early"))
best=min(filter(eligible,grid),key=lambda r:max(r[k]/ref[k] for k in ("mae","rmse","low_mae")))
b=battery_table("b")[1]
result=dict(validation=[ref,best],grid=len(grid),eligible=sum(map(eligible,grid)))
for name,start in [("routine_b",0),("offset_checks",H//2)]:
    data=prepare(b.iloc[start:],H)
    result[name]=[evaluate(data,r["names"],r["power"]) for r in [ref,best]]
print(result)
Path("phase2d-results/ensemble.json").write_text(json.dumps(result,indent=2,default=float))
rows=json.loads(subprocess.check_output(["node","-e","console.log(JSON.stringify(require('./casa_autonoma/neural-data.js').windows))"]))
x=np.array([r["x"] for r in rows],dtype="float32").reshape(-1,9)
pred=decode(outputs(x),np.array([r["ladder"] for r in rows]),best["names"],best["power"])
bundle=dict(nets=[head(models[n]) for n in best["names"]],power=best["power"],expected=pred.tolist())
Path("outputs/advanced/phase2e/ensemble.js").write_text("const Ensemble="+json.dumps(bundle,separators=(',',':'))+";if(typeof module!=='undefined')module.exports=Ensemble;\n")
