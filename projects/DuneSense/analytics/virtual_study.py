"""Score frozen models and verify interactive inference before running matched surveys."""
import json
import numpy as np
import pandas as pd

from analytics.context_study import decision, read
from controller.ablation import POLICIES
from controller.evaluate import compare
from controller.optimized import OUT, OptimizedReplay
from models import adapt_terrain as data, virtual_battery as bat, optimize_battery as packs
from models.context import cal,score_grids,terrain


def check_charge(replay):
    run=packs.battery_table("b")[1]
    result={}
    for stride in (packs.H,packs.battery.STRIDE):
        x,c,f=packs.samples(run,stride)
        actual,current=f.mean(1),c.mean(1)
        prior=bat.original(packs.keras.models.load_model(cal.CHARGE,compile=False),x,c)
        optimized=replay.forecasts(x,c)
        if stride==packs.H:
            np.testing.assert_allclose([replay.projected(i) for i in range(len(c))],optimized,atol=1e-5)
        key=f"step_{stride//10}s"
        result[key]={}
        for name,values in [("prior",prior),("optimized",optimized)]:
            result[key][name]=dict(**packs.scores(actual,values,current),
                alerts=cal.warnings(current,actual,values,replay.reserve_margin_pp))
        pd.DataFrame(dict(current=current,actual=actual,prior=prior,optimized=optimized)).to_csv(
            OUT/f"charge_{key}.csv",index=False)
    return result


def check_terrain(replay):
    meta=data.manifest()
    rows,_,idx=read("test")
    ref=json.loads((data.OUT/"terrain.json").read_text())["adapted"]
    results={}
    for key in ["jpl","field","lab"]:
        if key=="jpl":
            images=replay.pixels
            truth=pd.Categorical(rows.label,cal.CLASSES).codes
        else:
            images,truth=data.extra(meta,key,"test")
        scores=score_grids(replay.cnn,images)
        labels,conf=decision(scores,replay.setting)
        if key=="jpl":
            labels=labels.reshape(scores.shape[:-1])[idx]
            conf=conf.reshape(scores.shape[:-1])[idx]
            for j in np.linspace(0,len(labels)-1,25,dtype=int):
                p=replay.visual(int(replay.index[j]))
                assert p.label==cal.CLASSES[labels[j]]
                np.testing.assert_allclose(p.confidence,conf[j],atol=1e-5)
            rows["predicted"]=np.array(cal.CLASSES)[labels]
            rows["confidence"]=conf
            rows.to_csv(OUT/"vision.csv", index=False)
        stats=terrain.scores(truth,labels)
        results[key]=dict(prior=ref[key],optimized=stats)
        print(key,stats,flush=True)
    return results


def main():
    replay=OptimizedReplay()
    battery=check_charge(replay)
    print(battery,flush=True)
    terrain_results=check_terrain(replay)
    report=dict(terrain=terrain_results,battery=battery)
    (OUT/"metrics.json").write_text(json.dumps(report,indent=2,allow_nan=False))
    log,totals=compare(replay,POLICIES)
    normal=log.loc[log.case=="normal"].groupby("policy")
    totals["normal_seconds"]=totals.policy.map(normal.duration_s.mean())
    totals["normal_wh"]=totals.policy.map(normal.energy_wh.mean())
    log.to_csv(OUT/"episodes.csv",index=False)
    totals.to_csv(OUT/"controllers.csv",index=False)
    print(totals.to_string(index=False))


if __name__=="__main__":
    main()
