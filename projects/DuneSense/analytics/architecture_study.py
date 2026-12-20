"""Evaluate frozen architecture choices on the common benchmarks; no test-time selection."""
import json
from time import perf_counter
import numpy as np
import pandas as pd

from analytics.context_study import decision,read
from controller.architecture import ArchitectureReplay,weights
from models import adapt_terrain as data, virtual_battery as bat
from models.architecture_cnn import OUT,keras,terrain,cal,save,build_encoders,select_features


def milliseconds(fn):
    for _ in range(3):
        fn()
    times=[]
    for _ in range(25):
        t=perf_counter()
        fn()
        times.append(1000*(perf_counter()-t))
    return float(np.median(times))


def evaluate_charge():
    chosen=json.loads((OUT/"mlp_selection.json").read_text())
    run=bat.packs.battery_table("b")[1]
    x,c,f=bat.packs.samples(run,bat.H)
    start,actual=c.mean(1),f.mean(1)
    dense,levels,future=bat.packs.samples(run,bat.packs.battery.STRIDE)
    rows=pd.DataFrame(dict(start=start,actual=actual))
    reports=[]
    for group in chosen["models"]:
        for r in group["runs"]:
            model=keras.models.load_model(weights(r,"mlp"),compile=False)
            mode=r["selected"]["mode"]
            pred=bat.predict(model,x,c,mode)
            name=r["name"]
            rows[f"{name}_{r['seed']}"]=pred
            all_pred=bat.predict(model,dense,levels,mode)
            main=r["seed"]==group["representative"]
            if main:
                rows[name]=pred
            result=dict(name=name,seed=r["seed"],representative=main,
                        parameters=r["parameters"],epoch=r["selected"]["epoch"],mode=mode,
                        validation_cost=r["selected"]["score"],validation_mae=r["selected"]["mae"],
                        **bat.packs.scores(actual,pred,start),
                        **cal.warnings(start,actual,pred,.25),
                        dense_mae=float(np.abs(all_pred-future.mean(1)).mean()),
                        dense_rmse=float(np.sqrt(np.mean((all_pred-future.mean(1))**2))),
                        median_ms=milliseconds(lambda:bat.predict(model,x[:1],c[:1],mode)))
            reports.append(result)
    rows.to_csv(OUT/"battery_predictions.csv",index=False)
    results=pd.DataFrame(reports)
    results.to_csv(OUT/"battery_results.csv",index=False)
    print(results[["name","seed","representative","mae","rmse","missed","low_mae"]].to_string(index=False),flush=True)
    return rows


def evaluate_vision():
    chosen=json.loads((OUT/"cnn_selection.json").read_text())
    if cal.digest(cal.VISION)!=chosen["source"]:
        raise ValueError("Feature extractor changed")
    encoder=build_encoders()["spatial"]
    meta=data.manifest()
    print("Scoring previously held-out images",flush=True)
    batch=data.benchmark(meta,"test",encoder)
    rows=read("test")[0]
    with np.load(data.CACHE/"test.npz",allow_pickle=False) as cache:
        probe=cache["pixels"][:2].reshape(-1,32,32,3)
    results=[]
    details={}
    for spec in chosen["models"]:
        name=spec["name"]
        model=terrain.VisionPredictor(weights(spec,"cnn")).net
        head=model.layers[-1]
        opt=spec["selected"]
        report={}
        for key,(shape,idx,y,x) in batch.items():
            vectors=select_features(x,name)
            if key=="jpl":
                # Verify shared encoding against the saved end-to-end network.
                np.testing.assert_allclose(head(vectors[0,:len(probe)],training=False).numpy(),
                                           terrain.classify(model,probe),atol=2e-5)
            scores=np.mean([head(v,training=False).numpy() for v in vectors],axis=0)
            labels,conf=decision(scores.reshape(*shape,3),opt)
            if idx is not None:
                labels=labels.reshape(shape)[idx]
                rows[name]=np.array(cal.CLASSES)[labels]
                rows[name+"_conf"]=conf.reshape(shape)[idx]
            report[key]=terrain.scores(y,labels)
        details[name]=report
        j=report["jpl"]
        sand=j["per_class"]["SAND"]
        results.append(dict(name=name,parameters=spec["parameters"],trainable=spec["trainable"],
                            epoch=opt["epoch"],val_score=opt["score"],val_f1=opt["jpl_f1"],
                            accuracy=j["accuracy"],macro_f1=j["macro_f1"],recall=sand["recall"],
                            precision=sand["precision"],field=report["field"]["accuracy"],
                            lab=report["lab"]["accuracy"],
                            median_ms=milliseconds(lambda:model(probe[:50],training=False).numpy())))
    save("confusion.json",details)
    results=pd.DataFrame(results)
    results.to_csv(OUT/"terrain_results.csv",index=False)
    rows.to_csv(OUT/"terrain_predictions.csv",index=False)
    print(results.to_string(index=False),flush=True)
    return rows


def verify_online(images,charge):
    replay=ArchitectureReplay()
    cnn,mlp=replay.model_names
    for i in np.linspace(0,len(images)-1,24,dtype=int):
        pred=replay.visual(int(replay.index[i]))
        assert pred.label==images[cnn].iloc[i]
        np.testing.assert_allclose(pred.confidence,images[cnn+"_conf"].iloc[i],atol=1e-5)
    np.testing.assert_allclose(replay.charges,charge.start)
    np.testing.assert_allclose([replay.projected(i) for i in range(len(charge))],charge[mlp],atol=1e-5)
    print("Interactive predictions verified",cnn,mlp,flush=True)


if __name__=="__main__":
    # Both choices must be frozen before opening either test set.
    for name in ("cnn","mlp"):
        if not (OUT/f"{name}_selection.json").is_file():
            raise RuntimeError(f"Run models.architecture_{name} first")
    charge=evaluate_charge()
    images=evaluate_vision()
    verify_online(images,charge)
