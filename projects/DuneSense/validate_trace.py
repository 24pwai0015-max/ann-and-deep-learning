"""Evaluate a separate, compatible RoboBATT-format 10 Hz CSV without refitting."""
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
from models.architecture_mlp import bat, keras
from models.optimize_battery import samples, PACKS, H, battery_table
from models.calibrate import warnings

def validate(data):
    if len(data)<2*H+1:
        raise ValueError("At least 6001 readings required")
    ticks=data["bin_epoch_ns"]
    if not pd.api.types.is_integer_dtype(ticks) or not ticks.diff().iloc[1:].eq(100_000_000).all():
        raise ValueError("Consecutive 10 Hz timestamps required")
    for name in ("a","b"):
        prior=battery_table(name)[1].bin_epoch_ns
        if ticks.min()<=prior.max() and ticks.max()>=prior.min():
            raise ValueError("Timestamps overlap RoboBATT "+name)

def evaluate(data):
    data=data.copy()
    data["mean_soc_pct"]=data[[p+"soc" for p in PACKS]].mean(axis=1)
    x,levels,future=samples(data,H)
    folder=Path("outputs/optimization/architectures")
    a,b=[keras.models.load_model(folder/f"mlp_{name}.keras",compile=False)(bat.features(x),training=False).numpy().astype(float)
         for name in ("residual_44","standard_43")]
    def normalize(p):
        return p/p.sum(-1,keepdims=True)
    legacy=normalize((a+b)**2)
    sharp=normalize(b**5)
    weight=json.loads(Path("phase2d-results/blend.json").read_text())["weight"]
    truth=future.mean(1)
    current=levels.mean(1)
    result={}
    for name,p in [("legacy",legacy),("balanced",legacy+weight*(sharp-legacy))]:
        pred=(p.reshape(-1,2,4)*bat.ladder(levels)).sum(-1).mean(1)
        err=pred-truth
        result[name]=dict(n=len(err),mae=float(abs(err).mean()),rmse=float(np.sqrt(np.mean(err**2))),
                          alerts=warnings(current,truth,pred,.25))
    return result

if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("csv",type=Path)
    args=parser.parse_args()
    trace=pd.read_csv(args.csv)
    validate(trace)
    print(json.dumps(evaluate(trace),indent=2))
