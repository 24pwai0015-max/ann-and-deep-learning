"""Replay all CNN and MLP pairs on the same fifty virtual scenarios."""
from itertools import product
import numpy as np
import pandas as pd

from config import SEED
from controller.evaluate import compare
from controller.replay import ReplayLayout
from controller.architecture import selections
from models.architecture_cnn import OUT, NAMES as CNNS
from models.architecture_mlp import NAMES as MLPS
from models.terrain import VisionPrediction


class FrozenPair(ReplayLayout):
    reserve_margin_pp=.25

    def __init__(self,images,battery,cnn,mlp):
        self.labels=images[cnn].to_numpy()
        self.conf=images[cnn+"_conf"].to_numpy()
        self.charges=battery.start.to_numpy()
        self.forecasts=battery[mlp].to_numpy()
        self.index=np.arange(len(self.labels))
        self.layout(SEED)

    def visual(self,i):
        return VisionPrediction(self.labels[i],float(self.conf[i]),0.)

    def projected(self,i):
        return float(self.forecasts[i])


def main():
    image,charge=selections()
    best=(image["name"],charge["name"])
    images=pd.read_csv(OUT/"terrain_predictions.csv",
                       usecols=[k for n in CNNS for k in [n,n+"_conf"]])
    battery=pd.read_csv(OUT/"battery_predictions.csv",usecols=["start",*MLPS])
    runs=[]
    summaries=[]
    for cnn,mlp in product(CNNS,MLPS):
        selected=(cnn,mlp)==best
        policies=("sensors","cnn","mlp","ai") if selected else ("ai",)
        log,stats=compare(FrozenPair(images,battery,cnn,mlp),policies)
        normal=log[log.case=="normal"].groupby("policy")
        stats["normal_seconds"]=stats.policy.map(normal.duration_s.mean())
        stats["normal_wh"]=stats.policy.map(normal.energy_wh.mean())
        for df in [log,stats]:
            df["cnn"]=np.where(df.policy.isin(["ai","cnn"]),cnn,"off")
            df["mlp"]=np.where(df.policy.isin(["ai","mlp"]),mlp,"off")
            df["selected_pair"]=selected & df.policy.eq("ai")
        runs.append(log)
        summaries.append(stats)
        print(cnn,mlp,"complete",flush=True)
    log=pd.concat(runs,ignore_index=True)
    for key in ("initial_charge","x0","y0","heading0","event_tick","case"):
        if not log.groupby("seed")[key].nunique().eq(1).all():
            raise ValueError("Scenarios do not match")
    total=pd.concat(summaries,ignore_index=True)
    log.to_csv(OUT/"episodes.csv",index=False)
    total.to_csv(OUT/"survey.csv",index=False)
    print(total[["cnn","mlp","complete","collision","mean_peak_current_a","normal_seconds"]].to_string(index=False))


if __name__=="__main__":
    main()
