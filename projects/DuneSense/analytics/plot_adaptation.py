"""Plot performance on matched data from the two adaptation studies."""
import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from config import ROOT

OUT = ROOT/"outputs"/"optimization"/"adaptation"


def main():
    cnn = json.loads((OUT/"terrain.json").read_text())
    mlp = json.loads((OUT/"battery.json").read_text())
    pairs = pd.read_csv(OUT/"trips.csv")
    delta = ((pairs.adapted-pairs.actual).abs()-(pairs.trend-pairs.actual).abs()).groupby(pairs.trip).mean()
    means = np.random.default_rng(42).choice(delta.to_numpy(),(5000,len(delta))).mean(1)
    print("Per-trip MAE difference vs trend",delta.mean(),np.quantile(means,[.025,.975]))
    navy,teal,gray = "#163448","#00776d","#74889b"
    plt.rcParams.update({"font.size":11,"text.color":navy,"axes.labelcolor":navy,
                         "xtick.color":navy,"ytick.color":navy})
    fig = plt.figure(figsize=(13,6.4))
    fig.text(.032,.91,"DuneSense   /   Training with additional real data",fontsize=20,weight="bold")
    fig.text(.032,.843,"Terrain classification and battery forecasting were evaluated separately.")
    fig.text(.032,.74,"CNN    ·    Accuracy by image source",fontsize=14,weight="bold")
    fig.text(.52,.74,"MLP    ·    Five-minute forecast error",fontsize=14,weight="bold")
    left = fig.add_axes([.14,.315,.344,.37])
    right = fig.add_axes([.682,.315,.284,.37])
    for key,offset,color,label in [("baseline",-.175,gray,"Previous CNN"),("adapted",.175,teal,"Adapted CNN")]:
        v = [100*cnn[key][k]["accuracy"] for k in ["field","lab","jpl"]]
        bars = left.barh(np.arange(3)+offset,v,height=.31,color=color,label=label)
        left.bar_label(bars,fmt="%.1f%%",padding=4,fontsize=10)
    left.set(yticks=range(3),yticklabels=["Hainan field","INSA lab","JPL yard"],xticks=range(0,101,25),xlim=(0,124))
    left.legend(loc="upper center",bbox_to_anchor=(.41,-.1),frameon=False,ncol=2)
    key = ["mlp_amps","mlp_capacity_scaled","trend","adapted"]
    errors = [mlp["metrics"][k]["mae"] for k in key]
    bars = right.barh(range(4),errors,height=.57,color=[gray,gray,gray,teal])
    right.bar_label(bars,fmt="%.3f",padding=5,fontsize=10)
    right.set(yticks=range(4),yticklabels=["Robot MLP","Scaled current","Recent trend","Vehicle MLP"],xlim=(0,2.91),
              xlabel="Mean absolute error (percentage points)")
    for pane in [left,right]:
        pane.invert_yaxis()
        pane.spines[:].set_visible(False)
        pane.tick_params(length=0,pad=6)
        pane.set_axisbelow(True)
        pane.grid(axis="x",alpha=.2)
    fig.text(.032,.106,"Hainan includes 864 patches from 96 source crops.",fontsize=10.5)
    fig.text(.032,.06,"The lab result covers just four photos of two materials.",fontsize=10.5)
    fig.text(.52,.106,"Each of 64 trips was held out once across five folds.",fontsize=10.5)
    fig.text(.52,.06,"The vehicle MLP missed one of two reserve crossings.",fontsize=10.5)
    fig.savefig(OUT/"results.png",dpi=132)
    plt.close(fig)


if __name__=="__main__":
    main()
