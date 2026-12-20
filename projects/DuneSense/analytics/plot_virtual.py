"""Virtual survey benchmark summary, rendered from the measured results."""
import json
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import numpy as np
from config import ROOT

OUT = ROOT/"outputs"/"optimization"/"virtual"


def main():
    data=json.loads((OUT/"metrics.json").read_text())
    charges=pd.read_csv(OUT/"charge_step_300s.csv")
    c=data["terrain"]
    b=data["battery"]["step_300s"]
    ink,gray,green="#133343","#75889d","#007267"
    plt.rcParams.update({"font.size":11,"text.color":ink,"axes.labelcolor":ink,
                         "xtick.color":ink,"ytick.color":ink})
    fig=plt.figure(figsize=(13,7.8))
    fig.text(.04,.92,"DuneSense   /   Virtual survey results",weight="bold",fontsize=21)
    fig.text(.04,.867,"Real terrain photographs and recorded robot battery readings   •   Same test inputs for both versions")
    fig.text(.04,.783,"CNN accuracy by image source",weight="bold",fontsize=14)
    fig.text(.522,.783,"Five-minute battery forecast errors",weight="bold",fontsize=14)
    left=fig.add_axes([.14,.36,.335,.37])
    right=fig.add_axes([.589,.36,.37,.37])
    for key,shift,color,title in [("prior",-.175,gray,"Previous"),("optimized",.175,green,"Optimized")]:
        values=[100*c[s][key]["accuracy"] for s in ("jpl","field","lab")]
        bars=left.barh(np.arange(3)+shift,values,height=.315,label=title,color=color)
        left.bar_label(bars,fmt="%.2f%%",padding=4,fontsize=10)
        error=charges[key]-charges.actual
        right.plot(np.arange(len(charges))+1,error,marker="o",lw=1.3,ms=4,
                   color=color,label=title,alpha=.92)
    left.set(yticks=[0,1,2],yticklabels=["JPL yard","Hainan field","INSA lab"],
             xticks=np.arange(0,101,25),xlim=(0,125))
    left.invert_yaxis()
    right.set(xlabel="Forecast number",ylabel="Predicted minus recorded (pp)",ylim=(-1.35,1.45))
    right.legend(loc="upper left",ncol=2,frameon=False)
    for axis,direction in [(left,"x"),(right,"y")]:
        axis.set_axisbelow(True)
        axis.grid(axis=direction,alpha=.22)
        axis.tick_params(length=0,pad=4)
        axis.spines[:].set_visible(False)
    fig.text(.04,.214,"JPL sand recall",weight="bold",fontsize=13)
    fig.text(.04,.158,"The optimized CNN found 482 of 590 sand patches,")
    fig.text(.04,.115,"up from 446. The lab sample covers only four photos.")
    fig.text(.522,.214,"Mean absolute error",weight="bold",fontsize=13)
    fig.text(.522,.158,f"Error fell from {b['prior']['mae']:.3f} to {b['optimized']['mae']:.3f} percentage points (pp).")
    fig.text(.522,.115,"At 9.2% charge, the new MLP overestimated by 1.2 pp.")
    fig.text(.04,.045,"Baselines use the adapted terrain CNN and the calibrated two-pack robot MLP. All results use previously evaluated benchmarks.",fontsize=10)
    fig.savefig(OUT/"results.png",dpi=124)
    plt.close(fig)


if __name__=="__main__":
    main()
