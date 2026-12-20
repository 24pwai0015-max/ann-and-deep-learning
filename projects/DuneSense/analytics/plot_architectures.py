"""Plot trained candidates and quantify paired differences on repeated benchmarks."""
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from analytics.compare_models import paired_f1
from config import ROOT, SEED

OUT=ROOT/"outputs"/"optimization"/"architectures"
INK="#153446"
MUTED="#516b7e"
GREEN="#00746c"
ORANGE="#b7521d"
BLUE="#275888"
GRAY="#8c9ca9"
COLORS=[GRAY,BLUE,ORANGE,GREEN]
CNN_NAMES=["Two blocks","Global average","Multiscale","Spatial"]
MLP_NAMES=["Shallow","Standard","Residual"]


def read(name):
    return json.loads((OUT/f"{name}.json").read_text())


def style(ax,axis="x"):
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0,pad=6)
    ax.grid(axis=axis,color="#dce4e9",linewidth=.75)
    ax.set_axisbelow(True)


def title(fig,headline,caption):
    fig.text(.037,.94,headline,fontsize=20,weight="bold")
    fig.text(.037,.892,caption,color=MUTED,fontsize=11)


def summary(cnn,battery):
    fig=plt.figure(figsize=(13.5,8))
    title(fig,"DuneSense   /   Model architecture comparison",
          "Four CNN designs and three MLP designs evaluated on the same terrain and robot battery records")
    ax=fig.add_axes([.165,.535,.76,.275])
    ax.set_title("Terrain accuracy by source (%)",loc="left",fontsize=13,pad=14,weight="bold")
    for i,(name,row) in enumerate(cnn.iterrows()):
        for j,col in enumerate(["accuracy","field","lab"]):
            value=100*row[col]
            ax.scatter(value,i,s=85,marker=["o","s","^"][j],color=[GREEN,BLUE,ORANGE][j],
                       zorder=3,label=["JPL yard","Hainan field","INSA lab"][j] if i==0 else None)
            ax.text(value+.61,i,f"{value:.1f}",va="center",fontsize=10)
    ax.set(xlim=(72,104),yticks=np.arange(4),yticklabels=CNN_NAMES,ylim=(3.55,-.55),
           xticks=[75,80,85,90,95,100])
    ax.legend(loc="lower right",bbox_to_anchor=(1,1.01),frameon=False,ncol=3,fontsize=10)
    style(ax)
    left=fig.add_axes([.165,.145,.36,.22])
    left.set_title("Battery error across three runs",loc="left",pad=14,weight="bold",fontsize=13)
    for i,(key,group) in enumerate(battery.groupby("name",sort=False)):
        y=group.mae.to_numpy()
        left.plot([y.min(),y.max()],[i,i],color=GRAY,linewidth=2)
        left.scatter(y,np.full(3,i),s=58,color=GREEN if i==2 else BLUE,zorder=3)
        left.text(.192,i,f"{y.mean():.3f}",va="center",weight="bold")
    left.set(yticks=range(3),yticklabels=MLP_NAMES,xlim=(.02,.219),ylim=(2.5,-.5),xticks=[.05,.10,.15],
             xlabel="Mean absolute error (percentage points)")
    left.text(.192,-.67,"Mean",fontsize=10,color=MUTED)
    style(left)
    fig.text(.615,.385,"Selected for the virtual survey",fontsize=13,weight="bold")
    v=cnn[cnn.name==read("cnn_selection")["winner"]].iloc[0]
    m=battery[(battery.name==read("mlp_selection")["winner"]) & battery.representative].iloc[0]
    title_cnn=CNN_NAMES[int(v.name)]
    fig.text(.615,.325,f"{title_cnn} CNN  +  {m['name'].title()} MLP",fontsize=16,color=GREEN,weight="bold")
    fig.text(.615,.255,f"The CNN recognized {v.field:.1%} of field patches.\nIt recognized {v.lab:.1%} of the 96 lab patches.",linespacing=1.45,fontsize=10.5)
    fig.text(.615,.16,f"The selected MLP averaged {m.mae:.3f} points of error.\nIts largest low-charge overestimate was {m.low_max_overestimate:.3f} points.",linespacing=1.45,fontsize=10.5)
    fig.text(.037,.035,"JPL used 100 photos, Hainan used 24 source images and INSA used four lab photos. Each battery run used the same 50 forecast times.",fontsize=10,color=MUTED)
    fig.savefig(OUT/"comparison.png",dpi=145)
    plt.close(fig)


def curves(cnn,mlp):
    fig,axes=plt.subplots(2,2,figsize=(13.5,8.5))
    fig.subplots_adjust(top=.79,bottom=.11,hspace=.52,wspace=.22,left=.08,right=.96)
    title(fig,"Training and validation over 45 epochs","Dots mark checkpoints selected from validation results. The MLP panels show the representative run for each architecture.")
    for i,records in enumerate([cnn["models"],[next(run for run in g["runs"] if run["seed"]==g["representative"]) for g in mlp["models"]]]):
        labels=[CNN_NAMES,MLP_NAMES][i]
        for j,r in enumerate(records):
            spec=("cnn_"+r["name"]) if i==0 else ("mlp_"+r["name"]+"_"+str(r["seed"]))
            hist=pd.DataFrame(read(spec)["history"])
            color=COLORS[j] if i==0 else [GRAY,BLUE,GREEN][j]
            for ax,key in zip(axes[i],["train_loss","jpl_f1" if i==0 else "mae"]):
                ax.plot(hist.epoch,hist[key],color=color,lw=1.6,label=labels[j])
                epoch=r["selected"]["epoch"]
                ax.scatter(epoch,hist[key].iloc[epoch-1],s=47,zorder=4,edgecolors="white",color=color)
        for j,ax in enumerate(axes[i]):
            ax.set_title([["CNN   /   Training cross-entropy","CNN   /   JPL validation macro F1"],
                          ["MLP   /   Training cross-entropy","MLP   /   Validation MAE (percentage points)"]][i][j],
                         loc="left",fontsize=12,weight="bold",pad=10)
            style(ax,"y")
            ax.set(xlabel="Epoch",xlim=(1,46),xticks=[1,10,20,30,40,45])
        axes[i,0].legend(frameon=False,fontsize=9,ncol=2)
    fig.savefig(OUT/"learning_curves.png",dpi=145)
    plt.close(fig)


def confusion():
    matrices=read("confusion")
    fig,axes=plt.subplots(1,4,figsize=(14,4.8))
    fig.subplots_adjust(top=.7,bottom=.21,left=.07,right=.98,wspace=.19)
    title(fig,"Where the terrain classifiers made mistakes","Rows are true JPL labels. Columns are predicted labels. Shading shows the fraction of each row.")
    for i,ax in enumerate(axes):
        mat=np.asarray(list(matrices.values())[i]["jpl"]["confusion"])
        rates=mat/mat.sum(1,keepdims=True)
        ax.imshow(rates,vmin=0,vmax=1,cmap="GnBu")
        ax.set(xticks=range(3),yticks=range(3),xticklabels=["Sand","Soil","Rocky"],
               yticklabels=["Sand","Soil","Rocky"] if i==0 else [])
        ax.set_title(CNN_NAMES[i],weight="bold",fontsize=12,pad=9)
        for a,b in np.ndindex(mat.shape):
            ax.text(b,a,f"{mat[a,b]:,}\n{rates[a,b]:.1%}",va="center",ha="center",fontsize=10,
                    color="white" if rates[a,b]>.64 else INK)
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0,pad=6)
    fig.savefig(OUT/"confusion.png",dpi=145)
    plt.close(fig)


def main():
    plt.rcParams.update({"text.color":INK,"axes.labelcolor":INK,"xtick.color":INK,"ytick.color":INK,"font.size":11})
    cnn=read("cnn_selection")
    mlp=read("mlp_selection")
    rows=pd.read_csv(OUT/"terrain_predictions.csv")
    previous=pd.read_csv(OUT.parent/"virtual"/"vision.csv")
    ids=["frame","x","y","label"]
    pd.testing.assert_frame_equal(rows[ids],previous[ids])
    pairs=rows[["frame","label"]].copy()
    pairs["original"]=previous.predicted
    pairs["candidate"]=rows[cnn["winner"]]
    result=paired_f1(pairs)
    (OUT/"paired_f1.json").write_text(json.dumps(result,indent=2))
    print(result)
    summary(pd.read_csv(OUT/"terrain_results.csv"),pd.read_csv(OUT/"battery_results.csv"))
    curves(cnn,mlp)
    confusion()


if __name__=="__main__":
    main()
