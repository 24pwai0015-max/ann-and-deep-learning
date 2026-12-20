"""Review full photographs, scoring boxes and the fixed model's predictions."""
import json
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from PIL import Image

from config import ROOT, RAW

OUT = ROOT/"outputs"/"optimization"/"context"


def main():
    lab = json.loads((OUT/"insa.json").read_text())
    bmw = json.loads((OUT/"vehicle.json").read_text())
    jpl = json.loads((OUT/"test.json").read_text())
    ink,green,gray = "#142e40","#006e65","#70869a"
    plt.rcParams.update({"text.color":ink,"axes.labelcolor":ink,"xtick.color":ink,
                         "ytick.color":ink,"font.size":11})
    fig = plt.figure(figsize=(13,8.2))
    fig.text(.035,.935,"DuneSense   /   Testing the models on different hardware and terrain",
             weight="bold",fontsize=18)
    fig.text(.035,.866,"Terrain CNN   •   JPL photos",weight="bold",fontsize=13)
    ax = fig.add_axes([.155,.583,.302,.25])
    for i,(key,name,color) in enumerate([("previous","Previous",gray),("context","With neighbors",green)]):
        score = jpl[key]
        sand = score["per_class"]["SAND"]
        labels = ["Sand precision","Sand recall","Overall accuracy"]
        vals = [sand["precision"],sand["recall"],score["accuracy"]]
        bars = ax.barh([k+.36*i for k in range(3)],[100*v for v in vals],height=.32,label=name,color=color)
        ax.bar_label(bars,fmt="%.1f%%",padding=4,fontsize=10)
    ax.set(yticks=[.18,1.18,2.18],yticklabels=labels,xlim=(0,110),xticks=[0,25,50,75,100])
    ax.legend(loc="upper center",bbox_to_anchor=(.38,-.12),frameon=False,ncol=2)
    fig.text(.525,.866,"Single-pack forecasts   •   BMW i3 trips",weight="bold",fontsize=13)
    right = fig.add_axes([.68,.583,.285,.25])
    methods = ["trend","median_drop","mlp_capacity_scaled","mlp_amps"]
    errors = [bmw["metrics"][k]["mae"] for k in methods]
    bars = right.barh(range(4),errors,color=[gray,gray,green,green],height=.61)
    right.bar_label(bars,fmt="%.2f",padding=4)
    right.set(yticks=range(4),yticklabels=["Recent trend","Median drop","MLP, scaled current","MLP, raw current"],
              xlim=(0,2.85),xlabel="Mean absolute error (percentage points)")
    for pane in (ax,right):
        pane.invert_yaxis()
        pane.spines[:].set_visible(False)
        pane.tick_params(length=0,pad=5)
        pane.set_axisbelow(True)
        pane.grid(axis="x",alpha=.22)
    fig.text(.035,.417,"INSA Lyon   /   Independent photos",weight="bold",fontsize=13)
    fig.text(.035,.377,"Each box contains 24 patches from one photo. Counts show the predictions with neighboring patches.")
    for i,row in enumerate(lab["photos"]):
        left = .035+.24*i
        tile = fig.add_axes([left,.138,.209,.219])
        with Image.open(RAW/"insa"/row["name"]) as photo:
            w,h = photo.size
            tile.imshow(photo)
        tile.add_patch(Rectangle((w//2-192,h//2-128),384,256,fill=False,ec="#ffcc45",lw=2))
        tile.axis("off")
        title = "Hostun sand" if i < 2 else "Gravel"
        fig.text(left+.1045,.102,f"{title}   {i%2+1}",weight="bold",ha="center")
        pred = row["context"]
        fig.text(left+.1045,.064,f'{pred["SAND"]} sand  /  {pred["SOIL"]} soil  /  {pred["ROCKY"]} rocky',
                 ha="center",fontsize=10)
    fig.text(.035,.013,"Photos by I. Oluigbo, C. Pothier, K. Eybpoosh and S. Duffner, INSA Lyon   •   doi.org/10.5281/zenodo.13322242   •   Scoring boxes added",fontsize=8.5)
    fig.savefig(OUT/"transfer.png",dpi=140)
    plt.close(fig)


if __name__ == "__main__":
    main()
