"""Generate the semester study comparison figure from local measurements."""
import json
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import numpy as np

from config import ROOT


def main():
    folder = ROOT / "outputs" / "optimization"
    data = json.loads((folder / "comparison.json").read_text())
    terrain, battery = data["terrain"], data["battery"]
    log = pd.read_csv(folder / "controllers.csv").set_index("policy").loc[
        ["sensors", "cnn", "mlp", "ai"]]
    dark, muted, green, ochre = "#103145", "#59768b", "#007a70", "#ad550f"
    plt.rcParams.update({"text.color": dark, "axes.labelcolor": dark,
                         "xtick.color": dark, "ytick.color": dark,
                         "font.family": "DejaVu Sans", "font.size": 10})
    fig, axes = plt.subplots(2, 2, figsize=(13, 8))
    fig.subplots_adjust(left=.135, right=.96, top=.806, bottom=.148, hspace=.80, wspace=.5)
    fig.text(.038, .929, "DuneSense   /   Model and controller evaluation", weight="bold", size=21)
    fig.text(.038, .878, "JPL Mars Yard: 100 photos, 8,914 patches     •     RoboBATT: 50 five-minute forecasts on routine B"
             "     •     200 simulated survey runs", color=muted, size=11)

    def bars(ax, title, labels, values, colors, fmt, unit):
        y = np.arange(len(labels))
        drawn = ax.barh(y, values, color=colors, height=.54)
        ax.bar_label(drawn, fmt=fmt, padding=6, color=dark, weight="bold")
        ax.set_yticks(y, labels)
        ax.invert_yaxis()
        ax.set_title(title, loc="left", fontsize=13, weight="bold", color=dark, pad=12)
        ax.set_xlabel(unit, color=muted)
        ax.set_xlim(0, max(values)*1.24)
        ax.set_axisbelow(True)
        ax.grid(axis="x", color="#dee7e9")
        ax.tick_params(length=0, pad=6)
        for spine in ax.spines.values():
            spine.set_visible(False)

    bars(axes[0,0], "Terrain classification", ["Original CNN", "Tuned CNN"],
         [terrain[k]["macro_f1"] for k in ["original", "candidate"]],
         [muted, green], "%.3f", "Macro F1   /   higher is better")
    bars(axes[0,1], "Battery forecast error", ["Original MLP", "Median rule", "Per-pack MLP"],
         [battery[k]["mae"] for k in ["original", "median_drop", "candidate"]],
         [muted, ochre, green], "%.3f", "Mean absolute error in percentage points   /   lower is better")
    labels = ["Sensors", "Sensors + CNN", "Sensors + MLP", "Both models"]
    colors = [muted, muted, muted, green]
    bars(axes[1,0], "Mean peak current across all scenarios", labels, log.mean_peak_current_a,
         colors, "%.2f", "Amperes")
    bars(axes[1,1], "Mean time for normal trips", labels, log.normal_seconds,
         colors, "%.2f", "Seconds")
    fig.text(.038,.054, "Each controller completed 10 routes, returned early 20 times and stopped protectively 20 times.",
             weight="bold",fontsize=11)
    fig.text(.038,.022, "The benchmarks were used previously. The simulator replays recorded inputs. Physical performance remains untested.",
             color=muted, fontsize=10)
    fig.savefig(folder / "results.png", dpi=140)
    plt.close(fig)

    fig, (left, right) = plt.subplots(1, 2, figsize=(12, 4.2), layout="constrained")
    for ax, key, field, title, unit in [
            (left, "terrain", "val_macro_f1", "CNN validation", "Macro F1"),
            (right, "battery", "val_mae", "MLP validation", "MAE in percentage points")]:
        report = json.loads((folder / f"{key}_validation.json").read_text())
        curve = pd.DataFrame(report["history"]).set_index("epoch")
        best = report["best_epoch"]
        ax.plot(curve.index, curve[field], color=green, marker=".", linewidth=2)
        ax.scatter([best], [curve.loc[best, field]], color=ochre, s=65, zorder=3,
                   label=f"Selected epoch {best}")
        ax.set(xlabel="Epoch", ylabel=unit)
        ax.set_title(title, color=dark, weight="bold")
        ax.spines[["top", "right"]].set_visible(False)
        ax.legend(frameon=False)
    fig.savefig(folder/"validation.png", dpi=140)
    plt.close(fig)


if __name__ == "__main__":
    main()
