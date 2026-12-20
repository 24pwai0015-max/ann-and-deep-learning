"""Draw the sand trade-off and all seven low-charge forecasts from the saved study."""
import json
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from config import ROOT

OUT = ROOT/"outputs"/"optimization"/"calibration"


def main():
    report = json.loads((OUT/"report.json").read_text())
    rows = pd.read_csv(OUT/"charge_300s.csv")
    low = rows.loc[rows.current <= 20]
    ink, old, new = "#163548", "#677f97", "#00766c"
    plt.rcParams.update({"font.size": 11, "text.color": ink, "axes.labelcolor": ink,
                         "xtick.color": ink, "ytick.color": ink})
    fig, (left, right) = plt.subplots(1, 2, figsize=(12, 5.55))
    fig.subplots_adjust(left=.115, right=.97, top=.69, bottom=.24, wspace=.32)
    fig.text(.034, .91, "DuneSense   /   Sand recognition and low-charge forecasts",
             fontsize=19, weight="bold")
    fig.text(.034, .84, "JPL Mars Yard   •   100 photos                         RoboBATT   •   Routine B   •   Five-minute forecasts")
    left.set_title("Terrain scores", fontsize=13, loc="left", weight="bold", pad=14)
    right.set_title("Forecast error at 20% charge or less", fontsize=13, loc="left", weight="bold", pad=14)
    right.axhline(0, color=ink, lw=.9)
    for key, name, color, offset in [("unadjusted", "Previous candidate", old, -.18),
                                     ("adjusted", "Calibrated", new, .18)]:
        terrain = report["terrain"][key]
        sand = terrain["per_class"]["SAND"]
        values = np.array([sand["recall"], sand["precision"], terrain["accuracy"]])*100
        bars = left.barh(np.arange(3)+offset, values, height=.32, color=color, label=name)
        left.bar_label(bars, fmt="%.1f%%", padding=4, fontsize=10)
        right.bar(np.arange(len(low))+offset, low[key]-low.actual, width=.34, color=color)
    left.set(yticks=range(3), yticklabels=["Sand recall", "Sand precision", "Accuracy"],
             xlim=(0, 110), xticks=range(0, 101, 25))
    left.invert_yaxis()
    right.set(xticks=np.arange(len(low)), xticklabels=[f"{v:g}" for v in low.current],
              xlabel="Starting charge (%)", ylabel="Forecast minus actual (pp)", ylim=(-1.35, 1.82))
    for axis, direction in [(left, "x"), (right, "y")]:
        axis.spines[:].set_visible(False)
        axis.set_axisbelow(True)
        axis.grid(axis=direction, alpha=.2)
        axis.tick_params(length=0, pad=6)
    fig.legend(*left.get_legend_handles_labels(), loc="lower left", bbox_to_anchor=(.025,.035),
               frameon=False, ncol=2)
    fig.text(.54, .068, "Seven forecasts from a single discharge.   pp = percentage points.", fontsize=10)
    fig.savefig(OUT/"comparison.png", dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    main()
