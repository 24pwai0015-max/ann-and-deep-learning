"""Fit decision and forecast adjustments using JPL validation and RoboBATT A only."""
import json

import numpy as np

from config import MODELS
from datasets_real import CLASSES
from models import terrain, optimize_battery as packs
from models.optimize_terrain import OUT, digest

DEST = OUT / "calibration"
VISION = OUT / "terrain_candidate.keras"
CHARGE = OUT / "battery_candidate.keras"
SAND = CLASSES.index("SAND")
ROCKY = CLASSES.index("ROCKY")


def vision_scores(net, images, mirror):
    probs = terrain.classify(net, images)
    if mirror:
        probs = (probs + terrain.classify(net, images[:, :, ::-1, :])) / 2
    return probs


def choose(probs, weight, rocks_only=False):
    """Weight sand for the decision only. Report unweighted support for the chosen label."""
    if not 1 <= weight <= 5 or not np.isfinite(probs).all():
        raise ValueError("Invalid scores or sand weight")
    weighted = probs.copy()
    if rocks_only:
        weighted[probs.argmax(1) == ROCKY, SAND] *= weight
    else:
        weighted[:, SAND] *= weight
    labels = weighted.argmax(axis=1)
    return labels, probs[np.arange(len(labels)), labels]


def calibrate_vision():
    (vx, vy) = terrain.read_patches("terrain")[0]["val"]
    original = terrain.VisionPredictor(MODELS/"terrain.keras").net
    baseline = terrain.scores(vy, terrain.classify(original, vx).argmax(1))
    net = terrain.VisionPredictor(VISION).net
    raw = vision_scores(net, vx, False)
    first = terrain.scores(vy, raw.argmax(1))
    floor = baseline["per_class"]["SAND"]["recall"]
    grid = []
    for mirror in (False, True):
        probs = (raw + terrain.classify(net, vx[:, :, ::-1, :])) / 2 if mirror else raw
        for rocks_only in (False, True):
            for weight in (1., 1.25, 1.5, 1.75, 2., 2.5, 3., 3.5, 4., 5.):
                labels, _ = choose(probs, weight, rocks_only)
                s = terrain.scores(vy, labels)
                sand = s["per_class"]["SAND"]
                grid.append(dict(mirror=mirror, weight=weight, rocks_only=rocks_only,
                                 recall=sand["recall"], precision=sand["precision"],
                                 f1=s["macro_f1"], accuracy=s["accuracy"]))
    eligible = [r for r in grid if r["recall"] >= floor and r["f1"] >= baseline["macro_f1"]
                and r["accuracy"] >= baseline["accuracy"]]
    if not eligible:
        raise RuntimeError("No setting met original validation recall, accuracy and macro F1")
    best = max(eligible, key=lambda r: (r["f1"], r["precision"], -r["weight"]))
    return dict(selected=best, original=baseline, unadjusted=first, grid=grid,
                selection="Maximize macro F1 subject to original sand recall, accuracy and macro F1")


def charge_prediction(levels, drops, factor):
    """Scale only the positive loss inside the last ten points of each pack."""
    if not 1 <= factor <= 2.5 or levels.shape != drops.shape or levels.ndim != 2 or levels.shape[1] != 2:
        raise ValueError("Invalid correction or pack dimensions")
    if not np.isfinite(drops).all() or not ((0 <= levels) & (levels <= 100)).all():
        raise ValueError("Invalid battery data")
    below = np.maximum(drops - np.maximum(levels - 10., 0.), 0.)
    return np.clip(levels - drops - (factor-1)*below, 0., 100.).mean(axis=1)


def warnings(current, actual, predicted, margin):
    """Count actionable warnings only while measured charge is above reserve."""
    active = current > 20.
    crossing = active & (actual <= 20.)
    alert = predicted <= 20. + margin
    return dict(margin_pp=margin, crossing_windows=int(crossing.sum()),
                missed=int((crossing & ~alert).sum()),
                early=int((active & alert & ~crossing).sum()))


def calibrate_battery():
    run = packs.battery_table("a")[1]
    val = run.iloc[int(.8*len(run)):]
    x, levels, future = packs.samples(val, packs.battery.STRIDE)
    current, actual = levels.mean(1), future.mean(1)
    drops = packs.predicted_drops(packs.keras.models.load_model(CHARGE, compile=False), x)
    grid = []
    for factor in (1., 1.25, 1.5, 1.75, 2., 2.25, 2.5):
        predicted = charge_prediction(levels, drops, factor)
        grid.append(dict(factor=factor, **packs.scores(actual, predicted, current)))
    best = min(grid, key=lambda r: (r["low_mae"], r["low_max_overestimate"], r["factor"]))
    pred = charge_prediction(levels, drops, best["factor"])
    margins = [warnings(current, actual, pred, m) for m in (0., .1, .25, .5, .75, 1.)]
    if not margins[0]["crossing_windows"]:
        raise RuntimeError("No reserve crossing in validation")
    guard = min(margins, key=lambda r: (r["missed"], r["early"], r["margin_pp"]))
    return dict(selected=best, reserve=guard, factors=grid, margins=margins,
                selection="Minimize low-charge MAE, then missed alerts, early alerts and margin in order")


def main():
    DEST.mkdir(parents=True, exist_ok=True)
    vision = calibrate_vision()
    print("Validation JPL", vision["selected"], flush=True)
    battery = calibrate_battery()
    print("Validation A", battery["selected"], battery["reserve"])
    settings = dict(vision=vision, battery=battery, cnn_sha256=digest(VISION), mlp_sha256=digest(CHARGE))
    (DEST/"settings.json").write_text(json.dumps(settings, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
