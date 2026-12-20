"""Evaluate fixed settings on previously used benchmarks and the matched 2D survey."""
import json
import numpy as np
import pandas as pd

from analytics.compare_models import paired_f1
from config import PROCESSED
from controller.ablation import POLICIES
from controller.calibrated import CalibratedReplay
from controller.evaluate import compare
from models import calibrate as cal, optimize_battery as packs, terrain


def vision_check(replay):
    rows = pd.read_csv(PROCESSED/"terrain.csv").iloc[replay.index][["frame", "label"]].reset_index(drop=True)
    truth = pd.Categorical(rows.label, cal.CLASSES).codes
    assert (truth >= 0).all()
    x = replay.images[replay.index]
    opt = replay.options
    raw = terrain.classify(replay.vision, x)
    avg = (raw + terrain.classify(replay.vision, x[:, :, ::-1, :])) / 2 if opt["mirror"] else raw
    labels, confidence = cal.choose(avg, opt["weight"], opt["rocks_only"])
    rows["unadjusted"] = np.array(cal.CLASSES)[raw.argmax(1)]
    rows["adjusted"] = np.array(cal.CLASSES)[labels]
    rows["confidence"] = confidence
    for j in np.linspace(0, len(rows)-1, 20, dtype=int):
        online = replay.visual(int(replay.index[j]))
        assert online.label == rows.adjusted.iloc[j]
        np.testing.assert_allclose(online.confidence, confidence[j], atol=1e-5)
    rows.to_csv(cal.DEST/"terrain.csv", index=False)
    bootstrap = paired_f1(rows.rename(columns={"unadjusted":"original", "adjusted":"candidate"}))
    return dict(unadjusted=terrain.scores(truth, raw.argmax(1)),
                adjusted=terrain.scores(truth, labels), paired_adjusted_vs_unadjusted=bootstrap)


def charge_check(replay, run, stride):
    x, levels, future = packs.samples(run, stride)
    current, actual = levels.mean(1), future.mean(1)
    drops = packs.predicted_drops(replay.mlp, x)
    raw = cal.charge_prediction(levels, drops, 1.)
    adjusted = cal.charge_prediction(levels, drops, replay.factor)
    margin = replay.reserve_margin_pp
    if stride == packs.H:
        np.testing.assert_allclose(current, replay.charges)
        for j in range(len(current)):
            np.testing.assert_allclose(replay.projected(j), adjusted[j], atol=1e-5)
    rows = pd.DataFrame(dict(seconds=(packs.H + np.arange(len(x))*stride)/10, current=current,
                             actual=actual, unadjusted=raw, adjusted=adjusted,
                             alert=(current <= 20) | (adjusted <= 20+margin)))
    rows.to_csv(cal.DEST/f"charge_{stride//10}s.csv", index=False)
    return dict(unadjusted=packs.scores(actual, raw, current),
                adjusted=packs.scores(actual, adjusted, current),
                raw_alerts=cal.warnings(current, actual, raw, 0.),
                adjusted_alerts=cal.warnings(current, actual, adjusted, margin),
                median_drop_alerts=cal.warnings(current, actual, current-2., 0.))


def main():
    replay = CalibratedReplay()
    report = dict(settings_sha256=cal.digest(cal.DEST/"settings.json"), terrain=vision_check(replay))
    print("JPL", report["terrain"], flush=True)
    run = packs.battery_table("b")[1]
    for stride in [packs.H, packs.battery.STRIDE]:
        key = f"battery_{stride//10}s"
        report[key] = charge_check(replay, run, stride)
        print(key, report[key], flush=True)
    log, summary = compare(replay, POLICIES)
    normal = log.loc[log.case == "normal"].groupby("policy")
    summary["normal_seconds"] = summary.policy.map(normal.duration_s.mean())
    summary["normal_wh"] = summary.policy.map(normal.energy_wh.mean())
    log.to_csv(cal.DEST/"episodes.csv", index=False)
    summary.to_csv(cal.DEST/"controllers.csv", index=False)
    print(summary.to_string(index=False))
    (cal.DEST/"report.json").write_text(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
