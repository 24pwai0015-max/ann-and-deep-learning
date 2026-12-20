"""Compare frozen DuneSense candidates with the originals on the existing benchmarks."""
import json

import numpy as np
import pandas as pd

from analytics.health_audit import battery_table
from config import MODELS, PROCESSED, SEED
from datasets_real import CLASSES, PILOT_TEST_FRAMES
from models import battery, terrain, optimize_battery as packs
from models.optimize_terrain import OUT, digest


def terrain_comparison(out):
    data, frames = terrain.read_patches("terrain")
    x, y = data["test"]
    rows = pd.read_csv(PROCESSED / "terrain.csv")
    rows = rows.loc[rows.split == "test", ["frame", "x", "y", "label"]].reset_index(drop=True)
    outside_pilot = ~rows.frame.isin(PILOT_TEST_FRAMES).to_numpy()
    truth = np.array(CLASSES)
    np.testing.assert_array_equal(truth[y], rows.label.to_numpy())
    report = {"photos": len(frames["test"]), "patches": len(y), "classes": list(CLASSES)}
    for key, file in [("original", MODELS/"terrain.keras"), ("candidate", out/"terrain_candidate.keras")]:
        model = terrain.VisionPredictor(file).net
        probs = terrain.classify(model, x)
        np.testing.assert_allclose(probs.sum(1), 1, atol=1e-5)
        labels = probs.argmax(1)
        rows[key] = truth[labels]
        rows[key+"_confidence"] = probs.max(1)
        report[key] = terrain.scores(y, labels)
        report[key]["outside_pilot"] = terrain.scores(y[outside_pilot], labels[outside_pilot])
        report[key]["sha256"] = digest(file)
    rows.to_csv(out/"terrain_predictions.csv", index=False)
    # Resample complete photos because patches within one frame are dependent.
    report["paired_macro_f1"] = paired_f1(rows)
    return report


def paired_f1(rows, repeats=2000):
    mats = []
    for key in ["original", "candidate"]:
        table = np.zeros((rows.frame.nunique(), 3, 3), dtype=int)
        ids = pd.factorize(rows.frame)[0]
        np.add.at(table, (ids, pd.Categorical(rows.label, CLASSES).codes,
                          pd.Categorical(rows[key], CLASSES).codes), 1)
        mats.append(table)
    n = len(mats[0])
    counts = np.random.default_rng(SEED).multinomial(n, np.full(n, 1/n), size=repeats)
    def aggregated_f1(c):
        totals = (counts @ c.reshape(n, -1)).reshape(repeats, 3, 3)
        denom = totals.sum(1) + totals.sum(2)
        return (2*np.diagonal(totals, axis1=1, axis2=2) / np.maximum(denom, 1)).mean(1)
    delta = aggregated_f1(mats[1]) - aggregated_f1(mats[0])
    return {"resampled_unit": "photo", "repeats": repeats, "seed": SEED,
            "candidate_minus_original_95pct": np.quantile(delta, [.025, .975]).tolist()}


def battery_comparison(out):
    run = battery_table("b")[1]
    table = battery.windows(run, battery.HORIZON)
    original = battery.keras.models.load_model(MODELS/"battery.keras", compile=False)
    net = battery.keras.models.load_model(out/"battery_candidate.keras", compile=False)
    typical = json.loads((out/"battery_validation.json").read_text())["median_train_drop"]
    rows, _ = battery.evaluate(original, table, typical)
    rows.rename(columns={"mlp": "original"}, inplace=True)
    x, current, targets = packs.samples(run, packs.H)
    np.testing.assert_allclose(current.mean(1), rows.charge_pct)
    np.testing.assert_allclose(targets.mean(1), rows.actual_pct)
    rows["candidate"] = packs.forecasts(net, x, current)
    for i, value in enumerate(rows.candidate, 1):
        np.testing.assert_allclose(packs.forecast(net, run.iloc[:i*packs.H+1]), value, atol=1e-5)
    rows.to_csv(out/"battery_predictions.csv", index=False)
    report = {k: packs.scores(rows.actual_pct.to_numpy(), rows[k].to_numpy(), rows.charge_pct.to_numpy())
              for k in ["persistence", "trend", "median_drop", "original", "candidate"]}
    report["artifacts"] = {"candidate": digest(out/"battery_candidate.keras"),
                           "original": digest(MODELS/"battery.keras")}
    report["threshold_crossings"] = int(((rows.charge_pct > 20) & (rows.actual_pct <= 20)).sum())
    return report


def main():
    for name in ["terrain", "battery"]:
        if not (OUT/f"{name}_validation.json").exists():
            raise RuntimeError(f"Run python -m models.optimize_{name} first")
    report = {"scope": "Previously evaluated JPL test photos and RoboBATT routine B. "
                       "Independent of this tuning run, not a new field trial.",
              "terrain": terrain_comparison(OUT), "battery": battery_comparison(OUT)}
    (OUT/"comparison.json").write_text(json.dumps(report, indent=2, allow_nan=False))
    for key in ["original", "candidate"]:
        m = report["terrain"][key]
        print(key, "accuracy", m["accuracy"], "macro F1", m["macro_f1"])
        print(key, "battery", report["battery"][key])
    print("median", report["battery"]["median_drop"])
    print("Photo bootstrap", report["terrain"]["paired_macro_f1"])


if __name__ == "__main__":
    main()
