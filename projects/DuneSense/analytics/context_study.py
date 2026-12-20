"""Select contextual smoothing on validation only. Compare on fixed test photos."""
import json

import numpy as np
import pandas as pd

from analytics.compare_models import paired_f1
from config import PROCESSED
from models import context as ctx
from models.context import OUT, cal, terrain


def read(split):
    rows = pd.read_csv(PROCESSED/"terrain.csv")
    rows = rows.loc[rows.split == split]
    with np.load(OUT/f"{split}.npz", allow_pickle=False) as cache:
        if str(cache["model"]) != cal.digest(cal.VISION):
            raise RuntimeError("Rebuild grids with python -m models.context")
        frames = pd.Index(cache["names"])
        index = (frames.get_indexer(rows.frame), (rows.y.to_numpy()-12)//64, (rows.x.to_numpy()-16)//64)
        if np.any(index[0] < 0):
            raise ValueError("Missing frames")
        crops = np.load(PROCESSED/"terrain.npy", mmap_mode="r", allow_pickle=False)
        np.testing.assert_array_equal(cache["pixels"][index], crops[rows.index])
        return rows.reset_index(drop=True), cache["scores"], index


def decision(scores, setting):
    support = ctx.neighborhood(scores, setting["radius"])
    mixed = scores + setting["mix"]*(support-scores)
    return cal.choose(mixed.reshape(-1,3), setting["weight"], setting["rocks_only"])


def select():
    rows, scores, idx = read("val")
    truth = pd.Categorical(rows.label, cal.CLASSES).codes
    ref = json.loads((cal.DEST/"settings.json").read_text())["vision"]["selected"]
    baseline = terrain.scores(truth, cal.choose(scores[idx], ref["weight"], ref["rocks_only"])[0])
    candidates = []
    for radius in (1, 2):
        neighbors = ctx.neighborhood(scores, radius)[idx]
        for mix in (.2, .4, .6, .8):
            probs = scores[idx] + mix*(neighbors-scores[idx])
            for rocks in (True,False):
                for weight in (1., 1.25, 1.5, 1.75, 2., 2.5, 3., 3.5, 4., 5.):
                    labels, _ = cal.choose(probs, weight, rocks)
                    m = terrain.scores(truth, labels)
                    sand = m["per_class"]["SAND"]
                    candidates.append(dict(radius=radius, mix=mix, rocks_only=rocks, weight=weight,
                                           precision=sand["precision"], recall=sand["recall"],
                                           macro_f1=m["macro_f1"], accuracy=m["accuracy"]))
    eligible = [c for c in candidates if c["recall"] >= baseline["per_class"]["SAND"]["recall"]
                and c["macro_f1"] >= baseline["macro_f1"] and c["accuracy"] >= baseline["accuracy"]]
    pd.DataFrame(candidates).to_csv(OUT/"validation.csv", index=False)
    if not eligible:
        raise RuntimeError("No contextual setting preserved validation recall, accuracy and macro F1")
    best = max(eligible, key=lambda c: (c["precision"], c["macro_f1"]))
    print("Validation", best, flush=True)
    frozen = dict(selected=best, previous=ref, sha256=cal.digest(cal.VISION), baseline=baseline)
    (OUT/"chosen.json").write_text(json.dumps(frozen, indent=2, allow_nan=False))


def compare():
    frozen = json.loads((OUT/"chosen.json").read_text())
    rows, scores, idx = read("test")
    ref = frozen["previous"]
    labels, confidence = decision(scores, frozen["selected"])
    prior = cal.choose(scores[idx], ref["weight"], ref["rocks_only"])[0]
    current = labels.reshape(scores.shape[:-1])[idx]
    truth = pd.Categorical(rows.label, cal.CLASSES).codes
    rows["original"] = np.array(cal.CLASSES)[prior]
    rows["candidate"] = np.array(cal.CLASSES)[current]
    rows["confidence"] = confidence.reshape(scores.shape[:-1])[idx]
    previous = pd.read_csv(cal.DEST/"terrain.csv")
    np.testing.assert_array_equal(rows.original, previous.adjusted)
    report = dict(previous=terrain.scores(truth, prior), context=terrain.scores(truth, current),
                  paired=paired_f1(rows))
    rows.to_csv(OUT/"test.csv", index=False)
    (OUT/"test.json").write_text(json.dumps(report, indent=2, allow_nan=False))
    print(report)


if __name__ == "__main__":
    select()
    compare()
