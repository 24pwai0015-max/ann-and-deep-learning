"""Test fixed JPL settings on INSA Hostun sand and gravel. No soil reference class."""
import json

import numpy as np
from PIL import Image

from analytics.context_study import decision
from fetch_transfer import ROOT
from models.context import OUT, cal, terrain, score_grids


def center(image):
    """Use a 384x256 central rectangle. Discard paper labels and tray borders."""
    x,y = image.width//2, image.height//2
    if x < 192 or y < 128:
        raise ValueError("Source photo too small")
    crop = image.convert("RGB").crop((x-192,y-128,x+192,y+128))
    raw = np.asarray(crop.resize((192,128), Image.Resampling.BOX))
    return raw.reshape(4,32,6,32,3).transpose(0,2,1,3,4).copy()


def main():
    settings = json.loads((OUT/"chosen.json").read_text())
    if settings["sha256"] != cal.digest(cal.VISION):
        raise RuntimeError("The frozen model changed")
    grids, names, truth = [], [], []
    for key, label in (("Hostun","SAND"), ("Gravel","ROCKY")):
        for i in (1,2):
            path = ROOT/f"{key}_{i}.png"
            with Image.open(path) as photo:
                grids.append(center(photo))
            names.append(path.name)
            truth.append(label)
    scores = score_grids(terrain.VisionPredictor(cal.VISION).net, np.stack(grids))
    prev = settings["previous"]
    base = cal.choose(scores.reshape(-1,3), prev["weight"],prev["rocks_only"])[0]
    new = decision(scores, settings["selected"])[0]
    report = dict(dataset="https://doi.org/10.5281/zenodo.13322242",
                  settings_sha256=cal.digest(OUT/"chosen.json"), photos=[])
    for name,label,old,now in zip(names,truth,base.reshape(-1,24),new.reshape(-1,24)):
        row = dict(name=name, reference=label, sha256=cal.digest(ROOT/name))
        for key,pred in [("previous",old), ("context",now)]:
            row[key] = dict(zip(cal.CLASSES,np.bincount(pred,minlength=3).tolist()))
        print(name, row["previous"],row["context"])
        report["photos"].append(row)
    (OUT/"insa.json").write_text(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
