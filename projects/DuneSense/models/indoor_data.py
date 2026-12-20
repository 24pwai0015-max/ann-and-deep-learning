"""Prepare the real tile/carpet subset from the Field Robotics Lab archive."""
from collections import Counter
from hashlib import sha1, sha256
from pathlib import Path
import json
import re
from zipfile import ZipFile

import cv2
import numpy as np

from config import RAW, PROCESSED

LABELS = ("TILE", "CARPET")
CACHE = PROCESSED / "indoor.npz"
SPLITS = ("test", "validation", "train")  # preserve held-out images first
TREE = "9f66579e36bc041092a0b4faf8a1b9aaf6eea90a"
REPO = "FieldRoboticsLab/Dataset-for-Indoor-Surface-Classification"


def prepare():
    tree = json.loads((RAW / "indoor-tree.json").read_bytes())
    if tree["sha"] != TREE or tree["truncated"]:
        raise ValueError("Unexpected GitHub dataset revision")
    files = {r["path"]: r["sha"] for r in tree["tree"]
             if re.fullmatch(r"(train|validation|test)/(carpet|tiles)/[^/]+\.jpg", r["path"])}
    images, labels, names, split, rejected = [], [], [], [], []
    seen = {}
    with ZipFile(RAW / "floors-main.zip") as archive:
        members = {p.split("/Dataset/", 1)[1]: p for p in archive.namelist() if "/Dataset/" in p}
        for part in SPLITS:
            for name, digest in sorted(files.items()):
                if not name.startswith(part + "/"):
                    continue
                buf = archive.read(members[name])
                if sha1(f"blob {len(buf)}\0".encode()+buf).hexdigest() != digest:
                    raise ValueError("Invalid photo digest: " + name)
                label = int("/carpet/" in name)
                if digest in seen:
                    if label != seen[digest][1]:
                        raise ValueError("Identical photo with conflicting labels")
                    rejected.append([name, seen[digest][0], "identical"])
                    continue
                seen[digest] = name, label
                img = cv2.imdecode(np.frombuffer(buf, np.uint8), cv2.IMREAD_COLOR)
                images.append(cv2.resize(img, (96,96), interpolation=cv2.INTER_AREA)[:,:,::-1])
                names.append(name)
                labels.append(label)
                split.append(part)
            print(part, Counter(np.asarray(labels)[np.asarray(split)==part]))
    # Screen re-encoded copies by RMS difference at 24x24 and again at 96x96.
    x = np.stack(images)
    thumb = x.reshape(len(x),24,4,24,4,3).mean((2,4),dtype=np.float32).reshape(len(x),-1)
    energy = np.sum(thumb**2,axis=1)
    d2 = (energy[:,None]+energy[None,:]-2*(thumb@thumb.T))/thumb.shape[1]
    keep = np.ones(len(x),bool)
    for i,j in zip(*np.where(np.triu(d2<=9,1))):
        if np.mean((x[i].astype(float)-x[j])**2)<=9:
            keep[j] = False
            rejected.append([names[j],names[i],"near copy"])
    print("Removed",Counter(row[-1] for row in rejected))
    print("Retained",Counter((s,LABELS[y]) for s,y,k in zip(split,labels,keep) if k))
    CACHE.parent.mkdir(parents=True,exist_ok=True)
    np.savez(CACHE,x=x[keep],y=np.array(labels)[keep],split=np.array(split)[keep],names=np.array(names)[keep])
    CACHE.with_suffix(".json").write_text(json.dumps(dict(
        source="https://doi.org/10.5281/zenodo.8415260",repository=REPO,tree=TREE,
        file_count=len(files),removed=rejected,kept={s:[n for n,k,p in zip(names,keep,split)
        if k and p==s] for s in SPLITS},sha256=sha256(CACHE.read_bytes()).hexdigest()),indent=2))


if __name__ == "__main__":
    prepare()
