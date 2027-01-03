"""Train a separate three-class head. Run from DuneSense with the original archive."""
import os
os.environ.update(OPENBLAS_NUM_THREADS="2", TF_NUM_INTRAOP_THREADS="3", TF_NUM_INTEROP_THREADS="1")
import hashlib, json, zipfile
from pathlib import Path
import cv2
import numpy as np
import tensorflow as tf

root = Path("outputs/advanced")
out = root / "phase2d"
out.mkdir(exist_ok=True)
labels = ["carpet", "tiles", "wood"]
base = tf.keras.models.load_model(root/"DuneSense224.keras", compile=False)
encoder = tf.keras.Model(base.inputs, base.layers[-1].input)

def encode(images):
    return encoder([np.stack(images).astype("float32")], training=False).numpy()

def decode(raw):
    a = cv2.imdecode(np.frombuffer(raw, np.uint8), 1)
    return cv2.resize(a, (224,224), interpolation=cv2.INTER_AREA)[:,:,::-1]

def extract():
    seen, features, y, splits, batch = set(), [], [], [], []
    with zipfile.ZipFile(root/"indoor-full.zip") as z:
        for split in ("train","validation","test"):
            for name in sorted(z.namelist()):
                if not name.startswith("IndoorSurfaceDataset/"+split+"/") or not name.lower().endswith((".jpg",".jpeg",".png")):
                    continue
                image = decode(z.read(name))
                key = hashlib.sha256(image.tobytes()).digest()
                if key in seen:
                    continue
                seen.add(key)
                batch.append(image)
                y.append(labels.index(name.split("/")[-2]))
                splits.append(split)
                if len(batch)==16:
                    features.append(encode(batch))
                    batch.clear()
            print(split, len(y), flush=True)
    if batch:
        features.append(encode(batch))
    np.savez(out/"features.npz", x=np.vstack(features), y=y, split=splits)

if __name__=="__main__" and not (out/"features.npz").exists():
    extract()

def fit(x,y,alpha):
    center=x.mean(0)
    z=x-center
    gram=z@z.T
    gram.flat[::len(z)+1]+=alpha
    targets=np.eye(3)[y]
    w=z.T@np.linalg.solve(gram,targets-targets.mean(0))
    return w.astype("float32"), (targets.mean(0)-center@w).astype("float32")

def stats(scores,y):
    pred=scores.argmax(1)
    cm=np.zeros((3,3),int)
    np.add.at(cm,(y,pred),1)
    return dict(n=len(y),correct=int(cm.trace()),accuracy=float(cm.trace()/len(y)),
                matrix=cm.tolist(),macro_f1=float(np.mean(2*cm.diagonal()/np.maximum(1,cm.sum(0)+cm.sum(1)))))

def train():
    with np.load(out/"features.npz") as data:
        x,y,s=(data[k] for k in ("x","y","split"))
    tr,va,te=(s==k for k in ("train","validation","test"))
    choices=[]
    for a in (.01,.1,1.):
        w,b=fit(x[tr],y[tr],a)
        score=x[va]@w+b
        choices.append((np.mean((score-np.eye(3)[y[va]])**2),a,w,b))
    _,alpha,w,b=min(choices,key=lambda r:r[0])
    np.savez(out/"head.npz",w=w,b=b,labels=labels)
    scores=x@w+b
    report=dict(labels=labels,alpha=alpha,training_counts=np.bincount(y[tr]).tolist(),
                validation=stats(scores[va],y[va]),test=stats(scores[te],y[te]))
    # Fixed penalty for the diagnostic, independent of the validation winner.
    centers=x[np.random.default_rng(73).choice(len(x),60,replace=False)]
    for _ in range(20):
        g=(x@centers.T).argmax(1)
        for k in np.unique(g):
            c=x[g==k].mean(0)
            centers[k]=c/np.linalg.norm(c)
    sizes=np.zeros(5,int)
    folds=np.zeros(len(x),int)
    for k in np.argsort(-np.bincount(g)):
        f=sizes.argmin()
        folds[g==k]=f
        sizes[f]+=sum(g==k)
    for f in range(5):
        mask=folds==f
        wf,bf=fit(x[~mask],y[~mask],.1)
        scores[mask]=x[mask]@wf+bf
    report["appearance_groups"]=stats(scores,y)
    paths=sorted(Path("data/raw/phase2c").glob("external-*.png"))
    if paths:
        images=[decode(p.read_bytes()) for p in paths]
        report["industrial"]=stats(encode(images)@w+b,np.array([int("tile" in p.name) for p in paths]))
    print(report)
    (out/"cnn.json").write_text(json.dumps(report,indent=2))

if __name__=="__main__":
    train()

if __name__=="__main__" and (out/"regions-test.npz").exists():
    with np.load(out/"regions-test.npz") as regions, np.load(out/"head.npz") as head:
        ids=regions["ids"]
        keep=np.isin(ids,[101,117,118])
        y=np.array([[101,117,118].index(i) for i in ids[keep]])
        x=np.vstack([encode(chunk) for chunk in np.array_split(regions["x"][keep],10)])
        result=stats(x@head["w"]+head["b"],y)
        (out/"external.json").write_text(json.dumps(result,indent=2))
        print(result)
