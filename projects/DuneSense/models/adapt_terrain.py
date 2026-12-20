"""Adapt the dense head of the JPL CNN to real laboratory and field photos."""
import json

import numpy as np
import pandas as pd
from PIL import Image

from analytics.context_study import decision, read
from analytics.soil_transfer import center
from config import SEED
from fetch_field import DIR
from fetch_transfer import ROOT
from models.context import OUT as CACHE, cal, terrain

OUT = cal.OUT/"adaptation"
keras = terrain.keras
LAB = {"train":(3,4,5),"val":(6,),"test":(1,2)}
CLASSES = cal.CLASSES


def manifest():
    files, owner, hashes = [], {}, {}
    for split in LAB:
        for label,folder in [("SAND","Sand"),("SOIL","Loam")]:
            paths = sorted((DIR/split/folder).glob("*.jpg"))
            if len(paths)!=48:
                raise ValueError(f"Need 48 {split} {folder} crops from fetch_field")
            for path in paths:
                group = path.stem.split("_")[0]
                digest = cal.digest(path)
                if owner.setdefault(group,split) != split or digest in hashes:
                    raise ValueError("Overlapping field images")
                hashes[digest] = split
                files.append([split,"field",label,group,path.name,digest])
        for key,label in [("Hostun","SAND"),("Gravel","ROCKY")]:
            for i in LAB[split]:
                path = ROOT/f"{key}_{i}.png"
                digest = cal.digest(path)
                if digest in hashes:
                    raise ValueError("Duplicate photo")
                hashes[digest] = split
                files.append([split,"lab",label,path.stem,path.name,digest])
    return pd.DataFrame(files,columns=["split","source","label","group","file","sha256"])


def field_grid(photo):
    if photo.size != (224,224):
        raise ValueError("Expected an original 224-pixel field crop")
    # Keep JPL's 64-pixel field of view and two-to-one downsampling.
    region = photo.convert("RGB").crop((16,16,208,208)).resize((96,96),Image.Resampling.BOX)
    return np.asarray(region).reshape(3,32,3,32,3).transpose(0,2,1,3,4).copy()


def extra(meta, source, split):
    grids, targets = [], []
    rows = meta.loc[(meta.source==source)&(meta.split==split)]
    for row in rows.itertuples():
        lab = source=="lab"
        path = ROOT/row.file if lab else DIR/split/("Sand" if row.label=="SAND" else "Loam")/row.file
        with Image.open(path) as im:
            grids.append(center(im) if lab else field_grid(im))
        targets.append(CLASSES.index(row.label))
    grid = np.stack(grids)
    return grid,np.repeat(targets,grid.shape[1]*grid.shape[2])


def embedding(backbone, x):
    return np.stack([terrain.classify(backbone, view) for view in (x,x[:,:,::-1,:])])


def benchmark(meta,split,backbone):
    rows, _, idx = read(split)
    with np.load(CACHE/f"{split}.npz",allow_pickle=False) as data:
        grids = data["pixels"]
    result = {"jpl": (grids.shape[:3], idx, pd.Categorical(rows.label,CLASSES).codes,
                      embedding(backbone, grids.reshape(-1,32,32,3)))}
    for source in ["field","lab"]:
        grid, y = extra(meta,source,split)
        result[source] = (grid.shape[:3], None, y, embedding(backbone,grid.reshape(-1,32,32,3)))
    return result


def measure(head, batch, settings):
    metrics = {}
    for source,(shape,index,y,x) in batch.items():
        prob = np.mean([head(v,training=False).numpy() for v in x],axis=0)
        labels,_ = decision(prob.reshape(*shape,3),settings)
        if index is not None:
            labels = labels.reshape(shape)[index]
        stats = terrain.scores(y,labels)
        stats["balanced_recall"] = float(np.mean([s["recall"] for s in stats["per_class"].values()
                                                  if s["support"]]))
        if source!="jpl":
            votes = labels.reshape(shape[0],-1)
            majority = np.array([np.bincount(row,minlength=3).argmax() for row in votes])
            stats["image_correct"] = int(np.sum(majority==y.reshape(shape[0],-1)[:,0]))
            stats["images"] = int(shape[0])
        metrics[source] = stats
    return metrics


def train():
    OUT.mkdir(parents=True,exist_ok=True)
    keras.utils.set_random_seed(SEED)
    terrain.tf.config.experimental.enable_op_determinism()
    rng = np.random.default_rng(SEED)
    meta = manifest()
    meta.to_csv(OUT/"sources.csv",index=False)
    print(meta.groupby(["source","split","label"]).group.nunique(), flush=True)
    cfg = json.loads((CACHE/"chosen.json").read_text())
    if cfg["sha256"]!=cal.digest(cal.VISION):
        raise ValueError("Base model changed")
    opt = cfg["selected"]
    model = terrain.VisionPredictor(cal.VISION).net
    pool = next(i for i,l in enumerate(model.layers) if isinstance(l,keras.layers.GlobalAveragePooling2D))
    backbone = keras.Sequential(model.layers[:pool+1])
    backbone.trainable = False
    head = keras.Sequential(model.layers[pool+1:])
    head.compile(optimizer=keras.optimizers.Adam(.001),loss="sparse_categorical_crossentropy")
    tx,ty = terrain.read_patches("terrain")[0]["train"]
    print("Embedding training photos",flush=True)
    sources = [(embedding(backbone,tx),ty,80)]
    for source,count in [("field",32),("lab",16)]:
        grid,y = extra(meta,source,"train")
        sources.append((embedding(backbone,grid.reshape(-1,32,32,3)),y,count))
    val = benchmark(meta,"val",backbone)
    prior = measure(head,val,opt)
    floor = prior["jpl"]["macro_f1"]-.02
    original = head.get_weights()
    history = []
    best = -1
    for epoch in range(31):
        if epoch:
            total = 0.
            for _ in range(48):
                features, targets = [], []
                for x,y,count in sources:
                    idx = rng.integers(len(y),size=count)
                    features.append(x[rng.integers(2,size=count),idx])
                    targets.append(y[idx])
                head.reset_metrics()
                total += float(head.train_on_batch(np.concatenate(features),np.concatenate(targets)))
        result = measure(head,val,opt)
        f1 = result["jpl"]["macro_f1"]
        field = result["field"]["balanced_recall"]
        lab = result["lab"]["balanced_recall"]
        score = .5*f1+.3*field+.2*lab
        history.append(dict(epoch=epoch,train_loss=total/48 if epoch else None,
                            jpl_f1=f1,field_balanced_recall=field,lab_balanced_recall=lab,score=score))
        if f1>=floor and score>best:
            best,chosen,weights = score,epoch,head.get_weights()
            print("Validation",history[-1],flush=True)
    # The sealed test set is used only after selecting and saving the weights.
    head.set_weights(weights)
    path = OUT/"terrain_multi.keras"
    model.save(path)
    loaded = terrain.VisionPredictor(path).net
    np.testing.assert_allclose(terrain.classify(loaded,tx[:32]),
                               head(backbone(tx[:32],training=False),training=False).numpy(),atol=1e-5)
    test = benchmark(meta,"test",backbone)
    current = measure(head,test,opt)
    head.set_weights(original)
    old = measure(head,test,opt)
    np.testing.assert_allclose(old["jpl"]["macro_f1"],json.loads((CACHE/"test.json").read_text())["context"]["macro_f1"])
    report = dict(history=history,selected=chosen,seed=SEED,minimum_jpl_f1=floor,
                  model_sha256=cal.digest(path),settings=opt,baseline=old,adapted=current)
    (OUT/"terrain.json").write_text(json.dumps(report,indent=2,allow_nan=False))
    for k,r in [("baseline",old),("adapted",current)]:
        print(k,[(key,v["accuracy"],v["macro_f1"],v["confusion"]) for key,v in r.items()])


if __name__=="__main__":
    train()
