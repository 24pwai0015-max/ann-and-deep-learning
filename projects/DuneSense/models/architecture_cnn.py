"""Matched CNN study. Fit on the original training splits and select on validation."""
import json
from time import perf_counter

import numpy as np

from config import SEED
from models import virtual_terrain as prior, adapt_terrain as data
from models.context import terrain, cal

keras,tf = terrain.keras, terrain.tf
L = keras.layers
OUT = cal.OUT/"architectures"
NAMES = ("two_block", "global", "multiscale", "spatial")
EPOCHS = 45


def save(name, result):
    (OUT/name).write_text(json.dumps(result, indent=2, allow_nan=False))


def build_encoders():
    """Share the pretrained filters. Cache all reductions in one pass."""
    old = terrain.VisionPredictor(cal.VISION).net
    inputs = keras.Input((32,32,3),dtype="uint8")
    x = inputs
    pooled = []
    for layer in old.layers:
        if isinstance(layer,L.GlobalAveragePooling2D):
            break
        layer.trainable = False
        x = layer(x)
        if isinstance(layer,L.ReLU):
            pooled.extend([L.GlobalAveragePooling2D()(x), L.GlobalMaxPooling2D()(x)])
    if len(pooled)!=6 or tuple(x.shape[1:])!=(8,8,64):
        raise ValueError("Expected 3 JPL convolutional blocks")
    spatial = L.Flatten()(L.AveragePooling2D(4)(x))
    # Order matches select_features. Spatial preserves four quadrants of the last map.
    vectors = dict(two_block=L.Concatenate()(pooled[:4]), global_avg=pooled[4],
                   multiscale=L.Concatenate()(pooled), spatial=L.Concatenate()(pooled+[spatial]))
    vectors["global"] = vectors.pop("global_avg")
    return {k:keras.Model(inputs,v,name=k+"_filters") for k,v in vectors.items()}


def select_features(x, name):
    return x[...,{"two_block":slice(96),"global":slice(96,160),
                  "multiscale":slice(224),"spatial":slice(None)}[name]]


def make_head(x, name):
    if name!="spatial":
        return prior.classifier(x)
    inputs = keras.Input((480,))
    norm = L.Normalization(mean=x.mean(0),variance=np.maximum(x.var(0),1e-4))(inputs)
    line = L.Reshape((480,1))(norm)
    summary = L.Flatten()(L.Cropping1D((0,256))(line))
    quadrants = L.Reshape((2,2,64))(L.Cropping1D((224,0))(line))
    # Learned channel mixing on quadrants, shared across their positions.
    local = L.Conv2D(32,1,activation="relu")(quadrants)
    features = L.Concatenate()([summary,L.GlobalAveragePooling2D()(local),L.GlobalMaxPooling2D()(local)])
    z = L.Dropout(.25)(L.Dense(96,activation="relu")(features))
    z = L.Dropout(.12)(L.Dense(48,activation="relu")(z))
    head = keras.Model(inputs,L.Dense(3,activation="softmax")(z),name="spatial_head")
    head.compile(optimizer=keras.optimizers.Adam(.001),loss="sparse_categorical_crossentropy")
    return head


def fit(name,encoder,groups,valid,probe):
    keras.utils.set_random_seed(SEED)
    rng = np.random.default_rng(SEED)
    train = [(select_features(x,name),y,n) for x,y,n in groups]
    val = {k:(s,i,y,select_features(x,name)) for k,(s,i,y,x) in valid.items()}
    head = make_head(np.concatenate([x[0] for x,_,_ in train]),name)
    history = []
    sand = np.flatnonzero(train[0][1]==0)
    best = None
    start = perf_counter()
    for epoch in range(1,EPOCHS+1):
        if epoch in (25,36):
            head.optimizer.learning_rate.assign(.0003 if epoch==25 else .0001)
        total=0.
        for _ in range(80):
            batch,targets=[],[]
            for j,(x,y,n) in enumerate(train):
                ids = (np.r_[rng.integers(len(y),size=n-10),rng.choice(sand,10)]
                       if j==0 else rng.integers(len(y),size=n))
                batch.append(x[rng.integers(2,size=n),ids])
                targets.append(y[ids])
            head.reset_metrics()
            total+=float(head.train_on_batch(np.concatenate(batch),np.concatenate(targets)))
        options = list(prior.search(prior.validation(head,val)))
        row = dict(max(options,key=lambda p:p["score"]), epoch=epoch, train_loss=total/80)
        history.append(row)
        if best is None or row["score"]>best["score"]:
            best,weights = row,head.get_weights()
    head.set_weights(weights)
    model=keras.Model(encoder.input,head(encoder.output),name=name+"_cnn")
    file = OUT/f"cnn_{name}.keras"
    model.save(file)
    restored=terrain.VisionPredictor(file).net
    np.testing.assert_allclose(terrain.classify(restored,probe),terrain.classify(model,probe),atol=1e-6)
    report=dict(name=name,selected=best,history=history,parameters=model.count_params(),
                trainable=sum(int(np.prod(w.shape)) for w in model.trainable_weights),
                seconds=perf_counter()-start,sha256=cal.digest(file))
    save(f"cnn_{name}.json",report)
    print(name,best,flush=True)
    return report


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    keras.utils.set_random_seed(SEED)
    tf.config.experimental.enable_op_determinism()
    meta=data.manifest()
    enc=build_encoders()
    tx,ty=terrain.read_patches("terrain")[0]["train"]
    print("Computing shared train and validation features",flush=True)
    groups=[(data.embedding(enc["spatial"],tx),ty,88)]
    for s,n in (("field",32),("lab",8)):
        grid,y=data.extra(meta,s,"train")
        groups.append((data.embedding(enc["spatial"],grid.reshape(-1,32,32,3)),y,n))
    val=data.benchmark(meta,"val",enc["spatial"])
    for name,encoder in enc.items():
        np.testing.assert_allclose(terrain.classify(encoder,tx[:32]),
                                   select_features(groups[0][0][0,:32],name),atol=1e-5)
    rows=[fit(name,enc[name],groups,val,tx[:32]) for name in NAMES]
    best=max(rows,key=lambda r:r["selected"]["score"])
    save("cnn_selection.json",dict(winner=best["name"],seed=SEED,epochs=EPOCHS,
            source=cal.digest(cal.VISION),models=[{k:v for k,v in r.items() if k!="history"} for r in rows]))
    print("CNN selection",best["name"])


if __name__=="__main__":
    main()
