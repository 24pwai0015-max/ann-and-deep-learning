"""Transfer the selected spatial CNN to real indoor floors. No villa frames in training."""
import json
import numpy as np
import cv2

from config import ROOT, SEED
from controller.architecture import selections, weights, keras, cal
from models.indoor_data import CACHE, LABELS, TREE
from models.architecture_cnn import make_head, tf

OUT = ROOT/"outputs"/"indoor"
NET = OUT/"spatial_indoor.keras"
L = keras.layers


def views(x, rng=None):
    batch = np.empty((len(x),32,32,3),np.uint8)
    for i,img in enumerate(x):
        if rng is not None:
            size = rng.integers(52,97)
            top,left = rng.integers(0,97-size,2)
            img = np.rot90(img[top:top+size,left:left+size],rng.integers(4))
            if rng.random()<.5:
                img = img[:,::-1]
        batch[i] = cv2.resize(img,(32,32),interpolation=cv2.INTER_AREA)
    if rng is None:
        return batch
    scale = rng.uniform(.62,1.24,(len(x),1,1,1))
    tint = rng.uniform(.87,1.13,(len(x),1,1,3))
    return np.clip(batch*scale*tint,0,255).astype('uint8')


def scores(y,p):
    cm = np.zeros((2,2),int)
    np.add.at(cm,(y,p.argmax(1)),1)
    f1 = 2*cm.diagonal()/np.maximum(1,cm.sum(0)+cm.sum(1))
    return dict(accuracy=float(cm.trace()/len(y)),macro_f1=float(f1.mean()),
                loss=float(-np.log(np.maximum(1e-7,p[np.arange(len(y)),y])).mean()),
                confusion=cm.tolist())


def train(extend=False):
    OUT.mkdir(parents=True,exist_ok=True)
    keras.utils.set_random_seed(SEED)
    tf.config.experimental.enable_op_determinism()
    rng = np.random.default_rng(SEED)
    with np.load(CACHE) as data:
        x,y,split = data["x"],data["y"],data["split"]
    train_ids = split=="train"
    val_ids = split=="validation"
    tx,ty = x[train_ids],y[train_ids]
    vx,vy = views(x[val_ids]),y[val_ids]
    spec,_ = selections()
    if spec["name"]!="spatial":
        raise ValueError("Expected a spatial CNN checkpoint")
    base = keras.models.load_model(weights(spec,"cnn"),compile=False)
    encoder = keras.Model(base.input,base.layers[-2].output)
    print("Preparing spatial features",tx.shape,vx.shape)
    bank = [views(tx)]+[views(tx,rng) for _ in range(5)]
    z = encoder.predict(np.concatenate(bank),batch_size=96,verbose=0).reshape(len(bank),len(tx),480)
    vz = encoder.predict(vx,batch_size=96,verbose=0)
    template = make_head(z.reshape(-1,480),"spatial")
    head = keras.Model(template.input,L.Dense(2,activation="softmax")(template.layers[-2].output),
                       name="indoor_spatial_head")
    model = keras.Model(encoder.input,head(encoder.output),name="indoor_cnn")
    history = []
    best = None
    def epoch(net, inputs, valid, stage, num):
        nonlocal best
        ids = rng.permutation(len(ty))
        for i in range(0,len(ids),64):
            j = ids[i:i+64]
            net.train_on_batch(inputs[j],ty[j])
        p = net(valid,training=False).numpy()
        row = dict(stage=stage,epoch=num,**scores(vy,p))
        history.append(row)
        rank = (row["macro_f1"],-row["loss"])
        if best is None or rank>best[0]:
            best = rank,row,model.get_weights()
            print("Validation best",row)
    if extend:
        previous = json.loads((OUT/"metrics.json").read_text())
        if previous["sha256"]!=cal.digest(NET):
            raise ValueError("Unexpected starting checkpoint")
        model.load_weights(NET)
        row = previous["selected"]
        best = (row["macro_f1"],-row["loss"]), row, model.get_weights()
        history.extend(previous["history"])
        # Let the batch statistics adapt to indoor imagery. Training contains
        # full views as well as crops, with some color removed to emphasize texture.
        for layer in encoder.layers:
            layer.trainable = True
        model.compile(optimizer=keras.optimizers.Adam(.0003),loss="sparse_categorical_crossentropy")
        for i in range(32):
            if i==22:
                model.optimizer.learning_rate.assign(.00008)
            batch = views(tx,rng)
            whole = rng.random(len(tx))<.32
            batch[whole] = bank[0][whole]
            gray = rng.random(len(tx))<.2
            batch[gray] = batch[gray].mean(-1,keepdims=True)
            epoch(model,batch,vx,"texture",i+1)
    else:
        head.compile(optimizer=keras.optimizers.Adam(.001),loss="sparse_categorical_crossentropy")
        for i in range(24):
            epoch(head,z[rng.integers(len(bank),size=len(tx)),np.arange(len(tx))],vz,"head",i+1)
        model.set_weights(best[2])
        # Fine-tune convolution filters at a conservative rate, retaining BN population statistics.
        for layer in encoder.layers:
            layer.trainable = isinstance(layer,L.Conv2D)
        model.compile(optimizer=keras.optimizers.Adam(2e-5),loss="sparse_categorical_crossentropy")
        for i in range(8):
            epoch(model,views(tx,rng),vx,"fine_tune",i+1)
    model.set_weights(best[2])
    target = OUT/"extended.keras" if extend else NET
    model.save(target)
    ids = split=="test"
    pred = model(views(x[ids]),training=False).numpy()
    report = dict(dataset_tree=TREE,base_sha256=spec["sha256"],sha256=cal.digest(target),
                  labels=LABELS,seed=SEED,counts={s:np.bincount(y[split==s]).tolist()
                  for s in ("train","validation","test")},selected=best[1],
                  test=scores(y[ids],pred),history=history)
    (OUT/("extended.json" if extend else "metrics.json")).write_text(json.dumps(report,indent=2))
    print("Selected",best[1],"Real photo test",report["test"])


if __name__=="__main__":
    import sys
    train("--extend" in sys.argv)
