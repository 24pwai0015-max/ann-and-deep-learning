"""Optimize the virtual survey CNN on three photo sources using validation alone."""
import json
import numpy as np
from config import SEED
from models import adapt_terrain as data
from models.context import cal, terrain, neighborhood

OUT = cal.OUT/"virtual"
keras = terrain.keras
CNN = OUT/"terrain.keras"


def extractor():
    old = terrain.VisionPredictor(cal.VISION).net
    # Keep the learned edge and texture filters. Summarize early and late maps.
    inputs = keras.Input((32,32,3),dtype="uint8")
    x = inputs
    maps = []
    for layer in old.layers:
        if isinstance(layer,keras.layers.GlobalAveragePooling2D):
            break
        layer.trainable = False
        x = layer(x)
        if isinstance(layer,keras.layers.ReLU):
            maps.extend([keras.layers.GlobalAveragePooling2D()(x),
                         keras.layers.GlobalMaxPooling2D()(x)])
    if len(maps)!=6:
        raise RuntimeError("Unexpected CNN architecture")
    return keras.Model(inputs,keras.layers.Concatenate()(maps),name="textures")


def classifier(x):
    head = keras.Sequential([
        keras.Input((x.shape[1],)),
        keras.layers.Normalization(mean=x.mean(0),variance=np.maximum(x.var(0),1e-4)),
        keras.layers.Dense(96,activation="relu"),keras.layers.Dropout(.25),
        keras.layers.Dense(48,activation="relu"),keras.layers.Dropout(.12),
        keras.layers.Dense(3,activation="softmax")],name="terrain_head")
    head.compile(optimizer=keras.optimizers.Adam(.001),loss="sparse_categorical_crossentropy")
    return head


def validation(head,batches):
    result = {}
    for source,(shape,index,y,x) in batches.items():
        raw = np.mean([head(q,training=False).numpy() for q in x],axis=0).reshape(*shape,3)
        adj = neighborhood(raw,2)
        result[source] = (raw[index] if index is not None else raw.reshape(-1,3),
                          adj[index] if index is not None else adj.reshape(-1,3),y)
    return result


def search(probs):
    for mix in (.4,.6,.8):
        blend = {s:(p+mix*(n-p), y) for s,(p,n,y) in probs.items()}
        for weight in (1.,1.5,2.,2.5,3.):
            stats = {s:terrain.scores(y,cal.choose(p,weight,True)[0]) for s,(p,y) in blend.items()}
            j = stats["jpl"]
            sand = j["per_class"]["SAND"]
            field,lab = stats["field"]["accuracy"],stats["lab"]["accuracy"]
            score = .55*j["macro_f1"]+.15*sand["recall"]+.22*field+.08*lab
            yield dict(mix=mix,radius=2,weight=weight,rocks_only=True,score=score,
                       jpl_f1=j["macro_f1"],accuracy=j["accuracy"],recall=sand["recall"],
                       precision=sand["precision"],field=field,lab=lab)


def train():
    OUT.mkdir(parents=True,exist_ok=True)
    keras.utils.set_random_seed(SEED)
    terrain.tf.config.experimental.enable_op_determinism()
    rng = np.random.default_rng(SEED)
    meta = data.manifest()
    base = extractor()
    tx,ty = terrain.read_patches("terrain")[0]["train"]
    print("Encoding training images",flush=True)
    groups = [(data.embedding(base,tx),ty,88)]
    for s,n in (("field",32),("lab",8)):
        grid,y = data.extra(meta,s,"train")
        groups.append((data.embedding(base,grid.reshape(-1,32,32,3)),y,n))
    head = classifier(np.concatenate([x[0] for x,_,_ in groups]))
    print("Encoding validation images",flush=True)
    val = data.benchmark(meta,"val",base)
    ref = data.terrain.VisionPredictor(data.OUT/"terrain_multi.keras").net
    reference_head = keras.Sequential(ref.layers[-3:])
    # The last 64 channels of mean pooling are the previous head's input.
    prior = {s:(sh,ix,y,v[:,:,96:160]) for s,(sh,ix,y,v) in val.items()}
    prior_settings = json.loads((data.OUT/"terrain.json").read_text())["settings"]
    reference = data.measure(reference_head,prior,prior_settings)
    # Preserve the older classifier as an eligible fallback.
    best = {"score":-1}
    history = []
    weights = None
    for epoch in range(1,46):
        if epoch in (25,36):
            head.optimizer.learning_rate.assign(.0003 if epoch==25 else .0001)
        total = 0.
        for _ in range(80):
            inputs,targets = [],[]
            for j,(x,y,n) in enumerate(groups):
                if j==0:
                    ids = np.r_[rng.integers(len(y),size=n-10),rng.choice(np.flatnonzero(y==0),10)]
                else:
                    ids = rng.integers(len(y),size=n)
                inputs.append(x[rng.integers(2,size=n),ids])
                targets.append(y[ids])
            head.reset_metrics()
            total += float(head.train_on_batch(np.concatenate(inputs),np.concatenate(targets)))
        choices = list(search(validation(head,val)))
        eligible = [c for c in choices if c["jpl_f1"]>=reference["jpl"]["macro_f1"]-.01
                    and c["field"]>=reference["field"]["accuracy"]-.02 and c["lab"]>=.95]
        row = dict(max(eligible or choices,key=lambda c:c["score"]),epoch=epoch,
                   eligible=bool(eligible),train_loss=total/80)
        history.append(row)
        if eligible and row["score"]>best["score"]:
            best,weights = row,head.get_weights()
            print("Validation",best,flush=True)
    if weights is None:
        raise RuntimeError("No candidate met validation constraints")
    head.set_weights(weights)
    model = keras.Model(base.input,head(base.output))
    model.save(CNN)
    reload = terrain.VisionPredictor(CNN).net
    np.testing.assert_allclose(terrain.classify(reload,tx[:64]),terrain.classify(model,tx[:64]),atol=1e-6)
    results = dict(sha256=cal.digest(CNN),source_sha256=cal.digest(cal.VISION),
                   selected=best,history=history,reference=reference)
    (OUT/"terrain_validation.json").write_text(json.dumps(results,indent=2,allow_nan=False))


if __name__=="__main__":
    train()
