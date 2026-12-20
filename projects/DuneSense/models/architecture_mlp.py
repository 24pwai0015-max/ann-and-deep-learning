"""Train matched robot MLPs with repeated seeds and validation-only selection."""
from time import perf_counter
import numpy as np

from config import SEED
from models import virtual_battery as bat
from models.architecture_cnn import OUT, save, L, keras, tf, cal, EPOCHS

NAMES = ("shallow","standard","residual")
SEEDS = (SEED,SEED+1,SEED+2)


def build(x,name):
    normal=L.Normalization(mean=x.mean(0),variance=np.maximum(x.var(0),1e-5))
    if name=="standard":
        model = keras.Sequential([keras.Input((9,)),normal,L.Dense(32,activation="relu"),
                                  L.Dropout(.1),L.Dense(16,activation="relu"),L.Dense(4,activation="softmax")])
    else:
        inputs=keras.Input((9,))
        z=normal(inputs)
        if name=="shallow":
            z=L.Dense(16,activation="relu")(z)
        elif name=="residual":
            shortcut=L.Dense(48,activation="swish")(z)
            z=L.Dense(48,activation="swish")(shortcut)
            z=L.Dropout(.1)(z)
            z=L.Add()([shortcut,L.Dense(48)(z)])
            z=L.Dense(16,activation="swish")(z)
        else:
            raise ValueError("Unknown MLP architecture")
        model=keras.Model(inputs,L.Dense(4,activation="softmax")(z))
    model.compile(optimizer=keras.optimizers.Adam(.002),loss="sparse_categorical_crossentropy")
    return model


def risk(actual,current,pred):
    err=pred-actual
    alerts=cal.warnings(current,actual,pred,.25)
    mae=float(np.abs(err).mean())
    rmse=float(np.sqrt(np.mean(err**2)))
    low=float(np.abs(err[current<=20]).mean())
    # Increase the price of large residuals relative to the earlier MAE-only ranking.
    score=mae+.4*rmse+.25*low+.005*alerts["early"]+alerts["missed"]
    return dict(score=score,mae=mae,rmse=rmse,low_mae=low,alerts=alerts)


def fit(name,seed,x,y,vx,levels,actual):
    keras.utils.set_random_seed(seed)
    rng=np.random.default_rng(seed)
    model=build(x,name)
    best=None
    current=levels.mean(1)
    history=[]
    start=perf_counter()
    for epoch in range(1,EPOCHS+1):
        ids=rng.permutation(len(y))
        loss=0.
        for i in range(0,len(y),96):
            batch=ids[i:i+96]
            model.reset_metrics()
            loss+=float(model.train_on_batch(x[batch],y[batch]))*len(batch)
        choices=[]
        for mode in ("mean","median"):
            pred=bat.predict(model,vx,levels,mode)
            choices.append(dict(mode=mode,epoch=epoch,train_loss=loss/len(y),**risk(actual,current,pred)))
        row=min(choices,key=lambda c:c["score"])
        history.append(row)
        if best is None or row["score"]<best["score"]:
            best,weights=row,model.get_weights()
    model.set_weights(weights)
    path=OUT/f"mlp_{name}_{seed}.keras"
    model.save(path)
    restored=keras.models.load_model(path,compile=False)
    np.testing.assert_allclose(bat.predict(restored,vx,levels,best["mode"]),
                               bat.predict(model,vx,levels,best["mode"]),atol=1e-6)
    result=dict(name=name,seed=seed,selected=best,parameters=model.count_params(),
                seconds=perf_counter()-start,sha256=cal.digest(path))
    save(f"mlp_{name}_{seed}.json",dict(**result,history=history))
    print(name,seed,best,flush=True)
    return result


def summarize(rows):
    # Use the middle seed by validation rank as the representative, never the luckiest run.
    ordered=sorted(rows,key=lambda r:r["selected"]["score"])
    scores=[r["selected"]["score"] for r in rows]
    return dict(name=rows[0]["name"],average=float(np.mean(scores)),sd=float(np.std(scores)),
                representative=ordered[len(ordered)//2]["seed"],runs=rows)


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    tf.config.experimental.enable_op_determinism()
    df=bat.packs.battery_table("a")[1]
    cut=int(.8*len(df))
    train,val=df.iloc[:cut],df.iloc[cut:]
    x=bat.features(bat.packs.samples(train,50)[0])
    y=bat.update_targets(train,50)
    vx,levels,future=bat.packs.samples(val,bat.packs.battery.STRIDE)
    models=[]
    for name in NAMES:
        models.append(summarize([fit(name,seed,x,y,vx,levels,future.mean(1)) for seed in SEEDS]))
    best=min(models,key=lambda m:m["average"])
    save("mlp_selection.json",dict(winner=best["name"],seed=best["representative"],
           models=models,epochs=EPOCHS,training_examples=len(y),validation_windows=len(vx)))
    print("MLP selection",best["name"],best["representative"])


if __name__=="__main__":
    main()
