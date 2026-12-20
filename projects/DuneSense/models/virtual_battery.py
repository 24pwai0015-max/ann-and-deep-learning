"""Robot-only MLP for the number of downward BMS updates over five minutes."""
import json
import numpy as np

from config import SEED
from models import optimize_battery as packs, calibrate as cal
from models.virtual_terrain import OUT

keras = packs.keras
NET = OUT/"updates.keras"
H = packs.H
COLUMNS = ["age","amp_seconds","last_drop","previous_drop","mean_60s","mean_300s","sd_300s",
           "fraction","pack_index"]


def features(x):
    if x.ndim!=3 or x.shape[1:]!=(2,8) or not np.isfinite(x).all():
        raise ValueError("Expected features from both robot packs")
    # Convert doubled low-charge steps to their normal-range equivalents.
    values=x.copy()
    values[:,:,2]=np.where(values[:,:,2]>1.5,values[:,:,2]/2,values[:,:,2])
    values[:,:,3]=np.minimum(values[:,:,3],2.)
    values[:,:,7]=np.where(values[:,:,7]>.5,.8,0.)
    return np.column_stack([values.reshape(-1,8),np.tile([0.,1.],len(values))]).astype("float32")


def update_targets(df, stride):
    levels=df[[p+"soc" for p in packs.PACKS]].to_numpy(float)
    changes=np.vstack([np.zeros(2),np.cumsum(np.diff(levels,axis=0)<0,axis=0)])
    idx=np.arange(H,len(df)-H,stride)
    return (changes[idx+H]-changes[idx]).clip(0,3).astype(int).ravel()


def ladder(levels):
    """Reported charge after 0, 1, 2 or 3 updates on this BMS."""
    if levels.ndim!=2 or levels.shape[1]!=2 or not ((levels>=0)&(levels<=100)).all():
        raise ValueError("Expected two valid charge readings")
    states=[levels.astype(float)]
    for _ in range(3):
        now=states[-1]
        double=(now<=10.)|(now>96.)
        drop=np.where(now%1>.5,.8,1.2)*np.where(double,2.,1.)
        states.append(np.maximum(0.,np.round(now-drop,1)))
    return np.stack(states,axis=-1)


def predict(net,x,levels,mode):
    p=net(features(x),training=False).numpy().reshape(len(levels),2,4)
    outcomes=ladder(levels)
    if mode=="mean":
        value=(p.astype(float)*outcomes).sum(-1)/p.sum(-1,dtype=float)
    elif mode=="median":
        ids=(p.cumsum(-1)<.5).sum(-1)
        value=np.take_along_axis(outcomes,ids[...,None],axis=2)[...,0]
    else:
        raise ValueError("Unknown update decoder")
    return np.clip(value.mean(1),0,100)


def original(net,x,levels):
    return cal.charge_prediction(levels,packs.predicted_drops(net,x),2.)


def combine(old,new,weight):
    if not 0<=weight<=1:
        raise ValueError("Invalid blending weight")
    return (1.-weight)*old+weight*new


def train():
    OUT.mkdir(parents=True,exist_ok=True)
    keras.utils.set_random_seed(SEED)
    packs.battery.tf.config.experimental.enable_op_determinism()
    a=packs.battery_table("a")[1]
    cut=int(.8*len(a))
    train=a.iloc[:cut]
    stride=50
    x=features(packs.samples(train,stride)[0])
    y=update_targets(train,stride)
    vx,levels,future=packs.samples(a.iloc[cut:],packs.battery.STRIDE)
    actual,current=future.mean(1),levels.mean(1)
    prior=original(keras.models.load_model(cal.CHARGE,compile=False),vx,levels)
    baseline=packs.scores(actual,prior,current)
    net=keras.Sequential([keras.Input((x.shape[1],)),
        keras.layers.Normalization(mean=x.mean(0),variance=np.maximum(x.var(0),1e-5)),
        keras.layers.Dense(32,activation="relu"),keras.layers.Dropout(.1),
        keras.layers.Dense(16,activation="relu"),keras.layers.Dense(4,activation="softmax")])
    net.compile(optimizer=keras.optimizers.Adam(.002),loss="sparse_categorical_crossentropy")
    rng=np.random.default_rng(SEED)
    history=[]
    best=None
    def ranking(row):
        return (row["alerts"]["missed"], row["mae"]+.3*row["low_mae"]+.005*row["alerts"]["early"],
                row["rmse"])
    for epoch in range(1,46):
        ids=rng.permutation(len(y))
        loss=0.
        for i in range(0,len(y),96):
            batch=ids[i:i+96]
            net.reset_metrics()
            loss+=float(net.train_on_batch(x[batch],y[batch]))*len(batch)
        options=[]
        for mode in ("median","mean"):
            new=predict(net,vx,levels,mode)
            for weight in (0.,.25,.5,.75,1.):
                pred=combine(prior,new,weight)
                alerts=cal.warnings(current,actual,pred,.25)
                options.append(dict(epoch=epoch,mode=mode,weight=weight,alerts=alerts,
                                    train_loss=loss/len(y),**packs.scores(actual,pred,current)))
        row=min(options,key=ranking)
        history.append(row)
        if best is None or ranking(row)<ranking(best):
            best,weights=row,net.get_weights()
    net.set_weights(weights)
    net.save(NET)
    saved=keras.models.load_model(NET,compile=False)
    np.testing.assert_allclose(predict(net,vx,levels,best["mode"]),predict(saved,vx,levels,best["mode"]),atol=1e-6)
    report=dict(seed=SEED,training_pairs=len(x)//2,stride=stride,features=COLUMNS,
                sha256=cal.digest(NET),prior_sha256=cal.digest(cal.CHARGE),
                baseline=baseline,selected=best,history=history)
    (OUT/"battery_validation.json").write_text(json.dumps(report,indent=2,allow_nan=False))
    print("Validation",baseline,best)


if __name__=="__main__":
    train()
