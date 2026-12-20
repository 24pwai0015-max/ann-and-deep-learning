"""Trip-grouped adaptation for a single 60 Ah pack, independent of the robot MLP."""
import hashlib
import json
from zipfile import ZipFile

import numpy as np
import pandas as pd

from analytics.vehicle_transfer import H, SHA
from config import RAW, SEED
from models import calibrate as cal, optimize_battery as packs

OUT = cal.OUT / "adaptation"
keras = packs.keras
FEATURES = ["charge", "last_drop", "mean_c", "mean_60s_c", "mean_120s_c", "sd_c",
            "regen_c", "idle_fraction", "q90_c", "current_drop_pp"]


def features(amps, soc, capacity_ah):
    """Positive current means discharge. Only the last 300 seconds are observable."""
    if not np.isfinite(capacity_ah) or capacity_ah <= 0:
        raise ValueError("Invalid capacity")
    if (amps.shape != (H+1,) or soc.shape != (H+1,) or not np.isfinite(amps).all()
            or not ((0 <= soc) & (soc <= 100)).all()):
        raise ValueError("Expected 3001 valid 10 Hz samples")
    c = amps[1:]/capacity_ah
    return np.array([soc[-1],soc[0]-soc[-1],c.mean(),c[-600:].mean(),c[-1200:].mean(),
                     c.std(),np.maximum(-c,0).mean(),(np.abs(c)<.05).mean(),
                     np.quantile(c,.9),c.mean()*100/12],np.float32)


def examples():
    path = RAW/"bmw_trips.zip"
    if hashlib.sha256(path.read_bytes()).hexdigest() != SHA:
        raise ValueError("Unexpected vehicle data")
    rows = []
    with ZipFile(path) as z:
        for name in sorted(n for n in z.namelist() if n.startswith("Trip") and n.endswith(".csv")):
            with z.open(name) as f:
                table = pd.read_csv(f, encoding="latin1", sep=";", usecols=[0,8,11])
            if [c.strip() for c in table] != ["Time [s]", "Battery Current [A]", "SoC [%]"]:
                raise ValueError(name)
            data = table.to_numpy(float)
            time, amps, soc = data.T
            for i in range(H,len(data)-H,300):
                block = slice(i-H,i+H+1)
                if (not np.isfinite(data[block]).all() or not np.allclose(np.diff(time[block]),.1,atol=1e-6,rtol=0)
                        or not ((0<=soc[block]) & (soc[block]<=100)).all()
                        or np.max(np.abs(np.diff(soc[block])))>1.):
                    continue
                x = features(-amps[i-H:i+1],soc[i-H:i+1],60.)
                rows.append([name,i//10,soc[i],soc[i+H],*x])
    return pd.DataFrame(rows, columns=["trip","second","current","actual",*FEATURES])


def build(x, y):
    net = keras.Sequential([
        keras.Input((x.shape[1],)),
        keras.layers.Normalization(mean=x.mean(0), variance=np.maximum(x.var(0),1e-6)),
        keras.layers.Dense(24, activation="relu"),
        keras.layers.Dropout(.15),
        keras.layers.Dense(12, activation="relu"),
        keras.layers.Dense(1, kernel_initializer="zeros",
                           bias_initializer=keras.initializers.Constant(float(np.median(y))))
    ])
    net.compile(optimizer=keras.optimizers.Adam(.003), loss=keras.losses.Huber(delta=1.))
    return net


def forecast(net, table):
    x = table[FEATURES].to_numpy(np.float32)
    return np.clip(table.current.to_numpy()-net(x,training=False).numpy().ravel(),0,100)


def fit(train, val, seed, epochs):
    keras.utils.set_random_seed(seed)
    x = train[FEATURES].to_numpy(np.float32)
    y = (train.current-train.actual).to_numpy(np.float32)[:,None]
    net = build(x,y)
    rng = np.random.default_rng(seed)
    best, history, best_epoch = np.inf, [], 0
    for epoch in range(1,epochs+1):
        order = rng.permutation(len(x))
        total = 0.
        for i in range(0,len(x),64):
            batch = order[i:i+64]
            net.reset_metrics()
            total += len(batch)*float(net.train_on_batch(x[batch],y[batch]))
        row = dict(epoch=epoch, train_huber=total/len(x))
        history.append(row)
        if val is None:
            best_epoch = epoch
            continue
        error = float(np.abs(forecast(net,val)-val.actual.to_numpy()).mean())
        row["val_mae"] = error
        if error < best:
            best, best_epoch, weights = error, epoch, net.get_weights()
        elif epoch-best_epoch >= 10:
            break
    if val is not None:
        net.set_weights(weights)
    return net, best_epoch, history


def folds(trips):
    names = np.array(sorted(set(trips)))
    groups = np.array_split(np.random.default_rng(SEED).permutation(names),5)
    for k, test in enumerate(groups):
        val = groups[(k+1)%5]
        train = np.setdiff1d(names,np.r_[test,val])
        yield train.tolist(),val.tolist(),test.tolist()


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    packs.battery.tf.config.experimental.enable_op_determinism()
    data = examples()
    grid = data.loc[data.second%300==0].copy()
    histories, predictions = [], []
    for k,(train,val,test) in enumerate(folds(grid.trip)):
        train_rows = data.loc[data.trip.isin(train)]
        val_rows = grid.loc[grid.trip.isin(val)]
        test_rows = grid.loc[grid.trip.isin(test)].copy()
        net, epoch, history = fit(train_rows,val_rows,SEED+k,55)
        test_rows["adapted"] = forecast(net,test_rows)
        test_rows["training_median"] = np.clip(test_rows.current - (train_rows.current-train_rows.actual).median(),0,100)
        test_rows["fold"] = k
        histories.append(dict(train=train,validation=val,test=test,selected_epoch=epoch,history=history))
        predictions.append(test_rows)
        print("Fold", k, "selected epoch",epoch,flush=True)
    oof = pd.concat(predictions)
    old = pd.read_csv(cal.OUT/"context"/"vehicle.csv")
    paired = old.merge(oof[["trip","second","adapted","training_median","fold","actual","current"]],
                       on=["trip","second"],validate="one_to_one",suffixes=("","_check"))
    assert len(old)==len(oof)==len(paired)
    for key in ("actual","current"):
        np.testing.assert_allclose(paired[key],paired.pop(key+"_check"))
    metrics = {}
    for key in ("trend","mlp_amps","mlp_capacity_scaled","training_median","adapted"):
        error = paired[key]-paired.actual
        metrics[key] = dict(mae=float(error.abs().mean()),trip_mae=float(error.abs().groupby(paired.trip).mean().mean()),
                            alerts=cal.warnings(paired.current.to_numpy(),paired.actual.to_numpy(),paired[key].to_numpy(),.25))
    epochs = int(np.median([r["selected_epoch"] for r in histories]))
    final,_,curve = fit(data[data.trip.isin(grid.trip)],None,SEED,epochs)
    file = OUT/"vehicle_60ah.keras"
    final.save(file)
    reload = keras.models.load_model(file,compile=False)
    np.testing.assert_allclose(forecast(final,grid),forecast(reload,grid),atol=1e-5)
    paired.to_csv(OUT/"trips.csv",index=False)
    report = dict(features=FEATURES,capacity_ah=60,seed=SEED,folds=histories,final_epochs=epochs,
                  final_history=curve,model_sha256=cal.digest(file),metrics=metrics,
                  evaluated_windows=len(paired),trips=int(grid.trip.nunique()),train_stride_s=30)
    (OUT/"battery.json").write_text(json.dumps(report,indent=2,allow_nan=False))
    print(metrics)


if __name__ == "__main__":
    main()
