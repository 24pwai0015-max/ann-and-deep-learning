"""Off-platform stress test of the frozen single-pack MLP. No vehicle data for fitting."""
import hashlib
import json
from zipfile import ZipFile
import numpy as np
import pandas as pd

from config import RAW
from models.context import OUT, cal
from models import optimize_battery as packs

URL = "https://www.kaggle.com/datasets/atechnohazard/battery-and-heating-data-in-real-driving-cycles"
SHA = "fb59fa697344794321319c7e9d73968d563ee78500f2b173d445f78ff3cc40f5"
H = packs.H


def windows(table):
    """Use only intact 10-minute spans, with disjoint five-minute targets."""
    time, amps, soc = table.to_numpy(dtype=float).T
    for i in range(H, len(time)-H, H):
        block = slice(i-H, i+H+1)
        if (not np.isfinite(table.iloc[block].to_numpy()).all()
                or not np.allclose(np.diff(time[block]), .1, rtol=0, atol=1e-6)
                or not ((soc[block] >= 0) & (soc[block] <= 100)).all()
                or np.max(np.abs(np.diff(soc[block]))) > 1.):
            continue
        past = slice(i-H,i+1)
        df = pd.DataFrame(dict(bin_epoch_ns=np.rint(time[past]*1e9).astype(np.int64),
                               soc=soc[past], output_current=-amps[past]))
        features = packs.pack_features(df, [H], prefixes=("",))[0,0]
        yield i, features, soc[i-H], soc[i], soc[i+H]


def main():
    archive = RAW/"bmw_trips.zip"
    if hashlib.sha256(archive.read_bytes()).hexdigest() != SHA:
        raise ValueError("Unexpected BMW dataset version")
    OUT.mkdir(parents=True,exist_ok=True)
    examples, features = [], []
    total = 0
    with ZipFile(archive) as z:
        files = sorted(n for n in z.namelist() if n.startswith("Trip") and n.endswith(".csv"))
        for name in files:
            with z.open(name) as f:
                df = pd.read_csv(f, encoding="latin1", sep=";", usecols=[0,8,11])
            if [c.strip() for c in df.columns] != ["Time [s]", "Battery Current [A]", "SoC [%]"]:
                raise ValueError(name)
            total += len(range(H,len(df)-H,H))
            for idx,x,past,now,end in windows(df):
                examples.append(dict(trip=name, second=idx/10, current=now, actual=end,
                                     persistence=now, trend=np.clip(2*now-past,0,100),
                                     median_drop=max(0.,now-2.)))
                features.append(x)
    table = pd.DataFrame(examples)
    net = packs.keras.models.load_model(cal.CHARGE, compile=False)
    x = np.asarray(features)
    for key, scale in [("mlp_amps",1.),("mlp_capacity_scaled",17/60)]:
        scaled = x.copy()
        scaled[:,[1,4,5,6]] *= scale
        loss = net(scaled, training=False).numpy().ravel()
        table[key] = np.clip(table.current-loss, 0, 100)
    report = dict(source=URL, archive_sha256=SHA, model=cal.digest(cal.CHARGE),
                  files=len(files), included_trips=int(table.trip.nunique()), windows=len(table),
                  skipped=total-len(table), low=int((table.current<=20).sum()),
                  min_charge=float(table.current.min()), metrics={})
    for name in ("persistence","trend","median_drop","mlp_amps","mlp_capacity_scaled"):
        err = (table[name]-table.actual).abs()
        alerts = cal.warnings(table.current.to_numpy(), table.actual.to_numpy(),
                              table[name].to_numpy(), .25)
        report["metrics"][name] = dict(mae=float(err.mean()),
                                      equal_trip_mae=float(err.groupby(table.trip).mean().mean()),
                                      alerts=alerts)
    table.to_csv(OUT/"vehicle.csv", index=False)
    (OUT/"vehicle.json").write_text(json.dumps(report,indent=2,allow_nan=False))
    print(report)


if __name__ == "__main__":
    main()
