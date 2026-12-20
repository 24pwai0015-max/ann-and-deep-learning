"""Forecast the two RoboBATT charge readings separately with a shared MLP."""
import argparse
import json

from config import SEED, ROOT
from models import battery
from analytics.health_audit import battery_table

np, keras = battery.np, battery.keras
H = battery.HORIZON
OUT = ROOT / "outputs" / "optimization"
PACKS = ["pack0.battery_bms_", "pack1.battery_bms_"]
FEATURES = ["seconds_since_change", "amp_seconds_since_change", "last_step_pp",
            "drop_300s_pp", "current_60s_a", "current_300s_a", "current_sd_300s_a",
            "fractional_charge_pp"]


def pack_features(df, anchors, prefixes=PACKS):
    """Return [anchor, pack, feature] using exactly five minutes of history."""
    idx = np.asarray(anchors, dtype=int)
    if idx.ndim != 1 or not idx.size or idx.min() < H or idx.max() >= len(df):
        raise ValueError("Invalid forecast origins")
    if not df.bin_epoch_ns.diff().iloc[1:].eq(100_000_000).all():
        raise ValueError("Expected consecutive 10 Hz samples")
    result = []
    for prefix in prefixes:
        soc = df[prefix + "soc"].to_numpy(dtype=float)
        current = df[prefix + "output_current"].to_numpy(dtype=float)
        if not np.isfinite(current).all() or not np.all((soc >= 0) & (soc <= 100)):
            raise ValueError("Invalid pack readings")
        # The BMS reports discrete steps. A change at the left boundary
        # requires an earlier sample, so it cannot be used as a known change.
        steps = np.r_[0., -np.diff(soc)]
        last = np.maximum.accumulate(np.where(steps != 0, np.arange(len(df)), 0))[idx]
        start = np.maximum(last, idx - H)
        amp_sum = np.cumsum(current, dtype=np.float64)
        amp_square = np.cumsum(current**2, dtype=np.float64)
        mean = (amp_sum[idx] - amp_sum[idx-H]) / H
        variance = (amp_square[idx] - amp_square[idx-H]) / H - mean**2
        result.append(np.column_stack([
            (idx - start) / 10, (amp_sum[idx] - amp_sum[start]) / 10,
            np.where(last > idx-H, steps[last], 0), soc[idx-H] - soc[idx],
            (amp_sum[idx] - amp_sum[idx-600]) / 600, mean,
            np.sqrt(np.maximum(variance, 0)), np.mod(soc[idx], 1)
        ]))
    return np.stack(result, axis=1).astype(np.float32)


def samples(df, stride):
    idx = np.arange(H, len(df)-H, stride)
    x = pack_features(df, idx)
    levels = df[[p+"soc" for p in PACKS]].to_numpy(dtype=float)
    np.testing.assert_allclose(levels.mean(axis=1), df.mean_soc_pct, atol=1e-6)
    return x, levels[idx], levels[idx+H]


def predicted_drops(net, x):
    return net(x.reshape(-1, len(FEATURES)), training=False).numpy().reshape(x.shape[:2])


def forecasts(net, x, levels):
    drops = predicted_drops(net, x)
    return np.clip(levels - drops, 0, 100).mean(axis=1)


def forecast(net, history):
    """Online prediction. Consume the last 3001 readings without future targets."""
    df = history.iloc[-H-1:]
    x = pack_features(df, [H])
    levels = df[[p+"soc" for p in PACKS]].iloc[[-1]].to_numpy(dtype=float)
    return float(forecasts(net, x, levels)[0])


def build(x, drop):
    scale = keras.layers.Normalization(mean=x.mean(0), variance=np.maximum(x.var(0), 1e-6))
    net = keras.Sequential([
        keras.Input((len(FEATURES),)), scale,
        keras.layers.Dense(64, activation="relu"),
        keras.layers.Dropout(.15),
        keras.layers.Dense(32, activation="relu"),
        keras.layers.Dense(1, kernel_initializer="zeros",
                           bias_initializer=keras.initializers.Constant(float(np.median(drop))))
    ], name="pack_charge_loss")
    net.compile(optimizer=keras.optimizers.Adam(.001), loss=keras.losses.Huber(delta=.15))
    return net


def scores(actual, predicted, current):
    error = np.asarray(predicted) - actual
    if error.shape != actual.shape or not len(error) or not np.isfinite(error).all():
        raise ValueError("Invalid forecasts")
    low = error[current <= 20]
    return dict(mae=float(np.abs(error).mean()), rmse=float(np.sqrt(np.mean(error**2))),
                bias=float(error.mean()), n=len(error), low_n=len(low),
                low_mae=float(np.abs(low).mean()) if len(low) else None,
                low_max_overestimate=float(low.clip(min=0).max()) if len(low) else None,
                missed_reserve=int(((actual <= 20) & (predicted > 20)).sum()),
                early_return=int(((actual > 20) & (predicted <= 20)).sum()))


def train(epochs=60, out=OUT):
    if epochs < 1:
        raise ValueError("Need at least one epoch")
    out.mkdir(parents=True, exist_ok=True)
    keras.utils.set_random_seed(SEED)
    battery.tf.config.experimental.enable_op_determinism()
    run = battery_table("a")[1]
    cut = int(.8 * len(run))
    tx, start, end = samples(run.iloc[:cut], battery.STRIDE)
    vx, levels, future = samples(run.iloc[cut:], battery.STRIDE)
    x = tx.reshape(-1, len(FEATURES))
    y = (start-end).astype(np.float32).reshape(-1, 1)
    current, actual = levels.mean(1), future.mean(1)
    typical = float(np.median((start-end).mean(1)))
    rng = np.random.default_rng(SEED)
    net = build(x, y)
    best, history, best_epoch = np.inf, [], 0
    for epoch in range(1, epochs+1):
        loss_sum = 0.
        order = rng.permutation(len(x))
        for i in range(0, len(order), 64):
            batch = order[i:i+64]
            net.reset_metrics()
            stats = net.train_on_batch(x[batch], y[batch], return_dict=True)
            loss_sum += float(stats["loss"]) * len(batch)
        score = scores(actual, forecasts(net, vx, levels), current)
        history.append(dict(epoch=epoch, train_huber=loss_sum/len(order),
                            val_mae=score["mae"], val_rmse=score["rmse"]))
        if score["mae"] < best:
            best, best_epoch, weights = score["mae"], epoch, net.get_weights()
        elif epoch - best_epoch >= 10:
            break
    net.set_weights(weights)
    path = out / "battery_candidate.keras"
    net.save(path)
    restored = keras.models.load_model(path, compile=False)
    pred = forecasts(restored, vx, levels)
    np.testing.assert_allclose(forecasts(net, vx, levels), pred, atol=1e-5)
    for i in [0, len(pred)//2, len(pred)-1]:
        anchor = cut + H + i*battery.STRIDE
        np.testing.assert_allclose(forecast(restored, run.iloc[:anchor+1]), pred[i], atol=1e-5)
    report = dict(features=FEATURES, seed=SEED, max_epochs=epochs, best_epoch=best_epoch,
                  train_windows=len(tx), validation_windows=len(vx),
                  selection="lowest validation MAE for average charge, routine A only",
                  median_train_drop=typical, history=history,
                  median_rule=scores(actual, np.clip(current-typical, 0, 100), current),
                  validation=scores(actual, pred, current))
    (out/"battery_validation.json").write_text(json.dumps(report, indent=2, allow_nan=False))
    print("Selected epoch", best_epoch, report["validation"], "median rule", report["median_rule"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--epochs", type=int, default=60)
    train(parser.parse_args().epochs)
