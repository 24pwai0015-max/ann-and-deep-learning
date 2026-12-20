"""Forecast reported battery charge five minutes ahead from one RoboBATT history."""
import json
import os
import sys
from time import perf_counter

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
os.environ.setdefault("TF_NUM_INTRAOP_THREADS", "2")
os.environ.setdefault("TF_NUM_INTEROP_THREADS", "1")
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "-1")

import numpy as np
import pandas as pd
import tensorflow as tf
from tensorflow import keras

from analytics.health_audit import battery_table
from config import CHARTS, METRICS, MODELS, PROCESSED, SEED, prepare_directories

HORIZON = 3000  # 300 seconds at 10 Hz
STRIDE = 100    # Training/validation anchors every ten seconds
INPUTS = ["mean_soc_pct", "mean_pack_voltage_V", "total_output_current_A",
          "pack0.battery_bms_temperature", "pack1.battery_bms_temperature"]
FEATURES = ["charge_pct", "voltage_v", "current_60s_a", "current_300s_a",
            "current_sd_300s_a", "pack_temp_c", "voltage_change_v", "previous_drop_pp"]
METHODS = ["persistence", "trend", "median_drop", "mlp"]


def features(df, anchors):
    """Use strictly trailing statistics, shared by training and inference."""
    if len(df) < HORIZON + 1 or not df.bin_epoch_ns.diff().iloc[1:].eq(100_000_000).all():
        raise ValueError("Require five minutes of consecutive 10 Hz observations")
    if np.min(anchors) < HORIZON or np.max(anchors) >= len(df):
        raise ValueError("Anchor outside available history")
    if not np.isfinite(df[INPUTS].to_numpy()).all() or not df.mean_soc_pct.between(0, 100).all():
        raise ValueError("Invalid telemetry")
    soc, volts, amps, t0, t1 = (df[col] for col in INPUTS)
    # DECISION: End rolling windows at forecast time. Never backfill across gaps.
    values = [soc, volts, amps.rolling(600).mean(), amps.rolling(HORIZON).mean(),
              amps.rolling(HORIZON).std(ddof=0), (t0 + t1) / 2, volts.diff(HORIZON),
              soc.shift(HORIZON) - soc]
    x = np.column_stack([v.to_numpy()[anchors] for v in values])
    if not np.isfinite(x).all():
        raise ValueError("Invalid features")
    return pd.DataFrame(x, columns=FEATURES)


def windows(df, stride):
    anchors = np.arange(HORIZON, len(df) - HORIZON, stride)
    if not len(anchors):
        raise ValueError("Need both history and forecast horizon")
    result = features(df, anchors)
    result["origin_ns"] = df.bin_epoch_ns.to_numpy()[anchors]
    result["target_ns"] = df.bin_epoch_ns.to_numpy()[anchors + HORIZON]
    result["actual_pct"] = df.mean_soc_pct.to_numpy()[anchors + HORIZON]
    return result


def development(df):
    # DECISION: Partition the raw time series first. This leaves at least ten
    # minutes between train and validation origins and no shared input/target rows.
    cut = int(len(df) * .8)
    return windows(df.iloc[:cut], STRIDE), windows(df.iloc[cut:], STRIDE)


def matrix(table):
    return table[FEATURES].to_numpy(dtype=np.float32)


def network(train):
    x = matrix(train)
    drop = train.charge_pct - train.actual_pct
    # DECISION: Save training-only normalization in the model for identical inference.
    normalize = keras.layers.Normalization(mean=x.mean(0), variance=x.var(0))
    net = keras.Sequential([
        keras.Input((len(FEATURES),)), normalize,
        keras.layers.Dense(64, activation="relu"),
        keras.layers.Dropout(.2),
        keras.layers.Dense(32, activation="relu"),
        keras.layers.Dense(1, kernel_initializer="zeros",
                           bias_initializer=keras.initializers.Constant(float(drop.mean()))),
    ], name="charge_drop_5min")
    net.compile(optimizer=keras.optimizers.Adam(.001), loss=keras.losses.Huber(delta=.3))
    return net


def predict(net, table):
    drop = net(matrix(table), training=False).numpy().ravel()
    return np.clip(table.charge_pct.to_numpy() - drop, 0, 100)


def forecast(net, history):
    """Return BMS charge percentage five minutes after the latest observation."""
    block = history.iloc[-HORIZON-1:]
    return float(predict(net, features(block, [len(block) - 1]))[0])


def fit(train, val):
    net = network(train)
    rng = np.random.default_rng(SEED)
    x = matrix(train)
    y = (train.charge_pct - train.actual_pct).to_numpy(dtype=np.float32)[:, None]
    best, best_epoch, curve = np.inf, 0, []
    for epoch in range(1, 81):
        order = rng.permutation(len(train))
        for i in range(0, len(order), 32):
            batch = order[i:i + 32]
            net.train_on_batch(x[batch], y[batch])
        mae = float(np.mean(np.abs(predict(net, val) - val.actual_pct.to_numpy())))
        curve.append(mae)
        if mae < best:
            best, best_epoch, weights = mae, epoch, net.get_weights()
        elif epoch - best_epoch >= 10:
            break
    if not np.isfinite(best):
        raise ValueError("Training failed")
    net.set_weights(weights)
    return net, best_epoch, curve


def evaluate(net, table, typical):
    predictions = table[["origin_ns", "target_ns", "charge_pct", "actual_pct"]].copy()
    predictions["persistence"] = table.charge_pct
    predictions["trend"] = (table.charge_pct - table.previous_drop_pp).clip(0, 100)
    predictions["median_drop"] = (table.charge_pct - typical).clip(0, 100)
    predictions["mlp"] = predict(net, table)
    metrics = {}
    for method in METHODS:
        err = predictions[method].to_numpy() - predictions.actual_pct.to_numpy()
        metrics[method] = dict(mae=float(np.abs(err).mean()), rmse=float(np.sqrt((err**2).mean())),
                               bias=float(err.mean()), max_abs_error=float(np.abs(err).max()))
    return predictions, metrics


def chart(predictions, metrics):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, (left, right) = plt.subplots(1, 2, figsize=(11, 4), layout="constrained",
                                     gridspec_kw={"width_ratios": [1.65, 1]})
    mins = (predictions.target_ns - predictions.origin_ns.iloc[0]) / 60e9
    left.axhline(0, color="#82949a", lw=1)
    for method, label, color in [("trend", "Recent trend", "#9c82c9"), ("mlp", "MLP", "#007971")]:
        left.plot(mins, predictions[method] - predictions.actual_pct, label=label, color=color)
    left.legend(frameon=False, ncols=2, loc="upper left")
    left.set(xlabel="Minutes after first forecast", ylabel="Prediction minus reported charge (pp)",
             title="Five-minute forecast errors")
    left.margins(y=.22)
    means = [metrics[m]["mae"] for m in METHODS]
    bars = right.barh(["Unchanged", "Recent trend", "Median drop", "MLP"], means,
                      color=["#9caebc", "#9c82c9", "#5483a5", "#007971"])
    right.bar_label(bars, fmt="%.3f", padding=4)
    right.set(xlim=(0, max(means)*1.25), xlabel="Percentage points (pp)",
              title="Mean absolute error")
    right.invert_yaxis()
    for ax in (left, right):
        ax.spines[["right", "top"]].set_visible(False)
    fig.suptitle(f"DuneSense   |   RoboBATT routine B   •   {len(predictions)} forecasts")
    fig.savefig(CHARTS / "battery.png", dpi=200)
    plt.close(fig)


def main():
    prepare_directories()
    keras.utils.set_random_seed(SEED)
    tf.config.experimental.enable_op_determinism()
    train, val = development(battery_table("a")[1])
    typical = float((train.charge_pct - train.actual_pct).median())
    start = perf_counter()
    net, selected, history = fit(train, val)
    elapsed = perf_counter() - start
    path = MODELS / "battery.keras"
    net.save(path)
    saved = keras.models.load_model(path, compile=False)
    np.testing.assert_allclose(predict(net, val), predict(saved, val), rtol=0, atol=1e-5)
    # DECISION: After selection, score B on exactly the audit's five-minute grid.
    run_b = battery_table("b")[1]
    test = windows(run_b, HORIZON)
    predictions, metrics = evaluate(saved, test, typical)
    latencies = []
    for i, expected in enumerate(predictions.mlp, 1):
        start = perf_counter()
        actual = forecast(saved, run_b.iloc[:i * HORIZON + 1])
        latencies.append(1000 * (perf_counter() - start))
        np.testing.assert_allclose(actual, expected, atol=1e-4, rtol=0)
    for name, table in (("train_a", train), ("validation_a", val), ("test_b", test)):
        table.to_csv(PROCESSED / f"battery_{name}.csv", index=False)
    predictions.to_csv(METRICS / "battery_predictions.csv", index=False)
    report = dict(source="https://doi.org/10.5281/zenodo.21853137", seed=SEED,
                  versions=dict(python=sys.version, numpy=np.__version__, pandas=pd.__version__,
                                tensorflow=tf.__version__, keras=keras.__version__),
                  train_a=len(train), validation_a=len(val), test_b=len(test), features=FEATURES,
                  history_s=300, horizon_s=300, train_validation_stride_s=10, test_stride_s=300,
                  selected_epoch=selected, validation_mae=history, median_train_drop_pp=typical,
                  training_seconds=elapsed, median_forecast_ms=float(np.median(latencies)),
                  p95_forecast_ms=float(np.percentile(latencies, 95)),
                  reload_and_online_parity=True, test_percentage_points=metrics)
    (METRICS / "battery.json").write_text(json.dumps(report, indent=2, allow_nan=False))
    print(json.dumps(report, indent=2))
    chart(predictions, metrics)


if __name__ == "__main__":
    main()
