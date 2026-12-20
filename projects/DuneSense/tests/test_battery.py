"""Leakage and inference checks on small in-memory fixtures."""
import numpy as np
import pandas as pd
import pytest

from models.battery import HORIZON, INPUTS, development, evaluate, features, forecast, windows


def readings(n=12001):
    i = np.arange(n, dtype=np.int64)
    df = pd.DataFrame({"bin_epoch_ns": i * 100_000_000})
    for name in INPUTS:
        df[name] = 30.
    df["mean_soc_pct"] = 90 - 2 * i / HORIZON
    return df


def test_raw_ranges_do_not_overlap():
    train, val = development(readings(45000))
    assert train.target_ns.max() < val.origin_ns.min() - 300_000_000_000
    assert (train.target_ns - train.origin_ns == 300_000_000_000).all()


def test_features_have_no_future_information():
    df = readings()
    x = features(df, [HORIZON])
    df.loc[HORIZON+1:, INPUTS] = 5
    pd.testing.assert_frame_equal(features(df, [HORIZON]), x)
    assert windows(df, HORIZON).actual_pct.iloc[0] == 5


def test_reject_history_gaps_and_bad_values():
    df = readings()
    with pytest.raises(ValueError, match="consecutive"):
        features(df.drop(8), [HORIZON])
    df.loc[20, INPUTS[1]] = np.nan
    with pytest.raises(ValueError, match="Invalid telemetry"):
        features(df, [HORIZON])


def test_charge_conversion_and_baselines():
    import tensorflow as tf
    df = readings()

    def constant_drop(x, training):
        return tf.fill([len(x), 1], 2.)

    table = windows(df, HORIZON)
    pred, scores = evaluate(constant_drop, table, 2.)
    assert len(pred) == 3
    assert scores["trend"]["mae"] == scores["mlp"]["mae"] == 0
    assert scores["persistence"]["mae"] == 2.
    assert forecast(constant_drop, df.iloc[:HORIZON+1]) == pred.actual_pct.iloc[0]
    df["mean_soc_pct"] = 1.
    assert forecast(constant_drop, df) == 0.
