"""Regression checks for the isolated candidate models."""
import numpy as np
import pandas as pd
import pytest

from analytics.compare_models import paired_f1
from models import optimize_battery as packs
from models.optimize_terrain import epoch_indices


def readings():
    t = np.arange(3 * packs.H + 1)
    frame = pd.DataFrame({"bin_epoch_ns": t * 100_000_000})
    for i, p in enumerate(packs.PACKS):
        frame[p+"soc"] = 90.0 - np.floor(t / (1500+200*i))
        frame[p+"output_current"] = 3.0 + i + np.sin(t/100)
    frame["mean_soc_pct"] = frame[[p+"soc" for p in packs.PACKS]].mean(axis=1)
    return frame


def test_past_only_and_online_feature_equivalence():
    data = readings()
    k = 2 * packs.H
    ref = packs.pack_features(data, [k])
    short = packs.pack_features(data.iloc[k-packs.H:k+1], [packs.H])
    np.testing.assert_allclose(ref, short, atol=1e-6)
    data.loc[k+1:, packs.PACKS[1]+"soc"] = 0
    data.loc[:k-packs.H-1, packs.PACKS[0]+"soc"] = 22
    np.testing.assert_array_equal(ref, packs.pack_features(data, [k]))
    assert ref[0, 0, 0] == 0
    assert ref[0, 1, 0] == 90


def test_unchanged_soc_and_malformed_data():
    data = readings()
    data[packs.PACKS[0]+"soc"] = 50.
    x = packs.pack_features(data, [packs.H])
    assert x[0, 0, 0] == 300 and x[0, 0, 2] == 0
    with pytest.raises(ValueError, match="consecutive"):
        packs.pack_features(data.drop(1), [packs.H])
    data.loc[10, packs.PACKS[0]+"output_current"] = np.inf
    with pytest.raises(ValueError, match="Invalid pack"):
        packs.pack_features(data, [packs.H])


def test_horizon_and_charge_metrics():
    data = readings()
    x, levels, targets = packs.samples(data, packs.H)
    assert x.shape == (2, 2, 8)
    np.testing.assert_allclose(targets[0], levels[1])
    result = packs.scores(np.array([20., 22., 17.]), np.array([21., 20., 19.]), np.array([22., 24., 19.]))
    assert result["missed_reserve"] == result["early_return"] == result["low_n"] == 1
    assert result["low_max_overestimate"] == 2.


def test_sampler_is_repeatable_and_partly_rebalances():
    labels = np.repeat([0, 1, 2], [100, 400, 900])
    a = epoch_indices(labels, np.random.default_rng(2), 600)
    np.testing.assert_array_equal(a, epoch_indices(labels, np.random.default_rng(2), 600))
    np.testing.assert_array_equal(np.bincount(labels[a]), [100, 200, 300])
    with pytest.raises(ValueError):
        epoch_indices(labels[:500], np.random.default_rng(2))


def test_same_predictions_give_zero_paired_difference():
    rows = pd.DataFrame({"frame": ["a", "b", "b"], "label": ["SAND", "SOIL", "ROCKY"]})
    rows["original"] = rows["candidate"] = rows.label
    assert paired_f1(rows, 50)["candidate_minus_original_95pct"] == [0., 0.]


def test_single_model_controllers_ignore_the_disabled_output():
    from dataclasses import replace
    from controller.decision_engine import Evidence, Sensors, decide
    from sim.robot import Rover
    s = Sensors.read(Rover())
    e = Evidence("ROCKY", .9, 21., 19., 0, 0)
    assert decide(s, e, policy="sensors").limit == .72
    assert decide(s, e, policy="cnn").limit == .42
    assert decide(s, replace(e, forecast=float("nan")), policy="cnn").limit == .42
    assert decide(s, e, policy="mlp").home
    assert decide(s, e, policy="ai").home
    assert decide(s, replace(e, terrain="UNKNOWN", forecast=80.), policy="mlp").limit == .72
    for policy in ("cnn", "mlp", "ai"):
        assert decide(s, None, policy=policy).limit == 0
        assert decide(replace(s, contact=True), e, policy=policy).limit == 0
        assert decide(replace(s, charge_pct=19.), e, policy=policy).home


def test_four_configurations_match_and_use_only_predictions():
    from controller.ablation import CandidateReplay, POLICIES, OUT
    from controller.evaluate import summarize
    if not (OUT/"controller_episodes.csv").is_file():
        pytest.skip("Run controller.ablation for local replay results")
    replay = CandidateReplay()
    assert not hasattr(replay, "actual_pct")
    log = pd.read_csv(OUT/"controller_episodes.csv")
    assert len(log) == 200 and log.energy_wh.ge(0).all()
    assert summarize(log, POLICIES).runs.eq(50).all()
    with pytest.raises(ValueError):
        summarize(log.iloc[1:], POLICIES)
