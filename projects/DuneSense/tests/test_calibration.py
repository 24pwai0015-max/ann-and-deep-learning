"""Check the optional calibrated survey and its boundary cases."""
from dataclasses import replace

import numpy as np
import pytest

from controller.decision_engine import Evidence, Sensors, decide
from controller.survey import Survey
from models import calibrate as cal
from sim.robot import Rover


def test_sand_adjustment_is_local_and_preserves_raw_confidence():
    scores = np.array([[.25, .05, .7], [.25, .7, .05], [.1, .05, .85]])
    original = scores.copy()
    labels, conf = cal.choose(scores, 3.5, True)
    assert [cal.CLASSES[k] for k in labels] == ["SAND", "SOIL", "ROCKY"]
    np.testing.assert_array_equal(conf, [.25, .7, .85])
    np.testing.assert_array_equal(scores, original)
    with pytest.raises(ValueError):
        cal.choose(scores, float("nan"))


def test_last_ten_points_per_pack_only():
    current = np.array([[12., 15.], [11., 12.], [9., 20.], [1., 10.], [9., 99.]])
    drops = np.array([[2., 3.], [2., 2.], [1., 1.], [2., 2.], [-1., -2.]])
    np.testing.assert_allclose(cal.charge_prediction(current, drops, 2.), [11., 9., 13., 3., 55.])
    np.testing.assert_allclose(cal.charge_prediction(current, drops, 1.),
                               np.clip(current-drops, 0, 100).mean(1))
    with pytest.raises(ValueError):
        cal.charge_prediction(current, drops, 0.)


def test_reserve_margin_only_affects_forecast_based_return():
    s = replace(Sensors.read(Rover()), charge_pct=22., docked=False)
    e = Evidence("SOIL", .9, 22., 20.25, 0, 0, .25)
    for policy in ("ai", "mlp"):
        assert decide(s, e, policy=policy).home
        assert not decide(s, replace(e, forecast=20.251), policy=policy).home
        assert not decide(s, replace(e, reserve_margin_pp=0.), policy=policy).home
        assert decide(s, replace(e, reserve_margin_pp=-1.), policy=policy).limit == 0
        assert decide(replace(s, contact=True), e, policy=policy).limit == 0
    for policy in ("cnn", "sensors"):
        assert not decide(s, e, policy=policy).home
        assert decide(replace(s, charge_pct=20.), e, policy=policy).home


def test_warnings_exclude_already_low_battery():
    count = cal.warnings(np.array([20., 21., 22., 23.]), np.array([18., 20., 20., 21.]),
                         np.array([21., 20.25, 20.5, 20.1]), .25)
    assert count == dict(margin_pp=.25, crossing_windows=2, early=1, missed=1)


def test_calibrated_replay_route_and_reserve():
    if not (cal.DEST/"settings.json").exists():
        pytest.skip("Run models.calibrate to create survey settings")
    from controller.calibrated import CalibratedReplay
    from demo.simulator import action, panel
    replay = CalibratedReplay()
    for early in (False, True):
        drive = Survey(replay)
        drive.tour()
        for i in range(1200):
            if i == 100 and early:
                action(drive, "f")
            drive.tick()
            if i == 100:
                assert drive.evidence.reserve_margin_pp == replay.reserve_margin_pp
                assert drive.returning == early
                assert panel(drive).width > 0
            assert not drive.hold and not drive.rover.collision and not drive.rover.failure
            if not drive.touring:
                break
        assert not drive.touring and drive.rover.docked and drive.returning == early
