"""Model replay and control tests. Model-dependent checks need local artifacts."""
from dataclasses import replace

import pytest

from config import MODELS, PROCESSED
from controller.decision_engine import Evidence, Sensors, decide
from controller.survey import Survey
from demo.simulator import action
from sim.robot import Rover

CLEAR = Sensors.read(Rover())
SOIL = Evidence("SOIL", .9, 85, 83, 3, 1)


def test_terrain_modulates_wheels():
    normal = decide(CLEAR, SOIL)
    assert 0 < decide(CLEAR, replace(SOIL, terrain="ROCKY")).limit < normal.limit
    assert 0 < decide(CLEAR, replace(SOIL, terrain="SAND")).limit < normal.limit
    assert decide(CLEAR, replace(SOIL, confidence=.45)).limit < normal.limit


@pytest.mark.parametrize("changed", [
    {"contact": True}, {"voltage": 8.8}, {"charge_pct": 3},
    {"current": 4., "wheel_speed": 3.}, {"ranges": (50.,)*3 + (3.,) + (50.,)*3},
    {"ranges": (float("nan"),)*7},
])
def test_physical_stop_overrides_forecast(changed):
    assert decide(replace(CLEAR, **changed), replace(SOIL, forecast=11.)).limit == 0


def test_invalid_predictions_are_rejected():
    assert decide(CLEAR, None).limit == 0
    assert decide(CLEAR, replace(SOIL, forecast=float("nan"))).limit == 0
    assert decide(CLEAR, replace(SOIL, terrain="UNKNOWN")).limit == 0
    assert decide(CLEAR, SOIL, stop=True).limit == 0


def test_forecast_can_request_return_before_physical_threshold():
    sensor = replace(CLEAR, charge_pct=21.)
    estimate = replace(SOIL, source_charge=21., forecast=19.)
    assert decide(sensor, estimate).home
    assert not decide(sensor, estimate, policy="sensors").home
    assert not decide(sensor, replace(estimate, forecast=20.1)).home
    assert decide(sensor, SOIL, returning=True).home
    assert decide(replace(sensor, docked=True), estimate).limit == 0


@pytest.fixture(scope="module")
def replay():
    for path in [MODELS / "terrain.keras", MODELS / "battery.keras", PROCESSED / "terrain.npy",
                 PROCESSED / "terrain.csv", PROCESSED / "battery_test_b.csv"]:
        if not path.exists():
            pytest.skip(f"Missing local artifact {path}")
    from controller.replay import ModelReplay
    return ModelReplay()


def test_saved_models_drive_full_route_and_forecast_return(replay):
    assert "actual_pct" not in replay.windows.columns
    for reserve in (False, True):
        drive = Survey(replay)
        drive.tour()
        decisions = set()
        for tick in range(1200):
            if reserve and tick == 100:
                action(drive, "f")
            drive.tick()
            decisions.add(drive.decision.reason)
            assert not drive.rover.collision and not drive.rover.failure and not drive.hold
            if reserve and tick == 100:
                assert drive.rover.charge > .20 and drive.evidence.forecast <= 20
                assert drive.returning
            if not drive.touring:
                break
        assert drive.rover.charging and drive.returning == reserve
        if not reserve:
            assert {"Follow route", "Slow for rocks"} <= decisions


def test_fault_stops_and_reset_clears_replay(replay):
    drive = Survey(replay)
    drive.tour()
    action(drive, "m")
    for _ in range(10):
        drive.tick()
    assert drive.hold and drive.rover.speed == 0 and not drive.rover.failure
    action(drive, "h")
    drive.tick()
    assert not drive.hold and drive.rover.speed > 0
    action(drive, "reset")
    assert drive.evidence is None and not drive.touring
