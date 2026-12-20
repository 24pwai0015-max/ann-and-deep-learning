"""Check paired-trial accounting without requiring trained weights."""
import pandas as pd
import pytest

from config import SEED
from controller.evaluate import CASES, POLICIES, summarize


@pytest.fixture
def runs():
    return pd.DataFrame([
        dict(seed=SEED+i, policy=policy, case=CASES[i % len(CASES)], event_tick=-1,
             x0=100., y0=110., heading0=0., initial_charge=.75,
             duration_s=.1, last_decision="Obstacle ahead", actions='{"Obstacle ahead": 2}',
             outcome="hold", collision=False, peak_current_a=.18)
        for i in range(50) for policy in POLICIES
    ])


def test_protective_holds_are_not_docked(runs):
    result = summarize(runs)
    assert result.hold.eq(50).all()
    assert result.docked.eq(0).all()


def test_bad_pairs_are_rejected(runs):
    with pytest.raises(ValueError, match="matched scenarios"):
        summarize(pd.concat([runs, runs.iloc[[0]]]))
    runs.loc[0, "event_tick"] = 8
    with pytest.raises(ValueError, match="event_tick"):
        summarize(runs)


def test_invalid_tick_count_is_rejected(runs):
    runs.loc[0, "duration_s"] = .15
    with pytest.raises(ValueError, match="decision log"):
        summarize(runs)
