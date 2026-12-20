"""Check the virtual survey's predictors, observation boundaries and replay."""
import json
import numpy as np
import pandas as pd
import pytest

from models import virtual_battery as bat
from models.virtual_terrain import OUT


def test_charge_decoder_follows_each_pack_independently():
    values = np.array([[100.,96.],[10.8,7.6],[2.,0.]])
    state = bat.ladder(values)
    np.testing.assert_allclose(state[0,0], [100,97.6,96,94.8])
    np.testing.assert_allclose(state[1,0], [10.8,10,7.6,6])
    np.testing.assert_allclose(state[1,1], [7.6,6,3.6,2])
    np.testing.assert_allclose(state[2,0], [2,0,0,0])
    assert (np.diff(state,axis=2)<=0).all()
    with pytest.raises(ValueError):
        bat.ladder(np.array([[0.,np.nan]]))


def test_training_updates_exclude_origin_include_last_tick():
    h=bat.H
    x=np.full((2*h+1,2),50.)
    x[h:,0]-=1
    x[h+1:,1]-=1
    x[-1,:]-=1
    df=pd.DataFrame(x,columns=[p+"soc" for p in bat.packs.PACKS])
    np.testing.assert_array_equal(bat.update_targets(df,100),[1,2])


def test_feature_order_and_blend_limits():
    x=np.zeros((2,2,8),np.float32)
    x[:,:,2]=2.4
    x[:,:,3]=3.2
    features=bat.features(x)
    np.testing.assert_array_equal(features[:,-1],[0,1,0,1])
    np.testing.assert_allclose(features[:,2],1.2)
    np.testing.assert_allclose(x[:,:,2],2.4)
    with pytest.raises(ValueError):
        bat.combine(x,x,1.2)


def test_model_replay_and_forecast_return():
    if not (OUT/"metrics.json").exists():
        pytest.skip("Generate virtual survey artifacts")
    from controller.optimized import OptimizedReplay
    from controller.survey import Survey
    from demo.simulator import action, panel
    r=OptimizedReplay()
    rows=pd.read_csv(OUT/"vision.csv")
    for j in [0,1,len(rows)//2,len(rows)-1]:
        p=r.visual(int(r.index[j]))
        assert p.label==rows.predicted.iloc[j]
        assert p.confidence==pytest.approx(rows.confidence.iloc[j],abs=1e-5)
    expected=pd.read_csv(OUT/"charge_step_300s.csv")
    np.testing.assert_allclose(r.forecasts(r.features,r.levels),expected.optimized,atol=1e-5)
    for early in [False,True]:
        drive=Survey(r)
        drive.tour()
        for i in range(1200):
            if early and i==100:
                action(drive,"f")
            drive.tick()
            assert not drive.hold and not drive.rover.collision and not drive.rover.failure
            if i==100:
                assert drive.returning==early
                assert panel(drive).width>0
            if not drive.touring:
                break
        assert drive.rover.docked and drive.returning==early and not drive.touring


def test_saved_virtual_scenarios():
    if not (OUT/"episodes.csv").exists():
        pytest.skip("Run analytics.virtual_study to regenerate simulation")
    from controller.evaluate import summarize
    from controller.ablation import POLICIES
    episodes=pd.read_csv(OUT/"episodes.csv")
    summary=summarize(episodes,POLICIES)
    assert len(episodes)==200 and summary.runs.eq(50).all()
    assert not episodes.collision.any()
    assert episodes.groupby("seed").outcome.nunique().eq(1).all()
