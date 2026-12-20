"""Architecture comparison invariants and virtual survey verification."""
import json
import numpy as np
import pandas as pd
import pytest

from models import architecture_cnn as cnn, architecture_mlp as mlp
from controller.architecture import ArchitectureReplay, selections, weights


def test_cnn_feature_blocks():
    raw=np.arange(480)[None]
    for key,expected in [("two_block",96),("global",64),("multiscale",224),("spatial",480)]:
        assert cnn.select_features(raw,key).shape==(1,expected)
    np.testing.assert_array_equal(cnn.select_features(raw,"global"),raw[:,96:160])


def test_mlp_seed_ranking_and_reserve_warning():
    rows=[dict(name="unit",seed=i,selected={"score":score}) for i,score in enumerate([.25,.1,.2])]
    selected=mlp.summarize(rows)
    assert selected["representative"]==2
    truth=np.array([19.,20.,18.])
    current=np.array([21.,22.,19.])
    good=mlp.risk(truth,current,truth)
    missed=mlp.risk(truth,current,np.array([19.,20.3,18.]))
    assert good["score"]==0 and missed["score"]>1


def test_model_selection_and_checkpoints():
    if not (cnn.OUT/"mlp_selection.json").exists():
        pytest.skip("Train architectures first")
    v,b=selections()
    a=json.loads((cnn.OUT/"cnn_selection.json").read_text())
    m=json.loads((cnn.OUT/"mlp_selection.json").read_text())
    assert v["name"]==max(a["models"],key=lambda r:r["selected"]["score"])["name"]
    assert b["name"]==min(m["models"],key=lambda r:r["average"])["name"]
    for model in a["models"]:
        assert weights(model,"cnn").is_file()
    for g in m["models"]:
        assert sorted(r["seed"] for r in g["runs"])==list(mlp.SEEDS)
        assert mlp.summarize(g["runs"])["representative"]==g["representative"]
        for model in g["runs"]:
            assert weights(model,"mlp").is_file()
    with pytest.raises(ValueError):
        weights(dict(b,sha256="changed"),"mlp")


def test_interactive_matches_validation_selected_pair():
    if not (cnn.OUT/"terrain_predictions.csv").exists():
        pytest.skip("Generate study predictions")
    from controller.survey import Survey
    from demo.simulator import action,panel
    r=ArchitectureReplay()
    image,charge=r.model_names
    df=pd.read_csv(cnn.OUT/"terrain_predictions.csv")
    table=pd.read_csv(cnn.OUT/"battery_predictions.csv")
    for i in (0,111,len(df)-1):
        pred=r.visual(int(r.index[i]))
        assert pred.label==df[image].iloc[i]
        assert pred.confidence==pytest.approx(df[image+"_conf"].iloc[i],abs=1e-5)
    np.testing.assert_allclose(r.forecasts(r.features,r.levels),table[charge],atol=1e-5)
    for early in (False,True):
        drive=Survey(r)
        drive.tour()
        for step in range(1200):
            if early and step==100:
                action(drive,"f")
            drive.tick()
            if step==100:
                assert drive.returning==early and panel(drive).width>0
            assert not drive.hold and not drive.rover.collision and not drive.rover.failure
            if not drive.touring:
                break
        assert drive.rover.docked and not drive.touring and drive.returning==early


def test_matched_architecture_runs():
    if not (cnn.OUT/"episodes.csv").exists():
        pytest.skip("Run architecture survey first")
    df=pd.read_csv(cnn.OUT/"episodes.csv")
    pairs=df[df.policy=="ai"]
    assert len(df)==750 and len(pairs)==600
    assert len(pairs.groupby(["cnn","mlp"]))==12
    assert pairs.groupby(["cnn","mlp"]).seed.nunique().eq(50).all()
    assert df.groupby("seed").initial_charge.nunique().eq(1).all()
    assert df.selected_pair.sum()==50
