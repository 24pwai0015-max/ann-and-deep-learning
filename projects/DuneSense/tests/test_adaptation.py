"""Verify split isolation, feature units and saved experimental candidates."""
import json
import numpy as np
import pandas as pd
import pytest
from PIL import Image

from models import adapt_battery as bat, adapt_terrain as vis
from models.context import cal


def test_every_trip_scored_once_and_never_seen_in_its_fold():
    trips = [f"T{i}" for i in range(64)]
    seen = []
    for tr,val,te in bat.folds(trips):
        assert not set(tr)&set(val) and not set(te)&(set(tr)|set(val))
        assert set(tr+val+te)==set(trips)
        seen.extend(te)
    assert sorted(seen)==sorted(trips)


def test_c_rate_is_capacity_normalized_and_discharge_positive():
    charge = np.linspace(80,75,bat.H+1)
    amps = np.full(bat.H+1, 36.)
    x = bat.features(amps,charge,60)
    np.testing.assert_allclose(x,bat.features(amps*17/60,charge,17),atol=1e-6)
    assert x[1]==5 and x[-1]==pytest.approx(5)
    with pytest.raises(ValueError):
        bat.features(amps,charge,0)
    with pytest.raises(ValueError):
        bat.features(amps[:-1],charge[:-1],60)


def test_field_geometry():
    image = Image.fromarray(np.random.default_rng(45).integers(0,256,(224,224,3),dtype=np.uint8))
    grid = vis.field_grid(image)
    expected = image.crop((80,144,144,208)).resize((32,32),Image.Resampling.BOX)
    np.testing.assert_array_equal(expected,grid[2,1])
    with pytest.raises(ValueError):
        vis.field_grid(image.resize((120,120)))


def test_adaptation_evaluation_artifacts():
    if not all((vis.OUT/name).exists() for name in ("battery.json","terrain.json")):
        pytest.skip("Run both adaptation experiments first")
    meta = pd.read_csv(vis.OUT/"sources.csv")
    assert meta.sha256.is_unique and meta.groupby("group").split.nunique().eq(1).all()
    assert meta.loc[meta.source=="field"].groupby(["label","split"]).size().eq(48).all()
    results = pd.read_csv(bat.OUT/"trips.csv")
    report = json.loads((bat.OUT/"battery.json").read_text())
    assert not results.duplicated(["trip","second"]).any()
    assert results.trip.nunique()==report["trips"]
    for i,fold in enumerate(report["folds"]):
        assert set(results.loc[results.fold==i,"trip"])==set(fold["test"])
        assert not set(fold["test"]) & set(fold["train"]+fold["validation"])
    assert np.isclose((results.adapted-results.actual).abs().mean(),report["metrics"]["adapted"]["mae"])
    for name,model in [("battery","vehicle_60ah"),("terrain","terrain_multi")]:
        report = json.loads((vis.OUT/f"{name}.json").read_text())
        assert cal.digest(vis.OUT/f"{model}.keras")==report["model_sha256"]
