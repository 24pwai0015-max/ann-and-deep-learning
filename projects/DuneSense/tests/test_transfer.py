"""Frame isolation, real crop parity and external single-pack forecast boundaries."""
import numpy as np
import pandas as pd
import pytest
from PIL import Image

from analytics.vehicle_transfer import windows, H
from analytics.soil_transfer import center
from analytics.context_study import decision
from models.context import grid, neighborhood, SHAPE
from models import optimize_battery as packs


def test_neighbors_exclude_center_other_photos_and_padding():
    maps = np.zeros((2,*SHAPE,3))
    maps[1] = 5
    maps[0,0,0] = 9
    maps[0,0,1] = 3
    seen = neighborhood(maps, 1)
    np.testing.assert_allclose(seen[0,0,0], 1.)
    np.testing.assert_allclose(seen[0,0,1], 9./5)
    np.testing.assert_allclose(seen[1], 5.)
    np.testing.assert_allclose(neighborhood(maps, 2)[0,0,0], 3./8)
    with pytest.raises(ValueError):
        neighborhood(maps, 0)


def test_grid_cell_uses_original_crop_geometry():
    image = Image.fromarray(np.random.default_rng(17).integers(0,256,(600,800,3),dtype=np.uint8))
    cells = grid(image)
    assert cells.shape == (9,12,32,32,3)
    for i,j in [(0,0),(4,3),(8,11)]:
        x,y = 16+j*64,12+i*64
        crop = image.crop((x,y,x+64,y+64)).resize((32,32),Image.Resampling.BOX)
        np.testing.assert_array_equal(cells[i,j], np.asarray(crop))
    with pytest.raises(ValueError):
        grid(image.resize((400,300)))


def test_lab_crops_exclude_labels_and_context_stays_in_frame():
    raw = np.zeros((600,800,3), dtype=np.uint8)
    raw[172:428,208:592] = 200
    cells = center(Image.fromarray(raw))
    assert cells.shape == (4,6,32,32,3) and np.all(cells == 200)
    scores = np.zeros((2,4,6,3))
    scores[0,:,:,0] = 1.
    scores[1,:,:,2] = 1.
    labels, conf = decision(scores, dict(radius=2,mix=.6,weight=2.,rocks_only=True))
    np.testing.assert_array_equal(labels, np.repeat([0,2],24))
    np.testing.assert_allclose(conf,1.)


def trip():
    n = 2*H+1
    return pd.DataFrame(dict(t=np.arange(n)/10, amps=-3., soc=np.linspace(90,88,n)))


def test_external_windows_cannot_see_future_currents_or_charge():
    data = trip()
    i,x,past,now,end = next(windows(data))
    assert i == H and past == 90. and now == 89. and end == 88.
    assert x.shape == (len(packs.FEATURES),)
    assert x[4] == x[5] == 3.
    data.loc[H+1:,"amps"] = 180.
    data.loc[H+1:,"soc"] = 89.
    _,changed,_,_,new_end = next(windows(data))
    np.testing.assert_array_equal(changed,x)
    assert new_end == 89.


@pytest.mark.parametrize("field,value", [("amps", float("nan")), ("soc", 0.), ("t", 12.)])
def test_external_windows_reject_missing_or_corrupted_samples(field,value):
    data = trip()
    data.loc[1234,field] = value
    assert list(windows(data)) == []
