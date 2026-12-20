"""On-demand model inference for the 2D survey, with per-patch and per-window caches."""
from functools import lru_cache
import json
from time import perf_counter

import numpy as np
import pandas as pd

from config import PROCESSED, SEED
from controller.replay import ReplayLayout
from models import virtual_battery as health, virtual_terrain as vision
from models.context import cal, OUT as GRIDS, terrain
from models.optimize_battery import PACKS, H, battery_table, pack_features

OUT = vision.OUT


def checked_settings():
    cfg = json.loads((OUT/"terrain_validation.json").read_text())
    b = json.loads((OUT/"battery_validation.json").read_text())
    if (cfg["sha256"]!=cal.digest(vision.CNN) or b["sha256"]!=cal.digest(health.NET)
            or b["prior_sha256"]!=cal.digest(cal.CHARGE)):
        raise ValueError("Changed model files. Rebuild the optimized survey.")
    return cfg["selected"],b["selected"]


class OptimizedReplay(ReplayLayout):
    optimized = True
    reserve_margin_pp = .25

    def _load_models(self):
        self.setting,self.forecast_setting = checked_settings()
        self.cnn = terrain.VisionPredictor(vision.CNN).net
        if self.forecast_setting["weight"]<1:
            self.mlp = health.keras.models.load_model(cal.CHARGE,compile=False)
        if self.forecast_setting["weight"]>0:
            self.updates = health.keras.models.load_model(health.NET,compile=False)

    def __init__(self):
        self._load_models()
        self.images = np.load(PROCESSED/"terrain.npy",mmap_mode="r",allow_pickle=False)
        rows = pd.read_csv(PROCESSED/"terrain.csv",usecols=["frame","split","x","y"])
        self.index = np.flatnonzero(rows.split=="test")
        sub = rows.iloc[self.index]
        with np.load(GRIDS/"test.npz",allow_pickle=False) as grid:
            pixels = grid["pixels"]
            frames = pd.Index(grid["names"]).get_indexer(sub.frame)
        xy = (frames,(sub.y.to_numpy()-12)//64,(sub.x.to_numpy()-16)//64)
        if (np.any(frames<0) or len(self.index)<96 or not np.array_equal(pixels[xy],self.images[self.index])):
            raise ValueError("Test frame layout mismatch")
        self.cells = dict(zip(self.index,zip(*xy)))
        self.pixels = pixels
        run = battery_table("b")[1]
        idx = np.arange(H,len(run)-H,H)
        self.features = pack_features(run,idx)
        self.levels = run[[p+"soc" for p in PACKS]].to_numpy(float)[idx]
        self.charges = self.levels.mean(1)
        self.layout(SEED)

    @lru_cache(maxsize=512)
    def visual(self, patch_id):
        start = perf_counter()
        f,y,x = self.cells[patch_id]
        r = self.setting["radius"]
        top,left = max(0,y-r),max(0,x-r)
        crop = self.pixels[f,top:y+r+1,left:x+r+1]
        i = (y-top)*crop.shape[1]+x-left
        batch = crop.reshape(-1,32,32,3)
        p = self.cnn(np.concatenate([batch,batch[:,:,::-1,:]]),training=False).numpy()
        p = p.reshape(2,len(batch),3).mean(0)
        center = p[i].astype(float)
        nearby = np.delete(p,i,axis=0).mean(axis=0,dtype=float)
        mixed = center + self.setting["mix"]*(nearby-center)
        label,conf = cal.choose(mixed[None],self.setting["weight"],self.setting["rocks_only"])
        return terrain.VisionPrediction(cal.CLASSES[label[0]],float(conf[0]),1000*(perf_counter()-start))

    def forecasts(self,features,levels):
        cfg = self.forecast_setting
        if cfg["weight"]==1:
            return health.predict(self.updates,features,levels,cfg["mode"])
        prior = health.original(self.mlp,features,levels)
        if cfg["weight"]==0:
            return prior
        new = health.predict(self.updates,features,levels,cfg["mode"])
        return health.combine(prior,new,cfg["weight"])

    @lru_cache(maxsize=64)
    def projected(self,window_id):
        return float(self.forecasts(self.features[[window_id]],self.levels[[window_id]])[0])
