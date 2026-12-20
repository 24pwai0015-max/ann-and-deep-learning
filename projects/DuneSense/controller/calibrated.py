"""Optional 2D survey replay using the validated settings and frozen networks."""
from functools import lru_cache
import json
from time import perf_counter

import numpy as np
import pandas as pd

from config import PROCESSED, SEED
from controller.replay import ReplayLayout
from models import calibrate as cal, optimize_battery as packs
from models.terrain import VisionPrediction, VisionPredictor


class CalibratedReplay(ReplayLayout):
    calibrated = True

    def __init__(self):
        settings = json.loads((cal.DEST/"settings.json").read_text())
        if (cal.digest(cal.VISION) != settings["cnn_sha256"]
                or cal.digest(cal.CHARGE) != settings["mlp_sha256"]):
            raise ValueError("Candidate models changed. Run python -m models.calibrate first.")
        self.vision = VisionPredictor(cal.VISION).net
        self.mlp = packs.keras.models.load_model(cal.CHARGE, compile=False)
        self.options = settings["vision"]["selected"]
        self.factor = settings["battery"]["selected"]["factor"]
        self.reserve_margin_pp = settings["battery"]["reserve"]["margin_pp"]
        self.images = np.load(PROCESSED/"terrain.npy", mmap_mode="r", allow_pickle=False)
        split = pd.read_csv(PROCESSED/"terrain.csv", usecols=["split"]).split
        self.index = np.flatnonzero(split == "test")
        if len(split) != len(self.images) or len(self.index) < 96:
            raise ValueError("Inconsistent JPL image manifest")
        run = packs.battery_table("b")[1]
        idx = np.arange(packs.H, len(run)-packs.H, packs.H)
        self.features = packs.pack_features(run, idx)
        self.levels = run[[p+"soc" for p in packs.PACKS]].to_numpy(float)[idx]
        self.charges = self.levels.mean(1)
        self.layout(SEED)

    @lru_cache(maxsize=512)
    def visual(self, patch_id):
        t = perf_counter()
        patch = self.images[patch_id][None]
        scores = cal.vision_scores(self.vision, patch, self.options["mirror"])
        labels, conf = cal.choose(scores, self.options["weight"], self.options["rocks_only"])
        return VisionPrediction(cal.CLASSES[labels[0]], float(conf[0]), (perf_counter()-t)*1000)

    @lru_cache(maxsize=64)
    def projected(self, window_id):
        drops = packs.predicted_drops(self.mlp, self.features[[window_id]])
        return float(cal.charge_prediction(self.levels[[window_id]], drops, self.factor)[0])
