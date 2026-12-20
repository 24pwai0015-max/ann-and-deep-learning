"""Real input replay for the simulation. No training, annotation or future targets."""
from functools import lru_cache
from math import cos, sin

import numpy as np
import pandas as pd

from config import MODELS, PROCESSED, SEED
from controller.decision_engine import Evidence
from models import battery, terrain

CELL_SIZE = 50


class ReplayLayout:
    """Use the same tile and charge matching for live and precomputed predictions."""

    reserve_margin_pp = 0.

    def layout(self, seed):
        self.tiles = np.random.default_rng(seed).choice(self.index, (8, 12), replace=False)

    def sample(self, bot):
        x = int((bot.x + 18*cos(bot.theta)) // CELL_SIZE)
        y = int((bot.y + 18*sin(bot.theta)) // CELL_SIZE)
        patch_id = int(self.tiles[min(7, max(0, y)), min(11, max(0, x))])
        window_id = int(np.argmin(abs(self.charges - bot.charge*100)))
        vision = self.visual(patch_id)
        return Evidence(vision.label, vision.confidence, float(self.charges[window_id]),
                        self.projected(window_id), patch_id, window_id, self.reserve_margin_pp)


class ModelReplay(ReplayLayout):
    """Assign field photos to tiles and select a battery example by charge level."""

    def __init__(self):
        self.vision = terrain.VisionPredictor(MODELS / "terrain.keras")
        self.mlp = battery.keras.models.load_model(MODELS / "battery.keras", compile=False)
        self.images = np.load(PROCESSED / "terrain.npy", mmap_mode="r", allow_pickle=False)
        split = pd.read_csv(PROCESSED / "terrain.csv", usecols=["split"]).split
        self.index = np.flatnonzero(split == "test")
        if len(split) != len(self.images) or len(self.index) < 96:
            raise ValueError("Inconsistent JPL image manifest")
        # DECISION: Read only past-facing model features. Never use the target columns.
        self.windows = pd.read_csv(PROCESSED / "battery_test_b.csv", usecols=battery.FEATURES)
        if self.windows.empty or not np.isfinite(self.windows.to_numpy()).all():
            raise ValueError("Invalid battery replay")
        self.charges = self.windows.charge_pct.to_numpy()
        self.layout(SEED)

    @lru_cache(maxsize=512)
    def visual(self, patch_id):
        return self.vision.predict(self.images[patch_id])

    @lru_cache(maxsize=64)
    def projected(self, window_id):
        return float(battery.predict(self.mlp, self.windows.iloc[[window_id]])[0])

