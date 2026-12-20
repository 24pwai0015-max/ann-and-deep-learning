"""Smoke tests for the local project setup. No data collection or training."""

import unittest
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

import config


class SetupTests(unittest.TestCase):
    def test_local_storage(self):
        root = Path(__file__).resolve().parents[1]
        self.assertEqual(config.ROOT, root)
        for path in (config.RAW, config.PROCESSED, config.MODELS, config.METRICS, config.CHARTS):
            with self.subTest(path=path):
                self.assertTrue(path.resolve().is_relative_to(root))
                self.assertTrue(path.is_dir())

    def test_rgb_round_trip(self):
        width, height = config.CAMERA_SIZE
        rng = np.random.default_rng(config.SEED)
        pixels = rng.integers(0, 256, size=(height, width, 3), dtype=np.uint8)
        frame = Image.fromarray(pixels)
        self.assertEqual(frame.mode, "RGB")
        self.assertEqual(frame.size, (32, 32))
        np.testing.assert_array_equal(np.asarray(frame), pixels)

    def test_telemetry_dependencies(self):
        readings = pd.DataFrame({"voltage": [config.NOMINAL_VOLTAGE], "current": [0.5]})
        power_w = readings["voltage"] * readings["current"]
        self.assertAlmostEqual(power_w.iloc[0], 6.0)
