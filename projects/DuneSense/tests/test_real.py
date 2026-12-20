"""Checks that run without downloading datasets."""
import numpy as np
import pytest

import datasets_real as real


def test_terrain_mapping_and_purity():
    mask = np.zeros((600, 800), dtype=np.uint8)
    for i in range(6):
        mask[12:76, 16 + 64*i:80 + 64*i] = i + 1
    mask[76:108, 16:80] = 1
    mask[108:140, 16:80] = 2
    assert [k for x, y, k in real.patch_labels(mask)] == [0, 1, 2, 2, 2, 2]
    mask[0, 0] = 7
    with pytest.raises(ValueError):
        list(real.patch_labels(mask))


def test_split_leakage_is_rejected(tmp_path, monkeypatch):
    monkeypatch.setattr(real, "verified", lambda name: tmp_path / name)
    for s in real.SPLITS:
        (tmp_path / f"{s}.txt").write_text("same-0000")
    with pytest.raises(ValueError, match="Repeated"):
        real.frame_splits()


def test_raw_integrity(tmp_path, monkeypatch):
    monkeypatch.setattr(real, "RAW", tmp_path)
    (tmp_path / "motor.xlsx").write_bytes(b"invalid")
    with pytest.raises(ValueError, match="checksum"):
        real.verified("motor.xlsx")


def test_metrics():
    from models.terrain import scores
    result = scores(np.array([0, 1, 2, 2]), np.array([0, 0, 2, 2]))
    assert result["accuracy"] == .75
    assert result["per_class"]["SAND"]["precision"] == .5
    assert result["per_class"]["SOIL"]["recall"] == 0
    assert result["macro_f1"] == pytest.approx((2/3 + 1)/3)


def test_battery_rejects_incomplete_data(tmp_path, monkeypatch):
    from analytics import health_audit as audit
    monkeypatch.setattr(audit, "RAW", tmp_path)
    (tmp_path / "robobatt_a.bin").write_bytes(b"truncated")
    with pytest.raises(ValueError, match="Incomplete"):
        audit.battery_table("a")


def test_forecast_has_distinct_past_and_future():
    import pandas as pd
    from analytics.health_audit import forecast_check
    t = np.arange(12001)
    readings = pd.DataFrame({"bin_epoch_ns": t * 100_000_000,
                             "mean_soc_pct": 90.0 - t / 3000})
    report = forecast_check(readings)
    assert report["forecast_windows"] == 3
    assert report["persistence_mae_pct_points"] == 1.0
    assert report["linear_trend_mae_pct_points"] == 0.0
    with pytest.raises(ValueError, match="gap"):
        forecast_check(readings.drop(5))
