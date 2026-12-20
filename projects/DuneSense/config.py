"""DuneSense paths, reproducibility settings and simulator conventions."""

from pathlib import Path

ROOT = Path(__file__).resolve().parent
RAW = ROOT / "data" / "raw"
PROCESSED = ROOT / "data" / "processed"
MODELS = ROOT / "outputs" / "models"
METRICS = ROOT / "outputs" / "metrics"
CHARTS = ROOT / "outputs" / "charts"

SEED = 42
ARENA_SIZE = (600, 400)  # width and height in pixels
CAMERA_SIZE = (32, 32)  # RGB image size in pixels
RANGE_SENSOR_COUNT = 7
NOMINAL_VOLTAGE = 12.0

HEALTH = ("HEALTHY", "LOW_BATTERY", "MOTOR_FAULT")
VISION = ("CLEAR_PATH", "OBSTACLE", "STOP", "GO", "IN", "OUT", "BASE")
CARDS = ("STOP", "GO", "IN", "OUT", "LEFT", "RIGHT")


def prepare_directories() -> None:
    """Create missing local storage directories without changing existing files."""
    for path in (RAW, PROCESSED, MODELS, METRICS, CHARTS):
        path.mkdir(parents=True, exist_ok=True)


if __name__ == "__main__":
    prepare_directories()
    print(f"DuneSense storage ready in {ROOT}")
