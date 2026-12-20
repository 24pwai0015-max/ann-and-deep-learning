"""Score every cell in a full RGB photo, independent of any ground-truth mask."""
import io
from pathlib import Path
import tarfile

import numpy as np
from PIL import Image

from datasets_real import verified, frame_splits
from models import calibrate as cal, terrain

OUT = cal.OUT / "context"
SHAPE = (9, 12)


def grid(image):
    if image.size != (800, 600):
        raise ValueError("Expected a JPL-sized frame")
    pix = np.asarray(image.convert("RGB").crop((16, 12, 784, 588)).resize(
        (384, 288), Image.Resampling.BOX))
    return pix.reshape(9, 32, 12, 32, 3).transpose(0, 2, 1, 3, 4).copy()


def score_grids(net, cells):
    if cells.ndim != 6 or cells.shape[3:] != (32, 32, 3) or cells.dtype != np.uint8:
        raise ValueError("Invalid photo grid")
    p = cal.vision_scores(net, cells.reshape(-1, 32, 32, 3), True)
    return p.reshape(*cells.shape[:3], 3)


def neighborhood(scores, radius):
    """Mean probabilities over visible neighbors only, excluding the center."""
    if (radius not in (1, 2) or scores.ndim != 4 or scores.shape[-1] != 3
            or min(scores.shape[1:3]) < 2 or not np.isfinite(scores).all()):
        raise ValueError("Invalid grid or radius")
    padded = np.pad(scores, ((0,0), (radius,radius), (radius,radius), (0,0)),
                    constant_values=np.nan)
    windows = np.lib.stride_tricks.sliding_window_view(
        padded, (2*radius+1, 2*radius+1), axis=(1,2))
    total = np.nansum(windows, axis=(-1,-2)) - scores
    count = np.isfinite(windows).sum(axis=(-1,-2)) - 1
    return total/count


def prepare():
    OUT.mkdir(parents=True, exist_ok=True)
    parts = frame_splits()
    names, blocks = [], []
    with tarfile.open(verified("RGB.tar.gz"), "r|gz") as archive:
        for member in archive:
            key = Path(member.name).stem
            if member.isfile() and parts.get(key) in ("val", "test"):
                photo = Image.open(io.BytesIO(archive.extractfile(member).read()))
                names.append(key)
                blocks.append(grid(photo))
    expected = {k for k,v in parts.items() if v in ("val", "test")}
    if set(names) != expected or len(names) != len(expected):
        raise RuntimeError("Missing or repeated photo")
    net = terrain.VisionPredictor(cal.VISION).net
    for split in ("val", "test"):
        idx = [i for i, key in enumerate(names) if parts[key] == split]
        cells = np.stack([blocks[i] for i in idx])
        print("Scoring", split, len(idx), "full photos", flush=True)
        scores = score_grids(net, cells)
        np.savez(OUT/f"{split}.npz", names=np.array(names)[idx], scores=scores,
                 model=cal.digest(cal.VISION), pixels=cells)


if __name__ == "__main__":
    prepare()
