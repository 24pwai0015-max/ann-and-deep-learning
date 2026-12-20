"""Verify and prepare JPL Mars Yard ground patches. Never extract or execute archive files."""
import csv
import hashlib
import io
import tarfile
from pathlib import Path

import numpy as np
from PIL import Image

from config import RAW, PROCESSED, prepare_directories

JPL = "https://data.caltech.edu/records/4vx4w-j7627/files/"
CHECKSUMS = {
    "train.txt": "7369cc489f04ab4de995becad50ff01f",
    "val.txt": "c399ceeb88cc9760e803ad4715efafa5",
    "test.txt": "3777d1c69f740e074886cd6ad68c7f18",
    "Annotations.tar.gz": "04e64a574ab1194e18e2867debf38a3e",
    "RGB.tar.gz": "12fd778d164ec7627208ed105c29075b",
    "motor.xlsx": "f0fc76a07258ebb404a725402869be68",
    "robobatt.zip": "e0c2fe1cbf504e561601615034049549",
}
SPLITS = ("train", "val", "test")
CLASSES = ("SAND", "SOIL", "ROCKY")
TILE = 64
PURITY = 0.80
PILOT_TEST_FRAMES = {
    "02__2017-11-17-101052-0000", "03__2017-11-17-110223-0000",
    "06__2017-11-17-133826-0000", "06__2017-11-17-133925-0000",
    "06__2017-11-17-134018-0000",
}


def verified(name):
    path = RAW / name
    with path.open("rb") as stream:
        digest = hashlib.file_digest(stream, "md5").hexdigest()
    if digest != CHECKSUMS[name]:
        raise ValueError(f"Publisher checksum mismatch for {name}")
    return path


def frame_splits():
    split = {}
    for part in SPLITS:
        for frame in verified(part + ".txt").read_text().splitlines():
            if frame in split or not frame.endswith("-0000"):
                raise ValueError(f"Repeated or unexpected frame {frame}")
            split[frame] = part
    return split


def patch_labels(mask):
    # DECISION: Pool ballast, rocks, bedrock and rocky terrain as rocky surfaces.
    # Ignore unlabeled regions and reject mixed patches rather than guessing a route.
    if mask.shape != (600, 800) or mask.max() > 6:
        raise ValueError("Unexpected JPL mask")
    mapped = np.array([-1, 0, 1, 2, 2, 2, 2], dtype=np.int8)[mask]
    grid = mapped[12:588, 16:784].reshape(9, TILE, 12, TILE)
    fractions = np.stack([(grid == k).mean(axis=(1, 3)) for k in range(3)], axis=-1)
    for row, col in zip(*np.where(fractions.max(axis=-1) >= PURITY)):
        yield 16 + TILE * col, 12 + TILE * row, fractions[row, col].argmax()


def read_labels(split):
    labels = {}
    with tarfile.open(verified("Annotations.tar.gz"), "r|gz") as archive:
        for m in archive:
            frame = Path(m.name).stem
            if m.isfile() and frame in split:
                image = Image.open(io.BytesIO(archive.extractfile(m).read()))
                encoded = np.asarray(image.convert("RGB"), dtype=np.uint32)
                mask = encoded[:, :, 0] + 256 * encoded[:, :, 1] + 65536 * encoded[:, :, 2]
                labels[frame] = list(patch_labels(mask))
    if labels.keys() != split.keys():
        raise ValueError("Missing annotations")
    return labels


def prepare(limit=None):
    prepare_directories()
    split = frame_splits()
    labels = read_labels(split)
    pixels, rows = [], []
    seen, hashes = set(), {}
    # A bounded pilot can use complete, PNG-verified frames during a slow transfer.
    source = RAW / "RGB.tar.gz.part"
    if limit is None or (RAW / "RGB.tar.gz").exists():
        source = verified("RGB.tar.gz")
    with tarfile.open(source, "r|gz") as archive:
        for m in archive:
            frame = Path(m.name).stem
            if not m.isfile() or frame not in split:
                continue
            if frame in seen:
                raise ValueError(f"Duplicate frame {frame}")
            seen.add(frame)
            data = archive.extractfile(m).read()
            Image.open(io.BytesIO(data)).verify()
            image = Image.open(io.BytesIO(data)).convert("RGB")
            if image.size != (800, 600):
                raise ValueError(f"Unexpected RGB size in {frame}")
            for x, y, label in labels[frame]:
                crop = image.crop((x, y, x + TILE, y + TILE)).resize((32, 32), Image.Resampling.BOX)
                key = hashlib.sha256(crop.tobytes()).digest()
                if key in hashes:
                    if hashes[key] != split[frame]:
                        raise ValueError("Repeated crop in separate splits")
                    continue
                hashes[key] = split[frame]
                pixels.append(np.asarray(crop))
                rows.append((frame, split[frame], x, y, CLASSES[label]))
            if len(seen) == limit:
                break
    if limit is None and seen != split.keys():
        raise ValueError(f"Missing {len(split.keys() - seen)} RGB photographs")
    if limit is not None and len(seen) != limit:
        raise ValueError("Insufficient frames for requested pilot")
    prefix = "terrain" if limit is None else f"pilot_{limit}"
    with (PROCESSED / f"{prefix}.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(("frame", "split", "x", "y", "label"))
        writer.writerows(rows)
    np.save(PROCESSED / f"{prefix}.npy", np.stack(pixels))
    print(f"{len(seen)} frames, {len(rows)} labeled patches")


if __name__ == "__main__":
    import argparse
    args = argparse.ArgumentParser()
    args.add_argument("--pilot", type=int, help="Use only the first N official frames")
    prepare(args.parse_args().pilot)
