"""Local-only real command-card photographs, grouped by capture session."""
from collections import Counter
from dataclasses import dataclass
from datetime import datetime, timezone
from hashlib import sha256
from uuid import uuid4

import numpy as np
from PIL import Image, ImageOps

from config import CARDS, RAW

LABELS = (*CARDS, "NO_CARD")
SPLITS = ("train", "val", "test")
ROOT = RAW / "cards"
SIDE = 64


def session_id():
    return datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "-" + uuid4().hex[:10]


def center_crop(image):
    # DECISION: Capture and preview only the same central square, without mirroring text.
    image = ImageOps.exif_transpose(image)
    w, h = image.size
    side = min(w, h)
    if side < SIDE:
        raise ValueError("Photo must be at least 64 pixels on each side")
    x, y = (w-side)//2, (h-side)//2
    return image.crop((x, y, x+side, y+side)).convert("RGB")


def prepare(image):
    return np.asarray(center_crop(image).resize((SIDE, SIDE), Image.Resampling.LANCZOS))


def save_photo(image, split, session, label, root=ROOT):
    if split not in SPLITS or label not in LABELS or not session or not all(
            c.isalnum() or c in "_-" for c in session):
        raise ValueError("Invalid split, session or label")
    if any((root / part / session).exists() for part in SPLITS if part != split):
        raise ValueError("A recording session must stay in one split")
    crop = center_crop(image)
    folder = root / split / session / label
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / (uuid4().hex + ".png")
    # Exclusive creation prevents overwriting any earlier capture.
    with path.open("xb") as stream:
        crop.save(stream, format="PNG")
    return path


@dataclass
class Collection:
    images: np.ndarray
    rows: list

    def subset(self, split):
        ids = [i for i, row in enumerate(self.rows) if row["split"] == split]
        return self.images[ids], np.array([LABELS.index(self.rows[i]["label"]) for i in ids])


def load_photos(root=ROOT):
    """Validate sessions before splitting, then reject repeated model inputs."""
    images, rows, owners, seen = [], [], {}, {}
    counts = Counter()
    for path in sorted(root.rglob("*")):
        if not path.is_file() or path.suffix.lower() not in (".png", ".jpg", ".jpeg"):
            continue
        relative = path.relative_to(root)
        if len(relative.parts) != 4:
            raise ValueError(f"Expected split/session/label/photo under cards: {relative}")
        split, session, label, _ = relative.parts
        if split not in SPLITS or label not in LABELS:
            raise ValueError(f"Unknown split or label: {relative}")
        if owners.setdefault(session.casefold(), split) != split:
            raise ValueError(f"Session {session} appears in multiple splits")
        try:
            with Image.open(path) as image:
                pixels = prepare(image)
        except (ValueError, OSError) as exc:
            raise ValueError(f"Cannot process {relative}: {exc}") from exc
        digest = sha256(pixels.tobytes()).hexdigest()
        if digest in seen:
            raise ValueError(f"Duplicate card input: {relative} and {seen[digest]}")
        seen[digest] = relative
        counts[split, label] += 1
        images.append(pixels)
        rows.append(dict(path=relative.as_posix(), split=split, session=session,
                         label=label, input_sha256=digest))
    missing = [f"{s}: " + ", ".join(k for k in LABELS if not counts[s, k])
               for s in SPLITS if any(not counts[s, k] for k in LABELS)]
    if missing:
        raise ValueError("Missing real photos under " + str(root) + "\n" + "\n".join(missing))
    return Collection(np.stack(images), rows)
