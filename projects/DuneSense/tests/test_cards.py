"""Camera-free checks. All image fixtures stay under pytest's temporary path."""
import numpy as np
from PIL import Image
import pytest

from demo.card_studio import Camera, Studio
from models.card_data import LABELS, SPLITS, center_crop, load_photos, prepare, save_photo
from models.cnn_webcam import CardPredictor, CardVote, network, scores


def test_import_without_camera(tmp_path, monkeypatch):
    from collections import Counter
    from unittest.mock import Mock
    from demo import card_studio
    from tkinter import filedialog

    source = tmp_path / "phone.jpg"
    Image.new("RGB", (100, 80), "navy").save(source)
    original = source.read_bytes()
    local = tmp_path / "cards"
    monkeypatch.setattr(filedialog, "askopenfilenames", lambda **kwargs: [source, source])
    monkeypatch.setattr(card_studio.ImageTk, "PhotoImage", lambda image: image)
    monkeypatch.setattr(card_studio, "save_photo", lambda *args: save_photo(*args, root=local))
    studio = Studio.__new__(Studio)
    studio.root = studio.parts = studio.devices = studio.preview = Mock()
    studio.status, studio.toggle, studio.importer, studio.split = Mock(), Mock(), Mock(), Mock()
    studio.split.get.return_value = "train"
    studio.session, studio.label, studio.labels = None, "LEFT", {}
    studio.smoke, studio.camera = False, Camera()
    studio.counts, studio.saved = Counter(), set()
    studio.import_photos()
    assert studio.camera.handle is None and studio.counts["LEFT"] == 1
    assert len(list(local.glob("train/*/LEFT/*.png"))) == 1
    assert source.read_bytes() == original


def test_capture_never_opens_at_import_or_in_smoke_mode(monkeypatch):
    def forbid(*args):
        pytest.fail("Attempted device access")
    monkeypatch.setattr(Camera, "open", forbid)
    studio = Studio.__new__(Studio)
    studio.smoke = True
    studio.camera = Camera()
    studio.toggle_camera()
    assert studio.camera.handle is None


def test_capture_release_and_frame_orientation():
    class FakeHandle:
        closed = False

        def read(self):
            data = np.zeros((80, 120, 3), dtype=np.uint8)
            data[:, 20:60, 2] = 255
            return True, data

        def release(self):
            self.closed = True

    camera = Camera()
    camera.handle = fake = FakeHandle()
    photo = camera.read()
    assert photo.size == (80, 80)
    assert photo.getpixel((0, 0)) == (255, 0, 0)
    assert photo.getpixel((79, 0)) == (0, 0, 0)
    assert prepare(photo).shape == (64, 64, 3)
    camera.close()
    assert fake.closed and camera.handle is None


def test_dataset_checks_sessions_and_duplicates(tmp_path):
    im = Image.new("RGB", (64, 64))
    save_photo(im, "train", "one", "STOP", tmp_path)
    with pytest.raises(ValueError, match="session"):
        save_photo(im, "test", "one", "GO", tmp_path)
    with pytest.raises(ValueError, match="Missing real photos"):
        load_photos(tmp_path)
    save_photo(im, "val", "two", "GO", tmp_path)
    with pytest.raises(ValueError, match="Duplicate"):
        load_photos(tmp_path)
    with pytest.raises(ValueError, match="64"):
        center_crop(Image.new("RGB", (55, 70)))


def test_split_loader(tmp_path):
    for i, split in enumerate(SPLITS):
        for j, label in enumerate(LABELS):
            image = Image.new("RGB", (90, 70), (i*40, j*20, 50))
            save_photo(image, split, "session_"+str(i), label, tmp_path)
    data = load_photos(tmp_path)
    assert len(data.rows) == 21
    for split in SPLITS:
        x, y = data.subset(split)
        assert x.shape == (7, 64, 64, 3) and x.dtype == np.uint8
        assert set(y) == set(range(7))


def test_predictor_serialization_without_training(tmp_path):
    # Randomly initialized weights verify compatibility only and never enter outputs.
    net = network()
    path = tmp_path / "empty.keras"
    net.save(path)
    reader = CardPredictor(path)
    image = np.zeros((64, 64, 3), dtype=np.uint8)
    expected = net(image[None], training=False).numpy()[0]
    result = reader.predict(image)
    assert result.label == LABELS[expected.argmax()]
    assert result.confidence == pytest.approx(expected.max())
    with pytest.raises(ValueError):
        reader.predict(image[:32])


def test_no_stale_commands():
    vote = CardVote()
    for label in ("GO", "LEFT", "GO", "LEFT"):
        assert vote.update(label, .9) == "NO_CARD"
    assert vote.update("GO", .9) == "GO"
    assert vote.update("RIGHT", .3) == "NO_CARD"
    assert vote.update("GO", .9) == "NO_CARD"
    assert vote.update("STOP", .99) == "STOP"
    assert vote.update("NO_CARD", .99) == "NO_CARD"
    assert vote.update("GO", .99) == "NO_CARD"


def test_report_class_order():
    labels = np.arange(7)
    result = scores(labels, labels)
    assert result["macro_f1"] == result["accuracy"] == 1.
    assert result["per_class"]["NO_CARD"]["support"] == 1
