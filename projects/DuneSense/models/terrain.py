"""Train a three-class CNN on physical Mars Yard terrain patches."""
import argparse
import csv
import json
import os
import sys
import time
from dataclasses import dataclass

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
os.environ.setdefault("TF_NUM_INTRAOP_THREADS", "2")
os.environ.setdefault("TF_NUM_INTEROP_THREADS", "1")
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "-1")

import numpy as np
import tensorflow as tf
from tensorflow import keras

from config import SEED, MODELS, METRICS, CHARTS, PROCESSED, prepare_directories
from datasets_real import CLASSES, SPLITS, PILOT_TEST_FRAMES


@dataclass(frozen=True)
class VisionPrediction:
    label: str
    confidence: float
    latency_ms: float


class VisionPredictor:
    """Input is one 32x32 RGB ground crop, not the whole camera frame."""

    def __init__(self, path):
        self.net = keras.models.load_model(path, compile=False)

    def predict(self, patch):
        if patch.shape != (32, 32, 3) or patch.dtype != np.uint8:
            raise ValueError("Expected a 32x32 uint8 RGB patch")
        start = time.perf_counter()
        probs = self.net(patch[None], training=False).numpy()[0]
        return VisionPrediction(CLASSES[probs.argmax()], float(probs.max()),
                                1000 * (time.perf_counter() - start))


def read_patches(prefix):
    with (PROCESSED / f"{prefix}.csv").open() as stream:
        rows = list(csv.DictReader(stream))
    images = np.load(PROCESSED / f"{prefix}.npy", allow_pickle=False)
    if images.shape != (len(rows), 32, 32, 3) or images.dtype != np.uint8:
        raise ValueError("Invalid terrain input or manifest")
    split = np.array([row["split"] for row in rows])
    labels = np.array([CLASSES.index(row["label"]) for row in rows])
    owner = {}
    for row in rows:
        if owner.setdefault(row["frame"], row["split"]) != row["split"]:
            raise ValueError("Frame leakage")
    data = {s: (images[split == s], labels[split == s]) for s in SPLITS}
    for s, (_, y) in data.items():
        if len(np.unique(y)) != len(CLASSES):
            raise ValueError(f"{s} lacks a terrain class")
    return data, {s: list(sorted(k for k in owner if owner[k] == s)) for s in SPLITS}


def network():
    layers = keras.layers
    net = keras.Sequential([keras.Input((32, 32, 3)), layers.Rescaling(1 / 255.)])
    for width in (16, 32, 64):
        net.add(layers.Conv2D(width, 3, padding="same", use_bias=False))
        net.add(layers.BatchNormalization(momentum=0.90))
        net.add(layers.ReLU())
        if width != 64:
            net.add(layers.MaxPooling2D())
    net.add(layers.GlobalAveragePooling2D())
    net.add(layers.Dense(64, activation="relu"))
    net.add(layers.Dropout(0.3))
    net.add(layers.Dense(len(CLASSES), activation="softmax"))
    net.compile(optimizer=keras.optimizers.Adam(0.001), loss="sparse_categorical_crossentropy",
                metrics=["accuracy"])
    return net


def scores(y, pred):
    matrix = np.zeros((3, 3), dtype=int)
    np.add.at(matrix, (y, pred), 1)
    tp = matrix.diagonal()
    precision = tp / np.maximum(matrix.sum(0), 1)
    recall = tp / np.maximum(matrix.sum(1), 1)
    f1 = 2 * tp / np.maximum(matrix.sum(0) + matrix.sum(1), 1)
    return dict(accuracy=float(tp.sum() / len(y)), macro_f1=float(f1.mean()),
                confusion=matrix.tolist(), per_class={
                    key: dict(support=int(matrix[i].sum()), precision=float(precision[i]),
                              recall=float(recall[i]), f1=float(f1[i]))
                    for i, key in enumerate(CLASSES)})


def classify(net, images):
    return np.concatenate([net(images[i:i+128], training=False).numpy()
                           for i in range(0, len(images), 128)])


def make_chart(report, prefix):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), layout="constrained")
    hist = report["epochs"]
    left, right = axes
    left.plot(range(1, len(hist)+1), [r["macro_f1"] for r in hist], "o-", color="#007b75")
    left.set(xlabel="Epoch", ylabel="Macro F1", ylim=(0, 1.02), title="Validation by epoch")
    left.grid(alpha=.2)
    mat = np.array(report["test"]["confusion"])
    fraction = mat / mat.sum(1, keepdims=True)
    right.imshow(fraction, cmap="GnBu", vmin=0, vmax=1)
    right.set(xticks=range(3), yticks=range(3), xticklabels=CLASSES, yticklabels=CLASSES,
              xlabel="Prediction", ylabel="Reference", title="Held-out patches")
    for i, j in np.ndindex(mat.shape):
        right.text(j, i, f"{mat[i,j]:,}\n{fraction[i,j]:.1%}", ha="center", va="center",
                   color="white" if fraction[i,j] > .68 else "#0b3342")
    fig.suptitle(f"DuneSense  |  JPL Mars Yard  •  {prefix}  •  {len(report['frames']['test'])} test photos")
    fig.savefig(CHARTS / f"{prefix}.png", dpi=200)
    plt.close(fig)


def train(prefix, epochs):
    prepare_directories()
    keras.utils.set_random_seed(SEED)
    tf.config.experimental.enable_op_determinism()
    data, frames = read_patches(prefix)
    x, y = data["train"]
    vx, vy = data["val"]
    groups = [np.flatnonzero(y == i) for i in range(3)]
    rng = np.random.default_rng(SEED)
    net = network()
    history, best, best_epoch = [], -1., 0
    start = time.perf_counter()
    # DECISION: Balance training only. Use every minority patch and rotate majority subsets.
    per_class = min(2500, max(len(g) for g in groups), 3 * min(len(g) for g in groups))
    print("Train/val/test patches", [np.bincount(data[s][1]).tolist() for s in SPLITS], flush=True)
    for epoch in range(1, epochs + 1):
        indices = np.concatenate([np.resize(rng.permutation(g), per_class) for g in groups])
        rng.shuffle(indices)
        # Keras resets its metrics on train_on_batch. Weight each batch by
        # its size so the short final batch cannot stand in for an epoch.
        loss_sum = correct_sum = 0.
        for i in range(0, len(indices), 64):
            idx = indices[i:i+64]
            batch = x[idx].copy()
            flip = rng.random(len(idx)) < .5
            batch[flip] = batch[flip, :, ::-1, :]
            net.reset_metrics()
            stats = net.train_on_batch(batch, y[idx], return_dict=True)
            loss_sum += float(stats["loss"]) * len(idx)
            correct_sum += float(stats["accuracy"]) * len(idx)
        pred = classify(net, vx).argmax(1)
        result = scores(vy, pred)
        f1 = result["macro_f1"]
        history.append(dict(epoch=epoch, loss=loss_sum/len(indices), accuracy=correct_sum/len(indices),
                            macro_f1=f1, val_accuracy=result["accuracy"]))
        print(f"Epoch {epoch}: val macro F1 {f1:.4f}", flush=True)
        if f1 > best:
            best, best_epoch, weights = f1, epoch, net.get_weights()
        elif epoch - best_epoch == 3:
            net.optimizer.learning_rate.assign(net.optimizer.learning_rate * .4)
        elif epoch - best_epoch >= 6:
            break
    net.set_weights(weights)
    model_path = MODELS / f"{prefix}.keras"
    net.save(model_path)
    loaded = VisionPredictor(model_path)
    np.testing.assert_allclose(classify(net, vx[:10]), classify(loaded.net, vx[:10]), atol=1e-6)
    tx, ty = data["test"]
    prediction = classify(loaded.net, tx).argmax(1)
    test = scores(ty, prediction)
    majority = scores(ty, np.full_like(ty, np.bincount(y).argmax()))
    timings = [loaded.predict(im).latency_ms for im in tx[:50]]
    report = dict(source="https://doi.org/10.22002/D1.1332", dataset=prefix, classes=CLASSES,
                  seed=SEED, frames=frames, tensorflow=tf.__version__, numpy=np.__version__,
                  keras=keras.__version__, python=sys.version, epochs=history, best_epoch=best_epoch,
                  val_macro_f1=best, training_patches_per_class_per_epoch=per_class,
                  support={s: np.bincount(data[s][1]).tolist() for s in SPLITS},
                  test=test, majority_baseline=majority, cpu_median_ms=float(np.median(timings)),
                  cpu_p95_ms=float(np.percentile(timings, 95)), reload_verified=True,
                  elapsed_seconds=time.perf_counter()-start)
    # Keep a separate score on photographs that never appeared in the pilot evaluation.
    if prefix == "terrain":
        with (PROCESSED / "terrain.csv").open() as stream:
            fresh = np.array([row["frame"] not in PILOT_TEST_FRAMES for row in csv.DictReader(stream)
                              if row["split"] == "test"])
        report["fresh_test"] = scores(ty[fresh], prediction[fresh])
        report["fresh_baseline"] = scores(ty[fresh], np.full_like(ty[fresh], np.bincount(y).argmax()))
        report["fresh_frames"] = sorted(set(frames["test"]) - PILOT_TEST_FRAMES)
    (METRICS / f"{prefix}.json").write_text(json.dumps(report, indent=2, allow_nan=False))
    print(test, flush=True)
    make_chart(report, prefix)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--pilot", type=int)
    ap.add_argument("--epochs", type=int, default=12)
    args = ap.parse_args()
    train(f"pilot_{args.pilot}" if args.pilot else "terrain", args.epochs)
