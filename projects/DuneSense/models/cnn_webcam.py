"""Train CNN Model B on separately recorded real card sessions. No camera calls."""
import argparse
from collections import Counter, deque
import csv
import json
from time import perf_counter

import numpy as np

from config import MODELS, CHARTS, METRICS, PROCESSED, SEED, prepare_directories
from models.card_data import LABELS, SIDE, SPLITS, load_photos

MODEL = MODELS / "cnn_model_b.keras"
MIN_CONFIDENCE = .80


def network():
    from models.terrain import keras
    L = keras.layers
    net = keras.Sequential([keras.Input((SIDE, SIDE, 3)), L.Rescaling(1./255)])
    # Keep orientation and spatial layout: flips reverse arrows and printed text.
    for width in (16, 32, 48):
        net.add(L.Conv2D(width, 3, padding="same", activation="relu"))
        net.add(L.MaxPooling2D())
    net.add(L.Flatten())
    net.add(L.Dense(48, activation="relu"))
    net.add(L.Dropout(.35))
    net.add(L.Dense(len(LABELS), activation="softmax"))
    net.compile(optimizer=keras.optimizers.Adam(.001), loss="sparse_categorical_crossentropy")
    return net


class CardPredictor:
    """Same predict(patch) interface as VisionPredictor, for 64 x 64 RGB crops."""

    def __init__(self, path=MODEL):
        from models.terrain import keras, VisionPrediction
        self.prediction_type = VisionPrediction
        self.net = keras.models.load_model(path, compile=False)
        if self.net.input_shape[1:] != (SIDE, SIDE, 3) or self.net.output_shape[-1] != len(LABELS):
            raise ValueError("Unexpected card model dimensions")

    def predict(self, patch):
        if patch.shape != (SIDE, SIDE, 3) or patch.dtype != np.uint8:
            raise ValueError("Expected one 64 x 64 RGB uint8 crop")
        start = perf_counter()
        scores = self.net(patch[None], training=False).numpy()[0]
        ms = (perf_counter() - start)*1000
        return self.prediction_type(LABELS[int(scores.argmax())], float(scores.max()), ms)


class CardVote:
    """Wait for a five-frame majority. Drop stale commands on uncertain input."""
    def __init__(self):
        self.history = deque(maxlen=5)

    def update(self, label, confidence):
        if label not in LABELS or label == "NO_CARD" or not MIN_CONFIDENCE <= confidence <= 1:
            self.history.clear()
            return "NO_CARD"
        self.history.append(label)
        if label == "STOP":
            self.history.clear()
            return "STOP"
        if len(self.history) == 5 and self.history.count(label) >= 3:
            return label
        return "NO_CARD"


def scores(truth, predicted):
    matrix = np.zeros((len(LABELS), len(LABELS)), dtype=int)
    np.add.at(matrix, (truth, predicted), 1)
    count = matrix.sum(axis=1)
    matched = matrix.diagonal()
    precision = matched / np.maximum(1, matrix.sum(axis=0))
    recall = matched / np.maximum(1, count)
    f1 = 2*matched / np.maximum(1, count + matrix.sum(axis=0))
    return dict(accuracy=float(matched.sum()/count.sum()), macro_f1=float(f1.mean()),
                confusion=matrix.tolist(), per_class={label: dict(support=int(count[i]),
                precision=float(precision[i]), recall=float(recall[i]), f1=float(f1[i]))
                for i, label in enumerate(LABELS)})


def infer(net, images):
    return np.concatenate([net(images[i:i+64], training=False).numpy()
                           for i in range(0, len(images), 64)])


def draw_matrix(matrix):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(7, 6), layout="constrained")
    values = np.asarray(matrix)
    rate = values / np.maximum(values.sum(axis=1, keepdims=True), 1)
    ax.imshow(rate, cmap="GnBu", vmin=0, vmax=1)
    for i, j in np.ndindex(values.shape):
        ax.text(j, i, str(values[i,j]), color="white" if rate[i,j] > .65 else "#10393c",
                ha="center", va="center")
    ax.set(xticks=range(len(LABELS)), yticks=range(len(LABELS)), xticklabels=LABELS,
           yticklabels=LABELS, xlabel="Prediction", ylabel="Photo label",
           title="DuneSense  |  Command cards in held-out sessions")
    fig.savefig(CHARTS / "cnn_model_b_confusion_matrix.png", dpi=200)
    plt.close(fig)


def train(data, epochs=40):
    from models.terrain import keras, tf
    prepare_directories()
    keras.utils.set_random_seed(SEED)
    tf.config.experimental.enable_op_determinism()
    rng = np.random.default_rng(SEED)
    x, y = data.subset("train")
    vx, vy = data.subset("val")
    net = network()
    # DECISION: Compute class weights from training labels only.
    weights = len(y) / (len(LABELS)*np.bincount(y, minlength=len(LABELS)))
    best, history, selected = -1., [], 0
    for epoch in range(1, epochs+1):
        order = rng.permutation(len(y))
        for start in range(0, len(order), 32):
            ids = order[start:start+32]
            net.train_on_batch(x[ids], y[ids], sample_weight=weights[y[ids]].astype("float32"))
        f1 = scores(vy, infer(net, vx).argmax(axis=1))["macro_f1"]
        print(f"Epoch {epoch}   validation macro F1 {f1:.3f}", flush=True)
        history.append(f1)
        if f1 > best:
            best, selected, best_weights = f1, epoch, net.get_weights()
        elif epoch - selected >= 7:
            break
    net.set_weights(best_weights)
    net.save(MODEL)
    predictor = CardPredictor(MODEL)
    np.testing.assert_allclose(infer(net, vx[:8]), infer(predictor.net, vx[:8]), atol=1e-6)
    tx, ty = data.subset("test")
    probabilities = infer(predictor.net, tx)
    test = scores(ty, probabilities.argmax(axis=1))
    timings = [predictor.predict(tx[i % len(tx)]).latency_ms for i in range(50)]
    with (PROCESSED / "card_manifest.csv").open("w", newline="", encoding="utf8") as out:
        writer = csv.DictWriter(out, fieldnames=data.rows[0].keys())
        writer.writeheader()
        writer.writerows(data.rows)
    report = dict(seed=SEED, tensorflow=tf.__version__, keras=keras.__version__,
                  classes=LABELS, threshold=MIN_CONFIDENCE, selected_epoch=selected,
                  validation_macro_f1=history, test_per_photo=test,
                  sessions={s: sorted({r["session"] for r in data.rows if r["split"]==s}) for s in SPLITS},
                  reload_verified=True, cpu_median_ms=float(np.median(timings)),
                  cpu_inferences_per_second=1000/float(np.mean(timings)), live_fps=None)
    (METRICS / "cnn_model_b_report.json").write_text(json.dumps(report, indent=2, allow_nan=False))
    draw_matrix(test["confusion"])
    print(f"Test accuracy {test['accuracy']:.1%}   Macro F1 {test['macro_f1']:.3f}")
    print("Saved", MODEL)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="Check photos without training")
    args = parser.parse_args()
    try:
        data = load_photos()
    except ValueError as exc:
        parser.exit(2, f"{exc}\nOpen Start-Card-Studio.cmd to collect photos. No model was trained.\n")
    for split in SPLITS:
        print(split, dict(Counter(r["label"] for r in data.rows if r["split"]==split)))
    if not args.check:
        train(data)


if __name__ == "__main__":
    main()
