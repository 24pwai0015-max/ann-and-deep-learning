"""Validation-only CNN fine-tuning. Leave the original rover model unchanged."""
import argparse
import hashlib
import json
from pathlib import Path

from models import terrain
from config import MODELS, ROOT, SEED

np, tf, keras = terrain.np, terrain.tf, terrain.keras
OUT = ROOT / "outputs" / "optimization"


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def epoch_indices(labels, rng, count=9600):
    """Sample between uniform classes and their observed training frequencies."""
    groups = [np.flatnonzero(labels == k) for k in range(3)]
    if any(not len(g) for g in groups):
        raise ValueError("Every terrain must be represented in training")
    weights = np.sqrt([len(g) for g in groups])
    counts = np.rint(count * weights / weights.sum()).astype(int)
    counts[-1] += count - counts.sum()
    return rng.permutation(np.concatenate([
        np.resize(rng.permutation(group), n) for group, n in zip(groups, counts)
    ]))


def validation(net, x, y):
    p = terrain.classify(net, x)
    return terrain.scores(y, p.argmax(axis=1)), float(-np.log(
        np.clip(p[np.arange(len(y)), y], 1e-7, 1)).mean())


def train(epochs=14, out=OUT):
    if epochs < 1:
        raise ValueError("Need at least one epoch")
    out.mkdir(parents=True, exist_ok=True)
    keras.utils.set_random_seed(SEED)
    tf.config.experimental.enable_op_determinism()
    rng = np.random.default_rng(SEED)
    data, frames = terrain.read_patches("terrain")
    x, y = data["train"]
    vx, vy = data["val"]
    source = MODELS / "terrain.keras"
    net = keras.models.load_model(source, compile=False)
    net.compile(optimizer=keras.optimizers.Adam(learning_rate=.00015),
                loss="sparse_categorical_crossentropy", metrics=["accuracy"])
    first, loss = validation(net, vx, vy)
    best, best_epoch, weights = first, 0, net.get_weights()
    history = [dict(epoch=0, val_macro_f1=best["macro_f1"], val_loss=loss,
                    val_accuracy=best["accuracy"])]
    print("Initial validation macro F1", first["macro_f1"], flush=True)
    for epoch in range(1, epochs + 1):
        lr = .000015 + .000135 * (1 + np.cos(np.pi * (epoch-1) / epochs)) / 2
        net.optimizer.learning_rate.assign(lr)
        ids = epoch_indices(y, rng)
        loss_sum = correct_sum = 0.
        for i in range(0, len(ids), 96):
            idx = ids[i:i+96]
            batch = x[idx].copy()
            flip = rng.random(len(idx)) < .5
            batch[flip] = batch[flip, :, ::-1, :]
            net.reset_metrics()
            stats = net.train_on_batch(batch, y[idx], return_dict=True)
            loss_sum += float(stats["loss"]) * len(idx)
            correct_sum += float(stats["accuracy"]) * len(idx)
        score, val_loss = validation(net, vx, vy)
        history.append(dict(epoch=epoch, lr=float(lr), train_loss=loss_sum/len(ids),
                            train_accuracy=correct_sum/len(ids), val_loss=val_loss,
                            val_macro_f1=score["macro_f1"], val_accuracy=score["accuracy"]))
        print(f"Epoch {epoch}: val F1 {score['macro_f1']:.4f}, accuracy {score['accuracy']:.4f}", flush=True)
        if score["macro_f1"] > best["macro_f1"]:
            best, best_epoch, weights = score, epoch, net.get_weights()
        elif epoch - best_epoch >= 6:
            break
    net.set_weights(weights)
    path = out / "terrain_candidate.keras"
    net.save(path)
    restored = terrain.VisionPredictor(path).net
    np.testing.assert_allclose(terrain.classify(net, vx[:64]),
                               terrain.classify(restored, vx[:64]), atol=1e-6)
    report = dict(seed=SEED, max_epochs=epochs, tensorflow=tf.__version__,
                  base_sha256=digest(source), candidate_sha256=digest(path),
                  train_frames=len(frames["train"]), validation_frames=len(frames["val"]),
                  selection="highest validation macro F1, including epoch zero",
                  baseline=first, validation=best, best_epoch=best_epoch, history=history)
    (out / "terrain_validation.json").write_text(json.dumps(report, indent=2, allow_nan=False))
    print("Selected epoch", best_epoch, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--epochs", type=int, default=14)
    train(parser.parse_args().epochs)
