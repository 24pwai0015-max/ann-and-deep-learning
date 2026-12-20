"""Build the offline Casa runtime bundle and independent Keras parity targets."""
import base64
import json
import re
from pathlib import Path

import numpy as np

from controller.architecture import selections, weights, keras
from controller.optimized import OptimizedReplay
from models.indoor import NET, OUT, views, scores
from models.indoor_data import CACHE, LABELS
from models.optimize_battery import PACKS, H, battery_table, pack_features
from models import calibrate as cal, virtual_battery as battery

HERE = Path(__file__).resolve().parent


def encode(a):
    return base64.b64encode(a.tobytes()).decode("ascii")


def params(w, b):
    return dict(w=encode(w.astype("<f4")), b=b.tolist())


def head(model):
    norm = next(l for l in model.layers if type(l).__name__ == "Normalization")
    return dict(mean=norm.mean.numpy().ravel().tolist(),
                std=np.maximum(np.sqrt(norm.variance.numpy()), 1e-7).ravel().tolist(),
                layers=[params(*l.get_weights()) for l in model.layers
                        if type(l).__name__ in ("Conv2D", "Dense")])


def blocks(net):
    result = []
    for conv, bn in zip(net.layers, net.layers[1:]):
        if type(conv).__name__ != "Conv2D":
            continue
        kernel, = conv.get_weights()
        gamma, beta, mean, var = bn.get_weights()
        scale = gamma / np.sqrt(var + bn.epsilon)
        result.append(params(kernel * scale, beta - mean * scale))
    if len(result) != 3:
        raise ValueError("Expected three convolution blocks")
    return result


def select_indoor():
    """Balance real validation with development views. No rendered image enters training."""
    development = HERE.parent / "outputs" / "casa_autonoma" / "floor-check.html"
    if not (OUT/"extended.json").exists() or not development.exists():
        return NET, json.loads((OUT/"metrics.json").read_text()), 1.
    html = development.read_text(encoding="utf8")
    if '<pre id="mission">' in html:
        raise ValueError("Use development frames only for selection")
    rows = json.loads(re.search(r'<pre id="report">(.*?)</pre>',html)[1])
    x = np.stack([np.frombuffer(base64.b64decode(row["rgb"]),np.uint8).reshape(32,32,3) for row in rows])
    y = np.array([LABELS.index(row["label"]) for row in rows])
    with np.load(CACHE) as real:
        valid = real["split"]=="validation"
        vx,vy = views(real["x"][valid]),real["y"][valid]
    results = {}
    for model,metrics in [(NET,"metrics.json"),(OUT/"extended.keras","extended.json")]:
        info = json.loads((OUT/metrics).read_text())
        if info["sha256"]!=cal.digest(model):
            raise ValueError("Checkpoint mismatch")
        net = keras.models.load_model(model,compile=False)
        p,q = net(x,training=False).numpy(),net(vx,training=False).numpy()
        # A missed carpet can command a higher speed. Compare modest carpet
        # decision weights and require validation F1 to stay within 0.02.
        trials = []
        for bias in (1.,1.25,1.5,1.75,2.):
            def adjusted(probs):
                z = probs*[1.,bias]
                return z/z.sum(1,keepdims=True)
            sim = scores(y,adjusted(p))
            val = scores(vy,adjusted(q))
            if val["macro_f1"]>=info["selected"]["macro_f1"]-.02:
                trials.append(dict(carpet_weight=bias,validation=val,development=sim,
                              score=(val["macro_f1"]+sim["macro_f1"])/2))
        results[metrics] = dict(keras=model.name,sha256=info["sha256"],**max(trials,key=lambda a:a["score"]))
        print(metrics,results[metrics])
    chosen = max(results,key=lambda k: results[k]["score"])
    (OUT/"selection.json").write_text(json.dumps(dict(chosen=chosen,candidates=results),indent=2))
    return OUT/results[chosen]["keras"],json.loads((OUT/chosen).read_text()),results[chosen]["carpet_weight"]


def main():
    spec = selections()[1]
    model,report,bias = select_indoor()
    if cal.digest(model) != report["sha256"] or list(LABELS) != report["labels"]:
        raise ValueError("Indoor model or label mismatch")
    if spec["name"] != "residual" or spec["selected"]["mode"] != "mean":
        raise ValueError("Expected the residual MLP with mean decoding")
    cnn = keras.models.load_model(model, compile=False)
    mlp = keras.models.load_model(weights(spec, "mlp"), compile=False)
    run = battery_table("b")[1]
    idx = np.arange(H,len(run)-H,H)
    raw = pack_features(run,idx)
    levels = run[[p+"soc" for p in PACKS]].to_numpy(float)[idx]
    features = battery.features(raw).reshape(-1, 2, 9)
    windows = [dict(start=float(start), x=x.tolist(), ladder=steps.tolist())
               for start, x, steps in zip(levels.mean(1), features, battery.ladder(levels))]
    digest = {"indoor": report["sha256"], "residual": spec["sha256"]}
    data = dict(digest=digest, labels=LABELS, carpetWeight=bias, blocks=blocks(cnn), cnn=head(cnn.layers[-1]),
                mlp=head(mlp), margin=OptimizedReplay.reserve_margin_pp, windows=windows)
    with np.load(CACHE) as indoor:
        test = indoor["split"]=="test"
        x,y = views(indoor["x"][test]),indoor["y"][test]
    raw_scores = cnn(x,training=False).numpy()
    weighted = raw_scores*[1.,bias]
    deploy = dict(model=model.name,digest=digest,carpet_weight=bias,labels=LABELS,
                  real_test=scores(y,weighted/weighted.sum(1,keepdims=True)))
    (OUT/"deployed.json").write_text(json.dumps(deploy,indent=2))
    print(deploy)
    expected = [dict(rgb=encode(img), scores=p.tolist()) for img,p in zip(x,raw_scores)]
    target = HERE.parent / "outputs" / "casa_autonoma" / "keras.json"
    target.parent.mkdir(exist_ok=True, parents=True)
    target.write_text(json.dumps(dict(digest=digest, photos=expected,
                                     forecasts=battery.predict(mlp,raw,levels,"mean").tolist()), allow_nan=False))
    js = "// Generated by python -m casa_autonoma.export_models\nconst CasaWeights=" + json.dumps(
        data, separators=(",", ":"), allow_nan=False) + "\nif(typeof module!=='undefined')module.exports=CasaWeights\n"
    (HERE / "neural-data.js").write_text(js, encoding="utf8")
    print("Exported indoor CNN and",len(windows),"RoboBATT windows.",digest)


if __name__ == "__main__":
    main()
