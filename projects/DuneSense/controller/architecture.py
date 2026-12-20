"""Load the validation-selected CNN and MLP for the interactive virtual survey."""
import json

from controller.optimized import OptimizedReplay
from models.architecture_cnn import OUT, cal, terrain, keras


def selections():
    cnn=json.loads((OUT/"cnn_selection.json").read_text())
    mlp=json.loads((OUT/"mlp_selection.json").read_text())
    image=next(m for m in cnn["models"] if m["name"]==cnn["winner"])
    group=next(m for m in mlp["models"] if m["name"]==mlp["winner"])
    charge=next(r for r in group["runs"] if r["seed"]==group["representative"])
    return image,charge


def weights(spec,kind):
    key=spec["name"]
    file=OUT/(f"cnn_{key}.keras" if kind=="cnn" else f"mlp_{key}_{spec['seed']}.keras")
    if cal.digest(file)!=spec["sha256"]:
        raise ValueError("Model no longer matches the selected checkpoint")
    return file


class ArchitectureReplay(OptimizedReplay):
    architecture_study=True

    def _load_models(self):
        cnn,mlp=selections()
        self.cnn=terrain.VisionPredictor(weights(cnn,"cnn")).net
        self.updates=keras.models.load_model(weights(mlp,"mlp"),compile=False)
        self.setting=cnn["selected"]
        self.forecast_setting=dict(weight=1.,mode=mlp["selected"]["mode"])
        self.model_names=(cnn["name"],mlp["name"])
