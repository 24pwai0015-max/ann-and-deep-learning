"""Replay the two candidate models across four matched controller configurations."""
import json
import numpy as np
import pandas as pd

from config import SEED
from controller import evaluate
from controller.replay import ReplayLayout
from models.optimize_terrain import OUT, digest
from models.terrain import VisionPrediction

POLICIES = ("sensors", "cnn", "mlp", "ai")


class CandidateReplay(ReplayLayout):
    """Read only frozen outputs and current charge, never labels or future readings."""

    def __init__(self, out=OUT):
        meta = json.loads((out/"comparison.json").read_text())
        if (digest(out/"terrain_candidate.keras") != meta["terrain"]["candidate"]["sha256"]
                or digest(out/"battery_candidate.keras") != meta["battery"]["artifacts"]["candidate"]):
            raise ValueError("Models changed. Run analytics.compare_models again.")
        images = pd.read_csv(out/"terrain_predictions.csv", usecols=["candidate", "candidate_confidence"])
        charge = pd.read_csv(out/"battery_predictions.csv", usecols=["charge_pct", "candidate"])
        if (len(images) != meta["terrain"]["patches"] or len(charge) != meta["battery"]["candidate"]["n"]
                or not images.candidate.isin(meta["terrain"]["classes"]).all()
                or not images.candidate_confidence.between(0, 1).all()
                or not charge.charge_pct.between(0, 100).all()
                or not charge.candidate.between(0, 100).all()):
            raise ValueError("Invalid replay data")
        self.index = np.arange(len(images))
        self.labels = images.candidate.to_numpy()
        self.confidence = images.candidate_confidence.to_numpy()
        self.charges = charge.charge_pct.to_numpy()
        self.predicted = charge.candidate.to_numpy()
        self.layout(SEED)

    def visual(self, patch_id):
        return VisionPrediction(self.labels[patch_id], float(self.confidence[patch_id]), 0.)

    def projected(self, window_id):
        return float(self.predicted[window_id])


def main():
    log, summary = evaluate.compare(CandidateReplay(), POLICIES)
    normal = log.loc[log.case == "normal"].groupby("policy")
    summary["normal_seconds"] = summary.policy.map(normal.duration_s.mean())
    summary["normal_wh"] = summary.policy.map(normal.energy_wh.mean())
    log.to_csv(OUT/"controller_episodes.csv", index=False)
    summary.to_csv(OUT/"controllers.csv", index=False)
    print(summary.to_string(index=False))
    print(pd.crosstab([log.policy, log.case], log.outcome))


if __name__ == "__main__":
    main()
