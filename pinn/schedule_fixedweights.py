"""Nine-stage schedule with fixed unit weights on the four physics terms
(no adaptive balancer), direct rotation. Same code, seed
and schedule as schedule_rotation.py; only the weighting differs."""
import json
import os
import sys
from pathlib import Path

import torch

os.environ.setdefault("CSFM_ROTATION", "direct")
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.append(str(HERE.parents[1] / "P2-CACAIE-Published" / "pinn"))
import pinn_arclength as PA                                                # noqa: E402
from problem import DeepBeam                                               # noqa: E402


class FixedWeights(PA.ReLoBraLo):
    def update(self, losses):          # weights stay at 1
        return None


PA.ReLoBraLo = FixedWeights
torch.set_num_threads(2)
out = HERE / "runs" / "rev1_schedule_fixedw"
out.mkdir(parents=True, exist_ok=True)
info = PA.train(DeepBeam(), out, do_pretrain=True)
json.dump({"rotation": os.environ["CSFM_ROTATION"], "weights": "fixed 1",
           "completed_stages": info["completed_stages"],
           "last_good_stage": info["last_good_stage"]},
          open(out / "schedule_summary.json", "w"), indent=1, default=str)
print("done")
