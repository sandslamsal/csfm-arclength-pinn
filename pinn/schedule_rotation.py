"""Nine-stage schedule rerun with the two rotation forms.

Same code, schedule, seed and losses as pinn_arclength.train; only the
rotation of the cracked-membrane law differs (CSFM_ROTATION = atan2 or
direct). Outputs go to runs/rev1_schedule_<form>/ so no earlier checkpoint
is touched.

Run:  CSFM_ROTATION=direct python3.12 schedule_rotation.py
"""
import json
import os
import sys
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.append(str(HERE.parents[1] / "P2-CACAIE-Published" / "pinn"))
import pinn_arclength as PA                                                # noqa: E402
from problem import DeepBeam                                               # noqa: E402

form = os.environ.get("CSFM_ROTATION", "atan2")
torch.set_num_threads(int(os.environ.get("THREADS", "2")))
out = HERE / "runs" / f"rev1_schedule_{form}"
out.mkdir(parents=True, exist_ok=True)
info = PA.train(DeepBeam(), out, do_pretrain=True)
json.dump({"rotation": form,
           "completed_stages": info["completed_stages"],
           "last_good_stage": info["last_good_stage"],
           "stage_schedule": info["stage_schedule"],
           "history": info["history"]},
          open(out / "schedule_summary.json", "w"), indent=1, default=str)
print("done", form)
