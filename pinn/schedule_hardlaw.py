"""Nine-stage schedule with the HARD cracked-membrane law (kinks kept, no
C1 blends) and the direct rotation: does the C1
smoothing matter once the atan2 singularity is gone? Same seed and code as
schedule_rotation.py; only the law differs."""
import json
import sys
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.append(str(HERE.parents[1] / "P2-CACAIE-Published" / "pinn"))
import pinn_arclength as PA                                                # noqa: E402
from csfm_fe_torch import membrane_hard                                    # noqa: E402
from csfm_constitutive import elastic_plane_stress                         # noqa: E402
from problem import DeepBeam                                               # noqa: E402


def homotopy_hard(ex, ey, gxy, rx, ry, mat, alpha, soften=True, **kw):
    el = elastic_plane_stress(ex, ey, gxy, rx, ry, mat)
    if alpha <= 0.0:
        return el
    sx, sy, txy = membrane_hard(ex, ey, gxy, rx, ry, mat, soften)
    if alpha >= 1.0:
        return {"sigma_x": sx, "sigma_y": sy, "tau_xy": txy}
    return {"sigma_x": (1 - alpha) * el["sigma_x"] + alpha * sx,
            "sigma_y": (1 - alpha) * el["sigma_y"] + alpha * sy,
            "tau_xy": (1 - alpha) * el["tau_xy"] + alpha * txy}


PA.membrane_homotopy = homotopy_hard
torch.set_default_dtype(torch.float32)
torch.set_num_threads(2)
out = HERE / "runs" / "rev1_schedule_hardlaw"
out.mkdir(parents=True, exist_ok=True)
info = PA.train(DeepBeam(), out, do_pretrain=True)
json.dump({"law": "hard, direct rotation",
           "completed_stages": info["completed_stages"],
           "last_good_stage": info["last_good_stage"]},
          open(out / "schedule_summary.json", "w"), indent=1, default=str)
print("done")
