"""Force audit of the anchored deterioration-family networks: the headline family network and the two arms of the physics on/off
comparison, at the anchored 0 % level and the withheld 5 % and 25 % levels.
Uses force_audit.audit with the design parameter held fixed.

Run:  python3.12 force_audit_family.py -> runs/force_audit_family.json
"""
import dataclasses
import json
import sys
from pathlib import Path

import torch
from torch import nn

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.append(str(HERE.parents[1] / "P2-CACAIE-Published" / "pinn"))
import force_audit as FA                                                   # noqa: E402
from model import ParametricArclengthPINN                                  # noqa: E402
from pinn_arclength_parametric import RHO_NOM, theta_of                    # noqa: E402
from problem import DeepBeam                                               # noqa: E402

CK = {"family (headline)": "parametric_anchored_newton.pt",
      "physics on (M4)": "m4_physics_newton.pt",
      "physics off (M4)": "m4_nophysics_newton.pt"}


class Fixed(nn.Module):
    def __init__(self, base, th):
        super().__init__()
        self.base, self.th = base, th

    def forward(self, xy, s):
        return self.base(xy, s, torch.full_like(s, self.th))


out = {}
for name, f in CK.items():
    base = ParametricArclengthPINN()
    sd = torch.load(HERE / "runs" / "parametric_rho" / f, map_location="cpu")
    base.load_state_dict(sd.get("model", sd) if isinstance(sd, dict) and
                         "model" in sd else sd)
    base.eval()
    for loss in (0.0, 0.05, 0.25):
        prob = dataclasses.replace(DeepBeam(), rho_tie=RHO_NOM * (1 - loss))
        net = Fixed(base, theta_of(loss))
        rows = [FA.audit(net, prob, s) for s in (0.10, 0.175, 0.25, 0.35)]
        out[f"{name} | loss {loss:.2f}"] = rows
        r = rows[1]
        print(f"{name:20s} loss {loss:.2f}: s=0.175 lam {r['lam']:.3f} "
              f"delta {r['delta_mm']:.2f}  R/P {r['R_over_P']:.2f}  "
              f"|free|/P {r['free_abs_over_P']:.1f}  int/P "
              f"{r['interior_over_P']:.2f}", flush=True)
(HERE / "runs" / "force_audit_family.json").write_text(json.dumps(out,
                                                                 indent=1))
