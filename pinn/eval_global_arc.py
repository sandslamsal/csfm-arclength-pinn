"""Evaluate the global-L2 arc-length network trained with the direct rotation
(global_arc_direct.py) beside the patch-restricted network of the same
schedule (schedule_rotation.py with CSFM_ROTATION=direct).

For each network: the load-deflection curve at the loaded patch (peak,
deflection reached), the force audit at its peak, and where the
displacement goes: the horizontal displacement at the two bearings, at the
loaded patch and at mid-height, and the rigid share of the field.

Run:  python3.12 eval_global_arc.py
      -> runs/rev1_global_arc_direct/eval_summary.json
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.append(str(HERE.parents[1] / "P2-CACAIE-Published" / "pinn"))
import force_audit as FA                                                   # noqa: E402
import pinn_arclength as PA                                                # noqa: E402
from model import ArclengthPINN                                            # noqa: E402
from problem import DeepBeam                                               # noqa: E402

RUNS = {
    "global L2, direct rotation":
        HERE / "runs/rev1_global_arc_direct/arclength_pinn_stage9_a100_S100.pt",
    "patch-restricted, direct rotation":
        HERE / "runs/rev1_schedule_direct/arclength_pinn_stage9_a100_S100.pt",
}


def ux_uy(net, prob, x, y, s):
    xs = torch.tensor([[float(x)]]); ys = torch.tensor([[float(y)]])
    ux, uy, _ = PA.displacements(net, prob, xs, ys, torch.full_like(xs, s))
    return float(ux), float(uy)


def main() -> None:
    prob = DeepBeam()
    out = {}
    for name, ck in RUNS.items():
        net = ArclengthPINN(96, 6)
        net.load_state_dict(torch.load(ck))
        net.eval()
        s = torch.linspace(0, 1, 401)[:, None]
        xp = torch.full_like(s, prob.x_load); yp = torch.full_like(s, prob.H)
        _, uy, _ = PA.displacements(net, prob, xp, yp, s)
        with torch.no_grad():
            _, lam = net(torch.cat([xp / prob.L, yp / prob.H], 1), s)
        d = (-uy).detach().numpy()[:, 0]; lam = lam.numpy()[:, 0]
        i = int(np.argmax(lam))
        a = FA.audit(net, prob, float(s[i, 0]))
        # displacement field at the end of the window, on a grid
        X, Y = np.meshgrid(np.linspace(0, prob.L, 41), np.linspace(0, prob.H, 21))
        xg = torch.tensor(X.reshape(-1, 1), dtype=torch.float32)
        yg = torch.tensor(Y.reshape(-1, 1), dtype=torch.float32)
        ugx, ugy, _ = PA.displacements(net, prob, xg, yg, torch.ones_like(xg))
        ugx = ugx.detach().numpy()[:, 0]; ugy = ugy.detach().numpy()[:, 0]
        mean_ux = float(ugx.mean())
        rigid = float(np.linalg.norm(np.full_like(ugx, mean_ux))
                      / np.linalg.norm(np.r_[ugx, ugy]))
        rec = dict(
            peak_lambda=float(lam[i]), delta_at_peak_mm=float(d[i]),
            delta_end_mm=float(d[-1]), lambda_end=float(lam[-1]),
            free_edges_over_load=a["free_abs_over_P"],
            interior_over_load=a["interior_over_P"],
            supports_over_load=a["R_over_P"],
            ux_left_bearing_mm=ux_uy(net, prob, prob.x_supp[0], 0.0, 1.0)[0],
            ux_right_bearing_mm=ux_uy(net, prob, prob.x_supp[1], 0.0, 1.0)[0],
            ux_patch_mm=ux_uy(net, prob, prob.x_load, prob.H, 1.0)[0],
            mean_ux_mm=mean_ux, horizontal_translation_share=rigid)
        out[name] = rec
        print(name)
        for k, v in rec.items():
            print(f"  {k:32s} {v:9.4f}")
    dst = HERE / "runs/rev1_global_arc_direct/eval_summary.json"
    dst.write_text(json.dumps(out, indent=1))
    print("->", dst)


if __name__ == "__main__":
    main()
