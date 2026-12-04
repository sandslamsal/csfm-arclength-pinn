"""Deterioration family on the canonical (predictor) reference solver. Levels 0 to 30 % plus 15, 35, 40 and 50 %: the
15 % level was never used by any earlier choice (a clean test level), and
35 to 50 % extend the range beyond 30 %.

Run:  python3.12 family_predictor.py   -> deepbeam_family_predictor.json
"""
import json
import sys
import time

import numpy as np

sys.path.insert(0, ".")
from arclength_oracle import build_mesh                                    # noqa: E402
from newton_dc_predictor import newton_dc_predictor                        # noqa: E402
from oracle_rho_sweep import RHO_NOM, deepbeam_rho                         # noqa: E402

LEVELS = [0.0, 0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.50]
out = {"levels": LEVELS, "curves": {}, "solver": "newton_dc_predictor",
       "mesh": [40, 20], "delta_max": 7.0, "n_steps": 28}
fields = {}
t00 = time.time()
for loss in LEVELS:
    prob = deepbeam_rho(RHO_NOM * (1 - loss))
    mesh = build_mesh(prob)
    t0 = time.time()
    pts = newton_dc_predictor(prob, mesh, delta_max=7.0, n_steps=28,
                              verbose=False)
    lam = np.array([p.lam for p in pts]); ok = np.array([p.converged
                                                         for p in pts])
    i = int(np.argmax(np.where(ok, lam, -np.inf)))
    out["curves"][f"{loss:.2f}"] = dict(
        loss=loss, delta=[p.delta for p in pts], lam=lam.tolist(),
        resid=[p.resid for p in pts], converged=ok.tolist(),
        lam_max=float(lam[i]), delta_peak=pts[i].delta,
        n_converged=int(ok.sum()), wall_s=time.time() - t0)
    fields[f"u_{loss:.2f}"] = np.stack([p.u for p in pts])
    print(f"{loss*100:5.0f}%  peak {lam[i]:.4f} at {pts[i].delta:.2f} mm  "
          f"{ok.sum()}/{len(ok)} converged  {time.time()-t0:.0f}s", flush=True)
    json.dump(out, open("deepbeam_family_predictor.json", "w"))
np.savez_compressed("deepbeam_family_predictor_u.npz", **fields)
print(f"done {time.time()-t00:.0f}s")
