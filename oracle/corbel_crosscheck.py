"""Corbel reference: independent cross-check and convergence push.

  crisfield  cylindrical arc-length follower (load driven, consistent nodal
             patch forces), the independent solver used for the deep beam
  predictor  displacement-controlled Newton with the elastic/secant
             predictor of newton_dc_predictor.py, 0.25 mm steps to 15 mm

Run:  python3.12 corbel_crosscheck.py crisfield|predictor
"""
import json
import sys
import time

import numpy as np

sys.path.insert(0, ".")
from arclength_oracle import build_mesh                                    # noqa: E402
from corbel import corbel                                                  # noqa: E402

mode = sys.argv[1]
prob = corbel()
mesh = build_mesh(prob)
t0 = time.time()
if mode == "crisfield":
    from arclength_oracle_crisfield import crisfield_solve
    pts = crisfield_solve(prob, mesh, arc=1.0, n_steps=120,
                          newton_tol=5e-4, newton_max_iter=40)
    out = dict(delta=[p.delta for p in pts], lam=[p.lam for p in pts],
               converged=[bool(p.converged) for p in pts])
else:
    from newton_dc_predictor import newton_dc_predictor
    pts = newton_dc_predictor(prob, mesh, delta_max=15.0, n_steps=60)
    out = dict(delta=[p.delta for p in pts], lam=[p.lam for p in pts],
               resid=[p.resid for p in pts],
               converged=[bool(p.converged) for p in pts])
lam = np.array(out["lam"]); ok = np.array(out["converged"])
i = int(np.argmax(np.where(ok, lam, -np.inf)))
out.update(lam_peak=float(lam[i]), delta_peak=out["delta"][i],
           n_converged=int(ok.sum()), wall_s=time.time() - t0)
json.dump(out, open(f"corbel_{mode}.json", "w"))
print(f"corbel {mode}: {ok.sum()}/{len(ok)} converged, peak {lam[i]:.4f} "
      f"at {out['delta'][i]:.2f} mm, {out['wall_s']:.0f} s")
