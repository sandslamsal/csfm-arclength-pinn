"""Crack-band regularization of the transverse-tension softening.

In the cracked-membrane law the descending branch of the deep beam comes
from the softening factor k_c2(eps_1), and eps_1 localizes into one row of
elements, so the branch depends on the element size. The crack-band remedy
replaces the strain by an equivalent crack opening: k_c2 is evaluated at
eps_1 * h / h_ref, so that the same opening w = eps_1 h gives the same
softening on every mesh. h_ref = 50 mm (the 40 x 20 mesh, on which the law
is unchanged).

Run:  python3.12 crackband_kc2.py <nx> <ny>
      -> mesh_cb_<nx>x<ny>.json (path B: elastic + secant predictor)
"""
import dataclasses
import json
import sys
import time

import numpy as np

sys.path.insert(0, ".")
import arclength_oracle as AO                                              # noqa: E402
from arclength_oracle import build_mesh                                    # noqa: E402
from mesh_objectivity_newton import NDOF_REF, tie_area_correction          # noqa: E402
from newton_dc_predictor import newton_dc_predictor                        # noqa: E402
from oracle_rho_sweep import RHO_NOM, deepbeam_rho                         # noqa: E402

H_REF = 50.0
nx, ny = int(sys.argv[1]), int(sys.argv[2])
h = 2000.0 / nx
scale = h / H_REF
_kc2 = AO.softening_kc2


def kc2_crackband(eps1, soften=True):
    return _kc2(eps1 * scale, soften)


AO.softening_kc2 = kc2_crackband          # membrane() looks it up at call time
tol = 5e-4 * np.sqrt((nx + 1) * (ny + 1) * 2 / NDOF_REF)
corr = tie_area_correction(deepbeam_rho(RHO_NOM), ny)
prob = dataclasses.replace(deepbeam_rho(RHO_NOM * corr), nx=nx, ny=ny)
mesh = build_mesh(prob)
t0 = time.time()
pts = newton_dc_predictor(prob, mesh, delta_max=7.0, n_steps=28,
                          newton_tol_rel=tol, verbose=True)
lam = np.array([p.lam for p in pts]); ok = np.array([p.converged for p in pts])
i = int(np.argmax(np.where(ok, lam, -np.inf)))
out = dict(mesh=[nx, ny], h_mm=h, h_ref=H_REF, scale=scale,
           delta=[p.delta for p in pts], lam=lam.tolist(),
           converged=ok.tolist(), resid=[p.resid for p in pts],
           lam_peak=float(lam[i]), d_peak=pts[i].delta,
           n_converged=int(ok.sum()), wall_s=time.time() - t0)
json.dump(out, open(f"mesh_cb_{nx}x{ny}.json", "w"))
print(f"crack band {nx}x{ny}: {ok.sum()}/{len(ok)} converged, peak "
      f"{lam[i]:.4f} at {pts[i].delta} mm, {out['wall_s']:.0f} s")
