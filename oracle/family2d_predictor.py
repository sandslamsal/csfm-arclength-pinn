"""Two-parameter deterioration family on the predictor reference solver
(path B, newton_dc_predictor.py): tie section loss x concrete strength loss.

Grid used as anchors (3 x 3): tie loss {0, 15, 30} %, strength loss
{0, 15, 30} % (f_c = 30 (1 - loss) MPa). Test points (2 x 2): the centres of
the four grid cells, {7.5, 22.5} % on each axis, which no anchor and no
choice of setting touches. Every curve: 40 x 20 mesh, 28 steps to 7 mm,
force-residual criterion 5e-4 P_ref, nodal fields stored.

Run (workers share the list):  python3.12 family2d_predictor.py <worker> <n_workers>
  -> family2d/curve_lt<tie>_lc<strength>.json and _u.npz
Merge:                          python3.12 family2d_predictor.py merge
  -> deepbeam_family2d_predictor.json
"""
from __future__ import annotations

import dataclasses
import json
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from arclength_oracle import Material, build_mesh                          # noqa: E402
from newton_dc_predictor import newton_dc_predictor                        # noqa: E402
from oracle_rho_sweep import RHO_NOM, deepbeam_rho                         # noqa: E402

FC_NOM = 30.0
GRID = [0.0, 0.15, 0.30]
TEST = [0.075, 0.225]
POINTS = ([(a, b, "anchor") for a in GRID for b in GRID]
          + [(a, b, "test") for a in TEST for b in TEST])
OUT = HERE / "family2d"


def problem(tie_loss: float, strength_loss: float):
    prob = deepbeam_rho(RHO_NOM * (1.0 - tie_loss))
    return dataclasses.replace(prob, mat=Material(fc=FC_NOM * (1.0 - strength_loss)))


def tag(a: float, b: float) -> str:
    return f"lt{a:.3f}_lc{b:.3f}"


def run(worker: int, n_workers: int) -> None:
    OUT.mkdir(exist_ok=True)
    for i, (a, b, role) in enumerate(POINTS):
        if i % n_workers != worker:
            continue
        fn = OUT / f"curve_{tag(a, b)}.json"
        if fn.exists():
            continue
        prob = problem(a, b)
        mesh = build_mesh(prob)
        t0 = time.time()
        pts = newton_dc_predictor(prob, mesh, delta_max=7.0, n_steps=28,
                                  verbose=False)
        lam = np.array([p.lam for p in pts])
        ok = np.array([p.converged for p in pts])
        k = int(np.argmax(np.where(ok, lam, -np.inf)))
        rec = dict(tie_loss=a, strength_loss=b, fc=prob.mat.fc, role=role,
                   delta=[p.delta for p in pts], lam=lam.tolist(),
                   converged=ok.tolist(), resid=[p.resid for p in pts],
                   newton_iters=[p.newton_iters for p in pts],
                   lam_max=float(lam[k]), delta_peak=pts[k].delta,
                   n_converged=int(ok.sum()), wall_s=time.time() - t0)
        fn.write_text(json.dumps(rec))
        np.savez_compressed(OUT / f"curve_{tag(a, b)}_u.npz",
                            u=np.stack([p.u for p in pts]))
        print(f"{role:6s} tie {a*100:4.1f}%  strength {b*100:4.1f}%  "
              f"peak {lam[k]:.4f} at {pts[k].delta:.2f} mm  "
              f"{ok.sum()}/{len(ok)}  {time.time()-t0:.0f} s", flush=True)


def merge() -> None:
    curves = {}
    for a, b, role in POINTS:
        curves[tag(a, b)] = json.loads((OUT / f"curve_{tag(a, b)}.json").read_text())
    (HERE / "deepbeam_family2d_predictor.json").write_text(json.dumps(
        dict(grid=GRID, test=TEST, fc_nominal=FC_NOM, rho_nominal=RHO_NOM,
             solver="newton_dc_predictor", mesh=[40, 20], delta_max=7.0,
             n_steps=28, curves=curves), indent=1))
    print("merged", len(curves), "curves")


if __name__ == "__main__":
    if sys.argv[1] == "merge":
        merge()
    else:
        run(int(sys.argv[1]), int(sys.argv[2]))
