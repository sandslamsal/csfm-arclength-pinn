"""Output capacity of the path network on wall pier VK1, offline.

Fits the per-DOF path network of fe_newton_loop_wall.py (same fit: L-BFGS on
all weights, then the output layer exactly by ridge least squares, then the
load-factor head) to converged states from wall_states.py, and checks the
raw output as a free body at the converged states held out of the fit.

Run:  python3.12 wall_capacity.py --width 256 --ridge 1e-6 --dmax 25
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE)); sys.path.insert(1, str(HERE.parent / "oracle"))
import fe_newton_loop_wall as W                                            # noqa: E402
from csfm_fe_torch import DT                                               # noqa: E402
from fe_nodal import NodalPathNet                                          # noqa: E402
import network_predictor as npd                                            # noqa: E402

torch.set_default_dtype(DT)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--states", default="runs/wall_states.npz")
    ap.add_argument("--width", type=int, default=64)
    ap.add_argument("--depth", type=int, default=3)
    ap.add_argument("--ridge", type=float, default=1e-6)
    ap.add_argument("--dmin", type=float, default=0.0)
    ap.add_argument("--dmax", type=float, default=25.0)
    ap.add_argument("--rounds", type=int, default=8)
    ap.add_argument("--hold", type=float, default=1.0,
                    help="hold out the states at (k + 0.5) * hold mm")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--threads", type=int, default=1)
    ap.add_argument("--tag", default="")
    a = ap.parse_args()
    torch.set_num_threads(a.threads); torch.manual_seed(a.seed)
    W.RIDGE = a.ridge
    z = np.load(HERE / a.states)
    D, U, L, free = z["delta"], z["U"], z["lam"], z["free"]
    keep = (D > a.dmin + 1e-9) & (D <= a.dmax + 1e-9)
    D, U, L = D[keep], U[keep], L[keep]
    u_N = z["U"][0]
    test = np.isclose(np.mod(D / a.hold, 1.0), 0.5, atol=1e-6)
    tr = ~test
    prob, mesh, _, _ = npd.setup("wall")
    ctrl = list(z["ctrl"])
    net = NodalPathNet(int(free.sum()), width=a.width, depth=a.depth)
    S_FULL = 45.0
    path = W.WallPath(net, free, ctrl, u_N, S_FULL)
    st = torch.tensor(D[tr] / S_FULL, dtype=DT)[:, None]
    t0 = time.time()
    rel = W.fit(path, st, torch.tensor(U[tr], dtype=DT), torch.tensor(L[tr], dtype=DT),
                rounds=a.rounds)
    t_fit = time.time() - t0

    def evaluate(mask):
        s = torch.tensor(D[mask] / S_FULL, dtype=DT)[:, None]
        with torch.no_grad():
            Un, ln = path(s)
        rows = []
        for k, (d, uc, lc) in enumerate(zip(D[mask], U[mask], L[mask])):
            u0 = Un[k].numpy()
            r = W.audit(prob, mesh, u0, float(ln[k]))
            r.update(delta=float(d), lam_ref=float(lc),
                     field_err=float(np.linalg.norm((u0 - uc)[free]) /
                                     np.linalg.norm((uc - u_N)[free])))
            rows.append(r)
        return rows

    out = {}
    for name, mask in (("train", tr), ("test", test)):
        rows = evaluate(mask)
        sup = np.array([abs(r["base_shear_over_V"] - 1) for r in rows]) * 100
        pat = np.array([abs(r["patch_over_V"] - 1) for r in rows]) * 100
        cut = np.array([r["worst_cut_over_V"] for r in rows]) * 100
        fe = np.array([r["field_err"] for r in rows]) * 100
        le = np.array([abs(r["lam"] / r["lam_ref"] - 1) for r in rows]) * 100
        out[name] = dict(rows=rows, n=len(rows), base_max=sup.max(), base_med=float(np.median(sup)),
                         patch_max=pat.max(), cut_max=cut.max(), cut_med=float(np.median(cut)),
                         field_max=fe.max(), lam_max=le.max())
        print(f"W{a.width} d{a.depth} ridge {a.ridge:g} {name:5s} n {len(rows):3d}: "
              f"base max {sup.max():6.2f}% (med {np.median(sup):.2f}) patch max {pat.max():6.2f}% "
              f"cut max {cut.max():6.2f}% (med {np.median(cut):.2f}) field max {fe.max():.3f}% "
              f"lam max {le.max():.2f}%", flush=True)
    print(f"fit rel err {rel:.2e}, fit {t_fit:.0f}s", flush=True)
    tag = a.tag or f"W{a.width}_d{a.depth}_r{a.ridge:g}_D{a.dmin:g}-{a.dmax:g}_h{a.hold:g}"
    (HERE / "runs" / "wall_capacity").mkdir(parents=True, exist_ok=True)
    json.dump(dict(args=vars(a), fit_rel_err=rel, fit_s=t_fit,
                   **{k: {kk: vv for kk, vv in v.items()} for k, v in out.items()}),
              open(HERE / "runs" / "wall_capacity" / f"{tag}.json", "w"), indent=1)


if __name__ == "__main__":
    main()
