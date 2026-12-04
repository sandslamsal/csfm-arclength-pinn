"""Converged states of wall pier VK1 on a fine grid of patch travel, for
choosing the output capacity of the path network offline.

Each step starts from a secant extrapolation of the last two converged
states (the start of path B); if it does not converge, from the previous
state with the patch moved (path A); otherwise the step is skipped.
Same corrector and residual criterion as every other wall result.

Run:  python3.12 wall_states.py --h 0.25 --dmax 45 --out runs/wall_states.npz
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE)); sys.path.insert(1, str(HERE.parent / "oracle"))
import network_predictor as npd                                            # noqa: E402
from arclength_oracle_vk1 import elastic_warmstart_vk1                     # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--h", type=float, default=0.25)
    ap.add_argument("--dmax", type=float, default=45.0)
    ap.add_argument("--out", default="runs/wall_states.npz")
    a = ap.parse_args()
    prob, mesh, _, _ = npd.setup("wall")
    correct, readout, free, ctrl, sign = npd.make_corrector("wall", prob, mesh)
    t0 = time.time()
    u_N, ok, *_ = correct(elastic_warmstart_vk1(0.0, prob, mesh), 0.0)
    D, U, L, IT = [0.0], [u_N], [readout(u_N)], [0]
    for d in np.arange(a.h, a.dmax + 1e-9, a.h):
        d = float(d)
        if len(D) >= 2:
            r = (d - D[-1]) / (D[-1] - D[-2])
            u0 = U[-1].copy(); u0[free] = U[-1][free] + (U[-1][free] - U[-2][free]) * r
        else:
            u0 = elastic_warmstart_vk1(d, prob, mesh)
        uc, ok, nit, *_ = correct(u0, d)
        src = "secant"
        if not ok:
            uc, ok, nit2, *_ = correct(U[-1].copy(), d); nit += nit2; src = "previous"
        if ok:
            D.append(d); U.append(uc); L.append(readout(uc)); IT.append(nit)
        print(f"d {d:6.2f} ok {ok} its {nit:4d} [{src}] lam {readout(uc):.4f} "
              f"{time.time()-t0:.0f}s", flush=True)
        if len(D) % 10 == 0 or d >= a.dmax - 1e-9:
            np.savez(HERE / a.out, delta=np.array(D), U=np.array(U), lam=np.array(L),
                     its=np.array(IT), free=free, ctrl=np.array(ctrl))
    np.savez(HERE / a.out, delta=np.array(D), U=np.array(U), lam=np.array(L),
             its=np.array(IT), free=free, ctrl=np.array(ctrl))
    print(f"done: {len(D)-1} states, {time.time()-t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
