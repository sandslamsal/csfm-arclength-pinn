"""Diagnostic: the output layer of a chained segment network, solved on
difference quotients, amplifies the error of the segment's start state.

Segment k of the wall-pier chain is U(d) = U_k + t L (W h(t) + b) with
t = (d - d_k)/L and U_k the network's own end state of segment k-1 (not a
converged state). The first form of the exact output layer in
fe_newton_loop_wall.py solved for (W, b) on the quotients
Y = (U_target - U_k) / (L t), so a target at small t carried the start
error multiplied by 1/t. This script fits the
chain (10 mm segments, 0 to 30 mm) to the converged states of
runs/wall_states.npz, with and without one extra target 0.013 mm after the
start of the second segment, and with the output layer solved either on the
quotients ("quotient", the first form of the loop), on the field misfit
("field": rows scaled by t, the same misfit as the L-BFGS loss) or on the
field misfit divided by the absolute travel ("travel", the form adopted in
fe_newton_loop_wall.py, equal to the quotient form on a segment that starts
at zero travel). The free-body check
of the raw network output then shows which form survives a target near a
segment start.

A third variant keeps the quotient form and starts each segment from the
converged state at its start travel instead (--start converged), so that the
base of every segment is exact, as it is for the single network.

Run:  python3.12 diag_chain_output_layer.py --ls quotient --near 1 [--start converged]
      -> runs/diag_chain_ls/<ls>_<start>_near<near>_s<seed>.json
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(1, str(HERE.parent / "oracle"))
import fe_newton_loop_wall as W                                            # noqa: E402
from csfm_fe_torch import DT                                               # noqa: E402
from fe_nodal import NodalPathNet                                          # noqa: E402
import network_predictor as npd                                            # noqa: E402

torch.set_default_dtype(DT)


def output_layer_quotient(path, s, Ut):
    """(W, b) by regularized least squares on the quotients
    (U_target - U_k) / (L t), the first form of the training script."""
    net = path.net
    with torch.no_grad():
        h = net.trunk(s)
        A = torch.cat([h, torch.ones(h.shape[0], 1, dtype=DT)], 1)
        Y = (Ut - path.base[None])[:, path.free] / (path.S * s)
        mu = W.RIDGE * float((A * A).sum()) / A.shape[1]
        sol = torch.linalg.solve(A.T @ A + mu * torch.eye(A.shape[1], dtype=DT), A.T @ Y)
        net.out.weight.copy_(sol[:-1].T)
        net.out.bias.copy_(sol[-1])


def output_layer_field(path, s, Ut):
    """(W, b) minimizing the field misfit |U - U_target|^2 + ridge."""
    net = path.net
    with torch.no_grad():
        h = net.trunk(s)
        A = torch.cat([h, torch.ones(h.shape[0], 1, dtype=DT)], 1) * s
        Y = (Ut - path.base[None])[:, path.free] / path.S
        mu = W.RIDGE * float((A * A).sum()) / A.shape[1]
        sol = torch.linalg.solve(A.T @ A + mu * torch.eye(A.shape[1], dtype=DT), A.T @ Y)
        net.out.weight.copy_(sol[:-1].T)
        net.out.bias.copy_(sol[-1])


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ls", choices=["quotient", "field", "travel"], default="quotient")
    ap.add_argument("--near", type=int, default=1)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--passes", type=int, default=4)
    ap.add_argument("--dmax", type=float, default=30.0)
    ap.add_argument("--start", choices=["network", "converged"], default="network",
                    help="segment k+1 starts from the network's end state of segment k "
                         "or from the converged state at that travel")
    a = ap.parse_args()
    torch.set_num_threads(1)
    torch.manual_seed(a.seed)
    if a.ls != "travel":           # "travel": the training script's own form
        W.exact_output_layer = output_layer_field if a.ls == "field" else output_layer_quotient
    t0 = time.time()
    z = np.load(HERE / "runs" / "wall_states.npz")
    prob, mesh, _, _ = npd.setup("wall")
    correct, readout, free, ctrl, _ = npd.make_corrector("wall", prob, mesh)
    m = (z["delta"] > 1e-9) & (z["delta"] <= a.dmax + 1e-9)
    D = list(z["delta"][m]); U = list(z["U"][m]); L = list(z["lam"][m])
    if a.near:
        k10 = int(np.argmin(np.abs(z["delta"] - 10.0)))
        uc, ok, nit, _, _ = correct(z["U"][k10].copy(), 10.013)
        print(f"near-start target at 10.013 mm: converged {ok} in {nit} its", flush=True)
        D.append(10.013); U.append(uc); L.append(readout(uc))
    o = np.argsort(D)
    D = np.array(D)[o]; Ut = torch.tensor(np.array(U)[o], dtype=DT)
    lt = torch.tensor(np.array(L)[o], dtype=DT)
    path = W.SegPath(free, list(ctrl), z["U"][0],
                     lambda: NodalPathNet(int(free.sum()), width=64, depth=3))
    if a.start == "converged":
        conv = {round(float(d), 6): (u, float(l)) for d, u, l in zip(z["delta"], z["U"], z["lam"])}

        def refresh(k, sp=path):
            u, l = conv[round(sp.ends[k], 6)]
            if k + 1 < len(sp.U0):
                sp.U0[k + 1] = torch.tensor(u, dtype=DT); sp.l0[k + 1] = l
            else:
                sp.U0.append(torch.tensor(u, dtype=DT)); sp.l0.append(l)
        path.refresh = refresh
    for e in np.arange(10.0, a.dmax + 1e-9, 10.0):
        path.add(float(e))
    hist = []
    for p in range(a.passes):
        rel = W.fit_chain(path, D, Ut, lt, rounds=4)
        Un, _ = path(D)
        dn = (Un - Ut).norm(dim=1) / (Ut - torch.tensor(z["U"][0], dtype=DT)[None]).norm(dim=1)
        hist.append(dict(pass_=p, fit_rel_err=rel, field_err_max=float(dn.max()),
                         field_err_at=float(D[int(dn.argmax())]), wall_s=time.time() - t0))
        print(hist[-1], flush=True)
    test = np.linspace(1.0, a.dmax - 0.1, 59)
    Un, ln = path(test)
    rows = []
    for k, d in enumerate(test):
        r = W.audit(prob, mesh, Un[k].numpy(), float(ln[k]))
        r["delta"] = float(d); rows.append(r)
    cut = np.array([r["worst_cut_over_V"] for r in rows]) * 100
    base = np.array([abs(r["base_shear_over_V"] - 1) for r in rows]) * 100
    seg = np.minimum((test // 10).astype(int), 2)
    summ = dict(ls=a.ls, near=a.near, seed=a.seed, start=a.start,
                worst_cut_max=float(cut.max()), worst_cut_median=float(np.median(cut)),
                worst_cut_at=float(test[int(cut.argmax())]),
                base_err_max=float(base.max()),
                worst_cut_max_by_segment=[float(cut[seg == k].max()) for k in range(3)],
                hist=hist, rows=rows, wall_s=time.time() - t0)
    print({k: v for k, v in summ.items() if k not in ("rows", "hist")}, flush=True)
    out = HERE / "runs" / "diag_chain_ls"
    out.mkdir(parents=True, exist_ok=True)
    (out / f"{a.ls}_{a.start}_near{a.near}_s{a.seed}.json").write_text(json.dumps(summ, indent=1))


if __name__ == "__main__":
    main()
