"""How small can the finite-element residual of this network be?

Diagnostic for the residual-trained network. The network of the study
(ArclengthPINN, 96 x 6 SiLU trunk, s * N ansatz) is fitted by plain
regression to the converged nodal displacement fields of the reference at
its 28 states (no physics term), and the assembled force residual of the
fitted network is then evaluated at those states. The result is the
residual floor this representation reaches when it is handed the answer;
a physics-trained network cannot do better than that floor.

Also reported: the residual of the reference fields themselves (should be
below the solver tolerance, 5e-4 P_ref) and of the reference fields rounded
to the network's relative fit error, which shows how sensitive the force
residual is to a small displacement error.

Run:  python3.12 fe_fit_floor.py [ref_npz] [n_adam] [n_lbfgs]
Writes runs/fe_fit_floor.json
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from model import ArclengthPINN                                            # noqa: E402
from csfm_fe_torch import DT, FEModel, ORACLE                              # noqa: E402
from oracle_rho_sweep import RHO_NOM, deepbeam_rho                         # noqa: E402
from fe_arclength import FENet                                             # noqa: E402

torch.set_default_dtype(DT)


def resid(fem, U):
    with torch.no_grad():
        F = fem.internal_force(U)
    return (F[:, fem.free].norm(dim=1) / fem.P_ref).numpy()


def main() -> None:
    npz = Path(sys.argv[1]) if len(sys.argv) > 1 else \
        ORACLE / "mesh_pred_40x20_L0.00_u.npz"
    n_adam = int(sys.argv[2]) if len(sys.argv) > 2 else 6000
    n_lb = int(sys.argv[3]) if len(sys.argv) > 3 else 500
    torch.set_num_threads(3)
    d = np.load(npz)
    fem = FEModel(deepbeam_rho(RHO_NOM))
    S = float(d["delta"].max())
    ok = d["converged"]
    U_ref = torch.tensor(d["u"][ok], dtype=DT)
    s = torch.tensor(d["delta"][ok] / S, dtype=DT)[:, None]
    lam_ref = torch.tensor(d["lam"][ok], dtype=DT)
    r_ref = resid(fem, U_ref)
    print(f"reference fields: max |R|/P = {r_ref.max():.2e} "
          f"({ok.sum()} states)")
    # sensitivity: perturb the reference by a smooth 0.1 % relative error
    rng = np.random.default_rng(0)
    for rel in (1e-4, 1e-3, 1e-2):
        noise = rel * U_ref.abs().max(1, keepdim=True).values \
            * torch.tensor(rng.normal(size=U_ref.shape), dtype=DT)
        noise[:, fem.fixed] = 0.0
        noise[:, fem.patch_y] = 0.0
        print(f"  reference + {rel:.0e} x max|u| random nodal error: "
              f"max |R|/P = {resid(fem, U_ref + noise).max():.2e}")

    net = ArclengthPINN(width=96, depth=6).to(DT)
    fn = FENet(net, fem, "hard", S)
    opt = torch.optim.Adam(net.parameters(), lr=1e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, n_adam, 1e-5)
    t0 = time.time()

    def fit_loss():
        U, lam, _ = fn(s)
        return (((U - U_ref) / S) ** 2).sum(1).mean() \
            + ((lam - lam_ref) ** 2).mean()
    hist = []
    for it in range(n_adam):
        loss = fit_loss()
        opt.zero_grad(); loss.backward(); opt.step(); sched.step()
        if it % 1000 == 0 or it == n_adam - 1:
            with torch.no_grad():
                U, _, _ = fn(s)
            rel = float(((U - U_ref).norm(dim=1)
                         / U_ref.norm(dim=1)).max())
            r = resid(fem, U)
            hist.append(dict(it=it, fit=float(loss), rel_err=rel,
                             rmax=float(r.max()), rmed=float(np.median(r))))
            print(f"adam {it:5d} fit {float(loss):.2e} rel err {rel:.2e} "
                  f"max|R|/P {r.max():.2e} median {np.median(r):.2e} "
                  f"{time.time() - t0:.0f}s", flush=True)
    lb = torch.optim.LBFGS(net.parameters(), lr=1.0, max_iter=n_lb,
                           history_size=50, line_search_fn="strong_wolfe")

    def closure():
        lb.zero_grad(); l_ = fit_loss(); l_.backward(); return l_
    lb.step(closure)
    with torch.no_grad():
        U, _, _ = fn(s)
    rel = float(((U - U_ref).norm(dim=1) / U_ref.norm(dim=1)).max())
    r = resid(fem, U)
    hist.append(dict(it="lbfgs", fit=float(fit_loss()), rel_err=rel,
                     rmax=float(r.max()), rmed=float(np.median(r))))
    print(f"L-BFGS fit {hist[-1]['fit']:.2e} rel err {rel:.2e} "
          f"max|R|/P {r.max():.2e} median {np.median(r):.2e}")
    json.dump(dict(ref_resid_max=float(r_ref.max()), hist=hist,
                   per_state=r.tolist()),
              open(HERE / "runs" / "fe_fit_floor.json", "w"), indent=1)
    torch.save(net.state_dict(), HERE / "runs" / "fe_fit_floor.pt")


if __name__ == "__main__":
    main()
