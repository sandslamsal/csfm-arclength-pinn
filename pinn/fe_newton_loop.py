"""Path network trained with the tangent stiffness in the loop.

Every route of Section 6.6 asks the network to bring its field into
equilibrium through a loss minimized by first-order or quasi-Newton steps on
its weights, and none reaches the cracked equilibrium. The solvers that do
(the references, and the nodal inverse of the mesh-based study) take Newton
steps with the exact tangent stiffness. Here the network is trained with
those steps in the loop:

  each round, at path positions s_i (fresh draws, and the points of the new
  part of the window), the network's own nodal field is corrected by the
  reference corrector (LM-damped Newton, exact tangent, force-residual
  criterion 5e-4 P_ref) and the network is then fitted to the corrected
  fields and their load factors.

No reference curve or field enters: the targets are the network's own
predictions after Newton correction. The window grows as in the staged
training. The representation is the network with one output per free degree
of freedom of the reference mesh (fe_nodal.NodalPathNet), the only one of
the study that represents the converged field (Section 6.6).

Test: the raw network output, without correction, at path positions that
were never corrected, checked as a free body (fe_audit.audit_fields) and
against the Newton-converged state at the same deflection.

Modes:
  floor   fit to the stored path-B states (28) and test at the midpoints
  train   training with Newton targets only (no reference data)

Run:  python3.12 fe_newton_loop.py floor
      python3.12 fe_newton_loop.py train --out runs/fe_newton_loop
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path as P_

import numpy as np
import torch

HERE = P_(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(1, str(HERE.parent / "oracle"))
from csfm_fe_torch import DT, FEModel, ORACLE                              # noqa: E402
from fe_audit import audit_fields                                          # noqa: E402
from fe_nodal import NodalPathNet, Path, lbfgs                             # noqa: E402
from oracle_rho_sweep import RHO_NOM, deepbeam_rho                         # noqa: E402
import network_predictor as npd                                            # noqa: E402

torch.set_default_dtype(DT)
S_FULL = 7.0
RIDGE = 1e-8          # Tikhonov weight of the output layer, relative


BENCH = "deepbeam"


def setup():
    prob, mesh, _, _ = npd.setup(BENCH)
    correct, readout, free, ctrl, sign = npd.make_corrector(BENCH, prob, mesh)
    if BENCH == "corbel":
        from corbel import corbel
        fem = FEModel(corbel())
    else:
        fem = FEModel(deepbeam_rho(RHO_NOM))
    assert np.array_equal(fem.free.numpy(), free), "DOF sets differ"
    return prob, mesh, correct, readout, fem


def rows_summary(rows):
    sup = [abs(r["support_over_P"] - 1) for r in rows if r["support_over_P"] is not None]
    cut = [r["worst_cut_over_P"] for r in rows if r["worst_cut_over_P"] is not None]
    fre = [abs(r["free_resultant_y_over_P"]) for r in rows if r["free_resultant_y_over_P"] is not None]
    rn = [r["resid_2norm_over_Pref"] for r in rows]
    return dict(support_err_max=max(sup), worst_cut_max=max(cut),
                free_resultant_max=max(fre), resid_norm_max=max(rn),
                resid_norm_median=float(np.median(rn)))


def check(path, s_np, correct, readout, label):
    """Raw network output at s: free body, and distance to the Newton-
    converged state started from it."""
    s = torch.tensor(s_np, dtype=DT)[:, None]
    with torch.no_grad():
        U, lam = path(s)
    rows = audit_fields(path.fem, U, lam)
    out = []
    for k, sk in enumerate(s_np):
        d = float(path.S * sk)
        u0 = U[k].numpy()
        uc, ok, nit, rn, rn0 = correct(u0, d)
        lam_c = readout(uc)
        fr = path.fem.free.numpy()
        ferr = float(np.linalg.norm(u0[fr] - uc[fr]) / np.linalg.norm(uc[fr]))
        out.append(dict(delta=d, lam_net=float(lam[k]), lam_newton=lam_c,
                        newton_converged=bool(ok), newton_iters=nit,
                        field_err=ferr, **rows[k]))
    summ = rows_summary(rows)
    summ.update(field_err_max=max(o["field_err"] for o in out),
                lam_err_max=max(abs(o["lam_net"] / o["lam_newton"] - 1) for o in out
                                if o["newton_converged"]),
                newton_iters_max=max(o["newton_iters"] for o in out),
                all_converged=all(o["newton_converged"] for o in out))
    print(f"[{label}] n={len(s_np)} support err max {summ['support_err_max']:.4f} "
          f"worst cut {summ['worst_cut_max']:.4f} free res {summ['free_resultant_max']:.4f} "
          f"|R|/P max {summ['resid_norm_max']:.4f} | field err max {summ['field_err_max']:.2e} "
          f"lam err max {summ['lam_err_max']:.2e} Newton its max {summ['newton_iters_max']}",
          flush=True)
    return out, summ


def fit(path, s, Ut, lt, rounds=4, its=500):
    S = path.S

    def closure():
        path.net.zero_grad()
        U, lam = path(s)
        l_ = (((U - Ut) / S) ** 2).sum(1).mean() + ((lam - lt) ** 2).mean()
        l_.backward()
        return l_
    for _ in range(rounds):
        lbfgs(path.net.parameters(), closure, its)
    exact_output_layer(path, s, Ut)
    lam_params = list(path.net.lam.parameters())

    def closure_l():
        path.net.zero_grad()
        _, lam = path(s)
        l_ = ((lam - lt) ** 2).mean()
        l_.backward()
        return l_
    lbfgs(lam_params, closure_l, 500)
    with torch.no_grad():
        U, _ = path(s)
    return float(((U - Ut).norm(dim=1) / Ut.norm(dim=1).clamp(min=1e-12)).max())


def exact_output_layer(path, s, Ut):
    """The output layer is linear in its weights: given the trunk features at
    the target positions, solve it by regularized least squares on the field
    misfit divided by the plate travel delta = s S, |U - U_target| / delta.
    The path starts at delta = 0, so this is the misfit of the quotients
    U / (s S) = W h + b. (The wall pier's chain, fe_newton_loop_wall.py,
    divides by the same absolute travel, not by the distance from the start
    of a segment.)"""
    net, fem = path.net, path.fem
    with torch.no_grad():
        h = net.trunk(s)                                    # (n, width)
        A = torch.cat([h, torch.ones(h.shape[0], 1, dtype=DT)], 1)
        Y = Ut[:, fem.free] / (path.S * s)                  # U_free = s S (W h + b)
        mu = RIDGE * float((A * A).sum()) / A.shape[1]
        sol = torch.linalg.solve(A.T @ A + mu * torch.eye(A.shape[1], dtype=DT),
                                 A.T @ Y)                     # (width+1, n_free)
        net.out.weight.copy_(sol[:-1].T)
        net.out.bias.copy_(sol[-1])


def floor(a) -> None:
    prob, mesh, correct, readout, fem = setup()
    d = np.load(ORACLE / "mesh_pred_40x20_L0.00_u.npz")
    ok = d["converged"]
    S = float(d["delta"].max())
    torch.manual_seed(0)
    net = NodalPathNet(int(fem.free.sum()), width=a.width, depth=3)
    path = Path(net, fem, S)
    s = torch.tensor(d["delta"][ok] / S, dtype=DT)[:, None]
    rel = fit(path, s, torch.tensor(d["u"][ok], dtype=DT),
              torch.tensor(d["lam"][ok], dtype=DT), rounds=a.fit_rounds)
    print(f"fit to {int(ok.sum())} path-B states: rel err max {rel:.2e}")
    res = {}
    res["train"] = check(path, s.numpy()[:, 0], correct, readout, "training states")
    mid = (d["delta"][ok][:-1] + np.diff(d["delta"][ok]) / 2) / S
    res["mid"] = check(path, mid, correct, readout, "midpoints")
    # data-only baseline: linear interpolation of the two adjacent states
    Uk = d["u"][ok]; lk = d["lam"][ok]
    Ui = torch.tensor(0.5 * (Uk[:-1] + Uk[1:]), dtype=DT)
    li = torch.tensor(0.5 * (lk[:-1] + lk[1:]), dtype=DT)
    rows_i = audit_fields(fem, Ui, li)
    fr = fem.free.numpy(); fe = []; its = []
    for k in range(Ui.shape[0]):
        uc, okc, nit, rn, rn0 = correct(Ui[k].numpy(), float(mid[k] * S))
        fe.append(float(np.linalg.norm(Ui[k].numpy()[fr] - uc[fr]) / np.linalg.norm(uc[fr])))
        its.append(nit)
    si = rows_summary(rows_i); si.update(field_err_max=max(fe), newton_iters_max=max(its))
    print(f"[linear interpolation, midpoints] support err max {si['support_err_max']:.4f} "
          f"worst cut {si['worst_cut_max']:.4f} free res {si['free_resultant_max']:.4f} "
          f"|R|/P max {si['resid_norm_max']:.4f} | field err max {si['field_err_max']:.2e} "
          f"Newton its max {si['newton_iters_max']}", flush=True)
    res["interp"] = (rows_i, si)
    (HERE / "runs" / "fe_newton_loop_floor.json").write_text(json.dumps(
        dict(fit_rel_err=rel, width=a.width,
             train=dict(rows=res["train"][0], summary=res["train"][1]),
             mid=dict(rows=res["mid"][0], summary=res["mid"][1]),
             interp=dict(rows=res["interp"][0], summary=res["interp"][1])), indent=1))


def train(a) -> None:
    prob, mesh, correct, readout, fem = setup()
    out = HERE / a.out
    out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(a.seed)
    rng = np.random.default_rng(a.seed)
    net = NodalPathNet(int(fem.free.sum()), width=a.width, depth=3)
    path = Path(net, fem, S_FULL)
    t0 = time.time()
    stages = [float(v) for v in a.stages.split(",")]
    # elastic pre-training: the network's field starts as the linear-elastic
    # solution for the plate travel, as the staged training of the study does
    from newton_dc_predictor import elastic_unit_travel
    u_el = torch.tensor(elastic_unit_travel(prob, mesh), dtype=DT)
    sp = torch.linspace(0.02, stages[0] / S_FULL, 20, dtype=DT)[:, None]
    fit(path, sp, (sp * S_FULL) * u_el[None], torch.zeros(20, dtype=DT), rounds=1)
    S_s, S_u, S_l = [], [], []                 # accepted Newton targets
    log = []
    done_to = 0.0
    for S in stages:
        for rd in range(a.rounds):
            # positions: the grid of the window not yet covered, then
            # fresh random draws over the window
            grid = np.arange(a.h, S + 1e-9, a.h)
            new = grid[grid > done_to + 1e-9]
            draws = rng.uniform(0.0, S, a.n_draw)
            pts = np.r_[new, draws] if rd == 0 else draws
            s = torch.tensor(pts / S_FULL, dtype=DT)[:, None]
            with torch.no_grad():
                U, _ = path(s)
            n_ok = n_fb = its = 0
            # visit in order of deflection, so a failed start can fall back
            # to the nearest accepted state with the plate moved
            for k in np.argsort(pts):
                dk = float(pts[k])
                u0 = U[k].numpy()
                uc, ok, nit, rn, rn0 = correct(u0, dk)
                its += nit
                if not ok and S_s:
                    j = int(np.argmin(np.abs(np.array(S_s) - dk)))
                    uc, ok, nit, rn, rn0 = correct(S_u[j].copy(), dk)
                    its += nit; n_fb += ok
                if ok:
                    n_ok += 1
                    S_s.append(dk); S_u.append(uc); S_l.append(readout(uc))
            done_to = max(done_to, S)
            # fit to every accepted target so far
            st = torch.tensor(np.array(S_s) / S_FULL, dtype=DT)[:, None]
            rel = fit(path, st, torch.tensor(np.array(S_u), dtype=DT),
                      torch.tensor(np.array(S_l), dtype=DT), rounds=a.fit_rounds)
            row = dict(S=S, round=rd, n_pts=len(pts), n_ok=n_ok, n_fallback=int(n_fb),
                       newton_iters=its, n_targets=len(S_s), fit_rel_err=rel,
                       wall_s=time.time() - t0)
            log.append(row)
            print(f"S={S:4.1f} rd {rd}: {n_ok}/{len(pts)} corrected "
                  f"({n_fb} from fallback), {its} Newton its, {len(S_s)} targets, "
                  f"fit err {rel:.2e}, {time.time()-t0:.0f}s", flush=True)
        torch.save(net.state_dict(), out / f"net_S{S:g}.pt")
    # test: positions never corrected
    test = rng.uniform(0.05, S_FULL, a.n_test) / S_FULL
    rows, summ = check(path, np.sort(test), correct, readout, "unseen positions")
    # load-deflection curve of the network (its load-factor output)
    sc = torch.linspace(0, 1, 141, dtype=DT)[:, None]
    with torch.no_grad():
        _, lc = path(sc)
    curve = dict(delta=(sc[:, 0] * S_FULL).tolist(), lam=lc.tolist())
    lam = np.array(curve["lam"]); k = int(np.argmax(lam))
    print(f"network peak {lam[k]:.4f} at {curve['delta'][k]:.2f} mm", flush=True)
    json.dump(dict(log=log, test=dict(rows=rows, summary=summ), curve=curve,
                   targets=dict(delta=S_s, lam=S_l), args=vars(a),
                   wall_s=time.time() - t0), open(out / "result.json", "w"), indent=1)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["floor", "train"])
    ap.add_argument("--out", default="runs/fe_newton_loop")
    ap.add_argument("--stages", default="1,2,3,4,5,6,7")
    ap.add_argument("--rounds", type=int, default=3)
    ap.add_argument("--h", type=float, default=0.25)
    ap.add_argument("--n_draw", type=int, default=8)
    ap.add_argument("--n_test", type=int, default=20)
    ap.add_argument("--width", type=int, default=64)
    ap.add_argument("--fit_rounds", type=int, default=4)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--ridge", type=float, default=1e-8)
    ap.add_argument("--bench", default="deepbeam", choices=["deepbeam", "corbel"])
    ap.add_argument("--S_full", type=float, default=7.0)
    ap.add_argument("--threads", type=int, default=2)
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    global RIDGE, BENCH, S_FULL
    RIDGE, BENCH, S_FULL = a.ridge, a.bench, a.S_full
    floor(a) if a.mode == "floor" else train(a)


if __name__ == "__main__":
    main()
