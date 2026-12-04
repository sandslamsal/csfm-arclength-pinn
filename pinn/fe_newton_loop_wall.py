"""Path network trained with the tangent stiffness in the loop: wall pier VK1.

Same procedure as fe_newton_loop.py (Newton corrections of the network's
own predictions, exact tangent, reference criterion, no reference data),
for the wall pier, whose field starts from the state under the axial load N
alone and whose control is the horizontal travel of the lateral patch:

    U(s) = U_N + scatter_free(s S (W h(s) + b)),   U_patch,x = S s,

where U_N is the converged state under N alone (no lateral travel).

The path is a chain of such networks, each covering at most --seg mm of
travel and starting from the end state of the previous one:

    U(d) = U_k + scatter_free(t L_k (W_k h_k(t) + b_k)),   t = (d - d_k) / L_k,

with U_k the network's state at the end of segment k-1 (U_0 = U_N), so the
path is continuous by construction. With --seg >= S_full it is the single
network of fe_newton_loop.py. A segment is added when the window of the
training passes the end of the last one; until then the last segment is
extrapolated, as the single network is.

Free-body check of a nodal field (residual r = F_int - F_dead, reactions at
the clamped base and the patch): base shear and patch force against the
network's lambda V_ref, resultants of the free nodes, and the worst
horizontal section cut (free nodes above the cut).

Run:  python3.12 fe_newton_loop_wall.py --out runs/fe_newton_loop_wall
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
from csfm_fe_torch import DT                                               # noqa: E402
from fe_nodal import NodalPathNet, lbfgs                                   # noqa: E402
import network_predictor as npd                                            # noqa: E402
from arclength_oracle_vk1 import assemble_vk1, elastic_warmstart_vk1       # noqa: E402

torch.set_default_dtype(DT)
RIDGE = 1e-6


class WallPath:
    def __init__(self, net, free, ctrl, base, S):
        self.net, self.S = net, S
        self.free = torch.tensor(free)
        self.ctrl = torch.tensor(ctrl, dtype=torch.long)
        self.base = torch.tensor(base, dtype=DT)

    def __call__(self, s):
        o, lam = self.net(s)
        U = self.base[None].repeat(s.shape[0], 1)
        U[:, self.free] = U[:, self.free] + o * self.S
        U[:, self.ctrl] = (self.S * s)
        return U, lam[:, 0]


class SegView:
    """Segment k of a SegPath in its local coordinate t, with the attributes
    that fit() and exact_output_layer() use (net, S, base, free)."""

    def __init__(self, sp, k):
        self.sp, self.k = sp, k
        self.net, self.free = sp.nets[k], sp.free
        self.d0 = sp.starts()[k]
        self.S = sp.ends[k] - self.d0
        self.base = sp.U0[k]

    def __call__(self, t):
        o, lam = self.net(t)
        U = self.base[None].repeat(t.shape[0], 1)
        U[:, self.free] = U[:, self.free] + o * self.S
        U[:, self.sp.ctrl] = self.d0 + self.S * t
        return U, self.sp.l0[self.k] + lam[:, 0]


class SegPath:
    """Chain of path networks along the patch travel d (mm)."""

    def __init__(self, free, ctrl, u_N, make_net):
        self.free = torch.tensor(free)
        self.ctrl = torch.tensor(ctrl, dtype=torch.long)
        self.make_net = make_net
        self.nets, self.ends = [], []
        self.U0 = [torch.tensor(u_N, dtype=DT)]
        self.l0 = [0.0]

    def starts(self):
        return [0.0] + self.ends[:-1]

    def add(self, end):
        net = self.make_net()
        if self.nets:
            net.load_state_dict(self.nets[-1].state_dict())
            self.refresh(len(self.nets) - 1)
        self.nets.append(net); self.ends.append(float(end))
        if len(self.U0) < len(self.nets):
            self.U0.append(self.U0[-1].clone()); self.l0.append(self.l0[-1])

    def refresh(self, k):
        """Start of segment k+1 = end state of segment k."""
        v = SegView(self, k)
        with torch.no_grad():
            U, lam = v(torch.ones(1, 1, dtype=DT))
        if k + 1 < len(self.U0):
            self.U0[k + 1] = U[0].clone(); self.l0[k + 1] = float(lam[0])
        else:
            self.U0.append(U[0].clone()); self.l0.append(float(lam[0]))

    def segment_of(self, d):
        k = int(np.searchsorted(np.array(self.ends), d - 1e-9))
        return min(k, len(self.nets) - 1)

    def __call__(self, d_np):
        """States at travels d_np (mm); beyond the last end the last segment
        is extrapolated."""
        d_np = np.atleast_1d(np.asarray(d_np, float))
        Us, ls = [None] * len(d_np), [None] * len(d_np)
        ks = np.array([self.segment_of(d) for d in d_np])
        for k in np.unique(ks):
            idx = np.where(ks == k)[0]
            v = SegView(self, int(k))
            t = torch.tensor((d_np[idx] - v.d0) / v.S, dtype=DT)[:, None]
            with torch.no_grad():
                U, lam = v(t)
            for j, i in enumerate(idx):
                Us[i], ls[i] = U[j], lam[j]
        return torch.stack(Us), torch.stack(ls)


def fit_chain(sp, D, Ut, lt, rounds):
    """Fit the segments in order, each on the targets inside it, then pass
    its end state on as the start of the next."""
    D = np.asarray(D); rel = 0.0
    for k in range(len(sp.nets)):
        d0, d1 = sp.starts()[k], sp.ends[k]
        m = (D > d0 + 1e-9) & (D <= d1 + 1e-9) if k < len(sp.nets) - 1 else (D > d0 + 1e-9)
        if m.sum() == 0:
            continue
        v = SegView(sp, k)
        t = torch.tensor((D[m] - d0) / v.S, dtype=DT)[:, None]
        rel = max(rel, fit(v, t, Ut[torch.tensor(m)], lt[torch.tensor(m)], rounds=rounds))
        if k + 1 < len(sp.nets):
            sp.refresh(k)
    return rel


def exact_output_layer(path, s, Ut):
    """(W, b) by regularized least squares on the field misfit divided by the
    absolute plate travel d = d_k + t L_k, as in fe_newton_loop.py (where
    d_k = 0). Dividing by the distance t L_k from the start of the segment
    instead magnifies the error that the convergence criterion leaves in a
    target close to the start by 1 / (t L_k), and one such target spoils the
    fit of the whole segment (diag_chain_output_layer.py)."""
    net = path.net
    d0 = getattr(path, "d0", 0.0)
    with torch.no_grad():
        h = net.trunk(s)
        dist = path.S * s                                   # travel from the start
        trav = d0 + dist                                    # absolute travel
        A = torch.cat([h, torch.ones(h.shape[0], 1, dtype=DT)], 1) * (dist / trav)
        Y = (Ut - path.base[None])[:, path.free] / trav
        mu = RIDGE * float((A * A).sum()) / A.shape[1]
        sol = torch.linalg.solve(A.T @ A + mu * torch.eye(A.shape[1], dtype=DT), A.T @ Y)
        net.out.weight.copy_(sol[:-1].T)
        net.out.bias.copy_(sol[-1])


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

    def closure_l():
        path.net.zero_grad()
        _, lam = path(s)
        l_ = ((lam - lt) ** 2).mean()
        l_.backward()
        return l_
    lbfgs(list(path.net.lam.parameters()), closure_l, 500)
    with torch.no_grad():
        U, _ = path(s)
    # field misfit relative to the field measured from the state under N alone
    # (relative to U_target - base it is inflated at targets close to a start)
    uN = path.sp.U0[0] if hasattr(path, "sp") else path.base
    return float(((U - Ut).norm(dim=1) / (Ut - uN[None]).norm(dim=1).clamp(min=1e-12)).max())


def audit(prob, mesh, u, lam_net, n_cuts=15):
    r = assemble_vk1(u, prob, mesh)[1] - mesh.F_dead
    V = lam_net * abs(prob.V_ref)
    nd = mesh.ndof
    xd = np.zeros(nd, bool); xd[0::2] = True
    fixed = np.zeros(nd, bool); fixed[mesh.fixed] = True
    pres = fixed.copy(); pres[mesh.load_dofs] = True
    free = ~pres
    y = np.repeat(np.asarray(mesh.xy)[:, 1], 2)
    H = float(np.asarray(mesh.xy)[:, 1].max())
    worst = 0.0
    for c in np.linspace(0.0, H, n_cuts + 2)[1:-1]:
        worst = max(worst, abs(float(r[free & xd & (y > c)].sum())))
    return dict(lam=float(lam_net),
                base_shear_over_V=float(-r[fixed & xd].sum()) / V,
                patch_over_V=float(r[mesh.load_dofs].sum()) / V,
                free_resultant_x_over_V=float(r[free & xd].sum()) / V,
                free_resultant_y_over_V=float(r[free & ~xd].sum()) / V,
                worst_cut_over_V=worst / V,
                resid_2norm_over_Vref=float(np.linalg.norm(r[free])) / abs(prob.V_ref))


def check(path, d_np, prob, mesh, correct, readout, label):
    U, lam = path(d_np)
    out = []
    base = path.U0[0].numpy(); fr = path.free.numpy()
    for k, dk in enumerate(d_np):
        d = float(dk)
        u0 = U[k].numpy()
        row = audit(prob, mesh, u0, float(lam[k]))
        uc, ok, nit, rn, rn0 = correct(u0, d)
        row.update(delta=d, lam_newton=readout(uc), newton_converged=bool(ok),
                   newton_iters=nit,
                   field_err=float(np.linalg.norm((u0 - uc)[fr]) / np.linalg.norm((uc - base)[fr])))
        out.append(row)
    conv = [o for o in out if o["newton_converged"]]
    summ = dict(base_shear_err_max=max(abs(o["base_shear_over_V"] - 1) for o in out),
                patch_err_max=max(abs(o["patch_over_V"] - 1) for o in out),
                worst_cut_max=max(o["worst_cut_over_V"] for o in out),
                free_resultant_max=max(max(abs(o["free_resultant_x_over_V"]),
                                           abs(o["free_resultant_y_over_V"])) for o in out),
                field_err_max=max(o["field_err"] for o in conv) if conv else None,
                lam_err_max=max(abs(o["lam"] / o["lam_newton"] - 1) for o in conv) if conv else None,
                newton_iters_max=max(o["newton_iters"] for o in out),
                n_converged=len(conv), n=len(out))
    print(f"[{label}] {summ}", flush=True)
    return out, summ


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="runs/fe_newton_loop_wall")
    ap.add_argument("--S_full", type=float, default=45.0)
    ap.add_argument("--stages", default="5,10,15,20,25,30,35,40,45")
    ap.add_argument("--rounds", type=int, default=3)
    ap.add_argument("--h", type=float, default=1.0)
    ap.add_argument("--n_draw", type=int, default=8)
    ap.add_argument("--n_test", type=int, default=20)
    ap.add_argument("--width", type=int, default=64)
    ap.add_argument("--fit_rounds", type=int, default=4)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--ridge", type=float, default=1e-6)
    ap.add_argument("--seg", type=float, default=10.0,
                    help="largest travel covered by one network of the chain (mm)")
    a = ap.parse_args()
    global RIDGE
    RIDGE = a.ridge
    torch.set_num_threads(a.threads)
    torch.manual_seed(a.seed)
    rng = np.random.default_rng(a.seed)
    out = HERE / a.out
    out.mkdir(parents=True, exist_ok=True)
    prob, mesh, _, _ = npd.setup("wall")
    correct, readout, free, ctrl, sign = npd.make_corrector("wall", prob, mesh)
    t0 = time.time()
    # state under N alone
    u_N, okN, _, _, _ = correct(elastic_warmstart_vk1(0.0, prob, mesh), 0.0)
    print(f"state under N alone: converged {okN}", flush=True)
    u_unit = elastic_warmstart_vk1(1.0, prob, mesh) - elastic_warmstart_vk1(0.0, prob, mesh)
    S_FULL = a.S_full
    path = SegPath(free, list(ctrl), u_N,
                   lambda: NodalPathNet(int(free.sum()), width=a.width, depth=3))
    path.add(min(a.seg, S_FULL))
    stages = [float(v) for v in a.stages.split(",")]
    v0 = SegView(path, 0)
    dp = np.linspace(0.02 * S_FULL, stages[0], 20)
    tp = torch.tensor(dp / v0.S, dtype=DT)[:, None]
    fit(v0, tp, v0.base[None] + torch.tensor(dp, dtype=DT)[:, None] * torch.tensor(u_unit, dtype=DT)[None],
        torch.zeros(20, dtype=DT), rounds=1)
    S_s, S_u, S_l, log = [], [], [], []
    done_to = 0.0
    for S in stages:
        for rd in range(a.rounds):
            grid = np.arange(a.h, S + 1e-9, a.h)
            new = grid[grid > done_to + 1e-9]
            draws = rng.uniform(0.0, S, a.n_draw)
            pts = np.r_[new, draws] if rd == 0 else draws
            U, _ = path(pts)
            n_ok = n_fb = its = 0
            for k in np.argsort(pts):
                dk = float(pts[k])
                uc, ok, nit, rn, rn0 = correct(U[k].numpy(), dk)
                its += nit
                if not ok and S_s:
                    j = int(np.argmin(np.abs(np.array(S_s) - dk)))
                    uc, ok, nit, rn, rn0 = correct(S_u[j].copy(), dk)
                    its += nit; n_fb += ok
                if ok:
                    n_ok += 1
                    S_s.append(dk); S_u.append(uc); S_l.append(readout(uc))
            done_to = max(done_to, S)
            while path.ends[-1] < S - 1e-9:
                path.add(min(path.ends[-1] + a.seg, S_FULL))
            rel = fit_chain(path, S_s, torch.tensor(np.array(S_u), dtype=DT),
                            torch.tensor(np.array(S_l), dtype=DT), rounds=a.fit_rounds)
            log.append(dict(S=S, round=rd, n_pts=len(pts), n_ok=n_ok, n_fallback=int(n_fb),
                            newton_iters=its, n_targets=len(S_s), fit_rel_err=rel,
                            n_segments=len(path.nets),
                            wall_s=time.time() - t0))
            print(f"S={S:4.1f} rd {rd}: {n_ok}/{len(pts)} corrected ({n_fb} from fallback), "
                  f"{its} Newton its, {len(S_s)} targets, fit err {rel:.2e}, "
                  f"{time.time()-t0:.0f}s", flush=True)
        torch.save(dict(nets=[n_.state_dict() for n_ in path.nets], ends=path.ends,
                        U0=path.U0, l0=path.l0), out / f"net_S{S:g}.pt")
    test = np.sort(rng.uniform(1.0, S_FULL, a.n_test))
    rows, summ = check(path, test, prob, mesh, correct, readout, "unseen positions")
    dc = np.linspace(0.0, S_FULL, 181)
    _, lc = path(dc)
    lam = lc.numpy(); k = int(np.argmax(lam))
    print(f"network peak {lam[k]:.4f} at {dc[k]:.2f} mm "
          f"(path A 2.4348 at 33, path B 2.4330 at 33)", flush=True)
    json.dump(dict(log=log, test=dict(rows=rows, summary=summ),
                   curve=dict(delta=dc.tolist(), lam=lam.tolist()),
                   targets=dict(delta=S_s, lam=S_l), args=vars(a),
                   wall_s=time.time() - t0), open(out / "result.json", "w"), indent=1)


if __name__ == "__main__":
    main()
