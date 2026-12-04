"""Path network with one output per nodal degree of freedom.

Variant of fe_arclength.py for the case where a smooth coordinate network
cannot represent the equilibrium field accurately enough (fe_fit_floor.py:
the 96 x 6 coordinate network fitted to the converged reference keeps 5.6 %
relative error, which puts 35 to 240 % of the load out of balance).

The path parameter s (and, for a family, the design parameter theta) feeds a
small multilayer perceptron whose last layer has one output per free
degree of freedom of the reference mesh:

    U_free(s) = s * S_max * W h(s, theta),   lambda(s) = s * N_lam(s, theta),
    U_patch = -S_max * s (rigid platen, prescribed),  U_bearing = 0,

so any nodal field can be represented and the representation floor is
removed. The physics term is the same assembled residual as fe_arclength.py
(elastic-stiffness preconditioned) plus the platen equation; no reference
curve enters. Training: elastic pre-training, then L-BFGS stage by stage on
growing platen travel, with a fresh s grid each round.

Run:
  python3.12 fe_nodal.py fit   [npz]          # representation check
  python3.12 fe_nodal.py train --out runs/fe_nodal_pilot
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
sys.path.insert(0, str(HERE))
from csfm_fe_torch import DT, FEModel, ORACLE                              # noqa: E402
from fe_arclength import _Solve, elastic_solution                          # noqa: E402
from fe_audit import audit_fields                                          # noqa: E402
sys.path.insert(0, str(ORACLE))
from oracle_rho_sweep import RHO_NOM, deepbeam_rho                         # noqa: E402

torch.set_default_dtype(DT)


class NodalPathNet(nn.Module):
    def __init__(self, n_free: int, n_par: int = 0, width: int = 64,
                 depth: int = 3):
        super().__init__()
        layers, d = [], 1 + n_par
        for _ in range(depth):
            layers += [nn.Linear(d, width), nn.SiLU()]
            d = width
        self.trunk = nn.Sequential(*layers)
        self.out = nn.Linear(width, n_free)
        lam_layers, d = [], 1 + n_par
        for _ in range(3):
            lam_layers += [nn.Linear(d, 32), nn.SiLU()]
            d = 32
        lam_layers += [nn.Linear(32, 1)]
        self.lam = nn.Sequential(*lam_layers)
        with torch.no_grad():
            self.out.weight.mul_(0.1); self.out.bias.zero_()

    def forward(self, s, theta=None):
        z = s if theta is None else torch.cat([s, theta], 1)
        return s * self.out(self.trunk(z)), s * self.lam(z)[:, 0:1]


class Path:
    def __init__(self, net: NodalPathNet, fem: FEModel, S_max: float):
        self.net, self.fem, self.S = net, fem, S_max
        self.fr = fem.free

    def __call__(self, s, theta=None):
        o, lam = self.net(s, theta)
        U = torch.zeros(s.shape[0], self.fem.ndof, dtype=DT)
        U[:, self.fr] = o * self.S
        U[:, self.fem.patch_y] = -(self.S * s)
        return U, lam[:, 0]


W_PRE, W_RAW, W_MULTI = 1.0, 0.0, 0.0
_BLOCKS = None


def block_index(fem: FEModel, levels=(2, 4, 8, 16, 32, 10 ** 6)):
    """For each level l, the block id of every free DOF: nodes grouped in
    l x l squares of the structured grid, x and y components kept apart;
    the last level is the whole member. Summing the residual over a block
    gives the resultant force on that free body, so penalizing every level
    controls force balance at every scale, which neither the nodal 2-norm
    (blind to coherent small residuals) nor the elastic-preconditioned norm
    (blind to residuals next to the bearings) does."""
    xy = fem.xy.numpy()
    dx = np.diff(np.unique(xy[:, 0]))[0]
    dy = np.diff(np.unique(xy[:, 1]))[0]
    i = np.rint(xy[:, 0] / dx).astype(int)
    j = np.rint(xy[:, 1] / dy).astype(int)
    fr = fem.free.numpy()
    node = np.arange(fem.ndof) // 2
    comp = np.arange(fem.ndof) % 2
    out = []
    for lv in levels:
        bid = ((i[node] // lv) * 100003 + (j[node] // lv)) * 2 + comp
        _, inv = np.unique(bid[fr], return_inverse=True)
        out.append((torch.tensor(inv, dtype=torch.long), int(inv.max()) + 1))
    return out


def multiscale(Rf: torch.Tensor, blocks) -> torch.Tensor:
    tot = torch.zeros((), dtype=DT)
    for idx, nb in blocks:
        S = torch.zeros(Rf.shape[0], nb, dtype=DT)
        S.index_add_(1, idx, Rf)
        tot = tot + (S ** 2).sum(1).mean()
    return tot


def phys_loss(path: Path, s, lu, w_P=1.0, theta=None):
    """Residual in two norms: the elastic-preconditioned one (displacement
    units) and the raw force norm. The preconditioned norm alone lets
    residual forces sit at nodes next to the bearings, where the elastic
    flexibility is small, so the raw norm is added to keep the free-body
    resultants balanced."""
    fem = path.fem
    U, lam = path(s, theta)
    F = fem.internal_force(U)
    L_eq = torch.zeros((), dtype=DT)
    if W_PRE > 0:
        z = _Solve.apply(F[:, fem.free], lu)
        L_eq = L_eq + W_PRE * (z ** 2).sum(1).mean() / path.S ** 2
    if W_RAW > 0:
        L_eq = L_eq + W_RAW * ((F[:, fem.free] / fem.P_ref) ** 2).sum(1).mean()
    if W_MULTI > 0:
        global _BLOCKS
        if _BLOCKS is None:
            _BLOCKS = block_index(fem)
        L_eq = L_eq + W_MULTI * multiscale(F[:, fem.free] / fem.P_ref,
                                           _BLOCKS)
    r_P = (F[:, fem.patch_y].sum(1) + lam * fem.P_ref) / fem.P_ref
    L_P = (r_P ** 2).mean()
    return L_eq + w_P * L_P, dict(eq=float(L_eq), P=float(L_P))


def lbfgs(params, closure, n):
    opt = torch.optim.LBFGS(params, lr=1.0, max_iter=n, history_size=100,
                            tolerance_grad=1e-12, tolerance_change=1e-15,
                            line_search_fn="strong_wolfe")
    opt.step(closure)


def report(path, s, ref=None, theta=None):
    with torch.no_grad():
        U, lam = path(s, theta)
    rows = audit_fields(path.fem, U, lam)
    for k, r in enumerate(rows):
        r["delta"] = float(path.S * s[k, 0])
        if ref is not None:
            r["lam_ref"] = float(np.interp(r["delta"], ref[0], ref[1]))
    return rows


def show(rows):
    print(f"{'delta':>6}{'lam':>8}{'ref':>8}{'supp/P':>8}{'cut/P':>8}"
          f"{'freeRy':>8}{'edgeRy':>8}{'|R|/P':>8}")
    for r in rows:
        print(f"{r['delta']:6.2f}{r['lam']:8.4f}"
              f"{r.get('lam_ref', float('nan')):8.4f}"
              f"{r['support_over_P']:8.3f}{r['worst_cut_over_P']:8.3f}"
              f"{r['free_resultant_y_over_P']:8.3f}"
              f"{r['edge_resultant_y_over_P']:8.3f}"
              f"{r['resid_2norm_over_Pref']:8.4f}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["fit", "train"])
    ap.add_argument("--npz", default=str(ORACLE /
                                         "mesh_pred_40x20_L0.00_u.npz"))
    ap.add_argument("--out", default="runs/fe_nodal_pilot")
    ap.add_argument("--stages", default="0.5,2,4,7")
    ap.add_argument("--rounds", type=int, default=6)
    ap.add_argument("--lbfgs", type=int, default=150)
    ap.add_argument("--n_s", type=int, default=28)
    ap.add_argument("--threads", type=int, default=3)
    ap.add_argument("--w_pre", type=float, default=1.0)
    ap.add_argument("--w_raw", type=float, default=0.0)
    ap.add_argument("--w_multi", type=float, default=0.0)
    a = ap.parse_args()
    global W_PRE, W_RAW, W_MULTI
    W_PRE, W_RAW, W_MULTI = a.w_pre, a.w_raw, a.w_multi
    torch.set_num_threads(a.threads)
    torch.manual_seed(0)
    fem = FEModel(deepbeam_rho(RHO_NOM))
    nf = int(fem.free.sum())
    d = np.load(a.npz)
    ref = (np.r_[0.0, d["delta"]], np.r_[0.0, d["lam"]])
    net = NodalPathNet(nf)
    t0 = time.time()

    if a.mode == "fit":
        S = float(d["delta"].max())
        path = Path(net, fem, S)
        s = torch.tensor(d["delta"] / S, dtype=DT)[:, None]
        Ur = torch.tensor(d["u"], dtype=DT)
        lr = torch.tensor(d["lam"], dtype=DT)

        def closure():
            net.zero_grad()
            U, lam = path(s)
            l_ = (((U - Ur) / S) ** 2).sum(1).mean() \
                + ((lam - lr) ** 2).mean()
            l_.backward()
            return l_
        for _ in range(4):
            lbfgs(net.parameters(), closure, 500)
        with torch.no_grad():
            U, _ = path(s)
        print("fit rel err max %.2e" % float(((U - Ur).norm(dim=1)
                                              / Ur.norm(dim=1)).max()))
        show(report(path, s[3::4], ref))
        return

    out = HERE / a.out
    out.mkdir(parents=True, exist_ok=True)
    u_el, lam_el, K0 = elastic_solution(fem)
    from scipy.sparse.linalg import splu
    fr = fem.free.numpy()
    lu = splu(K0[fr][:, fr].tocsc())
    stages = [float(v) for v in a.stages.split(",")]
    # elastic pre-training at the first stage's travel
    path = Path(net, fem, stages[0])
    uel = torch.tensor(u_el, dtype=DT)
    sp = torch.linspace(0.05, 1.0, 20, dtype=DT)[:, None]

    def pre_closure():
        net.zero_grad()
        U, lam = path(sp)
        tgt = sp * stages[0] * uel[None]
        l_ = (((U - tgt) / stages[0]) ** 2).sum(1).mean() \
            + ((lam - sp[:, 0] * stages[0] * lam_el) ** 2).mean()
        l_.backward()
        return l_
    lbfgs(net.parameters(), pre_closure, 300)
    print(f"pre-train done {time.time() - t0:.0f}s", flush=True)
    log = []
    g = torch.Generator().manual_seed(1)
    for S in stages:
        path.S = S
        for rd in range(a.rounds):
            s = ((torch.arange(a.n_s, dtype=DT)
                  + torch.rand(a.n_s, generator=g)) / a.n_s)[:, None]

            def closure():
                net.zero_grad()
                l_, _ = phys_loss(path, s, lu)
                l_.backward()
                return l_
            lbfgs(net.parameters(), closure, a.lbfgs)
            _, parts = phys_loss(path, s, lu)
            rows = report(path, s)
            parts.update(S=S, round=rd, wall=time.time() - t0,
                         worst_cut=max(r["worst_cut_over_P"] or 0
                                       for r in rows[2:]),
                         supp_err=max(abs((r["support_over_P"] or 1) - 1)
                                      for r in rows[2:]))
            log.append(parts)
            print(f"S={S:4.1f} round {rd} eq {parts['eq']:.2e} "
                  f"P {parts['P']:.2e} worst cut {parts['worst_cut']:.3f} "
                  f"supp err {parts['supp_err']:.3f}  "
                  f"{time.time() - t0:.0f}s", flush=True)
        torch.save(net.state_dict(), out / f"net_S{S:g}.pt")
    s_eval = torch.tensor(np.arange(1, 29) * 0.25 / stages[-1],
                          dtype=DT)[:, None]
    rows = report(path, s_eval, ref)
    show(rows)
    lam = np.array([r["lam"] for r in rows])
    lref = np.array([r["lam_ref"] for r in rows])
    summ = dict(peak=float(lam.max()), peak_ref=float(lref.max()),
                peak_err_pct=float((lam.max() / lref.max() - 1) * 100),
                rms=float(np.sqrt(((lam - lref) ** 2).mean())),
                worst_cut=max(r["worst_cut_over_P"] for r in rows),
                wall_s=time.time() - t0)
    print(json.dumps(summ, indent=1))
    json.dump(dict(summary=summ, rows=rows, log=log, args=vars(a)),
              open(out / "result.json", "w"), indent=1)


if __name__ == "__main__":
    main()
