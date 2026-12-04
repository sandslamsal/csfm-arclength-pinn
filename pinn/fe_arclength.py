"""Arc-length network trained on the finite-element equilibrium residual.

Same network as the strong-form study (ArclengthPINN: trunk on (x/L, y/H, s),
load-factor head on s, hard s * N ansatz) and the same elastic pre-training
and arc-length loss. What changes is the physics term. Instead of the
strong-form residual div(sigma) evaluated by automatic differentiation plus
three boundary penalties, the network is evaluated at the nodes of the
reference's constant-strain-triangle mesh and the assembled residual

    R(u, lambda) = F_int(u) - lambda f_ext

is driven to zero on the free degrees of freedom. On this residual the
traction-free edges are natural boundary conditions (a free edge node simply
has R = 0, there is no separate edge penalty to trade away), the bearing
DOFs are set to zero exactly, and the loaded patch is a rigid platen as in
the reference solver: its nodes share one vertical displacement -delta(s),
and the platen equation sum F_int,y(patch) + lambda P_ref = 0 links the
load factor to the field. Global vertical balance of the support reactions
then follows from R = 0. Only first derivatives of the law are needed.

Losses (per sampled s):
  L_eq  = || R_free ||^2 / P_ref^2
  L_P   = ( sum F_int,y(patch) + lambda P_ref )^2 / P_ref^2
  L_arc = ( (d delta / ds - S_max) / S_max )^2      (directional, as in the
                                                    corbel/wall/seed runs)
Total = L_eq + L_P + w_arc L_arc, fixed weights, no adaptive balancer.

Run:  python3.12 fe_arclength.py --out runs/fe_pilot [--patch soft|hard]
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
from model import ArclengthPINN                                            # noqa: E402
from csfm_fe_torch import DT, FEModel, ORACLE                              # noqa: E402
sys.path.insert(0, str(ORACLE))
from oracle_rho_sweep import RHO_NOM, deepbeam_rho                         # noqa: E402

torch.set_default_dtype(DT)
U0 = 1.0e-3


class _Solve(torch.autograd.Function):
    """y = K^-1 r for a fixed symmetric sparse K (LU factor), batched over
    rows of r; the adjoint of a symmetric solve is the same solve."""

    @staticmethod
    def forward(ctx, r, lu):
        ctx.lu = lu
        return torch.from_numpy(lu.solve(r.detach().numpy().T).T.copy())

    @staticmethod
    def backward(ctx, g):
        return torch.from_numpy(ctx.lu.solve(g.numpy().T).T.copy()), None


class FENet:
    """Wraps the network: nodal displacement vectors and lambda for a batch
    of s values, with the hard support and rigid-platen constraints."""

    def __init__(self, net: ArclengthPINN, fem: FEModel, patch: str,
                 S_max: float):
        self.net, self.fem, self.patch, self.S_max = net, fem, patch, S_max
        p = fem.prob
        self.L, self.H = p.L, p.H
        self.xyn = torch.stack([fem.xy[:, 0] / p.L, fem.xy[:, 1] / p.H], 1)
        self.keep = (~fem.fixed).to(DT)

    def delta_patch(self, s: torch.Tensor) -> torch.Tensor:
        """Platen deflection from the patch nodes only (cheap, for d/ds)."""
        pn = self.fem.patch_nodes
        n_s, npn = s.shape[0], len(pn)
        xy = self.xyn[pn].repeat(n_s, 1)
        out, _ = self.net(xy, s.repeat_interleave(npn, 0))
        uy = out[:, 1].reshape(n_s, npn) * U0 * self.H
        return -uy.mean(1)

    def __call__(self, s: torch.Tensor):
        """s: (n_s, 1) -> U (n_s, ndof), lam (n_s,), delta (n_s,)."""
        n_s, nn = s.shape[0], self.xyn.shape[0]
        xy = self.xyn.repeat(n_s, 1)
        ss = s.repeat_interleave(nn, 0)
        out, lam = self.net(xy, ss)
        ux = out[:, 0].reshape(n_s, nn) * U0 * self.L
        uy = out[:, 1].reshape(n_s, nn) * U0 * self.H
        U = torch.stack([ux, uy], 2).reshape(n_s, -1) * self.keep
        pn = self.fem.patch_nodes
        if self.patch == "hard":
            uy_p = -(self.S_max * s[:, 0])[:, None].expand(-1, len(pn))
        else:
            uy_p = uy[:, pn].mean(1, keepdim=True).expand(-1, len(pn))
        U = U.clone()
        U[:, self.fem.patch_y] = uy_p
        lam = lam.reshape(n_s, nn)[:, 0]
        return U, lam, -uy_p[:, 0]


class _SolveBatch(torch.autograd.Function):
    """z_k = A_k^-1 r_k for one LU factor per sampled state (the consistent
    tangent at that state, LM-damped); adjoint uses the transposed solve."""

    @staticmethod
    def forward(ctx, r, lus):
        ctx.lus = lus
        rn = r.detach().numpy()
        return torch.from_numpy(np.stack([lu.solve(rn[k])
                                          for k, lu in enumerate(lus)]))

    @staticmethod
    def backward(ctx, g):
        gn = g.numpy()
        return torch.from_numpy(np.stack(
            [lu.solve(gn[k], trans="T") for k, lu in enumerate(ctx.lus)])), \
            None


def tangent_lus(fn: "FENet", s: torch.Tensor, mu: float = 1e-3):
    """LM-damped consistent tangent K_t(u(s_k)) on the free DOFs for each
    sampled state, factorized once (refreshed every few iterations)."""
    from scipy.sparse import csr_matrix, identity
    from scipy.sparse.linalg import splu
    from torch.func import jacrev, vmap
    from csfm_fe_torch import membrane_hard
    fem = fn.fem
    mat = fem.prob.mat
    with torch.no_grad():
        U, _, _ = fn(s)
        eps = fem.strains(U)                                   # (n_s,ne,3)
    n_s, ne = eps.shape[0], eps.shape[1]

    def sig_one(e, rx, ry):
        sx, sy, txy = membrane_hard(e[0], e[1], e[2], rx, ry, mat)
        return torch.stack([sx, sy, txy])
    D = vmap(jacrev(sig_one))(eps.reshape(-1, 3),
                              fem.rx.repeat(n_s), fem.ry.repeat(n_s))
    D = D.reshape(n_s, ne, 3, 3)
    Ke = torch.einsum("eki,sekl,elj->seij", fem.B, D, fem.B) \
        * fem.vol[None, :, None, None]
    if not hasattr(fem, "_IJ"):
        ed = fem.edofs.numpy()
        fem._IJ = (np.repeat(ed, 6, axis=1).ravel(),
                   np.tile(ed, (1, 6)).ravel())
    I, J = fem._IJ
    fr = fem.free.numpy()
    lus = []
    for k in range(n_s):
        K = csr_matrix((Ke[k].detach().numpy().ravel(), (I, J)),
                       shape=(fem.ndof, fem.ndof))
        Kff = K[fr][:, fr]
        dscale = float(np.abs(Kff.diagonal()).mean())
        A = (Kff + mu * dscale * identity(Kff.shape[0])).tocsc()
        lus.append(splu(A))
    return lus


def losses(fn: FENet, s: torch.Tensor, w_arc: float, lu=None,
           w_P: float = 1.0):
    fem = fn.fem
    U, lam, delta = fn(s)
    F = fem.internal_force(U)
    r_free = F[:, fem.free] / fem.P_ref
    r_P = (F[:, fem.patch_y].sum(1) + lam * fem.P_ref) / fem.P_ref
    if lu is None:
        L_eq = (r_free ** 2).sum(1).mean()
    elif isinstance(lu, list):
        # residual mapped by the damped tangent at each state: z_k is the
        # Newton correction (mm), relative to the platen travel S_max
        z = _SolveBatch.apply(F[:, fem.free], lu)
        L_eq = (z ** 2).sum(1).mean() / fn.S_max ** 2
    else:
        # residual mapped to displacement units by the elastic stiffness
        # (mm), relative to the platen travel S_max
        z = _Solve.apply(F[:, fem.free], lu)
        L_eq = (z ** 2).sum(1).mean() / fn.S_max ** 2
    L_P = (r_P ** 2).mean()
    if fn.patch == "soft":
        sg = s.clone().requires_grad_(True)
        dpt = fn.delta_patch(sg)
        dd = torch.autograd.grad(dpt.sum(), sg, create_graph=True)[0][:, 0]
        L_arc = (((dd - fn.S_max) / fn.S_max) ** 2).mean()
    else:
        L_arc = torch.zeros((), dtype=DT)
    total = L_eq + w_P * L_P + w_arc * L_arc
    return total, dict(eq=float(L_eq), P=float(L_P), arc=float(L_arc),
                       rmax=float(r_free.norm(dim=1).max()))


def elastic_solution(fem: FEModel, nu: float = 0.2):
    """Linear-elastic plane stress with smeared steel, rigid platen at
    delta = 1 mm, supports fixed: nodal u and the platen load factor."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.linalg import spsolve
    mat = fem.prob.mat
    E = mat.Ec0
    D0 = E / (1 - nu ** 2) * np.array([[1, nu, 0], [nu, 1, 0],
                                       [0, 0, (1 - nu) / 2]])
    B = fem.B.numpy()
    vol = fem.vol.numpy()
    rows, cols, vals = [], [], []
    for e in range(B.shape[0]):
        D = D0.copy()
        D[0, 0] += float(fem.rx[e]) * mat.Es
        D[1, 1] += float(fem.ry[e]) * mat.Es
        ke = B[e].T @ D @ B[e] * vol[e]
        d = fem.edofs[e].numpy()
        rows += list(np.repeat(d, 6)); cols += list(np.tile(d, 6))
        vals += list(ke.ravel())
    K = coo_matrix((vals, (rows, cols)), shape=(fem.ndof, fem.ndof)).tocsr()
    u = np.zeros(fem.ndof)
    py = fem.patch_y.numpy()
    u[py] = -1.0
    free = fem.free.numpy()
    u[free] = spsolve(K[free][:, free], -(K[:, py] @ u[py])[free])
    lam = -float((K @ u)[py].sum()) / fem.P_ref
    return u, lam, K


def pretrain(fn: FENet, S0: float, n_iter: int, lr: float = 2e-3):
    """Fit both heads to the scaled elastic solution: U* = s S0 u_el,
    lambda* = s S0 lam_el (the elastic warm start of the strong-form study)."""
    u_el, lam_el, _ = elastic_solution(fn.fem)
    u_t = torch.tensor(u_el, dtype=DT)
    opt = torch.optim.Adam(fn.net.parameters(), lr=lr)
    S_save, patch_save = fn.S_max, fn.patch
    fn.S_max, fn.patch = S0, "soft"
    g = torch.Generator().manual_seed(1)
    for it in range(n_iter):
        s = torch.rand(16, 1, generator=g)
        U, lam, _ = fn(s)
        tgt = s * S0 * u_t[None]
        loss = (((U - tgt) / S0) ** 2).mean() \
            + ((lam - s[:, 0] * S0 * lam_el) ** 2).mean()
        opt.zero_grad(); loss.backward(); opt.step()
    fn.S_max, fn.patch = S_save, patch_save
    return dict(lam_el_per_mm=lam_el, final=float(loss))


def evaluate(fn: FENet, ref: dict | None):
    fem = fn.fem
    s = torch.linspace(0.02, 1.0, 50, dtype=DT)[:, None]
    with torch.no_grad():
        U, lam, delta = fn(s)
        F = fem.internal_force(U)
    r = (F[:, fem.free].norm(dim=1) / fem.P_ref).numpy()
    rp = ((F[:, fem.patch_y].sum(1) + lam * fem.P_ref) / fem.P_ref).numpy()
    fy = fem.fixed.clone(); fy[0::2] = False      # vertical support DOFs
    R_sup = F[:, fy].sum(1).numpy()                # sum of reactions (N, up +)
    P_app = (lam * fem.P_ref).numpy()
    rows = []
    for k in range(len(s)):
        row = dict(s=float(s[k]), delta=float(delta[k]), lam=float(lam[k]),
                   resid_free=float(r[k]), resid_patch=float(rp[k]),
                   reactions_over_P=float(R_sup[k] / P_app[k])
                   if abs(P_app[k]) > 1 else None)
        if ref is not None:
            d_ref = np.r_[0.0, ref["delta"]]; l_ref = np.r_[0.0, ref["lam"]]
            row["lam_ref"] = (float(np.interp(row["delta"], d_ref, l_ref))
                              if row["delta"] <= d_ref[-1] else None)
        rows.append(row)
    return rows


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="runs/fe_pilot")
    ap.add_argument("--patch", default="soft", choices=["soft", "hard"])
    ap.add_argument("--stages", default="0.5,2,4,7")
    ap.add_argument("--adam", type=int, default=3000)
    ap.add_argument("--lbfgs", type=int, default=300)
    ap.add_argument("--n_s", type=int, default=32)
    ap.add_argument("--w_arc", type=float, default=1.0)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--seed", type=int, default=20260522)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--precond", type=int, default=1,
                    help="0 none, 1 elastic K0, 2 damped tangent per state")
    ap.add_argument("--refresh", type=int, default=25)
    ap.add_argument("--mu", type=float, default=1e-3)
    ap.add_argument("--w_P", type=float, default=1.0)
    ap.add_argument("--pre_iters", type=int, default=1500)
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    torch.manual_seed(a.seed)
    out = HERE / a.out
    out.mkdir(parents=True, exist_ok=True)

    prob = deepbeam_rho(RHO_NOM)
    fem = FEModel(prob)
    ref = json.load(open(ORACLE / "deepbeam_family_newton_cap400.json")
                    )["curves"]["0.00"]
    net = ArclengthPINN(width=96, depth=6).to(DT)
    stages = [float(v) for v in a.stages.split(",")]
    fn = FENet(net, fem, a.patch, stages[0])
    t0 = time.time()
    pre = pretrain(fn, stages[0], a.pre_iters)
    lu = None
    if a.precond == 1:
        from scipy.sparse.linalg import splu
        _, _, K0 = elastic_solution(fem)
        fr = fem.free.numpy()
        lu = splu(K0[fr][:, fr].tocsc())
    print(f"pre-train: lam_el = {pre['lam_el_per_mm']:.4f} per mm, "
          f"loss {pre['final']:.2e}  ({time.time() - t0:.0f}s)", flush=True)
    log = []
    g = torch.Generator().manual_seed(a.seed)
    for S in stages:
        fn.S_max = S
        opt = torch.optim.Adam(net.parameters(), lr=a.lr)
        s_fix = ((torch.arange(a.n_s, dtype=DT) + 0.5) / a.n_s)[:, None]
        for it in range(a.adam):
            if a.precond == 2:
                # fixed states, tangent refreshed every a.refresh iterations
                s = s_fix
                if it % a.refresh == 0:
                    lu = tangent_lus(fn, s, a.mu)
            else:
                # stratified s: one sample per sub-interval
                s = ((torch.arange(a.n_s, dtype=DT)
                      + torch.rand(a.n_s, generator=g)) / a.n_s)[:, None]
            tot, parts = losses(fn, s, a.w_arc, lu, a.w_P)
            opt.zero_grad(); tot.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
            if it % 250 == 0 or it == a.adam - 1:
                parts.update(stage_S=S, it=it, wall=time.time() - t0)
                log.append(parts)
                print(f"S={S:4.1f} it {it:5d} eq {parts['eq']:.2e} "
                      f"P {parts['P']:.2e} arc {parts['arc']:.2e} "
                      f"max|R|/P {parts['rmax']:.2e}  "
                      f"{time.time() - t0:.0f}s", flush=True)
        if a.lbfgs > 0:
            if a.precond == 2:
                lu = tangent_lus(fn, s_fix, a.mu)
            lb = torch.optim.LBFGS(net.parameters(), lr=1.0, max_iter=a.lbfgs,
                                   history_size=50,
                                   line_search_fn="strong_wolfe")

            def closure():
                lb.zero_grad()
                tt, _ = losses(fn, s_fix, a.w_arc, lu, a.w_P)
                tt.backward()
                return tt
            lb.step(closure)
            _, parts = losses(fn, s_fix, a.w_arc, lu, a.w_P)
            parts.update(stage_S=S, it="lbfgs", wall=time.time() - t0)
            log.append(parts)
            print(f"S={S:4.1f} L-BFGS eq {parts['eq']:.2e} P {parts['P']:.2e}"
                  f" arc {parts['arc']:.2e} max|R|/P {parts['rmax']:.2e}  "
                  f"{time.time() - t0:.0f}s", flush=True)
        torch.save(net.state_dict(), out / f"net_S{S:g}.pt")

    rows = evaluate(fn, ref)
    print(f"\n{'delta':>6}{'lam':>8}{'lam_ref':>9}{'|R|/P':>10}"
          f"{'patch':>10}{'reac/P':>8}")
    for r in rows:
        print(f"{r['delta']:6.2f}{r['lam']:8.4f}{(r['lam_ref'] or float('nan')):9.4f}"
              f"{r['resid_free']:10.2e}{r['resid_patch']:10.2e}"
              f"{(r['reactions_over_P'] or float('nan')):8.3f}")
    rr = [r for r in rows if r.get("lam_ref") is not None]
    lam_all = np.array([r["lam"] for r in rows])
    lam = np.array([r["lam"] for r in rr])
    lr_ = np.array([r["lam_ref"] for r in rr])
    i = int(lam_all.argmax())
    summ = dict(peak_net=float(lam_all[i]), delta_peak_net=rows[i]["delta"],
                peak_ref=float(max(ref["lam"])),
                peak_err_pct=float((lam_all[i] / max(ref["lam"]) - 1) * 100),
                rms_err=float(np.sqrt(((lam - lr_) ** 2).mean())),
                max_resid=float(max(r["resid_free"] for r in rows)),
                wall_s=time.time() - t0, args=vars(a))
    print(json.dumps(summ, indent=1))
    json.dump(dict(summary=summ, rows=rows, log=log, pretrain=pre),
              open(out / "result.json", "w"), indent=1)


if __name__ == "__main__":
    main()
