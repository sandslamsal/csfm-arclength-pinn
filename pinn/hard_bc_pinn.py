"""Mixed arc-length network with exact traction conditions.

The strong-form network imposes the traction conditions by soft
penalties and trades the traction-free edges for path reach (F5). Here the stress is a network output built so that every
traction condition holds exactly, for every weight setting:

  sigma_x = f_c s B_x(x) N_sx               (= 0 on x = 0 and x = L)
  tau_xy  = f_c s B_x(x) B_y(y) N_txy       (= 0 on every edge; frictionless
                                             bearings and platen)
  sigma_y = (y/H) [-lambda(s) p g_P(x)] + (1 - y/H) [-s q(x, s) g_B(x)]
            + f_c s B_y(y) N_sy             (= -lambda p on the patch, = -q on
                                             the bearings, = 0 on every free
                                             part of the top and soffit)

with B_x = 4x(L-x)/L^2, B_y = 4y(H-y)/H^2, g_P and g_B smoothed indicators
of the patch and the two bearings (10 mm transition) and q(x, s) a
network output, the bearing pressure. The displacement u(x, y, s) is a
second output, with the s * N ansatz of the study.

Losses (fixed weights, no adaptive balancer):
  L_eq   interior equilibrium of the stress output, (L/f_c)^2 |div sigma|^2
  L_con  consistency of the stress output with the law at the strain of u,
         |sigma - sigma_CSFM(eps(u))|^2 / f_c^2 (hard law of the reference,
         direct rotation; first derivatives only)
  L_supp bearings: u_x = u_y = 0 on the pin bearing, u_y = 0 on the roller
  L_arc  directional arc-length term on the platen deflection
The audit is in kN: bearing reaction against lambda P, vertical shear and
bending moment at section cuts against statics, interior imbalance, and the
constitutive mismatch.

Run:  python3.12 hard_bc_pinn.py --out runs/hardbc_pilot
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
sys.path.append(str(HERE.parents[1] / "P2-CACAIE-Published" / "pinn"))
from csfm_fe_torch import membrane_hard, ORACLE                            # noqa: E402
from problem import DeepBeam                                               # noqa: E402

U0 = 1.0e-3
W_IND = 10.0          # transition width of the smoothed indicators (mm)


def mlp(n_in, n_out, width, depth):
    layers, d = [], n_in
    for _ in range(depth):
        layers += [nn.Linear(d, width), nn.SiLU()]
        d = width
    layers += [nn.Linear(d, n_out)]
    with torch.no_grad():
        layers[-1].weight.mul_(0.1); layers[-1].bias.zero_()
    return nn.Sequential(*layers)


class MixedNet(nn.Module):
    def __init__(self, width=96, depth=6):
        super().__init__()
        self.u = mlp(3, 2, width, depth)          # displacement
        self.sig = mlp(3, 3, width, depth)        # sigma_x, sigma_y, tau
        self.q = mlp(2, 1, 32, 3)                 # bearing pressure q(x, s)
        self.lam = mlp(1, 1, 32, 3)               # load factor


class Beam:
    def __init__(self):
        self.p = DeepBeam()
        b = self.p
        self.L, self.H, self.t = b.L, b.H, b.t
        self.fc = b.mat.fc
        self.pres = b.P / (b.bearing * b.t)       # patch pressure per lambda
        self.half = b.bearing / 2.0
        self.xs = (b.a, b.L - b.a)

    def step(self, z):
        return torch.sigmoid(z / (W_IND / 4.0))

    def gP(self, x):
        c = self.L / 2.0
        return self.step(x - (c - self.half)) * self.step((c + self.half) - x)

    def gB(self, x):
        return sum(self.step(x - (xc - self.half))
                   * self.step((xc + self.half) - x) for xc in self.xs)


def fields(net: MixedNet, bm: Beam, x, y, s):
    """Returns u_x, u_y (mm), sigma_x, sigma_y, tau (MPa), lambda."""
    L, H, fc = bm.L, bm.H, bm.fc
    xn, yn = x / L, y / H
    inp = torch.cat([xn, yn, s], 1)
    nu = net.u(inp)
    ux = s * nu[:, 0:1] * U0 * L
    uy = s * nu[:, 1:2] * U0 * H
    ns = net.sig(inp)
    Bx = 4 * xn * (1 - xn)
    By = 4 * yn * (1 - yn)
    lam = s * net.lam(s)
    q = fc * net.q(torch.cat([xn, s], 1))
    sx = fc * s * Bx * ns[:, 0:1]
    txy = fc * s * Bx * By * ns[:, 2:3]
    sy = yn * (-lam * bm.pres * bm.gP(x)) + (1 - yn) * (-s * q * bm.gB(x)) \
        + fc * s * By * ns[:, 1:2]
    return ux, uy, sx, sy, txy, lam


def d(o, x):
    return torch.autograd.grad(o, x, torch.ones_like(o), create_graph=True)[0]


def losses(net, bm, gen, S_max, n_int=2000, n_bc=300, w=None):
    w = w or dict(eq=1.0, con=1.0, supp=10.0, arc=20.0)
    L, H, fc = bm.L, bm.H, bm.fc
    x = (torch.rand(n_int, 1, generator=gen) * L).requires_grad_(True)
    y = (torch.rand(n_int, 1, generator=gen) * H).requires_grad_(True)
    s = torch.rand(n_int, 1, generator=gen)
    ux, uy, sx, sy, txy, _ = fields(net, bm, x, y, s)
    rx = d(sx, x) + d(txy, y)
    ry = d(txy, x) + d(sy, y)
    L_eq = (((rx * L / fc) ** 2 + (ry * L / fc) ** 2)).mean()
    ex, ey = d(ux, x), d(uy, y)
    gxy = d(ux, y) + d(uy, x)
    px, py = bm.p.rho_x(x, y), bm.p.rho_y(x, y)
    cx, cy, ct = membrane_hard(ex, ey, gxy, px, py, bm.p.mat)
    L_con = (((sx - cx) ** 2 + (sy - cy) ** 2 + (txy - ct) ** 2)
             / fc ** 2).mean()
    # bearings
    L_s = 0.0
    for k, xc in enumerate(bm.xs):
        xb = xc - bm.half + torch.rand(n_bc, 1, generator=gen) * 2 * bm.half
        yb = torch.zeros_like(xb)
        sb = torch.rand(n_bc, 1, generator=gen)
        ubx, uby, *_ = fields(net, bm, xb, yb, sb)
        L_s = L_s + ((uby / (U0 * H)) ** 2).mean()
        if k == 0:
            L_s = L_s + ((ubx / (U0 * L)) ** 2).mean()
    # directional arc term on the mean platen deflection
    xp = L / 2 - bm.half + torch.rand(n_bc, 1, generator=gen) * 2 * bm.half
    yp = torch.full_like(xp, H)
    sa = torch.rand(n_bc // 10, 1, generator=gen)
    sa_rep = sa.repeat_interleave(10, 0).requires_grad_(True)
    _, upy, *_ = fields(net, bm, xp[: sa_rep.shape[0]], yp[: sa_rep.shape[0]],
                        sa_rep)
    dd = -d(upy, sa_rep)
    L_arc = (((dd - S_max) / S_max) ** 2).mean()
    tot = w["eq"] * L_eq + w["con"] * L_con + w["supp"] * L_s \
        + w["arc"] * L_arc
    return tot, dict(eq=float(L_eq), con=float(L_con), supp=float(L_s),
                     arc=float(L_arc))


def audit(net, bm, s_val, n=401):
    """Resultants in kN / (lambda P) at one path position."""
    L, H, t = bm.L, bm.H, bm.t
    sv = lambda m: torch.full((m, 1), float(s_val))              # noqa: E731
    out = {}
    with torch.enable_grad():
        xb = torch.linspace(0, L, 4001)[:, None]
        _, _, _, syb, _, lam = fields(net, bm, xb, torch.zeros_like(xb),
                                      sv(4001))
        lamv = float(lam[0])
        P = lamv * bm.p.P
        out["lam"] = lamv
        out["reaction_over_P"] = float(-torch.trapz(syb[:, 0], xb[:, 0])
                                       * t) / P
        xp = torch.linspace(L / 2 - bm.half - 30, L / 2 + bm.half + 30,
                            801)[:, None]
        _, uyp, _, syp, _, _ = fields(net, bm, xp, torch.full_like(xp, H),
                                      sv(801))
        out["platen_over_P"] = float(-torch.trapz(syp[:, 0], xp[:, 0]) * t) / P
        mid = (xp[:, 0] - L / 2).abs() <= bm.half
        out["delta_mm"] = float(-uyp[mid].mean())
        # section cuts between the bearing and the patch
        worst_v, worst_m = 0.0, 0.0
        for c in np.linspace(bm.xs[0] + bm.half + 50,
                             L / 2 - bm.half - 50, 5):
            yc = torch.linspace(0, H, n)[:, None]
            xc = torch.full_like(yc, float(c))
            _, _, sxc, _, tc, _ = fields(net, bm, xc, yc, sv(n))
            V = float(torch.trapz(tc[:, 0], yc[:, 0]) * t)
            M = float(torch.trapz(sxc[:, 0] * (yc[:, 0] - H / 2), yc[:, 0])
                      * t)
            V_st = P / 2.0
            M_st = P / 2.0 * (c - bm.xs[0])
            worst_v = max(worst_v, abs(abs(V) - V_st) / P)
            worst_m = max(worst_m, abs(abs(M) - M_st) / abs(M_st))
        out["worst_shear_cut_over_P"] = worst_v
        out["worst_moment_cut_rel"] = worst_m
        # interior imbalance and constitutive mismatch
        g = torch.Generator().manual_seed(0)
        xi = (torch.rand(20000, 1, generator=g) * L).requires_grad_(True)
        yi = (torch.rand(20000, 1, generator=g) * H).requires_grad_(True)
        ux, uy, sx, sy, txy, _ = fields(net, bm, xi, yi, sv(20000))
        rx = d(sx, xi) + d(txy, yi)
        ry = d(txy, xi) + d(sy, yi)
        out["interior_over_P"] = float(torch.sqrt(rx ** 2 + ry ** 2).mean()
                                       * L * H * t) / P
        ex, ey = d(ux, xi), d(uy, yi)
        gxy = d(ux, yi) + d(uy, xi)
        cx, cy, ct = membrane_hard(ex, ey, gxy, bm.p.rho_x(xi, yi),
                                   bm.p.rho_y(xi, yi), bm.p.mat)
        num = torch.sqrt((sx - cx) ** 2 + (sy - cy) ** 2 + (txy - ct) ** 2)
        den = torch.sqrt(sx ** 2 + sy ** 2 + txy ** 2)
        out["constitutive_mismatch_rel"] = float(num.mean() / den.mean())
    return out


def pretrain(net, bm, S0, n_iter=1500):
    """Elastic warm start: u and lambda from the elastic finite-element
    solution of the reference mesh (unit platen travel, scaled to S0);
    the stress output fitted to the elastic stress of that u."""
    from csfm_fe_torch import FEModel
    from fe_arclength import elastic_solution
    from oracle_rho_sweep import RHO_NOM, deepbeam_rho
    fem = FEModel(deepbeam_rho(RHO_NOM))
    u_el, lam_el, _ = elastic_solution(fem)
    torch.set_default_dtype(torch.float32)   # fe_arclength sets float64
    xy = fem.xy.float()
    U = torch.tensor(u_el, dtype=torch.float32).reshape(-1, 2)
    E, nu = bm.p.mat.Ec0, 0.2
    opt = torch.optim.Adam(net.parameters(), lr=2e-3)
    g = torch.Generator().manual_seed(2)
    for it in range(n_iter):
        s = torch.rand(xy.shape[0], 1, generator=g)
        x = xy[:, 0:1].clone().requires_grad_(True)
        y = xy[:, 1:2].clone().requires_grad_(True)
        ux, uy, sx, sy, txy, lam = fields(net, bm, x, y, s)
        tgt = s * S0 * U
        l_u = (((ux - tgt[:, 0:1]) / S0) ** 2 + ((uy - tgt[:, 1:2]) / S0)
               ** 2).mean()
        l_l = ((lam - s * S0 * lam_el) ** 2).mean()
        ex, ey = d(ux, x), d(uy, y)
        gxy = d(ux, y) + d(uy, x)
        c = E / (1 - nu ** 2)
        tx = c * (ex + nu * ey) + bm.p.rho_x(x, y) * bm.p.mat.Es * ex
        ty = c * (ey + nu * ex) + bm.p.rho_y(x, y) * bm.p.mat.Es * ey
        tt = c * (1 - nu) / 2 * gxy
        l_s = (((sx - tx.detach()) ** 2 + (sy - ty.detach()) ** 2
                + (txy - tt.detach()) ** 2) / bm.fc ** 2).mean()
        loss = l_u + l_l + l_s
        opt.zero_grad(); loss.backward(); opt.step()
    return dict(lam_el=lam_el, final=float(loss))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="runs/hardbc_pilot")
    ap.add_argument("--stages", default="0.5,2,4,7")
    ap.add_argument("--adam", type=int, default=2500)
    ap.add_argument("--lbfgs", type=int, default=200)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--w_con", type=float, default=1.0)
    ap.add_argument("--threads", type=int, default=3)
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    torch.manual_seed(20260522)
    out = HERE / a.out
    out.mkdir(parents=True, exist_ok=True)
    bm = Beam()
    net = MixedNet()
    t0 = time.time()
    stages = [float(v) for v in a.stages.split(",")]
    pre = pretrain(net, bm, stages[0])
    print(f"pre-train {pre}  {time.time() - t0:.0f}s", flush=True)
    w = dict(eq=1.0, con=a.w_con, supp=10.0, arc=20.0)
    g = torch.Generator().manual_seed(7)
    log = []
    ref = json.load(open(ORACLE / "mesh_pred_40x20_L0.00.json"))
    for S in stages:
        opt = torch.optim.Adam(net.parameters(), lr=a.lr)
        for it in range(a.adam):
            tot, parts = losses(net, bm, g, S, w=w)
            opt.zero_grad(); tot.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
            if it % 500 == 0 or it == a.adam - 1:
                au = audit(net, bm, 0.5)
                parts.update(S=S, it=it, wall=time.time() - t0, **{
                    k: au[k] for k in ("lam", "delta_mm", "reaction_over_P",
                                       "worst_shear_cut_over_P",
                                       "interior_over_P",
                                       "constitutive_mismatch_rel")})
                log.append(parts)
                print(f"S={S:4.1f} it {it:5d} eq {parts['eq']:.2e} con "
                      f"{parts['con']:.2e} arc {parts['arc']:.2e} | s=0.5: "
                      f"lam {au['lam']:.3f} d {au['delta_mm']:.2f} reac "
                      f"{au['reaction_over_P']:.3f} cutV "
                      f"{au['worst_shear_cut_over_P']:.3f} int "
                      f"{au['interior_over_P']:.3f} mis "
                      f"{au['constitutive_mismatch_rel']:.3f} "
                      f"{time.time() - t0:.0f}s", flush=True)
        if a.lbfgs:
            gl = torch.Generator().manual_seed(11)
            state = gl.get_state()
            lb = torch.optim.LBFGS(net.parameters(), lr=1.0,
                                   max_iter=a.lbfgs, history_size=50,
                                   line_search_fn="strong_wolfe")

            def closure():
                gl.set_state(state)
                lb.zero_grad()
                tt, _ = losses(net, bm, gl, S, w=w)
                tt.backward()
                return tt
            lb.step(closure)
            print(f"S={S:4.1f} L-BFGS done {time.time() - t0:.0f}s",
                  flush=True)
        torch.save(net.state_dict(), out / f"net_S{S:g}.pt")
    rows = []
    for sv in np.linspace(0.05, 1.0, 20):
        au = audit(net, bm, sv)
        au["lam_ref"] = float(np.interp(au["delta_mm"],
                                        np.r_[0, ref["delta"]],
                                        np.r_[0, ref["lam"]]))
        rows.append(au)
    print(f"{'delta':>6}{'lam':>8}{'ref':>8}{'reac':>7}{'plat':>7}"
          f"{'cutV':>7}{'cutM':>7}{'int':>7}{'mis':>7}")
    for r in rows:
        print(f"{r['delta_mm']:6.2f}{r['lam']:8.4f}{r['lam_ref']:8.4f}"
              f"{r['reaction_over_P']:7.3f}{r['platen_over_P']:7.3f}"
              f"{r['worst_shear_cut_over_P']:7.3f}"
              f"{r['worst_moment_cut_rel']:7.3f}{r['interior_over_P']:7.3f}"
              f"{r['constitutive_mismatch_rel']:7.3f}")
    json.dump(dict(rows=rows, log=log, args=vars(a)),
              open(out / "result.json", "w"), indent=1)


if __name__ == "__main__":
    main()
