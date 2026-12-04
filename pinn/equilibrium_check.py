"""Global equilibrium of the trained deep-beam network, in force units.

The interior equilibrium residual, a nondimensional loss, is not
interpretable to a structural reader and does not show whether the
network's field carries the applied load.
This script reports two quantities in engineering units along the path:

  1. GLOBAL EQUILIBRIUM. The vertical tractions are integrated over the
     supports and over the loaded patch, and the sum of reactions is
     compared with the applied load lambda * P_ref. This is unambiguous:
     a field that violates it is not carrying the load, whatever its
     pointwise residual.

  2. INTERIOR IMBALANCE. The divergence of the stress field is
     integrated in absolute value over the domain and normalised by
     P_ref, giving the fraction of the applied load that is unbalanced
     inside the member.

Both are evaluated on the canonical trained network at several arc
lengths, including the limit point.

Writes runs/equilibrium_check.json and prints a table for the paper.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from model import ArclengthPINN                                            # noqa: E402
from pinn_arclength import U0, grad, normalise                             # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "P2" / "pinn"))
from problem import DeepBeam                                               # noqa: E402
from csfm_constitutive import membrane                                     # noqa: E402

HERE = Path(__file__).resolve().parent
CKPT = HERE / "runs" / "arclength_pinn_latest.pt"
NQ = 300          # quadrature points per edge
NINT = 40000      # interior quadrature points


def field(net, prob, x, y, s):
    xn, yn = normalise(prob, x, y)
    out, lam = net(torch.cat([xn, yn], -1), s)
    ux = out[:, 0:1] * U0 * prob.L
    uy = out[:, 1:2] * U0 * prob.H
    return ux, uy, lam


def stresses(net, prob, x, y, s):
    x = x.clone().requires_grad_(True)
    y = y.clone().requires_grad_(True)
    ux, uy, lam = field(net, prob, x, y, s)
    ex, ey = grad(ux, x), grad(uy, y)
    gxy = grad(ux, y) + grad(uy, x)
    st = membrane(ex, ey, gxy, prob.rho_x(x, y), prob.rho_y(x, y), prob.mat)
    return st["sigma_x"], st["sigma_y"], st["tau_xy"], lam, x, y


def main() -> None:
    prob = DeepBeam()
    net = ArclengthPINN(width=96, depth=6)
    net.load_state_dict(torch.load(CKPT))
    net.eval()
    t = prob.t
    half = prob.bearing / 2.0
    a = 250.0

    rows = []
    for s_val in (0.25, 0.50, 0.75, 0.83, 1.00):
        s_of = lambda n: torch.full((n, 1), float(s_val))   # noqa: E731

        # --- reactions: integrate sigma_y over each support strip ---
        R = 0.0
        for xc in (a, prob.L - a):
            xs = torch.linspace(xc - half, xc + half, NQ).unsqueeze(-1)
            ys = torch.zeros_like(xs)
            sy = stresses(net, prob, xs, ys, s_of(NQ))[1]
            # trapezoidal integration of the vertical traction, times
            # out-of-plane thickness; sign: compression on the soffit
            # reacts upward
            R += -float(torch.trapz(sy.squeeze(), xs.squeeze())) * t

        # --- applied load on the patch ---
        xl = torch.linspace(prob.x_load - half, prob.x_load + half,
                            NQ).unsqueeze(-1)
        yl = torch.full_like(xl, prob.H)
        sy_l = stresses(net, prob, xl, yl, s_of(NQ))[1]
        P_patch = -float(torch.trapz(sy_l.squeeze(), xl.squeeze())) * t
        lam = float(field(net, prob, xl[:1], yl[:1], s_of(1))[2])
        P_applied = lam * prob.P

        # --- interior imbalance ---
        g = torch.Generator().manual_seed(0)
        xi = torch.rand(NINT, 1, generator=g) * prob.L
        yi = torch.rand(NINT, 1, generator=g) * prob.H
        sx, sy, txy, _l, xi, yi = stresses(net, prob, xi, yi, s_of(NINT))
        rx = grad(sx, xi) + grad(txy, yi)
        ry = grad(txy, xi) + grad(sy, yi)
        area = prob.L * prob.H
        # mean |div sigma| * area * thickness = unbalanced force (N)
        f_unbal = float(torch.sqrt(rx ** 2 + ry ** 2).mean()) * area * t
        rows.append(dict(
            s=s_val, lam=lam,
            R_kN=R / 1e3, P_patch_kN=P_patch / 1e3,
            P_applied_kN=P_applied / 1e3,
            global_err_pct=(R - P_applied) / abs(P_applied) * 100.0,
            patch_err_pct=(P_patch - P_applied) / abs(P_applied) * 100.0,
            interior_unbal_pct=f_unbal / abs(P_applied) * 100.0))

    print(f"{'s':>6}{'lambda':>8}{'sum R':>9}{'lam*Pref':>10}"
          f"{'global':>9}{'patch':>8}{'interior':>10}")
    print(f"{'':>6}{'':>8}{'(kN)':>9}{'(kN)':>10}{'(%)':>9}{'(%)':>8}{'(%)':>10}")
    for r in rows:
        print(f"{r['s']:>6.2f}{r['lam']:>8.3f}{r['R_kN']:>9.0f}"
              f"{r['P_applied_kN']:>10.0f}{r['global_err_pct']:>9.1f}"
              f"{r['patch_err_pct']:>8.1f}{r['interior_unbal_pct']:>10.1f}")
    with open(HERE / "runs" / "equilibrium_check.json", "w") as f:
        json.dump({"n_quad_edge": NQ, "n_quad_interior": NINT,
                   "rows": rows}, f, indent=2)
    print(f"\n-> runs/equilibrium_check.json")


if __name__ == "__main__":
    main()
