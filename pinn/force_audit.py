"""Force audit of trained deep-beam networks, in kN.

For each checkpoint and each arc-length value s, the boundary tractions of
the network's stress field are integrated over every part of the boundary:

  P_patch   = int over the loaded patch of -sigma_y t dx   (should = lam P_ref)
  R_supp    = int over both bearing strips of -sigma_y t dx (should = lam P_ref)
  F_top     = int over the top edge outside the patch of sigma_y t dx      (= 0)
  F_bot     = int over the soffit outside the bearings of sigma_y t dx     (= 0)
  |F|_free  = int of |sigma . n| t over every traction-free edge           (= 0)
  F_sides   = int over the two vertical end faces of |sigma . n| t dy      (= 0)

and the interior imbalance int |div sigma| t dA. Every quantity is reported
as a fraction of the applied load lam P_ref. The stress is evaluated with the
C1-regularised law the network was trained with (csfm_smooth.membrane_smooth,
alpha = 1).

Run:  python3.12 force_audit.py
Writes runs/force_audit_deepbeam.json
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.append(str(HERE.parents[1] / "P2-CACAIE-Published" / "pinn"))
from model import ArclengthPINN                                            # noqa: E402
from pinn_arclength import U0, grad, normalise                             # noqa: E402
from problem import DeepBeam                                               # noqa: E402
from csfm_smooth import membrane_smooth                                    # noqa: E402

NQ = 400
NINT = 20000
S_VALUES = (0.10, 0.25, 0.50, 0.75, 0.83, 0.90, 1.00)

CKPTS = {
    "unanchored (canonical)": HERE / "runs" / "arclength_pinn_latest.pt",
    "anchored (deep beam)": HERE / "runs" / "deepbeam_anchor" / "pinn.pt",
}
for k in range(1, 6):
    CKPTS[f"anchored seed {k}"] = (HERE / "runs" / "seed_sweep_newton"
                                   / f"pinn_seed{k}.pt")


def field(net, prob, x, y, s):
    xn, yn = normalise(prob, x, y)
    out, lam = net(torch.cat([xn, yn], -1), s)
    return out[:, 0:1] * U0 * prob.L, out[:, 1:2] * U0 * prob.H, lam


def stress(net, prob, x, y, s, need_div=False):
    x = x.clone().requires_grad_(True)
    y = y.clone().requires_grad_(True)
    ux, uy, lam = field(net, prob, x, y, s)
    ex, ey = grad(ux, x), grad(uy, y)
    gxy = grad(ux, y) + grad(uy, x)
    st = membrane_smooth(ex, ey, gxy, prob.rho_x(x, y), prob.rho_y(x, y),
                         prob.mat)
    sx, sy, txy = st["sigma_x"], st["sigma_y"], st["tau_xy"]
    if need_div:
        rx = grad(sx, x) + grad(txy, y)
        ry = grad(txy, x) + grad(sy, y)
        return sx, sy, txy, rx, ry, lam
    return sx, sy, txy, lam


def integ(f, xs):
    return float(torch.trapz(f.detach().squeeze(), xs.squeeze()))


def audit(net, prob, s_val):
    t, L, H = prob.t, prob.L, prob.H
    half = prob.bearing / 2.0
    xl0, xl1 = prob.x_load - half, prob.x_load + half
    (xa, xb) = prob.x_supp
    sv = lambda n: torch.full((n, 1), float(s_val))                  # noqa: E731
    lin = lambda a, b: torch.linspace(a, b, NQ).unsqueeze(-1)         # noqa: E731

    # loaded patch (top, y = H)
    xs = lin(xl0, xl1)
    sx, sy, txy, lam = stress(net, prob, xs, torch.full_like(xs, H), sv(NQ))
    P_patch = -integ(sy, xs) * t
    lam = float(lam[0])
    P_app = lam * prob.P
    # bearings (soffit, y = 0)
    R = 0.0
    for xc in (xa, xb):
        xs = lin(xc - half, xc + half)
        _, sy, _, _ = stress(net, prob, xs, torch.zeros_like(xs), sv(NQ))
        R += -integ(sy, xs) * t
    # free parts of top and soffit: net vertical force and |traction|
    F_top = F_bot = A_free = 0.0
    for (a, b) in ((0.0, xl0), (xl1, L)):
        xs = lin(a, b)
        _, sy, txy, _ = stress(net, prob, xs, torch.full_like(xs, H), sv(NQ))
        F_top += integ(sy, xs) * t
        A_free += integ(torch.sqrt(sy ** 2 + txy ** 2), xs) * t
    for (a, b) in ((0.0, xa - half), (xa + half, xb - half), (xb + half, L)):
        xs = lin(a, b)
        _, sy, txy, _ = stress(net, prob, xs, torch.zeros_like(xs), sv(NQ))
        F_bot += integ(sy, xs) * t
        A_free += integ(torch.sqrt(sy ** 2 + txy ** 2), xs) * t
    # vertical end faces
    F_sides = 0.0
    for xe in (0.0, L):
        ys = lin(0.0, H)
        sx, _, txy, _ = stress(net, prob, torch.full_like(ys, xe), ys, sv(NQ))
        F_sides += integ(torch.sqrt(sx ** 2 + txy ** 2), ys) * t
    A_free += F_sides
    # interior imbalance
    g = torch.Generator().manual_seed(0)
    xi = torch.rand(NINT, 1, generator=g) * L
    yi = torch.rand(NINT, 1, generator=g) * H
    _, _, _, rx, ry, _ = stress(net, prob, xi, yi, sv(NINT), need_div=True)
    f_int = float(torch.sqrt(rx ** 2 + ry ** 2).mean()) * L * H * t
    # deflection at the patch centre
    xc = torch.tensor([[prob.x_load]])
    _, uy, _ = field(net, prob, xc, torch.tensor([[H]]), sv(1))
    return dict(s=s_val, lam=lam, delta_mm=-float(uy),
                P_applied_kN=P_app / 1e3, P_patch_kN=P_patch / 1e3,
                R_supports_kN=R / 1e3, F_top_free_kN=F_top / 1e3,
                F_soffit_free_kN=F_bot / 1e3, F_sides_abs_kN=F_sides / 1e3,
                free_abs_kN=A_free / 1e3, interior_kN=f_int / 1e3,
                R_over_P=R / P_app, patch_over_P=P_patch / P_app,
                free_abs_over_P=A_free / P_app,
                interior_over_P=f_int / P_app)


def main() -> None:
    prob = DeepBeam()
    out = {}
    for name, ck in CKPTS.items():
        if not ck.exists():
            print(f"missing {ck}")
            continue
        net = ArclengthPINN(width=96, depth=6)
        sd = torch.load(ck, map_location="cpu")
        if isinstance(sd, dict) and "model" in sd:
            sd = sd["model"]
        net.load_state_dict(sd)
        net.eval()
        rows = [audit(net, prob, s) for s in S_VALUES]
        out[name] = rows
        print(f"\n{name}  ({ck.relative_to(HERE)})")
        print(f"{'s':>5}{'lam':>7}{'delta':>7}{'R/P':>7}{'patch/P':>9}"
              f"{'Ftop/P':>8}{'Fsof/P':>8}{'|free|/P':>9}{'int/P':>8}")
        for r in rows:
            P = r["P_applied_kN"]
            print(f"{r['s']:>5.2f}{r['lam']:>7.3f}{r['delta_mm']:>7.2f}"
                  f"{r['R_over_P']:>7.2f}{r['patch_over_P']:>9.2f}"
                  f"{r['F_top_free_kN']/P:>8.2f}{r['F_soffit_free_kN']/P:>8.2f}"
                  f"{r['free_abs_over_P']:>9.2f}{r['interior_over_P']:>8.2f}")
    (HERE / "runs" / "force_audit_deepbeam.json").write_text(
        json.dumps(out, indent=2))
    print("\n-> runs/force_audit_deepbeam.json")


if __name__ == "__main__":
    main()
