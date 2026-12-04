"""Force audit of the anchored corbel and wall-pier networks.

Integrates the tractions of each trained network's stress field over every
boundary segment (trapezoidal rule, 400 points per segment) at several s:

corbel (clamped left face, load patch at the top right):
  patch force    int -sigma_y t dx over the patch          (= lam P_ref)
  vertical reaction  int tau_xy t dy over the clamped face  (= lam P_ref)
  free tractions int |sigma . n| t over top (outside patch), right face,
                 soffit                                     (= 0)
wall pier (clamped base, V patch on the left face, N plate on the top):
  V patch force  int sigma_x t dy over the V patch (load acts in +x)
  base shear     int -tau_xy t dx over the base            (= V = lam P_ref)
  base axial     int -sigma_y t dx over the base           (= N)
  free tractions over the right face, the left face outside the V patch and
                 the top outside the N plate              (= 0)
Every force is divided by the applied lam P_ref. The stresses are those the
networks were trained with: csfm_smooth.membrane_smooth at alpha = 1; for
the wall the law sees the total strain, elastic dead-load background plus
the network's increment (vk1_background).

Run:  python3.12 force_audit_corbel_wall.py
Writes runs/force_audit_corbel_wall.json
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.append(str(HERE.parents[1] / "P2-CACAIE-Published" / "pinn"))
sys.path.append(str(HERE.parent / "oracle"))
from model import ArclengthPINN                                            # noqa: E402
from pinn_arclength import grad                                            # noqa: E402
from csfm_smooth import membrane_smooth                                    # noqa: E402

U0 = 1.0e-3
NQ = 400
S_VALUES = (0.10, 0.25, 0.50, 0.75, 0.90, 1.00)


def load(ck):
    net = ArclengthPINN(width=96, depth=6)
    sd = torch.load(ck, map_location="cpu")
    net.load_state_dict(sd.get("model", sd) if isinstance(sd, dict) else sd)
    net.eval()
    return net


def make_stress(net, prob, bg=None):
    def stress(x, y, s):
        x = x.clone().requires_grad_(True)
        y = y.clone().requires_grad_(True)
        out, lam = net(torch.cat([x / prob.L, y / prob.H], -1), s)
        ux = out[:, 0:1] * U0 * prob.L
        uy = out[:, 1:2] * U0 * prob.H
        ex, ey = grad(ux, x), grad(uy, y)
        gxy = grad(ux, y) + grad(uy, x)
        if bg is not None:
            from vk1_background import bg_strain_at
            bx, by, bg_ = bg_strain_at(bg, x, y)
            ex, ey, gxy = ex + bx, ey + by, gxy + bg_
        st = membrane_smooth(ex, ey, gxy, prob.rho_x(x, y), prob.rho_y(x, y),
                             prob.mat)
        return (st["sigma_x"].detach(), st["sigma_y"].detach(),
                st["tau_xy"].detach(), lam.detach(), ux.detach(),
                uy.detach())
    return stress


def interior(net, prob, x, y, s_val, bg=None):
    """Integral of |div sigma| over the member (N/mm, times t gives N)."""
    x = x.clone().requires_grad_(True)
    y = y.clone().requires_grad_(True)
    s = torch.full_like(x, float(s_val))
    out, _ = net(torch.cat([x / prob.L, y / prob.H], -1), s)
    ux = out[:, 0:1] * U0 * prob.L
    uy = out[:, 1:2] * U0 * prob.H
    ex, ey = grad(ux, x), grad(uy, y)
    gxy = grad(ux, y) + grad(uy, x)
    if bg is not None:
        from vk1_background import bg_strain_at
        bx, by, bg_ = bg_strain_at(bg, x, y)
        ex, ey, gxy = ex + bx, ey + by, gxy + bg_
    st = membrane_smooth(ex, ey, gxy, prob.rho_x(x, y), prob.rho_y(x, y),
                         prob.mat)
    rx = grad(st["sigma_x"], x) + grad(st["tau_xy"], y)
    ry = grad(st["tau_xy"], x) + grad(st["sigma_y"], y)
    return float(torch.sqrt(rx ** 2 + ry ** 2).mean()) * prob.L * prob.H


def seg(stress, x0, x1, y0, y1, s_val):
    n = NQ
    x = torch.linspace(x0, x1, n).unsqueeze(-1)
    y = torch.linspace(y0, y1, n).unsqueeze(-1)
    s = torch.full((n, 1), float(s_val))
    sx, sy, txy, lam, ux, uy = stress(x, y, s)
    t = (x if x1 != x0 else y).squeeze()
    I = lambda f: float(torch.trapz(f.squeeze(), t))           # noqa: E731
    return dict(sx=I(sx), sy=I(sy), txy=I(txy),
                abs_x=I(torch.sqrt(sx ** 2 + txy ** 2)),        # |traction| on x = const
                abs_y=I(torch.sqrt(sy ** 2 + txy ** 2)),        # |traction| on y = const
                lam=float(lam[0]), ux=ux, uy=uy)


def audit_corbel(ck):
    from problem import Corbel
    prob = Corbel()
    net = load(ck)
    st = make_stress(net, prob)
    L, H, b, t = prob.L, prob.H, prob.bearing, prob.t
    rows = []
    for s in S_VALUES:
        p = seg(st, L - b, L, H, H, s)
        lam = p["lam"]; P = lam * prob.P
        cl = seg(st, 0.0, 0.0, 0.0, H, s)
        top = seg(st, 0.0, L - b, H, H, s)
        rf = seg(st, L, L, 0.0, H, s)
        bot = seg(st, 0.0, L, 0.0, 0.0, s)
        free = (top["abs_y"] + bot["abs_y"] + rf["abs_x"]) * t
        g = torch.Generator().manual_seed(0)
        xi = torch.rand(20000, 1, generator=g) * L
        yi = torch.rand(20000, 1, generator=g) * H
        imb = interior(net, prob, xi, yi, s) * t / P
        rows.append(dict(s=s, lam=lam, delta_mm=-float(p["uy"].mean()),
                         interior_over_P=imb,
                         patch_over_P=-p["sy"] * t / P,
                         reaction_over_P=cl["txy"] * t / P,
                         free_abs_over_P=free / P,
                         top_free_vertical_over_P=top["sy"] * t / P,
                         soffit_vertical_over_P=bot["sy"] * t / P))
    return rows


def audit_wall(ck):
    from wallpier_vk1 import WallPierVK1
    from vk1_background import get_background
    from arclength_oracle_vk1 import vk1_default
    prob = WallPierVK1(include_N=True)
    bg = get_background(vk1_default())
    net = load(ck)
    st = make_stress(net, prob, bg)
    L, H, t = prob.L, prob.H, prob.t
    hv0, hv1 = prob.h_eff - prob.bearing_V, prob.h_eff + prob.bearing_V
    n0, n1 = L / 2 - prob.bearing_N_half, L / 2 + prob.bearing_N_half
    rows = []
    for s in S_VALUES:
        p = seg(st, 0.0, 0.0, hv0, hv1, s)
        lam = p["lam"]; V = lam * prob.P
        base = seg(st, 0.0, L, 0.0, 0.0, s)
        nplate = seg(st, n0, n1, H, H, s)
        f = [seg(st, 0.0, n0, H, H, s), seg(st, n1, L, H, H, s)]
        fr = seg(st, L, L, 0.0, H, s)
        fl = [seg(st, 0.0, 0.0, 0.0, hv0, s), seg(st, 0.0, 0.0, hv1, H, s)]
        free = (sum(q["abs_y"] for q in f) + fr["abs_x"]
                + sum(q["abs_x"] for q in fl)) * t
        g = torch.Generator().manual_seed(0)
        xi = torch.rand(20000, 1, generator=g) * L
        yi = torch.rand(20000, 1, generator=g) * H
        imb = interior(net, prob, xi, yi, s, bg) * t / V
        rows.append(dict(s=s, lam=lam, drift_mm=float(p["ux"].mean()),
                         interior_over_V=imb,
                         V_patch_over_V=-p["sx"] * t / V,
                         base_shear_over_V=-base["txy"] * t / V,
                         base_axial_over_N=-base["sy"] * t / prob.N,
                         N_plate_over_N=-nplate["sy"] * t / prob.N,
                         free_abs_over_V=free / V))
    return rows


def main() -> None:
    out = {}
    out["corbel (anchored)"] = audit_corbel(
        HERE / "runs" / "corbel_anchor_newton" / "pinn.pt")
    out["wall pier VK1 (strain-anchored)"] = audit_wall(
        HERE / "runs" / "vk1_newton_t350" / "vk1_pinn.pt")
    for k, rows in out.items():
        print(f"\n{k}")
        for r in rows:
            print("  " + "  ".join(f"{a}={v:.3f}" for a, v in r.items()))
    (HERE / "runs" / "force_audit_corbel_wall.json").write_text(
        json.dumps(out, indent=2))
    print("\n-> runs/force_audit_corbel_wall.json")


if __name__ == "__main__":
    main()
