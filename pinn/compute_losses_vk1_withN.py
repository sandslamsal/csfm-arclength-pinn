"""VK1 with axial-N PINN loss using the background-field ansatz.

Strains seen by the cracked-membrane constitutive are the sum of
(i) the strains from the PINN's incremental field (autograd of
\\tilde N times s) and (ii) the pre-computed elastic background
strains under N alone. With this addition:
  * at s = 0, total strain = background strain, total sigma_yy at
    the top patch = -p_N (the dead-load BC is satisfied at the
    ansatz level, not just by penalty);
  * at s > 0, the PINN learns the V-driven incremental strain on
    top of the static N strain;
  * the V-patch load BC sigma_xx = -lambda * V_pressure is enforced
    on the total stress, and the directional arc-length is on the
    PINN's u_x at the V-patch (the background contributes ~0 there
    because the axial N produces no lateral motion on the side face).
"""
from __future__ import annotations

import sys
from pathlib import Path

import torch
from torch import Tensor

sys.path.insert(0, str(Path(__file__).resolve().parent))
from model import ArclengthPINN                                             # noqa: E402
from pinn_arclength import (                                                # noqa: E402
    N_BC, N_INT, U0, displacements, equilibrium_residual,
    grad, strains, stresses_homotopy,
)
from vk1_background import VK1Background, bg_strain_at                       # noqa: E402


def compute_losses_vk1_withN(net: ArclengthPINN, prob, alpha: float,
                              gen: torch.Generator,
                              bg: VK1Background,
                              S_max_mm: float = 1.0,
                              lambda_floor_rate: float | None = None,
                              ) -> dict[str, Tensor]:
    fc = prob.mat.fc

    # ---- interior equilibrium (with background strain) -----------
    xi, yi = prob.interior(N_INT, gen)
    si = torch.rand(N_INT, 1, generator=gen)
    xi = xi.clone().requires_grad_(True)
    yi = yi.clone().requires_grad_(True)
    ux_i, uy_i, _ = displacements(net, prob, xi, yi, si)
    ex_p, ey_p, gxy_p = strains(ux_i, uy_i, xi, yi)
    ex_bg, ey_bg, gxy_bg = bg_strain_at(bg, xi, yi)
    ex = ex_p + ex_bg
    ey = ey_p + ey_bg
    gxy = gxy_p + gxy_bg
    rho_x = prob.rho_x(xi, yi)
    rho_y = prob.rho_y(xi, yi)
    sx, sy, txy = stresses_homotopy(ex, ey, gxy, rho_x, rho_y, prob, alpha)
    rx, ry = equilibrium_residual(sx, sy, txy, xi, yi)
    l_eq = ((rx * prob.L / fc) ** 2 + (ry * prob.L / fc) ** 2).mean()

    # ---- support BC (u_PINN = 0 at clamped base; background already
    # satisfies this because the base is also clamped in the background
    # solve) -----------------------------------------------------
    xs, ys = prob.supports(N_BC, gen)
    ss = torch.rand(N_BC, 1, generator=gen)
    ux_s, uy_s, _ = displacements(net, prob, xs, ys, ss)
    l_supp = prob.support_residual(ux_s / U0, uy_s / U0, xs)

    # ---- live load V on left face: total sigma_xx = -lambda * p --
    xl, yl = prob.loaded_patch(N_BC, gen)
    sl = torch.rand(N_BC, 1, generator=gen)
    xl = xl.clone().requires_grad_(True)
    yl = yl.clone().requires_grad_(True)
    ux_l, uy_l, lam_l = displacements(net, prob, xl, yl, sl)
    ex_pl, ey_pl, gxy_pl = strains(ux_l, uy_l, xl, yl)
    ex_bl, ey_bl, gxy_bl = bg_strain_at(bg, xl, yl)
    ex_l = ex_pl + ex_bl
    ey_l = ey_pl + ey_bl
    gxy_l = gxy_pl + gxy_bl
    rho_x_l = prob.rho_x(xl, yl)
    rho_y_l = prob.rho_y(xl, yl)
    sx_l, sy_l, txy_l = stresses_homotopy(
        ex_l, ey_l, gxy_l, rho_x_l, rho_y_l, prob, alpha)
    target_xx = -lam_l * prob.pressure
    l_load = (((sx_l - target_xx) / fc) ** 2 + (txy_l / fc) ** 2).mean()

    # ---- dead load N on centred top plate: total sigma_yy = -p_N --
    xn, yn = prob.loaded_patch_N(N_BC, gen)
    sn = torch.rand(N_BC, 1, generator=gen)
    xn = xn.clone().requires_grad_(True)
    yn = yn.clone().requires_grad_(True)
    ux_n, uy_n, _ = displacements(net, prob, xn, yn, sn)
    ex_pn, ey_pn, gxy_pn = strains(ux_n, uy_n, xn, yn)
    ex_bn, ey_bn, gxy_bn = bg_strain_at(bg, xn, yn)
    ex_n = ex_pn + ex_bn
    ey_n = ey_pn + ey_bn
    gxy_n = gxy_pn + gxy_bn
    rho_x_n = prob.rho_x(xn, yn)
    rho_y_n = prob.rho_y(xn, yn)
    sx_n, sy_n, txy_n = stresses_homotopy(
        ex_n, ey_n, gxy_n, rho_x_n, rho_y_n, prob, alpha)
    target_yy = -prob.pressure_N
    l_dead = (((sy_n - target_yy) / fc) ** 2 + (txy_n / fc) ** 2).mean()

    # ---- traction-free edges --------------------------------------
    xf, yf, nf = prob.free_edges(N_BC, gen)
    sf = torch.rand(xf.shape[0], 1, generator=gen)
    xf = xf.clone().requires_grad_(True)
    yf = yf.clone().requires_grad_(True)
    ux_f, uy_f, _ = displacements(net, prob, xf, yf, sf)
    ex_pf, ey_pf, gxy_pf = strains(ux_f, uy_f, xf, yf)
    ex_bf, ey_bf, gxy_bf = bg_strain_at(bg, xf, yf)
    ex_f = ex_pf + ex_bf
    ey_f = ey_pf + ey_bf
    gxy_f = gxy_pf + gxy_bf
    rho_x_f = prob.rho_x(xf, yf)
    rho_y_f = prob.rho_y(xf, yf)
    sx_f, sy_f, txy_f = stresses_homotopy(
        ex_f, ey_f, gxy_f, rho_x_f, rho_y_f, prob, alpha)
    nx_v, ny_v = nf[:, 0:1], nf[:, 1:2]
    tx = sx_f * nx_v + txy_f * ny_v
    ty = txy_f * nx_v + sy_f * ny_v
    l_free = ((tx / fc) ** 2 + (ty / fc) ** 2).mean()

    # ---- directional arc-length on PINN's u_x at V-patch ----------
    xa, ya = prob.loaded_patch(N_BC, gen)
    sa = torch.rand(N_BC, 1, generator=gen).requires_grad_(True)
    ux_a, uy_a, _ = displacements(net, prob, xa, ya, sa)
    dux_ds = grad(ux_a, sa)
    # arc_direction = (+1, 0): we want dux/ds = +S_max
    l_arc = (((dux_ds - S_max_mm) / S_max_mm) ** 2).mean()

    out = {"eq": l_eq, "supp": l_supp, "load": l_load,
           "free": l_free, "arc": l_arc, "dead": l_dead}

    if lambda_floor_rate is not None:
        target_floor = lambda_floor_rate * sl
        out["lam_floor"] = (torch.relu(target_floor - lam_l) ** 2).mean()

    return out
