"""VK1 wall-pier figure: compact geometry schematic + with-N PINN trace
overlaid on the with-N CSFM reference and the Bimschas experimental
ultimate, as one two-panel figure (vk1_full.png)."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from model import ArclengthPINN                                             # noqa: E402
from wallpier_vk1 import WallPierVK1                                        # noqa: E402
import figstyle as F                                                        # noqa: E402

F.apply()

HERE = Path(__file__).resolve().parent
FIGDIR = HERE.parent / "figures"
REF_WITHN_PATH = HERE.parent / "oracle" / "vk1_reference.json"
CKPT = HERE / "runs" / "vk1_withN" / "vk1_pinn.pt"
MEASURED = HERE.parent / "experimental" / "vk1_measured_envelope.csv"
# Below this deflection the positive-quadrant envelope of a cyclic test is
# inflated by the stiffer unloading branches of the preceding cycles, so
# those points are shown but marked as not comparable to a monotonic push.
D_TRUST = 5.0

L_W, H_W, T_W = 1500.0, 3700.0, 200.0
H_EFF = 3300.0


def draw_vk1_geometry(ax):
    """Compact wall-pier schematic: mesh, densified top band, clamped
    base, N and V actions, and an exaggerated deformed-shape hint whose
    tip deflection is the abscissa of the response panel. Numbers live
    in the caption."""
    nx, ny = 30, 74
    dx, dy = L_W / nx, H_W / ny
    for i in range(nx + 1):
        ax.plot([i * dx, i * dx], [0, H_W], color="0.90", lw=0.25,
                zorder=0)
    for j in range(ny + 1):
        ax.plot([0, L_W], [j * dy, j * dy], color="0.90", lw=0.25,
                zorder=0)
    ax.plot([0, L_W, L_W, 0, 0], [0, 0, H_W, H_W, 0], color="black",
            lw=1.4)

    band_top = 300.0
    ax.fill_between([0, L_W], [H_W - band_top, H_W - band_top],
                    [H_W, H_W], color=F.BLUE, alpha=0.18, lw=0)

    # clamped base
    ax.add_patch(plt.Rectangle((0, -150), L_W, 150, hatch="//",
                               facecolor="0.93", edgecolor="black",
                               lw=0.6))
    ax.text(L_W / 2, -230, "clamped base", ha="center", va="top",
            fontsize=F.FS_ANNOT, color="0.35")

    # axial N through the centred bearing plate
    plate_half = 200.0
    ax.add_patch(plt.Rectangle((L_W / 2 - plate_half, H_W),
                               2 * plate_half, 60, color="0.55",
                               alpha=0.95, edgecolor="black", lw=0.8))
    arr = 380.0
    ax.annotate("", xy=(L_W / 2, H_W + 60),
                xytext=(L_W / 2, H_W + 60 + arr),
                arrowprops=dict(arrowstyle="-|>", color="0.45", lw=2.2))
    ax.text(L_W / 2 + 120, H_W + 60 + arr / 2, r"$N$",
            ha="left", va="center", color="0.35",
            fontsize=F.FS_LABEL, fontweight="bold")

    # horizontal V at h_eff
    bearing_V = 200.0
    ax.add_patch(plt.Rectangle((-40, H_EFF - bearing_V), 40,
                               2 * bearing_V, color=F.VERM, alpha=0.9))
    V_arr = 500.0
    ax.annotate("", xy=(-40, H_EFF), xytext=(-40 - V_arr, H_EFF),
                arrowprops=dict(arrowstyle="-|>", color=F.VERM, lw=2.2))
    ax.text(-40 - V_arr, H_EFF + 140,
            r"$\lambda \, V_{\mathrm{ref}}$",
            ha="left", va="bottom", color=F.VERM,
            fontsize=F.FS_LABEL, fontweight="bold")
    ax.plot([-40, L_W + 60], [H_EFF, H_EFF], ls=(0, (1.4, 1.3)),
            color=F.VERM, lw=0.7, alpha=0.65)
    ax.text(L_W + 100, H_EFF, r"$h_{\mathrm{eff}}$", ha="left",
            va="center", color="0.35", fontsize=F.FS_LABEL)

    # exaggerated deformed centreline (dashed) + deflection at h_eff
    yy = np.linspace(0.0, H_W, 60)
    dx_top = 340.0
    bend = dx_top * (yy / H_W) ** 2
    ax.plot(L_W / 2 + bend, yy, ls=(0, (4, 2)), color="0.55", lw=1.2)
    d_eff = dx_top * (H_EFF / H_W) ** 2
    ax.annotate("", xy=(L_W / 2 + d_eff + 60, H_EFF),
                xytext=(L_W / 2, H_EFF),
                arrowprops=dict(arrowstyle="-|>", color="0.45", lw=1.4))
    ax.text(L_W / 2 + d_eff - 20, H_EFF - 170, r"$\delta_x$",
            ha="left", va="top", color="0.35", fontsize=F.FS_LABEL)

    # diagonal compression field toward the base toe (thin dashed fan)
    for src_y in (1750.0, 1250.0, 750.0):
        ax.plot([140.0, 1380.0], [src_y, 110.0 + 0.04 * src_y],
                ls=(0, (4, 2)), color="0.72", lw=0.8, zorder=0)
    ax.text(400.0, 830.0, "compression field", color="0.5",
            fontsize=F.FS_ANNOT, rotation=-42, ha="center",
            va="center")

    # coloured callouts, reference-paper style
    ax.annotate("hoops",
                xy=(L_W - 160.0, H_W - 150.0),
                xytext=(L_W + 120.0, H_W + 300.0),
                color=F.BLUE, fontsize=F.FS_LABEL, ha="left",
                va="center",
                arrowprops=dict(arrowstyle="->", color=F.BLUE, lw=1.2,
                                connectionstyle="arc3,rad=-0.25"))
    ax.annotate("deformed\nshape",
                xy=(L_W / 2 + 150.0, 2350.0),
                xytext=(L_W + 130.0, 2050.0),
                color="0.4", fontsize=F.FS_ANNOT, ha="left",
                va="center",
                arrowprops=dict(arrowstyle="->", color="0.55", lw=1.0,
                                connectionstyle="arc3,rad=0.2"))

    ax.set_xlim(-40 - V_arr - 120, L_W + 760)
    ax.set_ylim(-400, H_W + 60 + arr + 90)
    ax.set_aspect("equal")
    ax.axis("off")


def draw_vk1_curve(ax):
    U0 = 1.0e-3
    prob = WallPierVK1(include_N=True)
    V_ref = prob.P / 1e3

    net = ArclengthPINN(width=96, depth=6)
    net.load_state_dict(torch.load(CKPT))
    net.eval()
    with torch.no_grad():
        s = torch.linspace(0, 1, 200).unsqueeze(-1)
        x = torch.full_like(s, 0.0)
        y = torch.full_like(s, prob.h_eff)
        xy_n = torch.cat([x / prob.L, y / prob.H], dim=-1)
        out, lam = net(xy_n, s)
        ux = out[:, 0:1] * U0 * prob.L
    delta_p = ux.squeeze().numpy()
    V_p = lam.squeeze().numpy() * V_ref

    ref = json.load(open(REF_WITHN_PATH))
    d_ref = np.array([p["delta_x"] for p in ref["curve"]])
    V_ref_kn = np.array([p["lam"] for p in ref["curve"]]) \
        * ref["V_ref"] / 1e3
    pk = ref["peak"]
    Vu_exp = ref.get("experimental", {}).get("V_u_kN", 725.0)

    csfm_at_pinn_end = float(np.interp(delta_p[-1], d_ref, V_ref_kn))
    err_pinn = (V_p[-1] - csfm_at_pinn_end) / csfm_at_pinn_end * 100.0
    gap_exp = (Vu_exp - pk["V_kN"]) / Vu_exp * 100.0
    gap_meas = None   # set after the measured curve is loaded

    # measured backbone of the cyclic test (digitised)
    md = np.loadtxt(MEASURED, delimiter=",", skiprows=1)
    m_lo, m_hi = md[md[:, 0] < D_TRUST], md[md[:, 0] >= D_TRUST]
    V_meas_pk = float(md[:, 1].max())
    d_meas_pk = float(md[int(np.argmax(md[:, 1])), 0])
    ax.plot(m_hi[:, 0], m_hi[:, 1],
            **F.style('measured', label=False), lw=1.6, ms=4.5,
            mec="white", mew=0.6, zorder=4, label="measured backbone")
    ax.plot(m_lo[:, 0], m_lo[:, 1], ls="none", marker="o", ms=4.5,
            mfc="white", mec=F.ORANGE, mew=1.2, zorder=4,
            label=r"measured, cyclic-envelope bias")
    ax.plot(d_meas_pk, V_meas_pk, "*", color=F.ORANGE, ms=13,
            mec="white", mew=0.7, zorder=6)

    ax.plot(d_ref, V_ref_kn,
            **F.style('reference', marker='none', label=False), lw=2.4,
            label="reference, with N = 1370 kN")
    ax.plot(pk["delta_x"], pk["V_kN"], "*",
            color=F.BLACK, ms=11, mec="white", mew=0.6, zorder=6)

    ax.plot(delta_p, V_p,
            **F.style('anchored', marker='none', label=False), lw=2.4,
            label="arc-length PINN, strain-anchored")
    ax.plot(delta_p[-1], V_p[-1], "*", color=F.SKY, ms=11,
            mec="white", mew=0.6, zorder=6)

    gap_meas = (V_meas_pk - pk["V_kN"]) / V_meas_pk * 100.0
    ax.text(0.32, 0.46,
            f"measured peak {V_meas_pk:.0f} kN at {d_meas_pk:.0f} mm"
            + "\n"
            + f"reference peak {pk['V_kN']:.0f} kN"
            + f"  ({gap_meas:.0f} % below measured)" + "\n"
            + f"PINN follows the reference to {err_pinn:+.1f} %",
            transform=ax.transAxes, ha="left", va="top",
            fontsize=F.FS_ANNOT, color="0.35")

    ax.set_ylabel(r"horizontal force $V$  (kN)")
    ax.set_xlim(0, max(d_ref.max(), delta_p.max(), md[:, 0].max()) * 1.02)
    ax.set_ylim(0, max(V_meas_pk, V_ref_kn.max(), V_p.max()) * 1.12)
    F.clean(ax)
    ax.legend(loc="lower right", fontsize=F.FS_ANNOT, ncol=1,
              borderaxespad=0.2)
    return delta_p, V_p, d_ref, V_ref_kn


def main() -> None:
    if not CKPT.exists() or not REF_WITHN_PATH.exists():
        raise FileNotFoundError("missing checkpoint or reference JSON")
    fig = plt.figure(figsize=(F.FIG_W, 3.2))
    gs = fig.add_gridspec(1, 2, width_ratios=[0.62, 1.25], wspace=0.30)
    ax_g = fig.add_subplot(gs[0])
    ax_c = fig.add_subplot(gs[1])
    draw_vk1_geometry(ax_g)
    draw_vk1_curve(ax_c)
    ax_c.set_xlabel(r"deflection at the V patch $\delta_x$  (mm)")

    # lay out the data panel first, then place the schematic exactly
    # against it (see the corbel figure for the rationale)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    fig.canvas.draw()
    bb_c = ax_c.get_position()
    F.fit_schematic(fig, ax_g, bb_c.y0, bb_c.y1)
    F.fig_panel(fig, ax_g, 'a', 'the wall pier and its actions')
    F.fig_panel(fig, ax_c, 'b', 'response against the measured test')
    out = FIGDIR / "vk1_full.png"
    F.save(fig, out)
    plt.close(fig)


if __name__ == "__main__":
    main()
