"""Force-audit figure.

  (a) vertical traction sigma_y along the top edge and the soffit of the
      un-anchored deep-beam network at its limit point (s = 0.83), with the
      loaded patch and the bearings marked by bars: equilibrium requires zero on
      every other part of both edges;
  (b) total traction on the traction-free edges, divided by the applied
      load, for every audited network (equilibrium requires zero).

Data: runs/arclength_pinn_latest.pt; runs/force_audit_deepbeam.json,
runs/force_audit_corbel_wall.json, runs/force_audit_family.json; the
direct-rotation reruns are evaluated here.
Writes figures/force_audit.pdf (vector) and .png.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.append(str(HERE.parents[1] / "P2-CACAIE-Published" / "pinn"))
import figstyle as F                                                       # noqa: E402
import matplotlib.pyplot as plt                                            # noqa: E402
import force_audit as FA                                                   # noqa: E402
from model import ArclengthPINN                                            # noqa: E402
from problem import DeepBeam                                               # noqa: E402

F.apply()
FIG = HERE.parent / "figures"
RUNS = HERE / "runs"


def edge_traction(net, prob, s_val, y):
    x = torch.linspace(0, prob.L, 801)[:, None]
    s = torch.full_like(x, s_val)
    _, sy, _, lam = FA.stress(net, prob, x, torch.full_like(x, y), s)
    return x[:, 0].numpy(), sy[:, 0].detach().numpy(), float(lam[0])


def audit_peak(ck, prob):
    net = ArclengthPINN(96, 6); net.load_state_dict(torch.load(ck)); net.eval()
    s = torch.linspace(0, 1, 201)[:, None]
    with torch.no_grad():
        _, lam = net(torch.cat([torch.full_like(s, 0.5), torch.ones_like(s)],
                               1), s)
    i = int(lam[:, 0].argmax())
    return FA.audit(net, prob, float(s[i, 0]))["free_abs_over_P"]


def main() -> None:
    prob = DeepBeam()
    net = ArclengthPINN(96, 6)
    net.load_state_dict(torch.load(RUNS / "arclength_pinn_latest.pt"))
    net.eval()
    xt, syt, lam = edge_traction(net, prob, 0.83, prob.H)
    xb, syb, _ = edge_traction(net, prob, 0.83, 0.0)

    db = json.load(open(RUNS / "force_audit_deepbeam.json"))
    cw = json.load(open(RUNS / "force_audit_corbel_wall.json"))
    fam = json.load(open(RUNS / "force_audit_family.json"))
    seeds = [r for k, v in db.items() if k.startswith("anchored seed")
             for r in v if abs(r["s"] - 0.25) < 1e-6]
    rows = [
        ("deep beam, un-anchored", [r["free_abs_over_P"] for r in
                                    db["unanchored (canonical)"]
                                    if abs(r["s"] - 0.83) < 1e-6]),
        ("deep beam, direct rotation", [audit_peak(
            RUNS / "rev1_schedule_direct" / "arclength_pinn_stage9_a100_S100.pt",
            prob)]),
        ("deep beam, anchored seeds", [r["free_abs_over_P"] for r in seeds]),
        ("deterioration family", [v[1]["free_abs_over_P"] for k, v in
                                  fam.items() if k.startswith("family")]),
        ("corbel, anchored", [r["free_abs_over_P"] for r in
                              cw["corbel (anchored)"]]),
        ("wall pier, per lateral load", [r["free_abs_over_V"] for r in
                                        cw["wall pier VK1 (strain-anchored)"]]),
    ]

    fig, (ax, ax2) = plt.subplots(1, 2, figsize=(F.FIG_W, 2.9),
                                  width_ratios=[1.35, 1.0],
                                  constrained_layout=True)
    c, half = prob.L / 2, prob.bearing / 2
    # the loaded patch and the bearings as bars at the top (no shading)
    ax.plot([c - half, c + half], [4.2, 4.2], color=F.ORANGE, lw=4,
            solid_capstyle='butt')
    for xs in prob.x_supp:
        ax.plot([xs - half, xs + half], [4.2, 4.2], color=F.SKY, lw=4,
                solid_capstyle='butt')
    ax.axhline(0, color=F.GRAY, lw=0.8)
    ax.plot(xt, syt, color=F.VERM, lw=1.5, label="top edge")
    ax.plot(xb, syb, color=F.BLUE, lw=1.5, ls=(0, (4, 2)), label="soffit")
    ax.set_xlabel(r"$x$ (mm)")
    ax.set_ylabel(r"$\sigma_y$ on the edge (MPa)")
    ax.set_xlim(0, prob.L)
    ax.text(c, 5.0, "patch", ha="center", va="bottom", fontsize=F.FS_SMALL,
            color="0.35")
    ax.text(prob.x_supp[0], 5.0, "bearing", ha="center", va="bottom",
            fontsize=F.FS_SMALL, color="0.35")
    ax.text(prob.x_supp[1], 5.0, "bearing", ha="center", va="bottom",
            fontsize=F.FS_SMALL, color="0.35")
    ax.set_ylim(min(syt.min(), syb.min()) * 1.15, 9)
    F.clean(ax)
    ax.legend(loc="center", bbox_to_anchor=(0.45, 0.55), fontsize=F.FS_ANNOT,
              frameon=True, ncol=1)
    F.panel(ax, 'a', 'vertical stress on the free edges')

    ys = np.arange(len(rows))[::-1]
    for y, (name, vals) in zip(ys, rows):
        v = np.array(vals, dtype=float)
        ax2.plot([v.min(), v.max()], [y, y], color=F.BLACK, lw=1.2)
        ax2.plot(v, np.full_like(v, y), 'o', ms=4, color=F.VERM, mfc='white')
        ax2.plot(np.median(v), y, 'o', ms=5, color=F.VERM)
    ax2.set_yticks(ys)
    ax2.set_yticklabels([r[0] for r in rows], fontsize=F.FS_ANNOT)
    ax2.set_xscale("log")
    ax2.set_xlim(1.5, 60)
    ax2.set_xticks([2, 5, 10, 20, 50])
    ax2.set_xticklabels(["2", "5", "10", "20", "50"])
    ax2.minorticks_off()
    ax2.set_xlabel("free-edge traction / applied load")
    F.clean(ax2)
    F.panel(ax2, 'b', 'free-edge traction, physics-loss networks')
    for ext in ("pdf", "png"):
        fig.savefig(FIG / f"force_audit.{ext}", dpi=300)
    plt.close(fig)
    print("lambda", lam, "top min", syt.min(), "soffit min", syb.min())
    for name, vals in rows:
        print(name, np.round(vals, 2))


if __name__ == "__main__":
    main()
