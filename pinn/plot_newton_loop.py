"""Figure: Newton-trained networks (trained on Newton corrections of their own predictions).

Top row: load-deflection curve of each seed against the two stepped
references (paths A and B), for the deep beam, the corbel and the wall pier
(with the measured first-cycle backbone of VK1, lambda = V / 300 kN).
Bottom row: free-body check of the raw network output at the deflections never
corrected: support (base) reaction error and worst section, in per cent of
the applied load lambda P_ref.

Run:  python3.12 plot_newton_loop.py   -> ../figures/newton_loop.pdf
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

import figstyle as F
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
PRED = HERE.parent / "oracle" / "network_predictor"
FIG = HERE.parent / "figures"
EXP = HERE.parent / "experimental" / "vk1_backbone.csv"
BENCH = [("deepbeam", "deep beam", ["fe_newton_loop_s0", "fe_newton_loop_s1", "fe_newton_loop_s2"], 7.0),
         ("corbel", "corbel", ["fe_newton_loop_corbel", "fe_newton_loop_corbel_s1",
                               "fe_newton_loop_corbel_s2"], 10.0),
         ("wall", "wall pier VK1", ["fe_newton_loop_wall", "fe_newton_loop_wall_s1",
                                    "fe_newton_loop_wall_s2"], 45.0)]
SEED_COL = [F.GREEN, "#3FB36B", "#86D19E"]


def ref(bench, p):
    r = json.loads((PRED / f"{bench}_{p}.json").read_text())
    d = np.array([h["delta"] for h in r["steps"]])
    l = np.array([h["lam"] for h in r["steps"]])
    ok = np.array([h["converged"] for h in r["steps"]])
    return d[ok], l[ok]


def main() -> None:
    fig, axs = plt.subplots(2, 3, figsize=(F.FIG_W, 4.8), constrained_layout=True,
                            height_ratios=[1.25, 1.0])
    letters = "abcdef"
    for j, (bench, name, runs, S) in enumerate(BENCH):
        ax, bx = axs[0, j], axs[1, j]
        dA, lA = ref(bench, "previous")
        dB, lB = ref(bench, "secant")
        ax.plot(dA, lA, color=F.BLACK, ls="none", marker="o", ms=3.2, mfc="white",
                mew=0.9, label="path A", zorder=3)
        ax.plot(dB, lB, color=F.BLUE, ls="none", marker="s", ms=2.8, mfc="white",
                mew=0.9, label="path B", zorder=3)
        if bench == "wall" and EXP.exists():
            m = np.loadtxt(EXP, delimiter=",", skiprows=1)
            ax.plot(m[:, 0], m[:, 1] / 300.0, color=F.ORANGE, ls="none", marker="D",
                    ms=3.4, label="measured", zorder=4)
        for k, run in enumerate(runs):
            f = HERE / "runs" / run / "result.json"
            if not f.exists():
                continue
            r = json.loads(f.read_text())
            c = r["curve"]
            ax.plot(c["delta"], c["lam"], color=SEED_COL[k], lw=1.4,
                    label="network" if k == 0 else None, zorder=2)
            rows = r["test"]["rows"]
            d = np.array([x["delta"] for x in rows])
            if bench == "wall":
                sup = np.array([abs(x["base_shear_over_V"] - 1) for x in rows]) * 100
                cut = np.array([x["worst_cut_over_V"] for x in rows]) * 100
            else:
                sup = np.array([abs(x["support_over_P"] - 1) for x in rows]) * 100
                cut = np.array([x["worst_cut_over_P"] for x in rows]) * 100
            bx.plot(d, sup, ls="none", marker="o", ms=3.0, color=SEED_COL[k], mfc="white",
                    mew=0.9, label="support" if k == 0 else None)
            bx.plot(d, cut, ls="none", marker="^", ms=3.2, color=SEED_COL[k],
                    label="worst section" if k == 0 else None)
        ax.set_xlim(0, S); ax.set_ylim(0, None)
        ax.set_xlabel(r"loaded-patch deflection $\delta$  (mm)")
        if j == 0:
            ax.set_ylabel(r"load factor $\lambda$")
        F.clean(ax)
        F.panel(ax, letters[j], name)
        bx.set_yscale("log"); bx.set_ylim(0.005, 20); bx.set_xlim(0, S)
        bx.axhline(1.0, color=F.GRAY, lw=0.7, ls=(0, (3, 2)))
        bx.set_xlabel(r"loaded-patch deflection $\delta$  (mm)")
        if j == 0:
            bx.set_ylabel(r"error (% of $\lambda P_\mathrm{ref}$)")
        F.clean(bx)
        F.panel(bx, letters[3 + j], "free body")
        if bench == "wall":
            ax.set_xticks([0, 15, 30, 45]); bx.set_xticks([0, 15, 30, 45])
    from matplotlib.lines import Line2D
    hs = [Line2D([], [], color=F.GREEN, lw=1.4, label="network, three seeds"),
          Line2D([], [], color=F.BLACK, ls="none", marker="o", ms=3.2, mfc="white", mew=0.9,
                 label="path A"),
          Line2D([], [], color=F.BLUE, ls="none", marker="s", ms=2.8, mfc="white", mew=0.9,
                 label="path B"),
          Line2D([], [], color=F.ORANGE, ls="none", marker="D", ms=3.4, label="measured (VK1)"),
          Line2D([], [], color=F.GREEN, ls="none", marker="o", ms=3.0, mfc="white", mew=0.9,
                 label="support reaction"),
          Line2D([], [], color=F.GREEN, ls="none", marker="^", ms=3.2, label="worst section")]
    fig.legend(handles=hs, loc="outside lower center", ncol=6, fontsize=F.FS_SMALL,
               frameon=False, handlelength=1.6, columnspacing=1.0)
    FIG.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG / "newton_loop.pdf")
    plt.close(fig)
    print("->", FIG / "newton_loop.pdf")


if __name__ == "__main__":
    main()
