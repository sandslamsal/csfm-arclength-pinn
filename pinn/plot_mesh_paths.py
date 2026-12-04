"""Mesh refinement of the deep-beam reference, both converged paths. Replaces the submitted mesh-sensitivity figure.

  (a) path B (elastic and secant predictor) on four meshes, converged
      states only, with the peak of each starred;
  (b) peak load factor against element size for path A (three meshes
      converge), path B (all four) and path B with the
      crack-band scaling of k_c2 (crackband_kc2.py).

Data: oracle/mesh_pred_<nx>x<ny>_L0.00.json (path B),
      oracle/mesh_obj_<nx>x<ny>_L0.json (path A),
      oracle/mesh_cb_<nx>x<ny>.json (crack band; 40x20 is path B itself).
Writes figures/mesh_sensitivity.pdf (vector) and .png.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import figstyle as F                                                        # noqa: E402
import matplotlib.pyplot as plt                                             # noqa: E402

F.apply()
HERE = Path(__file__).resolve().parent
OR = HERE.parent / "oracle"
FIG = HERE.parent / "figures"
MESHES = [(20, 10), (40, 20), (60, 30), (80, 40)]
STY = [dict(color=F.BLACK, ls='-', marker='o'),
       dict(color=F.VERM, ls=(0, (4, 2)), marker='s'),
       dict(color=F.SKY, ls=(0, (1.4, 1.3)), marker='^'),
       dict(color=F.GREEN, ls=(0, (6, 2, 1.4, 2)), marker='D')]


def path_b(nx, ny):
    d = json.load(open(OR / f"mesh_pred_{nx}x{ny}_L0.00.json"))
    ok = np.array(d["converged"])
    lam = np.array(d["lam"], dtype=float)
    lam[~ok] = np.nan                  # unconverged states break the line
    return (np.array(d["delta"]), lam, d["lam_peak"], d["d_peak"],
            2000.0 / nx)


def path_a(nx, ny):
    f = OR / f"mesh_obj_{nx}x{ny}_L0.json"
    r = json.load(open(f))["runs"]["0.00"]
    ok = np.array(r["converged"])
    if not ok.any():
        return None
    lam = np.array(r["lam"])
    i = int(np.argmax(np.where(ok, lam, -np.inf)))
    return lam[i], r["delta"][i], 2000.0 / nx


def main() -> None:
    fig, (ax, ax2) = plt.subplots(1, 2, figsize=(F.FIG_W, 2.9),
                                  width_ratios=[1.45, 1.0],
                                  constrained_layout=True)
    hs_b, pk_b = [], []
    for (nx, ny), st in zip(MESHES, STY):
        d, l, lp, dp, h = path_b(nx, ny)
        ax.plot(d, l, color=st['color'], ls=st['ls'], lw=1.6,
                label=f"h = {h:.0f} mm")
        ax.plot(dp, lp, marker='*', color=st['color'], ms=10, mec='white',
                mew=0.5, zorder=5, ls='none')
        hs_b.append(h); pk_b.append(lp)
    ax.set_xlabel(r"loaded-patch deflection $\delta$ (mm)")
    ax.set_ylabel(r"load factor $\lambda$")
    ax.set_xlim(0, 7.3); ax.set_ylim(0, 1.6)
    F.clean(ax)
    ax.legend(loc="lower right", fontsize=F.FS_ANNOT, frameon=True)
    F.panel(ax, 'a', 'path B, converged states')

    ha, pa = [], []
    for nx, ny in MESHES:
        r = path_a(nx, ny)
        if r is not None:
            pa.append(r[0]); ha.append(r[2])
    ax2.plot(hs_b, pk_b, color=F.BLUE, marker='o', ls='-', lw=1.4,
             label='path B (four meshes)')
    ax2.plot(ha, pa, color=F.VERM, marker='s', ls=(0, (4, 2)), lw=1.4,
             mfc='white', label='path A (three converge)')
    hc, pc = [], []
    for nx, ny in MESHES:
        f = OR / f"mesh_cb_{nx}x{ny}.json"
        if (nx, ny) == (40, 20):        # h = h_ref: the law is unchanged
            d = json.load(open(OR / "mesh_pred_40x20_L0.00.json"))
        else:
            d = json.load(open(f))
        hc.append(2000.0 / nx); pc.append(d["lam_peak"])
    ax2.plot(hc, pc, color=F.GREEN, marker='^', ls=(0, (1.4, 1.3)), lw=1.4,
             label='path B, crack band')
    ax2.set_xlabel("element size h (mm)")
    ax2.set_ylabel(r"peak $\lambda$")
    ax2.set_xlim(110, 15)
    ax2.set_ylim(1.29, 1.43)
    F.clean(ax2)
    ax2.legend(loc="upper right", fontsize=F.FS_ANNOT, frameon=True)
    F.panel(ax2, 'b', 'peak against element size')
    for ext in ("pdf", "png"):
        fig.savefig(FIG / f"mesh_sensitivity.{ext}", dpi=300)
    plt.close(fig)
    print("peaks B", [round(v, 4) for v in pk_b], "A", [round(v, 4) for v in pa],
          "crack band", [round(v, 4) for v in pc])


if __name__ == "__main__":
    main()
