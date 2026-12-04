"""Field parts of the graphical abstract: the minor principal
stress of the deep beam at the limit point of two networks, drawn per
element of the reference mesh, and their common color ramp. No text is
drawn here; figures/graphical_abstract/GraphicalAbstract.tex
places the parts and adds every label, as in the TikZ figures.

  field_loss.pdf    un-anchored arc-length network (trained on a loss) at its
                    limit point, s = 0.83 (the state of the free-body check)
  field_newton.pdf  network trained with Newton corrections (deep beam,
                    seed 0) at its limit point
  colorbar.pdf      common ramp, sigma_2 from VMIN to 0 MPa
  ga_numbers.json   the free-body numbers quoted in the abstract

Run:  python3.12 make_graphical_abstract_rev1.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.tri as mtri
from matplotlib.colorbar import ColorbarBase
from matplotlib.colors import Normalize

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(1, str(HERE.parent / "oracle"))
sys.path.append(str(HERE.parents[1] / "P2-CACAIE-Published" / "pinn"))
from csfm_fe_torch import DT, FEModel, membrane_hard                       # noqa: E402
from fe_audit import audit_fields                                          # noqa: E402
from fe_nodal import NodalPathNet, Path as NPath                           # noqa: E402
from oracle_rho_sweep import RHO_NOM, deepbeam_rho                         # noqa: E402
import force_audit as FA                                                   # noqa: E402
from model import ArclengthPINN                                            # noqa: E402
from problem import DeepBeam                                               # noqa: E402

OUT = HERE.parent / "figures" / "graphical_abstract"
VMIN = -32.0          # MPa, common lower end of the ramp (both fields reach -31.3)
W_MM, H_MM = 30.0, 15.0


def sigma2(sx, sy, txy):
    c = 0.5 * (sx + sy)
    r = np.sqrt((0.5 * (sx - sy)) ** 2 + txy ** 2)
    return c - r


def draw(fem, val, path, levels=41):
    """Field style: element values averaged to the nodes, filled
    contours with many levels; no compression (at or above 0) left white."""
    xy = fem.xy.numpy(); conn = fem.conn.numpy()
    tri = mtri.Triangulation(xy[:, 0], xy[:, 1], conn)
    acc = np.zeros(len(xy)); cnt = np.zeros(len(xy))
    for k in range(3):
        np.add.at(acc, conn[:, k], val); np.add.at(cnt, conn[:, k], 1.0)
    node = np.maximum(acc / np.maximum(cnt, 1.0), VMIN)
    fig = plt.figure(figsize=(W_MM / 25.4, H_MM / 25.4))
    ax = fig.add_axes([0, 0, 1, 1])
    L = float(xy[:, 0].max()); H = float(xy[:, 1].max())
    ax.set_xlim(0, L); ax.set_ylim(0, H); ax.axis("off")
    ax.tricontourf(tri, node, levels=np.linspace(VMIN, 0.0, levels), cmap="viridis",
                   antialiased=False, extend="min")
    fig.savefig(path)
    plt.close(fig)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    fem = FEModel(deepbeam_rho(RHO_NOM))
    xy = fem.xy.numpy(); conn = fem.conn.numpy()
    cen = xy[conn].mean(1)
    nums = {}

    # (1) un-anchored network trained on a loss, at its limit point (float32,
    #     as trained and as in force_audit.py)
    torch.set_default_dtype(torch.float32)
    prob = DeepBeam()
    net = ArclengthPINN(width=96, depth=6)
    sd = torch.load(HERE / "runs" / "arclength_pinn_latest.pt", map_location="cpu")
    net.load_state_dict(sd["model"] if isinstance(sd, dict) and "model" in sd else sd)
    net.eval()
    s_lp = 0.83
    x = torch.tensor(cen[:, 0:1], dtype=torch.float32)
    y = torch.tensor(cen[:, 1:2], dtype=torch.float32)
    s = torch.full_like(x, s_lp)
    sx, sy, txy, lam = FA.stress(net, prob, x, y, s)
    s2_loss = sigma2(sx.detach().numpy()[:, 0], sy.detach().numpy()[:, 0],
                     txy.detach().numpy()[:, 0])
    row = FA.audit(net, prob, s_lp)
    nums["loss"] = dict(s=s_lp, lam=row["lam"], delta_mm=row["delta_mm"],
                        support_over_P=row["R_over_P"],
                        top_edge_over_P=row["F_top_free_kN"] / row["P_applied_kN"],
                        soffit_over_P=row["F_soffit_free_kN"] / row["P_applied_kN"],
                        sigma2_min=float(s2_loss.min()), sigma2_median=float(np.median(s2_loss)))
    draw(fem, s2_loss, OUT / "field_loss.pdf")

    # (2) network trained with Newton corrections, at its limit point
    torch.set_default_dtype(DT)
    S = 7.0
    nn_ = NodalPathNet(int(fem.free.sum()), width=64, depth=3)
    nn_.load_state_dict(torch.load(HERE / "runs" / "fe_newton_loop_s0" / "net_S7.pt",
                                   map_location="cpu"))
    path = NPath(nn_, fem, S)
    sg = torch.linspace(0, 1, 701, dtype=DT)[:, None]
    with torch.no_grad():
        _, lg = path(sg)
    k = int(torch.argmax(lg)); s_pk = float(sg[k, 0])
    with torch.no_grad():
        U, lam = path(torch.tensor([[s_pk]], dtype=DT))
        eps = fem.strains(U)
        sxn, syn, txyn = membrane_hard(eps[..., 0], eps[..., 1], eps[..., 2],
                                       fem.rx[None], fem.ry, fem.prob.mat)
    s2_newton = sigma2(sxn.numpy()[0], syn.numpy()[0], txyn.numpy()[0])
    a = audit_fields(fem, U, lam)[0]
    nums["newton"] = dict(s=s_pk, delta_mm=s_pk * S, lam=float(lam[0]),
                          support_over_P=a["support_over_P"], worst_cut_over_P=a["worst_cut_over_P"],
                          free_resultant_y_over_P=a.get("free_resultant_y_over_P"),
                          sigma2_min=float(s2_newton.min()),
                          sigma2_median=float(np.median(s2_newton)))
    draw(fem, s2_newton, OUT / "field_newton.pdf")

    # common color ramp, vector
    fig = plt.figure(figsize=(24 / 25.4, 1.8 / 25.4))
    ax = fig.add_axes([0, 0, 1, 1])
    cb = ColorbarBase(ax, cmap="viridis", norm=Normalize(VMIN, 0.0), orientation="horizontal")
    cb.outline.set_visible(False); ax.set_xticks([]); ax.set_yticks([])
    cb.solids.set_rasterized(False); cb.solids.set_edgecolor("face")
    fig.savefig(OUT / "colorbar.pdf")
    plt.close(fig)
    (OUT / "ga_numbers.json").write_text(json.dumps(nums, indent=1))
    print(json.dumps(nums, indent=1))


if __name__ == "__main__":
    main()
