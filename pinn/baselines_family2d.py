"""Two-parameter family (tie section loss x concrete strength loss): the
anchored network against data-only methods given the same nine solver curves.

Every method sees the nine anchor curves of the 3 x 3 grid (tie and strength
loss each at 0, 15 and 30 %; path B, 28 states each) and nothing at the four
test points, the cell centres (7.5 and 22.5 % on each axis). The anchor
curves are what the network's anchor sees: the converged states, interpolated
in the deflection across any unconverged state.

  bilinear     bilinear interpolation in the two losses at each deflection
  biquadratic  Lagrange interpolation through the 3 x 3 grid
  gp           Gaussian-process regression on (tie, strength, deflection)
  mlp          data-only perceptron, 3 x 64 SiLU, five seeds
  deeponet     branch (tie, strength), trunk deflection; size chosen by
               leaving out one non-corner anchor at a time; five seeds
  network      the anchored arc-length network (parametric2d.py), three seeds,
               after 3000 anchor iterations and after 6750 (network_long)

Scores at each test point: error of the peak load factor (%) and curve
root-mean-square error over the converged states.

Run:  python3.12 baselines_family2d.py            -> runs/baselines_family2d.json
      python3.12 baselines_family2d.py networks   re-scores the network entries only
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch

from deeponet_family import fit_predict, select

torch.set_num_threads(1)
HERE = Path(__file__).resolve().parent
FAM = HERE.parent / "oracle" / "family2d"
GRID = [0.0, 0.15, 0.30]
TEST = [(a, b) for a in (0.075, 0.225) for b in (0.075, 0.225)]
SCALE = np.array([0.3, 0.3])


def tag(a, b):
    return f"lt{a:.3f}_lc{b:.3f}"


def curve(a, b):
    c = json.loads((FAM / f"curve_{tag(a, b)}.json").read_text())
    return np.array(c["delta"]), np.array(c["lam"]), np.array(c["converged"], bool)


def anchor_curve(a, b, d):
    dd, ll, ok = curve(a, b)
    return np.interp(d, dd[ok], ll[ok])


def score(pred, true, ok):
    p, t = pred[ok], true[ok]
    return dict(peak_err_pct=float((p.max() / t.max() - 1) * 100),
                rmse=float(np.sqrt(((p - t) ** 2).mean())))


def lagrange(x, nodes):
    return np.array([np.prod([(x - nodes[m]) / (nodes[i] - nodes[m])
                              for m in range(len(nodes)) if m != i])
                     for i in range(len(nodes))])


def main() -> None:
    import sys
    if len(sys.argv) > 1 and sys.argv[1] == "networks":
        return rescore_networks()
    d, _, _ = curve(0.0, 0.0)
    anchors = [(a, b) for a in GRID for b in GRID]
    TH = np.array(anchors)
    # the anchor data of the network: converged states only, interpolated in
    # the deflection across any unconverged state (anchor_loss.CSFMCurveTarget)
    Y = np.stack([anchor_curve(a, b, d) for a, b in anchors])   # (9, 28)
    Yg = Y.reshape(3, 3, -1)                                     # [tie, strength, state]
    truth = {p: curve(*p) for p in TEST}
    out = {k: {} for k in ("bilinear", "biquadratic", "gp", "mlp", "deeponet")}

    for a, b in TEST:
        _, tl, ok = truth[(a, b)]
        i = 0 if a < 0.15 else 1; j = 0 if b < 0.15 else 1
        fa = (a - GRID[i]) / (GRID[i + 1] - GRID[i]); fb = (b - GRID[j]) / (GRID[j + 1] - GRID[j])
        bil = ((1 - fa) * (1 - fb) * Yg[i, j] + fa * (1 - fb) * Yg[i + 1, j]
               + (1 - fa) * fb * Yg[i, j + 1] + fa * fb * Yg[i + 1, j + 1])
        out["bilinear"][tag(a, b)] = score(bil, tl, ok)
        wa, wb = lagrange(a, GRID), lagrange(b, GRID)
        out["biquadratic"][tag(a, b)] = score(np.einsum("i,j,ijk->k", wa, wb, Yg), tl, ok)

    from sklearn.gaussian_process import GaussianProcessRegressor
    from sklearn.gaussian_process.kernels import RBF, ConstantKernel, WhiteKernel
    XX = np.array([[a, b, dj] for (a, b) in anchors for dj in d])
    sc = np.array([0.3, 0.3, 7.0])
    gp = GaussianProcessRegressor(ConstantKernel(1.0) * RBF([0.3, 0.3, 0.2]) + WhiteKernel(1e-6),
                                  normalize_y=True, n_restarts_optimizer=5, random_state=0)
    gp.fit(XX / sc, Y.ravel())
    out["gp_kernel"] = str(gp.kernel_)
    for a, b in TEST:
        _, tl, ok = truth[(a, b)]
        pred = gp.predict(np.array([[a, b, dj] for dj in d]) / sc)
        out["gp"][tag(a, b)] = score(pred, tl, ok)

    Xt = torch.tensor(XX / sc, dtype=torch.float32)
    Yt = torch.tensor(Y.ravel(), dtype=torch.float32)[:, None]
    mlp_scores = {tag(a, b): [] for a, b in TEST}
    for seed in range(5):
        torch.manual_seed(seed)
        net = torch.nn.Sequential(torch.nn.Linear(3, 64), torch.nn.SiLU(),
                                  torch.nn.Linear(64, 64), torch.nn.SiLU(),
                                  torch.nn.Linear(64, 64), torch.nn.SiLU(),
                                  torch.nn.Linear(64, 1))
        opt = torch.optim.Adam(net.parameters(), lr=2e-3)
        for _ in range(5000):
            loss = ((net(Xt) - Yt) ** 2).mean()
            opt.zero_grad(); loss.backward(); opt.step()
        for a, b in TEST:
            _, tl, ok = truth[(a, b)]
            q = torch.tensor(np.array([[a, b, dj] for dj in d]) / sc, dtype=torch.float32)
            with torch.no_grad():
                mlp_scores[tag(a, b)].append(score(net(q).numpy()[:, 0], tl, ok))
    out["mlp"] = mlp_scores

    noncorner = [k for k, (a, b) in enumerate(anchors) if not (a in (0.0, 0.30) and b in (0.0, 0.30))]
    best, cv = select(TH, d, Y, interior=noncorner, th_scale=SCALE, d_scale=7.0)
    out["deeponet_selected"] = list(best)
    don = {tag(a, b): [] for a, b in TEST}
    for seed in range(5):
        pred = fit_predict(TH, d, Y, np.array(TEST), best, seed, SCALE, 7.0)
        for q, (a, b) in enumerate(TEST):
            _, tl, ok = truth[(a, b)]
            don[tag(a, b)].append(score(pred[q], tl, ok))
    out["deeponet"] = don

    # the anchored network: 3000 anchor iterations (result.json) and the
    # continued run, 6750 in all (result_long.json); also scored at the
    # nine anchors, to separate the fit from the interpolation
    for key, fn in (("network", "result.json"), ("network_long", "result_long.json")):
        net_scores = {tag(a, b): [] for a, b in TEST + anchors}
        for seed in range(3):
            f = HERE / "runs" / "parametric_2d" / f"seed{seed}" / fn
            if not f.exists():
                continue
            r = json.loads(f.read_text())["curves"]
            for a, b in TEST + anchors:
                dd, tl, ok = curve(a, b)
                c = r[tag(a, b)]
                nd, nl = np.array(c["delta"]), np.array(c["lam"])
                o = np.argsort(nd)
                pred = np.interp(dd, nd[o], nl[o])      # network at the reference deflections
                net_scores[tag(a, b)].append(score(pred, tl, ok))
        out[key] = net_scores

    print(f"{'method':>12}" + "".join(f"{tag(a, b):>22}" for a, b in TEST))
    for m in ("bilinear", "biquadratic", "gp", "mlp", "deeponet", "network", "network_long"):
        row = []
        for a, b in TEST:
            v = out[m][tag(a, b)]
            if isinstance(v, list):
                if not v:
                    row.append(f"{'-':>22}"); continue
                pe = [x["peak_err_pct"] for x in v]; rm = [x["rmse"] for x in v]
                row.append(f"{np.mean(pe):+7.2f}% [{min(pe):+.2f},{max(pe):+.2f}] {np.mean(rm):.4f}")
            else:
                row.append(f"{v['peak_err_pct']:+10.2f}%  {v['rmse']:9.4f}")
        print(f"{m:>12}" + "".join(f"{x:>22}" for x in row))
    (HERE / "runs" / "baselines_family2d.json").write_text(json.dumps(out, indent=1))
    print("-> runs/baselines_family2d.json")


def rescore_networks() -> None:
    """Re-score the network entries only, keeping the fitted baselines."""
    f = HERE / "runs" / "baselines_family2d.json"
    out = json.loads(f.read_text())
    anchors = [(a, b) for a in GRID for b in GRID]
    for key, fn in (("network", "result.json"), ("network_long", "result_long.json")):
        sc = {tag(a, b): [] for a, b in TEST + anchors}
        for seed in range(3):
            g = HERE / "runs" / "parametric_2d" / f"seed{seed}" / fn
            if not g.exists():
                continue
            r = json.loads(g.read_text())["curves"]
            for a, b in TEST + anchors:
                dd, tl, ok = curve(a, b)
                c = r[tag(a, b)]
                nd, nl = np.array(c["delta"]), np.array(c["lam"])
                o = np.argsort(nd)
                sc[tag(a, b)].append(score(np.interp(dd, nd[o], nl[o]), tl, ok))
        out[key] = sc
    f.write_text(json.dumps(out, indent=1))
    for key in ("network", "network_long"):
        for t, v in out[key].items():
            if v:
                pe = [x["peak_err_pct"] for x in v]; rm = [x["rmse"] for x in v]
                print(f"{key:>13} {t}: peak {np.mean(pe):+.2f}% [{min(pe):+.2f},{max(pe):+.2f}] rmse {np.mean(rm):.4f}")
    print("-> runs/baselines_family2d.json (networks re-scored)")


if __name__ == "__main__":
    main()
