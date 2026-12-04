"""Data-only baselines for the deterioration family.

Every baseline sees exactly what the anchored network saw from the solver:
the four reference curves at 0, 10, 20 and 30 % tie section loss (28 states
each, 0.25 to 7.0 mm). Each predicts the two withheld curves (5 % and 25 %),
which no training term of the network touched.

  linear     linear interpolation in the section loss at each deflection
  cubic      cubic Lagrange interpolation through the four levels
  gp         Gaussian-process regression on (loss, delta) -> lambda
             (RBF x constant kernel + white noise, marginal-likelihood fit)
  mlp        data-only multilayer perceptron (loss, delta) -> lambda,
             3 x 64 SiLU, Adam 5000 its, five seeds

Reported per withheld level: peak load factor error (%), and the curve
root-mean-square error in lambda over the 28 states.

Run:  python3.12 baselines_family.py   -> runs/baselines_family.json
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
REF = HERE.parent / "oracle" / "deepbeam_family_newton_cap400.json"
TRAIN, TEST = ["0.00", "0.10", "0.20", "0.30"], ["0.05", "0.25"]


def load():
    c = json.load(open(REF))["curves"]
    d = np.array(c["0.00"]["delta"])
    lam = {k: np.array(v["lam"]) for k, v in c.items()}
    th = {k: float(k) for k in c}
    return d, lam, th


def score(pred, true):
    return dict(peak_err_pct=float((pred.max() / true.max() - 1) * 100),
                rmse=float(np.sqrt(((pred - true) ** 2).mean())))


def main() -> None:
    d, lam, th = load()
    X = np.array([th[k] for k in TRAIN])
    Y = np.stack([lam[k] for k in TRAIN])          # (4, 28)
    out = {}

    # linear and cubic interpolation in theta, deflection by deflection
    for name in ("linear", "cubic"):
        out[name] = {}
        for k in TEST:
            t = th[k]
            if name == "linear":
                pred = np.array([np.interp(t, X, Y[:, j])
                                 for j in range(len(d))])
            else:
                w = np.array([np.prod([(t - X[m]) / (X[i] - X[m])
                                       for m in range(4) if m != i])
                              for i in range(4)])
                pred = w @ Y
            out[name][k] = score(pred, lam[k])

    # Gaussian-process regression
    from sklearn.gaussian_process import GaussianProcessRegressor
    from sklearn.gaussian_process.kernels import RBF, ConstantKernel, \
        WhiteKernel
    XX = np.array([[th[k], dj] for k in TRAIN for dj in d])
    yy = np.concatenate([lam[k] for k in TRAIN])
    sc = np.array([0.3, 7.0])
    gp = GaussianProcessRegressor(
        ConstantKernel(1.0) * RBF([0.3, 0.2]) + WhiteKernel(1e-6),
        normalize_y=True, n_restarts_optimizer=5, random_state=0)
    gp.fit(XX / sc, yy)
    out["gp"] = {}
    for k in TEST:
        pred = gp.predict(np.array([[th[k], dj] for dj in d]) / sc)
        out["gp"][k] = score(pred, lam[k])
    out["gp_kernel"] = str(gp.kernel_)

    # data-only MLP, five seeds
    out["mlp"] = {k: [] for k in TEST}
    Xt = torch.tensor(XX / sc, dtype=torch.float32)
    Yt = torch.tensor(yy, dtype=torch.float32)[:, None]
    for seed in range(5):
        torch.manual_seed(seed)
        net = torch.nn.Sequential(
            torch.nn.Linear(2, 64), torch.nn.SiLU(),
            torch.nn.Linear(64, 64), torch.nn.SiLU(),
            torch.nn.Linear(64, 64), torch.nn.SiLU(),
            torch.nn.Linear(64, 1))
        opt = torch.optim.Adam(net.parameters(), lr=2e-3)
        for it in range(5000):
            loss = ((net(Xt) - Yt) ** 2).mean()
            opt.zero_grad(); loss.backward(); opt.step()
        for k in TEST:
            q = torch.tensor(np.array([[th[k], dj] for dj in d]) / sc,
                             dtype=torch.float32)
            with torch.no_grad():
                pred = net(q).numpy()[:, 0]
            out["mlp"][k].append(score(pred, lam[k]))
    for k in TEST:
        e = np.array([r["peak_err_pct"] for r in out["mlp"][k]])
        r = np.array([r["rmse"] for r in out["mlp"][k]])
        out["mlp"][k] = dict(peak_err_pct_mean=float(e.mean()),
                             peak_err_pct_range=[float(e.min()),
                                                 float(e.max())],
                             rmse_mean=float(r.mean()),
                             seeds=5)

    print(f"{'baseline':>8}{'5% peak':>10}{'5% rmse':>10}"
          f"{'25% peak':>10}{'25% rmse':>10}")
    for name in ("linear", "cubic", "gp", "mlp"):
        a, b = out[name]["0.05"], out[name]["0.25"]
        pa = a.get("peak_err_pct", a.get("peak_err_pct_mean"))
        pb = b.get("peak_err_pct", b.get("peak_err_pct_mean"))
        ra = a.get("rmse", a.get("rmse_mean"))
        rb = b.get("rmse", b.get("rmse_mean"))
        print(f"{name:>8}{pa:>+10.2f}{ra:>10.4f}{pb:>+10.2f}{rb:>10.4f}")
    json.dump(out, open(HERE / "runs" / "baselines_family.json", "w"),
              indent=1)
    print("-> runs/baselines_family.json")


if __name__ == "__main__":
    main()
