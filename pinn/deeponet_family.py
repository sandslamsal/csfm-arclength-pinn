"""DeepONet baseline for the deterioration family.

A deep operator network (DeepONet) given exactly what the other data-only
baselines see: the reference curves at the anchor levels and nothing at the
withheld levels. The branch network takes the deterioration parameters, the
trunk network takes the deflection, and the load factor is the dot product of
their outputs plus a bias:

    lambda(theta, delta) = sum_k b_k(theta) t_k(delta) + b0

Size is chosen without the withheld levels: every candidate (number of basis
functions p, width, depth) is scored by leaving out one interior anchor level
at a time and predicting it from the others (curve root-mean-square error);
the best candidate is then trained on all anchor levels at five seeds.

`fit_predict(...)` is shared with the two-parameter family
(baselines_family2d.py).

Run:  python3.12 deeponet_family.py   -> runs/deeponet_family.json
"""
from __future__ import annotations

import itertools
import json
from pathlib import Path

import numpy as np
import torch

torch.set_num_threads(1)
HERE = Path(__file__).resolve().parent
REF = HERE.parent / "oracle" / "deepbeam_family_newton_cap400.json"
TRAIN, TEST = ["0.00", "0.10", "0.20", "0.30"], ["0.05", "0.25"]
CANDIDATES = list(itertools.product([8, 16, 32], [32, 64], [2, 3]))   # p, width, depth
ITERS, LR, SEEDS = 5000, 2e-3, 5


def mlp(d_in: int, width: int, depth: int, d_out: int) -> torch.nn.Module:
    layers, d = [], d_in
    for _ in range(depth):
        layers += [torch.nn.Linear(d, width), torch.nn.SiLU()]
        d = width
    layers += [torch.nn.Linear(d, d_out)]
    return torch.nn.Sequential(*layers)


class DeepONet(torch.nn.Module):
    def __init__(self, d_branch: int, p: int, width: int, depth: int):
        super().__init__()
        self.branch = mlp(d_branch, width, depth, p)
        self.trunk = mlp(1, width, depth, p)
        self.b0 = torch.nn.Parameter(torch.zeros(1))

    def forward(self, th: torch.Tensor, d: torch.Tensor) -> torch.Tensor:
        # th: (F, d_branch) one row per curve; d: (N, 1) deflections
        return self.branch(th) @ self.trunk(d).T + self.b0      # (F, N)


def fit_predict(th_train: np.ndarray, d: np.ndarray, Y: np.ndarray,
                th_query: np.ndarray, cfg: tuple, seed: int,
                th_scale: np.ndarray, d_scale: float) -> np.ndarray:
    """Train on curves Y (F, N) at parameters th_train (F, k), all sampled at
    deflections d (N,); return predicted curves at th_query (Q, k)."""
    torch.manual_seed(seed)
    p, width, depth = cfg
    mu, sd = float(Y.mean()), float(Y.std()) or 1.0
    net = DeepONet(th_train.shape[1], p, width, depth)
    tb = torch.tensor(th_train / th_scale, dtype=torch.float32)
    tt = torch.tensor(d[:, None] / d_scale, dtype=torch.float32)
    yy = torch.tensor((Y - mu) / sd, dtype=torch.float32)
    opt = torch.optim.Adam(net.parameters(), lr=LR)
    for _ in range(ITERS):
        loss = ((net(tb, tt) - yy) ** 2).mean()
        opt.zero_grad(); loss.backward(); opt.step()
    with torch.no_grad():
        q = torch.tensor(th_query / th_scale, dtype=torch.float32)
        return net(q, tt).numpy() * sd + mu


def select(th: np.ndarray, d: np.ndarray, Y: np.ndarray, interior: list[int],
           th_scale: np.ndarray, d_scale: float) -> tuple:
    """Leave-one-level-out over the interior anchor levels; seed 0."""
    scores = {}
    for cfg in CANDIDATES:
        err = []
        for i in interior:
            keep = [j for j in range(len(th)) if j != i]
            pred = fit_predict(th[keep], d, Y[keep], th[i:i + 1], cfg, 0,
                               th_scale, d_scale)[0]
            err.append(np.sqrt(((pred - Y[i]) ** 2).mean()))
        scores[cfg] = float(np.mean(err))
    best = min(scores, key=scores.get)
    return best, scores


def main() -> None:
    c = json.load(open(REF))["curves"]
    d = np.array(c["0.00"]["delta"])
    th = np.array([[float(k)] for k in TRAIN])
    Y = np.stack([np.array(c[k]["lam"]) for k in TRAIN])
    scale, dsc = np.array([0.3]), 7.0
    best, scores = select(th, d, Y, interior=[1, 2], th_scale=scale, d_scale=dsc)
    print("selected (p, width, depth):", best, f"CV rmse {scores[best]:.4f}")
    out = dict(selected=list(best), cv_rmse={str(k): v for k, v in scores.items()},
               levels={})
    for k in TEST:
        true = np.array(c[k]["lam"])
        errs, rmses = [], []
        for seed in range(SEEDS):
            pred = fit_predict(th, d, Y, np.array([[float(k)]]), best, seed,
                               scale, dsc)[0]
            errs.append(float((pred.max() / true.max() - 1) * 100))
            rmses.append(float(np.sqrt(((pred - true) ** 2).mean())))
        out["levels"][k] = dict(peak_err_pct=errs, rmse=rmses,
                                peak_err_pct_mean=float(np.mean(errs)),
                                rmse_mean=float(np.mean(rmses)))
        print(f"{k}: peak {np.mean(errs):+.2f}% [{min(errs):+.2f}, {max(errs):+.2f}]"
              f"  rmse {np.mean(rmses):.4f}")
    (HERE / "runs" / "deeponet_family.json").write_text(json.dumps(out, indent=1))
    print("-> runs/deeponet_family.json")


if __name__ == "__main__":
    main()
