"""Two-parameter deterioration family: tie section loss x concrete strength
loss, one network (x, y, s, theta_tie, theta_fc) -> (u, lambda).

The pipeline is that of the tie-loss family (pinn_arclength_parametric.py,
pinn_arclength_parametric_resume.py, pinn_arclength_parametric_anchor_newton.py)
with a second design input and the rotation formed directly
(CSFM_ROTATION=direct):
  1. elastic pre-training, 2500 iterations at S_max = 0.5 mm;
  2. two elastic stages (alpha = 0; S_max = 0.5 and 2 mm; 2500 iterations);
  3. two cracked stages (alpha = 1; S_max = 5 mm, 2500 iterations, and
     10 mm, 5000 iterations; on a non-finite loss: reload, halve the rate);
  4. anchor fine-tune to a 20 mm window, 3000 iterations, anchor weight 200,
     anchors on the 3 x 3 grid of the path-B reference
     (oracle/family2d/, tie and strength loss each at 0, 15, 30 %); half the
     iterations anchor at a grid point, half are physics only at a
     continuous draw of both losses.
Each iteration draws one (tie loss, strength loss) pair; the material of that
iteration has f_c = 30 (1 - strength loss) MPa and rho_tie = 0.012 (1 - tie
loss). The four cell-centre test points (7.5 and 22.5 % on each axis) are
never anchored.

Run:  python3.12 parametric2d.py <seed>   -> runs/parametric_2d/seed<seed>/
      python3.12 parametric2d.py <seed> extend
          continues the anchor stage to 6750 iterations, the same number of
          visits per anchor as the tie-loss family -> result_long.json
"""
from __future__ import annotations

import os
os.environ["CSFM_ROTATION"] = "direct"          # before csfm_smooth is imported

import dataclasses                                                          # noqa: E402
import json                                                                 # noqa: E402
import sys                                                                  # noqa: E402
import time                                                                 # noqa: E402
from pathlib import Path                                                    # noqa: E402

import numpy as np                                                          # noqa: E402
import torch                                                                # noqa: E402

torch.set_num_threads(1)
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from anchor_loss import CSFMCurveTarget                                     # noqa: E402
from csfm_constitutive import CsfmMaterial                                  # noqa: E402
from model import ParametricArclengthPINN                                   # noqa: E402
from pinn_arclength import (                                                # noqa: E402
    FIXED_ARC_WEIGHT, GRAD_CLIP_NORM, RELOBRALO_EVERY, RELOBRALO_LOSSES,
    SIGN_WEIGHT, ReLoBraLo)
from pinn_arclength_parametric import (                                     # noqa: E402
    RHO_NOM, compute_losses_p, displacements_p)
from pretrain_elastic import bilinear_sample, elastic_fe                    # noqa: E402
from problem import DeepBeam                                                # noqa: E402

FC_NOM = 30.0
LO, HI = 0.0, 0.30
GRID = [0.0, 0.15, 0.30]
TEST = [0.075, 0.225]
REF_DIR = HERE.parent / "oracle" / "family2d"
STAGES = [(0.0, 0.5, 2500, 1.5e-3), (0.0, 2.0, 2500, 1.5e-3),
          (1.0, 5.0, 2500, 2.0e-4), (1.0, 10.0, 5000, 2.0e-4)]
PRE_ITERS, PRE_SMAX = 2500, 0.5
S_ANCHOR, ANCHOR_ITERS, ANCHOR_LR, ANCHOR_W, N_ANCHOR = 20.0, 3000, 1.5e-4, 200.0, 256
LR_FLOOR, CKPT_EVERY = 5.0e-5, 250


def theta(lt: float, lc: float) -> list[float]:
    c, h = 0.5 * (LO + HI), 0.5 * (HI - LO)
    return [(lt - c) / h, (lc - c) / h]


def prob_at(prob: DeepBeam, lt: float, lc: float) -> DeepBeam:
    return dataclasses.replace(prob, rho_tie=RHO_NOM * (1.0 - lt),
                               mat=CsfmMaterial(fc=FC_NOM * (1.0 - lc)))


def tag(a: float, b: float) -> str:
    return f"lt{a:.3f}_lc{b:.3f}"


def load_targets() -> dict:
    need = [REF_DIR / f"curve_{tag(a, b)}.json" for a in GRID for b in GRID]
    while not all(f.exists() for f in need):       # references still running
        time.sleep(60)
    out = {}
    for a in GRID:
        for b in GRID:
            c = json.loads((REF_DIR / f"curve_{tag(a, b)}.json").read_text())
            ok = np.array(c["converged"], dtype=bool)
            out[(a, b)] = CSFMCurveTarget(np.array(c["delta"])[ok],
                                          np.array(c["lam"])[ok])
    return out


def pretrain(net, prob, gen, rng) -> None:
    xy_fe, u_fe, info = elastic_fe(prob, nx=40, ny=20)
    delta_fe = float(-u_fe[info["load_nodes"], 1].mean())
    scale = PRE_SMAX / max(delta_fe, 1e-9)
    opt = torch.optim.Adam(net.parameters(), lr=2e-3)
    for it in range(PRE_ITERS):
        lt, lc = rng.uniform(LO, HI, size=2)
        n = 1024
        x = torch.rand(n, 1, generator=gen) * prob.L
        y = torch.rand(n, 1, generator=gen) * prob.H
        s = torch.rand(n, 1, generator=gen)
        u_t = bilinear_sample(xy_fe, u_fe, 40, 20, info["dx"], info["dy"], x, y) * scale
        th = torch.tensor([theta(lt, lc)], dtype=torch.float32).expand(n, -1)
        ux, uy, lam = displacements_p(net, prob, x, y, s, th)
        loss = (((ux - s * u_t[:, 0:1]) / PRE_SMAX) ** 2
                + ((uy - s * u_t[:, 1:2]) / PRE_SMAX) ** 2).mean() \
            + (((lam - s * scale) / scale) ** 2).mean()
        opt.zero_grad(); loss.backward(); opt.step()
        if it % 500 == 0:
            print(f"  pretrain it={it} loss={float(loss):.2e}", flush=True)


def run_stage(net, prob, gen, rng, alpha, S_max, iters, lr, targets=None):
    """One stage; on a non-finite loss, reload the last good weights, halve
    the rate (floor 5e-5) and continue."""
    last_good = {k: v.clone() for k, v in net.state_dict().items()}
    opt = torch.optim.Adam(net.parameters(), lr=lr)
    weighter = ReLoBraLo(list(RELOBRALO_LOSSES))
    rollbacks, clean, hist = 0, 0, []
    for it in range(iters):
        anchored = targets is not None and it % 2 == 0
        if anchored:
            lt, lc = GRID[rng.integers(3)], GRID[rng.integers(3)]
        else:
            lt, lc = rng.uniform(LO, HI, size=2)
        pit = prob_at(prob, lt, lc)
        opt.zero_grad()
        losses = compute_losses_p(net, pit, pit.mat, theta(lt, lc), alpha, gen,
                                  S_max_mm=S_max)
        l_anc = torch.zeros(())
        if anchored:
            xa, ya = pit.loaded_patch(N_ANCHOR, gen)
            sa = torch.rand(N_ANCHOR, 1, generator=gen)
            th = torch.tensor([theta(lt, lc)], dtype=torch.float32).expand(N_ANCHOR, -1)
            _ux, uy, lam = displacements_p(net, pit, xa, ya, sa, th)
            d = -uy
            tgt = targets[(lt, lc)]
            mask = (d.detach() <= float(tgt.deltas[-1])).float()
            l_anc = ((lam - tgt.interp(d.detach())) ** 2 * mask).sum() / mask.sum().clamp(min=1.0)
        if (any(not torch.isfinite(v).all() for v in losses.values())
                or not torch.isfinite(l_anc).all()):
            rollbacks += 1
            lr = max(LR_FLOOR, 0.5 * lr)
            net.load_state_dict(last_good)
            opt = torch.optim.Adam(net.parameters(), lr=lr)
            weighter = ReLoBraLo(list(RELOBRALO_LOSSES))
            clean = 0
            continue
        phys = {k: losses[k] for k in RELOBRALO_LOSSES}
        if it % RELOBRALO_EVERY == 0:
            weighter.update(phys)
        total = (weighter.weighted_sum(phys) + FIXED_ARC_WEIGHT * losses["arc"]
                 + SIGN_WEIGHT * losses["sign"] + ANCHOR_W * l_anc)
        total.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), max_norm=GRAD_CLIP_NORM)
        opt.step()
        clean += 1
        if clean >= CKPT_EVERY:
            last_good = {k: v.clone() for k, v in net.state_dict().items()}
            clean = 0
        if it % 250 == 0 or it == iters - 1:
            row = dict(iter=it, lt=float(lt), lc=float(lc), anchored=anchored,
                       total=float(total.detach()),
                       **{k: float(v.detach()) for k, v in losses.items()},
                       anchor=float(l_anc.detach()))
            hist.append(row)
            print(f"  it={it:5d} lt={lt:.2f} lc={lc:.2f} total={row['total']:.3e} "
                  f"eq={row['eq']:.2e} arc={row['arc']:.2e} anc={row['anchor']:.2e}",
                  flush=True)
    # as in the tie-loss family: the stage ends on the last good checkpoint
    net.load_state_dict(last_good)
    return dict(alpha=alpha, S_max=S_max, iters=iters, rollbacks=rollbacks, history=hist)


def eval_curves(net, prob, n_s: int = 160) -> dict:
    net.eval()
    out = {}
    with torch.no_grad():
        s = torch.linspace(0.0, 1.0, n_s).unsqueeze(-1)
        x = torch.full((n_s, 1), prob.x_load); y = torch.full((n_s, 1), prob.H)
        for a in sorted(set(GRID + TEST)):
            for b in sorted(set(GRID + TEST)):
                th = torch.tensor([theta(a, b)], dtype=torch.float32).expand(n_s, -1)
                _ux, uy, lam = displacements_p(net, prob, x, y, s, th)
                out[tag(a, b)] = dict(delta=(-uy).squeeze().tolist(),
                                      lam=lam.squeeze().tolist())
    net.train()
    return out


def extend(seed: int) -> None:
    """Continue the anchor stage of a finished run by EXTEND_ITERS iterations,
    6750 in all: with nine anchors instead of four, this gives each anchor as
    many visits as in the tie-loss family (3000 iterations, four anchors).
    -> runs/parametric_2d/seed<seed>/anchored_long.pt, result_long.json"""
    out_dir = HERE / "runs" / "parametric_2d" / f"seed{seed}"
    record = json.loads((out_dir / "result.json").read_text())
    torch.manual_seed(1000 + seed)
    gen = torch.Generator().manual_seed(1000 + seed)
    rng = np.random.default_rng(1000 + seed)
    prob = DeepBeam()
    net = ParametricArclengthPINN(width=96, depth=6, n_theta=2)
    net.symmetric = False
    net.load_state_dict(torch.load(out_dir / "anchored.pt", map_location="cpu"))
    targets = load_targets()
    t0 = time.time()
    print(f"\n[anchor, continued] S_max={S_ANCHOR} iters={EXTEND_ITERS}", flush=True)
    st = run_stage(net, prob, gen, rng, 1.0, S_ANCHOR, EXTEND_ITERS, ANCHOR_LR, targets)
    record["wall_s"]["anchor_continued"] = time.time() - t0
    record["anchor_continued_stage"] = {k: v for k, v in st.items() if k != "history"}
    record["anchor_iters_total"] = ANCHOR_ITERS + EXTEND_ITERS
    torch.save(net.state_dict(), out_dir / "anchored_long.pt")
    record["curves"] = eval_curves(net, prob)
    (out_dir / "result_long.json").write_text(json.dumps(record))
    print(f"done in {(time.time() - t0) / 60:.1f} min -> {out_dir}", flush=True)


EXTEND_ITERS = 3750


def main() -> None:
    if len(sys.argv) > 2 and sys.argv[2] == "extend":
        extend(int(sys.argv[1]))
        return
    seed = int(sys.argv[1]) if len(sys.argv) > 1 else 0
    out_dir = HERE / "runs" / "parametric_2d" / f"seed{seed}"
    out_dir.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(seed)
    gen = torch.Generator().manual_seed(seed)
    rng = np.random.default_rng(seed)
    prob = DeepBeam()
    net = ParametricArclengthPINN(width=96, depth=6, n_theta=2)
    net.symmetric = False
    record = dict(seed=seed, rotation="direct", stages=[], wall_s={})
    t0 = time.time()
    pretrain(net, prob, gen, rng)
    record["wall_s"]["pretrain"] = time.time() - t0
    for alpha, S_max, iters, lr in STAGES:
        t1 = time.time()
        print(f"\n[stage] alpha={alpha} S_max={S_max} iters={iters}", flush=True)
        st = run_stage(net, prob, gen, rng, alpha, S_max, iters, lr)
        st["wall_s"] = time.time() - t1
        record["stages"].append({k: v for k, v in st.items() if k != "history"})
        torch.save(net.state_dict(), out_dir / f"stage_a{alpha:.2f}_S{S_max:04.1f}.pt")
    record["wall_s"]["base"] = time.time() - t0
    targets = load_targets()
    t2 = time.time()
    print(f"\n[anchor] S_max={S_ANCHOR} iters={ANCHOR_ITERS} grid {GRID} x {GRID}", flush=True)
    st = run_stage(net, prob, gen, rng, 1.0, S_ANCHOR, ANCHOR_ITERS, ANCHOR_LR, targets)
    record["wall_s"]["anchor"] = time.time() - t2
    record["anchor_stage"] = {k: v for k, v in st.items() if k != "history"}
    torch.save(net.state_dict(), out_dir / "anchored.pt")
    record["curves"] = eval_curves(net, prob)
    record["wall_s"]["total"] = time.time() - t0
    (out_dir / "result.json").write_text(json.dumps(record))
    print(f"done in {(time.time() - t0) / 60:.1f} min -> {out_dir}", flush=True)


if __name__ == "__main__":
    main()
