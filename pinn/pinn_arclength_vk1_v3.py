"""VK1 PINN v3: warm-start from the elastic stage-2 weights, run a
single full-cracked stage at SMALL S_max with SMALL LR + per-iteration
gradient sanitisation (NaN/Inf -> 0 before the optimizer step).

The NaN diagnosis on attempts v1 and v2 was: forward losses are finite
at every alpha at the elastic-stage-2 checkpoint, but the gradient
through the C^1-smooth cracked-membrane explodes to NaN on isolated
collocation points (third-order autograd through bending strains in a
slender H/L=2.47 wall). Standard gradient clipping does not help
because the L2 norm of an Inf-containing gradient is Inf, so the
clip is a no-op. Sanitising NaN/Inf -> 0 keeps the optimizer in a
finite-update regime and lets the cracked field develop from those
samples that DO have finite gradients.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from model import ArclengthPINN                                             # noqa: E402
from pinn_arclength import (                                                # noqa: E402
    FIXED_ARC_WEIGHT, RELOBRALO_EVERY, RELOBRALO_LOSSES, SEED,
    ReLoBraLo,
)
from compute_losses_vk1 import compute_losses_vk1                            # noqa: E402
from wallpier_vk1 import WallPierVK1                                         # noqa: E402


ALPHA = 1.0
S_MAX_MM = 2.0                    # cracked stage at small S_max; CSFM
                                   # ref at delta=2mm has lambda ~ 0.3
LR = 1e-5                          # very small for VK1's slender wall
GRAD_CLIP_NORM = 0.1               # tight (after sanitisation)
LAMBDA_FLOOR_RATE = 0.15            # < CSFM no-N at delta=2mm (~0.3)
LAMBDA_FLOOR_WEIGHT = 50.0
N_ITER = 4000


def sanitise_grads_(net: torch.nn.Module) -> int:
    """Replace any NaN/Inf in parameter gradients with 0. Returns the
    number of parameters that had at least one bad value."""
    n_bad = 0
    for p in net.parameters():
        if p.grad is None:
            continue
        bad = ~torch.isfinite(p.grad)
        if bad.any():
            p.grad[bad] = 0.0
            n_bad += int(bad.sum().item())
    return n_bad


def main() -> None:
    prob = WallPierVK1(include_N=False)
    here = Path(__file__).resolve().parent
    out_dir = here / "runs" / "vk1_v3"
    out_dir.mkdir(parents=True, exist_ok=True)
    warmstart = here / "runs" / "vk1" / "vk1_pinn_stage2_a000_S050.pt"
    if not warmstart.exists():
        raise FileNotFoundError(warmstart)

    gen = torch.Generator().manual_seed(SEED)
    torch.manual_seed(SEED)
    net = ArclengthPINN(width=96, depth=6)
    net.load_state_dict(torch.load(warmstart))
    print(f"warm-start from {warmstart}")
    print(f"[continuation] alpha={ALPHA:.2f}  S_max={S_MAX_MM:.2f} mm  "
          f"lr={LR:.1e}  grad_clip={GRAD_CLIP_NORM}  "
          f"lam_floor={LAMBDA_FLOOR_RATE}")

    opt = torch.optim.Adam(net.parameters(), lr=LR)
    weighter = ReLoBraLo(list(RELOBRALO_LOSSES))
    last_good = {k: v.clone() for k, v in net.state_dict().items()}

    history: list[dict] = []
    skipped = 0
    t0 = time.time()
    for it in range(N_ITER):
        opt.zero_grad()
        losses = compute_losses_vk1(
            net, prob, ALPHA, gen, S_max_mm=S_MAX_MM,
            lambda_floor_rate=LAMBDA_FLOOR_RATE,
        )
        if any(torch.isnan(v).any() for v in losses.values()):
            # forward NaN -- skip update entirely (extremely rare with
            # the C^1 membrane, but if it ever happens, rolling back
            # would lose progress; just retry next iter with fresh samples)
            skipped += 1
            continue

        physics = {n: losses[n] for n in RELOBRALO_LOSSES}
        if it % RELOBRALO_EVERY == 0:
            weighter.update(physics)
        total = (weighter.weighted_sum(physics)
                 + FIXED_ARC_WEIGHT * losses["arc"]
                 + LAMBDA_FLOOR_WEIGHT * losses["lam_floor"])
        total.backward()

        n_bad = sanitise_grads_(net)
        torch.nn.utils.clip_grad_norm_(net.parameters(),
                                       max_norm=GRAD_CLIP_NORM)
        opt.step()

        # Check parameters themselves haven't gone NaN (defensive)
        if any(not torch.isfinite(p).all() for p in net.parameters()):
            print(f"  [PARAM NaN at iter {it}] rolling back to last good")
            net.load_state_dict(last_good)
            break

        if it % 250 == 0 or it == N_ITER - 1:
            row = {"iter": it, "total": float(total.detach()),
                   "n_bad_grad": n_bad}
            row.update({n: float(losses[n].detach()) for n in losses})
            history.append(row)
            print(f"  it={it:5d}  total={float(total.detach()):.3e}  "
                  f"eq={float(losses['eq']):.2e}  "
                  f"supp={float(losses['supp']):.2e}  "
                  f"arc={float(losses['arc']):.2e}  "
                  f"load={float(losses['load']):.2e}  "
                  f"lam_floor={float(losses['lam_floor']):.2e}  "
                  f"n_bad_grad={n_bad}  skipped={skipped}")
            with torch.no_grad():
                s_probe = torch.linspace(0, 1, 6).unsqueeze(-1)
                xp = torch.full_like(s_probe, 0.0)
                yp = torch.full_like(s_probe, prob.h_eff)
                xy_n = torch.cat([xp / prob.L, yp / prob.H], dim=-1)
                _, lam_pr = net(xy_n, s_probe)
                vals = ", ".join(f"{float(lam_pr[k]):+.2f}" for k in range(6))
                print(f"         lambda(s in [0..1]) = [{vals}]")
            last_good = {k: v.clone() for k, v in net.state_dict().items()}

    wall = time.time() - t0
    torch.save(net.state_dict(), out_dir / "vk1_pinn.pt")
    with open(out_dir / "training_history.json", "w") as f:
        json.dump({"history": history, "wall_s": wall, "skipped": skipped,
                   "alpha": ALPHA, "S_max_mm": S_MAX_MM, "lr": LR,
                   "grad_clip": GRAD_CLIP_NORM,
                   "lambda_floor_rate": LAMBDA_FLOOR_RATE,
                   "lambda_floor_weight": LAMBDA_FLOOR_WEIGHT,
                   "warmstart": str(warmstart.name)}, f)
    print(f"\nwall: {wall:.1f}s  total_skipped_iters: {skipped}")
    print(f"-> {out_dir}/vk1_pinn.pt")


if __name__ == "__main__":
    main()
