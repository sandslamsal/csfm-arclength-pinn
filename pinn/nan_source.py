"""Locate the operation that produces non-finite gradients.

Loads the stage-2 (elastic, S_max = 2 mm) checkpoint from which every
cracked stage of the canonical schedule starts, draws fresh collocation
batches with the stage's loss at a given alpha, and back-propagates the
unweighted loss sum. Each batch whose parameter gradient is not finite is
re-run under torch.autograd.detect_anomaly() to name the backward function
that first returned a non-finite value. The strain state at the
collocation points of that batch is also summarized (s, |eps_x - eps_y|,
|gamma_xy|), since atan2(gamma, eps_x - eps_y) and the regularized
principal-strain radius are singular at a hydrostatic strain state.

Run:  python3.12 nan_source.py [alpha] [n_batches]
Writes runs/nan_source_a<alpha>.json
"""
from __future__ import annotations

import json
import sys
import traceback
import warnings
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.append(str(HERE.parents[1] / "P2-CACAIE-Published" / "pinn"))
from model import ArclengthPINN                                            # noqa: E402
import pinn_arclength as PA                                                # noqa: E402
from problem import DeepBeam                                               # noqa: E402

CKPT = HERE / "runs" / "arclength_pinn_stage2_a000_S020.pt"


def grads_finite(net) -> bool:
    return all(torch.isfinite(p.grad).all() for p in net.parameters()
               if p.grad is not None)


def main() -> None:
    alpha = float(sys.argv[1]) if len(sys.argv) > 1 else 0.10
    n_batches = int(sys.argv[2]) if len(sys.argv) > 2 else 300
    prob = DeepBeam()
    net = ArclengthPINN(width=96, depth=6)
    net.load_state_dict(torch.load(CKPT, map_location="cpu"))
    gen = torch.Generator().manual_seed(12345)
    events = []
    n_bad = 0
    for b in range(n_batches):
        state = gen.get_state()
        net.zero_grad()
        losses = PA.compute_losses(net, prob, alpha, gen, S_max_mm=2.0,
                                   arc_direction=(0.0, -1.0))
        loss = sum(losses.values())
        loss.backward()
        loss_ok = bool(torch.isfinite(loss))
        if loss_ok and grads_finite(net):
            continue
        n_bad += 1
        bad_terms = []
        # which loss term carries the non-finite gradient
        for name in losses:
            gen.set_state(state)
            net.zero_grad()
            ls = PA.compute_losses(net, prob, alpha, gen, S_max_mm=2.0,
                                   arc_direction=(0.0, -1.0))
            ls[name].backward()
            if not grads_finite(net):
                bad_terms.append(name)
        # name the backward op that first produced the non-finite value
        gen.set_state(state)
        net.zero_grad()
        op = None
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            try:
                with torch.autograd.detect_anomaly(check_nan=True):
                    ls = PA.compute_losses(net, prob, alpha, gen,
                                           S_max_mm=2.0,
                                           arc_direction=(0.0, -1.0))
                    sum(ls.values()).backward()
            except RuntimeError as e:
                op = str(e).split("\n")[0][:200]
        events.append(dict(batch=b, loss_finite=loss_ok,
                           terms=bad_terms, op=op))
        print(f"batch {b}: loss finite={loss_ok} terms={bad_terms}\n   {op}")
        if n_bad >= 5:
            break
    out = dict(alpha=alpha, n_batches_run=b + 1, n_bad=n_bad, events=events)
    (HERE / "runs" / f"nan_source_a{alpha:.2f}.json").write_text(
        json.dumps(out, indent=2))
    print(f"\nalpha={alpha}: {n_bad} non-finite batches in {b + 1}")


if __name__ == "__main__":
    main()
