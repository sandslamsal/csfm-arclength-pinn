"""Replay a cracked stage from the stage-2 weights and name the first
non-finite gradient.

Same loop as pinn_arclength.train for one stage (Adam at the stage's
learning rate, ReLoBraLo on the four physics terms, fixed arc and sign
weights, clip at norm 1), except that the parameter gradient is checked
for finite values after every backward pass. At the first non-finite
gradient the batch is re-run under detect_anomaly to name the backward
function, and the strain state of the interior points is summarized.

Run:  python3.12 nan_replay.py [alpha] [S_max_mm] [max_iter] [seed]
Writes runs/nan_replay_a<alpha>_s<seed>.json
"""
from __future__ import annotations
import json, sys, time, warnings
from pathlib import Path
import torch
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.append(str(HERE.parents[1] / "P2-CACAIE-Published" / "pinn"))
from model import ArclengthPINN                                            # noqa: E402
import pinn_arclength as PA                                                # noqa: E402
from problem import DeepBeam                                               # noqa: E402

def finite(net):
    return all(torch.isfinite(p.grad).all() for p in net.parameters()
               if p.grad is not None)

def main():
    alpha = float(sys.argv[1]) if len(sys.argv) > 1 else 0.10
    S_max = float(sys.argv[2]) if len(sys.argv) > 2 else 2.0
    max_it = int(sys.argv[3]) if len(sys.argv) > 3 else 1500
    seed = int(sys.argv[4]) if len(sys.argv) > 4 else PA.SEED
    prob = DeepBeam()
    net = ArclengthPINN(width=96, depth=6)
    net.load_state_dict(torch.load(HERE / "runs" / "arclength_pinn_stage2_a000_S020.pt"))
    gen = torch.Generator().manual_seed(seed)
    opt = torch.optim.Adam(net.parameters(), lr=PA.LR_BY_ALPHA.get(alpha, 5e-4))
    names = list(PA.RELOBRALO_LOSSES)
    w = PA.ReLoBraLo(names)
    t0 = time.time()
    ev = None
    for it in range(max_it):
        state = gen.get_state()
        opt.zero_grad()
        L = PA.compute_losses(net, prob, alpha, gen, S_max_mm=S_max,
                              arc_direction=(0.0, -1.0))
        phys = {n: L[n] for n in names}
        if it % PA.RELOBRALO_EVERY == 0:
            w.update(phys)
        tot = w.weighted_sum(phys) + PA.FIXED_ARC_WEIGHT * L["arc"] + PA.SIGN_WEIGHT * L["sign"]
        tot.backward()
        if not finite(net):
            terms = []
            for n in L:
                gen.set_state(state); net.zero_grad()
                Ls = PA.compute_losses(net, prob, alpha, gen, S_max_mm=S_max, arc_direction=(0.0, -1.0))
                Ls[n].backward()
                if not finite(net):
                    terms.append(n)
            gen.set_state(state); net.zero_grad(); op = None
            tb = ""
            with warnings.catch_warnings(record=True) as wlist:
                warnings.simplefilter("always")
                try:
                    with torch.autograd.detect_anomaly(check_nan=True):
                        Ls = PA.compute_losses(net, prob, alpha, gen, S_max_mm=S_max, arc_direction=(0.0, -1.0))
                        sum(Ls.values()).backward()
                except RuntimeError as e:
                    op = str(e).split("\n")[0][:240]
                for wm in wlist:
                    m = str(wm.message)
                    if "forward call" in m:
                        tb = "\n".join(l for l in m.splitlines() if "File" in l or l.strip().startswith(("sc","e","th","rad","c,","sgx","sgy","sgxy","return","kc2","ssx","ssy","sigma","r","s =","x","y")))[-3000:]
            gen.set_state(state); net.zero_grad()
            Ls = PA.compute_losses(net, prob, alpha, gen, S_max_mm=S_max, arc_direction=(0.0, -1.0))
            Ls["eq"].backward()
            n_nan = sum(int(torch.isnan(p.grad).sum()) for p in net.parameters() if p.grad is not None)
            n_inf = sum(int(torch.isinf(p.grad).sum()) for p in net.parameters() if p.grad is not None)
            ev = dict(iter=it, loss_finite=bool(torch.isfinite(tot)), terms=terms, op=op, n_nan=n_nan, n_inf=n_inf, forward_trace=tb,
                      wall_s=time.time() - t0)
            print(json.dumps(ev, indent=1))
            break
        torch.nn.utils.clip_grad_norm_(net.parameters(), max_norm=PA.GRAD_CLIP_NORM)
        opt.step()
        if it % 100 == 0:
            print(f"it {it} total {float(tot):.3e} eq {float(L['eq']):.2e} free {float(L['free']):.2e} arc {float(L['arc']):.2e}  {time.time()-t0:.0f}s", flush=True)
    out = dict(alpha=alpha, S_max=S_max, seed=seed, iters_run=it + 1, event=ev)
    rot = __import__("os").environ.get("CSFM_ROTATION", "atan2")
    (HERE / "runs" / f"nan_replay_a{alpha:.2f}_s{seed}_{rot}.json").write_text(json.dumps(out, indent=2))
    print("no non-finite gradient" if ev is None else "event recorded")

if __name__ == "__main__":
    main()
