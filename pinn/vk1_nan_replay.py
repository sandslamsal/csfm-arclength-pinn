"""Wall pier: are the non-finite gradients of the cracked stage the atan2
singularity of the deep beam?. From the warm-start network of
the reported wall-pier run, train the cracked stage (alpha = 1, S_max = 2
mm) for N iterations with the losses of compute_losses_vk1_withN, Adam at
the run's learning rate, and count the iterations whose parameter gradient
is not finite (those steps are skipped, so counting continues). Run once
per rotation form.

Run:  CSFM_ROTATION=atan2|direct python3.12 vk1_nan_replay.py [N]
"""
import json
import os
import sys
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(1, str(HERE.parent / "oracle"))
sys.path.append(str(HERE.parents[1] / "P2-CACAIE-Published" / "pinn"))
from compute_losses_vk1_withN import compute_losses_vk1_withN              # noqa: E402
from model import ArclengthPINN                                            # noqa: E402
from pinn_arclength import FIXED_ARC_WEIGHT, RELOBRALO_LOSSES, ReLoBraLo  # noqa: E402
from vk1_background import get_background                                 # noqa: E402
from wallpier_vk1 import WallPierVK1                                       # noqa: E402
from arclength_oracle_vk1 import vk1_default                               # noqa: E402

N = int(sys.argv[1]) if len(sys.argv) > 1 else 300
form = os.environ.get("CSFM_ROTATION", "atan2")
torch.set_num_threads(3)
prob = WallPierVK1(include_N=True)
bg = get_background(vk1_default())
net = ArclengthPINN(96, 6)
START = os.environ.get("VK1_START", "vk1_withN/vk1_pinn.pt")
net.load_state_dict(torch.load(HERE / "runs" / START))
opt = torch.optim.Adam(net.parameters(), lr=3e-5)
w = ReLoBraLo(list(RELOBRALO_LOSSES))
gen = torch.Generator().manual_seed(7)
bad, first = 0, None
for it in range(N):
    opt.zero_grad()
    L = compute_losses_vk1_withN(net, prob, 1.0, gen, bg, S_max_mm=2.0,
                                 lambda_floor_rate=1.45)
    phys = {k: L[k] for k in RELOBRALO_LOSSES}
    if it % 10 == 0:
        w.update(phys)
    tot = w.weighted_sum(phys) + FIXED_ARC_WEIGHT * L["arc"]
    if not torch.isfinite(tot):
        bad += 1; first = first if first is not None else it
        continue
    tot.backward()
    ok = all(torch.isfinite(p.grad).all() for p in net.parameters()
             if p.grad is not None)
    if not ok:
        bad += 1; first = first if first is not None else it
        continue
    torch.nn.utils.clip_grad_norm_(net.parameters(), 0.3)
    opt.step()
out = dict(rotation=form, start=START, iterations=N, nonfinite_iterations=bad,
           first=first)
print(json.dumps(out))
(HERE / "runs" / f"vk1_nan_replay_{form}_{Path(START).stem}.json").write_text(json.dumps(out))
