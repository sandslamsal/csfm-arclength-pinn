"""Anchored corbel fine-tune repeated at another seed.
Same configuration and warm start as corbel_newton_cfg; only the seed of
the collocation sampling and initialization of the optimizer state differs.
This measures the spread of the FINE-TUNE step only (same warm start)."""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.append(str(HERE.parents[1] / "P2-CACAIE-Published" / "pinn"))
import torch                                                               # noqa: E402
import pinn_anchor_finetune as F                                           # noqa: E402

k = int(sys.argv[1])
torch.set_num_threads(2)
F.SEED = F.SEED + 1000 * k
cfg, kind = F.corbel_newton_cfg()
cfg.out_dir = HERE / "runs" / f"corbel_anchor_newton_seed{k}"
F.finetune(cfg, kind)
