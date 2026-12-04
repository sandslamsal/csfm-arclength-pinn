"""The global L2 arc-length pilot, rerun with the
rotation formed directly.

The first pilot (pilot_global_arc.py, atan2 rotation) failed on
non-finite gradients at every cracked stage, the same signature as the
atan2 failures of the canonical schedule. This rerun uses the identical
pilot loss and schedule with CSFM_ROTATION=direct, so the only change is
the rotation, and tells whether the patch restriction of the arc-length
constraint is itself needed for cracked-regime training.

Run:  CSFM_ROTATION=direct python3.12 global_arc_direct.py
      -> runs/rev1_global_arc_direct/
"""
from __future__ import annotations

import json
import os
import time
from pathlib import Path

assert os.environ.get("CSFM_ROTATION") == "direct", "set CSFM_ROTATION=direct"
import pilot_global_arc as P                                               # noqa: E402

t0 = time.time()
out_dir = P.HERE / "runs" / "rev1_global_arc_direct"
out_dir.mkdir(parents=True, exist_ok=True)
print(f"[global-arc, direct rotation] -> {out_dir}", flush=True)
info = P.base.train(P.prob, out_dir, do_pretrain=True)
json.dump({"geometry_factor": P.compute_losses_global._gf,
           "rotation": "direct",
           "info": {k: v for k, v in (info or {}).items()
                    if isinstance(v, (int, float, str, list))}},
          open(out_dir / "pilot_summary.json", "w"), indent=1)
print(f"[global-arc, direct rotation] wall {time.time()-t0:.0f}s", flush=True)
