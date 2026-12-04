"""Summary of the starting-guess comparison (network_predictor.py).

For each benchmark and predictor: states converged, Newton iterations per
converged state, the force residual of the starting point as a multiple of
the reference load (median over the steps where the network supplied the
guess, the same steps for every predictor), the converged range from the
first step, and the peak over converged states.

Run:  python3.12 summarize_predictor.py   -> network_predictor/summary.json
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
DIR = HERE / "network_predictor"
P_REF = dict(deepbeam=800.0e3, corbel=90.0e3, wall=300.0e3)
ORDER = ["previous", "secant", "network", "network_unanchored"]


def main() -> None:
    out = {}
    for bench in ("deepbeam", "corbel", "wall"):
        runs = {p: json.loads((DIR / f"{bench}_{p}.json").read_text())
                for p in ORDER if (DIR / f"{bench}_{p}.json").exists()}
        if "network" not in runs:
            continue
        # steps where the network supplied the starting point (not step 1,
        # where path B starts from the elastic solution)
        net_steps = [k for k, h in enumerate(runs["network"]["steps"])
                     if h["source"] == "network" and k > 0]
        out[bench] = {}
        for p, r in runs.items():
            st = r["steps"]
            ok = np.array([h["converged"] for h in st])
            it = np.array([h["newton_iters"] for h in st])
            r0 = np.array([h["start_resid"] for h in st]) / P_REF[bench]
            lead = int(np.argmin(ok)) if not ok.all() else len(ok)
            out[bench][p] = dict(
                converged=int(ok.sum()), steps=len(st),
                iters_per_converged=float(it[ok].mean()) if ok.any() else None,
                iters_total=int(it.sum()),
                start_resid_median=float(np.median(r0[net_steps])),
                start_resid_range=[float(r0[net_steps].min()), float(r0[net_steps].max())],
                converged_to_mm=float(st[lead - 1]["delta"]) if lead > 0 else 0.0,
                converged_within_net_steps=int(ok[net_steps].sum()),
                n_net_steps=len(net_steps),
                lam_peak=r["lam_peak"], delta_peak=r["delta_peak"],
                fallback_steps=r["fallback_steps"])
    for bench, rows in out.items():
        print(f"\n{bench}")
        print(f"{'predictor':>20} {'conv':>7} {'it/conv':>8} {'r0/Pref med [min,max]':>26} "
              f"{'to mm':>6} {'conv@net':>9} {'peak':>8} {'at':>6} {'fb':>3}")
        for p, v in rows.items():
            print(f"{p:>20} {v['converged']:>3}/{v['steps']:<3} {v['iters_per_converged'] or 0:8.1f} "
                  f"{v['start_resid_median']:8.3f} [{v['start_resid_range'][0]:.3f},{v['start_resid_range'][1]:.3f}]"
                  f" {v['converged_to_mm']:6.2f} {v['converged_within_net_steps']:>4}/{v['n_net_steps']:<4}"
                  f" {v['lam_peak']:8.4f} {v['delta_peak']:6.2f} {v['fallback_steps']:>3}")
    (DIR / "summary.json").write_text(json.dumps(out, indent=1))
    print("\n-> network_predictor/summary.json")


if __name__ == "__main__":
    main()
