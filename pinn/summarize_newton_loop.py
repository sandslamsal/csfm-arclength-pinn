"""Summary of the networks trained with Newton corrections in the loop
(fe_newton_loop.py, fe_newton_loop_wall.py): free-body check of the raw
network output at the positions never corrected, distance to the converged
state, load-deflection curve against the two stepped references (paths A
and B), and the work of the training.

Run:  python3.12 summarize_newton_loop.py   -> runs/newton_loop_summary.json
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
RUNS = {
    "deepbeam": ["fe_newton_loop_s0", "fe_newton_loop_s1", "fe_newton_loop_s2"],
    "corbel": ["fe_newton_loop_corbel", "fe_newton_loop_corbel_s1", "fe_newton_loop_corbel_s2"],
    "wall": ["fe_newton_loop_wall", "fe_newton_loop_wall_s1", "fe_newton_loop_wall_s2"],
}
PRED = HERE.parent / "oracle" / "network_predictor"
EXP = HERE.parent / "experimental" / "vk1_backbone.csv"   # V in kN; lambda = V / 300 kN


def ref_curves(bench):
    out = {}
    for p, name in (("previous", "A"), ("secant", "B")):
        r = json.loads((PRED / f"{bench}_{p}.json").read_text())
        d = np.array([h["delta"] for h in r["steps"]])
        l = np.array([h["lam"] for h in r["steps"]])
        ok = np.array([h["converged"] for h in r["steps"]])
        out[name] = (d[ok], l[ok])
    return out


def main() -> None:
    summ = {}
    for bench, runs in RUNS.items():
        refs = ref_curves(bench)
        for run in runs:
            f = HERE / "runs" / run / "result.json"
            if not f.exists():
                continue
            r = json.loads(f.read_text())
            rows = r["test"]["rows"]
            if bench == "wall":
                sup = [abs(x["base_shear_over_V"] - 1) for x in rows]
                cut = [x["worst_cut_over_V"] for x in rows]
                fre = [max(abs(x["free_resultant_x_over_V"]), abs(x["free_resultant_y_over_V"]))
                       for x in rows]
                lam_net = [x["lam"] for x in rows]
            else:
                sup = [abs(x["support_over_P"] - 1) for x in rows]
                cut = [x["worst_cut_over_P"] for x in rows]
                fre = [abs(x["free_resultant_y_over_P"]) for x in rows]
                lam_net = [x["lam_net"] for x in rows]
            conv = [k for k, x in enumerate(rows) if x["newton_converged"]]
            ferr = [rows[k]["field_err"] for k in conv]
            lerr = [abs(lam_net[k] / rows[k]["lam_newton"] - 1) for k in conv]
            c = r["curve"]; d = np.array(c["delta"]); lam = np.array(c["lam"])
            k = int(np.argmax(lam))
            cmp = {}
            for name, (rd, rl) in refs.items():
                w = rd <= d.max() + 1e-9            # inside the network's window
                rd, rl = rd[w], rl[w]
                net = np.interp(rd, d, lam)
                cmp[name] = dict(peak_ref=float(rl.max()),
                                 peak_diff_pct=float((lam.max() / rl.max() - 1) * 100),
                                 rmse=float(np.sqrt(((net - rl) ** 2).mean())))
            log = r["log"]
            meas = None
            if bench == "wall":
                m = np.loadtxt(EXP, delimiter=",", skiprows=1)
                m = m[m[:, 0] <= d.max() + 1e-9]
                net_V = np.interp(m[:, 0], d, lam) * 300.0
                meas = dict(delta=m[:, 0].tolist(), V_meas=m[:, 1].tolist(), V_net=net_V.tolist(),
                            diff_pct=((net_V / m[:, 1] - 1) * 100).tolist(),
                            peak_V=float(lam.max() * 300.0),
                            peak_vs_meas_pct=float((lam.max() * 300.0 / m[:, 1].max() - 1) * 100))
            summ[run] = dict(
                bench=bench, n_test=len(rows), n_test_converged=len(conv),
                test_delta_range=[min(x["delta"] for x in rows), max(x["delta"] for x in rows)],
                support_err_max=max(sup), support_err_median=float(np.median(sup)),
                worst_cut_max=max(cut), worst_cut_median=float(np.median(cut)),
                worst_cut_at=rows[int(np.argmax(cut))]["delta"],
                free_resultant_max=max(fre),
                field_err_max=max(ferr) if ferr else None,
                lam_err_max=max(lerr) if lerr else None,
                newton_iters_from_net_max=max(x["newton_iters"] for x in rows),
                peak=float(lam[k]), delta_peak=float(d[k]), vs=cmp,
                newton_iters_training=int(sum(x["newton_iters"] for x in log)),
                targets=log[-1]["n_targets"], fallback=int(sum(x["n_fallback"] for x in log)),
                wall_min=r["wall_s"] / 60, vs_measured=meas,
                segments=log[-1].get("n_segments", 1))
            v = summ[run]
            print(f"{run:28s} supp {v['support_err_max']*100:5.2f}% (med {v['support_err_median']*100:.2f}) "
                  f"cut max {v['worst_cut_max']*100:5.2f}% at {v['worst_cut_at']:.2f} (med {v['worst_cut_median']*100:.2f}) "
                  f"field {v['field_err_max']*100:.2f}% lam {v['lam_err_max']*100:.2f}% "
                  f"its<= {v['newton_iters_from_net_max']} | peak {v['peak']:.4f} @ {v['delta_peak']:.2f} "
                  f"A {cmp['A']['peak_diff_pct']:+.2f}% B {cmp['B']['peak_diff_pct']:+.2f}% "
                  f"rmse A {cmp['A']['rmse']:.4f} B {cmp['B']['rmse']:.4f} | {v['newton_iters_training']} its, "
                  f"{v['targets']} targets, fb {v['fallback']}, {v['wall_min']:.0f} min")
    for run, v in summ.items():
        if v["vs_measured"]:
            mm = v["vs_measured"]
            print(f"{run:28s} vs measured VK1: " + " ".join(
                f"{d_:.1f}:{x:+.1f}%" for d_, x in zip(mm["delta"], mm["diff_pct"]))
                  + f" | peak {mm['peak_V']:.1f} kN ({mm['peak_vs_meas_pct']:+.1f}%)")
    (HERE / "runs" / "newton_loop_summary.json").write_text(json.dumps(summ, indent=1))
    print("-> runs/newton_loop_summary.json")


if __name__ == "__main__":
    main()
