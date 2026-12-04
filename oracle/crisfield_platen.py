"""Crisfield arc-length follower with a RIGID loaded platen.

The follower of arclength_oracle_crisfield.py applies equal nodal forces on
the patch nodes (a flexible patch), whereas the displacement-controlled
reference prescribes one common vertical displacement to every patch node
(a rigid platen). To check the reference with a solver that shares none of
its control scheme but solves the same problem, the patch vertical DOFs are
tied to one master DOF, u = T u_r, and the cylindrical arc-length
predictor-corrector of the original is run on the reduced system
K_r = T' K T, F_r = T' F, with the total reference load P_ref on the master.

Run:  python3.12 crisfield_platen.py corbel|deepbeam [arc] [n_steps]
"""
from __future__ import annotations

import json
import sys
import time

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.linalg import spsolve

sys.path.insert(0, ".")
from arclength_oracle import build_mesh                                    # noqa: E402
from arclength_oracle_crisfield import assemble_tangent                    # noqa: E402


def reduction(mesh):
    patch_y = np.array([2 * n + 1 for n in mesh.load_dofs])
    keep = [d for d in range(mesh.ndof)
            if not mesh.fixed[d] and d not in set(patch_y)]
    nred = len(keep) + 1
    rows = list(keep) + list(patch_y)
    cols = list(range(len(keep))) + [nred - 1] * len(patch_y)
    T = csr_matrix((np.ones(len(rows)), (rows, cols)),
                   shape=(mesh.ndof, nred))
    return T, nred - 1


def solve(prob, arc=1.0, n_steps=120, tol=5e-4, max_it=40, max_cuts=6):
    mesh = build_mesh(prob)
    T, m = reduction(mesh)
    Pref = abs(prob.P_ref)
    Fr_ref = np.zeros(T.shape[1]); Fr_ref[m] = -Pref
    ur = np.zeros(T.shape[1]); lam = 0.0
    hist, du_prev, step, arc_s = [], None, 0, arc
    while step < n_steps:
        u0, l0 = ur.copy(), lam
        K, _ = assemble_tangent(T @ ur, prob, mesh)
        Kr = (T.T @ K @ T).tocsc()
        dut = spsolve(Kr, Fr_ref)
        nt = float(np.linalg.norm(dut))
        sign = 1.0 if du_prev is None or du_prev @ dut >= 0 else -1.0
        dl = sign * arc_s / nt
        ur = u0 + dl * dut; lam = l0 + dl
        dpred = dl * dut
        conv = False
        for it in range(1, max_it + 1):
            K, Fi = assemble_tangent(T @ ur, prob, mesh)
            Kr = (T.T @ K @ T).tocsc()
            res = lam * Fr_ref - T.T @ Fi
            rn = float(np.linalg.norm(res))
            if rn < tol * Pref:
                conv = True
                break
            dub = spsolve(Kr, res)
            dur = spsolve(Kr, Fr_ref)
            p = (ur - u0) + dub
            a = dur @ dur; b = 2 * p @ dur; c = p @ p - arc_s ** 2
            disc = b * b - 4 * a * c
            if disc < 0:
                dlc = -b / (2 * a)
            else:
                r1 = (-b + np.sqrt(disc)) / (2 * a)
                r2 = (-b - np.sqrt(disc)) / (2 * a)
                dlc = r1 if (p + r1 * dur) @ dpred >= (p + r2 * dur) @ dpred \
                    else r2
            ur = ur + dub + dlc * dur; lam = lam + dlc
        if not conv and arc_s > arc / 2 ** max_cuts:
            ur, lam, arc_s = u0, l0, arc_s * 0.5
            continue
        du_prev = ur - u0
        hist.append(dict(delta=float(-ur[m]), lam=float(lam),
                         converged=bool(conv), resid=rn, iters=it))
        if step % 10 == 0:
            print(f"step {step} delta {-ur[m]:.3f} lam {lam:.4f} "
                  f"conv {conv} r/P {rn / Pref:.1e} arc {arc_s:.3f}",
                  flush=True)
        step += 1
        if conv:
            arc_s = min(arc, arc_s * 1.5)
    return hist


if __name__ == "__main__":
    case = sys.argv[1]
    arc = float(sys.argv[2]) if len(sys.argv) > 2 else 1.0
    n = int(sys.argv[3]) if len(sys.argv) > 3 else 120
    if case == "corbel":
        from corbel import corbel
        prob = corbel()
    else:
        from oracle_rho_sweep import RHO_NOM, deepbeam_rho
        prob = deepbeam_rho(RHO_NOM)
    t0 = time.time()
    h = solve(prob, arc, n)
    lam = np.array([p["lam"] for p in h]); ok = np.array([p["converged"]
                                                         for p in h])
    i = int(np.argmax(np.where(ok, lam, -np.inf)))
    out = dict(case=case, arc=arc, points=h, lam_peak=float(lam[i]),
               delta_peak=h[i]["delta"], n_converged=int(ok.sum()),
               wall_s=time.time() - t0)
    json.dump(out, open(f"crisfield_platen_{case}.json", "w"), indent=1)
    print(f"{case} crisfield (rigid platen): {ok.sum()}/{len(ok)} converged,"
          f" peak {lam[i]:.4f} at {h[i]['delta']:.2f} mm, "
          f"{out['wall_s']:.0f} s")
