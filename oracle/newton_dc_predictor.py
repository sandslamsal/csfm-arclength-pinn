"""Displacement-controlled Newton with a predictor.

`arclength_oracle_crisfield.newton_displacement_control` starts every step
from the previous converged state with only the load-patch DOFs moved
(zero-order predictor), and its first step starts from u = 0. At zero strain
the hard cracked-membrane law gives the concrete no stiffness (neither
principal strain is negative), so the first tangent is the smeared steel
alone and on the 80 x 40 mesh the iteration never recovers (residual
0.28 P_ref at every state of the first mesh study).

This variant changes only the starting point of each step:
  first step   u = delta_1 * u_el, the linear-elastic plane-stress solution
               (E = E_c0, nu = 0.2, smeared steel) for a unit platen travel;
  later steps  secant predictor, u = u_k + (u_k - u_{k-1}) * dd_{k+1}/dd_k
               on the free DOFs.
The corrector (LM-damped consistent-tangent Newton), the convergence test
(||F_int,free|| < tol) and the load-factor readout are those of the original.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
from scipy.sparse import coo_matrix, diags
from scipy.sparse.linalg import spsolve

sys.path.insert(0, str(Path(__file__).resolve().parent))
from arclength_oracle_crisfield import (DCPoint, assemble_internal,      # noqa: E402
                                        assemble_tangent)


def elastic_unit_travel(prob, mesh, nu: float = 0.2) -> np.ndarray:
    mat = prob.mat
    E = mat.Ec0
    D0 = E / (1 - nu ** 2) * np.array([[1, nu, 0], [nu, 1, 0],
                                       [0, 0, (1 - nu) / 2]])
    rows, cols, vals = [], [], []
    t = prob.thickness
    for e, (nodes, rx, ry) in enumerate(mesh.tris):
        D = D0.copy()
        D[0, 0] += rx * mat.Es
        D[1, 1] += ry * mat.Es
        B = mesh.B[e]
        ke = B.T @ D @ B * mesh.area[e] * t
        d = np.array([2 * nodes[0], 2 * nodes[0] + 1, 2 * nodes[1],
                      2 * nodes[1] + 1, 2 * nodes[2], 2 * nodes[2] + 1])
        rows += list(np.repeat(d, 6)); cols += list(np.tile(d, 6))
        vals += list(ke.ravel())
    K = coo_matrix((vals, (rows, cols)), shape=(mesh.ndof, mesh.ndof)).tocsr()
    patch_y = [2 * n + 1 for n in mesh.load_dofs]
    pres = mesh.fixed.copy(); pres[patch_y] = True
    free = ~pres
    u = np.zeros(mesh.ndof)
    u[patch_y] = -1.0
    u[free] = spsolve(K[free][:, free], -(K[:, patch_y] @ u[patch_y])[free])
    return u


def newton_dc_predictor(prob, mesh, delta_max: float = 7.0,
                        n_steps: int = 28, newton_tol_rel: float = 5e-4,
                        newton_max_iter: int = 400, lm_tries: int = 25,
                        verbose: bool = True) -> list[DCPoint]:
    Pref = abs(prob.P_ref)
    patch_y = [2 * n + 1 for n in mesh.load_dofs]
    prescribed = mesh.fixed.copy()
    prescribed[patch_y] = True
    free = ~prescribed
    tol = newton_tol_rel * Pref
    u_el = elastic_unit_travel(prob, mesh)

    history: list[DCPoint] = []
    schedule = np.linspace(0.0, delta_max, n_steps + 1)[1:]
    u_prev = None
    u = np.zeros(mesh.ndof)
    d_prev = 0.0
    for k, delta in enumerate(schedule):
        if k == 0:
            u = delta * u_el
        elif u_prev is not None:
            ratio = (delta - d_prev) / max(d_prev - history[-2].delta
                                           if len(history) > 1 else d_prev,
                                           1e-12)
            u_new = u.copy()
            u_new[free] = u[free] + (u[free] - u_prev[free]) * ratio
            u_prev, u = u.copy(), u_new
        u[mesh.fixed] = 0.0
        u[patch_y] = -float(delta)
        mu = 1e-3
        rn = float(np.linalg.norm(assemble_internal(u, prob, mesh)[free]))
        converged = False
        nit = 0
        for it in range(newton_max_iter):
            nit = it + 1
            if rn < tol:
                converged = True
                break
            K_T, F_int = assemble_tangent(u, prob, mesh)
            rn = float(np.linalg.norm(F_int[free]))
            if rn < tol:
                converged = True
                break
            Kff = K_T[free][:, free]
            dscale = float(np.abs(Kff.diagonal()).mean()) or 1.0
            accepted = False
            for _ in range(lm_tries):
                A = Kff + diags(mu * dscale * np.ones(Kff.shape[0]))
                du = spsolve(A, -F_int[free])
                u_try = u.copy()
                u_try[free] = u[free] + du
                rn_try = float(np.linalg.norm(
                    assemble_internal(u_try, prob, mesh)[free]))
                if np.isfinite(rn_try) and rn_try < rn:
                    accepted = True
                    mu = max(mu * 0.5, 1e-8)
                    break
                mu *= 3.0
            if not accepted:
                break
            u = u_try
            rn = rn_try
        lam = -float(np.sum(assemble_internal(u, prob, mesh)[patch_y])) / Pref
        history.append(DCPoint(delta=float(delta), lam=lam, newton_iters=nit,
                               converged=converged, resid=rn, u=u.copy()))
        if u_prev is None:
            u_prev = np.zeros(mesh.ndof)
        d_prev = float(delta)
        if verbose:
            flag = "" if converged else "  [no conv]"
            print(f"  step {k + 1:>2}/{n_steps}  delta={delta:6.3f} mm  "
                  f"lam={lam:+.4f}  newton={nit}  r={rn:.1e}{flag}",
                  flush=True)
    return history


def main() -> None:
    """python3.12 newton_dc_predictor.py <nx> <ny> [loss]
    -> mesh_pred_<nx>x<ny>_L<loss>.json (tolerance scaled by sqrt(DOF) and
    tie area held constant, exactly as mesh_objectivity_newton.py)."""
    import dataclasses
    import json
    import time
    from arclength_oracle import build_mesh
    from mesh_objectivity_newton import NDOF_REF, tie_area_correction
    from oracle_rho_sweep import RHO_NOM, deepbeam_rho
    nx, ny = int(sys.argv[1]), int(sys.argv[2])
    loss = float(sys.argv[3]) if len(sys.argv) > 3 else 0.0
    tol = 5e-4 * np.sqrt((nx + 1) * (ny + 1) * 2 / NDOF_REF)
    corr = tie_area_correction(deepbeam_rho(RHO_NOM * (1 - loss)), ny)
    prob = dataclasses.replace(deepbeam_rho(RHO_NOM * (1 - loss) * corr),
                               nx=nx, ny=ny)
    mesh = build_mesh(prob)
    t0 = time.time()
    pts = newton_dc_predictor(prob, mesh, delta_max=7.0, n_steps=28,
                              newton_tol_rel=tol)
    out = dict(mesh=[nx, ny], h_mm=prob.L / nx, loss=loss, tol_rel=tol,
               delta=[p.delta for p in pts], lam=[p.lam for p in pts],
               resid=[p.resid for p in pts],
               converged=[bool(p.converged) for p in pts],
               newton_iters=[p.newton_iters for p in pts],
               wall_s=time.time() - t0)
    ok = np.array(out["converged"]); lam = np.array(out["lam"])
    i = int(np.argmax(np.where(ok, lam, -np.inf)))
    out.update(lam_peak=float(lam[i]), d_peak=out["delta"][i],
               n_converged=int(ok.sum()))
    fn = f"mesh_pred_{nx}x{ny}_L{loss:.2f}.json"
    json.dump(out, open(fn, "w"))
    # converged nodal fields of every state, for field comparisons
    np.savez_compressed(fn.replace(".json", "_u.npz"),
                        xy=mesh.xy, delta=np.array(out["delta"]),
                        lam=lam, converged=ok,
                        u=np.stack([p.u for p in pts]))
    print(f"\n{nx}x{ny} loss {loss:.2f}: {ok.sum()}/{len(ok)} converged, "
          f"peak {lam[i]:.4f} at {out['delta'][i]} mm, "
          f"{out['wall_s']:.0f} s -> {fn}")


if __name__ == "__main__":
    main()
