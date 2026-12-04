"""Can each state of the path be reached directly, without stepping in the
deflection? The continuation of the constitutive law of the nodal inverse of
the mesh-based study (Lamsal 2027): at a fixed patch deflection, start from
u = 0, solve with the linear-elastic law, then move the law step by step to
the cracked one, sigma_a = (1 - a) sigma_el + a sigma_CSFM, each step started
from the last, with the reference corrector (LM-damped Newton, exact tangent,
force-residual criterion 5e-4 P_ref). The result at a = 1 is compared with the
two stepped references (paths A and B) at the same deflection.

Run:  ADAPTIVE=1 python3.12 law_continuation_check.py [bench] [deltas...]
      -> law_continuation/<bench>_adaptive.json  (adaptive step of the law:
         halved on a failure from the last converged state, grown by 1.5 on
         a success; without ADAPTIVE, the fixed steps of ALPHAS)
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
from scipy.sparse import coo_matrix, diags
from scipy.sparse.linalg import spsolve

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import network_predictor as npd                                            # noqa: E402
from arclength_oracle_crisfield import assemble_internal, assemble_tangent # noqa: E402

ALPHAS = tuple(float(a) for a in __import__("os").environ.get("ALPHAS", "0,0.3,0.6,0.8,0.9,0.95,1").split(","))
NEWTON_MAX, LM_TRIES = 400, 25


def elastic_K(prob, mesh, nu=0.2):
    mat = prob.mat
    D0 = mat.Ec0 / (1 - nu ** 2) * np.array([[1, nu, 0], [nu, 1, 0], [0, 0, (1 - nu) / 2]])
    rows, cols, vals = [], [], []
    for e, (nodes, rx, ry) in enumerate(mesh.tris):
        D = D0.copy(); D[0, 0] += rx * mat.Es; D[1, 1] += ry * mat.Es
        B = mesh.B[e]
        ke = B.T @ D @ B * mesh.area[e] * prob.thickness
        d = np.ravel([[2 * n, 2 * n + 1] for n in nodes])
        rows += list(np.repeat(d, 6)); cols += list(np.tile(d, 6)); vals += list(ke.ravel())
    return coo_matrix((vals, (rows, cols)), shape=(mesh.ndof, mesh.ndof)).tocsr()


def lm(u, a, prob, mesh, Kel, free, tol, nmax=NEWTON_MAX):
    """Reference corrector at the blended law a."""
    def resid(v):
        return (1 - a) * (Kel @ v) + (a * assemble_internal(v, prob, mesh) if a > 0 else 0.0)

    def tangent(v):
        if a == 0:
            return Kel, Kel @ v
        K, F = assemble_tangent(v, prob, mesh)
        return (1 - a) * Kel + a * K, (1 - a) * (Kel @ v) + a * F
    mu = 1e-3
    rn = float(np.linalg.norm(resid(u)[free])); nit = 0
    for it in range(nmax):
        if rn < tol:
            break
        nit = it + 1
        K, F = tangent(u)
        Kff = K[free][:, free]
        dscale = float(np.abs(Kff.diagonal()).mean()) or 1.0
        acc = False
        for _ in range(LM_TRIES):
            du = spsolve(Kff + diags(mu * dscale * np.ones(Kff.shape[0])), -F[free])
            ut = u.copy(); ut[free] += du
            rt = float(np.linalg.norm(resid(ut)[free]))
            if np.isfinite(rt) and rt < rn:
                acc = True; mu = max(mu * 0.5, 1e-8); break
            mu *= 3.0
        if not acc:
            break
        u, rn = ut, rt
    return u, rn < tol, nit, rn


def solve_adaptive(prob, mesh, delta, Kel, ctrl, free, tol, readout,
                   d0=0.3, dmin=1e-4, nmax_step=150):
    """Law continuation with an adaptive step: halve the step of the law on
    a failure (from the last converged state), grow it by 1.5 on a success."""
    u = np.zeros(mesh.ndof); u[ctrl] = -float(delta)
    u, ok, nit, rn = lm(u, 0.0, prob, mesh, Kel, free, tol)
    a, da, hist = 0.0, d0, [dict(alpha=0.0, iters=nit, converged=bool(ok))]
    while a < 1.0:
        an = min(1.0, a + da)
        un, ok, nit, rn = lm(u.copy(), an, prob, mesh, Kel, free, tol, nmax_step)
        hist.append(dict(alpha=an, iters=nit, converged=bool(ok), resid=rn / tol))
        if ok:
            u, a, da = un, an, min(0.3, da * 1.5)
        else:
            da *= 0.5
            if da < dmin:
                break
    return u, readout(u), hist, a


def solve_at(prob, mesh, delta, Kel, ctrl, free, tol, readout):
    if __import__("os").environ.get("ADAPTIVE"):
        u, lam, hist, a = solve_adaptive(prob, mesh, delta, Kel, ctrl, free, tol, readout)
        hist[-1]["resid"] = hist[-1].get("resid", 0.0)
        if a < 1.0:
            hist[-1]["converged"] = False
        return u, lam, hist
    u = np.zeros(mesh.ndof); u[ctrl] = -float(delta)
    hist = []
    for a in ALPHAS:
        def resid(v):
            return (1 - a) * (Kel @ v) + (a * assemble_internal(v, prob, mesh) if a > 0 else 0.0)

        def tangent(v):
            if a == 0:
                return Kel, Kel @ v
            K, F = assemble_tangent(v, prob, mesh)
            return (1 - a) * Kel + a * K, (1 - a) * (Kel @ v) + a * F
        mu = 1e-3
        rn = float(np.linalg.norm(resid(u)[free])); nit = 0; ok = rn < tol
        for it in range(NEWTON_MAX):
            if rn < tol:
                ok = True; break
            nit = it + 1
            K, F = tangent(u)
            Kff = K[free][:, free]
            dscale = float(np.abs(Kff.diagonal()).mean()) or 1.0
            acc = False
            for _ in range(LM_TRIES):
                du = spsolve(Kff + diags(mu * dscale * np.ones(Kff.shape[0])), -F[free])
                ut = u.copy(); ut[free] += du
                rt = float(np.linalg.norm(resid(ut)[free]))
                if np.isfinite(rt) and rt < rn:
                    acc = True; mu = max(mu * 0.5, 1e-8); break
                mu *= 3.0
            if not acc:
                break
            u, rn = ut, rt
        ok = rn < tol
        hist.append(dict(alpha=a, iters=nit, resid=rn / tol, converged=bool(ok)))
    return u, readout(u), hist


def main() -> None:
    bench = sys.argv[1] if len(sys.argv) > 1 else "deepbeam"
    deltas = [float(x) for x in sys.argv[2:]] or [1.0, 2.5, 4.0, 5.5, 7.0]
    prob, mesh, dmax, n = npd.setup(bench)
    correct, readout, free, ctrl, sign = npd.make_corrector(bench, prob, mesh)
    tol = npd.TOL_REL * abs(prob.P_ref)
    Kel = elastic_K(prob, mesh)
    refs = {p: json.loads((HERE / "network_predictor" / f"{bench}_{p}.json").read_text())
            for p in ("previous", "secant")}
    out = []
    for d in deltas:
        t0 = time.time()
        u, lam, hist = solve_at(prob, mesh, d, Kel, ctrl, free, tol, readout)
        ref = {}
        for p, r in refs.items():
            st = [h for h in r["steps"] if abs(h["delta"] - d) < 1e-9]
            ref[p] = (st[0]["lam"], st[0]["converged"]) if st else None
        out.append(dict(delta=d, lam=lam, converged=hist[-1]["converged"],
                        iters=[h["iters"] for h in hist], resid_over_tol=hist[-1]["resid"],
                        path_A=ref["previous"], path_B=ref["secant"], wall_s=time.time() - t0))
        print(f"delta {d:5.2f}: lam {lam:.4f} ok={hist[-1]['converged']} "
              f"its {[h['iters'] for h in hist]} r/tol {hist[-1]['resid']:.2f} | "
              f"path A {ref['previous']} path B {ref['secant']}  {time.time()-t0:.0f} s", flush=True)
    (HERE / "law_continuation").mkdir(exist_ok=True)
    tag = "adaptive" if __import__("os").environ.get("ADAPTIVE") else "fixed"
    (HERE / "law_continuation" / f"{bench}_{tag}.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
