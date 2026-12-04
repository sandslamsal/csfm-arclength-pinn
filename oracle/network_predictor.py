"""The trained network as the starting guess of the residual-converged solver.

Every reference of the study is traced by displacement control with a damped
Newton corrector converged on the force residual (5e-4 P_ref). The corrector
is kept exactly as it is; only the starting point of each step changes:

  previous  the previous converged state with only the prescribed DOFs moved
            (path A; the wall pier starts its first step from an elastic
            solve, as its reference does)
  secant    path B: the linear-elastic solution for the first step, then a
            secant extrapolation of the last two states
  network   the trained network's displacement field at the same prescribed
            deflection, read at the mesh nodes (for the wall pier, the
            elastic dead-load background plus the network's increment);
            where the deflection lies beyond the network's trained window
            the step falls back to the secant predictor, and is flagged

Each final state satisfies the residual criterion or is reported as
unconverged, whatever its starting point, so the comparison asks only
whether the network makes the solver faster or more robust.

Run:  python3.12 network_predictor.py <bench> <predictor>
      bench in {deepbeam, corbel, wall}; predictor in {previous, secant,
      network, network_unanchored (deep beam)}
      -> network_predictor/<bench>_<predictor>.json
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from scipy.sparse import coo_matrix, diags
from scipy.sparse.linalg import spsolve

torch.set_num_threads(1)
HERE = Path(__file__).resolve().parent
PINN = HERE.parent / "pinn"
sys.path.insert(0, str(HERE))
sys.path.insert(1, str(PINN))
from arclength_oracle import build_mesh                                    # noqa: E402
from arclength_oracle_crisfield import assemble_internal, assemble_tangent # noqa: E402
from newton_dc_predictor import elastic_unit_travel                        # noqa: E402

U0 = 1.0e-3
NEWTON_MAX, LM_TRIES, TOL_REL = 400, 25, 5e-4
OUT = HERE / "network_predictor"
CKPT = {
    ("deepbeam", "network"): PINN / "runs" / "seed_sweep_newton" / "pinn_seed1.pt",
    ("deepbeam", "network_unanchored"): PINN / "runs" / "arclength_pinn_latest.pt",
    ("corbel", "network"): PINN / "runs" / "corbel_anchor_newton" / "pinn.pt",
    ("wall", "network"): PINN / "runs" / "vk1_newton_t350" / "vk1_pinn.pt",
}


# networks
def load_net(ck: Path):
    from model import ArclengthPINN
    net = ArclengthPINN(width=96, depth=6)
    sd = torch.load(ck, map_location="cpu")
    net.load_state_dict(sd.get("model", sd) if isinstance(sd, dict) and "model" in sd else sd)
    net.eval()
    return net


def net_disp(net, L, H, x, y, s):
    with torch.no_grad():
        X = torch.tensor(np.c_[x / L, y / H], dtype=torch.float32)
        S = torch.tensor(np.asarray(s, dtype=float).reshape(-1, 1), dtype=torch.float32)
        out, _ = net(X, S)
    return out[:, 0].numpy() * U0 * L, out[:, 1].numpy() * U0 * H


class NetworkGuess:
    """Nodal displacement of the trained network at a prescribed deflection."""

    def __init__(self, bench: str, ck: Path, node_xy: np.ndarray):
        self.bench, self.xy = bench, node_xy
        self.net = load_net(ck)
        self.bg = None
        if bench == "deepbeam":
            self.L, self.H = 2000.0, 1000.0
            self.ctrl = (1000.0, 1000.0)          # loaded-patch centre
        elif bench == "corbel":
            self.L, self.H = 500.0, 400.0
            self.ctrl = (450.0, 400.0)
        else:
            from vk1_background import bg_disp_at, get_background
            from arclength_oracle_vk1 import vk1_default
            from wallpier_vk1 import WallPierVK1
            pw = WallPierVK1(include_N=True)
            self.L, self.H = pw.L, pw.H
            self.ctrl = (0.0, pw.h_eff)
            self.bg = get_background(vk1_default())
            self.bg_disp_at = bg_disp_at
        s = np.linspace(0.0, 1.0, 4001)
        cx = np.full_like(s, self.ctrl[0]); cy = np.full_like(s, self.ctrl[1])
        ux, uy = net_disp(self.net, self.L, self.H, cx, cy, s)
        if bench == "wall":
            bx, _ = self._bg(cx[:1], cy[:1])
            self.d_of_s = ux + float(bx[0])
        else:
            self.d_of_s = -uy
        self.s = s
        if bench == "wall":
            bx, by = self._bg(node_xy[:, 0], node_xy[:, 1])
            self.bg_nodes = np.c_[bx, by]

    def _bg(self, x, y):
        tx = torch.tensor(np.asarray(x, float).reshape(-1, 1), dtype=torch.float32)
        ty = torch.tensor(np.asarray(y, float).reshape(-1, 1), dtype=torch.float32)
        bx, by = self.bg_disp_at(self.bg, tx, ty)
        return bx.numpy()[:, 0], by.numpy()[:, 0]

    def __call__(self, delta: float):
        """Displacement vector (ndof,) at deflection delta, or None beyond
        the network's window."""
        d = self.d_of_s
        idx = np.nonzero(d >= delta)[0]
        if len(idx) == 0:
            return None
        j = int(idx[0])
        if j == 0:
            sj = 0.0
        else:
            f = (delta - d[j - 1]) / max(d[j] - d[j - 1], 1e-12)
            sj = float(self.s[j - 1] + f * (self.s[j] - self.s[j - 1]))
        ux, uy = net_disp(self.net, self.L, self.H, self.xy[:, 0], self.xy[:, 1],
                          np.full(len(self.xy), sj))
        u = np.empty(2 * len(self.xy))
        u[0::2], u[1::2] = ux, uy
        if self.bg is not None:
            u[0::2] += self.bg_nodes[:, 0]; u[1::2] += self.bg_nodes[:, 1]
        return u


# problems and correctors (the reference solvers' corrector, unchanged)
def setup(bench: str):
    if bench == "deepbeam":
        from oracle_rho_sweep import RHO_NOM, deepbeam_rho
        prob = deepbeam_rho(RHO_NOM); mesh = build_mesh(prob)
        return prob, mesh, 7.0, 28
    if bench == "corbel":
        from corbel import corbel
        prob = corbel(); mesh = build_mesh(prob)
        return prob, mesh, 15.0, 60
    from arclength_oracle_vk1 import build_vk1_mesh, vk1_default
    prob = vk1_default(); mesh = build_vk1_mesh(prob)
    return prob, mesh, 45.0, 45


def make_corrector(bench, prob, mesh):
    if bench in ("deepbeam", "corbel"):
        ctrl = [2 * n + 1 for n in mesh.load_dofs]
        pres = mesh.fixed.copy(); pres[ctrl] = True
        free = ~pres
        tol = TOL_REL * abs(prob.P_ref)
        sign = -1.0

        def resid(u):
            return assemble_internal(u, prob, mesh)

        def tangent(u):
            return assemble_tangent(u, prob, mesh)

        def readout(u):
            return -float(np.sum(assemble_internal(u, prob, mesh)[ctrl])) / abs(prob.P_ref)
    else:
        from arclength_oracle_vk1 import assemble_vk1, assemble_vk1_tangent
        ctrl = list(mesh.load_dofs)
        pres = np.zeros(mesh.ndof, bool); pres[mesh.fixed] = True; pres[ctrl] = True
        free = ~pres
        tol = TOL_REL * abs(prob.V_ref) * np.sqrt(mesh.ndof / (41 * 21 * 2))
        sign = 1.0

        def resid(u):
            return assemble_vk1(u, prob, mesh)[1] - mesh.F_dead

        def tangent(u):
            K, F = assemble_vk1_tangent(u, prob, mesh)
            return K, F - mesh.F_dead

        def readout(u):
            return float(np.sum(resid(u)[ctrl])) / abs(prob.V_ref)

    def correct(u, delta):
        u = u.copy()
        u[mesh.fixed] = 0.0
        u[ctrl] = sign * float(delta)
        mu = 1e-3
        rn = float(np.linalg.norm(resid(u)[free]))
        rn0, converged, nit = rn, False, 0
        for it in range(NEWTON_MAX):
            nit = it + 1
            if rn < tol:
                converged = True; break
            K, F = tangent(u)
            rn = float(np.linalg.norm(F[free]))
            if rn < tol:
                converged = True; break
            Kff = K[free][:, free]
            dscale = float(np.abs(Kff.diagonal()).mean()) or 1.0
            accepted = False
            for _ in range(LM_TRIES):
                du = spsolve(Kff + diags(mu * dscale * np.ones(Kff.shape[0])), -F[free])
                u_try = u.copy(); u_try[free] = u[free] + du
                rn_try = float(np.linalg.norm(resid(u_try)[free]))
                if np.isfinite(rn_try) and rn_try < rn:
                    accepted = True; mu = max(mu * 0.5, 1e-8); break
                mu *= 3.0
            if not accepted:
                break
            u, rn = u_try, rn_try
        return u, converged, nit, rn, rn0

    return correct, readout, free, ctrl, sign


def elastic_first(bench, prob, mesh, delta):
    if bench == "wall":
        from arclength_oracle_vk1 import elastic_warmstart_vk1
        return elastic_warmstart_vk1(float(delta), prob, mesh)
    return float(delta) * elastic_unit_travel(prob, mesh)


def trace(bench: str, predictor: str) -> dict:
    prob, mesh, dmax, n = setup(bench)
    correct, readout, free, ctrl, sign = make_corrector(bench, prob, mesh)
    guess = None
    if predictor.startswith("network"):
        guess = NetworkGuess(bench, CKPT[(bench, predictor)], np.asarray(mesh.xy))
    steps = np.linspace(0.0, dmax, n + 1)[1:]
    hist, us = [], []
    t_all = time.time()
    for k, delta in enumerate(steps):
        src = predictor
        if predictor == "previous":
            u0 = (elastic_first(bench, prob, mesh, delta) if (k == 0 and bench == "wall")
                  else (np.zeros(mesh.ndof) if k == 0 else us[-1]))
        else:
            u0 = guess(delta) if guess is not None else None
            if u0 is None or not np.all(np.isfinite(u0)):
                src = "secant (fallback)" if guess is not None else "secant"
                if k == 0:
                    u0 = elastic_first(bench, prob, mesh, delta)
                elif k == 1 and bench == "wall":
                    u0 = us[-1]
                else:
                    # as newton_dc_predictor: the state before the first step
                    # is u = 0 at zero deflection
                    d1, d2 = steps[k - 1], (steps[k - 2] if k > 1 else 0.0)
                    u1, u2 = us[-1], (us[-2] if k > 1 else np.zeros(mesh.ndof))
                    r = (delta - d1) / (d1 - d2)
                    u0 = u1.copy()
                    u0[free] = u1[free] + (u1[free] - u2[free]) * r
        t0 = time.time()
        u, ok, nit, rn, rn0 = correct(u0, delta)
        us.append(u)
        hist.append(dict(delta=float(delta), lam=readout(u), converged=bool(ok),
                         newton_iters=nit, resid=rn, start_resid=rn0, source=src,
                         wall_s=time.time() - t0))
        print(f"  {bench} {predictor} step {k + 1}/{n} d={delta:.2f} "
              f"lam={hist[-1]['lam']:+.4f} it={nit} ok={ok} start_r={rn0:.2e} [{src}]",
              flush=True)
    ok = np.array([h["converged"] for h in hist])
    lam = np.array([h["lam"] for h in hist])
    i = int(np.argmax(np.where(ok, lam, -np.inf))) if ok.any() else 0
    return dict(bench=bench, predictor=predictor, steps=hist,
                n_converged=int(ok.sum()), n_steps=len(hist),
                iters_total=int(sum(h["newton_iters"] for h in hist)),
                iters_mean_converged=float(np.mean([h["newton_iters"] for h in hist if h["converged"]])) if ok.any() else None,
                wall_s=time.time() - t_all, lam_peak=float(lam[i]),
                delta_peak=float(hist[i]["delta"]),
                fallback_steps=int(sum("fallback" in h["source"] for h in hist)))


if __name__ == "__main__":
    bench, predictor = sys.argv[1], sys.argv[2]
    OUT.mkdir(exist_ok=True)
    res = trace(bench, predictor)
    (OUT / f"{bench}_{predictor}.json").write_text(json.dumps(res))
    print(f"{bench} {predictor}: {res['n_converged']}/{res['n_steps']} converged, "
          f"{res['iters_total']} iterations, {res['wall_s']:.0f} s, "
          f"peak {res['lam_peak']:.4f} at {res['delta_peak']} mm, "
          f"fallback {res['fallback_steps']}", flush=True)
