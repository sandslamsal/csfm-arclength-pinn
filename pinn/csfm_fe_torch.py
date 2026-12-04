"""Finite-element pieces for the residual-trained network.

Two parts, both written to reproduce the reference solver exactly:

1. `membrane_hard`: a vectorized torch port of the NumPy law
   `oracle/arclength_oracle.py::membrane` (stress only). Same cases, same
   parabola-rectangle law, same k_c2, same bare-bar steel, no tensile
   regularizer. The rotation is formed from cos 2theta and sin 2theta
   divided by the principal-strain radius instead of atan2, which gives the
   same stress and keeps every derivative finite at a hydrostatic strain.
   The case distinctions are torch.where on values whose both branches are
   finite, so the gradient is the one-sided derivative at a kink.

2. `FEModel`: the constant-strain-triangle mesh of
   `oracle/arclength_oracle.py::build_mesh` as tensors (B matrices, areas,
   reinforcement per element, fixed DOFs, rigid loaded patch), and the
   assembled internal force F_int(u) = sum_e B_e^T sigma(B_e u) A_e t for a
   batch of displacement vectors.

Run this file to check the port against the NumPy law on random strain
states and the assembly against `arclength_oracle_crisfield.assemble_internal`.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import torch
from torch import Tensor

ORACLE = Path(__file__).resolve().parents[1] / "oracle"
sys.path.insert(0, str(ORACLE))
from arclength_oracle import Material, Problem, build_mesh   # noqa: E402

DT = torch.float64
_TINY = 1e-30          # radius floor (strain^2); far below any visited state


def comp_mag(e: Tensor, fce: Tensor, eps_c2: float) -> Tensor:
    e = torch.clamp(e, min=0.0)
    parab = fce * (1.0 - (1.0 - e / eps_c2) ** 2)
    return torch.where(e >= eps_c2, fce * torch.ones_like(e), parab)


def steel(eps: Tensor, mat: Material) -> Tensor:
    s = eps.abs()
    ey = mat.eps_y
    esh = (mat.ft - mat.fy) / (mat.eps_u - ey)
    mag = torch.where(s <= ey, mat.Es * s,
                      torch.clamp(mat.fy + esh * (s - ey), max=mat.ft))
    return torch.sign(eps) * mag


def membrane_hard(ex: Tensor, ey: Tensor, gxy: Tensor, rho_x: Tensor,
                  rho_y: Tensor, mat: Material, soften: bool = True
                  ) -> tuple[Tensor, Tensor, Tensor]:
    d = 0.5 * (ex - ey)
    g = 0.5 * gxy
    rad = torch.sqrt(d * d + g * g + _TINY)
    eav = 0.5 * (ex + ey)
    e1, e2 = eav + rad, eav - rad
    cos2, sin2 = d / rad, g / rad          # cos 2theta, sin 2theta
    c2, s2, cs = 0.5 * (1 + cos2), 0.5 * (1 - cos2), 0.5 * sin2

    eta_fc = mat.eta * mat.fc
    biax = (e1 < 0) & (e2 < 0)
    crack = (~biax) & (e2 < 0)
    e1p = torch.clamp(e1, min=0.0)
    kc2 = torch.clamp(1.0 / (0.8 + 140.0 * e1p), max=1.0) if soften \
        else torch.ones_like(e1)
    fce_b = eta_fc * torch.ones_like(e1)
    sc1 = torch.where(biax, -comp_mag(-e1, fce_b, mat.eps_c2),
                      torch.zeros_like(e1))
    sc2 = torch.where(biax, -comp_mag(-e2, fce_b, mat.eps_c2),
                      torch.where(crack, -comp_mag(-e2, eta_fc * kc2,
                                                   mat.eps_c2),
                                  torch.zeros_like(e2)))
    # Te^T (sc1, sc2, 0): global concrete stress
    sx = c2 * sc1 + s2 * sc2
    sy = s2 * sc1 + c2 * sc2
    txy = cs * sc1 - cs * sc2
    return sx + rho_x * steel(ex, mat), sy + rho_y * steel(ey, mat), txy


class FEModel:
    """CST mesh of a reference Problem as tensors."""

    def __init__(self, prob: Problem):
        self.prob = prob
        m = build_mesh(prob)
        self.mesh = m
        self.xy = torch.tensor(m.xy, dtype=DT)
        conn = np.array([t[0] for t in m.tris])
        self.conn = torch.tensor(conn, dtype=torch.long)
        self.B = torch.tensor(np.stack(m.B), dtype=DT)            # (ne,3,6)
        self.vol = torch.tensor(np.array(m.area) * prob.thickness, dtype=DT)
        self.rx = torch.tensor([t[1] for t in m.tris], dtype=DT)
        self.ry = torch.tensor([t[2] for t in m.tris], dtype=DT)
        dofs = np.stack([2 * conn[:, 0], 2 * conn[:, 0] + 1,
                         2 * conn[:, 1], 2 * conn[:, 1] + 1,
                         2 * conn[:, 2], 2 * conn[:, 2] + 1], axis=1)
        self.edofs = torch.tensor(dofs, dtype=torch.long)          # (ne,6)
        self.ndof = m.ndof
        self.n_node = m.n_node
        self.fixed = torch.tensor(m.fixed)
        self.patch_nodes = torch.tensor(m.load_dofs, dtype=torch.long)
        self.patch_y = 2 * self.patch_nodes + 1
        prescribed = m.fixed.copy()
        prescribed[2 * np.array(m.load_dofs) + 1] = True
        self.free = torch.tensor(~prescribed)
        self.P_ref = abs(prob.P_ref)

    def strains(self, u: Tensor) -> Tensor:
        """u: (n_s, ndof) -> element strains (n_s, ne, 3)."""
        ue = u[:, self.edofs]                                      # (n_s,ne,6)
        return torch.einsum("eij,sej->sei", self.B, ue)

    def internal_force(self, u: Tensor, rho_x_scale: Tensor | None = None
                       ) -> Tensor:
        """Assembled F_int for a batch of displacement vectors.

        rho_x_scale (n_s, ne) optionally scales the x reinforcement per
        state (tie section loss of the deterioration family)."""
        eps = self.strains(u)
        rx = self.rx.expand(eps.shape[0], -1)
        if rho_x_scale is not None:
            rx = rx * rho_x_scale
        sx, sy, txy = membrane_hard(eps[..., 0], eps[..., 1], eps[..., 2],
                                    rx, self.ry, self.prob.mat)
        sig = torch.stack([sx, sy, txy], -1)                       # (n_s,ne,3)
        fe = torch.einsum("eji,sej->sei", self.B, sig) * self.vol[None, :,
                                                                   None]
        F = torch.zeros(u.shape[0], self.ndof, dtype=DT)
        F.index_add_(1, self.edofs.reshape(-1),
                     fe.reshape(u.shape[0], -1))
        return F


def _check() -> None:
    from arclength_oracle import membrane
    from arclength_oracle_crisfield import assemble_internal
    sys.path.insert(0, str(ORACLE))
    from oracle_rho_sweep import deepbeam_rho, RHO_NOM
    prob = deepbeam_rho(RHO_NOM)
    mat = prob.mat
    rng = np.random.default_rng(0)
    E = rng.normal(scale=1.5e-3, size=(4000, 3))
    ref = np.array([membrane(e[0], e[1], e[2], 0.012, 0.0025, mat)[0]
                    for e in E])
    t = torch.tensor(E, dtype=DT)
    sx, sy, txy = membrane_hard(t[:, 0], t[:, 1], t[:, 2],
                                torch.tensor(0.012, dtype=DT),
                                torch.tensor(0.0025, dtype=DT), mat)
    got = torch.stack([sx, sy, txy], 1).numpy()
    print("law: max |diff| = %.2e MPa over 4000 states"
          % np.abs(got - ref).max())
    fem = FEModel(prob)
    u = rng.normal(scale=0.5, size=fem.ndof)
    u[fem.mesh.fixed] = 0.0
    Fn = assemble_internal(u, prob, fem.mesh)
    Ft = fem.internal_force(torch.tensor(u, dtype=DT)[None])[0].numpy()
    print("assembly: max |diff| = %.2e N (max |F| = %.2e N)"
          % (np.abs(Fn - Ft).max(), np.abs(Fn).max()))
    # gradient finite at a hydrostatic state
    z = torch.zeros(3, dtype=DT, requires_grad=True)
    s = membrane_hard(z[0], z[1], z[2], torch.tensor(0.012, dtype=DT),
                      torch.tensor(0.0025, dtype=DT), mat)
    sum(s).backward()
    print("grad at zero strain finite:", bool(torch.isfinite(z.grad).all()))
    print(f"mesh: {fem.n_node} nodes, {fem.conn.shape[0]} elements, "
          f"{int(fem.free.sum())} free DOFs, patch nodes "
          f"{fem.patch_nodes.tolist()}")


if __name__ == "__main__":
    _check()
