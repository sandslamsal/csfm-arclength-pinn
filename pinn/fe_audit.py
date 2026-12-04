"""Free-body force audit of nodal displacement fields.

For a field U on the reference's CST mesh the assembled internal force
F_int(U) is computed and every check below is a resultant in kN, divided by
the applied load lambda P_ref:

  support reaction   sum of F_int,y over the bearing DOFs      (= lambda P)
  platen force       -sum of F_int,y over the patch DOFs       (= lambda P)
  free-node residual sum of F_int over every free DOF          (= 0)
  free-edge residual sum of F_int over the free DOFs of nodes on the
                     traction-free boundary                    (= 0)
  section cuts       for vertical cuts x = c the vertical force carried
                     across the cut, computed from the element stresses
                     (sum over the left free body of F_int,y on its nodes
                     plus the external forces on it), compared with
                     statics; the worst cut is reported

and, for the record, the 2-norm of the free residual (the solver's
criterion), which is dominated by high-frequency nodal error and is not an
engineering measure for a smooth field.
"""
from __future__ import annotations

import numpy as np
import torch

from csfm_fe_torch import DT, FEModel


def audit_fields(fem: FEModel, U: torch.Tensor, lam: torch.Tensor,
                 n_cuts: int = 15) -> list[dict]:
    """U: (n_s, ndof), lam: (n_s,). One row of resultants per state."""
    with torch.no_grad():
        F = fem.internal_force(U.to(DT)).numpy()
    lam = np.asarray(lam, dtype=float)
    P = fem.P_ref
    xy = fem.xy.numpy()
    fixed = fem.fixed.numpy()
    free = fem.free.numpy()
    py = fem.patch_y.numpy()
    ydof = np.zeros(fem.ndof, bool); ydof[1::2] = True
    L = float(xy[:, 0].max()); H = float(xy[:, 1].max())
    on_bnd = ((np.abs(xy[:, 0]) < 1e-6) | (np.abs(xy[:, 0] - L) < 1e-6)
              | (np.abs(xy[:, 1]) < 1e-6) | (np.abs(xy[:, 1] - H) < 1e-6))
    bnd_dof = np.repeat(on_bnd, 2)
    edge_free = bnd_dof & free
    xdof = np.repeat(xy[:, 0], 2)
    cuts = np.linspace(0.0, L, n_cuts + 2)[1:-1]
    rows = []
    for k in range(F.shape[0]):
        f = F[k]
        lp = lam[k] * P
        sup = float(f[fixed & ydof].sum())
        plat = -float(f[py].sum())
        res_free_y = float(f[free & ydof].sum())
        res_free_x = float(f[free & ~ydof].sum())
        edge_y = float(f[edge_free & ydof].sum())
        edge_x = float(f[edge_free & ~ydof].sum())
        edge_abs = float(np.abs(f[edge_free]).sum())
        # free body left of each cut: the vertical force the right part
        # exerts on it equals minus the sum of the internal forces of the
        # left part's nodes (element forces between left nodes cancel only
        # if the field is in equilibrium); statics of the left body: its
        # reactions and loads; the imbalance is the left free-node residual
        worst = 0.0
        for c in cuts:
            left = (xdof < c) & free & ydof
            worst = max(worst, abs(float(f[left].sum())))
        rows.append(dict(
            lam=float(lam[k]),
            support_over_P=sup / lp if abs(lp) > 1 else None,
            platen_over_P=plat / lp if abs(lp) > 1 else None,
            free_resultant_y_over_P=res_free_y / lp if abs(lp) > 1 else None,
            free_resultant_x_over_P=res_free_x / lp if abs(lp) > 1 else None,
            edge_resultant_y_over_P=edge_y / lp if abs(lp) > 1 else None,
            edge_abs_over_P=edge_abs / lp if abs(lp) > 1 else None,
            worst_cut_over_P=worst / lp if abs(lp) > 1 else None,
            resid_2norm_over_Pref=float(np.linalg.norm(f[free])) / P))
    return rows
