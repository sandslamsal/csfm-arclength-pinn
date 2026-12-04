# csfm-arclength-pinn

Code and generated data for an arc-length physics-informed neural network
that traces the post-peak equilibrium path of concrete discontinuity
regions.

The load factor is an output of the network rather than an input, so the
path is free to fold and the limit point is an ordinary interior state.
Four training ingredients are needed for the cracked regime to converge:
supervised elastic pre-training, a pointwise arc-length loss, a fixed
weight on that loss held outside the adaptive balancer, and a
`C1`-regularised cracked-membrane constitutive.

## Layout

    oracle/    reference solver and the curves it generates
    pinn/      network, losses, training and figure scripts
    pinn/runs/ trained checkpoints for the reported results

Figures are not stored; the scripts in `pinn/` regenerate them into a
`figures/` directory from the data and checkpoints here.

## Reference solver

`arclength_oracle_crisfield.newton_displacement_control` advances a
displacement-controlled trace with a consistent finite-difference tangent
and Levenberg-Marquardt damping, converged on the true force residual
below `5e-4 * P_ref`. States that fail that criterion are reported as
unconverged and are excluded from every result. A secant-Picard iteration
stopped on the displacement increment converges instead to the fixed
point of a clipped secant map, which is not an equilibrium state; on the
deep-beam benchmark the two differ by 66 per cent in capacity.

Every stored curve carries the residual its solve converged to, so the
convergence state of each point can be checked independently.

    family_newton.py            deterioration family, 0 to 30 % tie loss
    corbel_curve_newton.py      corbel
    vk_newton.py vk1|vk3        wall piers
    vk_newton_full.py           wall pier with the displacement history
    mesh_objectivity_newton.py  mesh sweep

## Training

    pretrain_elastic.py                       elastic pre-training
    pinn_arclength.py                         single design
    pinn_arclength_parametric_anchor_newton.py deterioration family
    pinn_anchor_finetune.py                   anchor fine-tune
    seed_sweep_deepbeam.py                    seed reproducibility
    m4_physics_newton.py, m4_nophysics_newton.py   physics ablation
    m5_fold_sensitivity.py                    design derivative by autodiff

Run with Python 3.12 and PyTorch. Reference solves need only NumPy and
SciPy.

## Measured data

This repository contains the author's own code and generated data. The
experimental measurements used for comparison are available in the
published sources that report them:

- Wall piers: Bimschas, M. (2010). *Displacement-Based Seismic Assessment
  of Existing Bridges in Regions of Moderate Seismicity.* ETH Zurich.
- Deep beams: Li, S., Wu, Z., Zhang, J. and Xie, W. (2022). Experimental
  study and calculation methods of shear capacity for high-strength
  reinforced concrete full-scale deep beams. *Materials* 15, 6017.
  https://doi.org/10.3390/ma15176017

`plot_vk_combined.py` reads the wall-pier backbones as
`vk1_backbone.csv` and `vk3_backbone.csv`, which should be obtained from
the source above.

## Checks added in v1.1.0

Version 1.1.0 adds the checks and analyses below. Every script runs with
Python 3.12 and the pinned requirements; result files are in
`pinn/results/` and `oracle/`.

| Check | Script | Result |
| --- | --- | --- |
| Free-body check of every trained network, in force units | `pinn/force_audit.py`, `pinn/force_audit_corbel_wall.py`, `pinn/force_audit_family.py`, `pinn/plot_force_audit.py` | `pinn/results/force_audit_*.json` |
| Source of the non-finite gradients (rotation angle) | `pinn/nan_source.py`, `pinn/nan_replay.py`, `pinn/vk1_nan_replay.py` | `pinn/results/nan_replay_*.json`, `vk1_nan_replay_*.json` |
| Nine-stage schedule with the atan2 and the direct rotation, the unsmoothed law, and fixed weights | `pinn/schedule_rotation.py`, `pinn/schedule_hardlaw.py`, `pinn/schedule_fixedweights.py` | `pinn/results/schedule_*_summary.json` |
| Finite-element residual network (coordinate and one output per degree of freedom) and its representation floor | `pinn/csfm_fe_torch.py`, `pinn/fe_arclength.py`, `pinn/fe_nodal.py`, `pinn/fe_audit.py`, `pinn/fe_fit_floor.py` | `pinn/results/fe_*` |
| Exact traction conditions (mixed outputs) | `pinn/hard_bc_pinn.py` | `pinn/results/hardbc_*_result.json` |
| Data-only baselines on the deterioration family | `pinn/baselines_family.py` | `pinn/results/baselines_family.json` |
| Reference with an elastic and secant predictor; mesh refinement; 0 to 50 % family | `oracle/newton_dc_predictor.py`, `oracle/family_predictor.py`, `pinn/plot_mesh_paths.py` | `oracle/mesh_pred_*.json`, `oracle/deepbeam_family_predictor.*` |
| Independent arc-length follower with the same rigid loading plate | `oracle/crisfield_platen.py`, `oracle/corbel_crosscheck.py` | `oracle/crisfield_platen_*.json`, `oracle/corbel_*.json` |
| Trained checkpoints of the Newton-trained networks (deep beam, corbel and wall pier, seeds 0 to 2; final state and result summary of each run) and of the two-parameter family (seeds 0 to 2) | `pinn/fe_newton_loop.py`, `pinn/fe_newton_loop_wall.py`, `pinn/parametric2d.py` | `pinn/runs/fe_newton_loop*/`, `pinn/runs/parametric_2d/seed*/` |
| Newton-trained network (trained on Newton corrections of its own predictions, no reference data): deep beam, corbel, wall pier | `pinn/fe_newton_loop.py`, `pinn/fe_newton_loop_wall.py`, `pinn/summarize_newton_loop.py`, `pinn/plot_newton_loop.py` | `pinn/results/newton_loop_summary.json` |
| Output capacity of the wall-pier path network on converged states (why the path is a chain of segments of at most 10 mm) | `pinn/wall_states.py`, `pinn/wall_capacity.py` | `pinn/runs/wall_capacity/*.json` (not released; regenerated by the scripts) |
| Output layer of a chained segment network: misfit divided by the absolute deflection against the distance from the segment start, with one target close to a start | `pinn/diag_chain_output_layer.py` | `pinn/runs/diag_chain_ls/*.json` (not released; regenerated by the script) |
| Continuation of the law at a fixed deflection (why the window grows along the path) | `oracle/law_continuation_check.py` | `oracle/law_continuation/deepbeam_adaptive.json` |
| DeepONet baseline on the tie deterioration family | `pinn/deeponet_family.py` | `pinn/results/deeponet_family.json` |
| Two-parameter family (tie section loss x concrete strength loss): references, network and data-only baselines | `oracle/family2d_predictor.py`, `pinn/parametric2d.py`, `pinn/baselines_family2d.py` | `oracle/deepbeam_family2d_predictor.json`, `pinn/results/baselines_family2d.json` |
| Trained network as the starting point of the residual-converged solver | `oracle/network_predictor.py`, `oracle/summarize_predictor.py` | `oracle/network_predictor_summary.json` |
| Global L2 arc-length constraint with the direct rotation | `pinn/pilot_global_arc.py`, `pinn/global_arc_direct.py`, `pinn/eval_global_arc.py` | `pinn/results/global_arc_direct_*.json` |
| Crack-band scaling of the compression softening on four meshes | `oracle/crackband_kc2.py`, `pinn/plot_mesh_paths.py` | `oracle/mesh_cb_*.json` |

The constitutive law in `pinn/csfm_smooth.py` takes `CSFM_ROTATION=direct`
(rotation formed from cos 2theta and sin 2theta) or `atan2` (the form of
v1.0.0); the stresses agree to 3e-4 MPa.

## Citation

Lamsal, S. An arc-length physics-informed neural network for post-peak
equilibrium paths, with application to concrete D-regions.

## Corrected references (August 2026)

Two defects in the original reference generation were found and fixed,
and every affected result was regenerated:

1. **Wall-pier section.** The Bimschas (2010) test units are
   1500 x 350 mm; an earlier 200 mm thickness gave 57% of the section.
   `arclength_oracle_vk1.py` and `pinn/wallpier_vk1.py` both carry
   350 mm, and the two definitions are asserted equal in training.
2. **Newton iteration cap.** The default cap of 120 truncated the
   cracked stages of several traces and displaced apparent peaks; the
   default is now 400 and every stored curve was regenerated under it.
   Stored curves carry per-state `converged` flags and residuals, and
   peaks are taken over converged states only.

`requirements.txt` pins the environment used for every stored result
(python 3.12, single CPU core, no GPU).
