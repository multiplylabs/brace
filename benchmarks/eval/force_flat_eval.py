# SPDX-License-Identifier: Apache-2.0
"""Flat-ground force-exertion scoring: re-enable the SONIC criterion, bound to ``x_priv``.

The force-exertion TEACHERS (``experiments/force_cntrl/*`` and the ``force_ablation`` UniFP-naive
baseline) are trained with the evaluator turned OFF -- the stock-gain recipe sets
``evaluator.evaluation_components = {}`` so training never runs the full-motion eval that crashes on
out-of-distribution reward. Their shipped ``resolved_configs_inference`` therefore carry an EMPTY
evaluator, and scoring one through ``run_baseline`` produces zero eval steps and no metrics (the force
wrapper only accumulates while the eval loop runs). This module re-installs the criterion so a teacher
can be scored on flat ground, WITHOUT touching the checkpoint or any recipe.

This is the FLAT twin of ``terrain_eval.configure_terrain_evaluator``. It differs in exactly two ways:

* **Reference.** It binds the success terms and the tracking diagnostics to ``x_priv`` published by the
  force-track control (``tasks.force_track.context.HandForce``), not the terrain-conform brace. On flat
  ground with no force commanded ``x_priv`` collapses to the reference clip, so ``tracking`` cells are
  scored against the plain clip exactly as the flat benchmark always was; under an exert command
  ``x_priv`` is the braced pose (hand led by ``F/K_v``, CoM leaned, legs reconfigured), which is the
  pose the policy is actually asked to hold -- the same choice the terrain and student runs make. The
  rigidly-referenced raw clip stays on as a suffixed ``_xref`` column so the size of the brace is
  visible in every cell.
* **Thresholds.** SONIC's UNRELAXED flat criterion -- root height 0.25 m, root orientation 1 rad,
  end-effector height 0.25 m -- because flat ground is exactly reachable and there is no conform
  residual to forgive (the terrain twin relaxes the two heights to 0.35). These are the values the flat
  benchmark scores every other tracker at, so a teacher scored here lands on the SAME bar as the
  existing ``ours`` student rows and the ONNX baselines.

The component set, the seven names, the compute funcs and the log keys are otherwise identical to the
terrain builder's, so the per-clip dumps and the table extractor read a force-teacher cell the same way
they read any other.
"""
from __future__ import annotations

from typing import Dict

# SONIC's flat criterion (unrelaxed). Kept as module constants so a run can print exactly what it used.
FLAT_ANCHOR_HEIGHT_THRESHOLD = 0.25  # m, root height error
FLAT_EE_HEIGHT_THRESHOLD = 0.25  # m, end-effector height error
FLAT_ANCHOR_ORI_THRESHOLD = 1.0  # rad, root orientation error

# Context path of the force-braced body positions, for the evaluator's ``ref_path``.
XPRIV_POS_PATH = "hand_force.x_priv_bodies"
# ... and of the raw reference clip, kept as the evaluator's ``aux_ref_path`` (_xref column).
XREF_POS_PATH = "mimic.ref_state.rigid_body_pos"


def xpriv_flat_evaluation_components(
    body_names,
    anchor_height_threshold: float = FLAT_ANCHOR_HEIGHT_THRESHOLD,
    anchor_ori_threshold: float = FLAT_ANCHOR_ORI_THRESHOLD,
    ee_height_threshold: float = FLAT_EE_HEIGHT_THRESHOLD,
    reference: str = "x_priv",
) -> Dict[str, object]:
    """The flat benchmark's evaluation components, bound to the force-track ``x_priv`` or the raw clip.

    Same seven names, compute funcs and log keys as the flat/terrain sets, so the table extractor and
    the per-clip dumps are unchanged; only the reference each one differences against changes. Exactly
    the three thresholded terms define ``success_rate`` -- root height, root orientation, end-effector
    height, any one violation ends the clip (SONIC's criterion).

    ``reference="x_priv"`` (default) scores against the force-braced pose the hand-force control
    publishes -- the correct target under an exert command. ``reference="clip"`` scores against the raw
    reference clip (``mimic.ref_state``): use it for the ZERO-force tracking cell, where the control
    publishes no ``x_priv`` (it is ``None`` until a command activates the whole-body solve) and where
    the clip is the reference anyway.
    """
    from protomotions.envs.context_views import EnvContext
    from protomotions.envs.mdp_component import MdpComponent
    from protomotions.envs.terminations.sonic_tracking import (
        anchor_ori_error_angle,
        body_height_max_error,
        resolve_body_indices,
    )
    from protomotions.envs.terminations.tracking import (
        anchor_height_error_value,
        max_body_pos_error,
        mean_body_pos_error,
        mean_body_rot_error,
        relative_body_pos_max_error,
    )

    if reference == "clip":
        pos, rot = EnvContext.mimic.ref_state.rigid_body_pos, EnvContext.mimic.ref_state.rigid_body_rot
    elif reference == "x_priv":
        from tasks.force_track.context import HandForce

        pos, rot = HandForce.x_priv_bodies, HandForce.x_priv_rot
    else:
        raise ValueError(f"reference must be 'x_priv' or 'clip', got {reference!r}")

    return {
        # --- the three thresholded terms: these and only these define success.
        "sonic_anchor_height": MdpComponent(
            compute_func=anchor_height_error_value,
            dynamic_vars={
                "current_anchor_pos": EnvContext.current.anchor_pos,
                "ref_rigid_body_pos": pos,
                "anchor_idx": EnvContext.mimic.anchor_idx,
            },
            static_params={"threshold": anchor_height_threshold},
        ),
        "sonic_anchor_ori": MdpComponent(
            compute_func=anchor_ori_error_angle,
            dynamic_vars={
                "current_anchor_rot": EnvContext.current.anchor_rot,
                "ref_rigid_body_rot": rot,
                "anchor_idx": EnvContext.mimic.anchor_idx,
            },
            static_params={"threshold": anchor_ori_threshold},
        ),
        "sonic_ee_height": MdpComponent(
            compute_func=body_height_max_error,
            dynamic_vars={
                "current_rigid_body_pos": EnvContext.current.rigid_body_pos,
                "ref_rigid_body_pos": pos,
            },
            static_params={
                "body_indices": resolve_body_indices(body_names),
                "threshold": ee_height_threshold,
            },
        ),
        # --- reported, never thresholded: diagnostics, on the same x_priv target as the success terms.
        "local_body_error": MdpComponent(
            compute_func=relative_body_pos_max_error,
            dynamic_vars={
                "current_rigid_body_pos": EnvContext.current.rigid_body_pos,
                "ref_rigid_body_pos": pos,
                "current_anchor_pos": EnvContext.current.anchor_pos,
                "current_anchor_rot": EnvContext.current.anchor_rot,
                "ref_rigid_body_rot": rot,
                "anchor_idx": EnvContext.mimic.anchor_idx,
            },
        ),
        "gt_error": MdpComponent(
            compute_func=mean_body_pos_error,
            dynamic_vars={
                "current_rigid_body_pos": EnvContext.current.rigid_body_pos,
                "ref_rigid_body_pos": pos,
            },
        ),
        "gr_error": MdpComponent(
            compute_func=mean_body_rot_error,
            dynamic_vars={
                "current_rigid_body_rot": EnvContext.current.rigid_body_rot,
                "ref_rigid_body_rot": rot,
            },
        ),
        "max_joint_error": MdpComponent(
            compute_func=max_body_pos_error,
            dynamic_vars={
                "current_rigid_body_pos": EnvContext.current.rigid_body_pos,
                "ref_rigid_body_pos": pos,
            },
        ),
    }


def check_publishes_force_xpriv(env_config) -> None:
    """Fail early if no control component publishes the force-track ``x_priv`` this scoring needs."""
    from tasks.force_track.control import HandForceControl
    from protomotions.utils.hydra_replacement import get_class

    components = getattr(env_config, "control_components", {}) or {}
    for comp in components.values():
        target = getattr(comp, "_target_", "")
        if isinstance(target, str) and target and issubclass(get_class(target), HandForceControl):
            return
        if isinstance(comp, HandForceControl):
            return
    raise ValueError(
        "--force-xpriv-eval scores against the force-braced reference x_priv, and no control "
        "component in this config publishes one (no tasks.force_track.control.HandForceControl in "
        "control_components). Use a force-exertion checkpoint."
    )


def configure_flat_force_evaluator(
    agent_config,
    robot_config,
    anchor_height_threshold: float = FLAT_ANCHOR_HEIGHT_THRESHOLD,
    anchor_ori_threshold: float = FLAT_ANCHOR_ORI_THRESHOLD,
    ee_height_threshold: float = FLAT_EE_HEIGHT_THRESHOLD,
    reference: str = "x_priv",
) -> Dict[str, float]:
    """Install the flat force criterion on the checkpoint's evaluator, bound to ``x_priv`` or the clip.

    Mutates the evaluator CONFIG (which both the adapter path and our own agent build from), so the two
    sides of a comparison cannot end up with different criteria. Re-enables the eval cadence that the
    training recipe disabled. ``reference`` picks the target (see xpriv_flat_evaluation_components):
    ``x_priv`` for exert cells, ``clip`` for the zero-force tracking cell. Returns the settings it
    applied, for the run's own report.
    """
    evaluator = agent_config.evaluator
    evaluator.evaluation_components = xpriv_flat_evaluation_components(
        robot_config.kinematic_info.body_names,
        anchor_height_threshold=anchor_height_threshold,
        anchor_ori_threshold=anchor_ori_threshold,
        ee_height_threshold=ee_height_threshold,
        reference=reference,
    )
    # For the x_priv reference, the four SONIC tracking metrics move onto x_priv with the success terms
    # and the raw clip stays on as a suffixed second column so the size of the brace is visible. For the
    # clip reference there is nothing to contrast against, so no aux column.
    if reference == "x_priv":
        evaluator.ref_path = XPRIV_POS_PATH
        evaluator.aux_ref_path = XREF_POS_PATH
        evaluator.aux_metric_suffix = "_xref"
    else:
        evaluator.ref_path = XREF_POS_PATH
    # Flat ground: spawn on the flat cells (the default), not on a terrain heightfield.
    if hasattr(evaluator, "spawn_flat"):
        evaluator.spawn_flat = True
    # The training recipe set this to a sentinel so the periodic eval never fired; the evaluator's
    # evaluate() is called directly here, but restore a sane cadence so nothing downstream divides by it.
    if hasattr(evaluator, "eval_metrics_every"):
        evaluator.eval_metrics_every = 1
    return {
        "anchor_height_threshold_m": anchor_height_threshold,
        "anchor_ori_threshold_rad": anchor_ori_threshold,
        "ee_height_threshold_m": ee_height_threshold,
    }
