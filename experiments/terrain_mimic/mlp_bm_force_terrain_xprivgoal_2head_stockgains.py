# SPDX-FileCopyrightText: Copyright (c) 2025-2026 The ProtoMotions Developers
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
#
"""Compose force exertion with terrain-conformed reference tracking.

Reuses the stock-gain force environment and the terrain teacher PPO architecture,
then binds goals, rewards, terminations, and privileged observations to the
terrain-aware reference."""

import argparse
import dataclasses
import os

import torch
from protomotions.robot_configs.base import RobotConfig
from protomotions.simulator.base_simulator.config import SimulatorConfig

from experiments.force_cntrl import mlp_bm_force_xprivgoal_direct_stockgains as _flat
from experiments.terrain_mimic import mlp_bm_terrain_global_track_rma_2head_richobs as _terrain

# Flat-land force teacher: the ENTIRE force stack (envelope, endpoint K_v, x_priv goal, damping, brace,
# bimanual, SONIC upper body, keypoint goal, L2C2, jitter knobs) comes from here, untouched.
# Rich-obs terrain teacher: the two-head RMA agent (encoder + shared trunk + x_priv decoder head), the
# flat+smooth-slope terrain distribution, and the L2C2 leg mask.


# --- terrain conform (mirrors the terrain teacher; see TerrainForceControlConfig for the rationale) ---
ANCHOR_SLOPE_CONFORM = 0.0  # torso stays gravity-upright; legs + feet absorb the slope
TERRAIN_IK_ITERS = 12
TERRAIN_IK_DAMPING = 0.05
SLOPE_PROBE_DIST = 0.3  # m; finite-difference half-step for the local slope normal
MAX_PRIV_DELTA = 0.75  # m; per-body clamp of the conform vs a rigid terrain lift

# --- privileged encoder channels (teacher-only; the student regresses the resulting latent) ---
_PRIV_ROOT_HEIGHT = "priv_root_height"
_PRIV_SLOPE_NORMAL = "priv_slope_normal"
_RECON_TARGET = "priv_wb_delta"

# --- terrain-side terminations (thresholds from the terrain teacher, on x_priv_FT) ---
FALL_THRESHOLD = 0.25
CROUCH_THRESHOLD = 0.5
CROUCH_RELAX = 0.25
FOOT_POS_ERROR_THRESHOLD = 0.35
ANCHOR_POS_DRIFT_THRESHOLD = 0.5
ANCHOR_ORI_DRIFT_THRESHOLD = 0.8

# Reduced-coords mimic-goal keys rebuilt height-free (O3) before the x_priv redirect is re-applied.
_GOAL_KEYS = (
    ("noisy_mimic_reduced_coords_target_poses", True),
    ("clean_mimic_reduced_coords_target_poses", False),
)

# Force/privileged obs the CRITIC gains on top of the terrain teacher's set (asymmetric value fn;
# none of these are actor inputs). priv_arm_pos / k_v_obs come from the force priv teacher, c_v_obs
# from the flat x_priv recipe, both force channels from the force base.
_CRITIC_EXTRA_KEYS = (
    "priv_arm_pos",
    "k_v_obs",
    "c_v_obs",
    "hand_force_cmd",
    "hand_force_meas",
    _PRIV_ROOT_HEIGHT,
    _PRIV_SLOPE_NORMAL,
)

# ---------------------------------------------------------------------------
# Pass-throughs. Terrain distribution from the terrain teacher (flat + SMOOTH SLOPES only -- the
# upright-torso conform assumes a locally planar surface). Motion/scene/robot+sim from the flat force
# recipe: STOCK arm gains, J1's dof_vel noise 0.7, and a DR block that is already identical to the
# terrain teacher's (same friction / push / CoM ranges), so nothing needs merging.
# ---------------------------------------------------------------------------
terrain_config = _terrain.terrain_config
scene_lib_config = _flat.scene_lib_config
motion_lib_config = _flat.motion_lib_config
configure_robot_and_simulator = _flat.configure_robot_and_simulator


def _foot_body_indices(robot_cfg: RobotConfig) -> torch.Tensor:
    names = robot_cfg.kinematic_info.body_names
    feet = [i for i, n in enumerate(names) if "ankle_roll" in n] or [i for i, n in enumerate(names) if "foot" in n]
    if not feet:
        raise ValueError(f"No foot bodies (ankle_roll / foot) in body_names: {names}")
    return torch.tensor(feet, dtype=torch.long)


# ---------------------------------------------------------------------------
# Env mutations. Each is idempotent and safe to re-run at inference (env_config is not re-run there).
# ---------------------------------------------------------------------------
def _swap_hand_force_to_terrain(cfg) -> None:
    """Replace the flat ``hand_force`` control with the terrain-conforming one, FIELD-FOR-FIELD.

    Every knob the flat recipe set (envelope, endpoint K_v, damping, brace, bimanual, IK iters) is
    copied across by dataclass field, so this swap changes the REFERENCE the brace is solved on and
    nothing else. ``_target_`` is excluded so the subclass's own target wins.
    """
    from tasks.terrain_force.control import TerrainForceControlConfig

    hf = cfg.control_components.get("hand_force")
    if hf is None or isinstance(hf, TerrainForceControlConfig):
        return
    carried = {f.name: getattr(hf, f.name) for f in dataclasses.fields(hf) if f.name != "_target_" and f.init}
    cfg.control_components["hand_force"] = TerrainForceControlConfig(
        **carried,
        anchor_slope_conform=ANCHOR_SLOPE_CONFORM,
        terrain_ik_num_iters=TERRAIN_IK_ITERS,
        terrain_ik_damping=TERRAIN_IK_DAMPING,
        slope_probe_dist=SLOPE_PROBE_DIST,
        max_priv_delta=MAX_PRIV_DELTA,
    )


def _disable_target_root_height(cfg, use_noisy: bool = True) -> None:
    """O3: rebuild the reduced-coords goal WITHOUT root height, then re-apply the x_priv redirect.

    Rebuilding replaces the component wholesale, which drops the flat recipe's redirect onto
    ``dof_priv_delta`` -- so the redirect MUST be re-applied afterwards or the actor would observe the
    bare reference instead of the force-displaced goal. ``use_noisy=False`` for the inference path.
    """
    from protomotions.envs.component_factories import mimic_target_poses_reduced_coords_factory

    for key, noisy in _GOAL_KEYS:
        if key not in cfg.observation_components:
            continue
        cfg.observation_components[key] = mimic_target_poses_reduced_coords_factory(
            use_noisy=noisy and use_noisy,
            include_dof_vel=True,
            include_xy_offset=False,
            include_height=False,
        )
    _flat._redirect_mimic_goal_to_x_priv(cfg)


def _add_terrain_priv_obs(cfg, robot_cfg: RobotConfig) -> None:
    """Register the two encoder extrinsics (E1 root height, slope normal) + the decoder-head label.

    All three are PRIVILEGED and clean: they are teacher-only, so DR noise on them buys nothing, and
    extrinsics bypass the running obs-normalizer.
    """
    from protomotions.envs.context_views import EnvContext
    from protomotions.envs.mdp_component import MdpComponent
    from tasks.terrain_force.obs import compute_priv_slope_normal_obs
    from tasks.terrain_mimic.context import TerrainBrace
    from tasks.terrain_mimic.obs import compute_priv_root_height_obs, compute_priv_wb_delta_obs

    cfg.observation_components[_PRIV_ROOT_HEIGHT] = MdpComponent(
        compute_func=compute_priv_root_height_obs,
        dynamic_vars={
            "root_pos": EnvContext.current.root_pos,
            "ground_height": EnvContext.ground_heights,
        },
    )
    cfg.observation_components[_PRIV_SLOPE_NORMAL] = MdpComponent(
        compute_func=compute_priv_slope_normal_obs,
        dynamic_vars={
            "slope_normal": TerrainBrace.slope_normal,
            "anchor_rot": EnvContext.current.anchor_rot,
        },
    )
    # Decoder-head supervised label: the whole-body x_ref_flat -> x_priv_FT delta. Reads x_priv off
    # TerrainBrace, which TerrainForceControl populates with the COMPOSED pose -- so the label carries
    # both terrain conformance and force bracing.
    cfg.observation_components[_RECON_TARGET] = MdpComponent(
        compute_func=compute_priv_wb_delta_obs,
        dynamic_vars={
            "x_priv_bodies": TerrainBrace.x_priv_bodies,
            "x_priv_rot": TerrainBrace.x_priv_rot,
            "ref_body_pos": EnvContext.mimic.ref_state.rigid_body_pos,
            "ref_body_rot": EnvContext.mimic.ref_state.rigid_body_rot,
        },
        static_params={
            "body_ids": _flat._nonanchor_body_ids(robot_cfg),
            "anchor_idx": robot_cfg.anchor_body_index,
        },
    )


def _terrainize_gait_rewards(cfg, robot_cfg: RobotConfig) -> None:
    """Swap the flat-ground swing/stance height-band shaping for the terrain-conforming kernel.

    The stock ``feet_air_time_dense`` measures foot clearance as ABSOLUTE world Z, which on a slope
    reads an uphill-planted foot as floating and a downhill swing foot as dragging. The terrain variant
    subtracts the terrain height under each foot (``TerrainBrace.body_ground_heights``) and reduces to
    the stock kernel on flat ground. The weight the flat recipe chose is carried over unchanged.
    """
    from tasks.terrain_mimic.rewards import feet_air_time_dense_terrain_rew_factory

    existing = cfg.reward_components.get("feet_air_time_dense")
    if existing is None:
        return
    cfg.reward_components["feet_air_time_dense"] = feet_air_time_dense_terrain_rew_factory(
        _foot_body_indices(robot_cfg), weight=existing.static_params.get("weight", -1.0)
    )


def _terrainize_terminations(cfg, robot_cfg: RobotConfig) -> None:
    """Retarget every termination onto x_priv_FT and add the terrain teacher's global-drift pair.

    On a slope the flat terminations are measured against a reference that is not where the robot is
    supposed to be, so they fire on correct behavior (climbing) and miss real falls.
    """
    from tasks.terrain_mimic.rewards import (
        adaptive_anchor_height_error_xpriv_term_factory,
        anchor_ori_error_xpriv_term_factory,
        anchor_pos_error_xpriv_term_factory,
        foot_pos_error_xpriv_term_factory,
    )

    cfg.termination_components["fall"] = adaptive_anchor_height_error_xpriv_term_factory(
        threshold=FALL_THRESHOLD, crouch_threshold=CROUCH_THRESHOLD, crouch_relax=CROUCH_RELAX
    )
    cfg.termination_components["foot_pos_error"] = foot_pos_error_xpriv_term_factory(
        _foot_body_indices(robot_cfg), threshold=FOOT_POS_ERROR_THRESHOLD
    )
    # Global-drift pair, from the terrain teacher (the flat force recipe has neither). Measured against
    # x_priv_FT, so the brace's deliberate torso lean is not charged as drift.
    cfg.termination_components["anchor_pos"] = anchor_pos_error_xpriv_term_factory(threshold=ANCHOR_POS_DRIFT_THRESHOLD)
    cfg.termination_components["anchor_ori"] = anchor_ori_error_xpriv_term_factory(threshold=ANCHOR_ORI_DRIFT_THRESHOLD)


def env_config(robot_cfg: RobotConfig, args: argparse.Namespace):
    """Flat force env VERBATIM, then: conformed reference, O3, terrain priv obs, terrain kernels."""
    cfg = _flat.env_config(robot_cfg, args)
    _swap_hand_force_to_terrain(cfg)
    _disable_target_root_height(cfg)
    _add_terrain_priv_obs(cfg, robot_cfg)
    _terrainize_gait_rewards(cfg, robot_cfg)
    _terrainize_terminations(cfg, robot_cfg)
    return cfg


# ---------------------------------------------------------------------------
# Agent: the rich-obs TERRAIN teacher's two-head RMA agent (encoder + shared trunk + policy head +
# x_priv decoder head, L2C2 leg mask, recon buffering) as the base -- NOT the flat force recipe's,
# which reverts the trunk to a plain concat-MLP and has no encoder to put the heightmap in. The
# force-side agent deltas are then layered on: the keypoint goal + slope normal on the actor side, the
# privileged force channels on the critic side, and the evaluator disable.
# ---------------------------------------------------------------------------
def agent_config(robot_config: RobotConfig, env_config, args: argparse.Namespace):
    cfg = _terrain.agent_config(robot_config, env_config, args)

    actor = cfg.model.actor
    mu = actor.mu_model

    def _append(seq, key):
        if key not in seq:
            seq.append(key)

    # C2 Cartesian hand/head goal -- a DEPLOYABLE actor input carried over from the flat force recipe.
    # It is built from x_priv (hence terrain-free, like the reduced-coords goal) and is anchor-relative,
    # so it stays valid on a slope with no change. It gets NO L2C2 obs_pair: a pure reference-side block
    # carries no sensor noise, and an unpaired key is fed identically to both forward passes.
    # REBOUND, not appended: the terrain base passes its module-level DEPLOY_KEYS list to mu_model BY
    # REFERENCE, so an in-place append would mutate that module's global.
    if _flat.KEYPOINT_GOAL:
        if _flat._KEYPOINT_GOAL_KEY not in mu.in_keys:
            mu.in_keys = [*mu.in_keys, _flat._KEYPOINT_GOAL_KEY]
        _append(actor.in_keys, _flat._KEYPOINT_GOAL_KEY)
        _append(cfg.model.in_keys, _flat._KEYPOINT_GOAL_KEY)

    # Slope normal joins the heightmap + root height in the ENCODER (concat -> z_t), never the trunk:
    # extrinsics bypass the obs normalizer and mu_model.in_keys must stay exactly the deployable set.
    # Rebound rather than appended -- the terrain base hands out its module-level list by reference, so
    # an in-place append would mutate that module's global.
    if _PRIV_SLOPE_NORMAL not in mu.extrinsics_keys:
        mu.extrinsics_keys = [*mu.extrinsics_keys, _PRIV_SLOPE_NORMAL]
    # On the actor in_keys so L2C2's clean re-run can re-run the encoder, and on the model in_keys so it
    # is collected into the rollout batch.
    _append(actor.in_keys, _PRIV_SLOPE_NORMAL)
    _append(cfg.model.in_keys, _PRIV_SLOPE_NORMAL)

    # Asymmetric value function: the critic sees the full privileged state (x_priv arm rows, the contact
    # stiffness/damping, BOTH clean force channels, and the terrain extrinsics) at zero deploy cost.
    for key in _CRITIC_EXTRA_KEYS:
        _append(cfg.model.critic.in_keys, key)
        _append(cfg.model.in_keys, key)

    # HARD-DISABLE ALL EVALUATION, exactly as the flat force recipe does and for the same reason: the
    # image fires a forced eval on every checkpoint LOAD (not just on the periodic cadence), that eval
    # runs the full motion library -- irrelevant to a force specialist -- and crashes on non-finite
    # rewards from out-of-distribution blow-ups. Emptying evaluation_components early-returns
    # BaseEvaluator.evaluate() and so covers the periodic path AND every restart.
    cfg.evaluator.eval_metrics_every = 100_000_000
    cfg.evaluator.evaluation_components = {}

    # L2C2 (lambda 1.0, 12 leg dims masked, lambda rescaled 17/29) and the actor lr (2e-5) already match
    # the flat force recipe -- the terrain base sets both -- so there is nothing to re-apply. Likewise
    # the arm-DoF logstd: the terrain base initializes actor_logstd at the mimic's -2.9 globally, which
    # is the value the flat recipe overrides the arm dims TO, so the override would be a no-op.
    return cfg


# ---------------------------------------------------------------------------
# Inference. env_config is NOT re-run, so every env mutation above must be re-applied here or the obs
# assembly is short a key / the control is the flat one. The flat recipe's own overrides run first
# (they re-assert the force envelope + endpoint K_v + goal redirect), and O3 is re-applied AFTER them
# because the rich-obs mimic's inference path puts include_height back.
# ---------------------------------------------------------------------------
def apply_inference_overrides(
    robot_cfg: RobotConfig,
    simulator_cfg: SimulatorConfig,
    env_cfg,
    agent_cfg,
    terrain_cfg,
    motion_lib_cfg,
    scene_lib_cfg,
    args: argparse.Namespace,
):
    result = _flat.apply_inference_overrides(
        robot_cfg, simulator_cfg, env_cfg, agent_cfg, terrain_cfg, motion_lib_cfg, scene_lib_cfg, args
    )
    _swap_hand_force_to_terrain(env_cfg)
    # Clean (noise is off at inference) AND height-free -- the contract the exported actor was fit on.
    _disable_target_root_height(env_cfg, use_noisy=False)
    _add_terrain_priv_obs(env_cfg, robot_cfg)
    _terrainize_gait_rewards(env_cfg, robot_cfg)
    # Terminations are cleared for inference by the base; the reward/termination retarget is inert here,
    # but x_priv_FT stays well-defined because the control still runs both IKs.
    if env_cfg.termination_components:
        _terrainize_terminations(env_cfg, robot_cfg)
    if os.environ.get("HAND_FORCE_VIA_SPRING", "0").lower() in ("1", "true", "yes"):
        hf = getattr(env_cfg, "control_components", {}).get("hand_force")
        if hf is not None and hasattr(hf, "constant_force_via_spring"):
            hf.constant_force_via_spring = True
    return result
