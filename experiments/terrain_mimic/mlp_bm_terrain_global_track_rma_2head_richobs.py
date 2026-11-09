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
"""Rich-observation terrain teacher with gait and upper-body tracking.

Extends the two-head terrain builder with eight-frame history, dense future
targets, contact-aware rewards, and stock-gain domain randomization."""

import argparse
from typing import List

import torch
from protomotions.envs.base_env.config import EnvConfig
from protomotions.robot_configs.base import RobotConfig

from experiments.terrain_mimic import mlp_bm_terrain_global_track_rma_2head as _base


# State-history depth shared by O1 (proprio history) and O5 (action history).
HISTORY_STEPS = 8
# Longer, denser, POSITIVE-only future horizon (O4).
FUTURE_STEPS = [1, 2, 3, 4, 8, 12, 16, 20]
# Proprio-history obs keys (O1): noisy for the actor, clean as its L2C2 partner.
_HIST_OBS = "noisy_historical_reduced_coords_obs"
_HIST_OBS_CLEAN = "clean_historical_reduced_coords_obs"
# E1: extra privileged channel for the RMA encoder -- root height above the local terrain surface.
_PRIV_ROOT_HEIGHT = "priv_root_height"

# --- L2C2 LOWER-BODY EXCLUSION (output-side split; ported from force_comp/mlp_bm_forcecomp_richobs_
# stockgains.py). L2C2 bounds d(mu)/d(obs) with ONE scalar over all 29 action dims, but a gait is a
# LIMIT CYCLE -- a sharp action change across a contact transition -- which is exactly the sensitivity
# the bound penalizes, so it lands on the legs as damping. That is worse HERE than on flat ground: the
# whole point of x_priv is that the legs RECONFIGURE to re-plant the clip on the slope, so the leg
# action must change sharply with terrain-driven obs, and a uniform lambda=1.0 damps precisely the
# response the reward is paying for. The 12 leg DOFs are zeroed and lambda is rescaled by
# n_kept/n_total (1.0 -> 0.58621) so per-dim pressure on the remaining 17 (waist + arm) dims is
# UNCHANGED -- without that rescale the weighted mean would silently concentrate the full lambda on
# the arms, working against the w=2.0 upper-body pin.
#
# NEEDS THE PROTOMOTIONS IMAGE THAT CARRIES action_weights (>= 93f47b6). L2C2Config is a plain
# dataclass, so on an older build the assignment would quietly create an attribute nothing reads --
# leaving L2C2 unmasked at the rescaled (weaker) lambda, worse than either intended state. Guarded
# at config time in agent_config.
L2C2_EXCLUDE_LOWER_BODY = True
_LEG_DOF_PATTERNS = ("hip", "knee", "ankle")  # the 12 leg DOFs exempted from the Lipschitz bound


# Base terrain x_priv RMA two-head teacher (terrain config, TerrainMimicControl + x_priv IK, whole-body
# x_priv rewards/terminations, two-head extrinsics actor + priv_wb_delta decoder, DR).

# Pass-throughs -- terrain / scene / motion / robot+sim unchanged from the base terrain teacher.
terrain_config = _base.terrain_config
scene_lib_config = _base.scene_lib_config
motion_lib_config = _base.motion_lib_config
configure_robot_and_simulator = _base.configure_robot_and_simulator


# --------------------------------------------------------------------------- body/dof helpers
def _body_indices(robot_cfg: RobotConfig, wanted: List[str]) -> torch.Tensor:
    names = robot_cfg.kinematic_info.body_names
    lookup = {n: i for i, n in enumerate(names)}
    idx = [lookup[n] for n in wanted if n in lookup]
    if not idx:
        raise ValueError(f"None of {wanted} found in body_names: {names}")
    return torch.tensor(idx, dtype=torch.long)


def _dof_indices(robot_cfg: RobotConfig, substr: str) -> torch.Tensor:
    names = robot_cfg.kinematic_info.dof_names
    idx = [i for i, n in enumerate(names) if substr in n]
    if not idx:
        raise ValueError(f"No DOFs matching {substr!r} in dof_names: {names}")
    return torch.tensor(idx, dtype=torch.long)


def _foot_body_names(robot_cfg: RobotConfig) -> List[str]:
    names = robot_cfg.kinematic_info.body_names
    feet = [n for n in names if "ankle_roll" in n] or [n for n in names if "foot" in n]
    if not feet:
        raise ValueError(f"No foot bodies (ankle_roll / foot) in body_names: {names}")
    return feet


def _upper_track_body_names(robot_cfg: RobotConfig) -> List[str]:
    """SONIC VR 3-point tracking set: torso + both wrists."""
    names = robot_cfg.kinematic_info.body_names
    torso = "torso_link" if "torso_link" in names else names[0]
    wrists = [n for n in names if "wrist_yaw" in n] or [n for n in names if "wrist" in n]
    return [torso, *wrists]


def _shake_body_names(robot_cfg: RobotConfig) -> List[str]:
    """Anti-shake set: head + wrists (the light, jitter-prone distal bodies)."""
    names = robot_cfg.kinematic_info.body_names
    head = [n for n in names if "head" in n]
    wrists = [n for n in names if "wrist" in n]
    return head + wrists


def env_config(robot_cfg: RobotConfig, args: argparse.Namespace) -> EnvConfig:
    """Base terrain env, then the rich-obs (O1/O3/O4/O5) + gait/upper-body rewards + T1/T2."""
    from protomotions.envs.component_factories import (
        contact_force_change_rew_factory,
        contact_match_rew_factory,
        historical_reduced_coords_obs_factory,
        mimic_target_poses_reduced_coords_factory,
        pow_rew_factory,
        previous_actions_factory,
    )
    from protomotions.envs.context_views import EnvContext
    from protomotions.envs.mdp_component import MdpComponent
    from tasks.common.gait_rewards import (
        foot_slip_rew_factory,
        joint_vel_tracking_rew_factory,
        root_ang_vel_tracking_rew_factory,
        root_lin_vel_tracking_rew_factory,
    )
    from tasks.common.smoothness_rewards import anti_shake_ang_vel_rew_factory, joint_acc_rew_factory
    from tasks.terrain_mimic.obs import compute_priv_root_height_obs
    from tasks.terrain_mimic.rewards import (
        adaptive_anchor_height_error_xpriv_term_factory,
        feet_air_time_dense_terrain_rew_factory,
        foot_pos_error_xpriv_term_factory,
        relative_body_pos_subset_xpriv_rew_factory,
    )

    env_cfg = _base.env_config(robot_cfg, args)

    foot_bodies = _body_indices(robot_cfg, _foot_body_names(robot_cfg))
    upper_bodies = _body_indices(robot_cfg, _upper_track_body_names(robot_cfg))
    shake_bodies = _body_indices(robot_cfg, _shake_body_names(robot_cfg))
    ankle_dofs = _dof_indices(robot_cfg, "ankle")
    root_body = _body_indices(robot_cfg, ["pelvis"])

    # -- OBS ---------------------------------------------------------------------------------------
    # O1 + O5: deepen the shared state-history buffer.
    env_cfg.num_state_history_steps = HISTORY_STEPS
    # O1: proprioceptive history for the actor (noisy) + its clean L2C2 partner.
    env_cfg.observation_components[_HIST_OBS] = historical_reduced_coords_obs_factory(use_noisy=True)
    env_cfg.observation_components[_HIST_OBS_CLEAN] = historical_reduced_coords_obs_factory(use_noisy=False)
    # O5: action history 1 -> 8 (existing key; content change).
    env_cfg.observation_components["historical_previous_processed_actions"] = previous_actions_factory(
        history_steps=HISTORY_STEPS, processed=True
    )
    # O3 DISABLED: keep target root height OUT of the actor reference. It is the actor's only absolute
    # world-Z signal, but the robot never observes its own absolute Z, so on a slope a flat VR
    # reference height becomes a stale flat-ground target that fights the climb (robot sinks / falls).
    # Rebuilt height-free (both noisy + clean so dims stay matched).
    for key, noisy in (
        ("noisy_mimic_reduced_coords_target_poses", True),
        ("clean_mimic_reduced_coords_target_poses", False),
    ):
        env_cfg.observation_components[key] = mimic_target_poses_reduced_coords_factory(
            use_noisy=noisy, include_dof_vel=True, include_xy_offset=False, include_height=False
        )
    # O4: longer/denser future horizon on the terrain mimic control.
    env_cfg.control_components["mimic"].future_steps = list(FUTURE_STEPS)
    # E1: root height above the LOCAL terrain -- a privileged encoder input, NOT a trunk input. O3
    # deliberately keeps absolute Z out of the actor's reference, so this reaches the policy only
    # through the latent z_t. Clean (not noisy): it is privileged, so DR noise buys nothing here.
    env_cfg.observation_components[_PRIV_ROOT_HEIGHT] = MdpComponent(
        compute_func=compute_priv_root_height_obs,
        dynamic_vars={
            "root_pos": EnvContext.current.root_pos,
            "ground_height": EnvContext.ground_heights,
        },
    )

    # -- REWARDS -----------------------------------------------------------------------------------
    # Upper-body fix: tight UNIFORM pin on torso + wrists (SONIC parity, w=2.0), retargeted to x_priv.
    env_cfg.reward_components["upper_body_track"] = relative_body_pos_subset_xpriv_rew_factory(
        upper_bodies, weight=2.0, sigma=0.1
    )
    # R1: joint (DOF) velocity tracking -> lively arms/swing (joint-space; ref dof_vel).
    env_cfg.reward_components["joint_vel"] = joint_vel_tracking_rew_factory(weight=0.5, sigma=3.0)
    # Tight foot pin on the x_priv (slope-conformed) feet.
    env_cfg.reward_components["feet_pos"] = relative_body_pos_subset_xpriv_rew_factory(
        foot_bodies, weight=0.5, sigma=0.15
    )
    # Gait-quality (terrain-agnostic): contact schedule, stance slip, effort/force/accel smoothness.
    env_cfg.reward_components["contact_match"] = contact_match_rew_factory(weight=-0.5)
    env_cfg.reward_components["foot_slip"] = foot_slip_rew_factory(foot_bodies, weight=-0.75)
    env_cfg.reward_components["pow"] = pow_rew_factory(weight=-1e-5)
    env_cfg.reward_components["contact_force_change"] = contact_force_change_rew_factory(weight=-1e-4)
    env_cfg.reward_components["feet_acc"] = joint_acc_rew_factory(ankle_dofs, weight=-1e-6)
    env_cfg.reward_components["anti_shake_ang_vel"] = anti_shake_ang_vel_rew_factory(
        shake_bodies, weight=-5e-3, deadzone=1.5
    )
    # Dedicated root-velocity tracking (bounds root drift; steadies the base).
    env_cfg.reward_components["root_lin_vel"] = root_lin_vel_tracking_rew_factory(root_body, weight=1.0, sigma=1.0)
    env_cfg.reward_components["root_ang_vel"] = root_ang_vel_tracking_rew_factory(root_body, weight=1.0, sigma=3.14)
    # TERRAIN-AWARE swing/stance shaping (HEFT feet_air_time_ref_dense, terrain-conforming): foot
    # clearance measured ABOVE THE LOCAL SLOPE SURFACE (foot Z minus the terrain height under the foot,
    # via TerrainBrace.body_ground_heights) so the bands stay valid on slopes -- anti-drag in swing,
    # anti-float in stance. On flat ground this reduces to the stock feet_air_time_dense.
    env_cfg.reward_components["feet_air_time_dense"] = feet_air_time_dense_terrain_rew_factory(foot_bodies, weight=-1.0)

    # -- TERMINATIONS ------------------------------------------------------------------------------
    # T1: replace the fixed x_priv fall with the crouch-aware adaptive version (same "fall" key).
    env_cfg.termination_components["fall"] = adaptive_anchor_height_error_xpriv_term_factory(
        threshold=0.25, crouch_threshold=0.5, crouch_relax=0.25
    )
    # T2: generous foot-placement error on the x_priv (slope-conformed) feet.
    env_cfg.termination_components["foot_pos_error"] = foot_pos_error_xpriv_term_factory(foot_bodies, threshold=0.35)

    return env_cfg


def agent_config(robot_config: RobotConfig, env_config: EnvConfig, args: argparse.Namespace):
    """Base terrain two-head PPO, then wire the O1 proprio-history obs into the actor trunk + L2C2."""
    cfg = _base.agent_config(robot_config, env_config, args)

    # O1 is a NEW actor input -> register it on the two-head trunk (mu_model.in_keys = DEPLOY_KEYS),
    # the actor in_keys (so L2C2's clean re-run finds it), and the model in_keys (noisy + clean).
    if _HIST_OBS not in cfg.model.actor.in_keys:
        cfg.model.actor.in_keys.append(_HIST_OBS)
    if _HIST_OBS not in cfg.model.actor.mu_model.in_keys:
        cfg.model.actor.mu_model.in_keys.append(_HIST_OBS)
    for key in (_HIST_OBS, _HIST_OBS_CLEAN):
        if key not in cfg.model.in_keys:
            cfg.model.in_keys.append(key)
    # L2C2 regularizes the noisy proprio history against its clean counterpart.
    cfg.l2c2.obs_pairs[_HIST_OBS] = _HIST_OBS_CLEAN

    # E1: extend the RMA extrinsics with the root height above local terrain. It joins the heightmap
    # in the encoder (concat -> z_t), NOT mu_model.in_keys -- extrinsics bypass the running obs
    # normalizer, and the trunk must keep taking exactly DEPLOY_KEYS. The encoder is LazyLinear, so
    # its first layer widens 256 -> 257 on its own. Also on the actor in_keys so L2C2's clean re-run
    # of the actor finds it, and on the model in_keys so it is collected into the rollout batch.
    # Rebound, not appended: the base passes its module-level EXTRINSICS_KEYS list by reference, so
    # an in-place append would mutate the base module's global.
    if _PRIV_ROOT_HEIGHT not in cfg.model.actor.mu_model.extrinsics_keys:
        cfg.model.actor.mu_model.extrinsics_keys = [*cfg.model.actor.mu_model.extrinsics_keys, _PRIV_ROOT_HEIGHT]
    if _PRIV_ROOT_HEIGHT not in cfg.model.actor.in_keys:
        cfg.model.actor.in_keys.append(_PRIV_ROOT_HEIGHT)
    if _PRIV_ROOT_HEIGHT not in cfg.model.in_keys:
        cfg.model.in_keys.append(_PRIV_ROOT_HEIGHT)

    # Lower-body exemption (see the L2C2_EXCLUDE_LOWER_BODY block). Applied last, so it rescales
    # whatever lambda this recipe ended up with. The output distance is measured on mean_action, so
    # the weights are per-DOF and the two-head decoder output is not involved.
    if L2C2_EXCLUDE_LOWER_BODY and cfg.l2c2.enabled:
        import dataclasses

        assert "action_weights" in {f.name for f in dataclasses.fields(cfg.l2c2)}, (
            "cfg.l2c2 has no 'action_weights' field: this ProtoMotions image predates the "
            "per-action-dim L2C2 mask. Rebuild the image (bump PROTOMOTIONS_REF in "
            "docker/Dockerfile_protomotions) or set L2C2_EXCLUDE_LOWER_BODY = False."
        )
        dof_names = robot_config.kinematic_info.dof_names
        weights = [0.0 if any(p in n for p in _LEG_DOF_PATTERNS) else 1.0 for n in dof_names]
        n_kept = int(sum(weights))
        assert n_kept, "L2C2 lower-body mask zeroed every action dim"
        cfg.l2c2.action_weights = weights
        cfg.l2c2.lambda_l2c2 = cfg.l2c2.lambda_l2c2 * n_kept / len(weights)

    return cfg


def apply_inference_overrides(
    robot_cfg,
    simulator_cfg,
    env_cfg,
    agent_cfg,
    terrain_cfg,
    motion_lib_cfg,
    scene_lib_cfg,
    args: argparse.Namespace,
):
    """Base terrain inference overrides, then re-apply O3 (height-free target poses) and O1 (clean history)."""
    from protomotions.envs.component_factories import (
        historical_reduced_coords_obs_factory,
        mimic_target_poses_reduced_coords_factory,
    )

    _base.apply_inference_overrides(
        robot_cfg, simulator_cfg, env_cfg, agent_cfg, terrain_cfg, motion_lib_cfg, scene_lib_cfg, args
    )

    # O3 DISABLED: keep the actor target poses height-free at inference too (matches the trained/
    # exported actor). The base swap already rebuilds them without height; re-applied here explicitly
    # so the inference contract stays pinned regardless of base changes.
    env_cfg.observation_components["noisy_mimic_reduced_coords_target_poses"] = (
        mimic_target_poses_reduced_coords_factory(
            use_noisy=False, include_dof_vel=True, include_xy_offset=False, include_height=False
        )
    )
    # O1: use the clean proprio history at inference (the key the actor consumes); drop its L2C2 partner.
    env_cfg.observation_components[_HIST_OBS] = historical_reduced_coords_obs_factory(use_noisy=False)
    env_cfg.observation_components.pop(_HIST_OBS_CLEAN, None)
