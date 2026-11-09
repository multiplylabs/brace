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
"""Add proprioception/action histories and dense future goals to the gait tracker.

The rich_obs layout is shared by both BRACE teachers; inference switches noisy
observations to their clean counterparts without changing model input widths."""

import argparse

from protomotions.envs.base_env.config import EnvConfig
from protomotions.robot_configs.base import RobotConfig

from experiments.mimic import mlp_bm_l2c2_global_track_gait as _gait


# State-history depth: proprio-history depth (O1) and action-history length (O5) share the buffer.
HISTORY_STEPS = 8
# Longer, denser, POSITIVE-only future horizon (O4).
FUTURE_STEPS = [1, 2, 3, 4, 8, 12, 16, 20]
# New proprio-history obs keys (O1) -- noisy for the actor, clean as its L2C2 partner.
_HIST_OBS = "noisy_historical_reduced_coords_obs"
_HIST_OBS_CLEAN = "clean_historical_reduced_coords_obs"


# Gait base: base recipe + SONIC smoothness + gait-quality + standstill + root-velocity tracking,
# plus the name->index helpers (``_body_indices`` / ``_foot_body_names``) we reuse for T2.


# ---------------------------------------------------------------------------
# Pass-throughs -- unchanged from the gait recipe (which delegates to the shared base).
# ---------------------------------------------------------------------------
terrain_config = _gait.terrain_config
scene_lib_config = _gait.scene_lib_config
motion_lib_config = _gait.motion_lib_config
configure_robot_and_simulator = _gait.configure_robot_and_simulator


def env_config(robot_cfg: RobotConfig, args: argparse.Namespace) -> EnvConfig:
    """Gait env, then the richer-obs (O1/O3/O4/O5), joint-vel reward (R1), and termination (T1/T2) changes."""
    from protomotions.envs.component_factories import (
        historical_reduced_coords_obs_factory,
        mimic_target_poses_reduced_coords_factory,
        previous_actions_factory,
    )
    from tasks.common.adaptive_terminations import (
        adaptive_anchor_height_error_term_factory,
        foot_pos_error_term_factory,
    )
    from tasks.common.gait_rewards import joint_vel_tracking_rew_factory

    env_cfg = _gait.env_config(robot_cfg, args)

    # O1 + O5: deepen the state-history buffer (proprio-history depth AND action-history length).
    env_cfg.num_state_history_steps = HISTORY_STEPS

    # O1: proprioceptive history for the actor (noisy) + its clean L2C2 partner.
    env_cfg.observation_components[_HIST_OBS] = historical_reduced_coords_obs_factory(use_noisy=True)
    env_cfg.observation_components[_HIST_OBS_CLEAN] = historical_reduced_coords_obs_factory(use_noisy=False)

    # O5: action history 5 -> 8 (existing key; content change).
    env_cfg.observation_components["historical_previous_processed_actions"] = previous_actions_factory(
        history_steps=HISTORY_STEPS, processed=True
    )

    # O3: add target root height to the actor reference (existing keys; content change). Both the
    # noisy actor obs and its clean L2C2 partner get include_height so their dims stay matched.
    env_cfg.observation_components["noisy_mimic_reduced_coords_target_poses"] = (
        mimic_target_poses_reduced_coords_factory(
            use_noisy=True, include_dof_vel=True, include_xy_offset=False, include_height=True
        )
    )
    env_cfg.observation_components["clean_mimic_reduced_coords_target_poses"] = (
        mimic_target_poses_reduced_coords_factory(
            use_noisy=False, include_dof_vel=True, include_xy_offset=False, include_height=True
        )
    )

    # O4: longer, denser, positive-only future horizon.
    env_cfg.control_components["mimic"].future_steps = list(FUTURE_STEPS)

    # R1: joint (DOF) velocity tracking (complements the Cartesian body/root velocity terms).
    env_cfg.reward_components["joint_vel"] = joint_vel_tracking_rew_factory(weight=0.5, sigma=3.0)

    # T1: replace the fixed fall (root height-error) with the crouch-aware adaptive version (same
    # "fall" key -> single height term, no conflict).
    env_cfg.termination_components["fall"] = adaptive_anchor_height_error_term_factory(
        threshold=0.25, crouch_threshold=0.5, crouch_relax=0.25
    )

    # T2: generous foot-placement-error termination (feet = the ankle_roll links, same set the gait
    # rewards use).
    foot_bodies = _gait._body_indices(robot_cfg, _gait._foot_body_names(robot_cfg))  # noqa: SLF001
    env_cfg.termination_components["foot_pos_error"] = foot_pos_error_term_factory(foot_bodies, threshold=0.35)

    return env_cfg


def agent_config(robot_config: RobotConfig, env_config: EnvConfig, args):
    """Gait/base agent config, plus the proprio-history obs wired into the actor + L2C2 (O1).

    O1 adds a NEW actor input key, so it must be registered on the actor (both ``in_keys`` and the
    concat mu_model), exposed on the model, and paired noisy<->clean for L2C2. O3/O5 only change the
    CONTENT of existing keys, so they need no agent-config change. Done by mutating the base config
    in place (list append / dict insert) rather than reconstructing it.
    """
    cfg = _gait.agent_config(robot_config, env_config, args)

    # Actor consumes the noisy proprio history (trunk in_keys + concat model in_keys).
    if _HIST_OBS not in cfg.model.actor.in_keys:
        cfg.model.actor.in_keys.append(_HIST_OBS)
    if _HIST_OBS not in cfg.model.actor.mu_model.in_keys:
        cfg.model.actor.mu_model.in_keys.append(_HIST_OBS)

    # The model must expose both the noisy input and its clean L2C2 partner.
    for key in (_HIST_OBS, _HIST_OBS_CLEAN):
        if key not in cfg.model.in_keys:
            cfg.model.in_keys.append(key)

    # L2C2 regularizes the noisy proprio history against its clean counterpart. Note: l2c2 lives
    # on the top-level PPOAgentConfig (``cfg``), not on ``cfg.model``.
    cfg.l2c2.obs_pairs[_HIST_OBS] = _HIST_OBS_CLEAN

    # DISABLE periodic evaluation. The image's PM (b48e6cf) sizes the eval metric buffers by the
    # FULL motion library (30183) regardless of num_eval_motions (the subset-sizing fix is PM
    # 31b59ea, one commit newer than the image), so eval always allocates ~7 GB/field of
    # full-library buffers and OOMs at 8192-env training. eval_metrics_every=None skips the periodic
    # eval entirely (training runs fine -- only eval OOMs). NOTE: a RESUME still fires ONE eval on
    # checkpoint load (agent.just_loaded_checkpoint_should_evaluate), which this flag cannot gate;
    # start a FRESH run to avoid that, or keep NUM_ENVS low enough that the single on-load eval fits.
    cfg.evaluator.eval_metrics_every = None

    return cfg


def apply_inference_overrides(
    robot_cfg,
    simulator_cfg,
    env_cfg,
    agent_cfg,
    terrain_cfg,
    motion_lib_cfg,
    scene_lib_cfg,
    args,
):
    """Inference/export overrides: base behavior, then re-apply O3 height + handle O1 history.

    The base override swaps the actor obs to clean (no-noise) and drops the clean L2C2 partners,
    but (a) it rebuilds ``noisy_mimic_reduced_coords_target_poses`` WITHOUT ``include_height`` --
    which would silently drop the O3 channel and mismatch the trained/exported actor -- and (b) it
    doesn't know about the O1 proprio-history obs. Fix both here so inference/export match training.

    Signature MUST match the caller (``apply_all_inference_overrides``), which passes 8 positional
    args starting with ``robot_cfg`` -- a wrong arity here raises and is SILENTLY swallowed (only a
    warning), leaving the frozen inference config on noisy context paths that the ONNX exporter's
    mock can't resolve.
    """
    from protomotions.envs.component_factories import (
        historical_reduced_coords_obs_factory,
        mimic_target_poses_reduced_coords_factory,
    )

    result = _gait.apply_inference_overrides(
        robot_cfg, simulator_cfg, env_cfg, agent_cfg, terrain_cfg, motion_lib_cfg, scene_lib_cfg, args
    )

    # O3: re-apply include_height that the base swap dropped (keep the actor's reference dims).
    env_cfg.observation_components["noisy_mimic_reduced_coords_target_poses"] = (
        mimic_target_poses_reduced_coords_factory(
            use_noisy=False, include_dof_vel=True, include_xy_offset=False, include_height=True
        )
    )

    # O1: use the clean (no-noise) proprio history at inference (same key the actor consumes), and
    # drop its L2C2-only clean partner.
    env_cfg.observation_components[_HIST_OBS] = historical_reduced_coords_obs_factory(use_noisy=False)
    env_cfg.observation_components.pop(_HIST_OBS_CLEAN, None)

    return result
