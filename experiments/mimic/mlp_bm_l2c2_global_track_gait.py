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
"""Add reference-contact gait tracking to the feet-acceleration recipe."""

import argparse
from typing import List

import torch
from protomotions.envs.base_env.config import EnvConfig
from protomotions.robot_configs.base import RobotConfig

from experiments.mimic import mlp_bm_l2c2_global_track_feetacc as _feet


# Feetacc base: carries the whole base recipe + SONIC smoothness terms + 5-step history, and the
# name->index helpers we reuse.


# ---------------------------------------------------------------------------
# Pass-throughs -- identical to the feetacc experiment (which itself delegates the unchanged
# parts to the shared global-track base): terrain / scene / motion configs, robot+sim setup,
# agent config, and inference overrides. Only env_config is extended below.
# ---------------------------------------------------------------------------
terrain_config = _feet.terrain_config
scene_lib_config = _feet.scene_lib_config
motion_lib_config = _feet.motion_lib_config
configure_robot_and_simulator = _feet.configure_robot_and_simulator
agent_config = _feet.agent_config
apply_inference_overrides = _feet.apply_inference_overrides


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
    """G1 foot bodies (the ankle_roll links); fall back to any body named *foot*."""
    names = robot_cfg.kinematic_info.body_names
    feet = [n for n in names if "ankle_roll" in n] or [n for n in names if "foot" in n]
    if not feet:
        raise ValueError(f"No foot bodies (ankle_roll / foot) found in body_names: {names}")
    return feet


def env_config(robot_cfg: RobotConfig, args: argparse.Namespace) -> EnvConfig:
    """Feetacc env (base + SONIC smoothness + 5-step history), then the gait-quality terms."""
    from protomotions.envs.component_factories import (
        contact_force_change_rew_factory,
        contact_match_rew_factory,
        pow_rew_factory,
    )
    from tasks.common.gait_rewards import (
        feet_air_time_dense_rew_factory,
        foot_slip_rew_factory,
        root_ang_vel_tracking_rew_factory,
        root_lin_vel_tracking_rew_factory,
    )
    from tasks.common.smoothness_rewards import (
        joint_acc_rew_factory,
        relative_body_pos_subset_rew_factory,
    )

    env_cfg = _feet.env_config(robot_cfg, args)

    foot_bodies = _body_indices(robot_cfg, _foot_body_names(robot_cfg))
    ankle_dofs = _dof_indices(robot_cfg, "ankle")
    root_body = _body_indices(robot_cfg, ["pelvis"])

    # 1) Contact-schedule matching (HEFTY, pro-stepping): track the reference foot contact
    #    pattern. Aligned with the mimic objective, so weighting it up sharpens gait timing.
    env_cfg.reward_components["contact_match"] = contact_match_rew_factory(weight=-0.5)
    # 2) Foot slip (stance-gated): no skating of the planted foot; zero during swing.
    env_cfg.reward_components["foot_slip"] = foot_slip_rew_factory(foot_bodies, weight=-0.75)
    # 3) Dense foot-height-band shaping (HEFT feet_air_time_ref_dense): anti-DRAG during swing
    #    (lift the foot to clear) + anti-FLOAT during stance (keep it planted), gated on agreement
    #    with the reference contact schedule; mismatch takes the flat max penalty so the gradient
    #    is monotone toward "match the ref, then clear/plant". This is the swing-clearance term the
    #    other gait rewards lacked. CALIBRATION: contact_h_low (0.10 m) must stay ABOVE the planted
    #    ankle_roll_link height or stance gets a constant cost (the swing-suppression trap) --
    #    defaults target the G1 foot; measure and adjust if needed.
    env_cfg.reward_components["feet_air_time_dense"] = feet_air_time_dense_rew_factory(foot_bodies, weight=-1.0)
    # 4) Joint power (MILD): energy-efficient, less flaily motion; kept small so it doesn't
    #    discourage the dynamic leg swings a natural gait needs.
    env_cfg.reward_components["pow"] = pow_rew_factory(weight=-1e-5)

    # ------------------------------------------------------------------------------------------
    # STANDSTILL STABILIZERS (Option A) -- re-introduce the three foot-stabilizing terms from the
    # 20260714_222200 feetacc recipe (g1_wbc6) that let the robot HOLD A STANDSTILL under explicit
    # PD (robojudo / real). The current feetacc file removed feet_pos + contact_force_change and cut
    # feet_acc 10x to un-stiffen the gait; that recovered smooth walking in MuJoCo's implicit PD but
    # lost standstill stability under explicit PD (no swing to mask stance-foot micro-oscillation).
    #
    # These are re-added LIGHTER than the 07-14 values, because this experiment already handles swing
    # separately (foot_slip is stance-gated; feet_air_time_dense shapes swing clearance), so a milder
    # foot pin buys stance stability without re-triggering the rigid-gait / swing-suppression trap.
    # If a standstill still drifts under explicit PD, step these up toward the 07-14 values
    # (feet_pos weight 1.0 / sigma 0.1, feet_acc -2.5e-6); if gaits stiffen up again, step them down.

    # 5) Tight foot-position pin (07-14: weight 1.0, sigma 0.1) -- re-added at HALF weight, looser
    #    sigma so stance feet track the reference (anti-drift at standstill) without a hard per-step
    #    cost that damps swing. foot_bodies are the ankle_roll links (same set foot_slip uses).
    env_cfg.reward_components["feet_pos"] = relative_body_pos_subset_rew_factory(foot_bodies, weight=0.5, sigma=0.15)
    # 6) Contact-force-change penalty (07-14 value) -- smooths stance contact forces; explicit PD
    #    does not damp the force spikes that implicit PD absorbs, so this directly targets the
    #    stance-foot oscillation that topples a standstill on real.
    env_cfg.reward_components["contact_force_change"] = contact_force_change_rew_factory(weight=-1e-4)
    # 7) Ankle joint-acceleration penalty -- bump the inherited feetacc term from -2.5e-7 back toward
    #    the 07-14 -2.5e-6 (kept at -1e-6, ~mid), damping the ankle oscillation explicit PD amplifies.
    env_cfg.reward_components["feet_acc"] = joint_acc_rew_factory(ankle_dofs, weight=-1e-6)

    # ------------------------------------------------------------------------------------------
    # DEDICATED ROOT-VELOCITY TRACKING (HEFT root_vel_tracking / root_ang_vel_tracking).
    # The inherited base already has body_lin_vel / body_ang_vel, but region-weighted over ALL
    # tracked bodies -- the root/pelvis is only one contributor averaged in with the limbs. HEFT
    # additionally pins the ROOT velocity in its own right (same exp-Gaussian form, restricted to the
    # pelvis). This bounds root drift for global tracking and steadies the base at a standstill (a
    # non-zero root velocity is a leading indicator of the topple explicit PD amplifies). Weights
    # follow HEFT (1.0); these DELIBERATELY overlap the region-weighted body-vel terms (HEFT likewise
    # runs both a root and a per-keypoint velocity term). Tune down if the base tracks too stiffly.
    # sigma: lin 1.0, ang 3.14 -- matches this recipe's body_lin_vel/body_ang_vel (HEFT uses ang 3.0).
    env_cfg.reward_components["root_lin_vel"] = root_lin_vel_tracking_rew_factory(root_body, weight=1.0, sigma=1.0)
    env_cfg.reward_components["root_ang_vel"] = root_ang_vel_tracking_rew_factory(root_body, weight=1.0, sigma=3.14)

    return env_cfg
