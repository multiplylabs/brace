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
"""Add feet acceleration and upper-body smoothness to the motion tracker."""

import argparse
from typing import List

import torch
from protomotions.components.motion_lib import MotionLibConfig
from protomotions.components.scene_lib import SceneLibConfig
from protomotions.components.terrains.config import TerrainConfig
from protomotions.envs.base_env.config import EnvConfig
from protomotions.robot_configs.base import RobotConfig
from protomotions.simulator.base_simulator.config import SimulatorConfig

from experiments.mimic import mlp_bm_l2c2_global_track as _base


# ---------------------------------------------------------------------------
# Index resolution helpers (names -> indices for the reward subsets).
# ---------------------------------------------------------------------------
def _dof_indices(robot_cfg: RobotConfig, substr: str) -> torch.Tensor:
    names = robot_cfg.kinematic_info.dof_names
    idx = [i for i, n in enumerate(names) if substr in n]
    if not idx:
        raise ValueError(f"No DOFs matching {substr!r} in dof_names: {names}")
    return torch.tensor(idx, dtype=torch.long)


def _body_indices(robot_cfg: RobotConfig, wanted: List[str]) -> torch.Tensor:
    names = robot_cfg.kinematic_info.body_names
    lookup = {n: i for i, n in enumerate(names)}
    idx = [lookup[n] for n in wanted if n in lookup]
    if not idx:
        raise ValueError(f"None of {wanted} found in body_names: {names}")
    return torch.tensor(idx, dtype=torch.long)


def _shake_body_names(robot_cfg: RobotConfig) -> List[str]:
    head = list(robot_cfg.common_naming_to_robot_body_names.get("head_body_name", ["head"]))
    wrists = [n for n in robot_cfg.kinematic_info.body_names if "wrist" in n]
    return head + wrists


def _upper_track_body_names(robot_cfg: RobotConfig) -> List[str]:
    """SONIC VR 3-point tracking set: torso + both wrists."""
    names = robot_cfg.kinematic_info.body_names
    torso = "torso_link" if "torso_link" in names else names[0]
    wrists = [n for n in names if "wrist_yaw" in n] or [n for n in names if "wrist" in n]
    return [torso, *wrists]


# ---------------------------------------------------------------------------
# Pass-throughs to the base experiment.
# ---------------------------------------------------------------------------
terrain_config = _base.terrain_config


scene_lib_config = _base.scene_lib_config


motion_lib_config = _base.motion_lib_config


agent_config = _base.agent_config


configure_robot_and_simulator = _base.configure_robot_and_simulator


apply_inference_overrides = _base.apply_inference_overrides


# ---------------------------------------------------------------------------
# Environment: base env + SONIC-style smoothness rewards.
# ---------------------------------------------------------------------------
def env_config(robot_cfg: RobotConfig, args: argparse.Namespace) -> EnvConfig:
    """Reuse the base global-track env, then add the foot/upper-body smoothness terms."""
    from protomotions.envs.component_factories import (
        previous_actions_factory,
    )
    from tasks.common.smoothness_rewards import (
        anti_shake_ang_vel_rew_factory,
        joint_acc_rew_factory,
        relative_body_pos_subset_rew_factory,
    )

    env_cfg = _base.env_config(robot_cfg, args)

    # Deeper temporal context (SONIC stacks 10-step history; base uses 1). Give the
    # actor + critic a 5-step processed-action history, and grow the state-history
    # buffer that backs it (and feet_acc's previous DOF velocity) to match. Changes
    # the actor/critic input dim (LazyLinear re-infers) and the exported ONNX
    # history_len -> 5, so the deploy loop must buffer 5 processed actions.
    env_cfg.num_state_history_steps = 5
    env_cfg.observation_components["historical_previous_processed_actions"] = previous_actions_factory(
        history_steps=5, processed=True
    )

    ankle_dofs = _dof_indices(robot_cfg, "ankle")
    shake_bodies = _body_indices(robot_cfg, _shake_body_names(robot_cfg))

    # 1) Ankle-acceleration penalty (SONIC feet_acc release weight). Mild -- the base
    #    recipe has no joint-acceleration penalty at all, and a heavier weight (or a
    #    tight foot pin / contact-force penalty) suppresses swing initiation on short
    #    gaits, so this stays at SONIC's -2.5e-7.
    env_cfg.reward_components["feet_acc"] = joint_acc_rew_factory(ankle_dofs, weight=-2.5e-7)
    # 2) Anti-shake deadzone angular-velocity penalty on wrists + head.
    env_cfg.reward_components["anti_shake_ang_vel"] = anti_shake_ang_vel_rew_factory(
        shake_bodies, weight=-5e-3, deadzone=1.5
    )
    # 3) Tight UPPER-BODY tracking (SONIC `tracking_vr_5point_local` parity: weight 2.0,
    #    std 0.1) over the VR 3-point set -- torso + both wrists. This is the term SONIC
    #    has that the base recipe lacks; it counterbalances the anti_shake wrist penalty
    #    above so the arms TRACK the reference instead of only being damped (anti_shake
    #    alone stiffens the upper body). SONIC applies its tight local term to the UPPER
    #    body only -- the feet are left to the base's loose relative term, which is why
    #    no tight `feet_pos` / `contact_force_change` term is added here.
    upper_bodies = _body_indices(robot_cfg, _upper_track_body_names(robot_cfg))
    env_cfg.reward_components["upper_body_track"] = relative_body_pos_subset_rew_factory(
        upper_bodies, weight=2.0, sigma=0.1
    )

    return env_cfg
