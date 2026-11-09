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
"""Terrain-aware wrench exertion teacher with rich observations.

Builds the terrain force environment, applies the explicit wrench layer, and
adds privileged critic torque channels. The terrain and wrench builders are
ordinary imported modules; all retunes apply to fresh config objects."""

import argparse

from protomotions.robot_configs.base import RobotConfig
from protomotions.simulator.base_simulator.config import SimulatorConfig

from experiments.terrain_mimic import mlp_bm_force_terrain_xprivgoal_2head_stockgains as _terrain_force
from experiments.force_cntrl import mlp_bm_wrench_xprivgoal_direct_stockgains as _wrench


# ---------------------------------------------------------------------------
# Pass-throughs. All four come from the terrain parent, which already routes them correctly: the
# terrain DISTRIBUTION (flat + smooth slopes) from the terrain teacher, and scene / motion / robot+sim
# (STOCK arm gains, J1's dof_vel noise 0.7, the shared DR block) from the flat force recipe. The wrench
# changes none of them -- it is a control/reward layer only.
# ---------------------------------------------------------------------------
terrain_config = _terrain_force.terrain_config
scene_lib_config = _terrain_force.scene_lib_config
motion_lib_config = _terrain_force.motion_lib_config
configure_robot_and_simulator = _terrain_force.configure_robot_and_simulator


def _apply_wrench_layer(cfg, robot_cfg: RobotConfig) -> None:
    """The wrench parent's three env mutations, applied to the TERRAIN force env.

    Order matters only in that all three run AFTER the terrain parent has swapped in
    ``TerrainForceControlConfig``: ``_enable_wrench`` then sets the torque fields on the terrain
    subclass (which inherits every one of them from ``HandForceControlConfig``) rather than on a flat
    config that is about to be replaced. All three are idempotent, so the inference path re-runs them.
    """
    _wrench._enable_wrench(cfg)
    _wrench._add_torque_reward_and_critic_obs(cfg)
    # Only arm/hand rows follow the angular wrench target.
    _wrench._retarget_body_ang_vel(cfg, robot_cfg)


# ---------------------------------------------------------------------------
# Environment: the TERRAIN force env in full (conformed reference, O3, privileged terrain obs, terrain
# gait kernel, x_priv_FT terminations), then the wrench layer on top.
# ---------------------------------------------------------------------------
def env_config(robot_cfg: RobotConfig, args: argparse.Namespace):
    cfg = _terrain_force.env_config(robot_cfg, args)
    _apply_wrench_layer(cfg, robot_cfg)
    return cfg


# ---------------------------------------------------------------------------
# Agent: the terrain parent's two-head RMA agent (encoder with heightmap + root height + slope normal,
# shared trunk, policy head, x_priv decoder head, keypoint goal on the actor, L2C2 leg mask, eval off),
# then route the privileged torque channels to the CRITIC only. The actor is untouched -- the moment
# command reaches it through the x_priv goal, so the deployable input set is unchanged.
# ---------------------------------------------------------------------------
def agent_config(robot_config: RobotConfig, env_config, args: argparse.Namespace):
    cfg = _terrain_force.agent_config(robot_config, env_config, args)
    for key in _wrench._CRITIC_TORQUE_KEYS:
        if key not in cfg.model.critic.in_keys:
            cfg.model.critic.in_keys.append(key)
        if key not in cfg.model.in_keys:
            cfg.model.in_keys.append(key)
    return cfg


# ---------------------------------------------------------------------------
# Inference. env_config is NOT re-run, so every env mutation must be re-applied. The terrain parent's
# overrides run first (they chain the flat force overrides, then re-assert the conformed control, O3,
# the privileged terrain obs and the terrain kernels), then the wrench layer re-enables the torque
# channel so the IK produces the TWISTED x_priv on this path too. With no torque dial wired,
# tau_cmd = 0 and the result is byte-identical to the terrain force teacher.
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
    result = _terrain_force.apply_inference_overrides(
        robot_cfg, simulator_cfg, env_cfg, agent_cfg, terrain_cfg, motion_lib_cfg, scene_lib_cfg, args
    )
    _apply_wrench_layer(env_cfg, robot_cfg)
    return result
