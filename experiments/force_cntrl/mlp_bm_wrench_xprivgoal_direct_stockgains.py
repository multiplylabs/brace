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
"""Extend the stock-gain exertion teacher with commanded hand moments.

The wrench layer configures the hand-orientation IK task, torque envelope,
angular reference tracking, reward, and privileged critic observations. It is
applied to each training/inference config without modifying the force recipe."""

import argparse

from protomotions.robot_configs.base import RobotConfig
from protomotions.simulator.base_simulator.config import SimulatorConfig

from experiments.force_cntrl import mlp_bm_force_xprivgoal_direct_stockgains as _base


# --- Torque envelope, limited by the stock arm effort ---
TORQUE_MAG_RANGE = (0.5, 2.5)  # N.m; per-hand commanded moment range (windowed samples [0, MAX_TORQUE])
MAX_TORQUE = 2.5  # N.m; ~ the reachable ceiling (min(K_w*max_ang_lead, gamma*cone) alone; less w/ force)
MIN_TORQUE = 0.3  # N.m; commands below this are zeroed (sensing/noise floor)
MAX_ANG_LEAD = 0.30  # rad (~17 deg); reachable hand TWIST budget (angular analogue of max_lead=0.15 m)
KW_ENDPOINT_CLAMP = (3.0, 60.0)  # N.m/rad; floor+cap on the estimated K_w (singularity guard)
TORQUE_COUPLE_PROB = 0.7  # prob a hand's moment is coupled to its OWN force (push+twist together); else indep

# --- moment reward (angular twin of the force MSE; force uses weight 3.0 / scale 9.0 N) ---
TORQUE_MSE_WEIGHT = 2.0  # a touch below the force weight so force stays the primary objective
TORQUE_MSE_SCALE = 2.5  # N.m; ~ MAX_TORQUE so the undershoot range maps to [-1, 0]
TORQUE_OBS_SCALE = 0.2  # N.m -> O(1) for the critic (2.5 N.m -> 0.5); force uses 0.02 for N

# --- retunes for an ACTUATED wrist (formulation section 5.3), applied to the inherited force recipe ---
_WRENCH_HAND_ORI_WEIGHT = 2.5  # was 0.75: the hand-ori IK task now TRACKS the twist (~ half of w_hand)
# HELD AT THE BASE 1.5 (a deploy-jitter fix -- the 2.8 raise is reverted). Raising the deadzone to 2.8
# under-penalized the 10-15 Hz wrist buzz (its peak angular speed ~3-4 rad/s; excess^2 drops ~5x going
# 1.5->2.8) and the wrench teacher deployed with a whole-body buzz the force teacher does not have. The
# exertion twist runs at ~0.5-1.5 rad/s, so at deadzone 1.5 its bulk is still at/below the knee (free) --
# the raise bought almost nothing for the twist and cost the buzz suppression. Precision on the twist
# comes from the moment MSE (K_w-invariant), not this smoothness term.
_WRENCH_ANTI_SHAKE_DEADZONE = 1.5  # rad/s; base value (the 2.8 raise reverted -- see above)


# ---------------------------------------------------------------------------
# Pass-throughs -- terrain / scene / motion / robot+sim (STOCK gains) from the base force recipe.
# ---------------------------------------------------------------------------
terrain_config = _base.terrain_config
scene_lib_config = _base.scene_lib_config
motion_lib_config = _base.motion_lib_config
configure_robot_and_simulator = _base.configure_robot_and_simulator


def _enable_wrench(cfg) -> None:
    """Turn the torque channel on in the hand-force control (in place, idempotent). Applied in BOTH
    env_config and apply_inference_overrides so the IK produces the twisted x_priv on both paths. The
    force recipe already set kv_from_endpoint_stiffness + whole_body_x_priv + wb_ik_hand_ori_weight>0
    (the wrench needs the arm Jacobian's rotation rows and the hand-orientation IK task)."""
    hf = cfg.control_components.get("hand_force")
    if hf is None:
        return
    hf.enable_torque = True
    hf.wb_ik_hand_ori_weight = _WRENCH_HAND_ORI_WEIGHT
    anti_shake = cfg.reward_components.get("anti_shake_ang_vel")
    if anti_shake is not None:
        anti_shake.static_params["deadzone"] = _WRENCH_ANTI_SHAKE_DEADZONE
    hf.max_torque = MAX_TORQUE
    hf.max_torque_windowed = MAX_TORQUE  # the stock recipe runs WINDOWED forces -> windowed moments too
    hf.episode_torque_mag_range = TORQUE_MAG_RANGE  # inert under windowed; set for a per-episode variant
    hf.min_torque = MIN_TORQUE
    hf.max_ang_lead = MAX_ANG_LEAD
    hf.kw_endpoint_clamp = KW_ENDPOINT_CLAMP
    hf.torque_couple_prob = TORQUE_COUPLE_PROB


def _add_torque_reward_and_critic_obs(cfg) -> None:
    """Register the moment-MSE reward + the privileged (critic-only) torque obs. The orientation
    TRACKING is already handled: the SONIC wrist/relative-body ori rewards the base installed retarget
    onto x_priv_rot, which now carries the twist -- so the wrench needs only the force-style MSE term
    that DRIVES the moment (non-saturating gradient), plus the raw torque channels for the critic."""
    from protomotions.envs.mdp_component import MdpComponent
    from tasks.force_track.context import HandForce
    from tasks.force_track.obs import compute_hand_force_obs
    from tasks.force_track.rewards import compute_hand_torque_mse_reward

    # MOMENT reward: -(torque_err/scale)^2, active-gated on a nonzero moment command AND contact. Angular
    # twin of the inherited hand_force MSE; the two objectives are orthogonal (force along n_hat, moment
    # about m_hat) so they compose without conflict.
    cfg.reward_components["hand_torque"] = MdpComponent(
        compute_func=compute_hand_torque_mse_reward,
        dynamic_vars={
            "torque_err": HandForce.torque_err,
            "torque_cmd": HandForce.torque_cmd,
            "active_mask": HandForce.contact,
        },
        static_params={"weight": TORQUE_MSE_WEIGHT, "torque_scale": TORQUE_MSE_SCALE, "min_value": -1.5},
    )
    # Privileged torque obs for the CRITIC (asymmetric value fn; never in the actor in_keys). Single-frame
    # commanded + measured moment (torso-full frame), flattened [N,2,3]->[N,6] by the shared force-obs
    # kernel with the N.m scale. Routed to the critic in agent_config.
    cfg.observation_components["hand_torque_cmd"] = MdpComponent(
        compute_func=compute_hand_force_obs,
        dynamic_vars={"force": HandForce.torque_cmd},
        static_params={"scale": TORQUE_OBS_SCALE},
    )
    cfg.observation_components["hand_torque_meas"] = MdpComponent(
        compute_func=compute_hand_force_obs,
        dynamic_vars={"force": HandForce.torque_meas},
        static_params={"scale": TORQUE_OBS_SCALE},
    )


def _arm_hand_body_ids(robot_cfg):
    """Body ids of the ARM + HAND chain only (shoulder/elbow/wrist links + rubber_hand, both sides).
    These are the ONLY bodies the wrench twist actually displaces; legs/torso/waist/head never twist."""
    import torch

    names = robot_cfg.kinematic_info.body_names
    keys = ("shoulder", "elbow", "wrist", "rubber_hand")
    return torch.tensor([i for i, n in enumerate(names) if any(k in n for k in keys)], dtype=torch.long)


def _retarget_body_ang_vel(cfg, robot_cfg) -> None:
    """Retarget the body ANGULAR-velocity reward onto x_priv_ang_vel -- the angular twin of the base
    recipe's x_priv_vel retarget. The angular Kelvin-Voigt lead produces a force-consistent hand twist
    RATE (theta_dot); rewarding it is what makes the policy hold tau_cmd while the contact MOVES, not
    only at rest.

    SCOPED TO THE ARM/HAND ROWS ONLY (a deploy-jitter fix). x_priv_ang_vel is a differential-IK
    reconstruction (Jr @ u), NOT the clean motion-lib reference -- so it is NOT identity at zero torque,
    it carries the IK's reconstruction noise. Retargeting all 33 bodies fed that noise into the LEG/torso
    ang-vel reward (bodies that never twist), and the reconstruction's u is pulled hard by the
    wb_ik_hand_ori-weighted (2.5) hand angular-velocity task -- so the whole-body ang-vel target was
    distorted and the teacher deployed with a whole-body buzz (legs included). Legs/torso/waist/head keep
    the CLEAN reference (matching the force recipe); only the arm+hand rows -- the bodies that actually
    carry the commanded twist -- track x_priv_ang_vel. This also removes the reason to decouple the
    velocity-solve hand-ori weight: the rows we still reward are the ones that weight pins ACCURATELY."""
    from protomotions.envs.mdp_component import MdpComponent
    from tasks.force_track.context import HandForce
    from tasks.force_track.rewards import compute_global_body_ang_vel_priv_rew

    ba = cfg.reward_components.get("body_ang_vel")
    if ba is None:
        return
    sp = dict(ba.static_params)  # weight / sigma / use_region_weights are auto-filtered metadata
    sp["priv_body_ids"] = _arm_hand_body_ids(robot_cfg)
    cfg.reward_components["body_ang_vel"] = MdpComponent(
        compute_func=compute_global_body_ang_vel_priv_rew,
        dynamic_vars={**ba.dynamic_vars, "x_priv_ang_vel": HandForce.x_priv_ang_vel},
        static_params=sp,
    )


# Critic-only privileged torque channels (added to critic.in_keys + model.in_keys, NOT the actor).
_CRITIC_TORQUE_KEYS = ("hand_torque_cmd", "hand_torque_meas")


# ---------------------------------------------------------------------------
# Environment: force teacher env (all inherited), then enable the torque channel + add the moment reward.
# ---------------------------------------------------------------------------
def env_config(robot_cfg: RobotConfig, args: argparse.Namespace):
    cfg = _base.env_config(robot_cfg, args)  # full force recipe (with the retuned wrist knobs)
    _enable_wrench(cfg)
    _add_torque_reward_and_critic_obs(cfg)
    _retarget_body_ang_vel(cfg, robot_cfg)  # reward the force-consistent twist RATE (angular Kelvin-Voigt)
    return cfg


# ---------------------------------------------------------------------------
# Agent: force teacher agent (inherited -- plain MLP actor, dropped force channels, L2C2, logstd, eval
# off), then route the privileged torque obs to the CRITIC only. The actor is untouched: the moment
# command reaches it through the x_priv goal (dof_priv_delta twist rows + keypoint ori), so its obs space
# stays byte-for-byte the rich-obs mimic's.
# ---------------------------------------------------------------------------
def agent_config(robot_config: RobotConfig, env_config, args: argparse.Namespace):
    cfg = _base.agent_config(robot_config, env_config, args)
    for k in _CRITIC_TORQUE_KEYS:
        if k not in cfg.model.critic.in_keys:
            cfg.model.critic.in_keys.append(k)
        if k not in cfg.model.in_keys:
            cfg.model.in_keys.append(k)
    return cfg


# ---------------------------------------------------------------------------
# Inference: inherited force overrides re-assert the soft-arm envelope + endpoint K_v + x_priv goal +
# damping/brace/bimanual + keypoint goal (env_config is not re-run at inference), then re-enable the
# wrench so the IK produces the twisted x_priv. With no torque dial tau_cmd = 0 -> identical to force.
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
    result = _base.apply_inference_overrides(
        robot_cfg, simulator_cfg, env_cfg, agent_cfg, terrain_cfg, motion_lib_cfg, scene_lib_cfg, args
    )
    _enable_wrench(env_cfg)
    _add_torque_reward_and_critic_obs(env_cfg)  # cheap; keeps the two paths symmetric (rewards inert here)
    _retarget_body_ang_vel(env_cfg, robot_cfg)  # x_priv_ang_vel consistency (inference re-applies env-side)
    return result
