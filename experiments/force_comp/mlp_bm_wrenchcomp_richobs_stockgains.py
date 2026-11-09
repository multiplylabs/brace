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
"""Extend force compensation with external hand moments.

Preserves the actor input contract and adds privileged critic torque history.
The wrist orientation reward weight is set on each newly built environment."""

import argparse
import os

from protomotions.envs.base_env.config import EnvConfig
from protomotions.robot_configs.base import RobotConfig
from protomotions.simulator.base_simulator.config import SimulatorConfig

from experiments.force_comp import mlp_bm_forcecomp_richobs_stockgains as _base


# Privileged critic-only observation key for the moment channel. Named to match the force twin's
# `hand_force_ext` (an EXTERNAL, sim-only wrench) so it is never confused with force_cntrl's
# actor-side `hand_torque_cmd` / `hand_torque_meas`. Nothing with this key may ever reach the actor --
# that is what keeps the ONNX contract identical to the base mimic recipe.
_CRITIC_TORQUE_OBS = "hand_torque_ext"

# Per-hand moment ceiling (N.m). A REAL envelope knob, not just a backstop: it binds on twist axes the
# arm resists structurally, while the angular cone binds on axes aligned to the weak (5 N.m) wrist
# joints. The effort-constrained realized band is roughly 1-4 N.m.
MAX_TORQUE = float(os.environ.get("WRENCH_COMP_MAX_TORQUE", "4.0"))

# Scale for the privileged moment observation: 4 N.m -> 0.4, matching the O(1) convention the force
# obs use (`compute_hand_force_obs` at 0.02 puts 25 N at 0.5).
TORQUE_OBS_SCALE = 0.1

# Per-hand probability that a hand carries a moment at all this episode, and the probability that the
# moment rides that hand's FORCE triangle (a coherent contact wrench) rather than its own clock. Both
# left at the component defaults; named here because they set the mix of force-only / torque-only /
# combined draws the policy trains on.
TORQUE_PROB = 0.7
TORQUE_COUPLE_PROB = 0.7

# Hand orientation error supplies the angular
# disturbance-rejection signal, not just wrist shaping.
_WRENCH_WRIST_ORI_WEIGHT = 2.0


# ---------------------------------------------------------------------------
# Pass-throughs -- terrain / scene / motion / robot+sim (STOCK gains) from the force-compensation
# recipe. The robot+sim pass-through is load-bearing: no arm-gain override, so the stock control_info
# (kp 14.25, wrist effort 5) reaches the PD controller AND both feasibility cones, which read their
# effort limits from the same control_info.
# ---------------------------------------------------------------------------
terrain_config = _base.terrain_config
scene_lib_config = _base.scene_lib_config
motion_lib_config = _base.motion_lib_config
configure_robot_and_simulator = _base.configure_robot_and_simulator


def _enable_wrench(hd) -> None:
    """Turn the external MOMENT channel on in the hand-disturbance control (in place, idempotent).
    Applied on BOTH the training and the inference path so the two stay symmetric."""
    hd.enable_torque = True
    hd.abs_max_torque = MAX_TORQUE
    # Summed backstop a little under 2x the per-hand ceiling, matching the force channel's rationale:
    # a coherent two-handed twist is realistic and important, but two independent hands both at max
    # about the same axis is a whole-body wrench the balance controller has no business absorbing.
    hd.total_torque_max = 1.6 * MAX_TORQUE
    hd.torque_prob = TORQUE_PROB
    hd.torque_couple_prob = TORQUE_COUPLE_PROB


def _add_critic_torque_obs(cfg) -> None:
    """Privileged CRITIC observation for the moment channel. Newest-first history over the
    component's `obs_history_steps` frames (as the force obs does), so the critic sees the sweep RATE
    and not only its level. The published field is the TOTAL moment written into the sim -- commanded
    external moment plus the application-point lever term `r x F` -- i.e. ground truth."""
    from protomotions.envs.mdp_component import MdpComponent
    from tasks.force_comp.context import HandDisturbance
    from tasks.force_track.obs import compute_hand_force_obs

    cfg.observation_components[_CRITIC_TORQUE_OBS] = MdpComponent(
        compute_func=compute_hand_force_obs,
        dynamic_vars={"force": HandDisturbance.torque_ext_hist},
        static_params={"scale": TORQUE_OBS_SCALE},
    )


def _restore_base_force_obs(cfg) -> None:
    """Re-add the BASE recipe's privileged force obs, which its ``apply_inference_overrides`` pops.

    Rebuilt here rather than imported because the base defines it inline in ``env_config``. It must
    match that definition exactly -- same kernel, same field, same scale -- or the critic's first
    layer will not match the checkpoint. See the note in ``apply_inference_overrides`` for why the
    obs has to survive inference at all."""
    from protomotions.envs.mdp_component import MdpComponent
    from tasks.force_comp.context import HandDisturbance
    from tasks.force_track.obs import compute_hand_force_obs

    cfg.observation_components["hand_force_ext"] = MdpComponent(
        compute_func=compute_hand_force_obs,
        dynamic_vars={"force": HandDisturbance.force_ext_hist},
        static_params={"scale": _base.FORCE_OBS_SCALE},
    )


# ---------------------------------------------------------------------------
# Environment: the force-compensation env (all inherited, with the retuned wrist-ori weight), then
# the moment channel + its critic-only obs. The REWARD SET GAINS NOTHING for the moment: it is an
# adversary the mimic reward already penalizes through the tracking error it induces.
# ---------------------------------------------------------------------------
def env_config(robot_cfg: RobotConfig, args: argparse.Namespace) -> EnvConfig:
    cfg = _base.env_config(robot_cfg, args)
    cfg.reward_components["wrist_ori_track"].static_params["weight"] = _WRENCH_WRIST_ORI_WEIGHT
    _enable_wrench(cfg.control_components["hand_disturbance"])
    _add_critic_torque_obs(cfg)
    return cfg


# ---------------------------------------------------------------------------
# Agent: the force-compensation PPO (inherited -- full-strength lower-body-masked L2C2, asymmetric
# critic, force obs routed to the critic), then route the privileged moment obs to the CRITIC only.
# Nothing is appended to cfg.model.actor.* -- that is what preserves the ONNX input contract, and it
# is the invariant to check first if this recipe ever stops being deploy-compatible.
# ---------------------------------------------------------------------------
def agent_config(robot_config: RobotConfig, env_config: EnvConfig, args: argparse.Namespace):
    cfg = _base.agent_config(robot_config, env_config, args)
    if _CRITIC_TORQUE_OBS not in cfg.model.critic.in_keys:
        cfg.model.critic.in_keys.append(_CRITIC_TORQUE_OBS)
    # The model must expose the key so it reaches the critic; it is NOT an actor input, and the
    # exporter drops non-actor keys the same way it already drops the clean L2C2 partners.
    if _CRITIC_TORQUE_OBS not in cfg.model.in_keys:
        cfg.model.in_keys.append(_CRITIC_TORQUE_OBS)
    return cfg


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
    """Force-compensation inference overrides, plus the moment channel for the wrench sweep.

    ONE config shape for every eval: the disturbance stays present as a CONSTANT wrench source, set
    from FORCE_COMP_XYZ / WRENCH_COMP_TORQUE_XYZ, defaulting to ZERO on both channels. A zero wrench
    applies exactly nothing, so it IS the zero-wrench regression (gate 1) and the configuration a
    real deployment runs in; nonzero is the rejection sweep (gates 2 and 3).

    WHY THE COMPONENT AND ITS OBS ARE KEPT RATHER THAN POPPED (this is load-bearing, and the base
    recipe gets it wrong -- ``mlp_bm_forcecomp_richobs_stockgains`` pops ``hand_force_ext`` here).
    Nothing rewrites ``agent_cfg.model.critic.in_keys`` at inference, and ``BaseAgent.setup``
    materializes lazy modules by running a FULL model forward -- critic included -- so a popped obs
    component is a hard ``KeyError: 'hand_force_ext'`` before the rollout takes a single step.
    Dropping the keys from ``critic.in_keys`` instead does not work either: ``BaseAgent.load`` calls
    ``load_state_dict`` with the default ``strict=True``, so the narrower critic first layer that
    would then materialize mismatches the saved weights. The components must survive at their
    TRAINED widths. They cost nothing -- the actor never sees them, so the ONNX contract is
    untouched, and the exporter drops non-actor keys anyway.

    A checkpoint whose frozen ``resolved_configs_inference.pt`` predates this fix needs the
    components re-inserted into that file before it will run; ``inference_agent.py`` does NOT call
    this function (it loads the frozen config, which the TRAINING run baked by calling this once on
    the worker), so the env vars only take effect at FREEZE time, not at inference time.
    """
    hd_saved = env_cfg.control_components.get("hand_disturbance")

    _base.apply_inference_overrides(
        robot_cfg, simulator_cfg, env_cfg, agent_cfg, terrain_cfg, motion_lib_cfg, scene_lib_cfg, args
    )

    # Restore whatever the base popped: the component (gone unless FORCE_COMP_XYZ was set) and its
    # privileged force obs. The base leaves `constant_force`/`constant_force_xyz` already set when
    # FORCE_COMP_XYZ WAS given, so only the removed case needs defaults.
    hd = env_cfg.control_components.get("hand_disturbance")
    if hd is None:
        if hd_saved is None:
            print("[wrench_comp] inference: no hand_disturbance to configure")
            return
        hd = hd_saved
        hd.constant_force = True
        hd.constant_force_xyz = (0.0, 0.0, 0.0)
        hd.adaptive_scale = False
        env_cfg.control_components["hand_disturbance"] = hd

    _enable_wrench(hd)  # env_config already did this; re-asserted so both paths agree
    raw = os.environ.get("WRENCH_COMP_TORQUE_XYZ", "").strip()
    hd.constant_torque_xyz = _base._parse_xyz(raw) if raw else (0.0, 0.0, 0.0)

    _add_critic_torque_obs(env_cfg)
    _restore_base_force_obs(env_cfg)

    print(
        f"[wrench_comp] inference: constant wrench per hand -- force {hd.constant_force_xyz} N, "
        f"moment {hd.constant_torque_xyz} N.m (world frame)"
    )
