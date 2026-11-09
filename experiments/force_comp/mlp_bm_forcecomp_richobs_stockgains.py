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
"""Rich-observation force compensation with stock gains.

Adds external hand disturbances, privileged critic observations, torso-frame
upper-body tracking, and wrist/head smoothness to the motion tracker."""

import argparse
import os

import torch
from protomotions.envs.base_env.config import EnvConfig
from protomotions.robot_configs.base import RobotConfig
from protomotions.simulator.base_simulator.config import SimulatorConfig

from experiments.mimic import mlp_bm_global_track_gait_richobs_stockgains as _base


# Privileged critic-only observation key. Named for what it is (an EXTERNAL force) so it is never
# confused with force_cntrl's `hand_force_cmd` / `hand_force_meas`, which are actor-side and
# deployable. Nothing with this key may ever reach the actor -- that is what keeps the ONNX contract
# identical to the base mimic recipe.
_CRITIC_FORCE_OBS = "hand_force_ext"

# Per-hand disturbance ceiling (N), roughly 3x the stock-gain exertion envelope.
MAX_FORCE = float(os.environ.get("FORCE_COMP_MAX_FORCE", "25.0"))

# Scale for the privileged force observation. 0.02 puts a 25 N force at ~0.5, matching the O(1)
# convention the force_cntrl obs use (`compute_hand_force_obs`).
FORCE_OBS_SCALE = 0.02


# ---------------------------------------------------------------------------
# Pass-throughs -- terrain / scene / motion / robot+sim straight from the stock-gain rich-obs mimic.
# The robot+sim pass-through is load-bearing: no arm-gain override, so the stock control_info
# (kp 14.25, wrist effort 5) reaches the PD controller AND the disturbance component's torque cone,
# which reads its effort limits from the same control_info.
# ---------------------------------------------------------------------------
terrain_config = _base.terrain_config
scene_lib_config = _base.scene_lib_config
motion_lib_config = _base.motion_lib_config


def configure_robot_and_simulator(robot_cfg: RobotConfig, simulator_cfg: SimulatorConfig, args: argparse.Namespace):
    _base.configure_robot_and_simulator(robot_cfg, simulator_cfg, args)


def _parse_xyz(raw: str):
    parts = [p for p in raw.replace(" ", "").split(",") if p]
    if len(parts) != 3:
        raise ValueError(f"FORCE_COMP_XYZ must be 'fx,fy,fz'; got {raw!r}")
    return tuple(float(p) for p in parts)


# --- UPPER-BODY TRACKING FRAME (ported from the xprivgoal twins) -------------------------------
# The mimic reward set measures body pose after removing only the HEADING
# (calc_heading_quat_inv, yaw-only), so any torso PITCH/ROLL deviation is charged to EVERY limb.
# MEASURED on the G1: rigidly pitch the whole pose about the anchor -- every limb exactly right
# relative to the torso -- and compute_relative_body_pos_rew still reads 0.218 at 5 deg (a phantom
# 12 cm), 0.027 at 10 deg, 0.000 at 20 deg; the orientation twin reads 0.263 at 20 deg (~26 deg of
# phantom wrist error). At upper_body_track's sigma=0.1 that term is SATURATED -- no gradient left
# for the wrists it exists to shape -- once the torso is more than ~10 deg off the reference.
#
# THAT BITES HARDER HERE THAN IN THE FORCE-TRACKING TWINS. There the torso lean is the x_priv brace,
# which the reference itself carries. Here the disturbance is an ADVERSARY: it shoves the torso off
# the reference by construction, so the upper-body terms saturate exactly when compensation is the
# thing being learned, and the arms stop receiving a tracking gradient at the moment they most need
# one. Re-basing to the torso frame separates "the push moved my torso" (already graded once, by
# global_anchor_pos/_ori) from "my arm is in the wrong place relative to my torso".
#
# NOT a force objective. Every term below is pure mimic tracking -- the category invariant (the
# policy is never paid for producing force, only for tracking under load) is untouched; what changes
# is how faithfully the tracking error is measured. The ONNX contract is likewise untouched: these
# are reward-side only, and the Cartesian keypoint GOAL from the force-tracking twins is
# deliberately NOT ported here because it would add an actor input.
WRIST_ORI_TRACK_WEIGHT = 1.0
WRIST_ORI_TRACK_SIGMA = 0.4  # rad
WRIST_ORI_BODY_KEYS = ("wrist_yaw", "rubber_hand")
HEAD_ORI_TRACK_WEIGHT = 0.3
HEAD_ORI_TRACK_SIGMA = 0.4  # rad
UPRIGHT_PENALTY_WEIGHT = -0.05  # HEAD only; on the torso it would fight the balance response to a push
# Anti-shake to TRUE SONIC parity. The inherited set is built from the "wrist" SUBSTRING, so it
# matches wrist_roll/pitch/yaw x2 + head = SEVEN bodies, and the kernel SUMS over them; SONIC ships
# three (both wrist_yaw links + head). Narrowing matters because roll/pitch are exactly the joints
# that set hand orientation, so the penalty was taxing the correction wrist_ori_track rewards.
ANTI_SHAKE_BODY_KEYS = ("wrist_yaw", "head")
ANTI_SHAKE_WEIGHT = -5e-3
ANTI_SHAKE_DEADZONE = 1.5  # rad/s


# L2C2 AT FULL STRENGTH (1.0), overriding the rich-obs stock-gains base's 0.2. That 0.2 was chosen to
# keep only a MILD Lipschitz bound on the compliant stock arm, whose action_scale lever (effort/kp =
# 25/14.25 = 1.75 rad) is 2.8x the kp=40 twin's, so identical network noise-sensitivity produces 2.8x
# more joint-target jitter here. Two reasons to raise it anyway, both specific to this recipe:
#   * FORCE COMPENSATION IS DISTURBANCE REJECTION. The job is holding the reference under an
#     adversarial push, and the standing-hold limit cycle that motivated full strength elsewhere is
#     LOOP GAIN (IMU -> obs -> action -> IMU) -- bounded loop gain is the point here, not a cost.
#   * THE LOWER-BODY MASK CHANGES WHO PAYS. With the legs exempted the bound applies only to the
#     waist + arm, so this matches the hw-tuned force_comp twin and both xprivgoal twins at an
#     identical post-mask 0.58621 -- the four recipes now differ in gains, not in regularization.
# PRICE, STATED: arm-side pressure goes 0.2 -> 0.58621, ~2.9x, on the arm the base deliberately kept
# loose. If VR/arm tracking measurably degrades on the SOFT arm, retreat to 0.5 here (post-mask
# ~0.29) before touching the mask, or drop the GOAL pair (force_cntrl J3) to spend the bound on
# proprio only. Set to 0.0 to fall back to the base's 0.2.
L2C2_LAMBDA = 1.0


# --- L2C2 LOWER-BODY EXCLUSION (output-side split). L2C2 bounds d(mu)/d(obs) with ONE scalar over
# all 29 action dims, but a gait is a LIMIT CYCLE -- a sharp action change across a contact
# transition -- which is exactly the sensitivity the bound penalizes, so it lands on the legs as
# damping. ProtoMotions takes per-action-dim weights now (L2C2Config.action_weights); the 12 leg
# DOFs are zeroed and lambda is rescaled by n_kept/n_total so the per-dim pressure on the remaining
# 17 (waist + arm) dims is UNCHANGED -- without that rescale the weighted mean would silently
# concentrate the full lambda on the arms, which is the opposite of the intent.
#
# NEEDS THE PROTOMOTIONS IMAGE THAT CARRIES action_weights (>= 93f47b6). L2C2Config is a plain
# dataclass, so on an older build the assignment would quietly create an attribute nothing reads --
# leaving L2C2 unmasked at the rescaled (weaker) lambda, worse than either intended state. Guarded
# at config time below.
L2C2_EXCLUDE_LOWER_BODY = True
_LEG_DOF_PATTERNS = ("hip", "knee", "ankle")  # the 12 leg DOFs exempted from the Lipschitz bound


def env_config(robot_cfg: RobotConfig, args: argparse.Namespace) -> EnvConfig:
    """Rich-obs stock-gain mimic env, plus the hand-disturbance control and its critic-only obs.

    The REWARD SET IS NOT TOUCHED. That is the definitional difference between force compensation
    and force control: the disturbance is an adversary the mimic reward already penalizes (via the
    tracking error it induces), never an objective of its own.
    """
    from protomotions.envs.mdp_component import MdpComponent
    from tasks.common.smoothness_rewards import anti_shake_ang_vel_rew_factory
    from tasks.common.sonic_upper_body_rewards import install_upper_body_terms
    from tasks.force_comp.context import HandDisturbance
    from tasks.force_comp.control import HandDisturbanceControlConfig
    from tasks.force_track.obs import compute_hand_force_obs

    cfg = _base.env_config(robot_cfg, args)

    cfg.control_components["hand_disturbance"] = HandDisturbanceControlConfig(
        abs_max_force=MAX_FORCE,
        # Summed backstop a little under 2x the per-hand ceiling: a coherent two-handed push is a
        # realistic and important case, but two independent hands both at max in the same direction
        # is a whole-body shove the balance controller has no business being asked to absorb.
        total_force_max=1.6 * MAX_FORCE,
    )

    # Privileged CRITIC observation. Newest-first history over `obs_history_steps` frames, so the
    # critic sees the sweep RATE and not just its level (FALCON gives its critic a single frame).
    cfg.observation_components[_CRITIC_FORCE_OBS] = MdpComponent(
        compute_func=compute_hand_force_obs,
        dynamic_vars={"force": HandDisturbance.force_ext_hist},
        static_params={"scale": FORCE_OBS_SCALE},
    )

    # Torso-frame upper-body tracking + SONIC-parity anti-shake (see the UPPER-BODY block). No
    # x_priv in this category -- the goal stays x_ref -- so every kernel degrades to ordinary
    # reference tracking; only the FRAME and the body sets change.
    install_upper_body_terms(
        cfg,
        robot_cfg,
        wrist_body_keys=WRIST_ORI_BODY_KEYS,
        wrist_ori_weight=WRIST_ORI_TRACK_WEIGHT,
        wrist_ori_sigma=WRIST_ORI_TRACK_SIGMA,
        head_ori_weight=HEAD_ORI_TRACK_WEIGHT,
        head_ori_sigma=HEAD_ORI_TRACK_SIGMA,
        upright_weight=UPRIGHT_PENALTY_WEIGHT,
        rebase_pos_components=("upper_body_track",),
    )
    _ash_ids = [
        i for i, n in enumerate(robot_cfg.kinematic_info.body_names) if any(k in n for k in ANTI_SHAKE_BODY_KEYS)
    ]
    if _ash_ids:
        cfg.reward_components["anti_shake_ang_vel"] = anti_shake_ang_vel_rew_factory(
            torch.tensor(_ash_ids, dtype=torch.long), weight=ANTI_SHAKE_WEIGHT, deadzone=ANTI_SHAKE_DEADZONE
        )
    return cfg


def agent_config(robot_config: RobotConfig, env_config: EnvConfig, args):
    """Base rich-obs stock-gain PPO, with the disturbance added to the CRITIC ONLY.

    The critic in this stack is already asymmetric (``mlp_bm_l2c2.py``: its own ``in_keys``, on the
    privileged ``max_coords_obs``, vs the actor's noisy reduced coords), so this is one more
    privileged key on an existing privileged path. Nothing is appended to ``cfg.model.actor.*`` --
    that is what preserves the ONNX input contract, and it is the invariant to check first if this
    recipe ever stops being deploy-compatible.
    """
    cfg = _base.agent_config(robot_config, env_config, args)

    if _CRITIC_FORCE_OBS not in cfg.model.critic.in_keys:
        cfg.model.critic.in_keys.append(_CRITIC_FORCE_OBS)
    # The model must expose the key so it reaches the critic; it is NOT an actor input, and the
    # exporter drops non-actor keys the same way it already drops the clean L2C2 partners.
    if _CRITIC_FORCE_OBS not in cfg.model.in_keys:
        cfg.model.in_keys.append(_CRITIC_FORCE_OBS)
    # Full-strength L2C2, overriding the base's 0.2 (see L2C2_LAMBDA). Must run BEFORE the
    # lower-body mask below, which rescales whatever lambda is in place.
    if L2C2_LAMBDA > 0.0:
        cfg.l2c2.enabled = True
        cfg.l2c2.lambda_l2c2 = L2C2_LAMBDA

    # Lower-body exemption (see the L2C2_EXCLUDE_LOWER_BODY block). Applied AFTER the lambda is
    # otherwise settled, so it rescales whatever value this recipe ended up with.
    if L2C2_EXCLUDE_LOWER_BODY and cfg.l2c2.enabled:
        import dataclasses

        assert "action_weights" in {f.name for f in dataclasses.fields(cfg.l2c2)}, (
            "cfg.l2c2 has no 'action_weights' field: this ProtoMotions image predates the "
            "per-action-dim L2C2 mask. Rebuild the image (bump PROTOMOTIONS_REF in "
            "docker/Dockerfile_protomotions) or set L2C2_EXCLUDE_LOWER_BODY = False."
        )
        _dofs = robot_config.kinematic_info.dof_names
        _w = [0.0 if any(p in n for p in _LEG_DOF_PATTERNS) else 1.0 for n in _dofs]
        _kept = int(sum(_w))
        assert _kept, "L2C2 lower-body mask zeroed every action dim"
        cfg.l2c2.action_weights = _w
        cfg.l2c2.lambda_l2c2 = cfg.l2c2.lambda_l2c2 * _kept / len(_w)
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
    """Base rich-obs inference overrides, plus disturbance handling for eval.

    Two modes. With FORCE_COMP_XYZ set, the component holds that fixed world-frame wrench with the
    sweep/curriculum/randomization all off -- the disturbance-rejection sweep. Without it, the
    disturbance is REMOVED entirely, which is the zero-force regression check (this policy must not
    be worse than the plain mimic at F = 0) and the configuration a real deployment runs in, where
    the forces come from the physical world rather than from the sim.

    Either way the critic-only obs is dropped: it is privileged, and inference never builds a critic.
    """
    _base.apply_inference_overrides(
        robot_cfg, simulator_cfg, env_cfg, agent_cfg, terrain_cfg, motion_lib_cfg, scene_lib_cfg, args
    )

    env_cfg.observation_components.pop(_CRITIC_FORCE_OBS, None)

    raw = os.environ.get("FORCE_COMP_XYZ", "").strip()
    if raw:
        hd = env_cfg.control_components["hand_disturbance"]
        hd.constant_force = True
        hd.constant_force_xyz = _parse_xyz(raw)
        hd.adaptive_scale = False
        print(f"[force_comp] inference: constant hand force {hd.constant_force_xyz} N (world frame)")
    else:
        env_cfg.control_components.pop("hand_disturbance", None)
        print("[force_comp] inference: no disturbance (zero-force regression / real-world deploy)")
