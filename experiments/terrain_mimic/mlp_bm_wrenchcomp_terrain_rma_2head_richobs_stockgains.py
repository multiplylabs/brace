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
"""Terrain-aware wrench compensation teacher with rich observations.

Adds external force/moment histories to the privileged encoder and critic,
uses torso-frame upper-body rewards on the terrain-adapted reference, and
widens the encoder to the released 384/192 hidden widths and 24-dim latent."""

import argparse
import os

import torch
from protomotions.envs.base_env.config import EnvConfig
from protomotions.robot_configs.base import RobotConfig
from protomotions.simulator.base_simulator.config import SimulatorConfig

from experiments.terrain_mimic import mlp_bm_terrain_global_track_rma_2head_richobs as _terrain
from experiments.force_comp import mlp_bm_wrenchcomp_richobs_stockgains as _wrench
from experiments.force_comp import mlp_bm_forcecomp_richobs_stockgains as _flatcomp


_FORCE_OBS = _flatcomp._CRITIC_FORCE_OBS
_TORQUE_OBS = _wrench._CRITIC_TORQUE_OBS

# Both privileged wrench channels, in the order they are appended to the encoder's extrinsics concat.
# ORDER IS PART OF THE TRAINED CONTRACT: the Phase-2 student's frozen encoder consumes the same concat,
# so its EXTRINSICS_KEYS must extend the terrain teacher's with these two, in this order.
_WRENCH_OBS_KEYS = (_FORCE_OBS, _TORQUE_OBS)


# ---------------------------------------------------------------------------
# Pass-throughs -- terrain / scene / motion / robot+sim from the TERRAIN teacher: the flat+smooth-slope
# terrain distribution, and the stock-gain robot. The robot+sim pass-through is load-bearing exactly as
# it is on flat ground: no arm-gain override, so the stock control_info (kp 14.25, wrist effort 5)
# reaches the PD controller AND both feasibility cones, which read their effort limits from it.
# ---------------------------------------------------------------------------
terrain_config = _terrain.terrain_config
scene_lib_config = _terrain.scene_lib_config
motion_lib_config = _terrain.motion_lib_config
configure_robot_and_simulator = _terrain.configure_robot_and_simulator


def _install_disturbance(cfg) -> None:
    """Add the hand-disturbance control with BOTH channels on (in place, idempotent).

    The force envelope and its summed backstop come from the flat force-compensation recipe; the
    moment channel is turned on by the flat wrench recipe's own helper, so MAX_TORQUE /
    total_torque_max / torque_prob / torque_couple_prob stay single-sourced there.
    """
    from tasks.force_comp.control import HandDisturbanceControlConfig

    hd = cfg.control_components.get("hand_disturbance")
    if hd is None:
        hd = HandDisturbanceControlConfig(
            abs_max_force=_flatcomp.MAX_FORCE,
            # A coherent two-handed push is realistic and important; two independent hands both at max
            # in the same direction is a whole-body shove the balance controller has no business being
            # asked to absorb. Unchanged on terrain -- the limit it stands in for has not moved.
            total_force_max=1.6 * _flatcomp.MAX_FORCE,
        )
        cfg.control_components["hand_disturbance"] = hd
    _wrench._enable_wrench(hd)

    # The per-env adaptive scale is NOT part of the checkpoint, so a resume restarts the difficulty
    # curriculum at scale_init while the policy is already trained against a saturated adversary. Set
    # this to the level the run had reached (1.0 once it has been climbing for a few hundred epochs)
    # so the resume does not spend ~45 episodes per env re-earning a difficulty it already had, with a
    # critic calibrated for the harder distribution the whole way.
    raw_scale = os.environ.get("DISTURBANCE_SCALE_INIT", "").strip()
    if raw_scale:
        hd.scale_init = float(raw_scale)


def _add_wrench_obs(cfg) -> None:
    """The two privileged wrench observations (in place, idempotent).

    Newest-first histories over the component's ``obs_history_steps`` frames, so the consumer sees the
    sweep RATE and not only its level -- for the ENCODER that is what makes pre-bracing possible at
    all, since a rising edge is only visible across frames. Both publish the TOTAL wrench written into
    the sim (the moment includes the application-point lever term ``r x F``), i.e. ground truth.

    These feed the encoder, which does not normalize its inputs. The scales are
    paired to the envelope constants and must move with them.
    """
    from protomotions.envs.mdp_component import MdpComponent
    from tasks.force_comp.context import HandDisturbance
    from tasks.force_track.obs import compute_hand_force_obs

    cfg.observation_components[_FORCE_OBS] = MdpComponent(
        compute_func=compute_hand_force_obs,
        dynamic_vars={"force": HandDisturbance.force_ext_hist},
        static_params={"scale": _flatcomp.FORCE_OBS_SCALE},
    )
    cfg.observation_components[_TORQUE_OBS] = MdpComponent(
        compute_func=compute_hand_force_obs,
        dynamic_vars={"force": HandDisturbance.torque_ext_hist},
        static_params={"scale": _wrench.TORQUE_OBS_SCALE},
    )


def _install_torso_frame_upper_body(cfg, robot_cfg: RobotConfig) -> None:
    """Port the force_comp torso-frame upper-body block onto the TERRAIN x_priv rewards.

    ``x_priv_vars`` is what makes this a port rather than a regression: without it the rebased kernels
    would grade against the flat motion-lib reference and undo the terrain teacher's whole retarget.
    With it they grade against the slope-conformed pose, so the block adds the frame fix and nothing
    else. ``rebase_pos_components`` rewrites the EXISTING ``upper_body_track`` in place, preserving its
    weight and sigma, so no reward is duplicated -- but it DROPS the anchor row from the body set, so
    the term grades the two wrists; the anchor has separate position/orientation rewards.
    """
    from tasks.common.smoothness_rewards import anti_shake_ang_vel_rew_factory
    from tasks.common.sonic_upper_body_rewards import install_upper_body_terms
    from tasks.terrain_mimic.context import TerrainBrace

    install_upper_body_terms(
        cfg,
        robot_cfg,
        wrist_body_keys=_flatcomp.WRIST_ORI_BODY_KEYS,
        wrist_ori_weight=_wrench._WRENCH_WRIST_ORI_WEIGHT,
        wrist_ori_sigma=_flatcomp.WRIST_ORI_TRACK_SIGMA,
        head_ori_weight=_flatcomp.HEAD_ORI_TRACK_WEIGHT,
        head_ori_sigma=_flatcomp.HEAD_ORI_TRACK_SIGMA,
        upright_weight=_flatcomp.UPRIGHT_PENALTY_WEIGHT,
        rebase_pos_components=("upper_body_track",),
        x_priv_vars={"x_priv_bodies": TerrainBrace.x_priv_bodies, "x_priv_rot": TerrainBrace.x_priv_rot},
    )

    # Narrow anti-shake to SONIC parity (wrist_yaw + head), replacing the terrain base's 7-body
    # substring set. The kernel SUMS over bodies, so the wide set was taxing the wrist roll/pitch
    # correction that wrist_ori_track now pays double for.
    shake_ids = [
        i
        for i, n in enumerate(robot_cfg.kinematic_info.body_names)
        if any(k in n for k in _flatcomp.ANTI_SHAKE_BODY_KEYS)
    ]
    if shake_ids:
        cfg.reward_components["anti_shake_ang_vel"] = anti_shake_ang_vel_rew_factory(
            torch.tensor(shake_ids, dtype=torch.long),
            weight=_flatcomp.ANTI_SHAKE_WEIGHT,
            deadzone=_flatcomp.ANTI_SHAKE_DEADZONE,
        )


# ---------------------------------------------------------------------------
# Environment: the terrain rich-obs RMA env in full (conformed x_priv reference, O1/O3/O4/O5, the
# privileged terrain encoder channels, the terrain-aware gait kernel, the four x_priv terminations),
# then the wrench adversary and the torso-frame upper-body block.
#
# THE REWARD SET GAINS NOTHING FOR THE WRENCH. That is the category definition: the disturbance is an
# adversary the mimic reward already penalizes, through the tracking error it induces.
# ---------------------------------------------------------------------------
def _apply_orientation_shaping(cfg) -> None:
    """Optionally sharpen the full-body orientation term (in place, env-gated, OFF by default).

    ``relative_body_ori`` is the under-weighted orientation channel -- base weight 1.0 against ~3.0 of
    body-position weight (relative_body_pos 1.0 + upper_body_track 2.0), at a loose sigma 0.4 rad
    (~23 deg where the reward is already at its knee) -- and it is the metric the distilled student most
    trails the flat references on. Raising its weight and/or tightening its sigma is the direct lever.
    Left OFF unless a var is set, so the encoder-capacity run stays a clean test; the term already grades
    against the slope-conformed x_priv reference, so this is pure shaping, not a terrain-frame fix. A
    tight sigma far from target starves the gradient -- move it in steps (0.4 -> ~0.3), not in one jump.
    """
    w = os.environ.get("WRENCHCOMP_RELORI_WEIGHT")
    s = os.environ.get("WRENCHCOMP_RELORI_SIGMA")
    if w is None and s is None:
        return
    from tasks.terrain_mimic.rewards import relative_body_ori_xpriv_rew_factory

    cfg.reward_components["relative_body_ori"] = relative_body_ori_xpriv_rew_factory(
        weight=float(w) if w is not None else 1.0,
        sigma=float(s) if s is not None else 0.4,
        use_region_weights=True,
    )


def env_config(robot_cfg: RobotConfig, args: argparse.Namespace) -> EnvConfig:
    cfg = _terrain.env_config(robot_cfg, args)
    _install_disturbance(cfg)
    _add_wrench_obs(cfg)
    _install_torso_frame_upper_body(cfg, robot_cfg)
    _apply_orientation_shaping(cfg)
    return cfg


# ---------------------------------------------------------------------------
# Agent: the terrain two-head RMA agent (encoder + shared trunk + policy head + x_priv decoder head,
# L2C2 leg mask already applied and rescaled by the base), then route the wrench to the ENCODER and
# the CRITIC.
#
# mu_model.in_keys IS DELIBERATELY UNTOUCHED. The trunk's normalized input set stays exactly the
# terrain teacher's DEPLOY_KEYS, which is what keeps the Phase-2 student's frozen-trunk contract
# unchanged. The wrench rides the extrinsics path instead, which is encoded and NOT obs-normalized.
# ---------------------------------------------------------------------------
def agent_config(robot_config: RobotConfig, env_config: EnvConfig, args: argparse.Namespace):
    cfg = _terrain.agent_config(robot_config, env_config, args)

    actor = cfg.model.actor
    mu = actor.mu_model

    for key in _WRENCH_OBS_KEYS:
        # ENCODER: joins the heightmap + priv_root_height in the concat that produces z_t. Rebound
        # rather than appended -- the terrain chain hands its key list out by reference, so an in-place
        # append can mutate a module global. The encoder is LazyLinear, so its first layer widens on
        # its own.
        if key not in mu.extrinsics_keys:
            mu.extrinsics_keys = [*mu.extrinsics_keys, key]
        # On the actor in_keys so L2C2's CLEAN forward pass can re-run the encoder, and on the model
        # in_keys so the key is collected into the rollout batch at all.
        if key not in actor.in_keys:
            actor.in_keys.append(key)
        if key not in cfg.model.in_keys:
            cfg.model.in_keys.append(key)
        # CRITIC: orthogonal to the encoder routing, and free -- it removes the disturbance as an
        # unobserved confounder in the value function.
        if key not in cfg.model.critic.in_keys:
            cfg.model.critic.in_keys.append(key)

    # NO L2C2 obs_pair for either key: both are privileged and clean, so there is no noisy partner.
    # An unpaired key is fed identically to both forward passes, exactly as priv_root_height is.
    #
    # The lower-body L2C2 mask is NOT re-applied here. The terrain base already sets it and rescales
    # lambda by 17/29; running it twice would rescale twice and silently weaken the bound.

    # HARD-DISABLE ALL EVALUATION, exactly as mlp_bm_force_terrain_xprivgoal_2head_stockgains.py does.
    # The image fires a forced eval on every checkpoint LOAD (not only on the periodic cadence), and that
    # eval runs with the disturbance ACTIVE -- an out-of-distribution blow-up there returns non-finite
    # rewards and kills the run. Emptying evaluation_components early-returns BaseEvaluator.evaluate(),
    # covering the periodic path AND every restart. (Left ON in the run that died at ~epoch 4900.)
    cfg.evaluator.eval_metrics_every = 100_000_000
    cfg.evaluator.evaluation_components = {}

    # WIDEN THE EXTRINSICS ENCODER for the added wrench load. g1_slope_v1 tracks slopes well with a
    # 16-dim z_t over {terrain, priv_root_height}, so 16 is NOT the terrain bottleneck -- but here z_t
    # must ALSO absorb hand_force_ext + hand_torque_ext (+36 encoder inputs), four physical quantities
    # in the width that carried two. Bumping the latent alone would only re-slice the same 128-wide
    # encoder features into more outputs, so the encoder hidden is grown WITH it: capacity and
    # bottleneck move together, and the extra latent dims land on the wrench without cannibalising the
    # terrain encoding that already works at 16. Every downstream first layer (trunk + both heads) is
    # LazyLinear, so this widening is a FROM-SCRATCH retrain, not a resume of the 16-dim checkpoint.
    # Both knobs are env-tunable for A/B; set WRENCHCOMP_LATENT_DIM=16 to fall back to the terrain width.
    from dataclasses import replace

    mu.extrinsics_latent_dim = int(os.environ.get("WRENCHCOMP_LATENT_DIM", "24"))
    enc_widths = [int(u) for u in os.environ.get("WRENCHCOMP_ENCODER_UNITS", "384,192").split(",") if u.strip()]
    assert len(enc_widths) == len(mu.encoder_layers), (
        f"WRENCHCOMP_ENCODER_UNITS has {len(enc_widths)} widths but the encoder has "
        f"{len(mu.encoder_layers)} hidden layers"
    )
    # Rebuild rather than mutate in place: the terrain chain hands its layer list out by reference (same
    # reason extrinsics_keys is rebound above), so an in-place units write could mutate a module global.
    mu.encoder_layers = [replace(layer, units=w) for layer, w in zip(mu.encoder_layers, enc_widths, strict=True)]

    return cfg


# ---------------------------------------------------------------------------
# Inference. env_config is NOT re-run, so every env mutation above must be re-applied here.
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
    """Terrain inference overrides, then the wrench layer re-applied as a CONSTANT source.

    ONE config shape for every eval: the disturbance stays present as a constant wrench, set from
    FORCE_COMP_XYZ / WRENCH_COMP_TORQUE_XYZ and defaulting to ZERO on both channels. A zero wrench
    applies exactly nothing, so it IS the zero-wrench regression (gate 1) and the configuration a real
    deployment runs in, where the loads come from the physical world. Nonzero is the rejection sweep.

    THE OBS COMPONENTS MUST SURVIVE, AND HERE THAT IS STRICTER THAN ON FLAT GROUND. The flat
    force-compensation recipe POPS its privileged obs at inference, which is already a bug there: the
    critic's in_keys are not rewritten, and ``BaseAgent.setup`` materializes lazy modules with a FULL
    model forward, so a popped component is a hard KeyError before the rollout takes a step -- and
    dropping the keys from ``critic.in_keys`` instead fails on ``strict=True`` load. On THIS recipe the
    same components also feed the ENCODER, so popping them would break the ACTOR, not merely the
    critic: the trunk would receive a narrower z_t than the checkpoint's encoder was trained to
    produce. They are kept at their TRAINED widths, and they cost nothing -- the trunk's own input set
    is unchanged either way.
    """
    result = _terrain.apply_inference_overrides(
        robot_cfg, simulator_cfg, env_cfg, agent_cfg, terrain_cfg, motion_lib_cfg, scene_lib_cfg, args
    )

    _install_disturbance(env_cfg)
    hd = env_cfg.control_components["hand_disturbance"]
    hd.constant_force = True
    hd.adaptive_scale = False

    raw_f = os.environ.get("FORCE_COMP_XYZ", "").strip()
    raw_m = os.environ.get("WRENCH_COMP_TORQUE_XYZ", "").strip()
    hd.constant_force_xyz = _flatcomp._parse_xyz(raw_f) if raw_f else (0.0, 0.0, 0.0)
    hd.constant_torque_xyz = _flatcomp._parse_xyz(raw_m) if raw_m else (0.0, 0.0, 0.0)

    # Re-add both privileged observations at their trained widths, and re-apply the
    # torso-frame block so the reward set matches what was trained. Terminations are cleared for
    # inference by the terrain chain; the rebase is inert there, but x_priv stays well-defined because
    # the terrain control still runs its IK.
    _add_wrench_obs(env_cfg)
    _install_torso_frame_upper_body(env_cfg, robot_cfg)

    print(
        f"[wrenchcomp_terrain] inference: constant wrench per hand -- force {hd.constant_force_xyz} N, "
        f"moment {hd.constant_torque_xyz} N.m (world frame)"
    )
    return result
