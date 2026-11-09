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
"""Force-tracking foundation with a frozen flow policy and a trainable latent.

Shared environment helpers are also used by the direct PPO teachers. The optional
legacy latent-policy path requires an explicit FLOW_CHECKPOINT."""

import argparse
import os
from pathlib import Path

import torch
from protomotions.components.motion_lib import MotionLibConfig
from protomotions.components.scene_lib import SceneLibConfig
from protomotions.components.terrains.config import TerrainConfig
from protomotions.envs.base_env.config import EnvConfig
from protomotions.robot_configs.base import RobotConfig
from protomotions.simulator.base_simulator.config import SimulatorConfig

from experiments.mimic import mlp_bm_l2c2_global_track_gait_richobs as _base_mimic

# Rich-obs mimic recipe: the frozen model's training env (proprio + goal must match it).

LATENT_DIM = 32
FLOW_NOISE_DIM = 29  # flow base action-space noise width (== frozen model num_out)
_DEFAULT_FLOW_CKPT = ""  # Optional legacy helper; explicit FLOW_CHECKPOINT is required if used.


def _flow_checkpoint() -> str:
    """Resolve FLOW_CHECKPOINT (abs, or relative to bundle root / PM_ASSET_ROOT)."""
    raw = os.environ.get("FLOW_CHECKPOINT", _DEFAULT_FLOW_CKPT)
    if not raw or os.path.isabs(raw):
        return raw
    bundle_root = Path(__file__).resolve().parents[2]
    candidate = bundle_root / raw
    if candidate.is_file():
        return str(candidate)
    pm_asset_root = os.environ.get("PM_ASSET_ROOT")
    if pm_asset_root and (Path(pm_asset_root) / raw).is_file():
        return str(Path(pm_asset_root) / raw)
    return raw


def _hand_body_ids(robot_cfg: RobotConfig, hand_body_names) -> torch.Tensor:
    body_names = robot_cfg.kinematic_info.body_names
    return torch.tensor([body_names.index(n) for n in hand_body_names], dtype=torch.long)


# ---------------------------------------------------------------------------
# Pass-throughs to the rich-obs base (terrain / scene / motion / robot+sim DR).
# ---------------------------------------------------------------------------
terrain_config = _base_mimic.terrain_config
scene_lib_config = _base_mimic.scene_lib_config
motion_lib_config = _base_mimic.motion_lib_config
configure_robot_and_simulator = _base_mimic.configure_robot_and_simulator


# ---------------------------------------------------------------------------
# Environment: rich-obs mimic + the hand-force stack (verbatim from mlp_bm_l2c2_force).
# ---------------------------------------------------------------------------
def env_config(robot_cfg: RobotConfig, args: argparse.Namespace) -> EnvConfig:
    from protomotions.envs.context_views import EnvContext
    from protomotions.envs.mdp_component import MdpComponent
    from protomotions.envs.rewards import compute_relative_body_pos_rew
    from tasks.force_track.context import HandForce
    from tasks.force_track.control import HandForceControlConfig
    from tasks.force_track.obs import compute_hand_force_obs
    from tasks.force_track.rewards import compute_hand_force_reward, compute_hand_pos_perp_reward

    cfg = _base_mimic.env_config(robot_cfg, args)

    hand_body_names = HandForceControlConfig().hand_body_names
    hand_body_ids = _hand_body_ids(robot_cfg, hand_body_names)

    # --- control: publishes force_cmd / force_meas / n_hat / force_err on `hand_force` and
    #     applies the moving-anchor virtual spring at the hands (DR'd contact stiffness).
    # local_frame_lead: measure the hand lead (-> spring force) relative to each body's own
    # anchor, so force is decoupled from global root tracking drift (not the raw world
    # displacement). Changes the trained dynamics -> requires a fresh train (the world-frame
    # g1_force_richobs checkpoint is NOT compatible with this).
    cfg.control_components["hand_force"] = HandForceControlConfig(
        hand_body_names=hand_body_names,
        local_frame_lead=True,
        # Magnitude curriculum: start at 25% of max_force, ramp to full over ~4000 control
        # steps so the policy learns to exert force at all before facing large-force/lead.
        force_curriculum_steps=4000,
        force_curriculum_start=0.25,
    )

    # --- observations: commanded + exerted(MCC) hand force, both deployable (torso-yaw); a
    #     newest-first T-step history so F_meas is usable feedback. NOT part of the L2C2 pairs.
    cfg.observation_components["hand_force_cmd"] = MdpComponent(
        compute_func=compute_hand_force_obs,
        dynamic_vars={"force": HandForce.force_cmd_hist},
        static_params={"scale": 0.02},
    )
    cfg.observation_components["hand_force_meas"] = MdpComponent(
        compute_func=compute_hand_force_obs,
        dynamic_vars={"force": HandForce.force_meas_hist},
        static_params={"scale": 0.02},
    )

    # --- hands LEAVE position tracking so the force axis is free (hybrid control): rebuild
    #     relative_body_pos over non-hand bodies only (drop region weights on this term).
    body_names = robot_cfg.kinematic_info.body_names
    hand_id_set = set(hand_body_ids.tolist())
    non_hand_ids = torch.tensor([i for i in range(len(body_names)) if i not in hand_id_set], dtype=torch.long)
    cfg.reward_components["relative_body_pos"] = MdpComponent(
        compute_func=compute_relative_body_pos_rew,
        dynamic_vars={
            "current_rigid_body_pos": EnvContext.current.rigid_body_pos,
            "ref_rigid_body_pos": EnvContext.mimic.ref_state.rigid_body_pos,
            "current_anchor_rot": EnvContext.current.anchor_rot,
            "ref_rigid_body_rot": EnvContext.mimic.ref_state.rigid_body_rot,
            "current_anchor_pos": EnvContext.current.anchor_pos,
            "anchor_idx": EnvContext.mimic.anchor_idx,
        },
        static_params={"weight": 1.0, "sigma": 0.3, "body_indices": non_hand_ids},
    )

    # --- force reward: exerted force matches command ALONG the push axis n_hat (tolerance is a
    #     position-lead width scaled by the per-hand stiffness so it stays achievable across DR).
    cfg.reward_components["hand_force"] = MdpComponent(
        compute_func=compute_hand_force_reward,
        # force_cmd enables ACTIVE-GATING (no free reward on no-force steps); sigma_F_max caps
        # the tolerance so large forces are actually penalized when missed (see rewards.py).
        dynamic_vars={
            "force_err": HandForce.force_err,
            "k_v": HandForce.k_v,
            "force_cmd": HandForce.force_cmd,
        },
        static_params={"weight": 1.5, "sigma_x": 0.0125, "sigma_F_max": 5.0},
    )
    # --- position reward: hands track the reference PERPENDICULAR to n_hat (full 3-D when no
    #     force is active, since the control sets n_hat = 0 then).
    cfg.reward_components["hand_pos_perp"] = MdpComponent(
        compute_func=compute_hand_pos_perp_reward,
        dynamic_vars={
            "current_rigid_body_pos": EnvContext.current.rigid_body_pos,
            "ref_rigid_body_pos": EnvContext.mimic.ref_state.rigid_body_pos,
            "n_hat_w": HandForce.n_hat_w,
        },
        static_params={"weight": 1.0, "sigma_x": 0.05, "hand_body_ids": hand_body_ids},
    )

    return cfg


# ---------------------------------------------------------------------------
# Agent: latent-residual PPO over the frozen flow + mimic encoder + decoder.
# ---------------------------------------------------------------------------
def agent_config(robot_config: RobotConfig, env_config: EnvConfig, args: argparse.Namespace):
    from protomotions.agents.base_agent.config import OptimizerConfig
    from protomotions.agents.common.config import MLPLayerConfig, MLPWithConcatConfig
    from protomotions.agents.evaluators.config import MimicEvaluatorConfig, MotionWeightsRulesConfig
    from protomotions.agents.ppo.config import AdaptiveLRConfig, AdvantageNormalizationConfig, PPOActorConfig
    from protomotions.envs.component_factories import (
        anchor_height_error_metric_factory,
        anchor_ori_metric_factory,
        anchor_pos_metric_factory,
        gr_error_factory,
        gt_error_factory,
        max_joint_error_factory,
        relative_body_pos_metric_factory,
    )
    from tasks.common.force_latent_track import ForceLatentTrackAgentConfig, ForceLatentTrackModelConfig

    # Frozen model's proprio + mimic goal (must match g1_flow_enc; asserted at runtime).
    proprio_keys = [
        "noisy_reduced_coords_obs",
        "historical_previous_processed_actions",
        "noisy_historical_reduced_coords_obs",
    ]
    mimic_goal = "noisy_mimic_reduced_coords_target_poses"
    force_obs = ["hand_force_cmd", "hand_force_meas"]
    # NEW encoder sees proprio + mimic goal + the force command/measurement -> latent residual.
    task_obs = [*proprio_keys, mimic_goal, *force_obs]
    critic_obs = [
        "max_coords_obs",
        "mimic_max_coords_target_poses",
        "historical_previous_processed_actions",
        *force_obs,
    ]

    actor_config = PPOActorConfig(
        num_out=LATENT_DIM,
        actor_logstd=-2.9,
        learnable_std=True,
        in_keys=task_obs,
        mu_key="latent_trunk_out",
        mu_model=MLPWithConcatConfig(
            in_keys=task_obs,
            normalize_obs=True,
            norm_clamp_value=5,
            out_keys=["latent_trunk_out"],
            num_out=LATENT_DIM,
            layers=[MLPLayerConfig(units=1024, activation="relu") for _ in range(6)],
        ),
    )

    critic_config = MLPWithConcatConfig(
        in_keys=critic_obs,
        out_keys=["value"],
        normalize_obs=True,
        norm_clamp_value=5.0,
        num_out=1,
        layers=[MLPLayerConfig(units=1024, activation="relu") for _ in range(4)],
    )

    model = ForceLatentTrackModelConfig(
        # initial_noise (flow base seed) is injected by the agent; the frozen model's proprio +
        # goal keys are already in task_obs.
        in_keys=[*task_obs, *critic_obs, "initial_noise"],
        out_keys=["action", "mean_action", "neglogp", "value", "latent_action"],
        actor=actor_config,
        critic=critic_config,
        actor_optimizer=OptimizerConfig(_target_="torch.optim.Adam", lr=2e-5, betas=(0.95, 0.99)),
        critic_optimizer=OptimizerConfig(_target_="torch.optim.Adam", lr=1e-4, betas=(0.95, 0.99)),
        flow_checkpoint=_flow_checkpoint(),
        latent_dim=LATENT_DIM,
        flow_noise_dim=FLOW_NOISE_DIM,
    )

    return ForceLatentTrackAgentConfig(
        model=model,
        normalize_rewards=False,
        adaptive_lr=AdaptiveLRConfig(enabled=False),
        batch_size=args.batch_size,
        num_mini_epochs=2,
        training_max_steps=args.training_max_steps,
        gradient_clip_val=50.0,
        clip_critic_loss=True,
        evaluator=MimicEvaluatorConfig(
            num_eval_motions=100,
            # Periodic eval OFF: the g1_flow_enc image (sha-42be534) predates the mimic-eval
            # subset-buffer fix, so eval allocates full-library buffers and OOMs at 8192 envs.
            # (It only reports mimic metrics, not force; watch the W&B reward curves instead.)
            eval_metrics_every=None,
            save_predicted_motion_lib_every=None,
            evaluation_components={
                "anchor_pos": anchor_pos_metric_factory(),
                "anchor_ori": anchor_ori_metric_factory(),
                "relative_body_pos": relative_body_pos_metric_factory(),
                "anchor_height_error": anchor_height_error_metric_factory(threshold=0.25),
                "gt_error": gt_error_factory(),
                "gr_error": gr_error_factory(),
                "max_joint_error": max_joint_error_factory(),
            },
            motion_weights_rules=MotionWeightsRulesConfig(
                motion_weights_update_success_discount=0.999,
                motion_weights_update_failure_discount=0,
            ),
        ),
        advantage_normalization=AdvantageNormalizationConfig(enabled=True, shift_mean=True),
    )


# ---------------------------------------------------------------------------
# Inference overrides: rich-obs base (clean obs swap etc.), then hold a fixed hand force.
# ---------------------------------------------------------------------------
def apply_inference_overrides(
    robot_cfg: RobotConfig,
    simulator_cfg: SimulatorConfig,
    env_cfg,
    agent_cfg,
    terrain_cfg: TerrainConfig,
    motion_lib_cfg: MotionLibConfig,
    scene_lib_cfg: SceneLibConfig,
    args: argparse.Namespace,
):
    _base_mimic.apply_inference_overrides(
        robot_cfg, simulator_cfg, env_cfg, agent_cfg, terrain_cfg, motion_lib_cfg, scene_lib_cfg, args
    )

    raw = os.environ.get("HAND_FORCE_XYZ", "0,0,0")
    fxyz = tuple(float(v) for v in raw.split(","))
    if len(fxyz) != 3:
        raise ValueError(f"HAND_FORCE_XYZ must be 'fx,fy,fz', got {raw!r}")
    hf = env_cfg.control_components["hand_force"]
    hf.constant_force = True
    hf.constant_force_xyz = fxyz
