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
"""Terrain-conformed motion tracking with a privileged two-head PPO actor.

The terrain encoder supplies a latent to a shared trunk with policy and reference
reconstruction heads. The rich_obs extension adds histories and gait tracking."""

import argparse

import torch
from protomotions.components.motion_lib import MotionLibConfig
from protomotions.components.scene_lib import SceneLibConfig
from protomotions.components.terrains.config import CombineMode, TerrainConfig, TerrainSimConfig
from protomotions.envs.base_env.config import EnvConfig
from protomotions.robot_configs.base import RobotConfig
from protomotions.simulator.base_simulator.config import (
    ActionNoiseDomainRandomizationConfig,
    CenterOfMassDomainRandomizationConfig,
    DomainRandomizationConfig,
    FrictionDomainRandomizationConfig,
    PushDomainRandomizationConfig,
    RobotNoiseConfig,
    SimulatorConfig,
)
from tasks.common.two_head_extrinsics_track import TwoHeadExtrinsicsPPOConfig

# Deployable proprioception + flat mimic goal fed straight into the actor trunk (running-normalized).
DEPLOY_KEYS = [
    "noisy_reduced_coords_obs",
    "noisy_mimic_reduced_coords_target_poses",
    "historical_previous_processed_actions",
]

# Privileged (non-deployable) input encoded into the RMA latent z_t: the base-frame terrain height
# scan, always exposed by TerrainObs. Phase 2 would distill this into an adaptation module.
EXTRINSICS_KEYS = ["terrain"]

# Anchor slope-conform: 0.0 = torso stays gravity-upright (legs+feet absorb the slope). Feet always
# conform fully to the slope regardless. See tasks.terrain_mimic.control.TerrainMimicControlConfig.
ANCHOR_SLOPE_CONFORM = 0.0

# Reconstruction-loss weight for the decoder head (must stay > 0 so the head's params are used).
RECON_COEF = 0.1


def _nonanchor_body_ids(robot_cfg: RobotConfig) -> torch.Tensor:
    """All body indices except the anchor — the whole-body rows the decoder head reconstructs."""
    body_names = robot_cfg.kinematic_info.body_names
    anchor_idx = robot_cfg.anchor_body_index
    return torch.tensor([i for i in range(len(body_names)) if i != anchor_idx], dtype=torch.long)


def _recon_out_dim(robot_cfg: RobotConfig) -> int:
    """Decoder head width: K non-anchor bodies * 6 (3 position + 3 orientation exp-map per body)."""
    return int(_nonanchor_body_ids(robot_cfg).numel()) * 6


def terrain_config(args: argparse.Namespace):
    """Terrain restricted to FLAT + SMOOTH SLOPES only (no rough/stairs/discrete).

    num_levels rows of increasing slope steepness; envs spawn across all rows (no curriculum), giving
    the extrinsics encoder the full steepness distribution and x_priv a range of slope conforms.
    Smooth-slope-only is required: the upright-torso x_priv assumes a locally planar, gravity-benign
    surface (stairs/discrete would make the flat clip's posture out of distribution).
    """
    return TerrainConfig(
        num_levels=5,
        # [smooth slope, rough slope, stairs up, stairs down, discrete, stepping, poles, flat]
        terrain_proportions=[0.50, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.50],
        sim_config=TerrainSimConfig(
            static_friction=1.0,
            dynamic_friction=1.0,
            restitution=0.0,
            combine_mode=CombineMode.MULTIPLY,
        ),
    )


def scene_lib_config(args: argparse.Namespace):
    """Build scene library configuration."""
    scene_file = args.scenes_file if hasattr(args, "scenes_file") else None
    return SceneLibConfig(scene_file=scene_file)


def motion_lib_config(args: argparse.Namespace):
    """Build motion library configuration."""
    return MotionLibConfig(motion_file=args.motion_file)


def env_config(robot_cfg: RobotConfig, args: argparse.Namespace) -> EnvConfig:
    """Terrain-conforming mimic env: flat x_ref obs, x_priv global-track reward, RMA heightmap."""
    from protomotions.envs.action import make_bm_pd_action_config
    from protomotions.envs.component_factories import (
        action_smoothness_factory,
        max_coords_obs_factory,
        mimic_target_poses_max_coords_factory,
        mimic_target_poses_reduced_coords_factory,
        previous_actions_factory,
        reduced_coords_obs_factory,
    )
    from protomotions.envs.context_views import EnvContext
    from protomotions.envs.mdp_component import MdpComponent
    from protomotions.envs.motion_manager.config import MimicMotionManagerConfig
    from protomotions.envs.rewards import compute_soft_pos_limit_rew
    from tasks.terrain_mimic.context import TerrainBrace
    from tasks.terrain_mimic.control import TerrainMimicControlConfig
    from tasks.terrain_mimic.obs import compute_priv_wb_delta_obs
    from tasks.terrain_mimic.rewards import (
        anchor_height_error_xpriv_term_factory,
        anchor_ori_error_xpriv_term_factory,
        anchor_pos_error_xpriv_term_factory,
        global_anchor_ori_xpriv_rew_factory,
        global_anchor_pos_xpriv_rew_factory,
        global_body_ang_vel_xpriv_rew_factory,
        global_body_lin_vel_xpriv_rew_factory,
        relative_body_ori_xpriv_rew_factory,
        relative_body_pos_xpriv_rew_factory,
    )

    # Terrain-conforming mimic control: builds the flat x_ref context (for the actor obs) AND runs the
    # whole-body IK to publish x_priv (ctx.terrain_brace) for the reward/termination.
    control_components = {
        "mimic": TerrainMimicControlConfig(
            bootstrap_on_episode_end=True,
            future_steps=[1, 2, 4, 8],
            anchor_slope_conform=ANCHOR_SLOPE_CONFORM,
        )
    }

    observation_components = {
        # Actor observations (noisy) — reduced coords proprioception (deployable: no root height/vel).
        "noisy_reduced_coords_obs": reduced_coords_obs_factory(
            use_noisy=True, root_height_obs=False, root_vel_obs=False
        ),
        # Actor target poses (x_ref) — reduced coords, no XY offset, multi-horizon (the FLAT clip).
        "noisy_mimic_reduced_coords_target_poses": mimic_target_poses_reduced_coords_factory(
            use_noisy=True, include_dof_vel=True, include_xy_offset=False
        ),
        # Clean counterparts for L2C2.
        "clean_reduced_coords_obs": reduced_coords_obs_factory(
            use_noisy=False, root_height_obs=False, root_vel_obs=False
        ),
        "clean_mimic_reduced_coords_target_poses": mimic_target_poses_reduced_coords_factory(
            use_noisy=False, include_dof_vel=True, include_xy_offset=False
        ),
        # Critic observations (clean) — full max coords + target poses (privileged).
        "max_coords_obs": max_coords_obs_factory(
            use_noisy=False, local_obs=True, root_height_obs=True, observe_contacts=False
        ),
        "mimic_max_coords_target_poses": mimic_target_poses_max_coords_factory(
            use_noisy=False, with_velocities=True, with_relative=True
        ),
        # Common observation (processed action after tanh/clamp).
        "historical_previous_processed_actions": previous_actions_factory(history_steps=1, processed=True),
        # Decoder-head supervised target: the whole-body x_ref -> x_priv terrain-brace delta. Buffered
        # via the critic in_keys (wired in agent_config) so it is available as the label at update time.
        "priv_wb_delta": MdpComponent(
            compute_func=compute_priv_wb_delta_obs,
            dynamic_vars={
                "x_priv_bodies": TerrainBrace.x_priv_bodies,
                "x_priv_rot": TerrainBrace.x_priv_rot,
                "ref_body_pos": EnvContext.mimic.ref_state.rigid_body_pos,
                "ref_body_rot": EnvContext.mimic.ref_state.rigid_body_rot,
            },
            static_params={
                "body_ids": _nonanchor_body_ids(robot_cfg),
                "anchor_idx": robot_cfg.anchor_body_index,
            },
        ),
    }

    # Termination components — all retargeted to x_priv (terrain-corrected), so valid on slopes.
    termination_components = {
        "fall": anchor_height_error_xpriv_term_factory(threshold=0.25),
        "anchor_pos": anchor_pos_error_xpriv_term_factory(threshold=0.5),
        "anchor_ori": anchor_ori_error_xpriv_term_factory(threshold=0.8),
    }

    # Reward components — the mlp_bm_l2c2_global_track recipe VERBATIM, retargeted onto x_priv. Because
    # x_priv is the correct slope pose, world-frame global tracking of it is well-posed (no de-tilt).
    reward_components = {
        "global_anchor_pos": global_anchor_pos_xpriv_rew_factory(weight=0.5, sigma=0.3),
        "global_anchor_ori": global_anchor_ori_xpriv_rew_factory(weight=0.5, sigma=0.4),
        "relative_body_pos": relative_body_pos_xpriv_rew_factory(weight=1.0, sigma=0.3, use_region_weights=True),
        "relative_body_ori": relative_body_ori_xpriv_rew_factory(weight=1.0, sigma=0.4, use_region_weights=True),
        "body_lin_vel": global_body_lin_vel_xpriv_rew_factory(weight=1.0, sigma=1.0, use_region_weights=True),
        "body_ang_vel": global_body_ang_vel_xpriv_rew_factory(weight=1.0, sigma=3.14, use_region_weights=True),
        "action_rate": action_smoothness_factory(weight=-0.1),
        "limits_dof_pos": MdpComponent(
            compute_func=compute_soft_pos_limit_rew,
            dynamic_vars={"dof_pos": EnvContext.current.dof_pos},
            static_params={
                "weight": -10.0,
                "dof_limits_lower": robot_cfg.kinematic_info.dof_limits_lower,
                "dof_limits_upper": robot_cfg.kinematic_info.dof_limits_upper,
            },
        ),
    }

    return EnvConfig(
        ref_contact_smooth_window=7,
        max_episode_length=1000,
        num_state_history_steps=1,
        control_components=control_components,
        observation_components=observation_components,
        termination_components=termination_components,
        reward_components=reward_components,
        action_config=make_bm_pd_action_config(robot_cfg),
        motion_manager=MimicMotionManagerConfig(
            init_start_prob=0.2,
            resample_on_reset=True,
            realign_motion_with_humanoid_on_each_step=False,
        ),
    )


def agent_config(
    robot_config: RobotConfig, env_config: EnvConfig, args: argparse.Namespace
) -> TwoHeadExtrinsicsPPOConfig:
    """From-scratch RMA two-head PPO: ExtrinsicsEncoder trunk + policy head + x_priv decoder head."""
    from protomotions.agents.base_agent.config import OptimizerConfig
    from protomotions.agents.common.config import MLPLayerConfig, MLPWithConcatConfig
    from protomotions.agents.evaluators.config import MimicEvaluatorConfig, MotionWeightsRulesConfig
    from protomotions.agents.ppo.config import (
        AdaptiveLRConfig,
        AdvantageNormalizationConfig,
        L2C2Config,
        PPOActorConfig,
        PPOModelConfig,
    )
    from protomotions.envs.component_factories import (
        anchor_height_error_metric_factory,
        anchor_ori_metric_factory,
        anchor_pos_metric_factory,
        gr_error_factory,
        gt_error_factory,
        max_joint_error_factory,
        relative_body_pos_metric_factory,
    )
    from tasks.common.two_head_extrinsics_track import TwoHeadExtrinsicsMLPConfig, wire_recon_target_buffering

    recon_out_dim = _recon_out_dim(robot_config)

    # Actor — RMA extrinsics-encoder trunk with a policy head (action) + a decoder head (x_priv delta).
    # in_keys MUST list DEPLOY_KEYS + EXTRINSICS_KEYS so L2C2's clean forward pass can re-run the
    # encoder. Only DEPLOY_KEYS go in mu_model.in_keys (normalized trunk inputs); EXTRINSICS_KEYS go in
    # extrinsics_keys (encoded, not obs-normalized).
    actor_config = PPOActorConfig(
        num_out=robot_config.kinematic_info.num_dofs,
        actor_logstd=-2.9,
        learnable_std=True,
        in_keys=DEPLOY_KEYS + EXTRINSICS_KEYS,
        mu_key="actor_trunk_out",
        mu_model=TwoHeadExtrinsicsMLPConfig(
            in_keys=list(DEPLOY_KEYS),
            extrinsics_keys=list(EXTRINSICS_KEYS),
            encoder_layers=[
                MLPLayerConfig(units=256, activation="elu"),
                MLPLayerConfig(units=128, activation="elu"),
            ],
            extrinsics_latent_dim=16,
            normalize_obs=True,
            norm_clamp_value=5,
            out_keys=["actor_trunk_out", "x_priv_hat"],
            num_out=robot_config.number_of_actions,
            # Shared trunk over concat[norm(proprio+x_ref), z_t]; then per-head hidden layers.
            layers=[MLPLayerConfig(units=1024, activation="relu") for _ in range(4)],
            policy_head_layers=[MLPLayerConfig(units=512, activation="relu") for _ in range(2)],
            decoder_head_layers=[MLPLayerConfig(units=512, activation="relu") for _ in range(2)],
            recon_out_dim=recon_out_dim,
            recon_out_key="x_priv_hat",
        ),
    )

    # Critic — clean max-coords + target poses + prev action + RAW terrain scan + the buffered
    # x_priv-delta target (privileged; discarded at deploy; no encoder needed).
    critic_config = MLPWithConcatConfig(
        in_keys=[
            "max_coords_obs",
            "mimic_max_coords_target_poses",
            "historical_previous_processed_actions",
            "terrain",
        ],
        out_keys=["value"],
        normalize_obs=True,
        norm_clamp_value=5.0,
        num_out=1,
        layers=[MLPLayerConfig(units=1024, activation="relu") for _ in range(4)],
    )

    agent_config: TwoHeadExtrinsicsPPOConfig = TwoHeadExtrinsicsPPOConfig(
        model=PPOModelConfig(
            in_keys=[
                # Noisy observations for actor
                "noisy_reduced_coords_obs",
                "noisy_mimic_reduced_coords_target_poses",
                # Clean observations for L2C2
                "clean_reduced_coords_obs",
                "clean_mimic_reduced_coords_target_poses",
                # Clean observations for critic
                "max_coords_obs",
                "mimic_max_coords_target_poses",
                # Privileged terrain height scan (actor encoder + critic)
                "terrain",
                # Shared observation (processed actions after tanh/clamp)
                "historical_previous_processed_actions",
            ],
            out_keys=["action", "mean_action", "neglogp", "value"],
            actor=actor_config,
            critic=critic_config,
            actor_optimizer=OptimizerConfig(_target_="torch.optim.Adam", lr=2e-5, betas=(0.95, 0.99)),
            critic_optimizer=OptimizerConfig(_target_="torch.optim.Adam", lr=1e-4, betas=(0.95, 0.99)),
        ),
        normalize_rewards=False,
        adaptive_lr=AdaptiveLRConfig(enabled=False),
        batch_size=args.batch_size,
        num_mini_epochs=2,
        training_max_steps=args.training_max_steps,
        gradient_clip_val=50.0,
        clip_critic_loss=True,
        recon_coef=RECON_COEF,
        recon_pred_key="x_priv_hat",
        recon_target_key="priv_wb_delta",
        l2c2=L2C2Config(
            enabled=True,
            lambda_l2c2=1.0,
            obs_pairs={
                "noisy_reduced_coords_obs": "clean_reduced_coords_obs",
                "noisy_mimic_reduced_coords_target_poses": "clean_mimic_reduced_coords_target_poses",
            },
        ),
        evaluator=MimicEvaluatorConfig(
            num_eval_motions=100,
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
    # Buffer the reconstruction target (priv_wb_delta) via the critic in_keys and declare x_priv_hat.
    wire_recon_target_buffering(agent_config, recon_target_key="priv_wb_delta")
    return agent_config


def configure_robot_and_simulator(robot_cfg: RobotConfig, simulator_cfg: SimulatorConfig, args: argparse.Namespace):
    """Configure robot and simulator (G1 default anchor torso_link). Same DR as the terrain RMA recipe.

    The extrinsics encoder learns to compensate for slope + friction + pushes from the privileged
    terrain scan.
    """
    robot_cfg.update_fields(contact_bodies=["all_left_foot_bodies", "all_right_foot_bodies"])

    robot_cfg.reset_noise = RobotNoiseConfig(
        dof_pos_noise=0.1,
        root_pos_noise=[0.05, 0.05, 0.01],
        root_rot_noise=[0.1, 0.1, 0.2],
        root_vel_noise=[0.1, 0.1, 0.05],
        root_ang_vel_noise=[0.1, 0.1, 0.1],
    )

    simulator_cfg.domain_randomization = DomainRandomizationConfig(
        action_noise=ActionNoiseDomainRandomizationConfig(
            action_noise_range=(-0.025, 0.025), dof_names=[".*"], dof_indices=None
        ),
        friction=FrictionDomainRandomizationConfig(
            num_buckets=64,
            static_friction_range=(0.3, 1.6),
            dynamic_friction_range=(0.3, 1.2),
            restitution_range=(0.0, 0.5),
            body_names=[".*"],
            body_indices=None,
        ),
        center_of_mass=CenterOfMassDomainRandomizationConfig(
            com_range={"x": (-0.025, 0.025), "y": (-0.05, 0.05), "z": (-0.05, 0.05)},
            body_names=robot_cfg.common_naming_to_robot_body_names["torso_body_name"],
            body_indices=None,
        ),
        observation_noise=RobotNoiseConfig(
            dof_pos_noise=0.01,
            dof_vel_noise=0.5,
            anchor_ang_vel_noise=0.2,
            anchor_rot_noise=0.05,
        ),
        push=PushDomainRandomizationConfig(
            push_interval_range=(1.0, 3.0),
            max_linear_velocity=(0.5, 0.5, 0.2),
            max_angular_velocity=(0.52, 0.52, 0.78),
        ),
    )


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
    """Inference overrides.

    Removes the clean L2C2 obs (noise disabled at inference) and swaps the noisy actor obs for clean.
    Keeps the privileged ``terrain`` obs and the ``priv_wb_delta`` target: the Phase-1 teacher is a
    sim-only policy that reads the true terrain scan (the deployable student that regresses it from
    proprioception is Phase 2). The x_priv IK still runs (it drives the reward + the priv target); at
    inference the reward is inert but x_priv remains well-defined.
    """
    from protomotions.envs.component_factories import (
        mimic_target_poses_reduced_coords_factory,
        reduced_coords_obs_factory,
    )

    if hasattr(env_cfg, "termination_components") and env_cfg.termination_components:
        env_cfg.termination_components = {}

    env_cfg.max_episode_length = 1000000
    env_cfg.motion_manager.resample_on_reset = True
    env_cfg.motion_manager.init_start_prob = 1.0

    terrain_cfg.sim_config = TerrainSimConfig(
        static_friction=1.0,
        dynamic_friction=1.0,
        restitution=0.0,
        combine_mode=CombineMode.AVERAGE,
    )
    simulator_cfg.domain_randomization = None

    env_cfg.observation_components["noisy_reduced_coords_obs"] = reduced_coords_obs_factory(
        use_noisy=False, root_height_obs=False, root_vel_obs=False
    )
    env_cfg.observation_components["noisy_mimic_reduced_coords_target_poses"] = (
        mimic_target_poses_reduced_coords_factory(use_noisy=False, include_dof_vel=True, include_xy_offset=False)
    )

    for key in ["clean_reduced_coords_obs", "clean_mimic_reduced_coords_target_poses"]:
        env_cfg.observation_components.pop(key, None)
