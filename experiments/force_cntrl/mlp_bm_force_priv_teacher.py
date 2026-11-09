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
"""Privileged force-tracking PPO foundation.

Adds compliance extrinsics and reference-adaptation observations to the rich
motion tracker. Stock-gain direct teachers reuse its environment builders."""

import argparse

import torch
from protomotions.robot_configs.base import RobotConfig

from experiments.force_cntrl import mlp_bm_force_latent_track as _force
from experiments.mimic import mlp_bm_l2c2_global_track_gait_richobs as _richobs

# Reuse the force env stack (rich-obs mimic + hand-force control/obs/rewards) verbatim.
# Rich-obs mimic recipe (base agent config to mutate into the ExtrinsicsEncoder teacher).


# Force obs fed to pi_theta (deployable; the PDF feeds F_cmd, F_meas to the policy). NOT privileged.
_FORCE_OBS = ["hand_force_cmd", "hand_force_meas"]
# Privileged obs. The ACTOR's encoder sees only K_v (the "bridge") -- NOT x_priv. This forces the
# teacher to RECONSTRUCT the arm displacement (x_priv = x_ref + F_cmd/K_v) from x_ref (the mimic
# goal, in the trunk) + F_cmd (force obs, in the trunk) + this stiffness, and to VERIFY it with
# F_meas -- instead of being handed the answer and open-loop tracking it. This mirrors SoftMimic
# (observe the reference + commanded stiffness, LEARN the displacement) and keeps the deployable
# closed-loop force skill in pi_theta, which the RMA student can actually reconstruct. x_priv
# (priv_arm_pos) is kept for the CRITIC only (asymmetric value fn; no actor shortcut). The REWARD
# is still computed on x_priv (env_config retargeting, unchanged).
_ACTOR_PRIV_KEYS = ["k_v_obs"]  # actor's privileged encoder input -> z_priv (K_v only)
_CRITIC_PRIV_KEYS = ["priv_arm_pos", "k_v_obs"]  # critic sees the full privileged state

# FORCE reward form. True: direct (negative) MSE penalty -(force_err/scale)^2 -- a NON-SATURATING
# gradient that DRIVES discovery (a not-pushing hand is pulled toward F_cmd), and needs NO sigma
# curriculum. False: the Gaussian exp(-err^2/sigma^2) with the sigma curriculum (legacy). The MSE
# form directly targets the slow-discovery symptom seen with the K_v-only encoder.
_USE_MSE_FORCE_REWARD = True
_MSE_FORCE_WEIGHT = 3.0  # penalty scale (was 6.0 for the exp bonus; tune vs the tracking terms)
_MSE_FORCE_SCALE = 50.0  # N; ~max commanded force so the undershoot range maps to [-1, 0]


# ---------------------------------------------------------------------------
# Pass-throughs -- terrain / scene / motion / robot+sim / inference from the force base.
# ---------------------------------------------------------------------------
terrain_config = _force.terrain_config
scene_lib_config = _force.scene_lib_config
motion_lib_config = _force.motion_lib_config
configure_robot_and_simulator = _force.configure_robot_and_simulator
apply_inference_overrides = _force.apply_inference_overrides


def _arm_body_ids(robot_cfg: RobotConfig) -> torch.Tensor:
    """IK-governed body rows retargeted to x_priv / exposed to pi_phi: elbow -> wrist -> hand
    (both arms). Shoulders barely move for delta <= max_lead, so they keep their x_ref target."""
    names = robot_cfg.kinematic_info.body_names
    keep = ("elbow", "wrist", "rubber_hand")
    return torch.tensor([i for i, n in enumerate(names) if any(k in n for k in keep)], dtype=torch.long)


def _hand_body_ids(robot_cfg: RobotConfig) -> torch.Tensor:
    """The force-generating end-effector bodies (rubber hands) -- tight x_priv tracking target."""
    names = robot_cfg.kinematic_info.body_names
    return torch.tensor([i for i, n in enumerate(names) if "rubber_hand" in n], dtype=torch.long)


def _arm_dof_ids(robot_cfg: RobotConfig) -> list[int]:
    """ACTION (DoF) indices of both arm chains: shoulder -> elbow -> wrist (num_out == num_dofs,
    so the action index equals the DoF index). These are the dims that must EXPLORE the 8-15cm
    hand lead to x_priv; the legs/waist keep the tight tracking std. Shoulders ARE included here
    (unlike _arm_body_ids, which drops them from the x_priv IK) because shoulder motion is what
    gives the hand the Cartesian range to reach the lead."""
    dof_names = robot_cfg.kinematic_info.dof_names
    keep = ("shoulder", "elbow", "wrist")
    return [i for i, n in enumerate(dof_names) if any(k in n for k in keep)]


# ---------------------------------------------------------------------------
# Environment: force stack + x_priv IK, retargeted tracking reward, privileged obs.
# ---------------------------------------------------------------------------
def env_config(robot_cfg: RobotConfig, args: argparse.Namespace):
    from protomotions.envs.context_views import EnvContext
    from protomotions.envs.mdp_component import MdpComponent
    from protomotions.envs.rewards import compute_relative_body_ori_rew, compute_relative_body_pos_rew
    from tasks.force_track.context import HandForce
    from tasks.force_track.obs import compute_k_v_obs, compute_priv_arm_pos_obs
    from tasks.force_track.rewards import (
        compute_hand_force_mse_reward,
        compute_relative_body_ori_priv_rew,
        compute_relative_body_pos_priv_rew,
    )

    cfg = _force.env_config(robot_cfg, args)
    arm_ids = _arm_body_ids(robot_cfg)

    # --- turn on the privileged x_priv IK in the hand-force control (off for the residual exps).
    hf = cfg.control_components["hand_force"]
    hf.compute_x_priv = True
    # --- WHOLE-BODY braced x_priv (tasks/force_track/whole_body_ik_pm.py): the hand leads by F/K,
    #     the CoM leans to balance the reaction (CoP-aware, contact-weighted), and the feet stay
    #     planted -- the SoftMimic brace, solved online per-env by the batched DLS optimizer (no QP),
    #     warm-started so a few iters suffice. Plus the velocity-bounded ONSET RAMP so the required
    #     hand-lead speed stays <= force_v_target (prevents the arm snapping to the full lead).
    hf.whole_body_x_priv = True
    hf.force_onset_ramp = True
    hf.force_v_target = 0.3  # target hand-lead speed for the onset ramp (m/s)
    hf.com_cop_contact_weighted = True  # stance-foot CoP in single-support (else mid-feet)
    hf.com_shift_max = 0.12  # cap the CoM lean target (m)
    hf.wb_ik_iters = 5  # warm-started DLS iters/step (matches a full 40-iter solve to ~0.1mm)
    # --- PER-EPISODE force for the WBC/teleop task: sample ONE force per hand at reset (magnitude
    #     in the user-dialable range [10,50] N, random direction, DR'd K_v) and hold it constant for
    #     the whole episode -- no ramp/hold/gap windows. x_priv is then ONE coherent trajectory
    #     (reference + fixed anchor-relative lead F_cmd/K_v). FRAME GUARANTEE: with local_frame_lead
    #     =True (inherited) and the ref-heading offset in _update_x_priv, tracking x_priv makes the
    #     spring read F_meas = K_v*(F_cmd/K_v) = F_cmd exactly, so hitting the force follows from
    #     tracking and the force reward is pure reinforcement.
    hf.per_episode_force = True
    hf.episode_force_mag = 0.0  # unused; range below takes precedence
    hf.episode_force_mag_range = (10.0, 50.0)  # user-dialable commanded-force range (N)
    # NO-CONTACT DR: 30% of commanded hands are in FREE SPACE this episode -- F_cmd shows in the obs
    # but the spring is off (F_meas=0), x_priv=x_ref (no lead), and the force reward is gated off.
    # Covers the teleop case where the user dials a force while walking in free space / approaching
    # an object (F_meas stays 0 until real contact). Without it the policy lunges at nothing.
    hf.no_contact_prob = 0.3
    hf.force_curriculum_steps = 0  # magnitude already bounded by the range; no ramp needed
    # Two-sided spring: reaction PULLS the hand toward the lead when it trails -> gradient toward the
    # equilibrium everywhere. Operating point (leading) is unchanged, consistent with one-sided contact.
    hf.two_sided_spring = True
    # STIFFNESS DR [300,1000] N/m (stiffer surfaces, per the WBC task). Stiffer = smaller lead per
    # force = smaller arm excursion = MORE STABLE, and it makes the 50 N high end feasible
    # (50 N needs K_v >= 50/max_lead ~= 333; the 300-333 sliver caps to ~45-50 N). Leads then span
    # ~1 cm (10 N @ 1000) to the 15 cm max_lead cap (50 N @ 300). Curriculum ramps the upper bound
    # 500 -> 1000 (softer/bigger-lead first for discovery, then stiffer/tighter); lower bound 300 fixed.
    hf.K_v_range = (300.0, 1000.0)
    hf.K_v_curriculum_start_hi = 500.0
    hf.K_v_curriculum_steps = 4000  # ~ half a run; tune vs how fast force is mastered
    # Force-reward sigma curriculum (aligned to the K_v curriculum: loose early, tight late).
    #   sigma_x 0.10 -> 0.03: spans the max lead (~15 cm) at the untrained hand early, sharpens to
    #     the achievable precision (~3 cm). K_v-invariant in lead terms.
    #   sigma_F_max 60 -> 10 N: effectively off early (max sigma_F = K_v_hi*sigma_x ~= 500*0.10 = 50
    #     < 60, so no clamp -> stiff force stays learnable), then caps to ~10 N so force accuracy is
    #     consistent across the [10,50] N range instead of tolerating K_v*sigma_x = up to 30 N at K_v
    #     =1000. 10 N band ~= 20% at 50 N; tune down if tighter high-force accuracy is needed.
    hf.force_sigma_curriculum_steps = 4000
    hf.force_sigma_x_start = 0.10
    hf.force_sigma_x_end = 0.03
    hf.force_sigma_F_max_start = 60.0
    hf.force_sigma_F_max_end = 10.0

    # --- reward: track x_priv, not x_ref. Every relative-body tracking term gets its arm/hand rows
    #     RETARGETED onto the privileged pose so POSITION and ORIENTATION targets are CONSISTENT
    #     (both the IK'd lead pose):
    #       * compute_relative_body_pos_rew -> compute_relative_body_pos_priv_rew (x_priv_bodies),
    #       * compute_relative_body_ori_rew -> compute_relative_body_ori_priv_rew (x_priv_rot).
    #     This covers the full-body `relative_body_pos`/`relative_body_ori` AND the tight upper-body
    #     `upper_body_track` (torso + wrist): the wrists/hands are part of the displaced+rotated arm,
    #     so they must follow x_priv, not fight it. Without the ORIENTATION retarget, relative_body_ori
    #     pulls the arm back to the un-displaced x_ref orientation -- geometrically incompatible with
    #     the x_priv position, so the policy compromises and the lead (hence exerted force) is capped.
    #     Foot terms have no arm bodies -> the retarget is a no-op there. The anchor row is never
    #     retargeted, so zero force reduces to ordinary reference tracking.
    #     WHOLE-BODY x_priv: retarget ALL bodies (except the anchor) -- not just the arm -- so the
    #     leg/torso reconfiguration that carries the CoM lean is rewarded, not only the hand lead.
    #     Feet are planted (x_priv==x_ref) so their retarget is a no-op; the anchor stays on x_ref to
    #     keep the anchor-relative frame stable. Arm-only otherwise. x_priv==x_ref at zero force.
    _body_names = robot_cfg.kinematic_info.body_names
    _anchor_idx = _body_names.index(robot_cfg.anchor_body_name)
    priv_ids = (
        torch.tensor([i for i in range(len(_body_names)) if i != _anchor_idx], dtype=torch.long)
        if hf.whole_body_x_priv
        else arm_ids
    )
    cfg.reward_components.pop("hand_pos_perp", None)  # along-axis now supervised by x_priv
    for _name, _c in list(cfg.reward_components.items()):
        _fn = getattr(_c, "compute_func", None)
        if _fn is compute_relative_body_pos_rew:
            _sp = dict(_c.static_params)
            _sp["priv_body_ids"] = priv_ids
            cfg.reward_components[_name] = MdpComponent(
                compute_func=compute_relative_body_pos_priv_rew,
                dynamic_vars={**_c.dynamic_vars, "x_priv_bodies": HandForce.x_priv_bodies},
                static_params=_sp,
            )
        elif _fn is compute_relative_body_ori_rew:
            _sp = dict(_c.static_params)
            _sp["priv_body_ids"] = priv_ids
            cfg.reward_components[_name] = MdpComponent(
                compute_func=compute_relative_body_ori_priv_rew,
                dynamic_vars={**_c.dynamic_vars, "x_priv_rot": HandForce.x_priv_rot},
                static_params=_sp,
            )
    # Re-INCLUDE the hands in the full-body term (the force stack had excluded them; with x_priv the
    # hands ARE position-tracked, to x_priv). Track all bodies, arm/hand rows retargeted.
    cfg.reward_components["relative_body_pos"].static_params["body_indices"] = None

    # --- RETARGET the GLOBAL anchor (torso) tracking to x_priv too (whole-body only). The relative
    #     terms above reward the LIMBS to x_priv but the torso stays on x_ref via global_anchor, so
    #     the CoM LEAN the whole-body IK computes is discarded (only the limb reconfiguration is
    #     rewarded). Retargeting global_anchor to x_priv_anchor rewards the lean. Paired with the
    #     hand-target += lean self-consistency fix in control._solve_whole_body, so the local-frame
    #     force stays F_cmd even though the torso leans. No-op at zero force (x_priv_anchor==x_ref).
    if hf.whole_body_x_priv:
        from tasks.force_track.rewards import (
            compute_global_anchor_ori_priv_rew,
            compute_global_anchor_pos_priv_rew,
        )

        _gp = cfg.reward_components.get("global_anchor_pos")
        if _gp is not None:
            cfg.reward_components["global_anchor_pos"] = MdpComponent(
                compute_func=compute_global_anchor_pos_priv_rew,
                dynamic_vars={**_gp.dynamic_vars, "x_priv_bodies": HandForce.x_priv_bodies},
                static_params=dict(_gp.static_params),
            )
        _go = cfg.reward_components.get("global_anchor_ori")
        if _go is not None:
            cfg.reward_components["global_anchor_ori"] = MdpComponent(
                compute_func=compute_global_anchor_ori_priv_rew,
                dynamic_vars={**_go.dynamic_vars, "x_priv_rot": HandForce.x_priv_rot},
                static_params=dict(_go.static_params),
            )

    # --- DEDICATED tight hand -> x_priv tracking (the force-generating bodies). This is the
    #     principled "track x_priv" driver and replaces the dropped hand_pos_perp with a FULL-3D
    #     target (the along-axis lead is now supervised). Without it the hand's only pull is the
    #     force reward vs the reaction wrench: relative_body_pos averages over 33 bodies (a
    #     collapsed 0.15 m hand lead costs it <1%), and the tight upper_body_track acts on
    #     wrist_yaw (which moves less than the hand under the IK) -- so the hand lead, hence the
    #     exerted force, is under-incentivized and decays. Tight sigma matches the old hand term.
    # sigma must SPAN the lead the hand has to travel (up to max_lead=0.15 m from x_ref to x_priv),
    # or the Gaussian saturates to a flat 0 with ~zero gradient and cannot pull the hand toward the
    # lead (exp(-0.15^2/0.05^2)=exp(-9)~=0). sigma ~ max_lead gives a real gradient across the whole
    # range; the force reward supplies the fine precision. This is a shaping/guidance term.
    hand_ids = _hand_body_ids(robot_cfg)
    _rbp = cfg.reward_components["relative_body_pos"]
    cfg.reward_components["hand_priv_track"] = MdpComponent(
        compute_func=compute_relative_body_pos_priv_rew,
        dynamic_vars=dict(_rbp.dynamic_vars),  # standard tracking vars + x_priv_bodies
        # COARSE GUIDE only. sigma=0.10 is FIXED (do NOT anneal it down): it must span the largest
        # lead the hand travels (up to max_lead=0.15m for soft objects); tightening below ~0.08
        # would flatten the gradient exactly for the big soft leads it exists to bootstrap
        # (exp(-(0.15/0.04)^2)~=0). Precision comes from the force reward (K_v-invariant), not here.
        # weight 5.0 -> 1.5: this term + upper_body_track (w2, wrist) + relative_body_pos (all bodies)
        # all pull the arm to x_priv, so w=5 triple-counted the reach and dominated ~40% of reward,
        # drowning the force objective AND the whole-body/feet tracking that keeps the base stable.
        static_params={"weight": 1.5, "sigma": 0.10, "priv_body_ids": arm_ids, "body_indices": hand_ids},
    )

    # --- FORCE reward: the leading OBJECTIVE (weight 6.0). sigma_x and sigma_F_max are now
    #     CURRICULUM-DRIVEN (published on the HandForce context by the control, see hf.* above) rather
    #     than static, so move them from static_params to dynamic_vars:
    #       * sigma_x 0.10->0.03: force_err/sigma_F = lead_err/sigma_x is K_v-INVARIANT; start loose so
    #         the untrained hand (~p* lead, up to 0.15m soft) sees a gradient, sharpen to ~achievable
    #         precision. (Fixed 0.03 was flat at the untrained large-lead error -> force plateaued.)
    #       * sigma_F_max 60N->8N: with sigma_F=K_v*sigma_x uncapped, stiff K_v tolerates ~18N (big
    #         commands "free"); the late cap makes stiff force ACCURATE, ramped in so it stays
    #         learnable (a hard cap while far gives a flat 0-gradient force reward).
    if _USE_MSE_FORCE_REWARD:
        # MSE force penalty -(force_err/scale)^2: non-saturating gradient DRIVES discovery, no sigma
        # curriculum. Replaces the exp component wholesale (drops k_v/sigma vars). Contact-gated.
        cfg.reward_components["hand_force"] = MdpComponent(
            compute_func=compute_hand_force_mse_reward,
            dynamic_vars={
                "force_err": HandForce.force_err,
                "force_cmd": HandForce.force_cmd,
                "active_mask": HandForce.contact,
            },
            static_params={"weight": _MSE_FORCE_WEIGHT, "force_scale": _MSE_FORCE_SCALE, "min_value": -1.5},
        )
        hf.force_sigma_curriculum_steps = 0  # curriculum removed (MSE ignores sigma)
    else:
        hforce = cfg.reward_components["hand_force"]
        hforce.static_params.pop("sigma_x", None)
        hforce.static_params.pop("sigma_F_max", None)
        hforce.static_params["weight"] = 6.0
        hforce.dynamic_vars = {
            **hforce.dynamic_vars,
            "sigma_x": HandForce.sigma_x,
            "sigma_F_max": HandForce.sigma_F_max,
            # Gate the force reward by the per-hand contact flag: a free-space (no-contact) hand with
            # F_cmd>0 but F_meas=0 is neither rewarded nor penalized (nothing to push against).
            "active_mask": HandForce.contact,
        }

    # --- privileged obs (pi_phi + critic only; never in pi_theta's in_keys): the IK'd x_priv arm
    #     bodies (anchor-relative) + log-scaled K_v.
    cfg.observation_components["priv_arm_pos"] = MdpComponent(
        compute_func=compute_priv_arm_pos_obs,
        dynamic_vars={
            "x_priv_bodies": HandForce.x_priv_bodies,
            "anchor_rot": EnvContext.current.anchor_rot,
            "anchor_pos": EnvContext.current.anchor_pos,
        },
        static_params={"arm_body_ids": arm_ids, "scale": 1.0},
    )
    cfg.observation_components["k_v_obs"] = MdpComponent(
        compute_func=compute_k_v_obs,
        dynamic_vars={"k_v": HandForce.k_v},
        static_params={},
    )
    return cfg


# ---------------------------------------------------------------------------
# Agent: RMA-teacher actor (ExtrinsicsEncoder) over the rich-obs mimic policy.
# ---------------------------------------------------------------------------
def agent_config(robot_config: RobotConfig, env_config, args: argparse.Namespace):
    from protomotions.agents.common.config import ExtrinsicsEncoderMLPConfig, MLPLayerConfig

    # Start from the rich-obs mimic agent (correct pi_theta obs + L2C2 pairs + eval), then swap the
    # actor trunk to an extrinsics-encoder and route the force/privileged keys.
    cfg = _richobs.agent_config(robot_config, env_config, args)

    # --- ENABLE periodic mimic eval + the motion-weight curriculum. richobs leaves eval OFF
    #     (eval_metrics_every=None) because its target image OOMs on full-library eval buffers at
    #     8192 envs; the priv-teacher image (sha-e52d6f8) has the eval-buffer fix (full-library eval
    #     runs fine). With None left in place, a checkpoint LOAD/warm-start (which force-evaluates once
    #     on resume) crashes: _update_motion_sampling_weights does math.pow(success_discount,
    #     eval_metrics_every), which throws on None. Set a real cadence (matches the RMA-student recipe)
    #     so the forced post-load eval and periodic eval run, and the configured motion-weight
    #     curriculum (MotionWeightsRulesConfig below) is actually active.
    cfg.evaluator.eval_metrics_every = 100

    actor = cfg.model.actor
    trunk = actor.mu_model  # MLPWithConcatConfig with the rich-obs pi_theta in_keys

    deploy_keys = list(trunk.in_keys) + _FORCE_OBS  # pi_theta inputs: richobs obs + F_cmd/F_meas
    actor.mu_model = ExtrinsicsEncoderMLPConfig(
        in_keys=deploy_keys,
        extrinsics_keys=list(_ACTOR_PRIV_KEYS),  # pi_phi input -> z_priv (K_v ONLY; x_priv removed)
        encoder_layers=[
            MLPLayerConfig(units=256, activation="elu"),
            MLPLayerConfig(units=128, activation="elu"),
        ],
        extrinsics_latent_dim=16,
        normalize_obs=getattr(trunk, "normalize_obs", True),
        norm_clamp_value=getattr(trunk, "norm_clamp_value", 5.0),
        out_keys=list(trunk.out_keys),
        num_out=trunk.num_out,
        layers=list(trunk.layers),
    )
    # Actor in_keys must list every key its forward touches (deploy + extrinsics) so L2C2's clean
    # pass can re-run the actor. Force/priv keys are NOT L2C2-paired (left out of l2c2.obs_pairs).
    actor.in_keys = deploy_keys + _ACTOR_PRIV_KEYS

    # Critic: privileged -- gets the FULL privileged state (force + x_priv + K_v), unlike the actor.
    for k in _FORCE_OBS + _CRITIC_PRIV_KEYS:
        if k not in cfg.model.critic.in_keys:
            cfg.model.critic.in_keys.append(k)

    # Model must expose every key the actor encoder OR the critic reads.
    for k in _FORCE_OBS + _CRITIC_PRIV_KEYS:
        if k not in cfg.model.in_keys:
            cfg.model.in_keys.append(k)

    # --- EXPLORATION for force DISCOVERY (the crux). The inherited mimic recipe is tuned to REFINE
    #     precise tracking, not to DISCOVER a new behavior: actor_logstd=-2.9 -> action std ~=0.055,
    #     which is ~1cm of hand jitter, but the hands must venture 8-15cm out to x_priv to build any
    #     force. With that tiny std the force/priv-track gradient is never sampled, so the policy
    #     locks into "track the reference, push nothing" (observed: hand_force reward flat at ~0.06,
    #     hand_priv_track pinned at 0.19 == hands sitting on x_ref, std_mean stuck at 0.055 for 600+
    #     epochs). Fix targeted at the dims that matter:
    #   * PER-ARM-DOF std override: give ONLY the shoulder/elbow/wrist dims a large initial std
    #     (exp(-1.3)~=0.27 rad -> ~10-15cm of hand excursion, matched to the lead) so the arms
    #     actually explore the push; legs/waist keep the tight tracking std (-2.9) so balance/gait
    #     are undisturbed. std stays learnable and anneals down once force is found.
    #   * entropy_coef 0.005 -> 0.02 so the collapsed std is sustained/re-expanded rather than
    #     immediately shrinking back.
    #   * actor lr 2e-5 -> 6e-5: 2e-5 is a fine-tune LR; discovering a new behavior needs the mean
    #     to move faster (still well below the critic lr, conservative for stability).
    arm_dofs = _arm_dof_ids(robot_config)
    actor.actor_logstd_overrides = {i: -1.3 for i in arm_dofs}
    # entropy_coef 0.02 -> 0.005: at 0.02 the action std ran away (0.16 -> 0.47 over training) and
    # DEGRADED every task reward (force/priv-track/ori peaked ~step 200 then decayed as the policy
    # got noisier). The arm-DoF logstd override alone supplies the exploration; the extra entropy
    # bonus was counterproductive. 0.005 held std ~0.15-0.20 in the earlier good run.
    cfg.entropy_coef = 0.005  # on PPOAgentConfig, NOT cfg.model (PPOModelConfig has no entropy_coef)
    cfg.model.actor_optimizer.lr = 6e-5

    return cfg
