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
"""Reward kernels for cart-pushing tasks."""

import torch
from protomotions.utils.rotations import calc_heading_quat, quat_rotate, quat_rotate_inverse
from torch import Tensor


def _palm_down_alignment_cos(cur_rot: Tensor, target_rot: Tensor) -> Tensor:
    """Cosine between each palm's normal (world frame) and world-down (-z), per wrist.

    "Palm faces down" is a gravity-alignment constraint, independent of the robot's
    heading: yaw about the vertical leaves the down-axis unchanged, so this does NOT
    fight the base turning to steer the cart. A full world-fixed quaternion target
    DOES fight it -- it also pins the palm's yaw to the world frame at the init
    heading (where target_wrist_rot was baked, at identity root), so as the robot
    turns the reward pulls the wrist toward a stale world yaw and the palm rotates.

    The palm-normal axis in each wrist's LOCAL frame is derived from the palms-down
    ``target_rot`` (the local axis that maps to world-down at the target pose), so no
    hardcoded per-robot axis is needed. This is yaw-invariant, so a target captured at
    reset (any heading) yields the same palm-normal axis. Inputs are w-last quaternions::
        cur_rot:    [N, K, 4]           live wrist orientations (world)
        target_rot: [K, 4] or [N, K, 4] palms-down target (per-env target allowed)
    Returns [N, K] cosine (1 = palm exactly down).
    """
    device, dtype = cur_rot.device, cur_rot.dtype
    n, k = cur_rot.shape[0], cur_rot.shape[1]
    target_rot = target_rot.to(device, dtype)
    if target_rot.dim() == 2:  # [K,4] -> broadcast to every env
        target_rot = target_rot.unsqueeze(0).expand(n, -1, -1)
    world_down = torch.tensor([0.0, 0.0, -1.0], device=device, dtype=dtype)
    down_flat = world_down.view(1, 3).expand(n * k, 3)
    # Palm-normal axis in each wrist's local frame: R(target)^-1 @ world_down.
    palm_axis_local = quat_rotate_inverse(target_rot.reshape(n * k, 4), down_flat, w_last=True)  # [N*K, 3]
    palm_axis_world = quat_rotate(cur_rot.reshape(n * k, 4), palm_axis_local, w_last=True).reshape(n, k, 3)
    return (palm_axis_world * world_down.view(1, 1, 3)).sum(dim=-1)


def compute_survival_rew(
    rigid_body_pos: Tensor,
    ground_heights: Tensor,
    non_termination_body_ids: Tensor,
    termination_height: float = 0.3,
    alive_bonus: float = 0.5,
    fall_penalty: float = 25.0,
) -> Tensor:
    """DreamControl-style survival reward: a per-step ``alive_bonus`` while upright and a
    one-time ``-fall_penalty`` on the step the robot falls.

    Rewards are computed BEFORE terminations each step, so this recomputes the SAME
    height-fall condition the ``fall`` termination component uses (any body except the
    excluded feet dropping below ``termination_height`` above the terrain) so the penalty
    fires on exactly the terminal step. Only the physical height-fall is penalized -- NOT
    the AMP style-termination -- so this doesn't fight the discriminator's style cull.

    Makes survival the dominant objective, which stops the policy from trading balance for
    a burst of grip reward (reach-and-topple) before falling. Scaled DOWN from
    DreamControl's raw -400 because our per-step rewards are ~O(1), the term enters the
    task-reward bucket (task_reward_w), and PPO advantage-normalization rescales anyway;
    tune ``fall_penalty`` up if falling is still not dominant.
    """
    body_height = rigid_body_pos[..., 2]  # [N, num_bodies]
    thresh = termination_height + ground_heights.unsqueeze(-1)
    fall_height = body_height < thresh
    fall_height[:, non_termination_body_ids.to(fall_height.device).long()] = False
    fallen = torch.any(fall_height, dim=-1)  # [N] -- matches height_termination
    alive = torch.full_like(body_height[:, 0], alive_bonus)
    return torch.where(fallen, torch.full_like(alive, -fall_penalty), alive)


def _grip_survival_ramp(progress_buf: Tensor, warmup_steps: float, ramp_steps: float) -> Tensor:
    """Adaptive within-episode curriculum in [0,1]: 0 for the first ``warmup_steps`` env-steps
    survived this episode, then linear ->1 over ``ramp_steps``. Multiplying the grip rewards
    by this phases them IN only after the robot has stayed up/walked for a while, so early
    training (and any episode that falls fast) optimizes locomotion first -- 'walk-and-push
    first, refine the grasp later'. Self-paced: as episodes lengthen, grip reward unlocks."""
    p = progress_buf.to(torch.float32)
    return ((p - warmup_steps) / max(ramp_steps, 1.0)).clamp(0.0, 1.0)


def compute_trolley_heading_velocity_rew(
    trolley_pos: Tensor,
    prev_trolley_pos: Tensor,
    trolley_rot: Tensor,
    tar_dir_trolley: Tensor,
    tar_speed: Tensor,
    dt: float,
    weight: float = 1.0,
) -> Tensor:
    """Match trolley planar velocity to a target defined in the trolley frame.

    Args:
        trolley_pos: Current trolley root position [N, 3].
        prev_trolley_pos: Previous trolley root position [N, 3].
        trolley_rot: Trolley root orientation [N, 4] w-last.
        tar_dir_trolley: Target direction in trolley frame [N, 2].
        tar_speed: Target speed along tar_dir_trolley [N].
        dt: Simulation timestep.
        weight: Reward scale.
    """
    vel_err_scale = 0.25
    tangent_err_w = 0.1

    delta_pos = trolley_pos - prev_trolley_pos
    world_vel = delta_pos / dt

    heading_inv = calc_heading_quat(trolley_rot, w_last=True)
    heading_inv = torch.nn.functional.normalize(heading_inv, dim=-1)
    local_vel = quat_rotate_inverse(heading_inv, world_vel, w_last=True)

    tar_dir_speed = torch.sum(tar_dir_trolley * local_vel[..., :2], dim=-1)
    tar_dir_vel = tar_dir_speed.unsqueeze(-1) * tar_dir_trolley
    tangent_vel = local_vel[..., :2] - tar_dir_vel
    tangent_vel_err = torch.sum(torch.square(tangent_vel), dim=-1)

    tar_vel_err = tar_speed - tar_dir_speed
    reward = torch.exp(-vel_err_scale * (tar_vel_err * tar_vel_err + tangent_err_w * tangent_vel_err))
    reward = reward * weight
    reward = torch.where(tar_dir_speed > 0, reward, torch.zeros_like(reward))
    return reward


def _palm_world_pos(
    rigid_body_pos: Tensor,
    rigid_body_rot: Tensor,
    left_hand_body_idx: int,
    right_hand_body_idx: int,
    palm_offset_local,
) -> Tensor:
    """World positions of the two PALM centers, shape [N, 2, 3] (left, right).

    The grip rewards must measure to where the hand actually contacts the handle -- the
    PALM -- not the ``*_wrist_yaw_link`` body ORIGIN. On the Dex3 the palm center is the
    ``*_palm`` site at local ``(0.08, 0, 0)`` w.r.t. wrist_yaw_link (+X runs down the palm
    toward the fingers, same offset for both hands). We rotate that fixed local offset by
    each wrist's world orientation and add it to the wrist origin. Without this the policy
    drives the WRIST to the bar and the palm/fingers overshoot it by ~8 cm.
    """
    device, dtype = rigid_body_pos.device, rigid_body_pos.dtype
    n = rigid_body_pos.shape[0]
    off = torch.as_tensor(palm_offset_local, device=device, dtype=dtype).view(1, 3).expand(n, 3)
    left = rigid_body_pos[:, left_hand_body_idx] + quat_rotate(rigid_body_rot[:, left_hand_body_idx], off, w_last=True)
    right = rigid_body_pos[:, right_hand_body_idx] + quat_rotate(
        rigid_body_rot[:, right_hand_body_idx], off, w_last=True
    )
    return torch.stack([left, right], dim=1)


def compute_hand_handle_contact_rew(
    rigid_body_pos: Tensor,
    rigid_body_rot: Tensor,
    trolley_root_pos: Tensor,
    trolley_root_rot: Tensor,
    left_hand_body_idx: int,
    right_hand_body_idx: int,
    grip_left_local: Tensor,
    grip_right_local: Tensor,
    palm_offset_local=(0.08, 0.0, 0.0),
    grip_radius: float = 0.0,
    sigma: float = 0.08,
    weight: float = 1.0,
    both_hands_bonus: float = 5.0,
    progress_buf: Tensor = None,
    grip_warmup_steps: float = 0.0,
    grip_ramp_steps: float = 1.0,
) -> Tensor:
    """Encourage BOTH hands near the trolley grip sites (trolley local frame).

    Hybrid reward: an additive per-hand shaping term (max 1.0) keeps a gradient for
    bringing each hand in, plus a multiplicative bonus that only pays out when BOTH
    hands are at their grips (the product is ~0 unless both terms are high, so one
    hand alone earns no bonus). both_hands_bonus scales that bonus; a high value
    pushes the policy toward two-hand contact instead of settling for one hand.
    """
    # Measure to the PALM centers (wrist origin + rotated local palm offset), not the
    # wrist_yaw_link origins, so the reward peaks when the palm -- not the wrist -- is
    # at the handle.
    hand_body_pos = _palm_world_pos(
        rigid_body_pos, rigid_body_rot, left_hand_body_idx, right_hand_body_idx, palm_offset_local
    )
    heading_inv = calc_heading_quat(trolley_root_rot, w_last=True)
    heading_inv = torch.nn.functional.normalize(heading_inv, dim=-1)

    left_world = hand_body_pos[:, 0]
    right_world = hand_body_pos[:, 1]
    left_local = quat_rotate_inverse(heading_inv, left_world - trolley_root_pos, w_last=True)
    right_local = quat_rotate_inverse(heading_inv, right_world - trolley_root_pos, w_last=True)

    grip_left = torch.as_tensor(grip_left_local, device=left_local.device, dtype=left_local.dtype).view(1, 3)
    grip_right = torch.as_tensor(grip_right_local, device=right_local.device, dtype=right_local.dtype).view(1, 3)

    # Distance to the grip point, reduced to the handle SURFACE: the hand contacts the
    # bar surface (and the wrist_yaw_link origin sits ~a palm-depth off the bar when
    # the fingers wrap it), so subtract the effective grasp radius before the Gaussian.
    # Otherwise the term saturates below 1 at a real grasp. grip_radius=0 recovers the
    # plain point-distance.
    left_dist = torch.sqrt(torch.sum(torch.square(left_local - grip_left), dim=-1) + 1e-12)
    right_dist = torch.sqrt(torch.sum(torch.square(right_local - grip_right), dim=-1) + 1e-12)
    left_d = torch.clamp(left_dist - grip_radius, min=0.0)
    right_d = torch.clamp(right_dist - grip_radius, min=0.0)
    left_term = torch.exp(-(left_d * left_d) / (sigma * sigma))
    right_term = torch.exp(-(right_d * right_d) / (sigma * sigma))
    # Additive shaping (per-hand gradient) + a large bonus paid only when BOTH hands
    # are in contact: the product is ~0 unless both terms are high, so a single hand
    # earns shaping but no bonus.
    shaping = 0.5 * (left_term + right_term)
    both_hands = left_term * right_term
    reward = (shaping + both_hands_bonus * both_hands) * weight
    # Optional within-episode curriculum: gate the grip reward by survival time so it only
    # pays once the robot is walking stably (no-op when progress_buf is None).
    if progress_buf is not None:
        reward = reward * _grip_survival_ramp(progress_buf, grip_warmup_steps, grip_ramp_steps)
    return reward


def compute_wrist_orientation_rew(
    rigid_body_rot: Tensor,
    target_wrist_rot: Tensor,
    wrist_body_ids: Tensor,
    err_scale: float = 5.0,
) -> Tensor:
    """Keep each palm facing approximately DOWN (gravity-aligned, heading-invariant).

    Rewards the palm-normal pointing at world-down rather than matching a full
    world-fixed quaternion. The old full-quaternion target also pinned the palm's yaw
    to the world frame at the init heading, so as the robot turned to steer the cart
    the reward pulled the wrist toward a stale yaw and the palm rotated. Down-alignment
    ignores yaw about the vertical, so it no longer fights the base turning.
    """
    ids = wrist_body_ids.to(rigid_body_rot.device).long()
    cur = rigid_body_rot[:, ids, :]
    cos = _palm_down_alignment_cos(cur, target_wrist_rot)  # [N, K]
    angle = torch.acos(cos.clamp(-1.0, 1.0))
    reward = torch.exp(-err_scale * angle * angle)
    return reward.mean(dim=-1)


def compute_grasp_trigger_rew(
    current_processed_action: Tensor,
    rigid_body_pos: Tensor,
    rigid_body_rot: Tensor,
    trolley_root_pos: Tensor,
    trolley_root_rot: Tensor,
    left_hand_body_idx: int,
    right_hand_body_idx: int,
    grip_left_local: Tensor,
    grip_right_local: Tensor,
    wrist_body_ids: Tensor,
    target_wrist_rot: Tensor,
    grasp_check_idx: Tensor,
    grasp_check_sign: Tensor,
    palm_offset_local=(0.08, 0.0, 0.0),
    close_value: float = 0.5,
    sigma_d: float = 0.08,
    sigma_o: float = 0.5,
    # NOTE: the reward framework applies the configured `weight` (a stripped metadata key)
    # EXTERNALLY in combine_rewards. This internal default MUST stay 1.0 -- a non-1.0 value
    # double-applies (it previously defaulted to 0.5, silently halving the grasp reward).
    weight: float = 1.0,
    penalize_missed_grasp: bool = True,
    hold_radius_scale: float = 2.0,
    grip_radius: float = 0.0,
    progress_buf: Tensor = None,
    grip_warmup_steps: float = 0.0,
    grip_ramp_steps: float = 1.0,
) -> Tensor:
    """Teach the binary grasp WHEN to close, with a sticky "once grasped, stay closed"
    latch (hysteresis), conditioned on readiness (not a hardcoded distance threshold).

    Two readiness surfaces, both smooth in [0,1], with a TIGHT trigger and a LOOSE
    hold (hysteresis ``sigma_hold = sigma_d * hold_radius_scale``):
      * proximity_trigger = exp(-||hand-grip||^2 / sigma_d^2)      (trolley frame)
      * proximity_hold    = exp(-||hand-grip||^2 / sigma_hold^2)   (looser radius)
      * orientation       = exp(-angle(wrist, target)^2 / sigma_o^2)
      * readiness_trigger = proximity_trigger * orientation  (near AND aligned)
      * readiness_hold    = proximity_hold                   (just near; orientation
                                                             relaxed once holding)

    The grasp state ``s`` per hand (closed=1) is read from the executed finger targets
    (``current_processed_action`` at a representative finger dof; closed when
    ``sign * target > close_value``), so no policy-action plumbing is needed. ``s`` is
    ALSO the latch memory: which readiness surface applies depends on it ::

        g = s * readiness_hold + (1 - s) * readiness_trigger

    i.e. while OPEN the policy is only rewarded for closing when near AND aligned
    (tight trigger); once CLOSED it keeps being rewarded for staying closed as long as
    the hand stays within the looser hold radius, EVEN IF the palm orientation drifts
    during the push. Only moving the hand far off the grip (outside the hold radius)
    makes staying closed a penalty. This is the "once grasped, don't open" behaviour:
    the memoryless close-iff-ready reward used to reward RELEASING whenever readiness
    momentarily dipped mid-push.

    Reward GATES the grasp-state agreement by readiness itself, so staying open while
    FAR is neutral (0), not rewarded -- this removes the "keep hands open and away"
    local optimum that otherwise saturates the reward (the old ``(2s-1)*(2g-1)`` form
    paid +1 for open-and-unready, a do-nothing sink that fought the contact reward and
    left the grasp untriggered)::
        penalize_missed_grasp=True : r = (2s-1)*readiness  (near+aligned & open -> -readiness
                                                            missed-grasp penalty; closed within
                                                            the hold radius -> +readiness)
        penalize_missed_grasp=False: r =  s*readiness      (only reward closing when ready;
                                                            never reward/penalize staying open)
    """
    device = rigid_body_pos.device
    dtype = rigid_body_pos.dtype

    # --- grasp state s in {0,1} per hand, read from executed finger targets ---
    idx = grasp_check_idx.to(device).long()
    sign = grasp_check_sign.to(device, dtype)
    finger_val = current_processed_action[:, idx] * sign.unsqueeze(0)
    s = (finger_val > close_value).to(dtype)  # [N, 2]

    # --- proximity readiness (trolley heading frame) ---
    # Measure to the PALM centers (not the wrist_yaw_link origins) so "ready to grasp"
    # fires when the palm reaches the handle, matching compute_hand_handle_contact_rew.
    hand_pos = _palm_world_pos(
        rigid_body_pos, rigid_body_rot, left_hand_body_idx, right_hand_body_idx, palm_offset_local
    )
    heading_inv = calc_heading_quat(trolley_root_rot, w_last=True)
    heading_inv = torch.nn.functional.normalize(heading_inv, dim=-1)
    grip_left = torch.as_tensor(grip_left_local, device=device, dtype=dtype).view(1, 3)
    grip_right = torch.as_tensor(grip_right_local, device=device, dtype=dtype).view(1, 3)
    left_local = quat_rotate_inverse(heading_inv, hand_pos[:, 0] - trolley_root_pos, w_last=True)
    right_local = quat_rotate_inverse(heading_inv, hand_pos[:, 1] - trolley_root_pos, w_last=True)
    sq = torch.stack(
        [
            torch.sum(torch.square(left_local - grip_left), dim=-1),
            torch.sum(torch.square(right_local - grip_right), dim=-1),
        ],
        dim=1,
    )
    # Reduce distance to the handle SURFACE (see grip_radius): the grip sites are on the
    # bar CENTERLINE, but the bar has a half-thickness and the wrist_yaw_link origin sits
    # ~a palm-depth off the bar when the fingers wrap it, so the wrist origin can never
    # reach the axis point. Subtract the effective grasp radius so a proper grasp gives
    # ~0 -> proximity ~= 1; without it proximity caps ~0.4-0.5 and the trigger never fires.
    dist = torch.sqrt(sq + 1e-12)
    err = torch.clamp(dist - grip_radius, min=0.0) ** 2
    proximity = torch.exp(-err / (sigma_d * sigma_d))  # [N, 2] tight (trigger)
    sigma_hold = sigma_d * hold_radius_scale
    proximity_hold = torch.exp(-err / (sigma_hold * sigma_hold))  # [N, 2] loose (hold)

    # --- orientation readiness: palm normal pointing DOWN (gravity-aligned, heading
    # invariant), not a full world-fixed quaternion match (which fought the robot's
    # turning and let the palm chase a stale world yaw). ---
    ids = wrist_body_ids.to(device).long()
    cur = rigid_body_rot[:, ids, :]
    cos = _palm_down_alignment_cos(cur, target_wrist_rot)  # [N, 2] in [-1, 1]
    angle = torch.acos(cos.clamp(-1.0, 1.0))
    orientation = torch.exp(-angle * angle / (sigma_o * sigma_o))  # [N, 2]

    # Hysteresis latch: while open, only "ready" when near AND aligned (tight
    # trigger); once closed, stay "ready" while merely near (loose hold, orientation
    # relaxed), so a mid-push readiness dip no longer rewards releasing the grasp.
    readiness_trigger = proximity * orientation  # [N, 2]
    readiness_hold = proximity_hold  # [N, 2]
    readiness = s * readiness_hold + (1.0 - s) * readiness_trigger  # [N, 2] in [0, 1]

    if penalize_missed_grasp:
        # Gate by readiness (NOT 2*readiness-1): (open & far) -> 0 instead of +1, so
        # the do-nothing "stay open and away" optimum is gone. Near+aligned & open ->
        # -readiness (missed-grasp penalty, pushes the policy to close at the grip);
        # closed within the hold radius -> +readiness (grasp reward).
        r = (2.0 * s - 1.0) * readiness
    else:
        # Only reward closing when ready; staying open is always neutral (0).
        r = s * readiness
    reward = weight * r.mean(dim=-1)
    # Optional within-episode curriculum: gate on survival time (no-op when progress_buf is None).
    if progress_buf is not None:
        reward = reward * _grip_survival_ramp(progress_buf, grip_warmup_steps, grip_ramp_steps)
    return reward


__all__ = [
    "compute_grasp_trigger_rew",
    "compute_hand_handle_contact_rew",
    "compute_survival_rew",
    "compute_trolley_heading_velocity_rew",
    "compute_wrist_orientation_rew",
]
