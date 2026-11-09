# SPDX-License-Identifier: Apache-2.0
"""Reward kernels for hand-force-conditioned tracking (Idea 1: hybrid force/position).

Per hand, the push axis ``n_hat`` (from the commanded force) is force-controlled and the
plane perpendicular to it is position-controlled -- classical hybrid control, so the two
objectives are orthogonal and never conflict:

  * ``compute_hand_force_reward``  -- force along n_hat matches the command
        r = exp(-force_err^2 / sigma_F^2),  force_err = n_hat . (F_meas - F_cmd)
  * ``compute_hand_pos_perp_reward`` -- hand position tracks the reference, but only in the
        plane perpendicular to n_hat (the n_hat axis is left free to push):
        r = exp(-||P_perp (x_hand - x_ref_hand)||^2 / sigma_x^2),  P_perp = I - n_hat n_hat^T

When no force is active the control sets ``n_hat = 0`` and ``force_err = 0``, so the force
term becomes a constant (neutral) and the perpendicular projection becomes the identity ->
ordinary full-3-D hand position tracking. Nothing special-cased.
"""

from typing import Optional

import torch
from protomotions.envs.rewards import (
    compute_global_anchor_ori_rew,
    compute_global_anchor_pos_rew,
    compute_global_body_ang_vel_rew,
    compute_global_body_lin_vel_rew,
    compute_relative_body_ori_rew,
    compute_relative_body_pos_rew,
)
from torch import Tensor


def compute_relative_body_pos_priv_rew(
    current_rigid_body_pos: Tensor,
    ref_rigid_body_pos: Tensor,
    current_anchor_rot: Tensor,
    ref_rigid_body_rot: Tensor,
    current_anchor_pos: Tensor,
    anchor_idx: int,
    x_priv_bodies: Optional[Tensor] = None,
    priv_body_ids: Optional[Tensor] = None,
    sigma: float = 0.3,
    body_indices: Optional[Tensor] = None,
) -> Tensor:
    """Relative-body-position reward, but with the arm/hand rows RETARGETED to ``x_priv``.

    The force-centric teacher must track the privileged displaced target, not the raw reference:
    build ``x_track = x_ref`` with the IK-governed arm/hand body rows (``priv_body_ids``)
    overwritten by ``x_priv_bodies``, then delegate to the stock BeyondMimic
    :func:`compute_relative_body_pos_rew`. Because ``x_priv`` = ``x_ref`` at zero force (the IK
    no-ops) and the anchor row (``anchor_idx``) is never overwritten, this reduces to the ordinary
    reference tracking when no force is commanded. Single target -> no competing hand reward.
    """
    ref = ref_rigid_body_pos
    if x_priv_bodies is not None and priv_body_ids is not None:
        ids = priv_body_ids.to(ref.device).long()
        ref = ref.clone()
        ref[:, ids] = x_priv_bodies[:, ids]
    return compute_relative_body_pos_rew(
        current_rigid_body_pos,
        ref,
        current_anchor_rot,
        ref_rigid_body_rot,
        current_anchor_pos,
        anchor_idx,
        sigma=sigma,
        body_indices=body_indices,
    )


def compute_relative_body_ori_priv_rew(
    current_rigid_body_rot: Tensor,
    ref_rigid_body_rot: Tensor,
    current_anchor_rot: Tensor,
    anchor_idx: int,
    x_priv_rot: Optional[Tensor] = None,
    priv_body_ids: Optional[Tensor] = None,
    sigma: float = 0.4,
    body_indices: Optional[Tensor] = None,
) -> Tensor:
    """Relative-body-ORIENTATION reward, with the arm/hand rows RETARGETED to ``x_priv``.

    The orientation analog of :func:`compute_relative_body_pos_priv_rew`. The IK that builds
    ``x_priv`` rotates the arm links to reach the displaced hand target, so the privileged pose's
    arm ORIENTATIONS differ from ``x_ref``. Rewarding the ``x_priv`` position while still rewarding
    the ``x_ref`` orientation is self-contradictory (the arm cannot be at the displaced position
    with the un-displaced link orientations) and caps the achievable lead -> the exerted force.
    Overwrite the IK-governed arm/hand rows (``priv_body_ids``) of the reference orientation with
    ``x_priv_rot``, then delegate to the stock BeyondMimic
    :func:`compute_relative_body_ori_rew`. At zero force the IK no-ops (``x_priv_rot == x_ref``) and
    the anchor row is never overwritten, so this reduces to ordinary reference-orientation tracking.

    ``x_priv_rot`` is in the RAW motion frame (world, w-last) -- identical to the reward's
    ``ref_rigid_body_rot`` -- so no frame alignment is needed (the spawn/terrain offset is a pure
    translation and the reward is anchor-heading-relative).
    """
    ref = ref_rigid_body_rot
    if x_priv_rot is not None and priv_body_ids is not None:
        ids = priv_body_ids.to(ref.device).long()
        ref = ref.clone()
        ref[:, ids] = x_priv_rot[:, ids]
    return compute_relative_body_ori_rew(
        current_rigid_body_rot,
        ref,
        current_anchor_rot,
        anchor_idx,
        sigma=sigma,
        body_indices=body_indices,
    )


def compute_global_anchor_pos_priv_rew(
    current_anchor_pos: Tensor,
    ref_rigid_body_pos: Tensor,
    anchor_idx: int,
    x_priv_bodies: Optional[Tensor] = None,
    sigma: float = 0.3,
) -> Tensor:
    """Global anchor (torso) POSITION reward, retargeted to ``x_priv``.

    Tracks the BRACED torso (``x_priv`` anchor row, leaned to balance the reaction) instead of the
    ``x_ref`` torso, so the whole-body CoM LEAN is actually rewarded (without this, global_anchor
    pins the torso to ``x_ref`` and the lean the whole-body IK computes is discarded). Overwrites the
    anchor row of the reference with ``x_priv_bodies`` then delegates to the stock kernel. Falls back
    to ``x_ref`` when ``x_priv`` is unavailable; at zero force ``x_priv`` anchor == ``x_ref`` anchor,
    so it reduces to ordinary anchor tracking. Requires the whole-body-IK ``x_priv`` (torso leans);
    with the arm-only IK the anchor never moves and this is a no-op.
    """
    ref = ref_rigid_body_pos
    if x_priv_bodies is not None:
        ref = ref.clone()
        ref[:, anchor_idx] = x_priv_bodies[:, anchor_idx]
    return compute_global_anchor_pos_rew(current_anchor_pos, ref, anchor_idx, sigma=sigma)


def compute_global_anchor_ori_priv_rew(
    current_anchor_rot: Tensor,
    ref_rigid_body_rot: Tensor,
    anchor_idx: int,
    x_priv_rot: Optional[Tensor] = None,
    sigma: float = 0.4,
) -> Tensor:
    """Global anchor (torso) ORIENTATION reward, retargeted to ``x_priv`` (see the pos variant)."""
    ref = ref_rigid_body_rot
    if x_priv_rot is not None:
        ref = ref.clone()
        ref[:, anchor_idx] = x_priv_rot[:, anchor_idx]
    return compute_global_anchor_ori_rew(current_anchor_rot, ref, anchor_idx, sigma=sigma)


def compute_global_body_lin_vel_priv_rew(
    current_rigid_body_vel: Tensor,
    ref_rigid_body_vel: Tensor,
    x_priv_vel: Optional[Tensor] = None,
    priv_body_ids: Optional[Tensor] = None,
    sigma: float = 1.0,
) -> Tensor:
    """Body linear-velocity reward, with the arm/hand rows RETARGETED to ``x_priv_vel``.

    The velocity analog of :func:`compute_relative_body_pos_priv_rew`. For the DAMPED (Kelvin-Voigt)
    teacher the exerted force is ``K_v * lead + C_v * lead_rate``, so hitting ``F_cmd`` while the
    contact MOVES requires the hand to have a specific VELOCITY (ride-along + lead-rate), not just a
    specific position. ``x_priv_vel`` is the velocity of the ``x_priv`` trajectory when the hand is
    driven at that desired velocity (from the whole-body differential IK); overwrite the IK-governed
    arm/hand rows (``priv_body_ids``) of the reference velocity with it, then delegate to the stock
    BeyondMimic :func:`compute_global_body_lin_vel_rew`. At zero force / no damping the IK no-ops
    (``x_priv_vel`` == the reference velocity on those rows) so this reduces to ordinary velocity
    tracking. Velocities need no spawn/terrain alignment (that offset is a pure translation), so
    ``x_priv_vel`` (raw motion frame) is directly comparable to ``ref_rigid_body_vel``.
    """
    ref = ref_rigid_body_vel
    if x_priv_vel is not None and priv_body_ids is not None:
        ids = priv_body_ids.to(ref.device).long()
        ref = ref.clone()
        ref[:, ids] = x_priv_vel[:, ids]
    return compute_global_body_lin_vel_rew(current_rigid_body_vel, ref, sigma=sigma)


def compute_global_body_ang_vel_priv_rew(
    current_rigid_body_ang_vel: Tensor,
    ref_rigid_body_ang_vel: Tensor,
    x_priv_ang_vel: Optional[Tensor] = None,
    priv_body_ids: Optional[Tensor] = None,
    sigma: float = 3.14,
) -> Tensor:
    """Body ANGULAR-velocity reward, with the arm/hand rows RETARGETED to ``x_priv_ang_vel``.

    The angular twin of :func:`compute_global_body_lin_vel_priv_rew`. For the WRENCH teacher with
    angular contact damping, exerting ``tau_cmd`` while the contact MOVES requires the hand to have a
    specific angular VELOCITY (ride-along + twist rate ``theta_dot``), not just a specific twist.
    ``x_priv_ang_vel`` is the angular velocity of the ``x_priv`` trajectory under that desired hand
    angular velocity (from the whole-body differential IK); overwrite the IK-governed arm/hand rows
    (``priv_body_ids``) of the reference angular velocity with it, then delegate to the stock
    BeyondMimic :func:`compute_global_body_ang_vel_rew`. At zero torque / no damping the IK no-ops
    (``x_priv_ang_vel`` == the reference angular velocity on those rows) so this reduces to ordinary
    angular-velocity tracking. Angular velocities need no spawn/terrain alignment (a pure translation
    offset has zero time-derivative), so ``x_priv_ang_vel`` (raw motion frame) is directly comparable.
    """
    ref = ref_rigid_body_ang_vel
    if x_priv_ang_vel is not None and priv_body_ids is not None:
        ids = priv_body_ids.to(ref.device).long()
        ref = ref.clone()
        ref[:, ids] = x_priv_ang_vel[:, ids]
    return compute_global_body_ang_vel_rew(current_rigid_body_ang_vel, ref, sigma=sigma)


def compute_hand_force_reward(
    force_err: Tensor,
    k_v: Tensor,
    force_cmd: Optional[Tensor] = None,
    active_mask: Optional[Tensor] = None,
    sigma_x: float = 0.0125,
    sigma_F_max: Optional[float] = None,
    weight: float = 1.0,
) -> Tensor:
    """Force-tracking reward along the push axis (mean over ACTIVE hands).

    The force tolerance is a fixed position-lead tolerance ``sigma_x`` scaled by the per-hand
    stiffness (``sigma_F = k_v * sigma_x``), so difficulty is ~invariant to the randomized
    ``K_v`` (a stiff K_v otherwise makes ``sigma_F`` unachievably tight since
    force_err = K_v * position_error). ``sigma_x = 0.0125 m`` reproduces ``sigma_F = 5 N`` at
    ``K_v = 400``.

    ACTIVE-GATING (``force_cmd`` given): a hand with no commanded force contributes NOTHING
    (not a free reward of 1.0), and the reward is the mean over active hands only -- 0 when no
    force is commanded. Without this, ~40-45% of steps (zero-force windows + gaps/ramps) pay
    reward 1.0 regardless of the hands, so a policy that never exerts force still scores high
    and the metric can't distinguish "learned force" from "stood still". Legacy behavior
    (free 1.0 on inactive) is kept when ``force_cmd`` is None.

    ``sigma_F_max`` (given): cap the tolerance so LARGE forces are actually penalized when
    missed (uncapped ``sigma_F`` grows with K_v -> loose at the stiff end where big forces
    live, so partial exertion still scores high and the policy is under-incentivized to push
    hard). Trade-off: too tight vs the achievable position resolution at high K_v starves the
    reward -- tune, don't crank.

    Args:
        force_err: signed force error n_hat.(F_meas - F_cmd) per hand [N, 2] (N).
        k_v: per-hand contact stiffness [N, 2] (N/m).
        force_cmd: commanded force per hand [N, 2, 3] (torso-yaw); enables active-gating.
        active_mask: optional per-hand [N, 2] mask (e.g. the CONTACT flag). A hand is rewarded only
            where mask != 0, so a FREE-SPACE hand (F_cmd>0 but no contact -> F_meas=0) is neither
            rewarded nor penalized -- it must not be forced to exert against nothing.
        sigma_x: position-lead Gaussian width (m); the force width is k_v * sigma_x.
        sigma_F_max: optional absolute cap on sigma_F (N).
        weight: applied externally by combine_rewards; kept 1.0 here.
    """
    sigma_F = (k_v * sigma_x).clamp_min(1e-6)  # [N, 2], per-hand force tolerance
    if sigma_F_max is not None:
        sigma_F = sigma_F.clamp_max(sigma_F_max)
    per_hand = torch.exp(-(force_err**2) / (sigma_F**2))  # [N, 2] in [0, 1]
    if force_cmd is None:
        return weight * per_hand.mean(dim=-1)  # legacy: inactive hands read 1.0 (free reward)
    # Active-gate: mean over hands with a nonzero command AND (if given) in contact; 0 otherwise.
    active = (torch.linalg.vector_norm(force_cmd, dim=-1) > 1e-4).float()  # [N, 2]
    if active_mask is not None:
        active = active * active_mask  # drop free-space (no-contact) hands
    num_active = active.sum(dim=-1)  # [N]
    r = (per_hand * active).sum(dim=-1) / num_active.clamp_min(1.0)
    return weight * torch.where(num_active > 0, r, torch.zeros_like(r))


def compute_hand_force_mse_reward(
    force_err: Tensor,
    force_cmd: Optional[Tensor] = None,
    active_mask: Optional[Tensor] = None,
    force_scale: float = 50.0,
    min_value: Optional[float] = -1.5,
    weight: float = 1.0,
) -> Tensor:
    """Direct (negative) MSE force reward -- a QUADRATIC penalty on the force error.

    Unlike the Gaussian ``compute_hand_force_reward`` (``exp(-err^2/sigma^2)``), which SATURATES
    to a flat 0 far from the target (a not-pushing hand gets ~zero force gradient, so discovery
    must come from the x_priv track), the MSE penalty ``-(err/scale)^2`` has a gradient that GROWS
    with the error (``d r/d err = -2 err/scale^2``). So a hand that isn't exerting gets a strong
    pull toward ``F_cmd`` -- the force reward itself DRIVES discovery, with no sigma curriculum.

    Normalized by ``force_scale`` (N; use ~the max commanded force) so the undershoot range maps to
    ``[-1, 0]`` and the gradient is preserved throughout (no clamp-induced saturation over the
    operating range). ``min_value`` only clamps extreme OVERSHOOT for stability. Active-gated
    exactly like the Gaussian version (nonzero command AND in contact); 0 when no active hand.

    Args:
        force_err: signed force error n_hat.(F_meas - F_cmd) per hand [N, 2] (N).
        force_cmd: commanded force per hand [N, 2, 3]; enables active-gating.
        active_mask: optional per-hand [N, 2] mask (e.g. the CONTACT flag).
        force_scale: normalizer (N); set ~max_force so the undershoot range is [-1, 0].
        min_value: lower clamp on the per-hand penalty (safety vs overshoot); None to disable.
        weight: applied externally by combine_rewards.
    """
    per_hand = -((force_err / max(force_scale, 1e-6)) ** 2)  # [N, 2] <= 0, quadratic (non-saturating)
    if min_value is not None:
        per_hand = per_hand.clamp_min(min_value)
    if force_cmd is None:
        return weight * per_hand.mean(dim=-1)
    active = (torch.linalg.vector_norm(force_cmd, dim=-1) > 1e-4).float()  # [N, 2]
    if active_mask is not None:
        active = active * active_mask
    num_active = active.sum(dim=-1)  # [N]
    r = (per_hand * active).sum(dim=-1) / num_active.clamp_min(1.0)
    return weight * torch.where(num_active > 0, r, torch.zeros_like(r))


def compute_hand_torque_mse_reward(
    torque_err: Tensor,
    torque_cmd: Optional[Tensor] = None,
    active_mask: Optional[Tensor] = None,
    torque_scale: float = 3.0,
    min_value: Optional[float] = -1.5,
    weight: float = 1.0,
) -> Tensor:
    """Direct (negative) MSE moment reward -- the angular twin of :func:`compute_hand_force_mse_reward`.

    Identical shape and gating: a quadratic penalty ``-(torque_err/scale)^2`` whose gradient GROWS with
    the error (non-saturating, so a not-twisting hand is pulled toward ``tau_cmd``), normalized by
    ``torque_scale`` (N.m; use ~the max commanded moment) so the undershoot range maps to ``[-1, 0]``.
    Active-gated on a nonzero moment command AND (if given) the contact flag -- a free-space hand exerts
    no moment, so its row is neither rewarded nor penalized; 0 when no active hand.

    Args:
        torque_err: signed along-axis moment error m_hat.(tau_meas - tau_cmd) per hand [N, 2] (N.m).
        torque_cmd: commanded moment per hand [N, 2, 3] (torso-full frame); enables active-gating.
        active_mask: optional per-hand [N, 2] mask (e.g. the CONTACT flag).
        torque_scale: normalizer (N.m); set ~max_torque so the undershoot range is [-1, 0].
        min_value: lower clamp on the per-hand penalty (safety vs overshoot); None to disable.
        weight: applied externally by combine_rewards.
    """
    per_hand = -((torque_err / max(torque_scale, 1e-6)) ** 2)  # [N, 2] <= 0, quadratic (non-saturating)
    if min_value is not None:
        per_hand = per_hand.clamp_min(min_value)
    if torque_cmd is None:
        return weight * per_hand.mean(dim=-1)
    active = (torch.linalg.vector_norm(torque_cmd, dim=-1) > 1e-4).float()  # [N, 2]
    if active_mask is not None:
        active = active * active_mask
    num_active = active.sum(dim=-1)  # [N]
    r = (per_hand * active).sum(dim=-1) / num_active.clamp_min(1.0)
    return weight * torch.where(num_active > 0, r, torch.zeros_like(r))


def compute_hand_pos_perp_reward(
    current_rigid_body_pos: Tensor,
    ref_rigid_body_pos: Tensor,
    n_hat_w: Tensor,
    hand_body_ids: Tensor,
    sigma_x: float = 0.05,
    weight: float = 1.0,
) -> Tensor:
    """Hand position tracking in the plane perpendicular to the push axis (per-hand mean).

    Args:
        current_rigid_body_pos: live body positions [N, B, 3] (world).
        ref_rigid_body_pos: reference (motion) body positions [N, B, 3] (world).
        n_hat_w: push-axis unit vectors in world frame [N, 2, 3] (0 when inactive -> full 3-D).
        hand_body_ids: [left_hand, right_hand] body indices [2].
        sigma_x: Gaussian width (m).
        weight: applied externally by combine_rewards; kept 1.0 here.
    """
    ids = hand_body_ids.to(current_rigid_body_pos.device).long()
    d = current_rigid_body_pos[:, ids, :] - ref_rigid_body_pos[:, ids, :]  # [N,2,3]
    # remove the component along the push axis: d_perp = d - (d . n_hat) n_hat
    dot = (d * n_hat_w).sum(dim=-1, keepdim=True)  # [N,2,1]
    d_perp = d - dot * n_hat_w
    err = (d_perp**2).sum(dim=-1)  # [N,2]
    return weight * torch.exp(-err / (sigma_x**2)).mean(dim=-1)


__all__ = [
    "compute_global_anchor_ori_priv_rew",
    "compute_global_anchor_pos_priv_rew",
    "compute_global_body_ang_vel_priv_rew",
    "compute_global_body_lin_vel_priv_rew",
    "compute_hand_force_mse_reward",
    "compute_hand_force_reward",
    "compute_hand_pos_perp_reward",
    "compute_hand_torque_mse_reward",
    "compute_relative_body_ori_priv_rew",
    "compute_relative_body_pos_priv_rew",
]
