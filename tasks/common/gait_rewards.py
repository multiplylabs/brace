# SPDX-License-Identifier: Apache-2.0
"""Gait-quality rewards, out-of-tree.

Adds a foot-slip penalty the stock BeyondMimic + L2C2 recipe lacks. Lives here (not in
ProtoMotions core) so it ships in the job runtime bundle on PYTHONPATH and runs against the
baked image unchanged -- same out-of-tree pattern as ``tasks/common/smoothness_rewards.py``
and ``tasks/force_track/rewards.py``.

Design note -- why foot-slip and not a heavier foot-motion penalty: the feetacc experiment
found that penalties which impose a FIXED per-step cost on any foot motion (a tight foot-position
pin, a heavy joint-acceleration penalty, a contact-force-change penalty) suppress swing
initiation on short gaits (shuffle/drag). Foot slip is safe against that failure mode because it
is GATED ON CONTACT: it penalizes horizontal foot velocity only while the foot is planted, and
is exactly zero during swing -- so it improves stance quality (no skating) without ever taxing
stepping. It composes with contact-schedule matching (which rewards CORRECT stepping timing) and
a mild power penalty; none of the three conflict with the mimic tracking terms.

The module also hosts HEFT-derived tracking terms that ProtoMotions core lacks a subset variant of:
the dense foot-air-time shaping (``feet_air_time_dense``, HEFT ``feet_air_time_ref_dense``) and a
dedicated root-velocity tracking reward (``root_(ang_)vel_tracking``, HEFT ``root_vel_tracking`` /
``root_ang_vel_tracking``), and a joint (DOF) velocity tracking reward (``joint_vel_tracking``,
HEFT ``joint_vel_tracking``).
"""

from typing import Any, Dict, Optional

import torch
from protomotions.envs.context_views import EnvContext
from protomotions.envs.mdp_component import MdpComponent
from torch import Tensor


def compute_foot_slip_penalty(
    rigid_body_vel: Tensor,
    rigid_body_contacts: Tensor,
    foot_indices: Tensor,
    contact_eps: float = 0.5,
) -> Tensor:
    """Foot-slip penalty: squared horizontal foot speed while the foot is in contact.

    Only the STANCE phase is penalized (contact gate), so swing feet are unaffected and the
    term never suppresses stepping. Uses the world-frame horizontal (xy) velocity of the foot
    bodies; a planted foot should have ~0 horizontal velocity, so any nonzero value is skating.

    Args:
        rigid_body_vel: Body linear velocities [num_envs, num_bodies, 3] (world).
        rigid_body_contacts: Per-body contact flags/forces [num_envs, num_bodies]; treated as a
            0/1 stance gate via ``> contact_eps`` (robust to bool flags or force magnitudes).
        foot_indices: Foot body indices [num_feet] (e.g. the ankle_roll links).
        contact_eps: Threshold above which a body counts as in contact.

    Returns:
        Foot-slip penalty [num_envs].
    """
    idx = foot_indices.to(rigid_body_vel.device).long()
    v_xy = rigid_body_vel[:, idx, :2]  # [N, F, 2] horizontal foot velocity
    speed_sq = v_xy.pow(2).sum(dim=-1)  # [N, F]
    in_contact = (rigid_body_contacts[:, idx].float() > contact_eps).float()  # [N, F] stance gate
    return (in_contact * speed_sq).sum(dim=-1)


def foot_slip_rew_factory(
    foot_indices: Tensor,
    weight: float = -0.75,
    min_value: Optional[float] = -1.0,
    contact_eps: float = 0.5,
) -> MdpComponent:
    """Factory for the contact-gated foot-slip penalty.

    Args:
        foot_indices: Foot body indices to penalize (e.g. the ankle_roll links).
        weight: Reward weight (negative).
        min_value: Optional lower clamp on the scaled penalty (floors slip spikes).
        contact_eps: Contact-gate threshold.

    Returns:
        MdpComponent configured for the foot-slip penalty.
    """
    static_params: Dict[str, Any] = {
        "weight": weight,
        "foot_indices": foot_indices,
        "contact_eps": contact_eps,
    }
    if min_value is not None:
        static_params["min_value"] = min_value

    return MdpComponent(
        compute_func=compute_foot_slip_penalty,
        dynamic_vars={
            "rigid_body_vel": EnvContext.current.rigid_body_vel,
            "rigid_body_contacts": EnvContext.current.rigid_body_contacts,
        },
        static_params=static_params,
    )


def compute_feet_air_time_dense(
    current_rigid_body_pos: Tensor,
    rigid_body_contacts: Tensor,
    ref_rigid_body_contacts: Tensor,
    foot_indices: Tensor,
    air_h_low: float = 0.05,
    air_h_high: float = 0.15,
    contact_h_low: float = 0.10,
    contact_h_high: float = 0.18,
    contact_eps: float = 0.5,
) -> Tensor:
    """Dense foot-height-band shaping vs the reference contact schedule (HEFT ``feet_air_time_ref_dense``).

    Per foot, compares the sim contact state to the REFERENCE contact schedule and returns a
    per-step "badness" in [0, 1] (mean over feet; use a NEGATIVE weight -> penalty in [-w, 0]):

      * mismatch (sim contact != ref contact) -> 1.0. A flat max penalty; being strictly larger
        than any height penalty below makes the gradient monotone toward "match the ref, then
        clear/plant" (HEFT's design -- prevents the policy from dodging the clearance shaping by
        touching down early).
      * both swing (sim & ref both airborne) -> anti-DRAG: 1 - clamp((h - air_h_low)/span, 0, 1).
        Low foot -> 1 (dragging), foot cleared to air_h_high -> 0. Encourages swing clearance.
      * both stance (sim & ref both in contact) -> anti-FLOAT: clamp((h - contact_h_low)/span, 0, 1).
        Foot below contact_h_low -> 0 (correctly planted), foot floating above -> up to 1.

    Foot height ``h`` is the world Z of the foot body (flat-ground assumption, true for the mimic
    locomotion dataset).

    CALIBRATION (the one thing that must be right): ``contact_h_low`` MUST sit ABOVE the foot
    body's height when the foot is planted at the default standing pose, so a correctly planted
    foot yields exactly 0. If it is set below the planted height, stance incurs a constant
    per-step penalty -- the fixed foot-motion cost that suppresses swing initiation (the trap the
    feetacc recipe documents). Defaults target the G1 ``ankle_roll_link`` (planted ~0.03-0.05 m);
    measure yours and keep ``contact_h_low`` comfortably above it.

    Args:
        current_rigid_body_pos: live body positions [N, B, 3] (world).
        rigid_body_contacts: sim per-body contact flags/forces [N, B] (gated by > contact_eps).
        ref_rigid_body_contacts: reference per-body contact flags [N, B] (the target schedule).
        foot_indices: foot body indices [F] (e.g. the ankle_roll links).
        air_h_low / air_h_high: swing-clearance band (m); below low = full drag, above high = clear.
        contact_h_low / contact_h_high: stance band (m); below low = planted (0), above high = full float.
        contact_eps: contact-gate threshold.

    Returns:
        Dense gait-shaping badness [N] in [0, 1].
    """
    idx = foot_indices.to(current_rigid_body_pos.device).long()
    h = current_rigid_body_pos[:, idx, 2]  # [N, F] world foot height
    cur = rigid_body_contacts[:, idx].float() > contact_eps  # [N, F] sim stance
    tgt = ref_rigid_body_contacts[:, idx].float() > contact_eps  # [N, F] reference stance
    mismatch = cur ^ tgt
    both_air = (~cur) & (~tgt)
    both_contact = cur & tgt

    air_ratio = ((h - air_h_low) / max(air_h_high - air_h_low, 1e-6)).clamp(0.0, 1.0)
    drag = 1.0 - air_ratio  # low foot -> 1, cleared -> 0
    t_contact = ((h - contact_h_low) / max(contact_h_high - contact_h_low, 1e-6)).clamp(0.0, 1.0)  # planted -> 0

    badness = torch.where(mismatch, torch.ones_like(h), torch.zeros_like(h))
    badness = torch.where(both_air, drag, badness)
    badness = torch.where(both_contact, t_contact, badness)
    return badness.mean(dim=-1)


def feet_air_time_dense_rew_factory(
    foot_indices: Tensor,
    weight: float = -1.0,
    min_value: Optional[float] = -1.0,
    air_h_low: float = 0.05,
    air_h_high: float = 0.15,
    contact_h_low: float = 0.10,
    contact_h_high: float = 0.18,
    contact_eps: float = 0.5,
    zero_during_grace_period: bool = True,
) -> MdpComponent:
    """Factory for the dense foot-height-band gait shaping (HEFT ``feet_air_time_ref_dense``).

    See ``compute_feet_air_time_dense`` for the CALIBRATION requirement on ``contact_h_low``.
    ``zero_during_grace_period`` avoids penalizing the post-reset settling frames.

    Args:
        foot_indices: foot body indices (e.g. the ankle_roll links).
        weight: reward weight (negative; the kernel returns a [0, 1] badness).
        min_value: optional lower clamp on the scaled penalty.
        air_h_low / air_h_high / contact_h_low / contact_h_high / contact_eps: band params.
        zero_during_grace_period: zero the penalty during the post-reset grace period.

    Returns:
        MdpComponent configured for the dense foot-air-time shaping.
    """
    static_params: Dict[str, Any] = {
        "weight": weight,
        "foot_indices": foot_indices,
        "air_h_low": air_h_low,
        "air_h_high": air_h_high,
        "contact_h_low": contact_h_low,
        "contact_h_high": contact_h_high,
        "contact_eps": contact_eps,
        "zero_during_grace_period": zero_during_grace_period,
    }
    if min_value is not None:
        static_params["min_value"] = min_value

    return MdpComponent(
        compute_func=compute_feet_air_time_dense,
        dynamic_vars={
            "current_rigid_body_pos": EnvContext.current.rigid_body_pos,
            "rigid_body_contacts": EnvContext.current.rigid_body_contacts,
            "ref_rigid_body_contacts": EnvContext.mimic.ref_state.rigid_body_contacts,
        },
        static_params=static_params,
    )


# ---------------------------------------------------------------------------
# Root (pelvis) velocity tracking -- HEFT ``root_vel_tracking`` / ``root_ang_vel_tracking``.
#
# The base global-track recipe already tracks per-body linear/angular velocity (``body_lin_vel`` /
# ``body_ang_vel``), but region-weighted over ALL tracked bodies -- so the root/pelvis is only one
# contributor averaged in with the limbs. HEFT additionally carries a DEDICATED root-velocity term
# so the base's translational/rotational velocity is pinned to the reference in its own right --
# useful for global tracking (bounds root drift) and for holding a clean standstill under explicit
# PD. These kernels port that: the same exp(-||v - v_ref||^2 / sigma^2) form as the BeyondMimic
# body-velocity reward, but restricted to the root body index (positive reward, positive weight).
# ---------------------------------------------------------------------------


def compute_root_lin_vel_tracking(
    current_rigid_body_vel: Tensor,
    ref_rigid_body_vel: Tensor,
    root_indices: Tensor,
    sigma: float = 1.0,
) -> Tensor:
    """Root linear-velocity tracking: ``exp(-||v_root - v_root_ref||^2 / sigma^2)`` (HEFT ``root_vel_tracking``).

    Mirrors ProtoMotions' ``compute_global_body_lin_vel_rew`` but selects only the root body/bodies
    (e.g. the pelvis), so the base's world-frame linear velocity is tracked as its own term on top
    of the region-weighted ``body_lin_vel``. Positive reward in (0, 1]; use a POSITIVE weight.

    Args:
        current_rigid_body_vel: Live body linear velocities [N, B, 3] (world).
        ref_rigid_body_vel: Reference body linear velocities [N, B, 3] (world).
        root_indices: Root body index/indices [R] (e.g. the pelvis; typically one body).
        sigma: Gaussian kernel width (HEFT uses 1.0).

    Returns:
        Root linear-velocity tracking reward [N].
    """
    idx = root_indices.to(current_rigid_body_vel.device).long()
    err = (current_rigid_body_vel[:, idx] - ref_rigid_body_vel[:, idx]).pow(2).sum(dim=-1).mean(dim=-1)
    return torch.exp(-err / (sigma**2))


def compute_root_ang_vel_tracking(
    current_rigid_body_ang_vel: Tensor,
    ref_rigid_body_ang_vel: Tensor,
    root_indices: Tensor,
    sigma: float = 3.14,
) -> Tensor:
    """Root angular-velocity tracking: ``exp(-||w_root - w_root_ref||^2 / sigma^2)`` (HEFT ``root_ang_vel_tracking``).

    Root-restricted counterpart of ``compute_global_body_ang_vel_rew``. Positive reward in (0, 1];
    use a POSITIVE weight. HEFT uses sigma 3.0; 3.14 matches this recipe's ``body_ang_vel`` term.

    Args:
        current_rigid_body_ang_vel: Live body angular velocities [N, B, 3] (world).
        ref_rigid_body_ang_vel: Reference body angular velocities [N, B, 3] (world).
        root_indices: Root body index/indices [R] (e.g. the pelvis).
        sigma: Gaussian kernel width.

    Returns:
        Root angular-velocity tracking reward [N].
    """
    idx = root_indices.to(current_rigid_body_ang_vel.device).long()
    err = (current_rigid_body_ang_vel[:, idx] - ref_rigid_body_ang_vel[:, idx]).pow(2).sum(dim=-1).mean(dim=-1)
    return torch.exp(-err / (sigma**2))


def root_lin_vel_tracking_rew_factory(
    root_indices: Tensor,
    weight: float = 1.0,
    sigma: float = 1.0,
) -> MdpComponent:
    """Factory for the dedicated root linear-velocity tracking reward (HEFT ``root_vel_tracking``).

    Args:
        root_indices: Root body index/indices (e.g. the pelvis).
        weight: Reward weight (POSITIVE; the kernel returns a (0, 1] reward).
        sigma: Gaussian kernel width.

    Returns:
        MdpComponent configured for root linear-velocity tracking.
    """
    return MdpComponent(
        compute_func=compute_root_lin_vel_tracking,
        dynamic_vars={
            "current_rigid_body_vel": EnvContext.current.rigid_body_vel,
            "ref_rigid_body_vel": EnvContext.mimic.ref_state.rigid_body_vel,
        },
        static_params={"weight": weight, "root_indices": root_indices, "sigma": sigma},
    )


def root_ang_vel_tracking_rew_factory(
    root_indices: Tensor,
    weight: float = 1.0,
    sigma: float = 3.14,
) -> MdpComponent:
    """Factory for the dedicated root angular-velocity tracking reward (HEFT ``root_ang_vel_tracking``).

    Args:
        root_indices: Root body index/indices (e.g. the pelvis).
        weight: Reward weight (POSITIVE; the kernel returns a (0, 1] reward).
        sigma: Gaussian kernel width.

    Returns:
        MdpComponent configured for root angular-velocity tracking.
    """
    return MdpComponent(
        compute_func=compute_root_ang_vel_tracking,
        dynamic_vars={
            "current_rigid_body_ang_vel": EnvContext.current.rigid_body_ang_vel,
            "ref_rigid_body_ang_vel": EnvContext.mimic.ref_state.rigid_body_ang_vel,
        },
        static_params={"weight": weight, "root_indices": root_indices, "sigma": sigma},
    )


# ---------------------------------------------------------------------------
# Joint (DOF) velocity tracking -- HEFT ``joint_vel_tracking``.
#
# The base recipe tracks CARTESIAN velocities (``body_lin_vel``/``body_ang_vel``, plus the
# dedicated ``root_lin_vel``/``root_ang_vel`` here), but not JOINT-space velocity. HEFT adds a
# dedicated ``joint_vel_tracking`` term (w=0.5). Matching leg-joint *velocities* (not just
# positions) is what makes swing look natural rather than positionally-correct-but-dead, so this
# complements -- never opposes -- the Cartesian velocity terms (all pull toward the reference
# motion's velocities). It is orthogonal to the mild ``pow``/``feet_acc`` regularizers, which
# penalize effort/accel rather than track a target.
# ---------------------------------------------------------------------------


def compute_joint_vel_tracking(
    current_dof_vel: Tensor,
    ref_dof_vel: Tensor,
    sigma: float = 3.0,
) -> Tensor:
    """Joint-velocity tracking: ``exp(-mean_j (q̇_j - q̇ref_j)^2 / sigma^2)`` (HEFT ``joint_vel_tracking``).

    Mean-over-DOF squared velocity error through a Gaussian kernel (positive reward in (0, 1];
    use a POSITIVE weight). Mean (not sum) keeps the scale independent of DOF count so ``sigma``
    is interpretable per-joint. HEFT uses sigma 3.0.

    Args:
        current_dof_vel: Live joint velocities [N, ndof].
        ref_dof_vel: Reference joint velocities [N, ndof].
        sigma: Gaussian kernel width (rad/s scale).

    Returns:
        Joint-velocity tracking reward [N].
    """
    err = (current_dof_vel - ref_dof_vel).pow(2).mean(dim=-1)
    return torch.exp(-err / (sigma**2))


def joint_vel_tracking_rew_factory(
    weight: float = 0.5,
    sigma: float = 3.0,
) -> MdpComponent:
    """Factory for the dedicated joint (DOF) velocity tracking reward (HEFT ``joint_vel_tracking``).

    Args:
        weight: Reward weight (POSITIVE; the kernel returns a (0, 1] reward).
        sigma: Gaussian kernel width.

    Returns:
        MdpComponent configured for joint-velocity tracking.
    """
    return MdpComponent(
        compute_func=compute_joint_vel_tracking,
        dynamic_vars={
            "current_dof_vel": EnvContext.current.dof_vel,
            "ref_dof_vel": EnvContext.mimic.ref_state.dof_vel,
        },
        static_params={"weight": weight, "sigma": sigma},
    )
