# SPDX-License-Identifier: Apache-2.0
"""SONIC-style foot / upper-body smoothness rewards, out-of-tree.

Adds the smoothness reward terms SONIC's ``base_5point_local_feet_acc`` recipe uses
that the stock BeyondMimic + L2C2 mimic recipe lacks, to attack residual foot jitter
that shows up even in sim with a clean motion library (a training-quality issue, not
the teleop finite-difference issue). Lives here (not in ProtoMotions core) so it ships
in the job runtime bundle on PYTHONPATH and runs against the baked image unchanged --
same out-of-tree pattern as tasks/force_track/rewards.py and
tasks/common/terrain_conforming_mimic_rewards.py.

Two new kernels + factories are defined here:

* ``compute_joint_acc_penalty`` / ``joint_acc_rew_factory`` -- L2 penalty on the
  finite-difference acceleration of a joint subset. Pass the ankle DOFs to reproduce
  SONIC's ``feet_acc`` (IsaacLab ``joint_acc_l2`` over ``.*ankle.*``). ProtoMotions has
  no joint-acceleration reward, so this is genuinely new.
* ``compute_body_ang_vel_deadzone_penalty`` / ``anti_shake_ang_vel_rew_factory`` --
  squared angular speed above a deadzone for a body subset (SONIC
  ``anti_shake_ang_vel_l2``, deadzone 1.5 rad/s on wrists + head).

``relative_body_pos_subset_rew_factory`` is a thin wrapper around the stock
``compute_relative_body_pos_rew`` kernel (already in the image) that restricts it to a
body subset with a tight sigma -- use the foot bodies with ``sigma=0.1`` to pin the
feet to the reference (mirrors SONIC's local 5-point feet term, std 0.1).

Metadata-driven factory contract: ``weight`` / ``min_value`` / ``deadzone`` (via the
``threshold`` metadata slot) / ``zero_during_grace_period`` are ``MdpComponent``
metadata filtered out before the kernel call, so reward combining behaves like the
stock rewards. NOTE: the kernel arg carrying the deadzone is named ``deadzone`` (not
``threshold``) on purpose -- ``threshold`` is an MdpComponent metadata key and would be
stripped before reaching the kernel.
"""

from typing import Any, Dict, Optional

import torch
from protomotions.envs.context_views import EnvContext
from protomotions.envs.mdp_component import MdpComponent
from torch import Tensor


# =============================================================================
# Kernels
# =============================================================================
def compute_joint_acc_penalty(
    dof_vel: Tensor,
    historical_dof_vel: Tensor,
    dt: float,
    dof_indices: Optional[Tensor] = None,
    prev_step_index: int = 1,
    max_abs_acc: float = 1e4,
) -> Tensor:
    """Joint acceleration penalty (L2 of finite-difference acceleration).

    Approximates joint acceleration as ``(dof_vel_t - dof_vel_{t-1}) / dt`` using the
    clean state-history buffer for the previous step, then penalizes the squared
    acceleration of a joint subset (e.g. the ankles).

    Requires ``num_state_history_steps >= 1`` so ``historical_dof_vel`` has a previous
    step; history index 0 is the current step (BaseEnv._build_global_context reads
    ``processed_actions[:, 1]`` as the previous action, i.e. index 1 == t-1).

    Args:
        dof_vel: Current joint velocities [num_envs, num_dofs].
        historical_dof_vel: Clean historical joint velocities
            [num_envs, history_steps, num_dofs]; index 0 is the current step.
        dt: Control timestep in seconds.
        dof_indices: Optional joint indices to penalize [num_subset]. None = all joints.
        prev_step_index: History index of the previous step (default 1).
        max_abs_acc: Per-DOF bound on the finite-difference acceleration (rad/s^2).

    Returns:
        Acceleration penalty [num_envs].
    """
    prev_idx = min(prev_step_index, historical_dof_vel.shape[1] - 1)
    prev_dof_vel = historical_dof_vel[:, prev_idx]
    acc = (dof_vel - prev_dof_vel) / dt
    if dof_indices is not None:
        acc = acc[:, dof_indices]
    # A single non-finite DOF velocity makes the whole term non-finite, and the epoch mean logged as
    # raw_r/feet_acc then reads Infinity for every env -- the metric dies while the SCALED penalty
    # stays finite (min_value clamps -inf), so the failure is invisible in the reward but the monitor
    # is useless. Bound the acceleration instead. The default sits far above anything physical, so the
    # squared sum still overshoots any sane min_value and the scaled penalty is unchanged; the only
    # difference is that the raw term stays finite and readable.
    acc = torch.nan_to_num(acc, nan=0.0, posinf=max_abs_acc, neginf=-max_abs_acc)
    acc = acc.clamp(-max_abs_acc, max_abs_acc)
    return acc.pow(2).sum(dim=-1)


def compute_body_ang_vel_deadzone_penalty(
    rigid_body_ang_vel: Tensor,
    body_indices: Tensor,
    deadzone: float = 1.5,
) -> Tensor:
    """Deadzone angular-velocity penalty on a body subset (anti-shake).

    Penalizes the squared angular speed *above* a deadzone threshold for the selected
    bodies (e.g. wrists + head), leaving small motions unpenalized so the term targets
    only high-frequency shaking.

    Args:
        rigid_body_ang_vel: Body angular velocities [num_envs, num_bodies, 3].
        body_indices: Body indices to penalize [num_subset].
        deadzone: Angular-speed threshold (rad/s) below which motion is not penalized.

    Returns:
        Anti-shake penalty [num_envs].
    """
    ang_vel = rigid_body_ang_vel[:, body_indices]
    speed = torch.linalg.vector_norm(ang_vel, dim=-1)
    excess = (speed - deadzone).clamp(min=0.0)
    return excess.pow(2).sum(dim=-1)


# =============================================================================
# Factories
# =============================================================================
def joint_acc_rew_factory(
    dof_indices: Tensor,
    weight: float = -2.5e-6,
    min_value: Optional[float] = -1.0,
    prev_step_index: int = 1,
    zero_during_grace_period: bool = True,
    max_abs_acc: float = 1e4,
) -> MdpComponent:
    """Factory for joint-acceleration penalty (SONIC-style ``feet_acc``).

    Pass the ankle DOF indices to reproduce SONIC's ``feet_acc`` over ``.*ankle.*``.
    Needs ``num_state_history_steps >= 1`` (clean historical DOF velocity for the
    previous step). ``zero_during_grace_period`` avoids the huge fake acceleration on
    the first post-reset step.

    SONIC weights: -2.5e-6 (baseline) to -2.5e-7 (release). This uses a finite
    difference (noisier than IsaacLab's analytic ``joint_acc``), so treat the weight as
    a starting point and sweep; ``min_value`` floors the scaled penalty so accel spikes
    can't destabilize training.

    Args:
        dof_indices: Joint indices to penalize (e.g. the ankle DOFs).
        weight: Reward weight (negative).
        min_value: Optional lower clamp on the scaled penalty.
        prev_step_index: History index of the previous step (default 1).
        zero_during_grace_period: Zero the penalty during the post-reset grace period.
        max_abs_acc: Per-DOF bound on the finite-difference acceleration (rad/s^2), so a
            non-finite DOF velocity cannot take the logged raw term to Infinity.

    Returns:
        MdpComponent configured for joint-acceleration penalty.
    """
    static_params: Dict[str, Any] = {
        "weight": weight,
        "dof_indices": dof_indices,
        "prev_step_index": prev_step_index,
        "zero_during_grace_period": zero_during_grace_period,
        "max_abs_acc": max_abs_acc,
    }
    if min_value is not None:
        static_params["min_value"] = min_value

    return MdpComponent(
        compute_func=compute_joint_acc_penalty,
        dynamic_vars={
            "dof_vel": EnvContext.current.dof_vel,
            "historical_dof_vel": EnvContext.historical.dof_vel,
            "dt": EnvContext.dt,
        },
        static_params=static_params,
    )


def anti_shake_ang_vel_rew_factory(
    body_indices: Tensor,
    weight: float = -5e-3,
    deadzone: float = 1.5,
    min_value: Optional[float] = -1.0,
) -> MdpComponent:
    """Factory for deadzone angular-velocity penalty (SONIC ``anti_shake_ang_vel_l2``).

    Pass the wrist + head body indices to reproduce SONIC. Small motions below the
    deadzone are unpenalized so only high-frequency shaking is suppressed.

    Args:
        body_indices: Body indices to penalize (e.g. wrists + head).
        weight: Reward weight (negative). SONIC uses -5e-3.
        deadzone: Angular-speed threshold in rad/s (SONIC uses 1.5).
        min_value: Optional lower clamp on the scaled penalty.

    Returns:
        MdpComponent configured for the anti-shake penalty.
    """
    static_params: Dict[str, Any] = {
        "weight": weight,
        "body_indices": body_indices,
        "deadzone": deadzone,
    }
    if min_value is not None:
        static_params["min_value"] = min_value

    return MdpComponent(
        compute_func=compute_body_ang_vel_deadzone_penalty,
        dynamic_vars={
            "rigid_body_ang_vel": EnvContext.current.rigid_body_ang_vel,
        },
        static_params=static_params,
    )


def relative_body_pos_subset_rew_factory(
    body_indices: Tensor,
    weight: float = 1.0,
    sigma: float = 0.1,
) -> MdpComponent:
    """Factory for a tight relative-body-position reward over a body subset.

    Same anchor-local relative-position kernel as the stock
    ``relative_body_pos_rew_factory`` (already in the image) but restricted to
    ``body_indices`` with a tight ``sigma`` -- use the foot bodies with ``sigma=0.1`` to
    pin the feet to the reference (mirrors SONIC's local 5-point feet term, std 0.1).
    Add this alongside the base full-body relative term, not as a replacement.

    Args:
        body_indices: Body indices to track tightly (e.g. the foot bodies).
        weight: Reward weight (positive; this is an exp reward in [0, 1]).
        sigma: Gaussian kernel width (tight, e.g. 0.1 m).

    Returns:
        MdpComponent configured for tight subset relative-body-position tracking.
    """
    from protomotions.envs.rewards.tracking import compute_relative_body_pos_rew

    return MdpComponent(
        compute_func=compute_relative_body_pos_rew,
        dynamic_vars={
            "current_rigid_body_pos": EnvContext.current.rigid_body_pos,
            "ref_rigid_body_pos": EnvContext.mimic.ref_state.rigid_body_pos,
            "current_anchor_rot": EnvContext.current.anchor_rot,
            "ref_rigid_body_rot": EnvContext.mimic.ref_state.rigid_body_rot,
            "current_anchor_pos": EnvContext.current.anchor_pos,
            "anchor_idx": EnvContext.mimic.anchor_idx,
        },
        static_params={
            "weight": weight,
            "sigma": sigma,
            "body_indices": body_indices,
        },
    )


def relative_body_ori_subset_rew_factory(
    body_indices: Tensor,
    weight: float = 1.0,
    sigma: float = 0.2,
) -> MdpComponent:
    """Factory for a tight relative-body-ORIENTATION reward over a body subset.

    The orientation twin of :func:`relative_body_pos_subset_rew_factory`, and the term the
    SONIC port was missing: ``upper_body_track`` reproduces SONIC's tight local 5-point
    reward but is POSITION-only, so wrist ROTATION is graded solely by the full-body
    ``relative_body_ori`` -- a mean over every body at ``sigma=0.4`` rad, in which a 20 deg
    wrist error moves the reward by well under a percent. Pass the wrist/hand bodies with a
    tight sigma to grade them on their own.

    This is the subset form of SONIC's ``tracking_relative_body_ori_weighted_error``
    (per-body weights); a hard subset is the same thing with 0/1 weights and composes with
    the existing full-body term instead of replacing it.

    Args:
        body_indices: Body indices to track tightly (e.g. the wrist + hand bodies).
        weight: Reward weight (positive; this is an exp reward in [0, 1]).
        sigma: Gaussian kernel width in radians (tight, e.g. 0.2 ~= 11 deg).

    Returns:
        MdpComponent configured for tight subset relative-body-orientation tracking.
    """
    from protomotions.envs.rewards.tracking import compute_relative_body_ori_rew

    return MdpComponent(
        compute_func=compute_relative_body_ori_rew,
        dynamic_vars={
            "current_rigid_body_rot": EnvContext.current.rigid_body_rot,
            "ref_rigid_body_rot": EnvContext.mimic.ref_state.rigid_body_rot,
            "current_anchor_rot": EnvContext.current.anchor_rot,
            "anchor_idx": EnvContext.mimic.anchor_idx,
        },
        static_params={
            "weight": weight,
            "sigma": sigma,
            "body_indices": body_indices,
        },
    )
