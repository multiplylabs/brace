# SPDX-License-Identifier: Apache-2.0
"""Observation kernels for hand-force-conditioned tracking (Idea 1, moving anchor).

Two deployable force channels: the commanded force ``F_cmd`` (user/schedule input) and
the exerted/measured force ``F_meas``. On the real robot ``F_meas`` is the MCC
Jacobian-transpose estimate from motor ``tau_est``; in training it is the analytic
virtual-spring reaction (see control.py). Both are in the torso-yaw frame.
"""

from typing import Optional

import torch
from protomotions.utils.rotations import (
    calc_heading_quat_inv,
    quat_conjugate,
    quat_mul_norm,
    quat_rotate,
    quat_to_exp_map,
)
from torch import Tensor


def compute_hand_force_obs(force: Tensor, scale: float = 0.02) -> Tensor:
    """Flatten a per-hand force to a flat observation, scaled to O(1).

    Accepts either a single frame [N,2,3] -> [N,6] or a newest-first history [N,T,2,3] ->
    [N,T*6]; any trailing dims are flattened.
    """
    return force.reshape(force.shape[0], -1) * scale


def build_x_priv_reduced_coords_target_poses(
    dof_priv_delta: Optional[Tensor] = None,
    xpriv_anchor_rot_delta: Optional[Tensor] = None,
    xpriv_anchor_pos_delta: Optional[Tensor] = None,
    **kwargs,
) -> Tensor:
    """Reduced-coords mimic goal built on ``x_priv`` instead of ``x_ref`` ("x_priv input").

    Thin wrapper over the stock :func:`build_reduced_coords_target_poses`: it adds the joint-space
    x_priv lead ``delta_theta`` (:attr:`HandForce.dof_priv_delta`, the endpoint-compliance deflection
    ``K_q^-1 J^T F_cmd`` that produces ``F_cmd`` against the servo) to the reference DOF targets
    ``mimic_ref_dof_pos`` BEFORE the goal obs is assembled, then delegates unchanged. So the frozen
    flow + residual encoder now observe the ALREADY-displaced joint target (track x_priv) while the
    moving-anchor spring in control.py keeps measuring the lead relative to ``x_ref`` -- tracking the
    goal therefore yields ``F_meas = F_cmd`` at the operating point.

    ``delta_theta`` is applied to EVERY future-horizon step (broadcast): the lead is quasi-static over
    the ~0.4 s lookahead, and any residual error is absorbed by the closed-loop force reward. Output
    width and frame are byte-for-byte identical to the stock builder (same key can be swapped in
    place, so the frozen-flow goal-width guard still passes). ``delta_theta`` is zeros when the
    control's ``publish_dof_priv_delta`` is off, reducing this exactly to the stock ``x_ref`` goal.

    FULL x_priv GOAL (``xpriv_anchor_*_delta`` given, publish_full_xpriv_goal): the reduced-coords goal
    encodes the pose as ANCHOR (torso) rot/height + joint angles, so displacing only the joints leaves an
    inconsistent hybrid (bent joints, upright torso frame). The anchor deltas fix that -- the torso-local
    bend ``R`` right-multiplies the reference anchor rotation (so the goal's torso frame carries the
    brace) and the torso position shift is added (its z is the target-height channel). All are the
    current-step x_priv delta, broadcast over the horizon (quasi-static brace). None -> DOF-only (legacy).

    Args:
        dof_priv_delta: joint-space lead [N, Ndof] (zeros -> no displacement). None also -> no-op.
        xpriv_anchor_rot_delta: torso-local bend R [N, 4] xyzw (x_priv_anchor = ref_anchor * R). None -> skip.
        xpriv_anchor_pos_delta: torso position shift [N, 3] (raw frame; height uses z). None -> skip.
        **kwargs: forwarded verbatim to :func:`build_reduced_coords_target_poses` (the mimic-target
            dynamic vars + static params from the stock factory), including ``mimic_ref_dof_pos``.
    """
    from protomotions.envs.obs import build_reduced_coords_target_poses
    from protomotions.utils.rotations import quat_mul

    ref_dof = kwargs.get("mimic_ref_dof_pos")
    if dof_priv_delta is not None and ref_dof is not None:
        # [N,Ndof] -> [N,1,Ndof], broadcast over the future-steps axis of [N,future_steps,Ndof].
        kwargs["mimic_ref_dof_pos"] = ref_dof + dof_priv_delta.unsqueeze(1)
    ref_arot = kwargs.get("mimic_ref_anchor_rot")
    if xpriv_anchor_rot_delta is not None and ref_arot is not None:
        # Right-multiply each horizon step's reference torso rot by the torso-local x_priv bend R (xyzw).
        n, f = ref_arot.shape[0], ref_arot.shape[1]
        r = xpriv_anchor_rot_delta.unsqueeze(1).expand(n, f, 4).reshape(-1, 4)
        kwargs["mimic_ref_anchor_rot"] = quat_mul(ref_arot.reshape(-1, 4), r, True).reshape(n, f, 4)
    ref_apos = kwargs.get("mimic_ref_anchor_pos")
    if xpriv_anchor_pos_delta is not None and ref_apos is not None:
        kwargs["mimic_ref_anchor_pos"] = ref_apos + xpriv_anchor_pos_delta.unsqueeze(1)
    return build_reduced_coords_target_poses(**kwargs)


def compute_priv_arm_pos_obs(
    x_priv_bodies: Tensor,
    anchor_rot: Tensor,
    anchor_pos: Tensor,
    arm_body_ids: Tensor,
    scale: float = 1.0,
) -> Tensor:
    """PRIVILEGED obs: the IK'd ``x_priv`` arm-body positions in the current anchor (yaw) frame.

    Fed only to the teacher's privileged encoder (and critic). Expresses the displaced whole-body
    target the same anchor-relative way the mimic goal expresses ``x_ref``:
    ``R_yaw^-1 (x_priv_body - anchor_pos)`` per selected arm/hand body, flattened.

    Args:
        x_priv_bodies: IK'd privileged body positions [N, B, 3] (world).
        anchor_rot: current anchor rotation [N, 4] (w-last).
        anchor_pos: current anchor position [N, 3].
        arm_body_ids: arm/hand body indices to expose [K].
        scale: output scale (positions are already O(0.1-1) m; keep 1.0).
    """
    ids = arm_body_ids.long()
    k = ids.shape[0]
    if x_priv_bodies is None:
        # Not yet computed (initial reset obs before the first control step, or a control path
        # with compute_x_priv off) -> zero the privileged channel for this frame.
        return torch.zeros(anchor_pos.shape[0], k * 3, device=anchor_pos.device, dtype=anchor_pos.dtype)
    ids = ids.to(x_priv_bodies.device)
    rel = x_priv_bodies[:, ids] - anchor_pos.unsqueeze(1)  # [N,K,3]
    heading_inv = calc_heading_quat_inv(anchor_rot, w_last=True)  # [N,4]
    he = heading_inv.unsqueeze(1).expand(-1, k, -1).reshape(-1, 4)
    rel_local = quat_rotate(he, rel.reshape(-1, 3), w_last=True).reshape(rel.shape)
    return rel_local.reshape(rel.shape[0], -1) * scale


def compute_priv_wb_delta_obs(
    x_priv_bodies: Tensor,
    x_priv_rot: Tensor,
    ref_body_pos: Tensor,
    ref_body_rot: Tensor,
    body_ids: Tensor,
    anchor_idx: int,
    x_priv_vel: Optional[Tensor] = None,
    ref_body_vel: Optional[Tensor] = None,
) -> Tensor:
    """PRIVILEGED obs: the WHOLE-BODY ``x_ref -> x_priv`` brace delta (position + orientation [+ velocity]).

    This is the supervised target for the residual actor's auxiliary decoder head: given ``x_ref``
    (the mimic goal it already sees) the head reconstructs the SoftMimic brace the reward tracks --
    the pushed-hand lead ``F_cmd/K_v``, the CoP-aware CoM lean and the leg/torso reconfiguration that
    carries it. We expose the DELTA (not the absolute pose) so the target isolates the brace: it is
    ~0 at zero force / free space (``x_priv == x_ref``) and grows with the commanded force.

    Framed exactly like the reward's ``compute_relative_body_pos_priv_rew`` (anchor-relative in the
    REFERENCE heading frame), so the label is what the reward actually tracks and is frame-invariant
    (independent of the robot's absolute position / heading error / spawn+terrain alignment). Per
    selected (non-anchor) body, two 3-vectors (three with the velocity channel), flattened:
      * position delta ``R_ref_yaw^-1 (x_priv - x_ref)`` in the reference anchor (yaw) frame -- the
        anchor TRANSLATION cancels in the delta, so only the reference heading rotation is applied;
      * orientation delta as the exp-map (rotation vector) of ``q_priv (x) q_ref^-1`` -- the world
        relative rotation from the reference body orientation to the privileged one (frame-invariant).

    VELOCITY channel (opt-in, Kelvin-Voigt/damped teacher): when ``ref_body_vel`` is wired a THIRD
    3-vector per body is appended -- the force-consistent velocity brace delta
    ``R_ref_yaw^-1 (x_priv_vel - ref_vel)`` in the same reference heading frame -- so the decoder
    reconstructs the hand VELOCITY that holds the damped force, not only the pose lead. It is ~0 at
    zero force / steady state (``x_priv_vel == ref_vel``) exactly like the position delta, and because
    the lead is integrated by the CONSISTENT reference model it is the time-derivative of the position
    delta, so the two labels are mutually consistent (they reinforce, they do not compete). Output
    width is ``[N, K*9]`` with the channel, ``[N, K*6]`` without -- keyed on ``ref_body_vel`` (always
    available) so the width is stable even on the pre-first-step reset frame where ``x_priv_vel`` is
    still ``None``.

    ``x_priv_bodies`` / ``ref_body_pos`` live in the same (reward) frame -- control adds the
    spawn/terrain offset to ``x_priv`` so it matches ``EnvContext.mimic.ref_state`` -- so their
    difference is the small brace displacement. ``x_priv_rot`` / ``ref_body_rot`` are both world
    (w-last), so their relative rotation is directly comparable. The RAW delta is returned unscaled;
    the agent standardizes it per-element (running mean/std) before the reconstruction MSE, so no
    hand-tuned position/orientation/velocity scales are needed here.

    Args:
        x_priv_bodies: IK'd privileged body positions [N, Nb, 3], or ``None`` (not yet computed).
        x_priv_rot: IK'd privileged body orientations [N, Nb, 4] (world, w-last), or ``None``.
        ref_body_pos: reference body positions [N, Nb, 3] (same frame as x_priv).
        ref_body_rot: reference body orientations [N, Nb, 4] (world, w-last).
        body_ids: non-anchor body indices to expose [K].
        anchor_idx: index of the anchor body (its reference heading frames the position/velocity delta).
        x_priv_vel: IK'd privileged body linear velocities [N, Nb, 3] (world), or ``None``. Only used
            when ``ref_body_vel`` is provided (else the velocity channel is off).
        ref_body_vel: reference body linear velocities [N, Nb, 3] (world). Providing this ENABLES the
            velocity channel (width K*9); omit it for the pose-only target (width K*6).
    """
    ids = body_ids.long()
    k = ids.shape[0]
    n = ref_body_pos.shape[0]
    # Velocity channel is opt-in: appended when ref_body_vel is wired -> width K*9, else K*6. Keyed on
    # the always-available reference velocity so the width is stable on the pre-first-step reset frame.
    include_vel = ref_body_vel is not None
    per_body = 9 if include_vel else 6
    if x_priv_bodies is None or x_priv_rot is None:
        # Not yet computed (initial reset obs before the first control step) -> zero the target for
        # this frame. Width is static regardless, so the buffer/critic shapes are stable.
        return torch.zeros(n, k * per_body, device=ref_body_pos.device, dtype=ref_body_pos.dtype)
    ids = ids.to(x_priv_bodies.device)

    # Position brace delta in the REFERENCE anchor heading frame (matches the reward). The anchor
    # translation cancels in (x_priv - x_ref), so only the reference heading rotation is applied.
    ref_anchor_rot = ref_body_rot[:, anchor_idx]  # [N,4]
    heading_inv = calc_heading_quat_inv(ref_anchor_rot, w_last=True)  # [N,4]
    he = heading_inv.unsqueeze(1).expand(-1, k, -1).reshape(-1, 4)
    dpos = (x_priv_bodies[:, ids] - ref_body_pos[:, ids]).reshape(-1, 3)  # [N*K,3]
    dpos_local = quat_rotate(he, dpos, w_last=True).reshape(n, k, 3)

    # Orientation brace delta as the exp-map of q_priv (x) q_ref^-1 (world relative rotation).
    q_priv = x_priv_rot[:, ids].reshape(-1, 4)
    q_ref = ref_body_rot[:, ids].reshape(-1, 4)
    q_rel = quat_mul_norm(q_priv, quat_conjugate(q_ref, w_last=True), w_last=True)  # [N*K,4]
    dori = quat_to_exp_map(q_rel, w_last=True).reshape(n, k, 3)

    outs = [dpos_local, dori]
    if include_vel:
        # Velocity brace delta (x_priv_vel - ref_vel) in the SAME reference heading frame. x_priv_vel
        # is None only on a damping-off path (x_priv already returned above on the reset frame) ->
        # zero that channel so the width stays K*9.
        if x_priv_vel is None:
            dvel_local = torch.zeros(n, k, 3, device=ref_body_pos.device, dtype=ref_body_pos.dtype)
        else:
            dvel = (x_priv_vel[:, ids] - ref_body_vel[:, ids]).reshape(-1, 3)  # [N*K,3]
            dvel_local = quat_rotate(he, dvel, w_last=True).reshape(n, k, 3)
        outs.append(dvel_local)

    return torch.cat(outs, dim=-1).reshape(n, k * per_body)


def compute_k_v_obs(k_v: Tensor) -> Tensor:
    """PRIVILEGED obs: per-hand contact stiffness, log-scaled to ~[-1, 1] over [40, 1000] N/m.

    ``(log K_v - log 200) / log 5`` maps the geometric center (~200) to 0 and the [40,1000] bounds
    to about [-1, 1]. Not obs-normalized (the extrinsics encoder skips normalization), so scale here.
    """
    return (torch.log(k_v.clamp_min(1e-6)) - 5.3) / 1.6


def compute_c_v_obs(c_v: Optional[Tensor], k_v: Tensor) -> Tensor:
    """PRIVILEGED obs: per-hand contact DAMPING, exposed as the log RELAXATION TIME tau = C_v / K_v.

    The contact damping is set from a relaxation time ``tau = C_v / K_v`` (the time constant of the
    lead's first-order approach to ``F_cmd / K_v``), so the physically meaningful, K_v-invariant
    quantity to show the critic is ``tau``, not ``C_v`` (which co-varies with the randomized K_v).
    ``(log tau - log 0.08) / 1.0`` centers the ~40-150 ms band near 0 with an O(1) spread. Returns 0
    when damping is off (``c_v`` is None, the quasi-static teacher) so the channel is a stable-width
    no-op there. Not obs-normalized (extrinsics encoder skips normalization), so it is scaled here.
    """
    if c_v is None:
        return torch.zeros_like(k_v)
    tau = (c_v / k_v.clamp_min(1e-6)).clamp_min(1e-4)
    return torch.log(tau) + 2.5  # log(0.08) ~= -2.53 -> center the 40-150 ms band near 0


__all__ = [
    "compute_c_v_obs",
    "compute_hand_force_obs",
    "compute_k_v_obs",
    "compute_priv_arm_pos_obs",
    "compute_priv_wb_delta_obs",
]
