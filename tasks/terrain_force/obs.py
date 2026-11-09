# SPDX-License-Identifier: Apache-2.0
"""Privileged observations for the terrain-conforming FORCE teacher and its RMA student.

TEACHER (encoder extrinsics). One channel beyond what the terrain mimic teacher already has
(``terrain`` scan + ``priv_root_height``): the local surface NORMAL in the robot's heading frame. It is
the most force-relevant terrain quantity there is -- the normal is what fixes the direction and size of
the gravity load the brace must fight, and therefore how much of a commanded push the support polygon
can actually absorb. The heightmap scan encodes it implicitly as a spatial gradient over 256
bilinearly-interpolated samples; handing the encoder the 3-vector directly is the same trade
``priv_root_height`` (E1) makes for the scan's offset.

HEADING FRAME, not world: what matters is the slope relative to the direction the robot faces (uphill
vs across-slope vs downhill), and a heading-relative channel is invariant to where in the terrain grid
the env spawned. Bounded in [-1, 1] by construction, which matters because extrinsics BYPASS the
running obs-normalizer -- an unbounded encoder input would destabilize the 16-dim latent.

STUDENT (UniFP concurrent-state-estimator targets). The two ACHIEVED-state channels below are the
kinematic half of the auxiliary regression the blind student's history encoder is trained on, ported
from ``experiments/force_dual/flow_dual_force_richobs_stockgains_unifp.py`` (UniFP, CoRL 2025:
``adaptation_weights = [.2, .2, 1.0, 1.0]`` -- force targets weighted ~5x the kinematic ones). The force
half needs no new kernel: ``hand_force_meas`` already ships the measured per-hand load in the torso-yaw
frame at the same 0.02 scale.

Same frame convention as the slope normal and as the force channels -- anchor HEADING frame, O(1)
scaled -- so the whole auxiliary vector shares one frame and one magnitude scale. Both are
TRAINING-ONLY: they never enter the frozen trunk's inputs, so the ONNX contract is untouched.
"""

from typing import Optional

import torch
from protomotions.utils.rotations import calc_heading_quat_inv, quat_rotate
from torch import Tensor


def compute_priv_slope_normal_obs(slope_normal: Optional[Tensor], anchor_rot: Tensor) -> Tensor:
    """PRIVILEGED obs: local terrain normal in the anchor HEADING frame, ``[N, 3]``.

    Returns world-up ``(0, 0, 1)`` before the first conform solve (``slope_normal is None``) so the
    buffer width is stable and the flat-ground value is the identity one.
    """
    n_env = anchor_rot.shape[0]
    if slope_normal is None:
        out = torch.zeros(n_env, 3, device=anchor_rot.device, dtype=anchor_rot.dtype)
        out[:, 2] = 1.0
        return out
    heading_inv = calc_heading_quat_inv(anchor_rot, w_last=True)  # [N,4]
    return quat_rotate(heading_inv, slope_normal.to(anchor_rot.dtype), w_last=True)


def compute_hand_pos_local_obs(
    rigid_body_pos: Tensor,
    anchor_pos: Tensor,
    anchor_rot: Tensor,
    hand_body_ids: Tensor,
    scale: float = 1.0,
) -> Tensor:
    """ACHIEVED hand positions in the anchor heading frame, ``[N, H*3]`` (UniFP ``gripper_pos``).

    Anchor-RELATIVE then heading-rotated, so the channel is invariant to global translation and to
    heading-tracking error -- the same frame the force spring measures its lead in
    (``local_frame_lead``), which is what makes this a consistent auxiliary target alongside the
    measured wrench rather than a second, differently-framed quantity.

    NOTE this is the ACHIEVED hand pose (where the hand IS), not the goal (where it should be). The
    student already observes the goal through the trunk; what its history encoder cannot directly see
    is whether the arm actually got there under load. That gap is the estimate hand tracking rides on.
    """
    ids = hand_body_ids.long().to(rigid_body_pos.device)
    n, h = rigid_body_pos.shape[0], ids.shape[0]
    rel = rigid_body_pos[:, ids] - anchor_pos.unsqueeze(1)  # [N,H,3]
    heading_inv = calc_heading_quat_inv(anchor_rot, w_last=True)  # [N,4]
    he = heading_inv.unsqueeze(1).expand(-1, h, -1).reshape(-1, 4)
    local = quat_rotate(he, rel.reshape(-1, 3), w_last=True).reshape(n, h * 3)
    return local * scale


def compute_root_lin_vel_obs(root_vel: Tensor, anchor_rot: Tensor, scale: float = 1.0) -> Tensor:
    """ACHIEVED root linear velocity in the anchor heading frame, ``[N, 3]`` (UniFP ``base_velocity``).

    A rate has no origin to subtract, so this is a pure heading rotation. Velocity estimation is the
    classic RMA auxiliary target: it is unobservable from a single proprioceptive frame and is exactly
    what a temporal-convolution history encoder is good at recovering.
    """
    heading_inv = calc_heading_quat_inv(anchor_rot, w_last=True)  # [N,4]
    return quat_rotate(heading_inv, root_vel.to(anchor_rot.dtype), w_last=True) * scale
