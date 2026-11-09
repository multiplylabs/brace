# SPDX-License-Identifier: Apache-2.0
"""Observation compute functions for the dual-force student's task block ("block C").

Two of these are DEPLOYABLE and reach the student (8 dims total); the other two are TRAINING-ONLY
buffer channels that never enter ``proprio_keys``/``goal_keys`` and are therefore dropped by the
ONNX exporter automatically. See ``tasks.force_dual.context`` for what each field means.

All of them are pure tensor functions over context fields, matching the ``MdpComponent`` contract.
"""

from torch import Tensor


def compute_task_mode_obs(mode_onehot: Tensor) -> Tensor:
    """One-hot task mode [N,2] -> [N,2] (identity).

    Deliberately one-hot rather than a single bit: it costs one dimension and leaves room for a
    third state later (a neutral/free mimic mode, or a blended regime), without changing the
    observation width that a deployed ONNX contract is pinned to.
    """
    return mode_onehot


def compute_force_cmd_obs(force_cmd_eff: Tensor, scale: float = 0.02) -> Tensor:
    """Effective per-hand force command [N,H,3] -> [N,H*3], scaled to O(1).

    The same ``0.02`` convention every other force channel in this repo uses (25 N -> 0.5), so a
    newton means the same number everywhere. The exertion envelope only spans ~+/-0.18 of the range;
    that is honest rather than wasteful -- a 9 N exerted force and a 9 N resisted force must look
    numerically identical, with only ``task_mode`` carrying the intent.
    """
    return force_cmd_eff.reshape(force_cmd_eff.shape[0], -1) * scale


def compute_wrench_priv_obs(wrench_priv: Tensor, scale: float = 0.02) -> Tensor:
    """TRAINING ONLY. Privileged load on the hands [N,H,3] -> [N,H*3], scaled.

    Regression target for the student's auxiliary force head. Privileged (it is the simulator's
    exact wrench), so it must never appear in the model's proprio/goal keys.
    """
    return wrench_priv.reshape(wrench_priv.shape[0], -1) * scale


def compute_force_row_obs(force_row: Tensor) -> Tensor:
    """TRAINING ONLY. Action -> along-axis force sensitivity [N,H,Ndof] -> [N,H*Ndof].

    Carried through the experience buffer so the optimization step can form the force-space BC
    residual ``g_h . (a_student - a_teacher)`` on the exertion shard. Unscaled: it is a physical
    gradient in N per unit action, and the loss normalizes by ``F_max``.
    """
    return force_row.reshape(force_row.shape[0], -1)


def compute_hand_pos_local_obs(hand_pos_local: Tensor, scale: float = 1.0) -> Tensor:
    """TRAINING ONLY. Achieved hand position, heading frame [N,H,3] -> [N,H*3].

    Regression target for the student's multi-target auxiliary head (UniFP's ``gripper_pos``
    concurrent-estimator label). Anchor-relative and in the anchor-yaw frame, so it is invariant to
    global translation/heading. Positions are already O(0.1-0.6 m); ``scale`` keeps the target O(1)
    and comparable to the other auxiliary channels. Privileged -- never in the model's obs keys.
    """
    return hand_pos_local.reshape(hand_pos_local.shape[0], -1) * scale


def compute_root_lin_vel_obs(root_lin_vel: Tensor, scale: float = 1.0) -> Tensor:
    """TRAINING ONLY. Achieved root linear velocity, heading frame [N,3] -> [N,3].

    Regression target for the auxiliary head (UniFP's ``base_velocity`` label). Already O(1 m/s);
    ``scale`` is the tuning knob. Privileged -- never in the model's obs keys.
    """
    return root_lin_vel * scale
