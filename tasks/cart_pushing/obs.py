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
"""Observation kernels for cart-pushing tasks."""

import torch
from protomotions.utils.rotations import (
    calc_heading,
    calc_heading_quat,
    calc_heading_quat_inv,
    quat_rotate,
    quat_rotate_inverse,
)
from torch import Tensor


def compute_cart_pushing_steering_obs(
    tar_dir_trolley: Tensor,
    tar_speed: Tensor,
    tar_face_dir_trolley: Tensor,
) -> Tensor:
    """Steering command in the trolley (object) frame.

    Args:
        tar_dir_trolley: Target push direction in trolley xy [N, 2].
        tar_speed: Target trolley speed along tar_dir_trolley [N].
        tar_face_dir_trolley: Target facing direction in trolley xy [N, 2].

    Returns:
        [N, 5] = [tar_dir_trolley (2), tar_speed (1), tar_face_dir_trolley (2)].
    """
    return torch.cat([tar_dir_trolley, tar_speed.unsqueeze(-1), tar_face_dir_trolley], dim=-1)


def compute_trolley_kinematic_obs(
    trolley_rot: Tensor,
    trolley_lin_vel: Tensor,
    trolley_ang_vel: Tensor,
) -> Tensor:
    """Trolley root linear and angular velocity in the object heading frame.

    Uses the same heading-local frame as the velocity tracking reward and steering
    command (yaw extracted from trolley root orientation).

    Returns:
        [N, 6] = [local_lin_vel (3), local_ang_vel (3)].
    """
    heading_rot = calc_heading_quat(trolley_rot, w_last=True)
    heading_rot = torch.nn.functional.normalize(heading_rot, dim=-1)
    local_lin_vel = quat_rotate_inverse(heading_rot, trolley_lin_vel, w_last=True)
    local_ang_vel = quat_rotate_inverse(heading_rot, trolley_ang_vel, w_last=True)
    return torch.cat([local_lin_vel, local_ang_vel], dim=-1)


def compute_robot_relative_trolley_obs(
    root_pos: Tensor,
    root_rot: Tensor,
    trolley_pos: Tensor,
    trolley_rot: Tensor,
    trolley_lin_vel: Tensor,
) -> Tensor:
    """Trolley root pose and velocity expressed in the robot heading frame.

    Gives the policy an explicit egocentric view of the cart instead of inferring
    it from contact dynamics alone.

    Returns:
        [N, 8]:
            - relative position trolley vs robot root (3)
            - relative yaw sin/cos, trolley heading minus robot heading (2)
            - trolley root linear velocity in robot heading frame (3)
    """
    heading_inv = calc_heading_quat_inv(root_rot, w_last=True)
    heading_inv = torch.nn.functional.normalize(heading_inv, dim=-1)

    rel_pos = quat_rotate(heading_inv, trolley_pos - root_pos, w_last=True)

    robot_heading = calc_heading(root_rot, w_last=True)
    trolley_heading = calc_heading(trolley_rot, w_last=True)
    rel_yaw = trolley_heading - robot_heading
    rel_yaw = torch.atan2(torch.sin(rel_yaw), torch.cos(rel_yaw))
    rel_yaw_obs = torch.stack([torch.sin(rel_yaw), torch.cos(rel_yaw)], dim=-1)

    trolley_lin_vel_robot = quat_rotate(heading_inv, trolley_lin_vel, w_last=True)

    return torch.cat([rel_pos, rel_yaw_obs, trolley_lin_vel_robot], dim=-1)


def gather_hand_body_pos(
    rigid_body_pos: Tensor,
    left_hand_body_idx: int,
    right_hand_body_idx: int,
) -> Tensor:
    """Stack left and right hand body positions as [N, 2, 3]."""
    return torch.stack(
        [
            rigid_body_pos[:, left_hand_body_idx],
            rigid_body_pos[:, right_hand_body_idx],
        ],
        dim=1,
    )


__all__ = [
    "compute_cart_pushing_steering_obs",
    "compute_robot_relative_trolley_obs",
    "compute_trolley_kinematic_obs",
    "gather_hand_body_pos",
]
