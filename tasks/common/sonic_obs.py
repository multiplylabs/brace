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
"""Observation components feeding the in-loop GEAR-SONIC teacher.

These build the raw quantities the SONIC ONNX teacher consumes -- current joint
pos/vel (controlled subset), base-frame angular velocity, projected-gravity unit
vector, and the future motion windows (joint pos/vel + 6D anchor rotation) -- from
ProtoMotions ``EnvContext`` bindings, in **ProtoMotions controlled-DoF order**.
:class:`tasks.common.sonic_teacher.SonicTeacher` permutes them to SONIC order.

Compute functions are module-level (not lambdas / experiment-local closures) so
the ``MdpComponent`` configs pickle cleanly for job runtime resume.

.. warning::
    Quaternion convention is assumed ``w_last`` (xyzw), matching the ``w_last=True``
    used by the reduced-coords factories. The projected-gravity and 6D anchor math
    below is transcribed from the SONIC deploy reference -- VALIDATE ON CLUSTER
    against a known SONIC rollout before trusting the distilled teacher labels.
"""

from __future__ import annotations

from typing import List

import torch
from protomotions.envs.component_factories import EnvContext, MdpComponent
from torch import Tensor


# ---------------------------------------------------------------------------
# Minimal quaternion helpers (w_last = xyzw). Kept local to avoid convention
# drift with whatever the host rotation utils assume.
# ---------------------------------------------------------------------------
def _quat_rotate_inverse(q: Tensor, v: Tensor) -> Tensor:
    """Rotate ``v`` by the inverse of quaternion ``q`` (xyzw)."""
    qvec = q[..., :3]
    qw = q[..., 3:4]
    t = 2.0 * torch.cross(qvec, v, dim=-1)
    return v - qw * t + torch.cross(qvec, t, dim=-1)


def _quat_conjugate(q: Tensor) -> Tensor:
    return torch.cat([-q[..., :3], q[..., 3:4]], dim=-1)


def _quat_mul(a: Tensor, b: Tensor) -> Tensor:
    ax, ay, az, aw = a[..., 0], a[..., 1], a[..., 2], a[..., 3]
    bx, by, bz, bw = b[..., 0], b[..., 1], b[..., 2], b[..., 3]
    x = aw * bx + ax * bw + ay * bz - az * by
    y = aw * by - ax * bz + ay * bw + az * bx
    z = aw * bz + ax * by - ay * bx + az * bw
    w = aw * bw - ax * bx - ay * by - az * bz
    return torch.stack([x, y, z, w], dim=-1)


def _quat_to_6d(q: Tensor) -> Tensor:
    """First two columns of the rotation matrix of ``q`` (xyzw), flattened to 6D."""
    x, y, z, w = q[..., 0], q[..., 1], q[..., 2], q[..., 3]
    r00 = 1 - 2 * (y * y + z * z)
    r10 = 2 * (x * y + z * w)
    r20 = 2 * (x * z - y * w)
    r01 = 2 * (x * y - z * w)
    r11 = 1 - 2 * (x * x + z * z)
    r21 = 2 * (y * z + x * w)
    return torch.stack([r00, r01, r10, r11, r20, r21], dim=-1)


# ---------------------------------------------------------------------------
# Compute functions (bound by MdpComponent dynamic_vars/static_params).
# ---------------------------------------------------------------------------
def compute_sonic_dof_subset(dof_pos: Tensor, controlled_indices: List[int]) -> Tensor:
    """Select controlled DoFs from a ``(n, num_dofs)`` joint tensor."""
    idx = torch.as_tensor(controlled_indices, dtype=torch.long, device=dof_pos.device)
    return dof_pos.index_select(-1, idx)


def compute_sonic_base_ang_vel(root_local_ang_vel: Tensor) -> Tensor:
    """Base-frame angular velocity (already local); passthrough."""
    return root_local_ang_vel


def compute_sonic_gravity(anchor_rot: Tensor) -> Tensor:
    """Projected gravity unit vector in the base frame: R(anchor)^-1 @ [0,0,-1]."""
    down = torch.zeros_like(anchor_rot[..., :3])
    down[..., 2] = -1.0
    return _quat_rotate_inverse(anchor_rot, down)


def compute_sonic_motion_dof_subset(future_dof_pos: Tensor, controlled_indices: List[int]) -> Tensor:
    """Controlled-DoF subset of the future motion window, flattened to ``(n, F*29)``.

    ProtoMotions observation buffers are per-env 2D vectors, so the ``(n, F, 29)``
    window is flattened here; :class:`SonicTeacher` reshapes it back.
    """
    idx = torch.as_tensor(controlled_indices, dtype=torch.long, device=future_dof_pos.device)
    sub = future_dof_pos.index_select(-1, idx)  # (n, F, 29)
    return sub.reshape(sub.shape[0], -1)  # (n, F*29)


def compute_sonic_motion_anchor_ori(future_anchor_rot: Tensor, current_anchor_rot: Tensor) -> Tensor:
    """6D relative rotation of each future anchor frame w.r.t. the current base.

    Args:
        future_anchor_rot: ``(n, F, 4)`` future reference anchor quaternions (xyzw).
        current_anchor_rot: ``(n, 4)`` current base anchor quaternion (xyzw).

    Returns:
        ``(n, F*6)`` flattened 6D rotations (reshaped back by SonicTeacher).
    """
    cur = current_anchor_rot.unsqueeze(1).expand_as(future_anchor_rot)
    rel = _quat_mul(_quat_conjugate(cur), future_anchor_rot)
    six = _quat_to_6d(rel)  # (n, F, 6)
    return six.reshape(six.shape[0], -1)  # (n, F*6) flat for the obs buffer


# ---------------------------------------------------------------------------
# Factories.
# ---------------------------------------------------------------------------
def sonic_cur_dof_pos_factory(controlled_indices: List[int], use_noisy: bool = True) -> MdpComponent:
    state = EnvContext.noisy if use_noisy else EnvContext.current
    return MdpComponent(
        compute_func=compute_sonic_dof_subset,
        dynamic_vars={"dof_pos": state.dof_pos},
        static_params={"controlled_indices": list(controlled_indices)},
    )


def sonic_cur_dof_vel_factory(controlled_indices: List[int], use_noisy: bool = True) -> MdpComponent:
    state = EnvContext.noisy if use_noisy else EnvContext.current
    return MdpComponent(
        compute_func=compute_sonic_dof_subset,
        dynamic_vars={"dof_pos": state.dof_vel},
        static_params={"controlled_indices": list(controlled_indices)},
    )


def sonic_base_ang_vel_factory(use_noisy: bool = True) -> MdpComponent:
    state = EnvContext.noisy if use_noisy else EnvContext.current
    return MdpComponent(
        compute_func=compute_sonic_base_ang_vel,
        dynamic_vars={"root_local_ang_vel": state.root_local_ang_vel},
        static_params={},
    )


def sonic_gravity_factory(use_noisy: bool = True) -> MdpComponent:
    state = EnvContext.noisy if use_noisy else EnvContext.current
    return MdpComponent(
        compute_func=compute_sonic_gravity,
        dynamic_vars={"anchor_rot": state.anchor_rot},
        static_params={},
    )


def sonic_motion_dof_pos_factory(controlled_indices: List[int]) -> MdpComponent:
    return MdpComponent(
        compute_func=compute_sonic_motion_dof_subset,
        dynamic_vars={"future_dof_pos": EnvContext.mimic.future_dof_pos},
        static_params={"controlled_indices": list(controlled_indices)},
    )


def sonic_motion_dof_vel_factory(controlled_indices: List[int]) -> MdpComponent:
    return MdpComponent(
        compute_func=compute_sonic_motion_dof_subset,
        dynamic_vars={"future_dof_pos": EnvContext.mimic.future_dof_vel},
        static_params={"controlled_indices": list(controlled_indices)},
    )


def sonic_motion_anchor_ori_factory(use_noisy: bool = True) -> MdpComponent:
    state = EnvContext.noisy if use_noisy else EnvContext.current
    return MdpComponent(
        compute_func=compute_sonic_motion_anchor_ori,
        dynamic_vars={
            "future_anchor_rot": EnvContext.mimic.future_anchor_rot,
            "current_anchor_rot": state.anchor_rot,
        },
        static_params={},
    )
