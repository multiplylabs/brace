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
"""CARTESIAN keypoint goal observation (SONIC ``vr_3point_local_target`` + ``_orn_target``).

The BeyondMimic goal in this repo is REDUCED-COORDS only: reference joint angles + reference
anchor rot/height over a future horizon (``build_reduced_coords_target_poses``). Nothing in the
actor's observation says where the hands are supposed to BE -- the policy has to run forward
kinematics through a 7-link arm chain, internally, to recover the target hand pose from joint
angles. SONIC does not ask for that: alongside its joint-space command it feeds
``vr_3point_local_target`` (keypoint POSITIONS in the reference anchor frame) and
``vr_3point_local_orn_target`` (their ROTATIONS), i.e. the Cartesian target directly
(``gear_sonic/envs/manager_env/mdp/observations.py``). This module ports that.

FRAME (SONIC-faithful, and deliberately feed-forward). Everything is expressed in the
REFERENCE anchor frame of the same horizon step:

    p_local[f] = R(ref_anchor_rot[f])^-1 (ref_kp_pos[f] - ref_anchor_pos[f])
    q_local[f] = conj(ref_anchor_rot[f]) . ref_kp_rot[f]        -> emitted as 6D tan-norm

so the block contains NO measured robot state. That matters here beyond fidelity to SONIC: the
limit cycle measured on the stock-gains twin was traced to a goal block that mixes in the robot's
own anchor rotation, closing an IMU -> obs -> action -> IMU loop. A purely reference-side block
cannot close that loop, and the anchor error the policy needs to combine with it is already
carried by the reduced-coords goal. Rotations are emitted as 6D tan-norm (not raw quaternions) to
match the rest of the goal and avoid the double-cover discontinuity.

PRIVILEGED / DISPLACED POSE (``priv_body_pos`` / ``priv_body_rot``, both optional). Force-track
recipes track ``x_priv``, not ``x_ref``, so this block must be displaced the same way the
reduced-coords goal is. The privileged pose is a CURRENT-step quantity, so -- exactly as
``build_x_priv_reduced_coords_target_poses`` does with ``dof_priv_delta`` -- the current-step
delta is computed in the ANCHOR-LOCAL frame and broadcast over the horizon (the brace is
quasi-static over the ~0.4 s lookahead):

    dp_local = local(x_priv) - local(x_ref_now)                (added to every step's position)
    dq_local = conj(q_local(x_ref_now)) . q_local(x_priv)      (right-multiplied into every rot)

where ``x_ref_now`` is the CURRENT-step reference (``mimic.ref_state``), NOT ``future_pos[:, 0]``:
the mimic control builds its window at ``t + step_indices*dt`` with ``step_indices`` starting at 1
(mimic_control.py), so horizon slot 0 is already one step ahead, and differencing against it would
fold a step of reference motion into the delta -- for a fast hand, the same order as the force lead
itself -- and then broadcast that error over the whole horizon.

Working in the anchor-local frame makes the spawn/terrain world offset cancel, so no frame
alignment is needed between the raw-frame ``x_priv`` and the offset-corrected reference. With the
privileged tensors absent this reduces exactly to the ``x_ref`` block, and at zero force
``x_priv == x_ref`` makes the deltas identity anyway.

Output width: ``len(future_steps) * len(body_indices) * (3 + 6 if include_ori else 3)``.
"""

from __future__ import annotations

from typing import List, Optional, Sequence, Union

import torch
from protomotions.envs.component_factories import EnvContext, MdpComponent
from protomotions.utils.rotations import quat_conjugate, quat_mul, quat_rotate, quat_to_tan_norm
from torch import Tensor


def _to_local(
    body_pos: Tensor,
    body_rot: Tensor,
    anchor_pos: Tensor,
    anchor_rot: Tensor,
) -> tuple[Tensor, Tensor]:
    """Express body poses in their anchor's frame.

    Args:
        body_pos: Body positions [N, K, 3] (world).
        body_rot: Body rotations [N, K, 4] xyzw (world).
        anchor_pos: Anchor position [N, 3] (world).
        anchor_rot: Anchor rotation [N, 4] xyzw (world).

    Returns:
        Tuple of (local positions [N, K, 3], local rotations [N, K, 4] xyzw).
    """
    k = body_pos.shape[1]
    anchor_inv = quat_conjugate(anchor_rot, True).unsqueeze(1).expand(-1, k, -1).reshape(-1, 4)
    rel = (body_pos - anchor_pos.unsqueeze(1)).reshape(-1, 3)
    local_pos = quat_rotate(anchor_inv, rel, True).reshape(body_pos.shape)
    local_rot = quat_mul(anchor_inv, body_rot.reshape(-1, 4), True).reshape(body_rot.shape)
    return local_pos, local_rot


def compute_local_keypoint_target_poses(
    future_pos: Tensor,
    future_rot: Tensor,
    future_anchor_pos: Tensor,
    future_anchor_rot: Tensor,
    body_indices: Tensor,
    future_steps: Optional[Union[int, Sequence[int]]] = None,
    include_ori: bool = True,
    priv_body_pos: Optional[Tensor] = None,
    priv_body_rot: Optional[Tensor] = None,
    priv_anchor_idx: Optional[int] = None,
    ref_body_pos: Optional[Tensor] = None,
    ref_body_rot: Optional[Tensor] = None,
) -> Tensor:
    """Reference keypoint poses in the reference-anchor frame, over a future horizon.

    Args:
        future_pos: Reference body positions [N, F, Nb, 3] (world).
        future_rot: Reference body rotations [N, F, Nb, 4] xyzw (world).
        future_anchor_pos: Reference anchor positions [N, F, 3] (world).
        future_anchor_rot: Reference anchor rotations [N, F, 4] xyzw (world).
        body_indices: Keypoint body indices [K].
        future_steps: Horizon steps to emit -- int N for the first N, a list for specific
            indices, None for all. Matches ``build_reduced_coords_target_poses``' semantics.
        include_ori: Emit the 6D tan-norm rotation alongside the position.
        priv_body_pos: Optional current-step privileged/displaced body positions [N, Nb, 3]
            (e.g. the force brace's ``x_priv``). None -> pure reference.
        priv_body_rot: Optional current-step privileged body rotations [N, Nb, 4] xyzw.
        priv_anchor_idx: Anchor body index into ``priv_body_*`` / ``ref_body_*``. Required when
            either privileged tensor is given (that is where the displaced anchor lives).
        ref_body_pos: CURRENT-step reference body positions [N, Nb, 3] -- the baseline the
            privileged delta is measured against. Required alongside ``priv_body_pos``.
        ref_body_rot: CURRENT-step reference body rotations [N, Nb, 4] xyzw.

    Returns:
        Flattened goal block [N, len(future_steps) * K * (9 if include_ori else 3)].
    """
    if future_steps is not None:
        idx = list(range(future_steps)) if isinstance(future_steps, int) else list(future_steps)
        sel = torch.as_tensor(idx, device=future_pos.device, dtype=torch.long)
        future_pos = future_pos.index_select(1, sel)
        future_rot = future_rot.index_select(1, sel)
        future_anchor_pos = future_anchor_pos.index_select(1, sel)
        future_anchor_rot = future_anchor_rot.index_select(1, sel)

    n, f = future_pos.shape[0], future_pos.shape[1]
    ids = body_indices.to(future_pos.device).long()
    k = ids.shape[0]

    # Reference keypoints in the reference anchor frame, per horizon step (flatten N*F -> batch).
    kp_pos = future_pos[:, :, ids].reshape(n * f, k, 3)
    kp_rot = future_rot[:, :, ids].reshape(n * f, k, 4)
    local_pos, local_rot = _to_local(
        kp_pos, kp_rot, future_anchor_pos.reshape(n * f, 3), future_anchor_rot.reshape(n * f, 4)
    )
    local_pos = local_pos.reshape(n, f, k, 3)
    local_rot = local_rot.reshape(n, f, k, 4)

    # Current-step privileged displacement, computed in the anchor-local frame (so the world
    # spawn/terrain offset cancels) and broadcast over the horizon -- the same quasi-static
    # treatment build_x_priv_reduced_coords_target_poses gives dof_priv_delta.
    #
    # The baseline is the CURRENT-step reference (``ref_body_*``), NOT ``future_pos[:, 0]``: the
    # mimic control builds its window at t + step_indices*dt with step_indices starting at 1, so
    # slot 0 is already one step AHEAD. Differencing against it would fold a step of reference
    # motion into the delta and broadcast that over the whole horizon -- for a fast hand that is
    # the same order as the force lead itself. ``ref_body_*`` is the same tensor the retargeted
    # rewards pair ``x_priv_bodies`` against, so the delta means exactly what it does there.
    if priv_body_pos is not None and priv_anchor_idx is not None and ref_body_pos is not None:
        priv_rot_src = priv_body_rot if priv_body_rot is not None else ref_body_rot
        priv_pos_local, priv_rot_local = _to_local(
            priv_body_pos[:, ids],
            priv_rot_src[:, ids],
            priv_body_pos[:, priv_anchor_idx],
            priv_rot_src[:, priv_anchor_idx],
        )
        ref_pos_local0, ref_rot_local0 = _to_local(
            ref_body_pos[:, ids],
            ref_body_rot[:, ids],
            ref_body_pos[:, priv_anchor_idx],
            ref_body_rot[:, priv_anchor_idx],
        )
        local_pos = local_pos + (priv_pos_local - ref_pos_local0).unsqueeze(1)
        if priv_body_rot is not None:
            # dq = conj(ref_local) . priv_local, right-multiplied into every step's rotation.
            dq = quat_mul(
                quat_conjugate(ref_rot_local0.reshape(-1, 4), True), priv_rot_local.reshape(-1, 4), True
            ).reshape(n, 1, k, 4)
            local_rot = quat_mul(local_rot.reshape(-1, 4), dq.expand(n, f, k, 4).reshape(-1, 4), True).reshape(
                n, f, k, 4
            )

    if not include_ori:
        return local_pos.reshape(n, -1)
    tan_norm = quat_to_tan_norm(local_rot.reshape(-1, 4), True).reshape(n, f, k, 6)
    return torch.cat([local_pos, tan_norm], dim=-1).reshape(n, -1)


def local_keypoint_target_poses_factory(
    body_indices: Tensor,
    future_steps: Optional[Union[int, List[int]]] = None,
    include_ori: bool = True,
) -> MdpComponent:
    """Factory for the reference-frame Cartesian keypoint goal (SONIC VR-point parity).

    Add alongside the reduced-coords goal, not as a replacement: the two are complementary
    (joint-space command vs. Cartesian endpoint target). Feed the wrist/hand (and optionally
    head/torso) bodies. For an ``x_priv``-tracking recipe, re-register the returned component
    with ``priv_body_pos``/``priv_body_rot``/``priv_anchor_idx`` bound so the Cartesian block
    is displaced consistently with the rest of the goal; ``ref_body_pos``/``ref_body_rot`` (the
    current-step reference, the delta's baseline) are bound here so that only takes two extra
    dynamic vars at the call site.

    Args:
        body_indices: Keypoint body indices [K].
        future_steps: Horizon steps to emit (see the kernel). None -> all available.
        include_ori: Emit the 6D tan-norm rotation alongside the position.

    Returns:
        MdpComponent configured for the local Cartesian keypoint goal.
    """
    return MdpComponent(
        compute_func=compute_local_keypoint_target_poses,
        dynamic_vars={
            "future_pos": EnvContext.mimic.future_pos,
            "future_rot": EnvContext.mimic.future_rot,
            "future_anchor_pos": EnvContext.mimic.future_anchor_pos,
            "future_anchor_rot": EnvContext.mimic.future_anchor_rot,
            "ref_body_pos": EnvContext.mimic.ref_state.rigid_body_pos,
            "ref_body_rot": EnvContext.mimic.ref_state.rigid_body_rot,
        },
        static_params={
            "body_indices": body_indices,
            "future_steps": future_steps,
            "include_ori": include_ori,
        },
    )


__all__ = [
    "compute_local_keypoint_target_poses",
    "local_keypoint_target_poses_factory",
]
