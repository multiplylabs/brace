# SPDX-License-Identifier: Apache-2.0
"""Terrain-conforming (gravity-aligned) BeyondMimic tracking rewards, out-of-tree.

Why
---
The stock BeyondMimic tracking rewards compare the robot to a **flat-ground**
reference:

* ``relative_body_pos`` / ``relative_body_ori`` express bodies in the anchor's
  **heading-only** frame (``calc_heading_quat_inv`` cancels yaw but keeps the
  slope-induced pitch/roll of the torso), and
* ``global_body_lin_vel`` / ``global_body_ang_vel`` diff **world-frame** velocities.

On a slope the torso pitches/rolls and body velocities pick up components the flat
clip never has, so the reward penalises exactly the terrain adaptation we want the
RMA teacher to learn -- the mimic analogue of why the steering AMP discriminator
needs terrain-conforming (gravity-aligned) features (see terrain_conforming_obs.py).

What this does
--------------
Gravity-align the tracking features: de-rotate current and reference body state by
the **full inverse anchor rotation** (yaw + pitch + roll) instead of the heading-only
yaw cancellation, so the reward measures gait similarity in each stream's own
gravity/heading-aligned root frame. On flat ground the anchor is upright => the full
inverse == the heading inverse => identical to the stock rewards. On a slope the
slope-induced tilt is removed from the comparison.

Split of labour (same as steering): these de-tilted terms track **gait/style**;
upright balance is enforced separately by ``global_anchor_ori`` (kept world-frame)
plus the fall-height termination.

Scope / honesty
---------------
This removes torso-tilt-induced discrepancies. It does **not** by itself remove the
pure climbing velocity of a perfectly-upright robot, nor the genuine slope-vs-flat
gait-shape difference (e.g. uphill knee flexion) -- those residuals are bounded by
the smooth-slope restriction and absorbed by the RMA terrain latent. Pair with a
smooth-slope terrain and the ``mlp_bm_l2c2_terrain_rma`` RMA encoder.

Interface note
--------------
Each kernel keeps the same return shape (``[num_envs]``) and the same
metadata-driven factory contract (``weight`` / ``use_region_weights`` are
``MdpComponent`` metadata, filtered out before the call), so region weighting and
reward combining behave identically to the stock BeyondMimic rewards.
"""

from typing import Optional

from protomotions.envs.context_views import EnvContext
from protomotions.envs.mdp_component import MdpComponent
from protomotions.envs.rewards.tracking import (
    compute_global_orientation_error_exp,
    compute_global_position_error_exp,
)
from protomotions.utils.rotations import quat_conjugate, quat_mul, quat_rotate
from torch import Tensor

_W_LAST = True  # the whole BeyondMimic pipeline uses xyzw quaternions


# ---------------------------------------------------------------------------
# Kernels (pure tensor functions). Differ from the stock kernels only by using
# the FULL inverse anchor rotation (quat_conjugate) instead of the heading-only
# calc_heading_quat_inv -- i.e. also removing slope-induced pitch/roll.
# ---------------------------------------------------------------------------


def compute_gravity_aligned_relative_body_pos_rew(
    current_rigid_body_pos: Tensor,
    ref_rigid_body_pos: Tensor,
    current_anchor_rot: Tensor,
    ref_rigid_body_rot: Tensor,
    current_anchor_pos: Tensor,
    anchor_idx: int,
    sigma: float = 0.3,
    body_indices: Optional[Tensor] = None,
) -> Tensor:
    """Gravity-aligned relative body position reward."""
    ref_anchor_pos = ref_rigid_body_pos[:, anchor_idx, :]
    ref_anchor_rot = ref_rigid_body_rot[:, anchor_idx, :]

    # FULL de-tilt (yaw + pitch + roll) about each stream's own anchor.
    cur_align_inv = quat_conjugate(current_anchor_rot, _W_LAST)
    ref_align_inv = quat_conjugate(ref_anchor_rot, _W_LAST)

    num_bodies = current_rigid_body_pos.shape[1]
    cur_rel = (current_rigid_body_pos - current_anchor_pos.unsqueeze(1)).reshape(-1, 3)
    ref_rel = (ref_rigid_body_pos - ref_anchor_pos.unsqueeze(1)).reshape(-1, 3)
    cur_q = cur_align_inv.unsqueeze(1).expand(-1, num_bodies, -1).reshape(-1, 4)
    ref_q = ref_align_inv.unsqueeze(1).expand(-1, num_bodies, -1).reshape(-1, 4)

    cur_local = quat_rotate(cur_q, cur_rel, _W_LAST).reshape(current_rigid_body_pos.shape)
    ref_local = quat_rotate(ref_q, ref_rel, _W_LAST).reshape(ref_rigid_body_pos.shape)
    return compute_global_position_error_exp(cur_local, ref_local, sigma, body_indices)


def compute_gravity_aligned_relative_body_ori_rew(
    current_rigid_body_rot: Tensor,
    ref_rigid_body_rot: Tensor,
    current_anchor_rot: Tensor,
    anchor_idx: int,
    sigma: float = 0.4,
    body_indices: Optional[Tensor] = None,
) -> Tensor:
    """Gravity-aligned relative body orientation reward."""
    ref_anchor_rot = ref_rigid_body_rot[:, anchor_idx, :]

    cur_align_inv = quat_conjugate(current_anchor_rot, _W_LAST)
    ref_align_inv = quat_conjugate(ref_anchor_rot, _W_LAST)

    num_bodies = current_rigid_body_rot.shape[1]
    cur_rel = quat_mul(cur_align_inv.unsqueeze(1).expand(-1, num_bodies, -1), current_rigid_body_rot, _W_LAST)
    ref_rel = quat_mul(ref_align_inv.unsqueeze(1).expand(-1, num_bodies, -1), ref_rigid_body_rot, _W_LAST)
    return compute_global_orientation_error_exp(cur_rel, ref_rel, sigma, body_indices)


def _gravity_align_vec(vec: Tensor, anchor_rot: Tensor) -> Tensor:
    """De-rotate a per-body world vector [B, N, 3] into the anchor frame."""
    num_bodies = vec.shape[1]
    q = quat_conjugate(anchor_rot, _W_LAST).unsqueeze(1).expand(-1, num_bodies, -1).reshape(-1, 4)
    return quat_rotate(q, vec.reshape(-1, 3), _W_LAST).reshape(vec.shape)


def compute_gravity_aligned_global_body_lin_vel_rew(
    current_rigid_body_vel: Tensor,
    ref_rigid_body_vel: Tensor,
    current_anchor_rot: Tensor,
    ref_rigid_body_rot: Tensor,
    anchor_idx: int,
    sigma: float = 1.0,
    body_indices: Optional[Tensor] = None,
) -> Tensor:
    """Gravity-aligned body linear velocity reward (velocities in the anchor frame)."""
    ref_anchor_rot = ref_rigid_body_rot[:, anchor_idx, :]
    cur_local = _gravity_align_vec(current_rigid_body_vel, current_anchor_rot)
    ref_local = _gravity_align_vec(ref_rigid_body_vel, ref_anchor_rot)
    return compute_global_position_error_exp(cur_local, ref_local, sigma, body_indices)


def compute_gravity_aligned_global_body_ang_vel_rew(
    current_rigid_body_ang_vel: Tensor,
    ref_rigid_body_ang_vel: Tensor,
    current_anchor_rot: Tensor,
    ref_rigid_body_rot: Tensor,
    anchor_idx: int,
    sigma: float = 3.14,
    body_indices: Optional[Tensor] = None,
) -> Tensor:
    """Gravity-aligned body angular velocity reward (ang-vel in the anchor frame)."""
    ref_anchor_rot = ref_rigid_body_rot[:, anchor_idx, :]
    cur_local = _gravity_align_vec(current_rigid_body_ang_vel, current_anchor_rot)
    ref_local = _gravity_align_vec(ref_rigid_body_ang_vel, ref_anchor_rot)
    return compute_global_position_error_exp(cur_local, ref_local, sigma, body_indices)


# ---------------------------------------------------------------------------
# Factories (mirror the stock BeyondMimic factories; add the anchor-rotation
# bindings the velocity kernels need to de-tilt).
# ---------------------------------------------------------------------------


def gravity_aligned_relative_body_pos_rew_factory(
    weight: float = 1.0, sigma: float = 0.3, use_region_weights: bool = True
) -> MdpComponent:
    return MdpComponent(
        compute_func=compute_gravity_aligned_relative_body_pos_rew,
        dynamic_vars={
            "current_rigid_body_pos": EnvContext.current.rigid_body_pos,
            "ref_rigid_body_pos": EnvContext.mimic.ref_state.rigid_body_pos,
            "current_anchor_rot": EnvContext.current.anchor_rot,
            "ref_rigid_body_rot": EnvContext.mimic.ref_state.rigid_body_rot,
            "current_anchor_pos": EnvContext.current.anchor_pos,
            "anchor_idx": EnvContext.mimic.anchor_idx,
        },
        static_params={"weight": weight, "sigma": sigma, "use_region_weights": use_region_weights},
    )


def gravity_aligned_relative_body_ori_rew_factory(
    weight: float = 1.0, sigma: float = 0.4, use_region_weights: bool = True
) -> MdpComponent:
    return MdpComponent(
        compute_func=compute_gravity_aligned_relative_body_ori_rew,
        dynamic_vars={
            "current_rigid_body_rot": EnvContext.current.rigid_body_rot,
            "ref_rigid_body_rot": EnvContext.mimic.ref_state.rigid_body_rot,
            "current_anchor_rot": EnvContext.current.anchor_rot,
            "anchor_idx": EnvContext.mimic.anchor_idx,
        },
        static_params={"weight": weight, "sigma": sigma, "use_region_weights": use_region_weights},
    )


def gravity_aligned_global_body_lin_vel_rew_factory(
    weight: float = 1.0, sigma: float = 1.0, use_region_weights: bool = True
) -> MdpComponent:
    return MdpComponent(
        compute_func=compute_gravity_aligned_global_body_lin_vel_rew,
        dynamic_vars={
            "current_rigid_body_vel": EnvContext.current.rigid_body_vel,
            "ref_rigid_body_vel": EnvContext.mimic.ref_state.rigid_body_vel,
            "current_anchor_rot": EnvContext.current.anchor_rot,
            "ref_rigid_body_rot": EnvContext.mimic.ref_state.rigid_body_rot,
            "anchor_idx": EnvContext.mimic.anchor_idx,
        },
        static_params={"weight": weight, "sigma": sigma, "use_region_weights": use_region_weights},
    )


def gravity_aligned_global_body_ang_vel_rew_factory(
    weight: float = 1.0, sigma: float = 3.14, use_region_weights: bool = True
) -> MdpComponent:
    return MdpComponent(
        compute_func=compute_gravity_aligned_global_body_ang_vel_rew,
        dynamic_vars={
            "current_rigid_body_ang_vel": EnvContext.current.rigid_body_ang_vel,
            "ref_rigid_body_ang_vel": EnvContext.mimic.ref_state.rigid_body_ang_vel,
            "current_anchor_rot": EnvContext.current.anchor_rot,
            "ref_rigid_body_rot": EnvContext.mimic.ref_state.rigid_body_rot,
            "anchor_idx": EnvContext.mimic.anchor_idx,
        },
        static_params={"weight": weight, "sigma": sigma, "use_region_weights": use_region_weights},
    )
