# SPDX-License-Identifier: Apache-2.0
"""Reward kernels for the terrain-conforming teacher: track ``x_priv`` instead of ``x_ref``.

Each kernel is a thin wrapper over the stock BeyondMimic tracking reward that swaps the flat
reference for the privileged terrain-conformed target ``x_priv`` (positions / orientations /
velocities published on the ``terrain_track`` context by
:class:`tasks.terrain_track.control.TerrainTrackControl`). Because ``x_priv`` is a RIGID transform
(slope tilt + terrain-height shift) of the reference, tracking it makes the policy conform the whole
body to the slope while the joint-space objectives (unchanged by the rigid transform) keep the gait.

At the very first frame after a reset the control has not run yet, so ``x_priv`` is ``None``; the
kernels fall back to the flat reference (identical to ordinary mimic) for that single frame. On flat
ground ``x_priv == x_ref`` (the tilt is identity), so these reduce to the stock rewards there.
"""

from typing import Optional

from protomotions.envs.rewards import (
    compute_global_anchor_ori_rew,
    compute_global_anchor_pos_rew,
    compute_global_body_ang_vel_rew,
    compute_global_body_lin_vel_rew,
    compute_relative_body_ori_rew,
    compute_relative_body_pos_rew,
)
from torch import Tensor


def compute_relative_body_pos_terrain_rew(
    current_rigid_body_pos: Tensor,
    ref_rigid_body_pos: Tensor,
    current_anchor_rot: Tensor,
    ref_rigid_body_rot: Tensor,
    current_anchor_pos: Tensor,
    anchor_idx: int,
    x_priv_bodies: Optional[Tensor] = None,
    x_priv_rot: Optional[Tensor] = None,
    sigma: float = 0.3,
    body_indices: Optional[Tensor] = None,
) -> Tensor:
    """Relative-body-position reward against the terrain-conformed ``x_priv`` (all bodies)."""
    ref_pos = ref_rigid_body_pos if x_priv_bodies is None else x_priv_bodies
    ref_rot = ref_rigid_body_rot if x_priv_rot is None else x_priv_rot
    return compute_relative_body_pos_rew(
        current_rigid_body_pos,
        ref_pos,
        current_anchor_rot,
        ref_rot,
        current_anchor_pos,
        anchor_idx,
        sigma=sigma,
        body_indices=body_indices,
    )


def compute_relative_body_ori_terrain_rew(
    current_rigid_body_rot: Tensor,
    ref_rigid_body_rot: Tensor,
    current_anchor_rot: Tensor,
    anchor_idx: int,
    x_priv_rot: Optional[Tensor] = None,
    sigma: float = 0.4,
    body_indices: Optional[Tensor] = None,
) -> Tensor:
    """Relative-body-orientation reward against the terrain-conformed ``x_priv`` orientations."""
    ref_rot = ref_rigid_body_rot if x_priv_rot is None else x_priv_rot
    return compute_relative_body_ori_rew(
        current_rigid_body_rot,
        ref_rot,
        current_anchor_rot,
        anchor_idx,
        sigma=sigma,
        body_indices=body_indices,
    )


def compute_global_anchor_pos_terrain_rew(
    current_anchor_pos: Tensor,
    ref_rigid_body_pos: Tensor,
    anchor_idx: int,
    x_priv_bodies: Optional[Tensor] = None,
    sigma: float = 0.3,
) -> Tensor:
    """World-frame anchor-position reward against the terrain-conformed ``x_priv`` anchor."""
    ref_pos = ref_rigid_body_pos if x_priv_bodies is None else x_priv_bodies
    return compute_global_anchor_pos_rew(current_anchor_pos, ref_pos, anchor_idx, sigma=sigma)


def compute_global_anchor_ori_terrain_rew(
    current_anchor_rot: Tensor,
    ref_rigid_body_rot: Tensor,
    anchor_idx: int,
    x_priv_rot: Optional[Tensor] = None,
    sigma: float = 0.4,
) -> Tensor:
    """World-frame anchor-orientation reward against the terrain-conformed ``x_priv`` anchor.

    This is the term that makes the torso TILT onto the slope (its target is the slope-normal-aligned
    anchor orientation), replacing the flat upright balance target. Set ``conform_orientation=False``
    on the control to keep an upright target instead.
    """
    ref_rot = ref_rigid_body_rot if x_priv_rot is None else x_priv_rot
    return compute_global_anchor_ori_rew(current_anchor_rot, ref_rot, anchor_idx, sigma=sigma)


def compute_global_body_lin_vel_terrain_rew(
    current_rigid_body_vel: Tensor,
    ref_rigid_body_vel: Tensor,
    x_priv_vel: Optional[Tensor] = None,
    sigma: float = 1.0,
) -> Tensor:
    """Body linear-velocity reward against the terrain-conformed (tilted) ``x_priv`` velocities."""
    ref = ref_rigid_body_vel if x_priv_vel is None else x_priv_vel
    return compute_global_body_lin_vel_rew(current_rigid_body_vel, ref, sigma=sigma)


def compute_global_body_ang_vel_terrain_rew(
    current_rigid_body_ang_vel: Tensor,
    ref_rigid_body_ang_vel: Tensor,
    x_priv_ang_vel: Optional[Tensor] = None,
    sigma: float = 3.14,
) -> Tensor:
    """Body angular-velocity reward against the terrain-conformed ``x_priv`` angular velocities."""
    ref = ref_rigid_body_ang_vel if x_priv_ang_vel is None else x_priv_ang_vel
    return compute_global_body_ang_vel_rew(current_rigid_body_ang_vel, ref, sigma=sigma)


__all__ = [
    "compute_global_anchor_ori_terrain_rew",
    "compute_global_anchor_pos_terrain_rew",
    "compute_global_body_ang_vel_terrain_rew",
    "compute_global_body_lin_vel_terrain_rew",
    "compute_relative_body_ori_terrain_rew",
    "compute_relative_body_pos_terrain_rew",
]
