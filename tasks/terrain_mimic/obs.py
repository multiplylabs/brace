# SPDX-License-Identifier: Apache-2.0
"""Privileged observation: the whole-body ``x_ref -> x_priv`` terrain-brace delta.

Supervised target for the actor's decoder head (see :mod:`tasks.common.two_head_extrinsics_track`):
given the flat reference ``x_ref`` it already sees (plus the encoded heightmap latent), the head
reconstructs the terrain brace the reward tracks -- the per-body displacement + reorientation the
whole-body IK produced to re-plant the flat clip on the slope. We expose the DELTA (not the absolute
pose) so the target isolates the brace: it is ~0 on flat ground (``x_priv == x_ref``) and grows with
slope steepness. Framed exactly like the relative-body reward (anchor-relative in the REFERENCE
heading frame) so the label matches what the reward tracks and is frame-invariant (independent of
the robot's absolute position / heading error / spawn+terrain alignment).

Mirrors ``tasks.force_track.obs.compute_priv_wb_delta_obs`` but retargets ALL non-anchor bodies
(terrain conforms the whole body, not just an arm chain).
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


def compute_priv_wb_delta_obs(
    x_priv_bodies: Optional[Tensor],
    x_priv_rot: Optional[Tensor],
    ref_body_pos: Tensor,
    ref_body_rot: Tensor,
    body_ids: Tensor,
    anchor_idx: int,
) -> Tensor:
    """PRIVILEGED obs: whole-body ``x_ref -> x_priv`` terrain-brace delta (position + orientation).

    Per selected (non-anchor) body, two 3-vectors flattened to ``[N, K*6]``:
      * position delta ``R_ref_yaw^-1 (x_priv - x_ref)`` in the reference anchor (yaw) frame -- the
        anchor TRANSLATION cancels in the delta, so only the reference heading rotation is applied;
      * orientation delta as the exp-map of ``q_priv (x) q_ref^-1`` (world relative rotation).

    ``x_priv_bodies`` / ``ref_body_pos`` are both world (same reward frame); ``x_priv_rot`` /
    ``ref_body_rot`` are world (w-last). The RAW delta is returned unscaled; the agent standardizes it
    per-element (running mean/std) before the reconstruction MSE, so no hand-tuned scales are needed.
    Returns zeros before the first IK solve (``x_priv is None``) so the buffer width (K*6) is stable.
    """
    ids = body_ids.long()
    k = ids.shape[0]
    n = ref_body_pos.shape[0]
    if x_priv_bodies is None or x_priv_rot is None:
        return torch.zeros(n, k * 6, device=ref_body_pos.device, dtype=ref_body_pos.dtype)
    ids = ids.to(x_priv_bodies.device)

    # Position brace delta in the REFERENCE anchor heading frame (anchor translation cancels).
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

    return torch.cat([dpos_local, dori], dim=-1).reshape(n, k * 6)


def compute_priv_root_height_obs(root_pos: Tensor, ground_height: Optional[Tensor]) -> Tensor:
    """PRIVILEGED obs: root height above the LOCAL terrain surface, ``[N, 1]``.

    An RMA extrinsic for the terrain teacher's encoder. A blind robot cannot measure it -- the
    deployable proprioception is root-height-free (SONIC-style) and the actor's target poses are
    height-free on slopes (a flat-recorded clip carries a stale flat-ground height), so absolute Z
    reaches the policy only through the encoded latent ``z_t``.

    The heightmap scan already carries this implicitly -- ``get_height_maps_jit`` returns
    ``root_z - terrain_z`` per sample point, so the scan's common offset IS the height above ground
    and its spatial variation is the slope shape. Passing it as its own channel gives the encoder
    the offset directly instead of making it average 256 bilinearly-interpolated samples to recover
    it. Terrain-RELATIVE (not absolute world Z) so it stays O(1) and scale-matched to the scan --
    extrinsics bypass the running obs-normalizer, so an unbounded input would destabilize ``z_t``.
    """
    if ground_height is None:
        ground_height = torch.zeros(root_pos.shape[0], 1, device=root_pos.device, dtype=root_pos.dtype)
    elif ground_height.dim() == 1:
        ground_height = ground_height.unsqueeze(-1)
    return root_pos[:, 2:3] - ground_height
