# SPDX-License-Identifier: Apache-2.0
"""Adaptive / feet-based termination kernels, out-of-tree.

ProtoMotions' stock tracking terminations are fixed-threshold and anchor(root)-only
(``anchor_height_error_term_factory``, ``anchor_pos_error_term_factory``, ...). This module
adds two SONIC-style terminations the stock set lacks:

- :func:`adaptive_anchor_height_error_term_factory` (HEFT/SONIC crouch-aware height) -- the
  root-height-error termination, but with the tolerance RELAXED when the reference is crouched
  (low root Z). A fixed tight cutoff spuriously kills valid deep squats/crouches (the exact
  failure mode for the locomotion + lower-body dataset); relaxing it in the crouch region mirrors
  SONIC's ``threshold`` vs ``down_threshold`` gated by ``root_height_threshold``.
- :func:`foot_pos_error_term_factory` (SONIC ``foot_pos_xyz``) -- terminate if any FOOT diverges
  too far from the reference foot placement, in the yaw-canonical anchor-local frame (so it is
  heading-invariant, matching BeyondMimic's ``relative_body_pos`` term). Stock ProtoMotions only
  checks the anchor/root; this enforces foot placement for lunges/squats.

Both ship out-of-tree (on PYTHONPATH in the job runtime bundle) so they run against the baked image
with no rebuild -- same pattern as ``gait_rewards.py`` / ``smoothness_rewards.py``. They are
termination MdpComponents (boolean per-env output), added to ``env_cfg.termination_components``.
Terminations are training-only here (the deploy recipe disables all terminations at inference), so
these change learned robustness, not the deployment contract.
"""

from typing import Any, Dict

import torch
from protomotions.envs.context_views import EnvContext
from protomotions.envs.mdp_component import MdpComponent
from protomotions.utils.rotations import calc_heading_quat_inv, quat_rotate
from torch import Tensor


def compute_adaptive_anchor_height_error_term(
    current_anchor_pos: Tensor,
    ref_rigid_body_pos: Tensor,
    anchor_idx: int,
    threshold: float = 0.25,
    crouch_threshold: float = 0.5,
    crouch_relax: float = 0.25,
) -> Tensor:
    """Crouch-aware anchor (root) height-error termination.

    Terminates when ``|root_z - ref_root_z|`` exceeds an EFFECTIVE threshold that is relaxed
    when the reference root is low (crouched): ``threshold + crouch_relax`` while
    ``ref_root_z < crouch_threshold``, else ``threshold``. Mirrors the stock
    ``compute_anchor_height_error_term`` but avoids killing valid deep squats/crouches, where a
    fixed tight tolerance is too strict.

    Args:
        current_anchor_pos: Current anchor position [N, 3].
        ref_rigid_body_pos: Reference body positions [N, num_bodies, 3].
        anchor_idx: Index of the anchor (root) body.
        threshold: Height-error tolerance (m) in the normal (upright) regime.
        crouch_threshold: Reference root height (m) below which the crouch relaxation applies.
        crouch_relax: Extra tolerance (m) added while crouched.

    Returns:
        Boolean termination mask [N].
    """
    ref_anchor_z = ref_rigid_body_pos[:, anchor_idx, 2]
    height_error = (current_anchor_pos[:, 2] - ref_anchor_z).abs()
    effective = torch.where(
        ref_anchor_z < crouch_threshold,
        torch.full_like(ref_anchor_z, threshold + crouch_relax),
        torch.full_like(ref_anchor_z, threshold),
    )
    return height_error > effective


def adaptive_anchor_height_error_term_factory(
    threshold: float = 0.25,
    crouch_threshold: float = 0.5,
    crouch_relax: float = 0.25,
) -> MdpComponent:
    """Factory for the crouch-aware anchor height-error termination (T1).

    Drop-in replacement for ``anchor_height_error_term_factory`` (same ``fall`` role) that
    relaxes the tolerance in the crouch region so squats/crouches are not terminated early.
    """
    return MdpComponent(
        compute_func=compute_adaptive_anchor_height_error_term,
        dynamic_vars={
            "current_anchor_pos": EnvContext.current.anchor_pos,
            "ref_rigid_body_pos": EnvContext.mimic.ref_state.rigid_body_pos,
            "anchor_idx": EnvContext.mimic.anchor_idx,
        },
        static_params={
            "threshold": threshold,
            "crouch_threshold": crouch_threshold,
            "crouch_relax": crouch_relax,
        },
    )


def compute_foot_pos_error_term(
    current_rigid_body_pos: Tensor,
    ref_rigid_body_pos: Tensor,
    current_anchor_pos: Tensor,
    current_anchor_rot: Tensor,
    ref_rigid_body_rot: Tensor,
    anchor_idx: int,
    foot_indices: Tensor,
    threshold: float = 0.35,
) -> Tensor:
    """Foot-placement-error termination (SONIC ``foot_pos_xyz``), yaw-canonical local frame.

    Restricts BeyondMimic's ``compute_relative_body_pos_error_term`` to the FOOT bodies: positions
    are taken relative to the anchor and rotated into the yaw-aligned local frame (heading-
    invariant), then the episode terminates if ANY foot's position error exceeds ``threshold``.
    Use a GENEROUS threshold so only gross foot-placement divergence resets (a tight value would
    fight the swing-suppression protection the gait rewards preserve).

    Args:
        current_rigid_body_pos: Live body positions [N, num_bodies, 3] (world).
        ref_rigid_body_pos: Reference body positions [N, num_bodies, 3] (world).
        current_anchor_pos: Current anchor position [N, 3].
        current_anchor_rot: Current anchor rotation [N, 4] (w-last).
        ref_rigid_body_rot: Reference body rotations [N, num_bodies, 4] (w-last).
        anchor_idx: Index of the anchor (root) body.
        foot_indices: Foot body indices [F] (e.g. the ankle_roll links).
        threshold: Max allowed per-foot position error (m) before termination.

    Returns:
        Boolean termination mask [N].
    """
    idx = foot_indices.to(current_rigid_body_pos.device).long()
    nf = int(idx.numel())

    ref_anchor_pos = ref_rigid_body_pos[:, anchor_idx, :]
    ref_anchor_rot = ref_rigid_body_rot[:, anchor_idx, :]

    heading_inv = calc_heading_quat_inv(current_anchor_rot, w_last=True)
    ref_heading_inv = calc_heading_quat_inv(ref_anchor_rot, w_last=True)

    offset = current_rigid_body_pos[:, idx] - current_anchor_pos.unsqueeze(1)  # [N, F, 3]
    ref_offset = ref_rigid_body_pos[:, idx] - ref_anchor_pos.unsqueeze(1)

    rel = quat_rotate(
        heading_inv.unsqueeze(1).expand(-1, nf, -1).reshape(-1, 4),
        offset.reshape(-1, 3),
        w_last=True,
    ).reshape(offset.shape)
    ref_rel = quat_rotate(
        ref_heading_inv.unsqueeze(1).expand(-1, nf, -1).reshape(-1, 4),
        ref_offset.reshape(-1, 3),
        w_last=True,
    ).reshape(ref_offset.shape)

    per_foot_error = (rel - ref_rel).pow(2).sum(dim=-1).sqrt()  # [N, F]
    return torch.any(per_foot_error > threshold, dim=-1)


def foot_pos_error_term_factory(
    foot_indices: Tensor,
    threshold: float = 0.35,
) -> MdpComponent:
    """Factory for the foot-placement-error termination (T2, SONIC ``foot_pos_xyz``).

    Args:
        foot_indices: Foot body indices (e.g. the ankle_roll links).
        threshold: Generous per-foot position-error tolerance (m) before reset.
    """
    static_params: Dict[str, Any] = {"foot_indices": foot_indices, "threshold": threshold}
    return MdpComponent(
        compute_func=compute_foot_pos_error_term,
        dynamic_vars={
            "current_rigid_body_pos": EnvContext.current.rigid_body_pos,
            "ref_rigid_body_pos": EnvContext.mimic.ref_state.rigid_body_pos,
            "current_anchor_pos": EnvContext.current.anchor_pos,
            "current_anchor_rot": EnvContext.current.anchor_rot,
            "ref_rigid_body_rot": EnvContext.mimic.ref_state.rigid_body_rot,
            "anchor_idx": EnvContext.mimic.anchor_idx,
        },
        static_params=static_params,
    )
