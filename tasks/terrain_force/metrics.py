# SPDX-License-Identifier: Apache-2.0
"""Body-SUBSET tracking-error metrics against the composed ``x_priv_FT``.

The stock evaluation set (``relative_body_pos_metric_factory``) reports the MAX error over ALL bodies,
so it is dominated by whichever body happens to be worst -- usually a swing foot mid-stride. That is
the right signal for a fall check and the wrong one for the question this teacher/student pair actually
has to answer: **did the arms keep tracking?**

WHY THIS IS THE FORCE METRIC, NOT JUST A TRACKING METRIC. The terrain+force teacher's actor observes no
force channel; it exerts force by holding the commanded lead against the contact spring, so ::

    F_meas = K_v * (achieved hand lead)   =>   dF = K_v * (hand position error)

On the stock G1 arm ``K_v ~= 57 N/m``, so **1 cm of hand-position error is ~0.57 N of lost push** -- and
the recipe's whole envelope is 3-9 N. A hand-error metric is therefore a force meter with the units
changed, and it is the number to watch when judging whether distillation preserved the skill.
``hand_pos_error`` is exactly that; ``upper_body_pos_error`` is the wider arm-chain view.

Frame convention is copied from ``protomotions.envs.terminations.tracking.relative_body_pos_max_error``:
each side is taken anchor-RELATIVE and rotated into its OWN heading frame before differencing, so the
metric is invariant to global position and to heading-tracking error and measures pose fidelity alone.
Retargeted to ``x_priv`` (the composed slope+force target) so on a hill it grades the pose the robot is
actually supposed to hold, not the flat clip.

MEAN over the subset, not max: for a monitoring signal the average arm error is more stable and more
comparable across runs than the single worst link.
"""

from typing import Optional

import torch
from protomotions.utils.rotations import calc_heading_quat_inv, quat_rotate
from torch import Tensor


def subset_body_pos_error_xpriv(
    current_rigid_body_pos: Tensor,
    ref_rigid_body_pos: Tensor,
    current_anchor_pos: Tensor,
    current_anchor_rot: Tensor,
    ref_rigid_body_rot: Tensor,
    anchor_idx: int,
    body_indices: Tensor,
    x_priv_bodies: Optional[Tensor] = None,
    x_priv_rot: Optional[Tensor] = None,
) -> Tensor:
    """Mean anchor-relative position error over ``body_indices`` vs ``x_priv``, ``[N]`` in metres."""
    ref_pos = x_priv_bodies if x_priv_bodies is not None else ref_rigid_body_pos
    ref_rot = x_priv_rot if x_priv_rot is not None else ref_rigid_body_rot

    ids = body_indices.long().to(current_rigid_body_pos.device)
    n, k = current_rigid_body_pos.shape[0], ids.shape[0]

    # Anchor rows come from the FULL tensors (the anchor is generally not in the subset).
    ref_anchor_pos = ref_pos[:, anchor_idx, :]
    ref_anchor_rot = ref_rot[:, anchor_idx, :]

    heading_inv = calc_heading_quat_inv(current_anchor_rot, w_last=True)
    ref_heading_inv = calc_heading_quat_inv(ref_anchor_rot, w_last=True)

    offset = current_rigid_body_pos[:, ids] - current_anchor_pos.unsqueeze(1)  # [N,K,3]
    ref_offset = ref_pos[:, ids] - ref_anchor_pos.unsqueeze(1)  # [N,K,3]

    he = heading_inv.unsqueeze(1).expand(-1, k, -1).reshape(-1, 4)
    rhe = ref_heading_inv.unsqueeze(1).expand(-1, k, -1).reshape(-1, 4)
    rel = quat_rotate(he, offset.reshape(-1, 3), w_last=True).reshape(n, k, 3)
    ref_rel = quat_rotate(rhe, ref_offset.reshape(-1, 3), w_last=True).reshape(n, k, 3)

    return torch.linalg.vector_norm(rel - ref_rel, dim=-1).mean(dim=-1)


def subset_body_pos_error_metric_factory(body_indices: Tensor, threshold: Optional[float] = None):
    """Evaluation metric: mean x_priv position error over a body subset (metres)."""
    from protomotions.envs.context_views import EnvContext
    from protomotions.envs.mdp_component import MdpComponent

    from tasks.terrain_mimic.context import TerrainBrace

    static_params = {"body_indices": body_indices}
    if threshold is not None:
        static_params["threshold"] = threshold
    return MdpComponent(
        compute_func=subset_body_pos_error_xpriv,
        dynamic_vars={
            "current_rigid_body_pos": EnvContext.current.rigid_body_pos,
            "ref_rigid_body_pos": EnvContext.mimic.ref_state.rigid_body_pos,
            "current_anchor_pos": EnvContext.current.anchor_pos,
            "current_anchor_rot": EnvContext.current.anchor_rot,
            "ref_rigid_body_rot": EnvContext.mimic.ref_state.rigid_body_rot,
            "anchor_idx": EnvContext.mimic.anchor_idx,
            "x_priv_bodies": TerrainBrace.x_priv_bodies,
            "x_priv_rot": TerrainBrace.x_priv_rot,
        },
        static_params=static_params,
    )
