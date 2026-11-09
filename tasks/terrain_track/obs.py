# SPDX-License-Identifier: Apache-2.0
"""Observation kernel for the terrain-conforming privileged teacher.

The privileged encoder ``pi_phi`` sees where the terrain-CONFORMED reference bodies are (the
re-posed ``x_priv``), expressed anchor-relative -- exactly the way the deployable mimic goal
expresses the FLAT reference ``x_ref``. Together with the raw terrain height scan (``terrain``,
always exposed by ``TerrainObs``), this is the terrain analogue of the force teacher's
``[priv_arm_pos, k_v_obs]`` privileged input: the privileged pose the robot should actually hit on
the slope, plus the terrain context that determines it. The deployable ``pi_theta`` never sees
these; a Phase-2 student would regress ``z_priv`` from proprioceptive history.
"""

import torch
from protomotions.utils.rotations import calc_heading_quat_inv, quat_rotate
from torch import Tensor


def compute_priv_terrain_pose_obs(
    x_priv_bodies: Tensor,
    anchor_rot: Tensor,
    anchor_pos: Tensor,
    body_ids: Tensor,
    scale: float = 1.0,
) -> Tensor:
    """PRIVILEGED obs: the terrain-conformed ``x_priv`` body positions in the current anchor (yaw)
    frame.

    Fed only to the teacher's privileged encoder (and critic). Expresses the re-posed whole-body
    target the same anchor-relative way the mimic goal expresses ``x_ref``:
    ``R_yaw^-1 (x_priv_body - anchor_pos)`` per selected body, flattened. Because the whole pose is
    tilted onto the slope, the anchor-relative positions carry the slope tilt (yaw-cancellation
    keeps pitch/roll), so this channel tells the encoder the terrain-adapted target pose.

    Args:
        x_priv_bodies: terrain-conformed body positions [N, B, 3] (world).
        anchor_rot: current anchor rotation [N, 4] (w-last).
        anchor_pos: current anchor position [N, 3].
        body_ids: body indices to expose [K] (typically all bodies).
        scale: output scale (positions are already O(0.1-1) m; keep 1.0).
    """
    ids = body_ids.long()
    k = ids.shape[0]
    if x_priv_bodies is None:
        # Not yet computed (initial reset obs before the first control step) -> zero this frame.
        return torch.zeros(anchor_pos.shape[0], k * 3, device=anchor_pos.device, dtype=anchor_pos.dtype)
    ids = ids.to(x_priv_bodies.device)
    rel = x_priv_bodies[:, ids] - anchor_pos.unsqueeze(1)  # [N,K,3]
    heading_inv = calc_heading_quat_inv(anchor_rot, w_last=True)  # [N,4]
    he = heading_inv.unsqueeze(1).expand(-1, k, -1).reshape(-1, 4)
    rel_local = quat_rotate(he, rel.reshape(-1, 3), w_last=True).reshape(rel.shape)
    return rel_local.reshape(rel.shape[0], -1) * scale


__all__ = ["compute_priv_terrain_pose_obs"]
