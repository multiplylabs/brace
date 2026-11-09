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
"""SONIC upper-body ORIENTATION rewards (ports of ``gear_sonic/envs/manager_env/mdp/rewards.py``).

Three terms this repo's BeyondMimic reward set does not have:

1. :func:`compute_anchor_local_body_ori_rew` -- SONIC ``tracking_local_vr_2wrists_ori_error``.
2. :func:`compute_weighted_relative_body_ori_rew` -- SONIC ``tracking_relative_body_ori_weighted_error``.
3. :func:`compute_upright_penalty` -- SONIC ``upright_penalty``.

THE FRAME IS THE POINT (1 vs 2). The stock ``compute_relative_body_ori_rew`` compares body
orientations after removing only the HEADING (``calc_heading_quat_inv``, yaw-only), so any torso
PITCH/ROLL still leaks into every body's error. SONIC's local-frame terms instead divide out the
FULL anchor quaternion on both sides, measuring the body's orientation *relative to the torso*.

For a force task that distinction is not cosmetic. The x_priv brace deliberately pitches the torso
to balance the reaction, so under the yaw-only convention a correctly-posed wrist still scores an
error equal to the brace lean -- the reward cannot tell "the wrist is wrong" from "the torso is
leaning on purpose". The full-anchor convention removes exactly that confound.

X_PRIV RETARGETING. All three kernels take the same optional ``x_priv_rot`` the rest of the
force-track reward set uses, so they grade against the force-displaced pose rather than x_ref. For
the anchor-local kernel the ANCHOR row is taken from ``x_priv_rot`` as well (not just the tracked
bodies): the quantity being measured is body-relative-to-torso, so mixing an x_priv wrist with an
x_ref torso would reintroduce the very brace confound the frame change removes. At zero force
``x_priv == x_ref`` and every kernel reduces to ordinary reference tracking.
"""

from __future__ import annotations

from typing import Dict, List, Optional, Sequence

import torch
from protomotions.envs.component_factories import EnvContext, MdpComponent
from protomotions.utils.rotations import (
    calc_heading_quat_inv,
    quat_angle_diff_norm,
    quat_conjugate,
    quat_mul,
    quat_rotate,
)
from torch import Tensor


def _to_anchor_local(body_rot: Tensor, anchor_rot: Tensor) -> Tensor:
    """Express body rotations in their anchor's FULL frame (not heading-only).

    Args:
        body_rot: Body rotations [N, K, 4] xyzw (world).
        anchor_rot: Anchor rotation [N, 4] xyzw (world).

    Returns:
        Anchor-local body rotations [N, K, 4] xyzw.
    """
    k = body_rot.shape[1]
    inv = quat_conjugate(anchor_rot, True).unsqueeze(1).expand(-1, k, -1).reshape(-1, 4)
    return quat_mul(inv, body_rot.reshape(-1, 4), True).reshape(body_rot.shape)


def compute_anchor_local_body_ori_rew(
    current_rigid_body_rot: Tensor,
    ref_rigid_body_rot: Tensor,
    current_anchor_rot: Tensor,
    anchor_idx: int,
    body_indices: Tensor,
    sigma: float = 0.4,
    x_priv_rot: Optional[Tensor] = None,
) -> Tensor:
    """Body-orientation reward in the anchor's FULL local frame (SONIC 2-wrist / head kernel).

    Args:
        current_rigid_body_rot: Robot body rotations [N, Nb, 4] xyzw.
        ref_rigid_body_rot: Reference body rotations [N, Nb, 4] xyzw.
        current_anchor_rot: Robot anchor rotation [N, 4] xyzw.
        anchor_idx: Anchor body index (used for the REFERENCE anchor row).
        body_indices: Bodies to grade [K] (e.g. both wrists, or the head).
        sigma: Gaussian width in radians.
        x_priv_rot: Optional force-displaced pose [N, Nb, 4]; replaces the reference
            wholesale (tracked rows AND the anchor row) -- see the module docstring.

    Returns:
        Reward [N] in [0, 1].
    """
    ref = ref_rigid_body_rot if x_priv_rot is None else x_priv_rot
    ids = body_indices.to(ref.device).long()
    ref_local = _to_anchor_local(ref[:, ids], ref[:, anchor_idx])
    cur_local = _to_anchor_local(current_rigid_body_rot[:, ids], current_anchor_rot)
    err_sq = quat_angle_diff_norm(ref_local.reshape(-1, 4), cur_local.reshape(-1, 4), True)
    err_sq = err_sq.reshape(ref_local.shape[0], -1)  # [N, K]
    return torch.exp(-err_sq.mean(dim=-1) / (sigma * sigma))


def compute_anchor_local_body_pos_rew(
    current_rigid_body_pos: Tensor,
    ref_rigid_body_pos: Tensor,
    current_anchor_pos: Tensor,
    current_anchor_rot: Tensor,
    ref_rigid_body_rot: Tensor,
    anchor_idx: int,
    body_indices: Tensor,
    sigma: float = 0.1,
    x_priv_bodies: Optional[Tensor] = None,
    x_priv_rot: Optional[Tensor] = None,
) -> Tensor:
    """Body-POSITION reward in the anchor's FULL local frame -- the position twin of
    :func:`compute_anchor_local_body_ori_rew`.

    The stock ``compute_relative_body_pos_rew`` removes only the HEADING, so a torso PITCH displaces
    every body's expected position by ``R_pitch`` about the anchor and charges that displacement to
    the body. Measured on the G1: rigidly pitching the whole pose by 5 deg -- every body exactly
    right relative to the torso -- drops the stock reward from 1.0 to 0.218, a phantom 12 cm error;
    by 20 deg it is 0.000. At an upper-body sigma of 0.1 the term is therefore SATURATED, i.e. it
    has no gradient left for the limb it is supposed to be shaping, whenever the torso is more than
    ~10 deg off the reference.

    That matters most for the force recipes, and there is a second, independent reason to prefer
    this frame there: the hand-force spring measures the lead RELATIVE TO THE TORSO
    (``local_frame_lead``), so a torso-local position reward is the frame the force objective is
    already defined in. Torso pose is still graded -- once, by ``global_anchor_pos``/``_ori`` --
    rather than re-charged to every limb.

    Args:
        current_rigid_body_pos: Robot body positions [N, Nb, 3].
        ref_rigid_body_pos: Reference body positions [N, Nb, 3].
        current_anchor_pos: Robot anchor position [N, 3].
        current_anchor_rot: Robot anchor rotation [N, 4] xyzw.
        ref_rigid_body_rot: Reference body rotations [N, Nb, 4] xyzw (for the reference anchor).
        anchor_idx: Anchor body index.
        body_indices: Bodies to grade [K].
        sigma: Gaussian width in metres.
        x_priv_bodies: Optional force-displaced positions [N, Nb, 3]; replaces the reference
            wholesale (anchor row included -- the frame is torso-relative, so a mixed pose would
            reintroduce the brace lean).
        x_priv_rot: Optional force-displaced rotations [N, Nb, 4], for the displaced anchor frame.

    Returns:
        Reward [N] in [0, 1].
    """
    ref_pos = ref_rigid_body_pos if x_priv_bodies is None else x_priv_bodies
    ref_rot = ref_rigid_body_rot if x_priv_rot is None else x_priv_rot
    ids = body_indices.to(ref_pos.device).long()
    k = ids.shape[0]

    def _local(pos: Tensor, anchor_pos: Tensor, anchor_rot: Tensor) -> Tensor:
        inv = quat_conjugate(anchor_rot, True).unsqueeze(1).expand(-1, k, -1).reshape(-1, 4)
        rel = (pos[:, ids] - anchor_pos.unsqueeze(1)).reshape(-1, 3)
        return quat_rotate(inv, rel, True).reshape(-1, k, 3)

    cur_local = _local(current_rigid_body_pos, current_anchor_pos, current_anchor_rot)
    ref_local = _local(ref_pos, ref_pos[:, anchor_idx], ref_rot[:, anchor_idx])
    err = ((cur_local - ref_local) ** 2).sum(dim=-1)  # [N, K]
    return torch.exp(-err.mean(dim=-1) / (sigma * sigma))


def compute_weighted_relative_body_ori_rew(
    current_rigid_body_rot: Tensor,
    ref_rigid_body_rot: Tensor,
    current_anchor_rot: Tensor,
    anchor_idx: int,
    body_weights: Tensor,
    sigma: float = 0.4,
    x_priv_rot: Optional[Tensor] = None,
    priv_body_ids: Optional[Tensor] = None,
    body_indices: Optional[Tensor] = None,
) -> Tensor:
    """Heading-relative body-orientation reward with PER-BODY weights (SONIC weighted kernel).

    Same frame convention as the stock ``compute_relative_body_ori_rew`` (heading removed, so it
    is a drop-in replacement for ``relative_body_ori``) but the per-body squared angular errors are
    combined as a WEIGHTED mean instead of a flat one. A body's share of the term is
    ``w_i / sum(w)``, so up-weighting the wrists sharpens them without adding a competing component.

    Args:
        current_rigid_body_rot: Robot body rotations [N, Nb, 4] xyzw.
        ref_rigid_body_rot: Reference body rotations [N, Nb, 4] xyzw.
        current_anchor_rot: Robot anchor rotation [N, 4] xyzw.
        anchor_idx: Anchor body index (for the reference heading).
        body_weights: Per-body weights [Nb], non-negative, not all zero.
        sigma: Gaussian width in radians.
        x_priv_rot: Optional force-displaced pose [N, Nb, 4].
        priv_body_ids: Rows of the reference to overwrite from ``x_priv_rot`` -- the same
            partial-overwrite convention the rest of the force reward set uses (the anchor row is
            deliberately excluded there, since this kernel's frame is heading-relative, not
            torso-relative, so the anchor only sets the heading).

    Returns:
        Reward [N] in [0, 1].
    """
    ref = ref_rigid_body_rot
    if x_priv_rot is not None and priv_body_ids is not None:
        ids = priv_body_ids.to(ref.device).long()
        ref = ref.clone()
        ref[:, ids] = x_priv_rot[:, ids]

    cur_inv = calc_heading_quat_inv(current_anchor_rot, w_last=True)
    ref_inv = calc_heading_quat_inv(ref[:, anchor_idx], w_last=True)
    nb = ref.shape[1]
    cur_rel = quat_mul(
        cur_inv.unsqueeze(1).expand(-1, nb, -1).reshape(-1, 4), current_rigid_body_rot.reshape(-1, 4), True
    )
    ref_rel = quat_mul(ref_inv.unsqueeze(1).expand(-1, nb, -1).reshape(-1, 4), ref.reshape(-1, 4), True)
    err_sq = quat_angle_diff_norm(ref_rel, cur_rel, True).reshape(ref.shape[0], nb)  # [N, Nb]

    w = body_weights.to(err_sq.device, err_sq.dtype).unsqueeze(0)  # [1, Nb]
    if body_indices is not None:
        # Honour a body subset if the component being replaced had one -- otherwise swapping this
        # kernel in would silently WIDEN the term from a subset to the whole body set.
        ids = body_indices.to(err_sq.device).long()
        err_sq, w = err_sq[:, ids], w[:, ids]
    weighted = (err_sq * w).sum(dim=-1) / w.sum().clamp_min(1e-8)
    return torch.exp(-weighted / (sigma * sigma))


def compute_upright_penalty(rigid_body_rot: Tensor, body_indices: Tensor) -> Tensor:
    """Penalize tilt of selected bodies away from upright (SONIC ``upright_penalty``).

    Squared x/y of the world down-vector expressed in each body's local frame, SUMMED over bodies.
    Zero when the body is upright.

    Args:
        rigid_body_rot: Body rotations [N, Nb, 4] xyzw.
        body_indices: Bodies to penalize [K].

    Returns:
        Penalty [N], >= 0.
    """
    ids = body_indices.to(rigid_body_rot.device).long()
    q = rigid_body_rot[:, ids]  # [N,K,4]
    down = torch.tensor([0.0, 0.0, -1.0], device=q.device, dtype=q.dtype)
    down = down.view(1, 1, 3).expand(q.shape[0], q.shape[1], 3).reshape(-1, 3)
    g_local = quat_rotate(quat_conjugate(q.reshape(-1, 4), True), down, True).reshape(q.shape[0], -1, 3)
    return (g_local[..., 0] ** 2 + g_local[..., 1] ** 2).sum(dim=-1)


# =============================================================================
# Factories
# =============================================================================
def anchor_local_body_ori_rew_factory(
    body_indices: Tensor,
    weight: float = 1.0,
    sigma: float = 0.4,
) -> MdpComponent:
    """Factory for the anchor-local body-orientation reward (wrists, or the head).

    Bind ``x_priv_rot`` into ``dynamic_vars`` at the call site for a force recipe.
    """
    return MdpComponent(
        compute_func=compute_anchor_local_body_ori_rew,
        dynamic_vars={
            "current_rigid_body_rot": EnvContext.current.rigid_body_rot,
            "ref_rigid_body_rot": EnvContext.mimic.ref_state.rigid_body_rot,
            "current_anchor_rot": EnvContext.current.anchor_rot,
            "anchor_idx": EnvContext.mimic.anchor_idx,
        },
        static_params={"weight": weight, "sigma": sigma, "body_indices": body_indices},
    )


def anchor_local_body_pos_rew_factory(
    body_indices: Tensor,
    weight: float = 1.0,
    sigma: float = 0.1,
) -> MdpComponent:
    """Factory for the torso-local body-POSITION reward. Bind ``x_priv_bodies``/``x_priv_rot`` at
    the call site for a force recipe."""
    return MdpComponent(
        compute_func=compute_anchor_local_body_pos_rew,
        dynamic_vars={
            "current_rigid_body_pos": EnvContext.current.rigid_body_pos,
            "ref_rigid_body_pos": EnvContext.mimic.ref_state.rigid_body_pos,
            "current_anchor_pos": EnvContext.current.anchor_pos,
            "current_anchor_rot": EnvContext.current.anchor_rot,
            "ref_rigid_body_rot": EnvContext.mimic.ref_state.rigid_body_rot,
            "anchor_idx": EnvContext.mimic.anchor_idx,
        },
        static_params={"weight": weight, "sigma": sigma, "body_indices": body_indices},
    )


def weighted_relative_body_ori_rew_factory(
    body_weights: Tensor,
    weight: float = 1.0,
    sigma: float = 0.4,
) -> MdpComponent:
    """Factory for the per-body-weighted heading-relative orientation reward."""
    return MdpComponent(
        compute_func=compute_weighted_relative_body_ori_rew,
        dynamic_vars={
            "current_rigid_body_rot": EnvContext.current.rigid_body_rot,
            "ref_rigid_body_rot": EnvContext.mimic.ref_state.rigid_body_rot,
            "current_anchor_rot": EnvContext.current.anchor_rot,
            "anchor_idx": EnvContext.mimic.anchor_idx,
        },
        static_params={"weight": weight, "sigma": sigma, "body_weights": body_weights},
    )


def upright_penalty_rew_factory(body_indices: Tensor, weight: float = -0.1) -> MdpComponent:
    """Factory for the upright (anti-tilt) penalty. Weight is NEGATIVE."""
    return MdpComponent(
        compute_func=compute_upright_penalty,
        dynamic_vars={"rigid_body_rot": EnvContext.current.rigid_body_rot},
        static_params={"weight": weight, "body_indices": body_indices},
    )


def build_body_weights(
    body_names: Sequence[str],
    overrides: Dict[str, float],
    default: float = 1.0,
) -> Tensor:
    """Per-body weight vector [Nb]: ``default`` everywhere, ``overrides`` applied by SUBSTRING.

    Substring matching mirrors how every body set in these recipes is selected (``"wrist_yaw"``,
    ``"rubber_hand"``, ...), so the same key that picks a body elsewhere weights it here.
    """
    weights: List[float] = []
    for name in body_names:
        value = default
        for key, override in overrides.items():
            if key in name:
                value = override
                break
        weights.append(float(value))
    return torch.tensor(weights, dtype=torch.float32)


def install_upper_body_terms(
    cfg,
    robot_cfg,
    *,
    wrist_body_keys: Sequence[str] = ("wrist_yaw", "rubber_hand"),
    wrist_ori_weight: float = 1.0,
    wrist_ori_sigma: float = 0.4,
    head_body_keys: Sequence[str] = ("head",),
    head_ori_weight: float = 0.3,
    head_ori_sigma: float = 0.4,
    upright_weight: float = -0.05,
    rebase_pos_components: Sequence[str] = ("upper_body_track",),
    x_priv_vars: Optional[Dict[str, object]] = None,
) -> None:
    """Install the torso-frame upper-body terms on a built env cfg, in place.

    For recipes with NO privileged pose (``x_priv_vars=None``, e.g. the force-COMPENSATION category,
    whose goal stays ``x_ref``) every kernel degrades to ordinary reference tracking. Pass
    ``{"x_priv_bodies": ..., "x_priv_rot": ...}`` context paths for the force-TRACKING category.

    ``rebase_pos_components`` are existing anchor-relative POSITION components moved to the torso
    frame, preserving their weight/sigma/body set minus the anchor row (anchor-relative position of
    the anchor is identically zero, so that row is a constant that only dilutes the mean).
    """
    from protomotions.envs.mdp_component import MdpComponent

    names = list(robot_cfg.kinematic_info.body_names)
    anchor = names.index(robot_cfg.anchor_body_name)
    priv_rot = dict(x_priv_vars or {})
    priv_rot_only = {k: v for k, v in priv_rot.items() if k == "x_priv_rot"}

    def _ids(keys: Sequence[str]) -> List[int]:
        return [i for i, n in enumerate(names) if any(k in n for k in keys)]

    def _ori(key: str, keys: Sequence[str], weight: float, sigma: float) -> None:
        ids = _ids(keys)
        if not ids:
            return
        base = anchor_local_body_ori_rew_factory(torch.tensor(ids, dtype=torch.long), weight=weight, sigma=sigma)
        cfg.reward_components[key] = MdpComponent(
            compute_func=base.compute_func,
            dynamic_vars={**base.dynamic_vars, **priv_rot_only},
            static_params=dict(base.static_params),
        )

    _ori("wrist_ori_track", wrist_body_keys, wrist_ori_weight, wrist_ori_sigma)
    _ori("head_ori_track", head_body_keys, head_ori_weight, head_ori_sigma)

    for name in rebase_pos_components:
        existing = cfg.reward_components.get(name)
        if existing is None:
            continue
        bi = existing.static_params.get("body_indices")
        ids = [i for i in (bi.tolist() if bi is not None else range(len(names))) if i != anchor]
        if not ids:
            continue
        base = anchor_local_body_pos_rew_factory(
            torch.tensor(ids, dtype=torch.long),
            weight=existing.static_params.get("weight", 1.0),
            sigma=existing.static_params.get("sigma", 0.1),
        )
        cfg.reward_components[name] = MdpComponent(
            compute_func=base.compute_func,
            dynamic_vars={**base.dynamic_vars, **priv_rot},
            static_params=dict(base.static_params),
        )

    up_ids = _ids(head_body_keys)
    if up_ids and upright_weight:
        cfg.reward_components["upright"] = upright_penalty_rew_factory(
            torch.tensor(up_ids, dtype=torch.long), weight=upright_weight
        )


__all__ = [
    "anchor_local_body_ori_rew_factory",
    "anchor_local_body_pos_rew_factory",
    "build_body_weights",
    "compute_anchor_local_body_ori_rew",
    "compute_anchor_local_body_pos_rew",
    "compute_upright_penalty",
    "compute_weighted_relative_body_ori_rew",
    "install_upper_body_terms",
    "upright_penalty_rew_factory",
    "weighted_relative_body_ori_rew_factory",
]
