# SPDX-License-Identifier: Apache-2.0
"""Reward / termination kernels retargeted to the terrain-conformed reference ``x_priv``.

The terrain teacher must track the privileged slope-adapted target, not the raw flat reference. Each
kernel here is a thin, NULL-SAFE wrapper: it substitutes ``x_priv`` for the reference tensors, then
delegates to the STOCK BeyondMimic kernel -- so the reward math, region weighting and weight/sigma
metadata are byte-for-byte the proven ``mlp_bm_l2c2_global_track`` recipe, just evaluated against
``x_priv`` instead of ``x_ref``. On flat ground the IK no-ops (``x_priv == x_ref``), so every term
reduces to ordinary global tracking. If ``x_priv`` is unavailable (the first obs frame before any
control step) each wrapper falls back to the flat reference, so a missing brace never crashes or
zeros the reward.

Weights / sigmas / ``use_region_weights`` are framework-applied metadata (stripped from
``static_params`` before the compute_func call), so the factories set them exactly as the global-track
experiment does; only the reference *binding* changes (``ref_* -> TerrainBrace.x_priv_*``).
"""

from typing import Optional

import torch
from protomotions.envs.context_views import EnvContext
from protomotions.envs.mdp_component import MdpComponent
from protomotions.envs.rewards import (
    compute_global_anchor_ori_rew,
    compute_global_anchor_pos_rew,
    compute_global_body_ang_vel_rew,
    compute_global_body_lin_vel_rew,
    compute_relative_body_ori_rew,
    compute_relative_body_pos_rew,
)
from protomotions.envs.terminations import (
    compute_anchor_height_error_term,
    compute_anchor_ori_error_term,
    compute_anchor_pos_error_term,
)
from torch import Tensor

from tasks.common.adaptive_terminations import (
    compute_adaptive_anchor_height_error_term,
    compute_foot_pos_error_term,
)
from tasks.terrain_mimic.context import TerrainBrace


# ============================================================ null-safe x_priv kernels
def _rel_body_pos_xpriv(
    current_rigid_body_pos: Tensor,
    ref_rigid_body_pos: Tensor,
    current_anchor_rot: Tensor,
    ref_rigid_body_rot: Tensor,
    current_anchor_pos: Tensor,
    anchor_idx: int,
    x_priv_bodies: Optional[Tensor] = None,
    x_priv_rot: Optional[Tensor] = None,
    sigma: float = 0.3,
) -> Tensor:
    ref_pos = x_priv_bodies if x_priv_bodies is not None else ref_rigid_body_pos
    ref_rot = x_priv_rot if x_priv_rot is not None else ref_rigid_body_rot
    return compute_relative_body_pos_rew(
        current_rigid_body_pos, ref_pos, current_anchor_rot, ref_rot, current_anchor_pos, anchor_idx, sigma=sigma
    )


def _rel_body_ori_xpriv(
    current_rigid_body_rot: Tensor,
    ref_rigid_body_rot: Tensor,
    current_anchor_rot: Tensor,
    anchor_idx: int,
    x_priv_rot: Optional[Tensor] = None,
    sigma: float = 0.4,
) -> Tensor:
    ref_rot = x_priv_rot if x_priv_rot is not None else ref_rigid_body_rot
    return compute_relative_body_ori_rew(current_rigid_body_rot, ref_rot, current_anchor_rot, anchor_idx, sigma=sigma)


def _global_anchor_pos_xpriv(
    current_anchor_pos: Tensor,
    ref_rigid_body_pos: Tensor,
    anchor_idx: int,
    x_priv_bodies: Optional[Tensor] = None,
    sigma: float = 0.3,
) -> Tensor:
    ref_pos = x_priv_bodies if x_priv_bodies is not None else ref_rigid_body_pos
    return compute_global_anchor_pos_rew(current_anchor_pos, ref_pos, anchor_idx, sigma=sigma)


def _global_anchor_ori_xpriv(
    current_anchor_rot: Tensor,
    ref_rigid_body_rot: Tensor,
    anchor_idx: int,
    x_priv_rot: Optional[Tensor] = None,
    sigma: float = 0.4,
) -> Tensor:
    ref_rot = x_priv_rot if x_priv_rot is not None else ref_rigid_body_rot
    return compute_global_anchor_ori_rew(current_anchor_rot, ref_rot, anchor_idx, sigma=sigma)


def _global_body_lin_vel_xpriv(
    current_rigid_body_vel: Tensor,
    ref_rigid_body_vel: Tensor,
    x_priv_vel: Optional[Tensor] = None,
    sigma: float = 1.0,
) -> Tensor:
    ref_vel = x_priv_vel if x_priv_vel is not None else ref_rigid_body_vel
    return compute_global_body_lin_vel_rew(current_rigid_body_vel, ref_vel, sigma=sigma)


def _global_body_ang_vel_xpriv(
    current_rigid_body_ang_vel: Tensor,
    ref_rigid_body_ang_vel: Tensor,
    x_priv_ang_vel: Optional[Tensor] = None,
    sigma: float = 3.14,
) -> Tensor:
    ref_av = x_priv_ang_vel if x_priv_ang_vel is not None else ref_rigid_body_ang_vel
    return compute_global_body_ang_vel_rew(current_rigid_body_ang_vel, ref_av, sigma=sigma)


def _anchor_height_error_xpriv(
    current_anchor_pos: Tensor,
    ref_rigid_body_pos: Tensor,
    anchor_idx: int,
    x_priv_bodies: Optional[Tensor] = None,
    threshold: float = 0.25,
) -> Tensor:
    ref_pos = x_priv_bodies if x_priv_bodies is not None else ref_rigid_body_pos
    return compute_anchor_height_error_term(current_anchor_pos, ref_pos, anchor_idx, threshold=threshold)


def _anchor_pos_error_xpriv(
    current_anchor_pos: Tensor,
    ref_rigid_body_pos: Tensor,
    anchor_idx: int,
    x_priv_bodies: Optional[Tensor] = None,
    threshold: float = 0.5,
) -> Tensor:
    ref_pos = x_priv_bodies if x_priv_bodies is not None else ref_rigid_body_pos
    return compute_anchor_pos_error_term(current_anchor_pos, ref_pos, anchor_idx, threshold=threshold)


def _anchor_ori_error_xpriv(
    current_anchor_rot: Tensor,
    ref_rigid_body_rot: Tensor,
    anchor_idx: int,
    x_priv_rot: Optional[Tensor] = None,
    threshold: float = 0.8,
) -> Tensor:
    ref_rot = x_priv_rot if x_priv_rot is not None else ref_rigid_body_rot
    return compute_anchor_ori_error_term(current_anchor_rot, ref_rot, anchor_idx, threshold=threshold)


# ============================================================ reward factories (x_priv-retargeted)
def relative_body_pos_xpriv_rew_factory(weight: float = 1.0, sigma: float = 0.3, use_region_weights: bool = True):
    return MdpComponent(
        compute_func=_rel_body_pos_xpriv,
        dynamic_vars={
            "current_rigid_body_pos": EnvContext.current.rigid_body_pos,
            "ref_rigid_body_pos": EnvContext.mimic.ref_state.rigid_body_pos,
            "current_anchor_rot": EnvContext.current.anchor_rot,
            "ref_rigid_body_rot": EnvContext.mimic.ref_state.rigid_body_rot,
            "current_anchor_pos": EnvContext.current.anchor_pos,
            "anchor_idx": EnvContext.mimic.anchor_idx,
            "x_priv_bodies": TerrainBrace.x_priv_bodies,
            "x_priv_rot": TerrainBrace.x_priv_rot,
        },
        static_params={"weight": weight, "sigma": sigma, "use_region_weights": use_region_weights},
    )


def relative_body_ori_xpriv_rew_factory(weight: float = 1.0, sigma: float = 0.4, use_region_weights: bool = True):
    return MdpComponent(
        compute_func=_rel_body_ori_xpriv,
        dynamic_vars={
            "current_rigid_body_rot": EnvContext.current.rigid_body_rot,
            "ref_rigid_body_rot": EnvContext.mimic.ref_state.rigid_body_rot,
            "current_anchor_rot": EnvContext.current.anchor_rot,
            "anchor_idx": EnvContext.mimic.anchor_idx,
            "x_priv_rot": TerrainBrace.x_priv_rot,
        },
        static_params={"weight": weight, "sigma": sigma, "use_region_weights": use_region_weights},
    )


def global_anchor_pos_xpriv_rew_factory(weight: float = 0.5, sigma: float = 0.3):
    return MdpComponent(
        compute_func=_global_anchor_pos_xpriv,
        dynamic_vars={
            "current_anchor_pos": EnvContext.current.anchor_pos,
            "ref_rigid_body_pos": EnvContext.mimic.ref_state.rigid_body_pos,
            "anchor_idx": EnvContext.mimic.anchor_idx,
            "x_priv_bodies": TerrainBrace.x_priv_bodies,
        },
        static_params={"weight": weight, "sigma": sigma},
    )


def global_anchor_ori_xpriv_rew_factory(weight: float = 0.5, sigma: float = 0.4):
    return MdpComponent(
        compute_func=_global_anchor_ori_xpriv,
        dynamic_vars={
            "current_anchor_rot": EnvContext.current.anchor_rot,
            "ref_rigid_body_rot": EnvContext.mimic.ref_state.rigid_body_rot,
            "anchor_idx": EnvContext.mimic.anchor_idx,
            "x_priv_rot": TerrainBrace.x_priv_rot,
        },
        static_params={"weight": weight, "sigma": sigma},
    )


def global_body_lin_vel_xpriv_rew_factory(weight: float = 1.0, sigma: float = 1.0, use_region_weights: bool = True):
    return MdpComponent(
        compute_func=_global_body_lin_vel_xpriv,
        dynamic_vars={
            "current_rigid_body_vel": EnvContext.current.rigid_body_vel,
            "ref_rigid_body_vel": EnvContext.mimic.ref_state.rigid_body_vel,
            "x_priv_vel": TerrainBrace.x_priv_vel,
        },
        static_params={"weight": weight, "sigma": sigma, "use_region_weights": use_region_weights},
    )


def global_body_ang_vel_xpriv_rew_factory(weight: float = 1.0, sigma: float = 3.14, use_region_weights: bool = True):
    return MdpComponent(
        compute_func=_global_body_ang_vel_xpriv,
        dynamic_vars={
            "current_rigid_body_ang_vel": EnvContext.current.rigid_body_ang_vel,
            "ref_rigid_body_ang_vel": EnvContext.mimic.ref_state.rigid_body_ang_vel,
            "x_priv_ang_vel": TerrainBrace.x_priv_ang_vel,
        },
        static_params={"weight": weight, "sigma": sigma, "use_region_weights": use_region_weights},
    )


# ============================================================ termination factories (x_priv-retargeted)
def anchor_height_error_xpriv_term_factory(threshold: float = 0.25):
    return MdpComponent(
        compute_func=_anchor_height_error_xpriv,
        dynamic_vars={
            "current_anchor_pos": EnvContext.current.anchor_pos,
            "ref_rigid_body_pos": EnvContext.mimic.ref_state.rigid_body_pos,
            "anchor_idx": EnvContext.mimic.anchor_idx,
            "x_priv_bodies": TerrainBrace.x_priv_bodies,
        },
        static_params={"threshold": threshold},
    )


def anchor_pos_error_xpriv_term_factory(threshold: float = 0.5):
    return MdpComponent(
        compute_func=_anchor_pos_error_xpriv,
        dynamic_vars={
            "current_anchor_pos": EnvContext.current.anchor_pos,
            "ref_rigid_body_pos": EnvContext.mimic.ref_state.rigid_body_pos,
            "anchor_idx": EnvContext.mimic.anchor_idx,
            "x_priv_bodies": TerrainBrace.x_priv_bodies,
        },
        static_params={"threshold": threshold},
    )


def anchor_ori_error_xpriv_term_factory(threshold: float = 0.8):
    return MdpComponent(
        compute_func=_anchor_ori_error_xpriv,
        dynamic_vars={
            "current_anchor_rot": EnvContext.current.anchor_rot,
            "ref_rigid_body_rot": EnvContext.mimic.ref_state.rigid_body_rot,
            "anchor_idx": EnvContext.mimic.anchor_idx,
            "x_priv_rot": TerrainBrace.x_priv_rot,
        },
        static_params={"threshold": threshold},
    )


# ============================================================ subset / gait kernels (x_priv-retargeted)
def _rel_body_pos_subset_xpriv(
    current_rigid_body_pos: Tensor,
    ref_rigid_body_pos: Tensor,
    current_anchor_rot: Tensor,
    ref_rigid_body_rot: Tensor,
    current_anchor_pos: Tensor,
    anchor_idx: int,
    body_indices: Tensor,
    x_priv_bodies: Optional[Tensor] = None,
    x_priv_rot: Optional[Tensor] = None,
    sigma: float = 0.15,
) -> Tensor:
    """Tight relative-body-position reward over a body SUBSET, retargeted to ``x_priv``.

    Uniform over ``body_indices`` (no region weighting), so it gives an under-served body group (the
    feet, or the arms/torso) a real gradient the region-weighted whole-body term suppresses. Feet
    conform on slopes, so it must track ``x_priv``; for the upper body ``x_priv`` == the reference
    (the IK leaves it at the flat-clip pose), so it reduces to reference tracking there.
    """
    ref_pos = x_priv_bodies if x_priv_bodies is not None else ref_rigid_body_pos
    ref_rot = x_priv_rot if x_priv_rot is not None else ref_rigid_body_rot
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


def _adaptive_anchor_height_xpriv(
    current_anchor_pos: Tensor,
    ref_rigid_body_pos: Tensor,
    anchor_idx: int,
    x_priv_bodies: Optional[Tensor] = None,
    threshold: float = 0.25,
    crouch_threshold: float = 0.5,
    crouch_relax: float = 0.25,
) -> Tensor:
    ref_pos = x_priv_bodies if x_priv_bodies is not None else ref_rigid_body_pos
    return compute_adaptive_anchor_height_error_term(
        current_anchor_pos,
        ref_pos,
        anchor_idx,
        threshold=threshold,
        crouch_threshold=crouch_threshold,
        crouch_relax=crouch_relax,
    )


def _foot_pos_error_xpriv(
    current_rigid_body_pos: Tensor,
    ref_rigid_body_pos: Tensor,
    current_anchor_pos: Tensor,
    current_anchor_rot: Tensor,
    ref_rigid_body_rot: Tensor,
    anchor_idx: int,
    foot_indices: Tensor,
    x_priv_bodies: Optional[Tensor] = None,
    x_priv_rot: Optional[Tensor] = None,
    threshold: float = 0.35,
) -> Tensor:
    ref_pos = x_priv_bodies if x_priv_bodies is not None else ref_rigid_body_pos
    ref_rot = x_priv_rot if x_priv_rot is not None else ref_rigid_body_rot
    return compute_foot_pos_error_term(
        current_rigid_body_pos,
        ref_pos,
        current_anchor_pos,
        current_anchor_rot,
        ref_rot,
        anchor_idx,
        foot_indices,
        threshold=threshold,
    )


def relative_body_pos_subset_xpriv_rew_factory(body_indices: Tensor, weight: float = 0.5, sigma: float = 0.15):
    """Tight, UNIFORM subset position tracking vs ``x_priv`` (feet pin, or upper-body/arm pin)."""
    return MdpComponent(
        compute_func=_rel_body_pos_subset_xpriv,
        dynamic_vars={
            "current_rigid_body_pos": EnvContext.current.rigid_body_pos,
            "ref_rigid_body_pos": EnvContext.mimic.ref_state.rigid_body_pos,
            "current_anchor_rot": EnvContext.current.anchor_rot,
            "ref_rigid_body_rot": EnvContext.mimic.ref_state.rigid_body_rot,
            "current_anchor_pos": EnvContext.current.anchor_pos,
            "anchor_idx": EnvContext.mimic.anchor_idx,
            "x_priv_bodies": TerrainBrace.x_priv_bodies,
            "x_priv_rot": TerrainBrace.x_priv_rot,
        },
        static_params={"weight": weight, "sigma": sigma, "body_indices": body_indices},
    )


def adaptive_anchor_height_error_xpriv_term_factory(
    threshold: float = 0.25, crouch_threshold: float = 0.5, crouch_relax: float = 0.25
):
    """Crouch-aware height-error termination (T1), retargeted to the ``x_priv`` anchor."""
    return MdpComponent(
        compute_func=_adaptive_anchor_height_xpriv,
        dynamic_vars={
            "current_anchor_pos": EnvContext.current.anchor_pos,
            "ref_rigid_body_pos": EnvContext.mimic.ref_state.rigid_body_pos,
            "anchor_idx": EnvContext.mimic.anchor_idx,
            "x_priv_bodies": TerrainBrace.x_priv_bodies,
        },
        static_params={"threshold": threshold, "crouch_threshold": crouch_threshold, "crouch_relax": crouch_relax},
    )


def foot_pos_error_xpriv_term_factory(foot_indices: Tensor, threshold: float = 0.35):
    """Foot-placement-error termination (T2), retargeted to the ``x_priv`` (slope-conformed) feet."""
    return MdpComponent(
        compute_func=_foot_pos_error_xpriv,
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
        static_params={"foot_indices": foot_indices, "threshold": threshold},
    )


# ============================================================ TERRAIN-AWARE swing/stance shaping
def _feet_air_time_dense_terrain(
    current_rigid_body_pos: Tensor,
    rigid_body_contacts: Tensor,
    ref_rigid_body_contacts: Tensor,
    foot_indices: Tensor,
    body_ground_heights: Optional[Tensor] = None,
    air_h_low: float = 0.05,
    air_h_high: float = 0.15,
    contact_h_low: float = 0.10,
    contact_h_high: float = 0.18,
    contact_eps: float = 0.5,
) -> Tensor:
    """Terrain-conforming dense foot-height-band shaping (HEFT ``feet_air_time_ref_dense`` on slopes).

    Identical badness logic to ``tasks.common.gait_rewards.compute_feet_air_time_dense`` (mismatch ->
    1; both-swing -> anti-drag; both-stance -> anti-float), but the foot height ``h`` is measured
    ABOVE THE LOCAL TERRAIN SURFACE: ``h = foot_z - ground_z(foot_xy)`` using ``body_ground_heights``
    (the terrain height under each body's current XY, published by TerrainMimicControl). This makes
    the swing/stance bands (0.05-0.18 m clearance) valid on slopes -- the stock kernel uses absolute
    world Z (flat-ground assumption), so an uphill-planted foot reads as "floating" and misfires.
    Falls back to absolute Z (ground = 0) if ``body_ground_heights`` is unavailable (flat behavior).
    """
    idx = foot_indices.to(current_rigid_body_pos.device).long()
    h = current_rigid_body_pos[:, idx, 2]  # [N, F] world foot Z
    if body_ground_heights is not None:
        h = h - body_ground_heights[:, idx]  # clearance above the LOCAL slope surface
    cur = rigid_body_contacts[:, idx].float() > contact_eps
    tgt = ref_rigid_body_contacts[:, idx].float() > contact_eps
    mismatch = cur ^ tgt
    both_air = (~cur) & (~tgt)
    both_contact = cur & tgt

    air_ratio = ((h - air_h_low) / max(air_h_high - air_h_low, 1e-6)).clamp(0.0, 1.0)
    drag = 1.0 - air_ratio
    t_contact = ((h - contact_h_low) / max(contact_h_high - contact_h_low, 1e-6)).clamp(0.0, 1.0)

    badness = torch.where(mismatch, torch.ones_like(h), torch.zeros_like(h))
    badness = torch.where(both_air, drag, badness)
    badness = torch.where(both_contact, t_contact, badness)
    return badness.mean(dim=-1)


def feet_air_time_dense_terrain_rew_factory(
    foot_indices: Tensor,
    weight: float = -1.0,
    air_h_low: float = 0.05,
    air_h_high: float = 0.15,
    contact_h_low: float = 0.10,
    contact_h_high: float = 0.18,
    contact_eps: float = 0.5,
):
    """Terrain-aware dense foot-height-band gait shaping (clearance above the LOCAL slope surface)."""
    return MdpComponent(
        compute_func=_feet_air_time_dense_terrain,
        dynamic_vars={
            "current_rigid_body_pos": EnvContext.current.rigid_body_pos,
            "rigid_body_contacts": EnvContext.current.rigid_body_contacts,
            "ref_rigid_body_contacts": EnvContext.mimic.ref_state.rigid_body_contacts,
            "body_ground_heights": TerrainBrace.body_ground_heights,
        },
        static_params={
            "weight": weight,
            "foot_indices": foot_indices,
            "air_h_low": air_h_low,
            "air_h_high": air_h_high,
            "contact_h_low": contact_h_low,
            "contact_h_high": contact_h_high,
            "contact_eps": contact_eps,
        },
    )
