# SPDX-License-Identifier: Apache-2.0
"""Terrain-brace context view: the privileged terrain-adapted reference ``x_priv``.

Attached at runtime by :class:`tasks.terrain_mimic.control.TerrainMimicControl` via
``ctx.terrain_brace = TerrainBraceContext(...)``; the experiment/reward reference the class-level
``TerrainBrace`` path object for dynamic-var bindings (``TerrainBrace.x_priv_bodies`` -> FieldPath
``"terrain_brace.x_priv_bodies"``). Mirrors :mod:`tasks.force_track.context`.

Fields (whole-body, kinematic body order; world frame, SAME frame as ``EnvContext.mimic.ref_state``):
    x_priv_bodies   [N,Nb,3]   IK'd terrain-conformed body positions (world)      -> priv obs + reward
                               The flat reference re-planted on the slope: feet on the surface,
                               torso held upright (see ``anchor_slope_conform``), legs reconfigured.
    x_priv_rot      [N,Nb,4]   IK'd terrain-conformed body ORIENTATIONS (world, w-last) -> ori reward
                               Soles conformed to the local slope normal; torso ~upright.
    x_priv_vel      [N,Nb,3]   body linear velocities for the velocity reward (world). Set to the
                               reference velocities (the conform is quasi-static on smooth slopes),
                               so the velocity target stays consistent with the conformed pose.
    x_priv_ang_vel  [N,Nb,3]   body angular velocities for the velocity reward (world).
    slope_normal    [N,3]      local terrain normal under the root (world), debug/optional.
    body_ground_heights [N,Nb] terrain height under EACH body's CURRENT world XY -> lets terrain-aware
                               rewards measure clearance above the LOCAL slope surface (foot Z minus
                               this), instead of absolute world Z (which is a flat-ground assumption).
"""

from typing import Optional

from protomotions.envs.context_paths import FieldPath, external_namespace
from torch import Tensor


class TerrainBraceContext:
    x_priv_bodies: Tensor = FieldPath()
    x_priv_rot: Tensor = FieldPath()
    x_priv_vel: Tensor = FieldPath()
    x_priv_ang_vel: Tensor = FieldPath()
    slope_normal: Tensor = FieldPath()
    body_ground_heights: Tensor = FieldPath()

    def __init__(
        self,
        x_priv_bodies: Optional[Tensor] = None,
        x_priv_rot: Optional[Tensor] = None,
        x_priv_vel: Optional[Tensor] = None,
        x_priv_ang_vel: Optional[Tensor] = None,
        slope_normal: Optional[Tensor] = None,
        body_ground_heights: Optional[Tensor] = None,
    ):
        self.x_priv_bodies = x_priv_bodies
        self.x_priv_rot = x_priv_rot
        self.x_priv_vel = x_priv_vel
        self.x_priv_ang_vel = x_priv_ang_vel
        self.slope_normal = slope_normal
        self.body_ground_heights = body_ground_heights


_FIELDS = [
    "x_priv_bodies",
    "x_priv_rot",
    "x_priv_vel",
    "x_priv_ang_vel",
    "slope_normal",
    "body_ground_heights",
]

TerrainBrace = external_namespace("terrain_brace", _FIELDS)
