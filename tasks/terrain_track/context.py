# SPDX-License-Identifier: Apache-2.0
"""Terrain-conforming context view (privileged terrain-aligned mimic target).

Attached at runtime by :class:`tasks.terrain_track.control.TerrainTrackControl` via
``ctx.terrain_track = TerrainTrackContext(...)``; the experiment/reward/obs reference the
class-level ``TerrainTrack`` path object for dynamic-var bindings
(``TerrainTrack.x_priv_bodies`` -> FieldPath ``"terrain_track.x_priv_bodies"``).

The privileged trajectory ``x_priv`` is the flat-ground reference pose RIGIDLY re-posed to
conform to the local terrain: the whole body is tilted so its up-axis aligns with the terrain
normal (slope-normal / "gravity" alignment) about the root, and then snapped so it sits on the
actual terrain surface (per-body height alignment). Because the transform is a rigid rotation +
translation of the reference, the joint (DoF) configuration is UNCHANGED -- only the world body
poses and velocities differ from the flat reference ``x_ref``. ``x_priv`` is the analogue of the
force teacher's IK'd displaced target (``tasks/force_track``): the deployable policy ``pi_theta``
sees the flat ``x_ref``, the privileged encoder ``pi_phi`` sees ``x_priv``, and the reward tracks
``x_priv``.

Fields (all in the WORLD frame, spawn/terrain aligned so they live in the reward's frame):
    x_priv_bodies   [N,B,3]   terrain-conformed reference body positions      -> priv obs + reward
    x_priv_rot      [N,B,4]   terrain-conformed reference body orientations   -> reward (ori)
                              (world, w-last; each = R_align (x) ref_rot)
    x_priv_vel      [N,B,3]   terrain-conformed reference body linear vels    -> reward (lin vel)
                              (= R_align . ref_vel; magnitude preserved, direction tilted)
    x_priv_ang_vel  [N,B,3]   terrain-conformed reference body angular vels   -> reward (ang vel)
"""

from typing import Optional

from protomotions.envs.context_paths import FieldPath, external_namespace
from torch import Tensor


class TerrainTrackContext:
    x_priv_bodies: Tensor = FieldPath()
    x_priv_rot: Tensor = FieldPath()
    x_priv_vel: Tensor = FieldPath()
    x_priv_ang_vel: Tensor = FieldPath()

    def __init__(
        self,
        x_priv_bodies: Optional[Tensor] = None,
        x_priv_rot: Optional[Tensor] = None,
        x_priv_vel: Optional[Tensor] = None,
        x_priv_ang_vel: Optional[Tensor] = None,
    ):
        self.x_priv_bodies = x_priv_bodies
        self.x_priv_rot = x_priv_rot
        self.x_priv_vel = x_priv_vel
        self.x_priv_ang_vel = x_priv_ang_vel


_FIELDS = [
    "x_priv_bodies",
    "x_priv_rot",
    "x_priv_vel",
    "x_priv_ang_vel",
]

TerrainTrack = external_namespace("terrain_track", _FIELDS)
