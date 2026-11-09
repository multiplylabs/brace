# SPDX-License-Identifier: Apache-2.0
"""Terrain-conforming control: build the privileged terrain-aligned target x_priv.

Each step we take the flat-ground mimic reference at the current motion time and RE-POSE it onto
the local terrain, producing a privileged whole-body target ``x_priv`` that the terrain-conforming
teacher is rewarded for tracking (and that the privileged encoder ``pi_phi`` observes). This is the
terrain analogue of ``tasks/force_track``'s IK'd hand-displaced ``x_priv``:

    * "gravity" / slope-normal alignment -- rotate the whole reference pose about its root so the
      pose's world-up becomes the terrain NORMAL under the root (``R_align`` = minimal rotation
      +Z -> n). On flat ground ``n = +Z`` so ``R_align`` is identity and ``x_priv`` collapses to the
      flat reference. On a slope the body tilts to lie parallel to the surface.
    * height alignment -- place the root on the terrain surface at its reference height above ground,
      then rigidly snap so the most-below body sits on the surface (same "max-below" convention as
      ``Terrain.find_terrain_height_for_max_below_body`` used for the flat reference). Feet then land
      on the slope instead of hovering / penetrating.

Because ``x_priv`` is a RIGID transform (rotation + translation) of the reference, the joint (DoF)
configuration is unchanged -- only the world body poses/velocities differ from the flat ``x_ref``.
The terrain normal is estimated from finite differences of the terrain height field around the root,
so this works for any terrain (smooth slopes here); it is exact for a locally-planar surface.

Frame: the reference from ``motion_lib.get_motion_state`` is the RAW motion (ground ~ z=0, no spawn
offset). We add the env's respawn XY offset and the terrain-conforming Z so ``x_priv`` lives in the
same world frame as the robot state and the reward's ``ref_state`` (which is the raw motion + the
spawn/terrain offset). The reward retargets its tracking rows onto ``x_priv``; the privileged obs
expresses ``x_priv`` anchor-relative just like the flat mimic goal expresses ``x_ref``.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Optional

import torch
from protomotions.envs.control.base import ControlComponent, ControlComponentConfig
from protomotions.utils.rotations import quat_from_two_vectors, quat_mul, quat_rotate
from torch import Tensor

from tasks.terrain_track.context import TerrainTrackContext

if TYPE_CHECKING:
    from protomotions.envs.base_env.env import BaseEnv
    from protomotions.envs.context_views import EnvContext


@dataclass
class TerrainTrackControlConfig(ControlComponentConfig):
    _target_: str = "tasks.terrain_track.control.TerrainTrackControl"

    # Body used as the tilt pivot / root-height reference. The motion root (pelvis) is what the
    # respawn XY offset is applied to, so pivoting there keeps x_priv aligned with the robot spawn.
    root_body_name: str = "pelvis"
    # Finite-difference step (m) for estimating the terrain normal from the height field around the
    # root. ~half the terrain sample spacing is a good default; larger = smoother normal.
    normal_sample_radius: float = 0.5
    # Conform body ORIENTATIONS to the slope (x_priv_rot = R_align (x) ref_rot). True realizes the
    # "slope-normal tilt" of the pose (the robot leans onto the slope). False keeps the reference
    # orientations upright (height-only conform) -- use if a gravity-upright target is preferred.
    conform_orientation: bool = True
    # After the tilt, rigidly lift the pose so the most-below body sits on the terrain surface
    # (per-body height alignment). Mirrors the flat reference's terrain-height correction.
    height_snap: bool = True


class TerrainTrackControl(ControlComponent):
    config: TerrainTrackControlConfig

    def __init__(self, config: TerrainTrackControlConfig, env: "BaseEnv"):
        super().__init__(config, env)
        body_names = self.env.robot_config.kinematic_info.body_names
        self._root_idx = body_names.index(config.root_body_name) if config.root_body_name in body_names else 0

        # Privileged terrain-conformed target (world frame), filled by _update_x_priv in step().
        # None until the first step -> the obs kernel returns zeros and the reward falls back to the
        # flat reference (the reward is only ever evaluated AFTER step(), so it always sees tensors).
        self._x_priv_bodies: Optional[Tensor] = None
        self._x_priv_rot: Optional[Tensor] = None
        self._x_priv_vel: Optional[Tensor] = None
        self._x_priv_ang_vel: Optional[Tensor] = None

    # ------------------------------------------------------------------ helpers
    def _terrain_normal(self, xy_w: Tensor) -> Tensor:
        """Unit terrain normal [N,3] at world XY ``xy_w`` [N,2], via finite differences.

        n = normalize([-dz/dx, -dz/dy, 1]); on flat ground the gradients are 0 -> n = +Z.
        """
        d = float(self.config.normal_sample_radius)
        n_envs = xy_w.shape[0]
        device = xy_w.device
        off = torch.tensor([[d, 0.0], [-d, 0.0], [0.0, d], [0.0, -d]], device=device)  # [4,2]
        pts = torch.zeros(n_envs, 4, 3, device=device)
        pts[:, :, :2] = xy_w.unsqueeze(1) + off.unsqueeze(0)
        h = self.env.terrain.get_ground_heights(pts)  # [N,4]
        dzdx = (h[:, 0] - h[:, 1]) / (2.0 * d)
        dzdy = (h[:, 2] - h[:, 3]) / (2.0 * d)
        n = torch.stack([-dzdx, -dzdy, torch.ones_like(dzdx)], dim=-1)  # [N,3]
        return n / torch.linalg.vector_norm(n, dim=-1, keepdim=True).clamp_min(1e-6)

    def _update_x_priv(self) -> None:
        """Compute the terrain-conformed reference pose x_priv for all envs and cache it."""
        with torch.no_grad():
            ref = self.env.motion_lib.get_motion_state(
                self.env.motion_manager.motion_ids, self.env.motion_manager.motion_times
            )
            ref_pos = ref.rigid_body_pos  # [N,B,3] RAW motion (no spawn/terrain offset)
            ref_rot = ref.rigid_body_rot  # [N,B,4] w-last
            ref_vel = ref.rigid_body_vel  # [N,B,3]
            ref_ang = ref.rigid_body_ang_vel  # [N,B,3]
            n_envs, n_bodies = ref_pos.shape[0], ref_pos.shape[1]
            device = ref_pos.device

            spawn_xy = self.env.respawn_root_offset[:, :2]  # [N,2] env XY spawn offset
            root_raw = ref_pos[:, self._root_idx, :]  # [N,3] raw root position
            root_xy_w = root_raw[:, :2] + spawn_xy  # [N,2] world root XY

            # Slope-normal alignment: minimal rotation from world-up to the terrain normal.
            normal = self._terrain_normal(root_xy_w)  # [N,3]
            up = torch.zeros_like(normal)
            up[:, 2] = 1.0
            r_align = quat_from_two_vectors(up, normal, w_last=True)  # [N,4]
            r_exp = r_align.unsqueeze(1).expand(-1, n_bodies, -1).reshape(-1, 4)  # [N*B,4]

            # Place the root ON the surface at its reference height above ground, then tilt the pose
            # about it (rigid transform: preserves the DoF configuration, re-poses the whole body).
            root_probe = torch.zeros(n_envs, 1, 3, device=device)
            root_probe[:, 0, :2] = root_xy_w
            h_root = self.env.terrain.get_ground_heights(root_probe).squeeze(-1)  # [N]
            root_w = torch.empty_like(root_raw)
            root_w[:, :2] = root_xy_w
            root_w[:, 2] = h_root + root_raw[:, 2]

            rel = (ref_pos - root_raw.unsqueeze(1)).reshape(-1, 3)  # [N*B,3] body offset from root
            x_pos = root_w.unsqueeze(1) + quat_rotate(r_exp, rel, w_last=True).reshape(n_envs, n_bodies, 3)

            if self.config.height_snap:
                # Rigidly lift so the most-below body sits on the surface (per-body height align).
                gh = self.env.terrain.get_ground_heights(x_pos)  # [N,B]
                lift = (gh - x_pos[:, :, 2]).max(dim=1).values.clamp_min(0.0)  # [N] (only lift up)
                x_pos = x_pos + torch.stack([torch.zeros_like(lift), torch.zeros_like(lift), lift], dim=-1).unsqueeze(1)

            if self.config.conform_orientation:
                x_rot = quat_mul(r_exp, ref_rot.reshape(-1, 4), w_last=True).reshape(n_envs, n_bodies, 4)
            else:
                x_rot = ref_rot.clone()
            x_vel = quat_rotate(r_exp, ref_vel.reshape(-1, 3), w_last=True).reshape(n_envs, n_bodies, 3)
            x_ang = quat_rotate(r_exp, ref_ang.reshape(-1, 3), w_last=True).reshape(n_envs, n_bodies, 3)

            self._x_priv_bodies = x_pos
            self._x_priv_rot = x_rot
            self._x_priv_vel = x_vel
            self._x_priv_ang_vel = x_ang

    # ------------------------------------------------------------------ lifecycle
    def step(self):
        self._update_x_priv()

    def populate_context(self, ctx: "EnvContext") -> None:
        ctx.terrain_track = TerrainTrackContext(
            x_priv_bodies=self._x_priv_bodies,
            x_priv_rot=self._x_priv_rot,
            x_priv_vel=self._x_priv_vel,
            x_priv_ang_vel=self._x_priv_ang_vel,
        )

    def create_visualization_markers(self, headless: bool) -> "dict":
        return {}

    def get_markers_state(self) -> "dict":
        return {}


__all__ = ["TerrainTrackControl", "TerrainTrackControlConfig"]
