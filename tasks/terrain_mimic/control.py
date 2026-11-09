# SPDX-License-Identifier: Apache-2.0
"""Terrain-conforming mimic control: compute the privileged terrain-adapted reference ``x_priv``.

:class:`TerrainMimicControl` subclasses the stock :class:`MimicControl`: it builds the flat reference
(``ctx.mimic`` -- the future poses the actor observes as ``x_ref``, terrain-height-lifted exactly as
upstream) and THEN runs a whole-body IK to re-plant the flat clip on the local slope, publishing the
result as ``ctx.terrain_brace`` (``x_priv``). The reward/termination kernels
(:mod:`tasks.terrain_mimic.rewards`) track ``x_priv``; the actor never sees it (input/reward
asymmetry -- the heightmap latent + decoder head must recover the brace).

The x_priv construction is done in the RAW motion frame (flat ground = z 0) and placed directly in
the world/reward frame (same frame as ``ctx.mimic.ref_state``):
  * world XY  = raw body XY + the env's respawn XY offset  (== ref_state XY);
  * feet Z    = terrain height under each foot + the flat clip's foot height (preserves swing
                clearance above the LOCAL slope surface);
  * feet ori  = reference foot rotation pre-rotated by the local slope so the sole conforms;
  * root Z    = terrain height under the root + the flat clip's root height (body rides the slope);
  * root ori  = reference (upright) pre-rotated by ``anchor_slope_conform`` * slope (0 -> stay upright);
  * legs/posture solved by the IK for a kinematically-consistent, reachable target.
On flat ground the terrain height is 0 and the slope rotation is identity, so ``x_priv == x_ref`` and
every downstream term reduces to ordinary global BeyondMimic tracking.

:class:`TerrainKinematicReplayControl` reuses the same conformer to DRIVE the robot state to
``x_priv`` each step (no physics, no policy) -- the playback that lets you eyeball the terrain-adjusted
kinematics (see ``scripts/view_terrain_kinematics.py``).
"""

from dataclasses import dataclass
from typing import TYPE_CHECKING, Tuple

import torch
from protomotions.envs.context_views import EnvContext
from protomotions.envs.control.base import ControlComponent, ControlComponentConfig
from protomotions.envs.control.mimic_control import MimicControl, MimicControlConfig
from protomotions.simulator.base_simulator.simulator_state import ResetState
from protomotions.utils.rotations import quat_from_angle_axis, quat_mul
from torch import Tensor

from tasks.terrain_mimic.context import TerrainBraceContext
from tasks.terrain_mimic.whole_body_ik_terrain import WholeBodyTerrainIK

if TYPE_CHECKING:
    from protomotions.envs.base_env.env import BaseEnv

_XYZW_TO_WXYZ = [3, 0, 1, 2]


class _TerrainConformer:
    """Holds the terrain IK + per-env warm-start and turns a raw motion state into ``x_priv``."""

    def __init__(
        self,
        env: "BaseEnv",
        foot_body_names,
        anchor_slope_conform: float,
        ik_num_iters: int,
        ik_damping: float,
        slope_probe_dist: float,
        max_priv_delta: float,
    ):
        self.env = env
        self.device = env.device
        self.anchor_slope_conform = float(anchor_slope_conform)
        self.ik_num_iters = int(ik_num_iters)
        self.slope_probe_dist = float(slope_probe_dist)
        self.max_priv_delta = float(max_priv_delta)
        self._ik = WholeBodyTerrainIK(
            env.robot_config,
            foot_body_names=tuple(foot_body_names),
            device=self.device,
            num_iters=ik_num_iters,
            damping=ik_damping,
        )
        self.foot_ids = torch.tensor(self._ik.foot_ids, device=self.device, dtype=torch.long)
        self.anchor_idx = int(env.robot_config.anchor_body_index)
        self._seed_theta = torch.full((env.num_envs, self._ik.H), float("nan"), device=self.device)

    def reset(self, env_ids: Tensor) -> None:
        """Drop the warm-start on reset so a resampled clip re-seeds from its own reference posture."""
        if env_ids is not None and len(env_ids) > 0:
            self._seed_theta[env_ids] = float("nan")

    def _ground(self, xy: Tensor) -> Tensor:
        """Terrain height at world XY. ``xy`` [..., 2] -> heights [...]."""
        flat = xy.reshape(-1, 2)
        loc = torch.cat([flat, torch.zeros_like(flat[:, :1])], dim=-1)  # get_ground_heights uses XY only
        return self.env.terrain.get_ground_heights(loc).reshape(xy.shape[:-1])

    def ground_heights(self, xy: Tensor) -> Tensor:
        """Public alias for :meth:`_ground`: terrain height at world XY ``[..., 2] -> [...]``."""
        return self._ground(xy)

    def _slope(self, root_xy: Tensor) -> Tuple[Tensor, Tensor, Tensor]:
        """Local slope from a finite-difference of the terrain under the root.

        Returns (angle [N], axis [N,3], normal [N,3]) where the rotation is world-up -> normal.
        """
        d = self.slope_probe_dist
        n = root_xy.shape[0]
        off = torch.tensor([[d, 0.0], [-d, 0.0], [0.0, d], [0.0, -d]], device=self.device)  # [4,2]
        probes = root_xy.unsqueeze(1) + off.unsqueeze(0)  # [N,4,2]
        h = self._ground(probes)  # [N,4]
        dhdx = (h[:, 0] - h[:, 1]) / (2.0 * d)
        dhdy = (h[:, 2] - h[:, 3]) / (2.0 * d)
        normal = torch.stack([-dhdx, -dhdy, torch.ones_like(dhdx)], dim=-1)
        normal = normal / normal.norm(dim=-1, keepdim=True).clamp_min(1e-9)
        # rotation world-up -> normal: axis = up x n = [-n_y, n_x, 0], angle = atan2(|axis|, n_z)
        sin = torch.linalg.vector_norm(normal[:, :2], dim=-1)  # = sqrt(n_x^2 + n_y^2)
        angle = torch.atan2(sin, normal[:, 2].clamp(-1.0, 1.0))
        axis = torch.stack([-normal[:, 1], normal[:, 0], torch.zeros_like(sin)], dim=-1)
        safe = sin > 1e-6
        axis = torch.where(
            safe.unsqueeze(-1),
            axis / sin.clamp_min(1e-9).unsqueeze(-1),
            torch.tensor([1.0, 0.0, 0.0], device=self.device).expand(n, 3),
        )
        angle = torch.where(safe, angle, torch.zeros_like(angle))
        return angle, axis, normal

    def solve(self, raw) -> Tuple[Tensor, Tensor, Tensor, Tensor]:
        """Raw motion state -> (x_priv_pos [N,Nb,3], x_priv_rot xyzw [N,Nb,4], theta [N,H], normal [N,3])."""
        pos_raw = raw.rigid_body_pos  # [N,Nb,3] flat frame (ground z=0)
        rot_raw = raw.rigid_body_rot  # [N,Nb,4] xyzw
        n = pos_raw.shape[0]

        xy_off = self.env.respawn_root_offset[:, :2]  # [N,2]
        world_xy = pos_raw[..., :2] + xy_off.unsqueeze(1)  # [N,Nb,2]

        root_xy = world_xy[:, 0]  # [N,2]
        root_ground = self._ground(root_xy)  # [N]
        foot_xy = world_xy[:, self.foot_ids]  # [N,F,2]
        foot_ground = self._ground(foot_xy)  # [N,F]

        # Foot targets: on the slope surface, preserving the flat clip's height above ground.
        foot_target_pos = torch.cat(
            [foot_xy, (foot_ground + pos_raw[:, self.foot_ids, 2]).unsqueeze(-1)], dim=-1
        )  # [N,F,3]
        # Root target: root lifted onto the terrain under it.
        root_pos_target = torch.cat([root_xy, (root_ground + pos_raw[:, 0, 2]).unsqueeze(-1)], dim=-1)  # [N,3]

        # Slope rotation (feet fully conform; anchor conforms by anchor_slope_conform).
        angle, axis, normal = self._slope(root_xy)
        r_slope = quat_from_angle_axis(angle, axis, w_last=False)  # [N,4] wxyz
        r_anchor = quat_from_angle_axis(self.anchor_slope_conform * angle, axis, w_last=False)  # [N,4] wxyz

        rot_raw_wxyz = rot_raw[..., _XYZW_TO_WXYZ]  # [N,Nb,4]
        foot_ref_quat = rot_raw_wxyz[:, self.foot_ids]  # [N,F,4]
        r_slope_f = r_slope.unsqueeze(1).expand(-1, foot_ref_quat.shape[1], -1).reshape(-1, 4)
        foot_target_quat = quat_mul(r_slope_f, foot_ref_quat.reshape(-1, 4), w_last=False).reshape(
            n, -1, 4
        )  # [N,F,4] wxyz
        root_ori_target = quat_mul(r_anchor, rot_raw_wxyz[:, 0], w_last=False)  # [N,4] wxyz

        x_priv_pos, x_priv_rot, theta = self._ik.solve(
            rot_raw_wxyz,
            root_pos_target,
            foot_target_pos,
            foot_target_quat,
            root_ori_target,
            seed_theta=self._seed_theta,
            num_iters=self.ik_num_iters,
        )
        self._seed_theta = theta.detach()

        # Defense: fall back to a rigid per-env lift of the flat pose and bound the per-body delta so a
        # runtime IK blow-up (non-finite / huge-but-finite) never corrupts the reward or the replay.
        naive = pos_raw.clone()
        naive[..., :2] += xy_off.unsqueeze(1)
        naive[..., 2] += root_ground.unsqueeze(1)
        bad = ~torch.isfinite(x_priv_pos).all(dim=-1, keepdim=True)
        x_priv_pos = torch.where(bad, naive, x_priv_pos)
        r = self.max_priv_delta
        x_priv_pos = naive + (x_priv_pos - naive).clamp(-r, r)
        bad_rot = ~torch.isfinite(x_priv_rot).all(dim=-1, keepdim=True)
        x_priv_rot = torch.where(bad_rot, rot_raw, x_priv_rot)  # both xyzw

        return x_priv_pos, x_priv_rot, theta, normal


@dataclass
class TerrainMimicControlConfig(MimicControlConfig):
    """MimicControl + a whole-body terrain IK that publishes ``x_priv`` (``ctx.terrain_brace``)."""

    _target_: str = "tasks.terrain_mimic.control.TerrainMimicControl"
    foot_body_names: Tuple[str, ...] = ("left_ankle_roll_link", "right_ankle_roll_link")
    # How much the torso/anchor tilts toward the slope: 0 = stay gravity-upright (legs+feet absorb
    # the slope); 1 = fully align to the slope normal. Feet ALWAYS conform fully regardless.
    anchor_slope_conform: float = 0.0
    ik_num_iters: int = 12
    ik_damping: float = 0.05
    slope_probe_dist: float = 0.3  # finite-difference half-step for the local slope normal (m)
    max_priv_delta: float = 0.75  # per-body clamp of x_priv vs the rigid terrain lift (m)


class TerrainMimicControl(MimicControl):
    """MimicControl that additionally computes the terrain-conformed reference ``x_priv``."""

    config: TerrainMimicControlConfig

    def __init__(self, config: TerrainMimicControlConfig, env: "BaseEnv"):
        super().__init__(config, env)
        self._conformer = _TerrainConformer(
            env,
            foot_body_names=config.foot_body_names,
            anchor_slope_conform=config.anchor_slope_conform,
            ik_num_iters=config.ik_num_iters,
            ik_damping=config.ik_damping,
            slope_probe_dist=config.slope_probe_dist,
            max_priv_delta=config.max_priv_delta,
        )

    def reset(self, env_ids: Tensor):
        super().reset(env_ids)
        self._conformer.reset(env_ids)

    def populate_context(self, ctx: EnvContext) -> None:
        # Build the standard mimic context first (ref_state = flat x_ref, future_* for the actor obs).
        super().populate_context(ctx)
        # Then solve the terrain brace from the RAW motion state and publish it as x_priv.
        raw = self.env.motion_lib.get_motion_state(
            self.env.motion_manager.motion_ids, self.env.motion_manager.motion_times
        )
        with torch.no_grad():
            x_priv_pos, x_priv_rot, _theta, normal = self._conformer.solve(raw)
            # Terrain height under EACH body's CURRENT world XY (for terrain-aware clearance rewards:
            # foot Z minus this = height above the LOCAL slope surface, not absolute world Z).
            cur_pos = self.env.simulator.get_robot_state().rigid_body_pos  # [N, Nb, 3] world
            body_ground = self._conformer.ground_heights(cur_pos[..., :2])  # [N, Nb]
        ctx.terrain_brace = TerrainBraceContext(
            x_priv_bodies=x_priv_pos,
            x_priv_rot=x_priv_rot,
            # Velocity targets: the reference velocities (world). The conform is quasi-static on smooth
            # slopes, so this stays consistent with the conformed pose and avoids finite-diff noise.
            x_priv_vel=raw.rigid_body_vel,
            x_priv_ang_vel=raw.rigid_body_ang_vel,
            slope_normal=normal,
            body_ground_heights=body_ground,
        )


@dataclass
class TerrainKinematicReplayControlConfig(ControlComponentConfig):
    """Kinematic playback of the terrain-conformed reference (no physics, no policy)."""

    _target_: str = "tasks.terrain_mimic.control.TerrainKinematicReplayControl"
    foot_body_names: Tuple[str, ...] = ("left_ankle_roll_link", "right_ankle_roll_link")
    anchor_slope_conform: float = 0.0
    ik_num_iters: int = 20
    ik_damping: float = 0.05
    slope_probe_dist: float = 0.3
    max_priv_delta: float = 0.75


class TerrainKinematicReplayControl(ControlComponent):
    """Drives the robot state to ``x_priv`` each step so the terrain-adjusted kinematics are viewable."""

    config: TerrainKinematicReplayControlConfig

    def __init__(self, config: TerrainKinematicReplayControlConfig, env: "BaseEnv"):
        super().__init__(config, env)
        self._conformer = _TerrainConformer(
            env,
            foot_body_names=config.foot_body_names,
            anchor_slope_conform=config.anchor_slope_conform,
            ik_num_iters=config.ik_num_iters,
            ik_damping=config.ik_damping,
            slope_probe_dist=config.slope_probe_dist,
            max_priv_delta=config.max_priv_delta,
        )

    def reset(self, env_ids: Tensor):
        self._conformer.reset(env_ids)

    def step(self):
        # Advance motion time and resample finished clips (mirrors KinematicReplayControl).
        sync_motion_dt = self.env.simulator.decimation * 1.0 / self.env.simulator.config.sim.fps
        self.env.motion_manager.motion_times += sync_motion_dt
        done_clip = self.env.motion_manager.get_done_tracks()
        if bool(done_clip.any()):
            done_env_ids = torch.where(done_clip)[0]
            self.env.motion_manager.sample_motions(done_env_ids)
            self._conformer.reset(done_env_ids)

        env_ids = torch.arange(self.env.num_envs, dtype=torch.long, device=self.env.device)
        raw = self.env.motion_lib.get_motion_state(
            self.env.motion_manager.motion_ids, self.env.motion_manager.motion_times
        )
        with torch.no_grad():
            x_priv_pos, x_priv_rot, theta, _normal = self._conformer.solve(raw)

        # Drive the robot to x_priv: root from the IK'd pelvis pose, joints from the IK hinge angles.
        ref_reset_state = ResetState.from_robot_state(raw)
        ref_reset_state.root_pos = x_priv_pos[:, 0].clone()
        ref_reset_state.root_rot = x_priv_rot[:, 0].clone()
        ref_reset_state.dof_pos = theta.clone()
        ref_reset_state.dof_vel = torch.zeros_like(theta)
        if hasattr(ref_reset_state, "root_vel"):
            ref_reset_state.root_vel = torch.zeros_like(ref_reset_state.root_pos)
            ref_reset_state.root_ang_vel = torch.zeros_like(ref_reset_state.root_pos)

        ref_object_state = self.env.scene_lib.get_scene_pose(
            env_ids, self.env.motion_manager.motion_times, self.env.config.ref_object_respawn_offset
        )
        ref_object_state.root_vel = torch.zeros_like(ref_object_state.root_pos)
        ref_object_state.root_ang_vel = torch.zeros_like(ref_object_state.root_pos)

        self.env.simulator.reset_envs(ref_reset_state, ref_object_state, env_ids)
        self.env.progress_buf[env_ids] = 0
        self.env.reset_buf[env_ids] = 0
        self.env.terminate_buf[env_ids] = 0

    def populate_context(self, ctx: EnvContext) -> None:
        pass
