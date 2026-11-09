# SPDX-License-Identifier: Apache-2.0
"""Terrain-conforming HAND-FORCE control -- the composed reference ``x_priv_FT``.

Composes the two existing privileged-reference channels into ONE target by re-basing the force brace
on the SLOPE-CONFORMED reference instead of the flat clip::

    x_ref  --WholeBodyTerrainIK-->  x_ref_T  --whole-body force IK-->  x_priv_FT

ORDER (terrain first, force second) IS THE POINT. The terrain conformer's job is FOOTFALL PLACEMENT,
which is force-independent; the force brace's job is STATIC BALANCE, which is only well-posed against
the support polygon and CoM that actually exist. Rigidly lifting a flat-solved brace onto a hill is
statically wrong the moment the slope is non-trivial:

  * ``_apply_endpoint_kv`` estimates the endpoint stiffness ``K_v(q)`` and the torque-cone ceiling from
    the reference posture, so on ``x_ref_T`` the cone is the one the robot really has on the hill;
  * ``_apply_balance_cap`` measures the CoM's slack against the PLANTED feet's polygon. On the conformed
    reference the feet sit on the slope and a gravity-upright torso already projects nearer the downhill
    edge, so the uphill/downhill margin asymmetry -- and hence the feasibility scale ``s`` -- falls out
    of the geometry with no extra gravity term. ``F_cmd_eff`` is TERRAIN-AWARE end to end.

TWO OUTPUTS, ONE IK EACH (terrain conform + force brace; no third solve):

  * ``x_priv_FT`` -- the composed pose. Published on BOTH ``ctx.hand_force`` (read by the force-stack
    reward kernels) and ``ctx.terrain_brace`` (read by the terrain kernels), so there is exactly ONE
    tracking target and the two reward families cannot disagree.
  * the GOAL deltas ``dof_priv_delta`` / ``xpriv_anchor_{rot,pos}_delta`` -- TERRAIN-FREE BY
    CONSTRUCTION. Each is a DIFFERENCE taken inside the conformed frame (``theta - theta_ref``,
    ``xp[anchor] - ref_pos[anchor]``), so the slope lift, the slope rotation and the leg reconfiguration
    all cancel and only the force brace survives. The goal builder adds them onto the FLAT mimic
    reference, so what the actor observes is ``x_ref_flat (+) Delta_force`` -- the flat-land
    force-compensated trajectory, exactly the quantity a VR/teleop operator can supply at deploy.

So the actor's observation space is byte-for-byte the flat force teacher's, the whole terrain
correction lives in the gap between the OBSERVED goal and the REWARDED target, and that gap is what the
RMA latent conditions on and the two-head decoder reconstructs.

FRAME. The conformer emits the sim-WORLD pose (respawn XY + terrain Z already applied), whereas
``HandForceControl`` builds x_priv in the RAW motion frame and translates it at the end. Feeding a
world-frame reference therefore also overrides ``_align_offset`` to zero -- everything downstream then
runs consistently in the world frame, which additionally puts the spring's moving anchor and the
measured hand in the SAME frame instead of relying on ``local_frame_lead`` to cancel the offset.
"""

from dataclasses import dataclass
from typing import TYPE_CHECKING, Optional, Tuple

import torch
from protomotions.envs.context_views import EnvContext
from torch import Tensor

from tasks.force_track.control import HandForceControl, HandForceControlConfig
from tasks.terrain_mimic.context import TerrainBraceContext
from tasks.terrain_mimic.control import _TerrainConformer

if TYPE_CHECKING:
    from protomotions.envs.base_env.env import BaseEnv


class _ConformedRef:
    """Reference-state shim carrying every field the force brace reads off a motion state.

    THE VELOCITIES ARE NOT OPTIONAL. ``_solve_whole_body`` and ``_update_x_priv`` fetch them with
    ``getattr(ref, "rigid_body_vel", None)`` and FALL BACK TO ZEROS -- silently. With
    ``contact_damping`` on (this recipe) that fallback would zero the differential IK's foot / CoM /
    base velocity targets and strip the hand's ride-along term, so ``x_priv_vel`` would describe a
    STATIONARY body with one moving hand. ``body_lin_vel`` (weight 1.0) is retargeted onto exactly that
    tensor, so the policy would be paid to stand still while the clip walks. No exception, no NaN --
    just a wrong target. Populate all four fields.
    """

    __slots__ = ("rigid_body_ang_vel", "rigid_body_pos", "rigid_body_rot", "rigid_body_vel")

    def __init__(
        self,
        rigid_body_pos: Tensor,
        rigid_body_rot: Tensor,
        rigid_body_vel: Tensor,
        rigid_body_ang_vel: Tensor,
    ):
        self.rigid_body_pos = rigid_body_pos
        self.rigid_body_rot = rigid_body_rot
        self.rigid_body_vel = rigid_body_vel
        self.rigid_body_ang_vel = rigid_body_ang_vel


@dataclass
class TerrainForceControlConfig(HandForceControlConfig):
    """``HandForceControl`` whose reference is terrain-conformed (fields mirror the terrain conformer)."""

    _target_: str = "tasks.terrain_force.control.TerrainForceControl"
    terrain_foot_body_names: Tuple[str, ...] = ("left_ankle_roll_link", "right_ankle_roll_link")
    # 0 = torso stays gravity-upright (legs + feet absorb the slope). HELD AT 0, matching the terrain
    # teacher: the force brace already pitches the torso on purpose, and letting the slope pitch it too
    # would stack two lean sources on one link and make the brace's own contribution unidentifiable.
    anchor_slope_conform: float = 0.0
    terrain_ik_num_iters: int = 12
    terrain_ik_damping: float = 0.05
    slope_probe_dist: float = 0.3  # finite-difference half-step for the local slope normal (m)
    max_priv_delta: float = 0.75  # per-body clamp of the conform vs the rigid terrain lift (m)
    # Publish the per-body terrain height (for feet_air_time_dense_terrain). One extra height query.
    publish_body_ground_heights: bool = True
    # Solve the conform even on steps where the force branch never asks for a reference. The
    # ``constant_force`` deploy branch (fixed command, no virtual spring) returns before touching
    # x_priv, so ``ctx.terrain_brace`` would carry a STALE pose -- harmless while nothing reads it,
    # and wrong the moment something scores against it (the terrain benchmark's unloaded and
    # compensation cells do). Off by default: every training recipe drives a branch that already
    # refreshes x_priv, and this would pay for a second IK for nothing.
    conform_when_idle: bool = False


class TerrainForceControl(HandForceControl):
    """Hand-force control whose privileged reference is terrain-conformed (see the module docstring)."""

    config: TerrainForceControlConfig

    def __init__(self, config: TerrainForceControlConfig, env: "BaseEnv"):
        super().__init__(config, env)
        self._conformer = _TerrainConformer(
            env,
            foot_body_names=config.terrain_foot_body_names,
            anchor_slope_conform=config.anchor_slope_conform,
            ik_num_iters=config.terrain_ik_num_iters,
            ik_damping=config.terrain_ik_damping,
            slope_probe_dist=config.slope_probe_dist,
            max_priv_delta=config.max_priv_delta,
        )
        # Per-step conform cache: filled by _reference_state (called once at the top of step) and read
        # back by the clearance hook and populate_context.
        self._slope_normal: Optional[Tensor] = None
        self._foot_ground: Optional[Tensor] = None  # [N,F] terrain height under the CONFORMED feet
        self._body_ground: Optional[Tensor] = None  # [N,Nb] terrain height under the CURRENT bodies
        self._x_priv_vel_ref: Optional[Tensor] = None  # [N,Nb,3] slope-rotated reference velocities
        self._x_priv_ang_vel_ref: Optional[Tensor] = None
        self._conform_step: int = -1  # _global_step at which _reference_state last ran

    def reset(self, env_ids: Tensor):
        super().reset(env_ids)
        self._conformer.reset(env_ids)

    def step(self):
        super().step()
        # A force branch that returned early never asked for a reference, so nothing conformed and
        # nothing refreshed x_priv this step. ``_reference_state`` stamps ``_conform_step``, so its
        # absence is the exact test -- no double IK on the steps that did solve one. ``_F_cmd_eff``
        # is zero on that branch, so what x_priv becomes here is the pure slope conform with no
        # force lead, which is what an unloaded or externally-pushed cell should be scored against.
        if self.config.conform_when_idle and self._conform_step != self._global_step:
            with torch.no_grad():
                self._update_x_priv(self._reference_state())

    # ------------------------------------------------------------------ terrain-composition hooks
    def _reference_state(self):
        """Solve the terrain conform; hand the force brace the SLOPE-CONFORMED reference (world frame)."""
        self._conform_step = self._global_step
        raw = self.env.motion_lib.get_motion_state(
            self.env.motion_manager.motion_ids, self.env.motion_manager.motion_times
        )
        with torch.no_grad():
            pos_t, rot_t, _theta, normal = self._conformer.solve(raw)
            self._slope_normal = normal
            # Ground under each CONFORMED foot -> the real per-foot clearance for the CoP weighting.
            self._foot_ground = self._conformer.ground_heights(pos_t[:, self._conformer.foot_ids, :2])
            if self.config.publish_body_ground_heights:
                # Ground under each body's CURRENT world XY -- what the terrain-aware clearance kernels
                # (feet_air_time_dense_terrain) subtract from the MEASURED foot Z.
                cur_xy = self.env.simulator.get_robot_state().rigid_body_pos[..., :2]
                self._body_ground = self._conformer.ground_heights(cur_xy)
            # Reference velocities rotated into the slope plane. The conform is quasi-static so the
            # MAGNITUDE stays the clip's, but the DIRECTION must follow the surface: an un-rotated flat
            # velocity asks a climbing foot to travel horizontally -- the same stale-flat-target failure
            # that O3 removes from the height channel.
            self._x_priv_vel_ref = self._rotate_to_slope(raw.rigid_body_vel, normal)
            self._x_priv_ang_vel_ref = self._rotate_to_slope(raw.rigid_body_ang_vel, normal)
        return _ConformedRef(pos_t, rot_t, self._x_priv_vel_ref, self._x_priv_ang_vel_ref)

    def _align_offset(self, ref) -> Tensor:
        """Zero: :meth:`_reference_state` already returns the sim-world pose (see the module docstring)."""
        return torch.zeros_like(ref.rigid_body_pos)

    def _foot_clearance(self, feet: Tensor) -> Tensor:
        """True per-foot height above the LOCAL terrain surface (replaces the flat lower-foot proxy)."""
        if self._foot_ground is None:
            return super()._foot_clearance(feet)
        return feet[..., 2] - self._foot_ground

    # ------------------------------------------------------------------------------------ helpers
    @staticmethod
    def _rotate_to_slope(v: Tensor, normal: Tensor) -> Tensor:
        """Rotate ``[N,Nb,3]`` world vectors by the world-up -> slope-normal rotation (Rodrigues).

        ``axis = up x n`` normalized, ``sin = |n_xy|``, ``cos = n_z``; identity where the surface is flat.
        """
        sin = torch.linalg.vector_norm(normal[:, :2], dim=-1)  # [N]
        cos = normal[:, 2].clamp(-1.0, 1.0)  # [N]
        axis = torch.stack([-normal[:, 1], normal[:, 0], torch.zeros_like(sin)], dim=-1)  # [N,3]
        axis = axis / sin.clamp_min(1e-9).unsqueeze(-1)
        k = axis.unsqueeze(1)  # [N,1,3]
        s = sin.view(-1, 1, 1)
        c = cos.view(-1, 1, 1)
        rot = v * c + torch.cross(k.expand_as(v), v, dim=-1) * s + k * (k * v).sum(-1, keepdim=True) * (1.0 - c)
        return torch.where((sin > 1e-6).view(-1, 1, 1), rot, v)

    # ------------------------------------------------------------------------------------ context
    def populate_context(self, ctx: "EnvContext") -> None:
        # ctx.hand_force: the composed x_priv_FT + the terrain-free goal deltas + the force channels.
        super().populate_context(ctx)
        # ctx.terrain_brace: the SAME composed target, so the terrain kernels (adaptive fall,
        # foot-placement, feet_air_time_dense_terrain, the priv_wb_delta recon label) and the force
        # kernels track ONE pose. slope_normal / body_ground_heights are the terrain-only extras.
        zeros3 = torch.zeros(self.env.num_envs, 3, device=self.env.device)
        ctx.terrain_brace = TerrainBraceContext(
            x_priv_bodies=self._x_priv_bodies,
            x_priv_rot=self._x_priv_rot,
            # The force brace's Kelvin-Voigt velocity target when it exists (it already rides the
            # conformed reference); otherwise the slope-rotated clip velocity.
            x_priv_vel=self._x_priv_vel if self._x_priv_vel is not None else self._x_priv_vel_ref,
            x_priv_ang_vel=(self._x_priv_ang_vel if self._x_priv_ang_vel is not None else self._x_priv_ang_vel_ref),
            slope_normal=self._slope_normal if self._slope_normal is not None else zeros3,
            body_ground_heights=self._body_ground,
        )
