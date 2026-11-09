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
"""Cart-pushing control: steering targets in trolley frame with fixed init pose."""

import math
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Optional

import numpy as np
import torch
from protomotions.envs.context_views import EnvContext
from protomotions.envs.control.steering_control import (
    SteeringControl,
    SteeringControlConfig,
)
from protomotions.simulator.base_simulator.config import (
    MarkerConfig,
    MarkerState,
    VisualizationMarkerConfig,
)
from protomotions.simulator.base_simulator.simulator_state import (
    ResetState,
    StateConversion,
)
from protomotions.utils import rotations
from torch import Tensor

from tasks.cart_pushing.context import CartPushingContext
from tasks.cart_pushing.scene_grip_keypoints import (
    grip_keypoints_to_world,
    resolve_scene_grip_keypoints,
)

if TYPE_CHECKING:
    from protomotions.envs.base_env.env import BaseEnv


@dataclass
class CartPushingControlConfig(SteeringControlConfig):
    """Configuration for cart-pushing control."""

    _target_: str = "tasks.cart_pushing.control.CartPushingControl"

    init_pose_file: str = "data/cart_pushing/walking_init_pose.pt"
    object_index: int = 0
    tar_speed_min: float = 0.0
    tar_speed_max: float = 1.2
    # Push the cart straight AHEAD (along the robot's pelvis-forward axis) with a
    # narrow +-cone of variation. The cone is defined in the TROLLEY frame (so it
    # stays attached to the cart), but CENTERED on the pelvis-forward direction
    # rather than the trolley's own +X axis. At reset the trolley is yawed +90 deg
    # relative to the robot (pelvis fwd = world +X; trolley rot = +90 deg), so
    # trolley-frame theta=0 maps to world +Y -- 90 deg off the pelvis forward.
    # ``heading_center_offset = -pi/2`` shifts the cone center back onto pelvis-fwd;
    # ``heading_offset_max`` is the +-half-width. Facing follows the push direction.
    heading_center_offset: float = -math.pi / 2.0
    heading_offset_max: float = math.radians(10.0)
    enable_rand_facing: bool = False

    # Full-body reference-state-init (see CartPushingControl._apply_init_pose): at reset,
    # seed the ENTIRE pose (all dofs + joint velocities) from a random reference frame of
    # the palms-down push motion, GROUNDED (feet on the floor via the frame's own pelvis
    # height + pitch/roll) and PINNED to the cart (root XY + yaw kept from the fixed
    # placement). Like the steering recipe's RSI, except steering (no scene object) also
    # takes the root world XY + yaw from the reference; here the trolley is fixed, so those
    # stay pinned to the cart. This gives the AMP disc genuine walking legs+torso to reward
    # (breaking the standing-agent saturation) while the baked-in grip arms keep palms down.
    lower_body_rsi: bool = True
    # Per-env probability of receiving full-body RSI at reset. Remaining envs spawn from the
    # deterministic grounded palms-down grip stance (the task/deployment start), so
    # some envs always start from the on-task pose.
    lower_body_rsi_prob: float = 0.2

    # Alternative RSI mode (steering-style, see CartPushingControl._apply_init_pose): instead
    # of pinning the robot's XY+yaw to the cart and re-yawing the reference, spawn the robot at
    # its FULL, UNMODIFIED reference pose (root pose + all dofs + velocities, grounded) and MOVE
    # THE TROLLEY so the init robot<->cart relative transform is preserved (planar; the cart
    # stays upright on the floor). All resetting envs are RSI'd. Mutually exclusive with the
    # pinned full-body RSI above (takes precedence when True).
    rsi_move_cart: bool = False

    # Spawn-stability shaping for the rsi_move_cart RSI (both no-ops at their defaults):
    #   rsi_vel_scale scales the reference root+joint velocities copied into the spawn.
    #   1.0 = full walking momentum; a fresh policy spawned mid-stride with full forward
    #   momentum WHILE its arms are locked forward on the cart topples before it can
    #   balance, so a lower value (e.g. 0.0) gives a calmer, catchable spawn. The disc
    #   history is still seeded from the FULL-velocity reference, so the style target is
    #   unchanged -- only the robot's initial momentum is damped.
    rsi_vel_scale: float = 1.0
    #   rsi_pad_prob forces that fraction of envs onto the near-standing PAD motion
    #   (motion 0, whose early frames are the standing grip stance) for an easy-spawn mix
    #   alongside the harder mid-stride walking frames.
    rsi_pad_prob: float = 0.0


class CartPushingControl(SteeringControl):
    """Steering control with trolley-frame velocity targets and fixed init pose."""

    def __init__(self, config: CartPushingControlConfig, env: "BaseEnv"):
        super().__init__(config, env)
        self.config: CartPushingControlConfig = config

        self._tar_dir_trolley = torch.zeros(self.env.num_envs, 2, device=self.env.device, dtype=torch.float)
        self._tar_dir_trolley[..., 0] = 1.0

        self._tar_face_dir_trolley = torch.zeros(self.env.num_envs, 2, device=self.env.device, dtype=torch.float)
        self._tar_face_dir_trolley[..., 0] = 1.0

        self._prev_trolley_pos = torch.zeros(self.env.num_envs, 3, device=self.env.device, dtype=torch.float)
        self._curr_trolley_pos = torch.zeros(self.env.num_envs, 3, device=self.env.device, dtype=torch.float)
        self._trolley_rot = torch.zeros(self.env.num_envs, 4, device=self.env.device, dtype=torch.float)
        self._trolley_rot[..., 3] = 1.0

        self._trolley_lin_vel = torch.zeros(self.env.num_envs, 3, device=self.env.device, dtype=torch.float)
        self._trolley_ang_vel = torch.zeros(self.env.num_envs, 3, device=self.env.device, dtype=torch.float)

        self._init_pose: Optional[dict] = None

        # Grip/hand debug-marker visualization (owned by this control, not the env).
        self._scene_grip_keypoints = resolve_scene_grip_keypoints(self.env.scene_lib, self.config.object_index)
        self._hand_marker_body_indices = self._resolve_hand_marker_body_indices()

        # Wrist orientation snapshot taken at reset (the robot spawns palms-down), used
        # as the maintain-this-orientation target for the palm-down reward. Captured
        # from the SIMULATOR (correct convention) rather than the offline-baked
        # target_wrist_rot, which was computed with a different FK library and does not
        # match the sim's palms-down orientation. Wrist bodies come from the init pose.
        _init_pose = self._load_init_pose()
        _wrist_names = _init_pose.get("target_wrist_body_names", None)
        if _wrist_names is not None:
            # Resolve BY NAME against the live robot so these match the ids the reward
            # indexes (also name-resolved) and the simulator's body ordering.
            _body_names = self.env.robot_config.kinematic_info.body_names
            self._wrist_body_ids = torch.as_tensor(
                [_body_names.index(n) for n in _wrist_names], device=self.env.device, dtype=torch.long
            )
            _k = self._wrist_body_ids.numel()
        else:
            self._wrist_body_ids = None
            _k = 1
        self._init_wrist_rot = torch.zeros(self.env.num_envs, _k, 4, device=self.env.device, dtype=torch.float)
        self._init_wrist_rot[..., 3] = 1.0

    def _load_init_pose(self) -> dict:
        if self._init_pose is None:
            pose_path = Path(self.config.init_pose_file)
            if not pose_path.is_file():
                raise FileNotFoundError(
                    f"Cart pushing init pose not found at {pose_path}. "
                    "Run: python data/scripts/extract_cart_pushing_init_pose.py"
                )
            self._init_pose = torch.load(pose_path, map_location="cpu", weights_only=False)
        return self._init_pose

    def _get_trolley_state(self, env_ids: Optional[Tensor] = None):
        object_state = self.env.simulator.get_object_root_state(env_ids)
        obj_idx = self.config.object_index
        pos = object_state.root_pos[:, obj_idx]
        rot = object_state.root_rot[:, obj_idx]
        lin_vel = object_state.root_vel[:, obj_idx]
        ang_vel = object_state.root_ang_vel[:, obj_idx]
        return pos, rot, lin_vel, ang_vel

    def _trolley_dir_to_world(self, tar_dir_trolley: Tensor, trolley_rot: Tensor) -> Tensor:
        tar_dir3d = torch.cat([tar_dir_trolley, torch.zeros_like(tar_dir_trolley[..., 0:1])], dim=-1)
        heading_rot = rotations.calc_heading_quat(trolley_rot, w_last=True)
        heading_rot = torch.nn.functional.normalize(heading_rot, dim=-1)
        world_dir = rotations.quat_rotate(heading_rot, tar_dir3d, w_last=True)
        return world_dir[..., 0:2]

    def _apply_init_pose(self, env_ids: Tensor):
        init_pose = self._load_init_pose()
        n = len(env_ids)
        device = self.env.device

        reset_state = ResetState(
            root_pos=init_pose["root_pos"].to(device).unsqueeze(0).expand(n, -1).clone(),
            root_rot=init_pose["root_rot"].to(device).unsqueeze(0).expand(n, -1).clone(),
            root_vel=torch.zeros(n, 3, device=device),
            root_ang_vel=torch.zeros(n, 3, device=device),
            dof_pos=init_pose["dof_pos"].to(device).unsqueeze(0).expand(n, -1).clone(),
            dof_vel=torch.zeros(n, init_pose["dof_pos"].numel(), device=device),
            state_conversion=StateConversion.COMMON,
        )
        reset_state.root_pos += self.env.respawn_root_offset[env_ids]
        new_object_states = None

        # Envs that get seeded from a reference walking frame -- recorded so the disc
        # history can be filled with the GENUINE multi-frame reference sequence below
        # (rather than a single frozen frame). rsi_local holds LOCAL indices into env_ids.
        rsi_local: Optional[Tensor] = None
        rsi_motion_ids: Optional[Tensor] = None
        rsi_motion_times: Optional[Tensor] = None

        if self.config.rsi_move_cart and self.env.motion_lib is not None and self.env.motion_lib.num_motions() > 0:
            # Steering-style FULL RSI: spawn the robot at its UNMODIFIED reference pose (root
            # pose + all dofs + velocities, grounded via the frame's own pelvis height) and
            # MOVE THE TROLLEY so the init robot<->cart relative transform is preserved
            # (planar; cart stays upright on the floor). Unlike steering (no scene object) we
            # relocate the cart, not the robot -- so the robot's reference state is untouched
            # (full disc fidelity). The palms-down grip arms are baked into the motion, so the
            # hands stay in the grip pose. All resetting envs are RSI'd.
            ml = self.env.motion_lib
            # Init robot<->cart RELATIVE planar transform (deterministic placement vs current
            # trolley pose): cart offset expressed in the robot's heading frame + relative yaw.
            trolley_pos, trolley_rot, _, _ = self._get_trolley_state(env_ids)
            r0_head = rotations.calc_heading_quat(reset_state.root_rot, w_last=True)
            off_world = torch.zeros(n, 3, device=device)
            off_world[:, :2] = trolley_pos[:, :2] - reset_state.root_pos[:, :2]
            off_robot = rotations.quat_rotate_inverse(r0_head, off_world, w_last=True)
            rel_head = rotations.quat_mul(
                rotations.quat_conjugate(r0_head, w_last=True),
                rotations.calc_heading_quat(trolley_rot, w_last=True),
                w_last=True,
            )
            # Full reference frame for every env. Sample motions BY WEIGHT (multinomial over
            # motion_weights) -- matching steering's engine RSI AND the AMP disc reference --
            # so the pad motion (grip stance/transition, ~20% weight) is spawned ~20% of the
            # time instead of ~1/N under uniform sampling.
            motion_ids = torch.multinomial(ml.motion_weights, n, replacement=True)
            motion_times = torch.rand(n, device=device) * ml.get_motion_length(motion_ids)
            # Bias a fraction of envs onto the near-standing PAD motion (motion 0) for an
            # easy, catchable spawn (its early frames are the standing grip stance), mixed
            # with the harder mid-stride walking frames.
            if self.config.rsi_pad_prob > 0.0:
                pad_mask = torch.rand(n, device=device) < self.config.rsi_pad_prob
                motion_ids = torch.where(pad_mask, torch.zeros_like(motion_ids), motion_ids)
                motion_times = torch.where(
                    pad_mask, torch.rand(n, device=device) * ml.get_motion_length(motion_ids), motion_times
                )
            ref = ml.get_motion_state(motion_ids, motion_times)
            # All resetting envs are RSI'd from a walking frame; seed their disc history
            # from the same sampled (motion_ids, motion_times) below.
            rsi_local = torch.arange(n, device=device)
            rsi_motion_ids = motion_ids
            rsi_motion_times = motion_times
            init_root_z = float(init_pose["root_pos"][2])
            # Damp the spawn momentum (root + joints) by rsi_vel_scale so a fresh policy can
            # catch its balance; the disc history (seeded below) still uses the FULL-velocity
            # reference, so the style target is unchanged.
            vel_scale = self.config.rsi_vel_scale
            reset_state.dof_pos[:] = ref.dof_pos.to(device, reset_state.dof_pos.dtype)
            reset_state.dof_vel[:] = ref.dof_vel.to(device, reset_state.dof_vel.dtype) * vel_scale
            reset_state.root_rot[:] = ref.root_rot.to(device, reset_state.root_rot.dtype)
            reset_state.root_vel[:] = ref.root_vel.to(device, reset_state.root_vel.dtype) * vel_scale
            reset_state.root_ang_vel[:] = ref.root_ang_vel.to(device, reset_state.root_ang_vel.dtype) * vel_scale
            # Grounded height (frame's own pelvis height); keep the init XY placement.
            reset_state.root_pos[:, 2] += ref.root_pos[:, 2].to(device, reset_state.root_pos.dtype) - init_root_z
            # Trolley follows the robot's new heading, preserving the relative planar transform;
            # keep its floor height and stay upright (heading-only rotation).
            r1_head = rotations.calc_heading_quat(reset_state.root_rot, w_last=True)
            new_off = rotations.quat_rotate(r1_head, off_robot, w_last=True)
            obj = self.env.simulator.get_object_root_state(env_ids)
            oi = self.config.object_index
            cart_pos = trolley_pos.clone()
            cart_pos[:, :2] = reset_state.root_pos[:, :2] + new_off[:, :2]
            obj.root_pos[:, oi] = cart_pos
            obj.root_rot[:, oi] = rotations.quat_mul(r1_head, rel_head, w_last=True)
            obj.root_vel[:, oi] = 0.0
            obj.root_ang_vel[:, oi] = 0.0
            new_object_states = obj

        elif self.config.lower_body_rsi and self.env.motion_lib is not None and self.env.motion_lib.num_motions() > 0:
            # Full-body RSI GROUNDED and PINNED to the cart (the default mode). Replace the
            # ENTIRE pose (all dofs + dof velocities) with a random reference frame for a
            # fraction (lower_body_rsi_prob) of envs; keep the reference HEIGHT + pitch + roll
            # (feet grounded) but re-place XY + re-yaw to the fixed cart-facing placement.
            rsi_gate = torch.rand(n, device=device) < self.config.lower_body_rsi_prob
            rsi_local = rsi_gate.nonzero(as_tuple=False).flatten()
            if rsi_local.numel() > 0:
                k = rsi_local.numel()
                ml = self.env.motion_lib
                # Sample BY WEIGHT (like steering's engine RSI + the disc reference).
                motion_ids = torch.multinomial(ml.motion_weights, k, replacement=True)
                motion_times = torch.rand(k, device=device) * ml.get_motion_length(motion_ids)
                ref = ml.get_motion_state(motion_ids, motion_times)
                # These envs are seeded from a walking frame -> seed their disc history
                # from the same sampled frames below. The remaining envs keep the static
                # grip stance, for which a single-frame (frozen) history is correct.
                rsi_motion_ids = motion_ids
                rsi_motion_times = motion_times
                reset_state.dof_pos[rsi_local] = ref.dof_pos.to(device, reset_state.dof_pos.dtype)
                reset_state.dof_vel[rsi_local] = ref.dof_vel.to(device, reset_state.dof_vel.dtype)
                init_root_z = float(init_pose["root_pos"][2])
                reset_state.root_pos[rsi_local, 2] += (
                    ref.root_pos[:, 2].to(device, reset_state.root_pos.dtype) - init_root_z
                )
                ref_rot = ref.root_rot.to(device, reset_state.root_rot.dtype)
                anchor_head = rotations.calc_heading_quat(reset_state.root_rot[rsi_local], w_last=True)
                ref_head_inv = rotations.calc_heading_quat_inv(ref_rot, w_last=True)
                deyaw = rotations.quat_mul(anchor_head, ref_head_inv, w_last=True)
                reset_state.root_rot[rsi_local] = rotations.quat_mul(deyaw, ref_rot, w_last=True)

        self.env.simulator.reset_envs(reset_state, new_object_states=new_object_states, env_ids=env_ids)

        if self.env.state_history is not None:
            current_state = self.env.simulator.get_robot_state()
            ground_heights = self.env.terrain.get_ground_heights(current_state.rigid_body_pos[env_ids, 0]).squeeze(-1)
            body_contacts = current_state.rigid_body_contacts[env_ids][:, self.env.contact_body_ids].bool()
            # Single-frame seed for all resetting envs. Correct for envs that spawn at the
            # STATIC grip stance (no reference frame). For RSI'd (walking-frame) envs this is
            # overwritten below with a genuine multi-frame reference sequence.
            self.env.state_history.reset_from_single_state(
                env_ids=env_ids,
                rigid_body_pos=current_state.rigid_body_pos[env_ids],
                rigid_body_rot=current_state.rigid_body_rot[env_ids],
                rigid_body_vel=current_state.rigid_body_vel[env_ids],
                rigid_body_ang_vel=current_state.rigid_body_ang_vel[env_ids],
                dof_pos=current_state.dof_pos[env_ids],
                dof_vel=current_state.dof_vel[env_ids],
                ground_heights=ground_heights,
                body_contacts=body_contacts,
            )
            # For envs seeded from a reference walking frame, replace the frozen single-frame
            # history with the GENUINE multi-frame reference sequence (t, t-dt, ..., t-N*dt).
            # Otherwise the disc's historical obs is a positionally-static pose (all frames
            # identical), trivially separable from the moving expert stream -> the AMP
            # discriminator saturates instantly and the style reward collapses. Mirrors
            # BaseEnv._reset_state_history's reference-reset branch.
            if rsi_local is not None and rsi_local.numel() > 0 and rsi_motion_ids is not None:
                self._seed_disc_history_from_motion(env_ids[rsi_local], rsi_motion_ids, rsi_motion_times)

    def _seed_disc_history_from_motion(self, env_ids: Tensor, motion_ids: Tensor, motion_times: Tensor) -> None:
        """Fill the state-history buffer for ``env_ids`` with the genuine multi-frame
        reference sequence (t, t-dt, ..., t-N*dt) from the motion lib.

        The AMP discriminator reads a multi-horizon historical stream; if the history is a
        single frozen frame (as ``reset_from_single_state`` produces) it never matches the
        moving expert reference and the disc saturates. The disc obs is root-local,
        heading-invariant and lower-body-masked, so the raw (un-relocated) reference frames
        are exactly the expert stream -- no re-placement is needed. Mirrors
        ``BaseEnv._reset_state_history`` (protomotions/envs/base_env/env.py).
        """
        sh = self.env.state_history
        device = self.env.device
        num = len(env_ids)
        buffer_size = sh.num_history_steps + 1

        # Index 0 = current (t), index 1..N = history (t-dt, ..., t-N*dt).
        time_offsets = -self.env.dt * torch.arange(buffer_size, device=device)
        expanded_ids = motion_ids.unsqueeze(1).expand(-1, buffer_size)
        expanded_times = motion_times.unsqueeze(1) + time_offsets.unsqueeze(0)
        motion_lengths = self.env.motion_lib.motion_lengths[motion_ids]
        expanded_times = expanded_times.clamp(min=0.0)
        expanded_times = torch.min(expanded_times, motion_lengths.unsqueeze(1).expand(-1, buffer_size))

        hist = self.env.motion_lib.get_motion_state(expanded_ids.reshape(-1), expanded_times.reshape(-1))

        # Motion library data is recorded on flat terrain (height = 0).
        ground_heights = torch.zeros(num, buffer_size, device=device)
        if hist.rigid_body_contacts is not None:
            flat_contacts = hist.rigid_body_contacts[:, self.env.contact_body_ids].bool()
            body_contacts = flat_contacts.view(num, buffer_size, -1)
        else:
            body_contacts = torch.zeros(
                num, buffer_size, len(self.env.contact_body_ids), dtype=torch.bool, device=device
            )

        sh.reset_from_states(
            env_ids=env_ids,
            rigid_body_pos=hist.rigid_body_pos.view(num, buffer_size, -1, 3),
            rigid_body_rot=hist.rigid_body_rot.view(num, buffer_size, -1, 4),
            rigid_body_vel=hist.rigid_body_vel.view(num, buffer_size, -1, 3),
            rigid_body_ang_vel=hist.rigid_body_ang_vel.view(num, buffer_size, -1, 3),
            dof_pos=hist.dof_pos.view(num, buffer_size, -1),
            dof_vel=hist.dof_vel.view(num, buffer_size, -1),
            ground_heights=ground_heights,
            body_contacts=body_contacts,
            actions=None,
        )

    def _resample_task(self, env_ids: Tensor, trolley_rot: Tensor):
        n = len(env_ids)
        device = self.env.device

        # Push straight AHEAD: sample the target direction within a narrow +-cone
        # centered on the pelvis-forward axis (heading_center_offset, expressed in the
        # trolley frame) instead of the trolley's own +X axis, so the policy pushes
        # the cart forward relative to the robot; only speed + a small jitter vary.
        dir_theta = self.config.heading_center_offset + self.config.heading_offset_max * (
            2 * torch.rand(n, device=device) - 1.0
        )

        rand_probs = torch.ones(n, device=device) * self.config.random_heading_probability
        use_random = torch.bernoulli(rand_probs).bool()

        rand_tar_speed = (self.config.tar_speed_max - self.config.tar_speed_min) * torch.rand(
            n, device=device
        ) + self.config.tar_speed_min

        speed_delta = (
            2 * self.config.standard_speed_change * torch.rand(n, device=device) - self.config.standard_speed_change
        )
        inc_tar_speed = torch.clamp(
            speed_delta + self._tar_speed[env_ids],
            min=self.config.tar_speed_min,
            max=self.config.tar_speed_max,
        )

        tar_speed = torch.where(use_random, rand_tar_speed, inc_tar_speed)

        tar_dir_trolley = torch.stack([torch.cos(dir_theta), torch.sin(dir_theta)], dim=-1)
        tar_dir = self._trolley_dir_to_world(tar_dir_trolley, trolley_rot)

        change_steps = torch.randint(
            low=self.config.heading_change_steps_min,
            high=self.config.heading_change_steps_max,
            size=(n,),
            device=device,
            dtype=torch.int64,
        )

        stop_probs = torch.ones(n, device=device) * self.config.stop_probability
        should_stop = torch.bernoulli(stop_probs)

        if self.config.enable_rand_facing:
            face_theta = 2 * np.pi * torch.rand(n, device=device) - np.pi
        else:
            face_theta = dir_theta
        tar_face_dir_trolley = torch.stack([torch.cos(face_theta), torch.sin(face_theta)], dim=-1)
        tar_face_dir = self._trolley_dir_to_world(tar_face_dir_trolley, trolley_rot)

        self._tar_speed[env_ids] = tar_speed * (1.0 - should_stop)
        self._tar_dir_theta[env_ids] = dir_theta
        self._tar_dir_trolley[env_ids] = tar_dir_trolley
        self._tar_dir[env_ids] = tar_dir
        self._tar_face_dir_trolley[env_ids] = tar_face_dir_trolley
        self._tar_face_dir[env_ids] = tar_face_dir
        self._heading_change_steps[env_ids] = self.env.progress_buf[env_ids] + change_steps

    def reset(self, env_ids: Tensor):
        if len(env_ids) == 0:
            return

        self._apply_init_pose(env_ids)

        # Snapshot the (palms-down) wrist orientation as spawned, in the sim's own
        # convention, so the palm-down reward maintains exactly this orientation.
        if self._wrist_body_ids is not None:
            wrist_rot = self.env.simulator.get_robot_state().rigid_body_rot[env_ids][:, self._wrist_body_ids]
            self._init_wrist_rot[env_ids] = wrist_rot

        trolley_pos, trolley_rot, trolley_lin_vel, trolley_ang_vel = self._get_trolley_state(env_ids)
        self._prev_trolley_pos[env_ids] = trolley_pos
        self._curr_trolley_pos[env_ids] = trolley_pos
        self._trolley_rot[env_ids] = trolley_rot
        self._trolley_lin_vel[env_ids] = trolley_lin_vel
        self._trolley_ang_vel[env_ids] = trolley_ang_vel

        self._resample_task(env_ids, trolley_rot)

        root_pos = self.env.simulator.get_root_state().root_pos[env_ids]
        self._prev_root_pos[env_ids] = root_pos
        self._curr_root_pos[env_ids] = root_pos

    def step(self):
        self._prev_trolley_pos[:] = self._curr_trolley_pos
        trolley_pos, trolley_rot, trolley_lin_vel, trolley_ang_vel = self._get_trolley_state()
        self._curr_trolley_pos[:] = trolley_pos
        self._trolley_rot[:] = trolley_rot
        self._trolley_lin_vel[:] = trolley_lin_vel
        self._trolley_ang_vel[:] = trolley_ang_vel

        self._prev_root_pos[:] = self._curr_root_pos
        self._curr_root_pos[:] = self.env.simulator.get_root_state().root_pos

        reset_task_mask = self.env.progress_buf >= self._heading_change_steps
        env_ids = reset_task_mask.nonzero(as_tuple=False).flatten()
        if len(env_ids) > 0:
            self._resample_task(env_ids, self._trolley_rot[env_ids])

    def populate_context(self, ctx: EnvContext) -> None:
        ctx.cart_pushing = CartPushingContext(
            tar_dir=self._tar_dir,
            tar_dir_trolley=self._tar_dir_trolley,
            tar_dir_theta=self._tar_dir_theta,
            tar_speed=self._tar_speed,
            tar_face_dir=self._tar_face_dir,
            tar_face_dir_trolley=self._tar_face_dir_trolley,
            prev_trolley_pos=self._prev_trolley_pos,
            trolley_pos=self._curr_trolley_pos,
            trolley_rot=self._trolley_rot,
            trolley_lin_vel=self._trolley_lin_vel,
            trolley_ang_vel=self._trolley_ang_vel,
            init_wrist_rot=self._init_wrist_rot,
        )

    def _resolve_hand_marker_body_indices(self):
        """Return (left_hand_idx, right_hand_idx) for marker visualization, or None."""
        body_names = self.env.robot_config.kinematic_info.body_names
        try:
            return (
                body_names.index("left_rubber_hand"),
                body_names.index("right_rubber_hand"),
            )
        except ValueError:
            return None

    def create_visualization_markers(self, headless: bool):
        """Steering arrows (from SteeringControl) plus grip/hand debug spheres."""
        markers = super().create_visualization_markers(headless)
        if headless or self._scene_grip_keypoints is None:
            return markers

        grip_colors = {
            "grip_left": (0.1, 0.9, 0.1),
            "grip_right": (0.1, 0.4, 0.95),
            "grip_center": (0.95, 0.85, 0.1),
        }
        for grip_name, color in grip_colors.items():
            if grip_name in self._scene_grip_keypoints:
                markers[f"{grip_name}_markers"] = VisualizationMarkerConfig(
                    type="sphere",
                    color=color,
                    markers=[MarkerConfig(size="regular")],
                )
        if self._hand_marker_body_indices is not None:
            markers["left_hand_markers"] = VisualizationMarkerConfig(
                type="sphere",
                color=(1.0, 0.2, 0.2),
                markers=[MarkerConfig(size="regular")],
            )
            markers["right_hand_markers"] = VisualizationMarkerConfig(
                type="sphere",
                color=(1.0, 0.5, 0.0),
                markers=[MarkerConfig(size="regular")],
            )
        return markers

    def get_markers_state(self):
        if self.env.simulator.headless:
            return {}

        trolley_pos = self._curr_trolley_pos
        heading_axis = torch.zeros_like(trolley_pos)
        heading_axis[..., -1] = 1.0

        movement_marker_pos = trolley_pos.clone()
        movement_marker_pos[..., 0:2] += self._tar_dir

        movement_theta = torch.atan2(self._tar_dir[..., 1], self._tar_dir[..., 0])
        movement_rot = rotations.quat_from_angle_axis(movement_theta, heading_axis, True)

        facing_marker_pos = trolley_pos.clone()
        facing_marker_pos[..., 0:2] += self._tar_face_dir

        facing_theta = torch.atan2(self._tar_face_dir[..., 1], self._tar_face_dir[..., 0])
        facing_rot = rotations.quat_from_angle_axis(facing_theta, heading_axis, True)

        marker_states = {
            "movement_markers": MarkerState(
                translation=movement_marker_pos.view(self.env.num_envs, -1, 3),
                orientation=movement_rot.view(self.env.num_envs, -1, 4),
            ),
            "facing_markers": MarkerState(
                translation=facing_marker_pos.view(self.env.num_envs, -1, 3),
                orientation=facing_rot.view(self.env.num_envs, -1, 4),
            ),
        }

        if self._scene_grip_keypoints is not None:
            identity_rot = torch.zeros(self.env.num_envs, 1, 4, device=self.env.device, dtype=torch.float)
            identity_rot[..., 3] = 1.0
            # Reuse the trolley pose cached each step() rather than re-querying the sim.
            world_grips = grip_keypoints_to_world(
                self._curr_trolley_pos,
                self._trolley_rot,
                self._scene_grip_keypoints,
                w_last=True,
            )
            for grip_name, world_pos in world_grips.items():
                marker_states[f"{grip_name}_markers"] = MarkerState(
                    translation=world_pos.view(self.env.num_envs, 1, 3),
                    orientation=identity_rot.clone(),
                )
            if self._hand_marker_body_indices is not None:
                left_idx, right_idx = self._hand_marker_body_indices
                rbp = self.env.simulator.get_robot_state().rigid_body_pos
                marker_states["left_hand_markers"] = MarkerState(
                    translation=rbp[:, left_idx].view(self.env.num_envs, 1, 3),
                    orientation=identity_rot.clone(),
                )
                marker_states["right_hand_markers"] = MarkerState(
                    translation=rbp[:, right_idx].view(self.env.num_envs, 1, 3),
                    orientation=identity_rot.clone(),
                )
        return marker_states
