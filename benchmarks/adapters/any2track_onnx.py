"""Drive Any2Track's released generalist ONNX policy from our environment.

Any2Track (OpenTrack) ships the generalist student as one ONNX graph -- a flat observation
in, 29 tanh-bounded residuals out -- plus the ``config.json`` that says what the input
vector is made of. This module's whole job is filling that vector correctly;
:mod:`any2track_contract` holds the term semantics and is the file to read first.

Four things are easy to get subtly wrong and are therefore done in one place here:

* **The reference leads the state by one control step.** The training env advances the
  trajectory handler after initializing the robot and again after each physics step, so the
  reference in the observation is the one the action is a residual FROM, and it is the
  frame after the robot's current one. See ``REFERENCE_LOOKAHEAD_STEPS``.
* **The action is an absolute joint target, not a residual we can hand back raw.** Its base
  is the reference pose, which changes every step, so unlike TWIST2 the environment cannot
  reconstruct it from a fixed offset. The adapter adds the reference itself and the driver
  sets the env's offset to zero and its scale to one.
* **``last_motor_targets`` is the previous absolute target in radians** -- not the network
  output, and initialized on reset to the robot's own joint angles rather than zero.
* **The four foot heights are sites, not bodies.** Two sit at the ankle-roll origin and two
  0.13 m forward of it, so a heel and a toe height per foot; our robot has no sites, so they
  are reconstructed from the reference ankle-roll pose.

The graph's batch dimension is dynamic, so this runs at whatever ``--num-envs`` the
evaluator is given. (Its declared output shape says batch 1 -- onnxruntime prints a shape
warning and returns the correct full batch.)
"""

import json
from pathlib import Path
from typing import Dict, List, Sequence

import numpy as np
import onnxruntime as ort
import torch
from protomotions.utils.rotations import quat_mul, quat_rotate, quat_rotate_inverse
from torch import Tensor

from . import any2track_actuators as actuators
from . import any2track_contract as contract
from .base import PolicyAdapter


class Any2TrackOnnxAdapter(PolicyAdapter):
    """Any2Track as a policy our evaluation harness can step."""

    def __init__(
        self,
        checkpoint: Path,
        env,
        num_envs: int,
        dof_names: Sequence[str],
        device: torch.device,
        reference_lookahead_steps: int = contract.REFERENCE_LOOKAHEAD_STEPS,
        braced_goal: bool = False,
    ):
        """
        Args:
            checkpoint: ``model.onnx``, or the directory holding it and its ``config.json``.
            env: The environment, for its motion library, body names and reference timing.
            num_envs: Environments to buffer per-env state for.
            dof_names: Our robot's joint names, for the ordering assertion.
            device: Where the buffers live.
            reference_lookahead_steps: Control steps the observed reference leads the robot
                state by. 1 reproduces the training env; 0 is an ablation.
            braced_goal: Apply the force-adjusted (braced) reference instead of the raw clip.
                Required for a matched force-exertion comparison; wrong for anything else.
        """
        self._device = device
        self._env = env
        self._num_envs = num_envs
        self._our_dof_names = list(dof_names)
        self._check_dof_order()

        onnx_path, config_path = contract.resolve_checkpoint(checkpoint)
        self._read_config(config_path)
        self._name = f"any2track_{onnx_path.parent.name}"
        self._lookahead = reference_lookahead_steps
        self._braced_goal = bool(braced_goal)

        providers = [p for p in ("CUDAExecutionProvider", "CPUExecutionProvider") if p in ort.get_available_providers()]
        self._session = ort.InferenceSession(str(onnx_path), providers=providers)
        self._input_name = self._session.get_inputs()[0].name
        contract.check_layout(self._obs_keys, self._session.get_inputs()[0].shape[-1])

        self._default_dof_pos = torch.tensor(actuators.DEFAULT_JOINT_POS, dtype=torch.float32, device=device)
        self._gravity = torch.tensor([0.0, 0.0, -1.0], device=device).expand(num_envs, 3).contiguous()
        self._foot_body_ids, self._foot_offsets = self._resolve_foot_sites()

        self._last_motor_targets = torch.zeros(num_envs, contract.ACTION_DIM, device=device)
        # Envs that have not stepped since their reset still need last_motor_targets seeded
        # from their spawn pose, which is only known once we see the first context.
        self._needs_seed = torch.ones(num_envs, dtype=torch.bool, device=device)
        self._reference_timing_checked = False
        self._foot_height_checked = False

    def _check_dof_order(self) -> None:
        """A wrong joint order still walks, so refuse to run rather than trust it."""
        if self._our_dof_names != contract.DOF_NAMES:
            mismatched = [
                f"{i}: ours={a!r} any2track={b!r}"
                for i, (a, b) in enumerate(zip(self._our_dof_names, contract.DOF_NAMES))
                if a != b
            ]
            raise ValueError(
                "Any2Track's joint order does not match our robot config's, so every "
                "joint-indexed term would be scrambled:\n  " + "\n  ".join(mismatched)
            )

    def _read_config(self, config_path: Path) -> None:
        """Take the observation layout and the plant constants from the checkpoint itself.

        ``obs_keys`` is a per-checkpoint list, not a property of the release, so it is read
        rather than assumed -- and everything read here that the adapter depends on being a
        particular value is checked, not just recorded.
        """
        env_config = json.loads(config_path.read_text())["env_config"]
        self._obs_keys: List[str] = list(env_config["obs_keys"])
        scales = env_config["obs_scales_config"]
        self._joint_vel_scale = float(scales["joint_vel"])
        self._dif_joint_vel_scale = float(scales["dif_joint_vel"])
        self._action_scale = float(env_config["action_scale"])
        self._control_dt = float(env_config["ctrl_dt"])

        if not env_config.get("student_use_residual_action", True):
            raise ValueError(
                "this checkpoint decodes actions absolutely (student_use_residual_action "
                "false); the driver's action map assumes the reference-residual decoding."
            )
        if env_config.get("history_len", 0) != 0:
            raise ValueError(
                f"this checkpoint stacks {env_config['history_len']} past observations onto "
                "its input; this adapter builds the single-frame vector only."
            )
        if tuple(self._obs_keys) != contract.GENERALIST_V2_OBS_KEYS:
            print(
                f"note: {config_path.parent.name} uses observation terms "
                f"{self._obs_keys}, not the released generalist v2 list."
            )

    def _resolve_foot_sites(self):
        """Body index and local offset for each of the four reference foot sites."""
        body_names = list(self._env.robot_config.kinematic_info.body_names)
        ids, offsets = [], []
        for body, offset in contract.FOOT_SITES:
            if body not in body_names:
                raise ValueError(f"our robot has no body {body!r}, so the foot sites cannot be reconstructed")
            ids.append(body_names.index(body))
            offsets.append(offset)
        return (
            torch.tensor(ids, dtype=torch.long, device=self._device),
            torch.tensor(offsets, dtype=torch.float32, device=self._device),
        )

    @property
    def name(self) -> str:
        return self._name

    @property
    def dof_names(self) -> Sequence[str]:
        return self._our_dof_names

    @property
    def control_dt(self) -> float:
        return self._control_dt

    def reset(self, env_ids: Tensor) -> None:
        """Drop per-env state so nothing spans a clip boundary; reseed on the next step."""
        self._last_motor_targets[env_ids] = 0.0
        self._needs_seed[env_ids] = True

    def _reference(self, steps_ahead: int):
        """The reference motion state ``steps_ahead`` control steps into the clip.

        Sampling is clamped to the clip's final frame rather than wrapped, so a reference
        that runs out holds its last pose instead of teleporting to the start.
        """
        manager = self._env.motion_manager
        motion_ids = manager.motion_ids
        lengths = self._env.motion_lib.get_motion_length(motion_ids)
        times = torch.clamp(manager.motion_times + steps_ahead * self._env.dt, max=lengths)
        return self._env.motion_lib.get_motion_state(motion_ids, times)

    def _apply_brace(self, state):
        """Turn the raw clip reference into the force-adjusted one the env publishes.

        In exertion mode the whole-body IK reconfigures the reference each step to carry the
        commanded reaction, and our own policy receives that reconfiguration as its goal. A
        tracker fed the raw clip is being asked to push without being told to brace, which is
        a different and harder task -- so for a matched comparison Any2Track gets the same
        adjusted reference, in the channels its observation has for it: the joint difference
        term, root attitude and root height. It also moves the action offset, since this
        release decodes to ``reference.dof_pos + residual``.

        The foot poses are deliberately left on the raw clip: the brace leans the torso and
        reconfigures the legs UNDER PLANTED FEET, so ``ref_feet_height`` is unchanged by it.
        Reference velocities are left alone too -- the brace is quasi-static, the same
        assumption the goal builder makes over its lookahead horizon.
        """
        hand_force = getattr(self._env.context, "hand_force", None)
        if hand_force is None:
            raise ValueError("--braced-goal needs a hand_force control component; this config has none.")
        delta = hand_force.dof_priv_delta
        if delta is not None:
            state.dof_pos = state.dof_pos + delta
        rot_delta = hand_force.xpriv_anchor_rot_delta
        if rot_delta is not None:
            # x_priv_anchor = ref_anchor * R, a torso-local bend, so right-multiply. Applied to
            # the pelvis rather than the anchor body: this release's observation has no anchor
            # channel, and over a slow whole-body lean the two rotate together.
            rot = state.rigid_body_rot.clone()
            rot[:, 0] = quat_mul(rot[:, 0], rot_delta, w_last=True)
            state.rigid_body_rot = rot
        pos_delta = hand_force.xpriv_anchor_pos_delta
        if pos_delta is not None:
            pos = state.rigid_body_pos.clone()
            pos[:, 0, 2] = pos[:, 0, 2] + pos_delta[:, 2]
            state.rigid_body_pos = pos
        return state

    def _foot_heights(self, state) -> Tensor:
        """World z of the four foot sites, from a motion state's ankle-roll poses."""
        pos = state.rigid_body_pos[:, self._foot_body_ids]
        rot = state.rigid_body_rot[:, self._foot_body_ids]
        num_envs, num_sites = pos.shape[0], pos.shape[1]
        offsets = self._foot_offsets.unsqueeze(0).expand(num_envs, -1, -1)
        world = pos + quat_rotate(rot.reshape(-1, 4), offsets.reshape(-1, 3), w_last=True).view(num_envs, num_sites, 3)
        return world[..., 2]

    def _terms(self, context, reference) -> Dict[str, Tensor]:
        """Every observation term this release knows how to build, for this step."""
        current = context.current
        root_rot = current.rigid_body_rot[:, 0]
        ref_root_rot = reference.rigid_body_rot[:, 0]
        return {
            "gyro_pelvis": current.root_local_ang_vel * self._joint_vel_scale,
            "gvec_pelvis": quat_rotate_inverse(root_rot, self._gravity, w_last=True),
            "joint_pos": current.dof_pos - self._default_dof_pos,
            "joint_vel": current.dof_vel * self._joint_vel_scale,
            "last_motor_targets": self._last_motor_targets,
            "dif_joint_pos": reference.dof_pos - current.dof_pos,
            "dif_joint_vel": (reference.dof_vel - current.dof_vel) * self._dif_joint_vel_scale,
            "ref_root_height": reference.rigid_body_pos[:, 0, 2:3],
            "ref_feet_height": self._foot_heights(reference),
            "ref_root_linvel": quat_rotate_inverse(ref_root_rot, reference.rigid_body_vel[:, 0], w_last=True)
            * self._joint_vel_scale,
            "ref_root_angvel": quat_rotate_inverse(ref_root_rot, reference.rigid_body_ang_vel[:, 0], w_last=True)
            * self._joint_vel_scale,
            # MuJoCo orders a quaternion w first; ours is w last.
            "ref_root_quat": torch.cat((ref_root_rot[:, 3:4], ref_root_rot[:, :3]), dim=-1),
        }

    def _check_reference_timing(self, context) -> None:
        """Confirm ``motion_times`` is the context's time, not one step past it.

        The reference is sampled from the motion library at ``motion_manager.motion_times``
        while everything else comes from ``context``. If the environment advanced its motion
        clock before handing the context over, the reference would silently lead the robot
        by an extra 20 ms on top of the intended one step -- which degrades tracking without
        ever raising an error. Sampling at offset 0 must reproduce the context's own
        reference state exactly.
        """
        self._reference_timing_checked = True
        mimic_view = getattr(context, "mimic", None)
        if mimic_view is None or getattr(mimic_view, "ref_state", None) is None:
            return
        manager = self._env.motion_manager
        sampled = self._env.motion_lib.get_motion_state(manager.motion_ids, manager.motion_times)
        error = (sampled.dof_pos - mimic_view.ref_state.dof_pos).abs().max().item()
        if error > 1e-4:
            raise ValueError(
                f"sampling the motion library at motion_times disagrees with the context's "
                f"reference state by {error:.4f} rad. The environment's motion clock is not "
                "the context's, so the reference would be offset in time."
            )

    def _check_foot_heights(self, heights: Tensor) -> None:
        """Catch a frame convention error while it still looks like a number.

        The foot sites are reconstructed from OUR robot description, on the assumption that
        its ankle-roll body frame is the one Any2Track's MJCF puts the sites in. A wrong
        frame keeps the numbers finite, so the check is on where the feet TYPICALLY are: the
        median across envs and sites must sit near the ground.

        Extremes deliberately do not gate. Retargeted references really do put a foot above
        1.2 m in a kick and a third of a metre below the floor where the retargeting clips
        through it, so a min/max bound tight enough to catch a frame error also rejects
        clips that are merely ugly.
        """
        self._foot_height_checked = True
        median = heights.median().item()
        extreme = heights.abs().max().item()
        if not -0.2 <= median <= 0.8 or extreme > 5.0:
            raise ValueError(
                f"reference foot-site heights have median {median:.3f} m and reach "
                f"{extreme:.3f} m. Feet do not spend a motion there, so the ankle-roll body "
                "frame is not where the sites were defined and ref_feet_height would be "
                "meaningless."
            )

    def act(self, context) -> Tensor:
        """One policy step: build the vector, run the graph, decode to a joint target."""
        if not self._reference_timing_checked:
            self._check_reference_timing(context)

        # A freshly reset env has no previous target. The training env seeds it with the
        # joint angles the robot spawned at, which -- because episodes start on the
        # reference -- is the reference pose, not zero.
        if self._needs_seed.any():
            self._last_motor_targets = torch.where(
                self._needs_seed.unsqueeze(-1), context.current.dof_pos, self._last_motor_targets
            )
            self._needs_seed[:] = False

        reference = self._reference(self._lookahead)
        if self._braced_goal:
            reference = self._apply_brace(reference)
        terms = self._terms(context, reference)
        if not self._foot_height_checked:
            self._check_foot_heights(terms["ref_feet_height"])

        observation = torch.cat([terms[key] for key in self._obs_keys], dim=-1)
        observation = torch.nan_to_num(observation)

        action = self._run(observation)
        # target = reference joint pose + bounded residual. The env's action config is
        # patched to offset 0 / scale 1 by the driver, so this target passes through.
        target = reference.dof_pos + action * self._action_scale
        self._last_motor_targets = target
        return target

    def _run(self, observation: Tensor) -> Tensor:
        """Run the graph over the whole batch; its batch dimension is dynamic."""
        rows = observation.detach().cpu().numpy().astype(np.float32)
        out = self._session.run(None, {self._input_name: rows})[0]
        return torch.from_numpy(out).to(self._device)
