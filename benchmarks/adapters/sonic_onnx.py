"""Drive SONIC v1.1's released ONNX policy from our environment.

SONIC ships as two ONNX graphs -- an encoder that compresses the motion reference into a
64-dim token, and a decoder that maps that token plus proprioceptive history to a 29-dim
action. Both take a single flat vector, so this module's whole job is filling those vectors
correctly; :mod:`sonic_contract` holds the layout and the term semantics it was transcribed
from, and is the file to read first.

Three conversions are easy to get subtly wrong and are therefore done in one place here:

* **Joint order.** SONIC's vectors are in IsaacLab articulation order, ours is MJCF order.
  Every joint-indexed quantity is permuted on the way in and the action is permuted back.
* **Action decoding.** The decoder emits a residual, not a target:
  ``target = action * action_scale + default_angle``.
* **History direction.** The deploy gatherers fill oldest-frame-first; a reversed buffer
  still produces smooth motion, just consistently late.

The released graphs have a fixed batch dimension of 1 (re-exporting with a dynamic batch
needs SONIC's unreleased ``groot`` package), so envs are evaluated one at a time. Run with
``--num-envs 1``; that is also the setting the SONIC paper used for its own baseline table.
"""

from pathlib import Path
from typing import Sequence

import numpy as np
import onnxruntime as ort
import torch
from protomotions.envs.obs.humanoid import root_projected_gravity
from protomotions.utils.rotations import calc_heading_quat_inv, quat_mul, quaternion_to_matrix
from torch import Tensor

from . import sonic_contract as contract
from .base import PolicyAdapter
from .sonic_torch import SonicTorchPolicy


class SonicOnnxAdapter(PolicyAdapter):
    """SONIC v1.1 as a policy our evaluation harness can step."""

    def __init__(
        self,
        checkpoint_dir: Path,
        env,
        num_envs: int,
        default_dof_pos: Tensor,
        action_scale: Tensor,
        dof_names: Sequence[str],
        device: torch.device,
        braced_goal: bool = False,
        backend: str = "onnx",
    ):
        """
        Args:
            checkpoint_dir: Holds ``model_encoder.onnx`` and ``model_decoder.onnx``. Must be
                the ``sonic_v1_1`` pair -- see the warning in ``sonic_contract``.
            env: The environment, for its motion library and lookahead sampling.
            num_envs: Environments to buffer history for.
            default_dof_pos: Default joint angles ``[29]`` in OUR order; the action residual
                is added to these.
            action_scale: Per-joint ``0.25 * effort_limit / stiffness`` ``[29]``, our order.
            dof_names: Our robot's joint names, for the ordering assertion.
            device: Where the history buffers live.
            braced_goal: Apply the force-adjusted (braced) reference instead of the raw clip.
                Required for a matched force-exertion comparison; wrong for anything else.
            backend: ``"onnx"`` for the shipped graphs, which are fixed at batch 1 and so
                force ``--num-envs 1``; ``"torch"`` for the released PyTorch checkpoint
                rebuilt by ``sonic_torch``, which runs the whole batch at once. The two are
                verified equivalent (bit-identical token, 4e-6 on the action), so the choice
                is wall clock and not policy.
        """
        self._device = device
        self._braced_goal = bool(braced_goal)
        self._env = env
        self._num_envs = num_envs
        self._our_dof_names = list(dof_names)
        if len(self._our_dof_names) != contract.ACTION_DIM:
            raise ValueError(f"expected {contract.ACTION_DIM} joints, got {len(self._our_dof_names)}")

        self._default_dof_pos = default_dof_pos.to(device)
        self._action_scale = action_scale.to(device)
        # contract.OURS_TO_SONIC[j] is the SONIC slot our joint j SCATTERS to. Torch fancy
        # indexing GATHERS -- reorder(v)[k] = v[idx[k]] -- so reordering an ours-ordered vector
        # into SONIC order indexes it with the INVERSE of that scatter map (i.e. SONIC_TO_OURS),
        # and reordering SONIC's output back into our order uses OURS_TO_SONIC.
        self._gather_into_sonic = torch.tensor(contract.SONIC_TO_OURS, device=device, dtype=torch.long)
        self._gather_into_ours = torch.tensor(contract.OURS_TO_SONIC, device=device, dtype=torch.long)

        self._backend = backend
        if backend not in ("onnx", "torch"):
            raise ValueError(f"unknown SONIC backend {backend!r}; expected 'onnx' or 'torch'")
        if backend == "onnx":
            providers = ["CPUExecutionProvider"]
            self._encoder = ort.InferenceSession(str(checkpoint_dir / "model_encoder.onnx"), providers=providers)
            self._decoder = ort.InferenceSession(str(checkpoint_dir / "model_decoder.onnx"), providers=providers)
            self._verify_graph_widths()
            if num_envs > 1:
                print(f"WARNING: the ONNX backend runs {num_envs} envs one graph call at a time")
        else:
            self._policy = SonicTorchPolicy(checkpoint_dir, device)

        frames = contract.HISTORY_FRAMES
        zeros = lambda width: torch.zeros(num_envs, frames, width, device=device)
        self._history = {
            "his_base_angular_velocity_10frame_step1": zeros(3),
            "his_body_joint_positions_10frame_step1": zeros(contract.ACTION_DIM),
            "his_body_joint_velocities_10frame_step1": zeros(contract.ACTION_DIM),
            "his_last_actions_10frame_step1": zeros(contract.ACTION_DIM),
            "his_gravity_dir_10frame_step1": zeros(3),
        }
        self._last_action = torch.zeros(num_envs, contract.ACTION_DIM, device=device)
        # On reset the buffers hold nothing, but all-zero history is not a neutral prior --
        # a zero gravity vector says the robot has no orientation. The deploy state logger is
        # always populated, so the first step after a reset primes every frame with the
        # current state instead.
        self._needs_prime = torch.ones(num_envs, dtype=torch.bool, device=device)

    def _verify_graph_widths(self) -> None:
        """Fail now, loudly, rather than on a shape error deep in a 7000-clip run."""
        for label, session, expected in (
            ("encoder", self._encoder, contract.ENCODER_INPUT_DIM),
            ("decoder", self._decoder, contract.DECODER_INPUT_DIM),
        ):
            width = session.get_inputs()[0].shape[-1]
            if width != expected:
                raise ValueError(
                    f"SONIC {label} ONNX takes {width} inputs but the transcribed layout is "
                    f"{expected}. This is probably the release pair rather than sonic_v1_1."
                )

    @property
    def name(self) -> str:
        return f"sonic_v1_1_{self._backend}"

    @property
    def dof_names(self) -> Sequence[str]:
        return self._our_dof_names

    @property
    def control_dt(self) -> float:
        return contract.CONTROL_DT

    def reset(self, env_ids: Tensor) -> None:
        """Drop history so it never spans a clip boundary; reprime on the next step."""
        for buffer in self._history.values():
            buffer[env_ids] = 0.0
        self._last_action[env_ids] = 0.0
        self._needs_prime[env_ids] = True

    def _push_history(self, key: str, value: Tensor) -> None:
        """Append the newest frame, dropping the oldest. Buffers stay oldest-first."""
        self._history[key] = torch.cat([self._history[key][:, 1:], value.unsqueeze(1)], dim=1)

    def _prime_history(self, key: str, value: Tensor, env_ids: Tensor) -> None:
        """Fill every frame of the given envs with one observation, as if it had been held."""
        self._history[key][env_ids] = value[env_ids].unsqueeze(1).expand(-1, contract.HISTORY_FRAMES, -1)

    def _reference_lookahead(self, env) -> tuple:
        """Reference joint positions, velocities and root rotation over SONIC's lookahead.

        SONIC samples the reference at ``current + i*5`` frames for 10 frames and clamps past
        the clip end, holding the final pose rather than wrapping.
        """
        motion_ids = env.motion_manager.motion_ids
        motion_times = env.motion_manager.motion_times
        lengths = env.motion_lib.get_motion_length(motion_ids)
        step_s = contract.MOTION_STRIDE * env.dt

        dof_pos, dof_vel, root_rot = [], [], []
        for frame in range(contract.MOTION_FRAMES):
            times = torch.clamp(motion_times + frame * step_s, max=lengths)
            state = env.motion_lib.get_motion_state(motion_ids, times)
            dof_pos.append(state.dof_pos)
            dof_vel.append(state.dof_vel)
            root_rot.append(state.rigid_body_rot[:, 0])
        stacked = torch.stack(dof_pos, 1), torch.stack(dof_vel, 1), torch.stack(root_rot, 1)
        return self._brace(*stacked) if self._braced_goal else stacked

    def _brace(self, dof_pos: Tensor, dof_vel: Tensor, root_rot: Tensor) -> tuple:
        """Reconfigure the reference to carry the commanded reaction, in SONIC's channels.

        Exertion asks the robot to produce a force, and the whole-body IK answers with a
        braced reference -- displaced hand, leaned torso, legs reconfigured under planted
        feet. A tracker handed the raw clip is being asked to push without being told to
        brace, which is a harder task than the one our own policy is scored on. This is the
        same reconfiguration ``twist2``, ``heft`` and ``any2track`` receive, expressed in the
        three channels SONIC's encoder has.

        The brace is one delta at the current step, broadcast over the whole 10-frame
        lookahead: bracing leans the body, it does not rewrite the clip's path.

        The IK's anchor HEIGHT delta is dropped, because SONIC observes no absolute height
        -- its joint targets are default-relative and its anchor orientation is expressed in
        the robot's own heading frame. Same situation as Any2Track. Dropping a channel a
        tracker does not have is the honest option; the alternative is to encode it somewhere
        it does not belong.
        """
        hand_force = getattr(self._env.context, "hand_force", None)
        if hand_force is None:
            raise ValueError("--braced-goal needs a hand_force control component; this config has none.")
        delta = hand_force.dof_priv_delta
        if delta is not None:
            dof_pos = dof_pos + delta.unsqueeze(1)
        rot_delta = hand_force.xpriv_anchor_rot_delta
        if rot_delta is not None:
            # x_priv_anchor = ref_anchor * R, a torso-local bend, so right-multiply.
            frames = root_rot.shape[1]
            per_frame = rot_delta.unsqueeze(1).expand(-1, frames, -1).reshape(-1, 4)
            root_rot = quat_mul(root_rot.reshape(-1, 4), per_frame, w_last=True).reshape_as(root_rot)
        return dof_pos, dof_vel, root_rot

    def _anchor_orientation_6d(self, ref_root_rot: Tensor, current_root_rot: Tensor) -> Tensor:
        """Reference root rotation in the robot's heading frame, as 6D.

        Matches ``GatherMotionAnchorOrientationMutiFrame`` with ``orientation_mode=1``: strip
        the robot's yaw, express the reference in that frame, and take the rotation matrix's
        first two columns row-major. Global yaw drift therefore never enters the encoder.
        """
        num_envs, frames = ref_root_rot.shape[:2]
        heading_inv = calc_heading_quat_inv(current_root_rot, w_last=True)
        heading_inv = heading_inv.unsqueeze(1).expand(-1, frames, -1).reshape(-1, 4)
        relative = quat_mul(heading_inv, ref_root_rot.reshape(-1, 4), w_last=True)
        matrix = quaternion_to_matrix(relative, w_last=True)  # [N*frames, 3, 3]
        six_d = matrix[:, :, :2].reshape(num_envs, frames, 6)
        return six_d.reshape(num_envs, frames * 6)

    def _build_encoder_input(self, env, context) -> Tensor:
        """Assemble the 1751-dim encoder vector. Non-G1 mode slots stay zero."""
        vector = torch.zeros(self._num_envs, contract.ENCODER_INPUT_DIM, device=self._device)
        ref_dof_pos, ref_dof_vel, ref_root_rot = self._reference_lookahead(env)

        vector[:, contract.ENCODER_OFFSETS["encoder_mode_4"]][:, 0] = contract.G1_MODE_ID
        # ABSOLUTE reference angles. The proprioceptive history below IS default-relative,
        # and making the reference match it looks like the consistent choice -- but SONIC's
        # own reference is a bare `motion_lib.get_dof_pos` (`joint_pos_multi_future` in
        # gear_sonic's commands.py) while its proprioception is `joint_pos_rel`. The two
        # streams have different origins on purpose. Subtracting the default here shifts the
        # whole reference by up to 0.67 rad at the knee and costs 8.5 pp on the gate set.
        vector[:, contract.ENCODER_OFFSETS["motion_joint_positions_10frame_step5"]] = ref_dof_pos[
            :, :, self._gather_into_sonic
        ].reshape(self._num_envs, -1)
        vector[:, contract.ENCODER_OFFSETS["motion_joint_velocities_10frame_step5"]] = ref_dof_vel[
            :, :, self._gather_into_sonic
        ].reshape(self._num_envs, -1)
        vector[:, contract.ENCODER_OFFSETS["motion_anchor_orientation_heading_10frame_step5"]] = (
            self._anchor_orientation_6d(ref_root_rot, context.current.rigid_body_rot[:, 0])
        )
        return vector

    def _build_decoder_input(self, token: Tensor) -> Tensor:
        """Assemble the 994-dim decoder vector from the token and the history buffers."""
        vector = torch.zeros(self._num_envs, contract.DECODER_INPUT_DIM, device=self._device)
        vector[:, contract.DECODER_OFFSETS["token_state"]] = token
        for key, buffer in self._history.items():
            vector[:, contract.DECODER_OFFSETS[key]] = buffer.reshape(self._num_envs, -1)
        return vector

    def _run(self, session: ort.InferenceSession, batch: Tensor) -> Tensor:
        """Run a fixed-batch-1 graph over every environment."""
        name = session.get_inputs()[0].name
        rows = batch.detach().cpu().numpy().astype(np.float32)
        out = [session.run(None, {name: rows[i : i + 1]})[0] for i in range(rows.shape[0])]
        return torch.from_numpy(np.concatenate(out, axis=0)).to(self._device)

    def _encode(self, vector: Tensor) -> Tensor:
        return self._run(self._encoder, vector) if self._backend == "onnx" else self._policy.encode(vector)

    def _decode(self, vector: Tensor) -> Tensor:
        return self._run(self._decoder, vector) if self._backend == "onnx" else self._policy.decode(vector)

    def act(self, context) -> Tensor:
        """One policy step: encode the reference, decode an action, update history."""
        env, current = self._env, context.current
        # This frame's proprioception, in SONIC's joint order.
        frame = {
            "his_base_angular_velocity_10frame_step1": current.root_local_ang_vel,
            "his_body_joint_positions_10frame_step1": (current.dof_pos - self._default_dof_pos)[
                :, self._gather_into_sonic
            ],
            "his_body_joint_velocities_10frame_step1": current.dof_vel[:, self._gather_into_sonic],
            # "last action" is the action from the PREVIOUS step, still un-permuted.
            "his_last_actions_10frame_step1": self._last_action,
            "his_gravity_dir_10frame_step1": root_projected_gravity(current.rigid_body_rot[:, 0], w_last=True),
        }

        # History must already include THIS frame when the decoder runs -- the deploy
        # gatherers read the newest logged state. Appending after inference instead would
        # hide the current pose from the policy by one step.
        priming = torch.nonzero(self._needs_prime).flatten()
        for key, value in frame.items():
            self._push_history(key, value)
            if priming.numel():
                self._prime_history(key, value, priming)
        self._needs_prime[:] = False

        token = self._encode(self._build_encoder_input(env, context))
        action_sonic = self._decode(self._build_decoder_input(token))
        self._last_action = action_sonic

        action = action_sonic[:, self._gather_into_ours]
        return action * self._action_scale + self._default_dof_pos
