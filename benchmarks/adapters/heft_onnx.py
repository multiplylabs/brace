"""Drive HEFT's released ONNX tracker from our environment.

HEFT ships one graph: a flat 1590-dim observation in, 29 raw actions out. :mod:`heft_contract`
holds the layout and the two sources it was transcribed from, and is the file to read first.

Four things are easy to get subtly wrong and are therefore done in one place here:

* **Joint order.** HEFT's network uses mjlab's interleaved canonical order, which is NOT our
  robot config's leg-major order. Every joint-indexed term -- reference joint targets, both
  joint histories, the action itself -- is permuted, by name, in both directions.
* **The reference includes the past.** Five of HEFT's eleven reference steps are negative:
  the policy sees where the clip was up to 16 control steps ago. Sampling is clamped into
  the clip rather than wrapped, so an episode that starts near a clip boundary holds the
  end frame instead of teleporting.
* **Absolute joint positions.** Unlike SONIC and TWIST2, HEFT's joint history is not
  measured against a default pose; ``joint_pos_history.compute`` subtracts only the action
  manager's randomization offset, which is zero at evaluation.
* **The compliance channel.** Three values tell the policy whether an external push is
  coming and how strong it may get. They are an INPUT, not a measurement -- nothing in the
  environment sets them -- which is what makes an ablation over them meaningful.

The action returned is the network's RAW output. The driver patches the environment's action
config to HEFT's own decoding (``target = per_joint_scale * action + HEFT default pose``), so
the env reconstructs exactly the joint target HEFT's training loop would have produced.

The released graph has a FIXED batch of 1, so the adapter runs one environment per call.
That is about 0.18 ms each, which at 1024 envs would be 190 ms of every 20 ms control step.
The calls are independent and onnxruntime drops the GIL inside ``run``, so they are spread
over a thread pool -- 6x faster here, and bit-identical, since nothing about the graph or the
arithmetic changes. Re-exporting with a dynamic batch would be faster still and is
deliberately not done: the released artifact is what is being scored.
"""
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Sequence

import numpy as np
import onnxruntime as ort
import torch
from torch import Tensor

from protomotions.utils.rotations import (
    quat_conjugate,
    quat_mul,
    quat_rotate_inverse,
    quaternion_to_matrix,
)

from .base import PolicyAdapter
from . import heft_contract as contract
from . import heft_actuators as actuators


class HeftOnnxAdapter(PolicyAdapter):
    """HEFT as a policy our evaluation harness can step."""

    def __init__(
        self,
        checkpoint: Path,
        env,
        num_envs: int,
        dof_names: Sequence[str],
        device: torch.device,
        compliance_value: float = 1.0,
        force_threshold: float = 15.0,
        reference_lead_steps: int = 0,
        root_z_offset: float = 0.0,
        boot_indicator: str = "ramp",
        braced_goal: bool = False,
    ):
        """
        Args:
            checkpoint: Path to ``policy.onnx`` (its ``.onnx.data`` sidecar must sit beside it).
            env: The environment, for its motion library and reference timing.
            num_envs: Environments to buffer history for.
            dof_names: Our robot's joint order, which the permutation is built against.
            device: Where the history buffers live.
            compliance_value: The compliance flag itself, 0.0 or 1.0. Zero blanks all three
                compliance values, which is what the policy saw whenever training applied no
                hand force.
            force_threshold: Newtons the policy is told a hand push may reach. Training
                sampled this uniformly from [10, 20] per episode; it also fixes the spring
                stiffness behind the push at ``force_threshold / 0.05`` N/m.
            reference_lead_steps: Control steps to add to every reference sample. Zero aligns
                the step-0 reference with the current robot state, which is how both HEFT's
                training env and ours line them up.
            root_z_offset: Metres added to every reference root height. The deploy runtime
                uses 0.035; training uses 0.
            boot_indicator: ``"ramp"`` reproduces training's 25-step post-reinit decay;
                ``"zero"`` reproduces the deploy runtime's constant 0.
            braced_goal: Apply the force-adjusted (braced) reference instead of the raw clip.
                Required for a matched force-exertion comparison; wrong for anything else.
        """
        self._device = device
        self._env = env
        self._num_envs = num_envs
        self._our_dof_names = list(dof_names)
        self._name = "heft"

        if boot_indicator not in ("ramp", "zero"):
            raise ValueError(f"boot_indicator must be 'ramp' or 'zero', got {boot_indicator!r}")
        self._boot_mode = boot_indicator
        self._root_z_offset = float(root_z_offset)
        self._braced_goal = bool(braced_goal)
        self._lead = int(reference_lead_steps)

        self._to_heft, self._to_ours = self._build_permutation()
        self._steps = torch.tensor(
            contract.FUTURE_STEPS, dtype=torch.float32, device=device
        )

        self._compliance = self._compliance_vector(compliance_value, force_threshold)
        self._compliance_label = f"flag={compliance_value:g} F={force_threshold:g}N"

        providers = [
            p for p in ("CUDAExecutionProvider", "CPUExecutionProvider")
            if p in ort.get_available_providers()
        ]
        # One thread per call: the parallelism is across environments, and letting each call
        # also fan out internally oversubscribes the machine and runs slower.
        options = ort.SessionOptions()
        options.intra_op_num_threads = 1
        options.inter_op_num_threads = 1
        self._session = ort.InferenceSession(
            str(checkpoint), sess_options=options, providers=providers
        )
        self._verify_graph_width()
        self._input_name = self._session.get_inputs()[0].name
        # policy.json's out_keys map positionally onto the graph's outputs; index 6 is the
        # one the deploy runtime reads. The graph is deterministic -- it emits the
        # distribution's mean, so index 4 ("loc") and index 6 ("action") are identical.
        self._action_index = 6
        workers = max(1, min(16, (os.cpu_count() or 2)))
        self._pool = ThreadPoolExecutor(workers) if num_envs > 1 else None
        self._bounds = self._split(num_envs, workers)
        self._scratch = [
            np.zeros((1, contract.OBS_DIM), dtype=np.float32) for _ in self._bounds
        ]

        zeros = lambda *shape: torch.zeros(*shape, device=device)  # noqa: E731
        self._angvel_history = zeros(num_envs, contract.HISTORY_BUFFER, 3)
        self._gravity_history = zeros(num_envs, contract.HISTORY_BUFFER, 3)
        self._joint_pos_history = zeros(num_envs, contract.HISTORY_BUFFER, contract.NUM_DOFS)
        self._joint_vel_history = zeros(num_envs, contract.HISTORY_BUFFER, contract.NUM_DOFS)
        self._action_buffer = zeros(num_envs, contract.PREV_ACTION_STEPS, contract.NUM_DOFS)
        self._episode_step = torch.zeros(num_envs, dtype=torch.long, device=device)
        self._history_index = torch.tensor(contract.HISTORY_STEPS, device=device)

    # ------------------------------------------------------------------ construction

    def _build_permutation(self):
        """Index maps between our joint order and HEFT's, built by name.

        Returned as (into_heft, into_ours) where ``heft = ours[:, into_heft]`` and
        ``ours = heft[:, into_ours]``. Building both from the names rather than hardcoding
        one and inverting it removes the class of bug where a scatter map is used as a
        gather map: a wrong permutation still produces plausible-looking motion.
        """
        missing = set(contract.DOF_NAMES) - set(self._our_dof_names)
        extra = set(self._our_dof_names) - set(contract.DOF_NAMES)
        if missing or extra:
            raise ValueError(
                "HEFT's joint set does not match our robot config's. "
                f"missing from ours: {sorted(missing)}; not in HEFT's: {sorted(extra)}"
            )
        ours_index = {name: i for i, name in enumerate(self._our_dof_names)}
        heft_index = {name: i for i, name in enumerate(contract.DOF_NAMES)}
        into_heft = torch.tensor(
            [ours_index[name] for name in contract.DOF_NAMES], device=self._device
        )
        into_ours = torch.tensor(
            [heft_index[name] for name in self._our_dof_names], device=self._device
        )
        probe = torch.arange(contract.NUM_DOFS, device=self._device)
        if not torch.equal(probe[into_heft][into_ours], probe):
            raise ValueError("the two joint permutations are not inverses of each other")
        return into_heft, into_ours

    def _compliance_vector(self, value: float, threshold: float) -> Tensor:
        """``[flag, flag*F, flag*F/0.05]`` -- the training term, with no environment input.

        ``compliance_flag_obs`` multiplies both scalars by the flag, so a zero flag blanks
        the whole block: the policy cannot tell 0 N from "no force channel at all", because
        during training those were the same thing.
        """
        if value not in (0.0, 1.0):
            raise ValueError(f"the compliance flag is a boolean in training; got {value}")
        stiffness = threshold / contract.FORCE_KP_SATURATION_DISPLACEMENT
        row = torch.tensor(
            [value, value * threshold, value * stiffness],
            dtype=torch.float32,
            device=self._device,
        )
        return row.unsqueeze(0).expand(self._num_envs, -1)

    def _verify_graph_width(self) -> None:
        """Fail now, loudly, rather than on a shape error deep in a 7000-clip run."""
        width = self._session.get_inputs()[0].shape[-1]
        if width != contract.OBS_DIM:
            raise ValueError(
                f"HEFT's graph takes {width} observation values but the transcribed layout "
                f"sums to {contract.OBS_DIM}."
            )

    # ---------------------------------------------------------------------- interface

    @property
    def name(self) -> str:
        return self._name

    @property
    def dof_names(self) -> Sequence[str]:
        return contract.DOF_NAMES

    @property
    def control_dt(self) -> float:
        return contract.CONTROL_DT

    @property
    def settings(self) -> str:
        """Human-readable compliance setting, for result tables."""
        return self._compliance_label

    def reset(self, env_ids: Tensor) -> None:
        """Zero history and the action buffer, as the training env's ``reset`` does.

        The deploy runtime instead primes every history slot with the current reading, which
        suits a policy faded in from a standing pose. An evaluator teleports the robot onto a
        clip, which is the re-initialisation training zeroed for.
        """
        self._angvel_history[env_ids] = 0.0
        self._gravity_history[env_ids] = 0.0
        self._joint_pos_history[env_ids] = 0.0
        self._joint_vel_history[env_ids] = 0.0
        self._action_buffer[env_ids] = 0.0
        self._episode_step[env_ids] = 0

    # ------------------------------------------------------------------ observation

    def _reference(self):
        """Reference root pose and joint targets at all 11 steps, as [N, 11, ...].

        One motion-library call over the flattened (env, step) product rather than eleven
        calls, and clamped into the clip at both ends: negative steps run off the front of a
        clip that has just started, positive ones off the back of a clip about to end.
        """
        manager = self._env.motion_manager
        motion_ids = manager.motion_ids
        lengths = self._env.motion_lib.get_motion_length(motion_ids)

        offsets = (self._steps + self._lead) * self._env.dt
        times = manager.motion_times.unsqueeze(-1) + offsets.unsqueeze(0)
        times = torch.clamp(times, min=torch.zeros_like(lengths).unsqueeze(-1),
                            max=lengths.unsqueeze(-1))

        flat_ids = motion_ids.unsqueeze(-1).expand(-1, contract.NUM_FUTURE).reshape(-1)
        state = self._env.motion_lib.get_motion_state(flat_ids, times.reshape(-1))

        shape = (self._num_envs, contract.NUM_FUTURE)
        root_pos = state.rigid_body_pos[:, 0].reshape(*shape, 3)
        root_rot = state.rigid_body_rot[:, 0].reshape(*shape, 4)
        dof_ours = state.dof_pos.reshape(*shape, contract.NUM_DOFS)
        if self._braced_goal:
            root_pos, root_rot, dof_ours = self._apply_brace(root_pos, root_rot, dof_ours)
        return root_pos, root_rot, dof_ours[..., self._to_heft]

    def _apply_brace(self, root_pos, root_rot, dof_ours):
        """Turn the raw clip reference into the force-adjusted one the env publishes.

        In exertion mode the whole-body IK reconfigures the reference each step to carry the
        commanded reaction, and our own policy receives that reconfiguration as its goal. A
        tracker fed the raw clip is being asked to push without being told to brace, which is
        a different and harder task -- so for a matched comparison HEFT gets the same adjusted
        reference, in the three channels its observation has for it: joint targets, root
        attitude and root height.

        One brace delta is broadcast over the whole 11-step horizon, matching the assumption
        the goal builder makes. The height shift therefore cancels out of ``_command_block``'s
        step-to-step position deltas and survives only in the absolute-height channel, which
        is correct: bracing leans the torso, it does not rewrite the clip's path.
        """
        hand_force = getattr(self._env.context, "hand_force", None)
        if hand_force is None:
            raise ValueError("--braced-goal needs a hand_force control component; this config has none.")
        delta = hand_force.dof_priv_delta
        if delta is not None:
            dof_ours = dof_ours + delta.unsqueeze(1)
        rot_delta = hand_force.xpriv_anchor_rot_delta
        if rot_delta is not None:
            # x_priv_anchor = ref_anchor * R, a torso-local bend, so right-multiply. Applied to
            # the pelvis rather than the anchor body: HEFT's observation has no anchor channel,
            # and over a slow whole-body lean the two rotate together.
            flat = quat_mul(
                root_rot.reshape(-1, 4),
                rot_delta.unsqueeze(1).expand(-1, contract.NUM_FUTURE, -1).reshape(-1, 4),
                w_last=True,
            )
            root_rot = flat.reshape(*root_rot.shape)
        pos_delta = hand_force.xpriv_anchor_pos_delta
        if pos_delta is not None:
            root_pos = root_pos.clone()
            root_pos[..., 2] = root_pos[..., 2] + pos_delta[:, 2:3]
        return root_pos, root_rot, dof_ours

    def _command_block(self, root_pos, root_rot, robot_quat) -> Tensor:
        """The 96-dim reference block: path shape in the reference frame, orientation error.

        The two halves use different frames on purpose. Position deltas are expressed in the
        reference's own step-0 frame, so they describe the clip and never the robot. The
        orientation is a difference against the REAL robot's quaternion, because a real G1
        has a trustworthy IMU and no trustworthy position estimate. Nothing here is a
        position error, which is why a displaced HEFT cannot tell it is displaced.
        """
        deltas = (root_pos[:, 1:] - root_pos[:, 0:1]).reshape(-1, 3)
        anchor = root_rot[:, 0:1].expand(-1, contract.NUM_FUTURE - 1, -1).reshape(-1, 4)
        pos_diff_b = quat_rotate_inverse(anchor, deltas, w_last=True)

        robot = robot_quat.unsqueeze(1).expand(-1, contract.NUM_FUTURE, -1).reshape(-1, 4)
        relative = quat_mul(quat_conjugate(robot, w_last=True), root_rot.reshape(-1, 4), w_last=True)
        matrix = quaternion_to_matrix(relative, w_last=True)
        rot6d = matrix[..., :, :2].transpose(-2, -1)
        return torch.cat(
            (
                pos_diff_b.reshape(self._num_envs, -1),
                rot6d.reshape(self._num_envs, -1),
            ),
            dim=-1,
        )

    def _boot_block(self) -> Tensor:
        """The re-initialisation ramp: 1 just after a reset, 0 from step 25 on."""
        if self._boot_mode == "zero":
            return torch.zeros(self._num_envs, 1, device=self._device)
        remaining = (contract.BOOT_INDICATOR_MAX - 1 - self._episode_step).clamp(min=0)
        return (remaining.float() / contract.BOOT_INDICATOR_MAX).unsqueeze(-1)

    def _push_history(self, current) -> None:
        """Shift each ring buffer by one and write this step's reading into slot 0."""
        gravity = quat_rotate_inverse(
            current.root_rot,
            torch.tensor([0.0, 0.0, -1.0], device=self._device).expand(self._num_envs, 3),
            w_last=True,
        )
        gravity = gravity / gravity.norm(dim=-1, keepdim=True).clamp_min(1e-6)

        for buffer, row in (
            (self._angvel_history, current.root_local_ang_vel),
            (self._gravity_history, gravity),
            (self._joint_pos_history, current.dof_pos[:, self._to_heft]),
            (self._joint_vel_history, current.dof_vel[:, self._to_heft]),
        ):
            buffer.copy_(buffer.roll(1, dims=1))
            buffer[:, 0] = row

    def _observation(self, context) -> Tensor:
        current = context.current
        root_pos, root_rot, ref_dof = self._reference()
        self._push_history(current)

        robot_dof = current.dof_pos[:, self._to_heft].unsqueeze(1)
        gravity_world = torch.tensor([0.0, 0.0, -1.0], device=self._device)
        ref_gravity = quat_rotate_inverse(
            root_rot.reshape(-1, 4),
            gravity_world.expand(self._num_envs * contract.NUM_FUTURE, 3),
            w_last=True,
        )

        return torch.cat(
            (
                self._boot_block(),
                self._command_block(root_pos, root_rot, current.root_rot),
                self._compliance,
                ref_dof.reshape(self._num_envs, -1),
                (ref_dof - robot_dof).reshape(self._num_envs, -1),
                root_pos[..., 2] + self._root_z_offset,
                ref_gravity.reshape(self._num_envs, -1),
                self._angvel_history[:, self._history_index].reshape(self._num_envs, -1),
                self._gravity_history[:, self._history_index].reshape(self._num_envs, -1),
                self._joint_pos_history[:, self._history_index].reshape(self._num_envs, -1),
                self._joint_vel_history[:, self._history_index].reshape(self._num_envs, -1),
                self._action_buffer.reshape(self._num_envs, -1),
            ),
            dim=-1,
        )

    # ------------------------------------------------------------------------- step

    def act(self, context) -> Tensor:
        """One policy step: build the 1590-dim vector, run the graph, roll the buffers."""
        observation = self._observation(context)
        action = self._run(observation).clamp(-contract.ACTION_CLIP, contract.ACTION_CLIP)

        self._action_buffer.copy_(self._action_buffer.roll(1, dims=1))
        self._action_buffer[:, 0] = action
        self._episode_step += 1
        return action

    @staticmethod
    def _split(num_envs: int, workers: int):
        """Contiguous env ranges, one per worker, so each gets its own input buffer."""
        size = max(1, -(-num_envs // workers))
        return [(lo, min(lo + size, num_envs)) for lo in range(0, num_envs, size)]

    def _run(self, observation: Tensor) -> Tensor:
        """Run the graph once per environment; its batch dimension is fixed at 1."""
        rows = observation.detach().cpu().numpy().astype(np.float32)
        out = np.empty((self._num_envs, contract.ACTION_DIM), dtype=np.float32)

        def run_range(index: int) -> None:
            lo, hi = self._bounds[index]
            buffer = self._scratch[index]
            for env in range(lo, hi):
                buffer[0] = rows[env]
                out[env] = self._session.run(None, {self._input_name: buffer})[
                    self._action_index
                ][0]

        if self._pool is None:
            run_range(0)
        else:
            list(self._pool.map(run_range, range(len(self._bounds))))
        return torch.from_numpy(out).to(self._device)
