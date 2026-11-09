"""Drive TWIST2's released ONNX policy from our environment.

TWIST2 ships one ONNX graph: a flat 1432-dim observation in, 29 raw actions out, with
observation normalization frozen inside the graph. This module's whole job is filling that
vector correctly; :mod:`twist2_contract` holds the layout and the term semantics it was
transcribed from, and is the file to read first.

Four things are easy to get subtly wrong and are therefore done in one place here:

* **Joint order.** TWIST2's URDF order happens to equal our robot config's order, so no
  permutation is needed -- but that is asserted against the joint names at construction
  rather than assumed, because a wrong order still produces plausible-looking motion.
* **Two reference times.** The leading mimic block is the reference at ``t + dt`` and the
  trailing "future" block is the reference at ``t``; see the contract for why.
* **The default pose.** Every joint reading is relative to TWIST2's default pose, which is
  not ours -- 0.27 rad apart at the knee.
* **History priming.** On reset the 10-frame history is filled with the current frame, not
  zeroed, matching the training env's ``episode_length_buf <= 1`` branch.

The action returned is the network's RAW output. The environment's action config is patched
to TWIST2's own decoding (``target = 0.5 * action + TWIST2 default``) by the driver, so the
env reconstructs exactly the joint target TWIST2's training loop would have.

Unlike SONIC's release the graph has a dynamic batch dimension, so this runs at whatever
``--num-envs`` the evaluator is given.
"""

from pathlib import Path
from typing import Sequence, Tuple

import numpy as np
import onnxruntime as ort
import torch
from protomotions.utils.rotations import quat_mul, quat_rotate_inverse
from torch import Tensor

from . import twist2_actuators as actuators
from . import twist2_contract as contract
from .base import PolicyAdapter


def euler_roll_pitch(quat: Tensor) -> Tuple[Tensor, Tensor]:
    """Roll and pitch from an xyzw quaternion, in TWIST2's convention.

    Transcribed from ``legged_gym/envs/base/legged_robot.py:euler_from_quaternion`` rather
    than taken from our rotation utils: ProtoMotions' ``get_euler_xyz`` wraps into [0, 2pi),
    which would hand the policy a pitch of 6.2 rad where it expects -0.08.
    """
    x, y, z, w = quat[:, 0], quat[:, 1], quat[:, 2], quat[:, 3]
    roll = torch.atan2(2.0 * (w * x + y * z), 1.0 - 2.0 * (x * x + y * y))
    pitch = torch.asin(torch.clip(2.0 * (w * y - z * x), -1.0, 1.0))
    return roll, pitch


class Twist2OnnxAdapter(PolicyAdapter):
    """TWIST2 as a policy our evaluation harness can step."""

    def __init__(
        self,
        checkpoint: Path,
        env,
        num_envs: int,
        dof_names: Sequence[str],
        device: torch.device,
        deploy_future_convention: bool = contract.DEPLOY_FUTURE_CONVENTION,
        braced_goal: bool = False,
    ):
        """
        Args:
            checkpoint: Path to a ``twist2_*.onnx`` file.
            env: The environment, for its motion library and reference timing.
            num_envs: Environments to buffer history for.
            dof_names: Our robot's joint names, for the ordering assertion.
            device: Where the history buffers live.
            deploy_future_convention: Sample both mimic blocks at ``t``, as the shipped
                MuJoCo runner does, instead of at ``t + dt`` and ``t``.
            braced_goal: Apply the force-adjusted (braced) offsets to the reference before
                encoding it -- see :meth:`_apply_brace`. Required for force exertion, wrong
                for everything else.
        """
        self._device = device
        self._env = env
        self._num_envs = num_envs
        self._our_dof_names = list(dof_names)
        self._check_dof_order()

        self._default_dof_pos = torch.tensor(actuators.DEFAULT_DOF_POS, dtype=torch.float32, device=device)
        self._mimic_steps = 0 if deploy_future_convention else contract.MIMIC_LOOKAHEAD_STEPS
        self._braced_goal = braced_goal
        self._name = f"twist2_{Path(checkpoint).stem.replace('twist2_', '')}"

        providers = [p for p in ("CUDAExecutionProvider", "CPUExecutionProvider") if p in ort.get_available_providers()]
        self._session = ort.InferenceSession(str(checkpoint), providers=providers)
        self._verify_graph_width()

        self._history = torch.zeros(num_envs, contract.HISTORY_FRAMES, contract.SINGLE_DIM, device=device)
        self._last_action = torch.zeros(num_envs, contract.ACTION_DIM, device=device)
        # Steps since this env's last reset. The training env re-primes the history while
        # this is <= 1, so the counter is what decides prime-vs-shift.
        self._episode_step = torch.zeros(num_envs, dtype=torch.long, device=device)
        self._reference_timing_checked = False

    def _check_dof_order(self) -> None:
        """A wrong joint order still walks, so refuse to run rather than trust it."""
        if self._our_dof_names != contract.DOF_NAMES:
            mismatched = [
                f"{i}: ours={a!r} twist2={b!r}"
                for i, (a, b) in enumerate(zip(self._our_dof_names, contract.DOF_NAMES, strict=True))
                if a != b
            ]
            raise ValueError(
                "TWIST2's joint order does not match our robot config's, so every "
                "joint-indexed term would be scrambled:\n  " + "\n  ".join(mismatched)
            )

    def _verify_graph_width(self) -> None:
        """Fail now, loudly, rather than on a shape error deep in a 7000-clip run."""
        width = self._session.get_inputs()[0].shape[-1]
        if width != contract.OBS_DIM:
            raise ValueError(
                f"TWIST2 ONNX takes {width} inputs but the transcribed layout is "
                f"{contract.OBS_DIM}. This is not the released g1_stu_future export."
            )

    @property
    def name(self) -> str:
        return self._name

    @property
    def dof_names(self) -> Sequence[str]:
        return self._our_dof_names

    @property
    def control_dt(self) -> float:
        return contract.CONTROL_DT

    def reset(self, env_ids: Tensor) -> None:
        """Drop history so it never spans a clip boundary; reprime on the next step."""
        self._history[env_ids] = 0.0
        self._last_action[env_ids] = 0.0
        self._episode_step[env_ids] = 0

    def _apply_brace(self, root_rot: Tensor, root_height: Tensor, dof_pos: Tensor):
        """Turn the raw clip reference into the force-adjusted one the env publishes.

        In exertion mode the whole-body IK reconfigures the reference each step to carry the
        commanded reaction, and our own policy receives that reconfiguration as its goal: the
        joint lead ``dof_priv_delta`` added to the reference joint target, and the braced
        torso as an anchor rotation delta (the lean) plus a position shift whose z is the
        target height. A tracker fed the raw clip instead is being asked to push without
        being told to brace, which is a different task -- so for a matched comparison TWIST2
        gets the same adjusted reference, in the only three channels its observation has for
        it: joint targets, root attitude and root height.

        The brace is quasi-static, so reference velocities are left alone -- the same
        assumption the goal builder makes when it broadcasts one brace delta over its whole
        lookahead horizon.
        """
        hand_force = getattr(self._env.context, "hand_force", None)
        if hand_force is None:
            raise ValueError("--twist2-braced-goal needs a hand_force control component; this config has none.")
        delta = hand_force.dof_priv_delta
        if delta is not None:
            dof_pos = dof_pos + delta
        rot_delta = hand_force.xpriv_anchor_rot_delta
        if rot_delta is not None:
            # x_priv_anchor = ref_anchor * R, a torso-local bend -- so right-multiply. Applied
            # to the pelvis rather than the anchor body: TWIST2's observation has no anchor
            # channel, and over a slow whole-body lean the two rotate together.
            root_rot = quat_mul(root_rot, rot_delta, w_last=True)
        pos_delta = hand_force.xpriv_anchor_pos_delta
        if pos_delta is not None:
            root_height = root_height + pos_delta[:, 2:3]
        return root_rot, root_height, dof_pos

    def _mimic_block(self, steps_ahead: int) -> Tensor:
        """The 35-dim reference block, sampled ``steps_ahead`` control steps into the clip.

        Sampling is clamped to the clip's final frame rather than wrapped, so a reference
        that runs out holds its last pose instead of teleporting to the start.
        """
        manager = self._env.motion_manager
        motion_ids = manager.motion_ids
        lengths = self._env.motion_lib.get_motion_length(motion_ids)
        times = torch.clamp(manager.motion_times + steps_ahead * self._env.dt, max=lengths)
        state = self._env.motion_lib.get_motion_state(motion_ids, times)

        root_rot = state.rigid_body_rot[:, 0]
        root_height, dof_pos = state.rigid_body_pos[:, 0, 2:3], state.dof_pos
        if self._braced_goal:
            root_rot, root_height, dof_pos = self._apply_brace(root_rot, root_height, dof_pos)
        root_vel_local = quat_rotate_inverse(root_rot, state.rigid_body_vel[:, 0], w_last=True)
        root_ang_vel_local = quat_rotate_inverse(root_rot, state.rigid_body_ang_vel[:, 0], w_last=True)
        roll, pitch = euler_roll_pitch(root_rot)
        return torch.cat(
            (
                root_vel_local[:, :2],
                root_height,
                roll.unsqueeze(-1),
                pitch.unsqueeze(-1),
                root_ang_vel_local[:, 2:3],
                dof_pos,
            ),
            dim=-1,
        )

    def _proprio_block(self, current) -> Tensor:
        """The 92-dim proprioceptive block: what the robot itself reports."""
        roll, pitch = euler_roll_pitch(current.rigid_body_rot[:, 0])
        dof_vel = current.dof_vel * contract.DOF_VEL_SCALE
        # The four ankle channels are forced to zero -- the policy was trained never to see
        # them, so feeding real ankle velocity is feeding it noise it cannot interpret.
        dof_vel[:, list(contract.ANKLE_DOF_INDICES)] = 0.0
        return torch.cat(
            (
                current.root_local_ang_vel * contract.ANG_VEL_SCALE,
                roll.unsqueeze(-1),
                pitch.unsqueeze(-1),
                (current.dof_pos - self._default_dof_pos) * contract.DOF_POS_SCALE,
                dof_vel,
                self._last_action,
            ),
            dim=-1,
        )

    def _update_history(self, frame: Tensor) -> None:
        """Shift the newest frame in, or prime every slot with it just after a reset.

        The training env fills the whole buffer with the current observation while
        ``episode_length_buf <= 1`` and shifts thereafter, so the same two-step priming is
        reproduced here rather than a single prime.
        """
        priming = self._episode_step <= 1
        shifted = torch.cat([self._history[:, 1:], frame.unsqueeze(1)], dim=1)
        primed = frame.unsqueeze(1).expand(-1, contract.HISTORY_FRAMES, -1)
        self._history = torch.where(priming[:, None, None], primed, shifted)

    def _check_reference_timing(self, context) -> None:
        """Confirm ``motion_times`` is the context's time, not one step past it.

        The reference blocks are sampled from the motion library at
        ``motion_manager.motion_times``, while everything else comes from ``context``. If
        the environment advanced its motion clock before handing the context over, both
        reference blocks would silently lead the robot by an extra 20 ms -- which degrades
        tracking without ever raising an error. Sampling at offset 0 must reproduce the
        context's own reference state exactly.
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
                "the context's, so both reference blocks would be offset in time."
            )

    def act(self, context) -> Tensor:
        """One policy step: build the 1432-dim vector, run the graph, update history."""
        if not self._reference_timing_checked:
            self._check_reference_timing(context)
        mimic = self._mimic_block(self._mimic_steps)
        future = (
            mimic
            if self._mimic_steps == contract.FUTURE_LOOKAHEAD_STEPS
            else self._mimic_block(contract.FUTURE_LOOKAHEAD_STEPS)
        )
        frame = torch.cat((mimic, self._proprio_block(context.current)), dim=-1)

        # A freshly reset env has no history yet. Priming before the vector is built keeps
        # the first frame of an episode from reading the previous clip's tail -- the
        # training env instead reads its stale buffer once and overwrites it immediately
        # after, which differs only on that first step.
        fresh = self._episode_step == 0
        if fresh.any():
            self._history[fresh] = frame[fresh].unsqueeze(1).expand(-1, contract.HISTORY_FRAMES, -1)

        observation = torch.cat((frame, self._history.reshape(self._num_envs, -1), future), dim=-1)
        observation = torch.clip(observation, -contract.OBS_CLIP, contract.OBS_CLIP)

        action = self._run(observation)
        self._last_action = action
        self._update_history(frame)
        self._episode_step += 1
        return torch.clip(action, -contract.ACTION_CLIP, contract.ACTION_CLIP)

    def _run(self, observation: Tensor) -> Tensor:
        """Run the graph over the whole batch; its batch dimension is dynamic."""
        name = self._session.get_inputs()[0].name
        rows = observation.detach().cpu().numpy().astype(np.float32)
        out = self._session.run(None, {name: rows})[0]
        return torch.from_numpy(out).to(self._device)
