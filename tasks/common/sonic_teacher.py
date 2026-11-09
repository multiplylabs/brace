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
"""In-loop GEAR-SONIC teacher bridge for DAgger distillation in ProtoMotions.

Runs the frozen GEAR-SONIC whole-body-control policy (the split encoder/decoder
ONNX pair published on HuggingFace as ``nvidia/GEAR-SONIC``) as an in-loop teacher
inside a ProtoMotions IsaacLab G1 environment, and returns its command as
**absolute joint-position targets in radians, in ProtoMotions joint order**, for
the 29 controlled (non-hand) DoFs. The distillation agent compares the student's
processed BeyondMimic-PD joint targets against these (see :mod:`tasks.common.flow_distill`),
so both teacher and student live in the same convention-agnostic target space.

Pipeline per control step (50 Hz), batched over all envs:

    encoder(motion-reference window)      -> token_state (64)
    decoder(token_state + proprio history) -> raw action (29, SONIC MuJoCo order)
    joint targets (rad) = sonic_default + sonic_action_scale * raw_action
    permute SONIC MuJoCo order -> ProtoMotions controlled-dof order

The teacher is stateful: it keeps per-env 10-frame ring buffers of proprioception
(joint pos/vel, last action, base angular velocity, projected gravity) in SONIC's
joint order, and recomputes the encoder token every step.

.. warning::

    The exact concatenation order / per-field dimensions / joint permutation /
    action-scale table below are transcribed from the GEAR-SONIC deploy reference
    (``gear_sonic_deploy .../g1_deploy_onnx_ref.cpp`` and the HF
    ``observation_config.yaml``). Several of these were only partially verifiable
    from static analysis. Everything spec-dependent is centralized in
    :class:`SonicSpec` and guarded by :meth:`SonicTeacher.self_check`. **Run the
    self-check and compare against a known SONIC rollout on the cluster before
    trusting the distilled student.** Observation normalization is assumed baked
    into the ONNX graph (the C++ deploy feeds raw observations); if not, add it in
    :meth:`_build_encoder_obs` / :meth:`_build_decoder_obs`.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional

import numpy as np
import torch
from torch import Tensor

log = logging.getLogger(__name__)

# 29-DoF joint order GEAR-SONIC expects for body_joint_* / last_actions and emits
# for its action (the "MuJoCo order" in the deploy reference). VALIDATE ON CLUSTER.
SONIC_JOINT_ORDER: List[str] = [
    "left_hip_pitch_joint",
    "left_hip_roll_joint",
    "left_hip_yaw_joint",
    "left_knee_joint",
    "left_ankle_pitch_joint",
    "left_ankle_roll_joint",
    "right_hip_pitch_joint",
    "right_hip_roll_joint",
    "right_hip_yaw_joint",
    "right_knee_joint",
    "right_ankle_pitch_joint",
    "right_ankle_roll_joint",
    "waist_yaw_joint",
    "waist_roll_joint",
    "waist_pitch_joint",
    "left_shoulder_pitch_joint",
    "left_shoulder_roll_joint",
    "left_shoulder_yaw_joint",
    "left_elbow_joint",
    "left_wrist_roll_joint",
    "left_wrist_pitch_joint",
    "left_wrist_yaw_joint",
    "right_shoulder_pitch_joint",
    "right_shoulder_roll_joint",
    "right_shoulder_yaw_joint",
    "right_elbow_joint",
    "right_wrist_roll_joint",
    "right_wrist_pitch_joint",
    "right_wrist_yaw_joint",
]

# Action decode: q_target = default_angles + action * action_scale (SONIC deploy
# ref g1_deploy_onnx_ref.cpp:3120-3122). Both arrays are in SONIC_JOINT_ORDER
# (IsaacLab order). action_scale = 0.25 * effort_limit / stiffness with the REAL
# motor stiffnesses (14.25 / 40.18 / 99.10 / 16.78 N.m/rad) -> ~0.07-0.55, NOT the
# ~868 an earlier wrong 7.2e-3 stiffness produced. Verbatim from policy_parameters.hpp.
_SONIC_DEFAULT_ANGLES = [
    -0.312,
    0.0,
    0.0,
    0.669,
    -0.363,
    0.0,  # left leg
    -0.312,
    0.0,
    0.0,
    0.669,
    -0.363,
    0.0,  # right leg
    0.0,
    0.0,
    0.0,  # waist yaw/roll/pitch
    0.2,
    0.2,
    0.0,
    0.6,
    0.0,
    0.0,
    0.0,  # left arm (shoulder p/r/y, elbow, wrist r/p/y)
    0.2,
    -0.2,
    0.0,
    0.6,
    0.0,
    0.0,
    0.0,  # right arm
]
# Decoder ONNX emits action in MuJoCo joint order; deploy remaps to IsaacLab via
# action_il[i] = onnx_out[isaaclab_to_mujoco[i]] (policy_parameters.hpp).
_ISAACLAB_TO_MUJOCO = [
    0,
    3,
    6,
    9,
    13,
    17,
    1,
    4,
    7,
    10,
    14,
    18,
    2,
    5,
    8,
    11,
    15,
    19,
    21,
    23,
    25,
    27,
    12,
    16,
    20,
    22,
    24,
    26,
    28,
]
_SONIC_ACTION_SCALE = [
    0.350661,
    0.350661,
    0.547546,
    0.350661,
    0.438577,
    0.438577,  # left leg
    0.350661,
    0.350661,
    0.547546,
    0.350661,
    0.438577,
    0.438577,  # right leg
    0.547546,
    0.438577,
    0.438577,  # waist
    0.438577,
    0.438577,
    0.438577,
    0.438577,
    0.438577,
    0.074501,
    0.074501,  # left arm
    0.438577,
    0.438577,
    0.438577,
    0.438577,
    0.438577,
    0.074501,
    0.074501,  # right arm
]


@dataclass
class SonicSpec:
    """Centralized, VALIDATE-ON-CLUSTER spec for the SONIC ONNX I/O layout.

    All layout-fragile constants live here so a single edit fixes the bridge if
    the on-cluster validation surfaces a mismatch.
    """

    encoder_obs_dim: int = 1762
    decoder_obs_dim: int = 994
    token_dim: int = 64
    action_dim: int = 29
    history_frames: int = 10  # decoder his_*_10frame_step1
    history_step: int = 1
    motion_frames: int = 10  # encoder motion_*_10frame_step5
    motion_step: int = 5
    encoder_mode_id: int = 0  # g1 encoder mode
    encoder_mode_dim: int = 4
    # Decoder field order within the 994 vector (name, per-frame dim, n_frames).
    # token_state is prepended separately.
    decoder_history_fields: List = field(
        default_factory=lambda: [
            ("base_angular_velocity", 3),
            ("body_joint_positions", 29),
            ("body_joint_velocities", 29),
            ("last_actions", 29),
            ("gravity_dir", 3),
        ]
    )
    # g1-mode encoder field offsets within the 1762 vector: (offset, dim). The
    # encoder obs is the enabled encoder_observations concatenated in yaml order
    # (deploy registry dims sum to exactly 1762). g1 mode (mode_id=0) only *uses*
    # these fields; the other slots (root_z / lowerbody / vr / smpl / wrists) are
    # other-mode inputs the mode-conditioned encoder ignores, so they stay zero.
    encoder_g1_offsets: dict = field(
        default_factory=lambda: {
            "encoder_mode": (0, 4),
            "motion_joint_positions": (4, 290),
            "motion_joint_velocities": (294, 290),
            "motion_anchor_orientation": (601, 60),
        }
    )


def _resolve_sonic_onnx_dir(onnx_dir: Optional[str]) -> Path:
    """Resolve the directory holding ``model_encoder.onnx`` / ``model_decoder.onnx``.

    Order: explicit ``onnx_dir`` -> ``SONIC_ONNX_DIR`` env -> ``PM_ASSET_ROOT``
    relative asset path (where the job runtime bundle materializes DVC assets).
    """
    import os

    candidates: List[Path] = []
    if onnx_dir:
        candidates.append(Path(onnx_dir))
    env_dir = os.environ.get("SONIC_ONNX_DIR")
    if env_dir:
        candidates.append(Path(env_dir))
    pm_root = os.environ.get("PM_ASSET_ROOT")
    if pm_root:
        # PM_ASSET_ROOT = <base>/assets/projects/robust_wbc/pm; the SONIC ONNX is a
        # sibling output at <base>/assets/projects/robust_wbc_sonic.
        candidates.append(Path(pm_root).parent.parent / "robust_wbc_sonic")
    for cand in candidates:
        if (cand / "model_encoder.onnx").is_file() and (cand / "model_decoder.onnx").is_file():
            return cand
    raise FileNotFoundError(
        "Could not locate SONIC encoder/decoder ONNX. Set SONIC_ONNX_DIR (or pass "
        f"onnx_dir) to a directory with model_encoder.onnx + model_decoder.onnx. Tried: {candidates}"
    )


class SonicTeacher:
    """Frozen in-loop SONIC teacher producing joint-position targets (rad).

    Args:
        controlled_dof_names: ProtoMotions controlled-DoF names, in ProtoMotions
            order (the 29 non-hand joints). Used to build the SONIC<->ProtoMotions
            permutation.
        num_envs: Parallel environment count.
        device: Torch device for the returned tensors / history buffers.
        onnx_dir: Directory with the two ONNX files (see ``_resolve_sonic_onnx_dir``).
        spec: Optional override of :class:`SonicSpec`.
    """

    def __init__(
        self,
        controlled_dof_names: List[str],
        num_envs: int,
        device: torch.device,
        onnx_dir: Optional[str] = None,
        spec: Optional[SonicSpec] = None,
    ):
        self.spec = spec or SonicSpec()
        self.num_envs = num_envs
        self.device = device
        self.controlled_dof_names = list(controlled_dof_names)
        assert len(self.controlled_dof_names) == self.spec.action_dim, (
            f"SONIC teacher expects {self.spec.action_dim} controlled DoFs, got " f"{len(self.controlled_dof_names)}"
        )

        # Permutation SONIC-order -> ProtoMotions-order, and its inverse.
        pm_index = {name: i for i, name in enumerate(self.controlled_dof_names)}
        missing = [j for j in SONIC_JOINT_ORDER if j not in pm_index]
        assert not missing, f"SONIC joints absent from controlled DoFs: {missing}"
        # sonic_to_pm[k] = index in ProtoMotions order of the k-th SONIC joint.
        self.sonic_to_pm = torch.tensor([pm_index[j] for j in SONIC_JOINT_ORDER], dtype=torch.long, device=device)
        # pm_to_sonic[i] = index in SONIC order of the i-th ProtoMotions joint.
        sonic_index = {name: i for i, name in enumerate(SONIC_JOINT_ORDER)}
        self.pm_to_sonic = torch.tensor(
            [sonic_index[j] for j in self.controlled_dof_names], dtype=torch.long, device=device
        )

        self.sonic_default = torch.tensor(_SONIC_DEFAULT_ANGLES, dtype=torch.float, device=device)
        self.sonic_action_scale = torch.tensor(_SONIC_ACTION_SCALE, dtype=torch.float, device=device)
        self.isaaclab_to_mujoco = torch.tensor(_ISAACLAB_TO_MUJOCO, dtype=torch.long, device=device)

        self._sessions_ready = False
        self._onnx_dir = onnx_dir
        # Per-env history ring buffers (SONIC joint order), allocated lazily on reset.
        self._hist: dict = {}
        self._last_action_sonic = torch.zeros(num_envs, self.spec.action_dim, device=device)

    # ------------------------------------------------------------------
    # ONNX session management
    # ------------------------------------------------------------------
    def _ensure_sessions(self) -> None:
        if self._sessions_ready:
            return
        try:
            import onnxruntime as ort
        except ImportError as exc:  # pragma: no cover - depends on image
            raise ImportError(
                "onnxruntime is required to run the SONIC teacher in-loop. Add "
                "onnxruntime-gpu to the training image."
            ) from exc

        onnx_dir = _resolve_sonic_onnx_dir(self._onnx_dir)
        providers = (
            ["CUDAExecutionProvider", "CPUExecutionProvider"]
            if self.device.type == "cuda"
            else ["CPUExecutionProvider"]
        )
        so = ort.SessionOptions()
        so.log_severity_level = 3
        self._enc = ort.InferenceSession(str(onnx_dir / "model_encoder.onnx"), so, providers=providers)
        self._dec = ort.InferenceSession(str(onnx_dir / "model_decoder.onnx"), so, providers=providers)
        self._enc_in = self._enc.get_inputs()[0].name
        self._enc_out = self._enc.get_outputs()[0].name
        self._dec_in = self._dec.get_inputs()[0].name
        self._dec_out = self._dec.get_outputs()[0].name
        self._sessions_ready = True
        log.info(f"SONIC teacher ONNX loaded from {onnx_dir} (providers={providers}).")

    def _run(self, session, in_name: str, out_name: str, obs: Tensor) -> Tensor:
        """Run an ONNX session on a torch tensor, returning a torch tensor.

        The GEAR-SONIC deploy ONNX has a hard-wired batch dimension of 1 (internal
        reshapes bake in batch=1), so a batched input is run one env at a time and
        the results are stacked. This is a per-env loop -- fine at modest env counts
        but a throughput bottleneck at large NUM_ENVS; scaling needs a dynamic-batch
        re-export of SONIC (or a ported torch teacher).
        """
        arr = obs.detach().cpu().numpy().astype(np.float32)
        if arr.shape[0] == 1:
            out = session.run([out_name], {in_name: arr})[0]
        else:
            out = np.concatenate(
                [session.run([out_name], {in_name: arr[i : i + 1]})[0] for i in range(arr.shape[0])],
                axis=0,
            )
        return torch.from_numpy(out).to(self.device)

    # ------------------------------------------------------------------
    # History management
    # ------------------------------------------------------------------
    def _alloc_history(self) -> None:
        n, f = self.num_envs, self.spec.history_frames
        self._hist = {
            "base_angular_velocity": torch.zeros(n, f, 3, device=self.device),
            "body_joint_positions": torch.zeros(n, f, self.spec.action_dim, device=self.device),
            "body_joint_velocities": torch.zeros(n, f, self.spec.action_dim, device=self.device),
            "last_actions": torch.zeros(n, f, self.spec.action_dim, device=self.device),
            "gravity_dir": torch.zeros(n, f, 3, device=self.device),
        }

    def reset(self, env_ids: Optional[Tensor], frame: dict) -> None:
        """Fill (reset) the history of ``env_ids`` with the current frame.

        Args:
            env_ids: Indices to reset (None = all).
            frame: Dict with current-step per-field tensors in SONIC joint order
                (keys of ``spec.decoder_history_fields``), each ``(num_envs, dim)``.
        """
        if not self._hist:
            self._alloc_history()
        if env_ids is None:
            env_ids = torch.arange(self.num_envs, device=self.device)
        for key, buf in self._hist.items():
            # Broadcast current value across all history frames for the reset envs.
            buf[env_ids] = frame[key][env_ids].unsqueeze(1).expand(-1, self.spec.history_frames, -1)
        self._last_action_sonic[env_ids] = 0.0

    def reset_history(self, env_ids: Optional[Tensor]) -> None:
        """Zero the history + last-action of ``env_ids`` (called on env resets).

        Buffers refill over the next ``history_frames`` control steps; zeroing is a
        cheap, order-free approximation to re-seeding with the post-reset state.
        """
        if not self._hist:
            self._alloc_history()
        if env_ids is None or (torch.is_tensor(env_ids) and env_ids.numel() == 0):
            if env_ids is None:
                env_ids = torch.arange(self.num_envs, device=self.device)
            else:
                return
        for buf in self._hist.values():
            buf[env_ids] = 0.0
        self._last_action_sonic[env_ids] = 0.0

    def _push_history(self, frame: dict) -> None:
        """Roll the ring buffers and insert ``frame`` at index 0 (NEWEST-FIRST).

        SONIC's deploy gathers histories newest-first (index 0 = current frame,
        index 9 = oldest), so the buffer keeps the newest at the front.
        """
        for key, buf in self._hist.items():
            buf[:, 1:] = buf[:, :-1].clone()
            buf[:, 0] = frame[key]

    # ------------------------------------------------------------------
    # Observation assembly
    # ------------------------------------------------------------------
    def _build_decoder_obs(self, token: Tensor) -> Tensor:
        """Concatenate token + flattened 10-frame histories into the 994 vector."""
        parts = [token]
        for name, _dim in self.spec.decoder_history_fields:
            # (num_envs, frames, dim) -> (num_envs, frames*dim), newest-first.
            parts.append(self._hist[name].reshape(self.num_envs, -1))
        obs = torch.cat(parts, dim=-1)
        assert (
            obs.shape[-1] == self.spec.decoder_obs_dim
        ), f"decoder obs dim {obs.shape[-1]} != {self.spec.decoder_obs_dim}"
        return obs

    def _build_encoder_obs(self, motion: dict) -> Tensor:
        """Build the padded 1762 encoder vector for g1 mode from motion windows.

        Args:
            motion: Dict with ``motion_joint_positions`` / ``motion_joint_velocities``
                each ``(num_envs, motion_frames, 29)`` (SONIC joint order) and
                ``motion_anchor_orientation`` ``(num_envs, motion_frames, 6)``.
        """
        n = self.num_envs
        off = self.spec.encoder_g1_offsets
        obs = torch.zeros(n, self.spec.encoder_obs_dim, device=self.device)

        # encoder_mode_4: one-hot where entry 0 holds mode_id (g1 => 0 => all zeros).
        o, _ = off["encoder_mode"]
        obs[:, o] = float(self.spec.encoder_mode_id)

        for key in ("motion_joint_positions", "motion_joint_velocities", "motion_anchor_orientation"):
            o, d = off[key]
            flat = motion[key].reshape(n, -1)
            assert flat.shape[-1] == d, f"encoder field {key}: got {flat.shape[-1]}, expected {d}"
            obs[:, o : o + d] = flat
        return obs

    # ------------------------------------------------------------------
    # Main entry point
    # ------------------------------------------------------------------
    def _pm_to_sonic_joints(self, x: Tensor) -> Tensor:
        """Reorder a ``(..., 29)`` per-joint tensor from ProtoMotions to SONIC order."""
        return x.index_select(-1, self.sonic_to_pm)

    @torch.no_grad()
    def act(self, proprio_frame: dict, motion: dict) -> Tensor:
        """Query SONIC and return joint-position targets (rad), ProtoMotions order.

        All per-joint inputs are supplied in **ProtoMotions controlled-DoF order**
        and permuted to SONIC order internally.

        Args:
            proprio_frame: Current-step proprioception, keys: ``base_angular_velocity``
                (n,3), ``body_joint_positions`` (n,29), ``body_joint_velocities``
                (n,29), ``gravity_dir`` (n,3).
            motion: Encoder motion windows, keys ``motion_joint_positions`` /
                ``motion_joint_velocities`` (n, motion_frames, 29) and
                ``motion_anchor_orientation`` (n, motion_frames, 6).

        Returns:
            ``(num_envs, 29)`` joint-position targets in radians, ProtoMotions order.
        """
        self._ensure_sessions()
        if not self._hist:
            self._alloc_history()

        # Reorder per-joint fields PM -> SONIC; append current proprio (+ previous
        # SONIC-order action) before building the decoder obs.
        frame = {
            "base_angular_velocity": proprio_frame["base_angular_velocity"],
            "gravity_dir": proprio_frame["gravity_dir"],
            "body_joint_positions": self._pm_to_sonic_joints(proprio_frame["body_joint_positions"]),
            "body_joint_velocities": self._pm_to_sonic_joints(proprio_frame["body_joint_velocities"]),
            "last_actions": self._last_action_sonic,
        }
        # Motion windows arrive flattened (n, F*dim) from the obs buffer; reshape to
        # (n, F, dim), permute the per-joint fields PM -> SONIC.
        f, d = self.spec.motion_frames, self.spec.action_dim
        motion = {
            "motion_joint_positions": self._pm_to_sonic_joints(
                motion["motion_joint_positions"].reshape(self.num_envs, f, d)
            ),
            "motion_joint_velocities": self._pm_to_sonic_joints(
                motion["motion_joint_velocities"].reshape(self.num_envs, f, d)
            ),
            "motion_anchor_orientation": motion["motion_anchor_orientation"].reshape(self.num_envs, f, 6),
        }
        self._push_history(frame)

        token = self._run(self._enc, self._enc_in, self._enc_out, self._build_encoder_obs(motion))
        raw_action = self._run(self._dec, self._dec_in, self._dec_out, self._build_decoder_obs(token))
        # The decoder ONNX emits action in MuJoCo order; the history's last_actions
        # field is kept in that native order (deploy: last_action[i]=floatarr[i]).
        self._last_action_sonic = raw_action

        # Remap MuJoCo -> IsaacLab (deploy: action[i]=floatarr[isaaclab_to_mujoco[i]]),
        # decode to joint targets (rad, IsaacLab/SONIC order), then permute to PM order.
        action_il = raw_action[:, self.isaaclab_to_mujoco]
        target_sonic = self.sonic_default[None] + self.sonic_action_scale[None] * action_il
        target_pm = target_sonic[:, self.pm_to_sonic]
        return target_pm

    # ------------------------------------------------------------------
    # Validation
    # ------------------------------------------------------------------
    def self_check(self) -> None:
        """Assert the ONNX I/O shapes match the spec; run once at setup."""
        self._ensure_sessions()
        enc_shape = self._enc.get_inputs()[0].shape[-1]
        dec_shape = self._dec.get_inputs()[0].shape[-1]
        dec_out = self._dec.get_outputs()[0].shape[-1]
        assert (
            enc_shape == self.spec.encoder_obs_dim
        ), f"encoder ONNX expects {enc_shape} obs, spec says {self.spec.encoder_obs_dim}"
        assert (
            dec_shape == self.spec.decoder_obs_dim
        ), f"decoder ONNX expects {dec_shape} obs, spec says {self.spec.decoder_obs_dim}"
        assert (
            dec_out == self.spec.action_dim
        ), f"decoder ONNX emits {dec_out} actions, spec says {self.spec.action_dim}"
        log.info("SONIC teacher self-check passed (ONNX I/O shapes match spec).")
