# SPDX-License-Identifier: Apache-2.0
"""MCC per-hand external-force estimator (Jacobian-transpose wrench, no force sensor).

Extracted from ``force_track_policy.py`` so it can be reused WITHOUT importing the robojudo
policy stack -- in particular by ``characterize_mcc_force.py``, which runs in the plain MCC
env to derive the training-side ``F_meas`` corruption (bias/noise) from a free-space log.

Depends only on numpy + ``minimalist_compliance_control`` (mujoco); no robojudo import.
"""

from __future__ import annotations

import math
import sys

import numpy as np

# Arm joints per MCC hand site for the G1 (matches minimalist_compliance_control/config/g1.gin).
G1_ARM_JOINTS_BY_SITE: dict[str, list[str]] = {
    "left_palm": [
        "left_shoulder_pitch_joint",
        "left_shoulder_roll_joint",
        "left_shoulder_yaw_joint",
        "left_elbow_joint",
        "left_wrist_roll_joint",
        "left_wrist_pitch_joint",
        "left_wrist_yaw_joint",
    ],
    "right_palm": [
        "right_shoulder_pitch_joint",
        "right_shoulder_roll_joint",
        "right_shoulder_yaw_joint",
        "right_elbow_joint",
        "right_wrist_roll_joint",
        "right_wrist_pitch_joint",
        "right_wrist_yaw_joint",
    ],
}


class MccHandForceEstimator:
    """Per-hand external-force estimate from motor torques via MCC.

    Wraps ``minimalist_compliance_control``'s ``WrenchSim`` + ``estimate_wrench`` (the same
    Jacobian-transpose math as ``ComplianceController.step``, minus the compliance reference /
    IK we don't need). Per control step it loads the current robot pose into a standalone
    MuJoCo model, computes each hand-site Jacobian and the gravity/bias torque, and solves
    ``J^T F = tau_ext`` for the world-frame contact force, which it rotates into the torso-yaw
    frame to match the policy's obs convention.

    NOTE the sign: ``tau_ext = -(tau - bias)`` yields the wrench the OBJECT exerts on the ROBOT
    (the reaction). Callers that want the robot->object convention (the training ``F_meas``)
    must negate the result (the deploy policy does, via ``hand_force_meas_sign``).
    """

    def __init__(
        self,
        mcc_root: str,
        scene_xml: str,
        onnx_joint_names: list[str],
        hand_site_names: list[str],
        arm_joint_names_by_site: dict[str, list[str]],
        torque_ema_alpha: float = 0.1,
        hand_payload_mass: float = 0.0,
        hand_payload_com: tuple[float, float, float] = (0.0, 0.0, 0.0),
    ):
        if mcc_root and mcc_root not in sys.path:
            sys.path.insert(0, mcc_root)
        from minimalist_compliance_control.wrench_estimation import (  # noqa: PLC0415
            WrenchEstimateConfig,
            estimate_wrench,
        )
        from minimalist_compliance_control.wrench_sim import WrenchSim, WrenchSimConfig  # noqa: PLC0415

        self._estimate_wrench = estimate_wrench
        self._cfg = WrenchEstimateConfig()
        self._sim = WrenchSim(WrenchSimConfig(xml_path=scene_xml, site_names=tuple(hand_site_names), fixed_base=False))
        self._model = self._sim.model
        self._hand_sites = list(hand_site_names)
        self._alpha = float(torque_ema_alpha)
        self._tau_ema: np.ndarray | None = None

        import mujoco  # noqa: PLC0415

        # End-effector payload: the bare G1 arm MJCF has no mass for the attached hand (the
        # rubber_hand is a visual-only geom), so gravity comp under-cancels the real arm's weight
        # -> a persistent phantom wrench at the hand (mostly +z). Add the real end-effector mass
        # (e.g. Dex3 ~0.53 kg/hand) to each hand-site's parent body (wrist_yaw_link), recomputing
        # the composite mass + COM so qfrc_bias's gravity term matches the loaded robot. Only mass
        # + COM matter here (inertia affects Coriolis, which is 0 at qvel=0). No-op when mass<=0.
        self._add_hand_payload(mujoco, float(hand_payload_mass), tuple(hand_payload_com))

        # ONNX-joint -> model qpos address (name-based; robust to joint reordering).
        self._qpos_map: list[tuple[int, int]] = []  # (onnx_idx, qpos_adr)
        for onnx_i, name in enumerate(onnx_joint_names):
            jid = mujoco.mj_name2id(self._model, mujoco.mjtObj.mjOBJ_JOINT, name)
            if jid >= 0:
                self._qpos_map.append((onnx_i, int(self._model.jnt_qposadr[jid])))

        # Per-site arm-joint DOF indices (nv-aligned, for J columns + bias) and the ONNX
        # indices of those same joints (to pull their motor torques).
        self._arm_dof_idx: dict[str, np.ndarray] = {}
        self._arm_onnx_idx: dict[str, np.ndarray] = {}
        onnx_pos = {n: i for i, n in enumerate(onnx_joint_names)}
        for site in self._hand_sites:
            names = list(arm_joint_names_by_site[site])
            self._arm_dof_idx[site] = self._sim.joint_dof_indices(names)
            self._arm_onnx_idx[site] = np.array([onnx_pos[n] for n in names], dtype=np.int64)

    def _add_hand_payload(self, mujoco, mass: float, com: tuple[float, float, float]) -> None:
        """Lump an end-effector payload (mass at COM, in the wrist body frame) into each hand
        site's parent body's inertial, so the gravity model matches the real robot. In-place edit
        of the loaded model; only body_mass + body_ipos (COM) are updated. No-op for mass<=0."""
        if mass <= 0.0:
            return
        pcom = np.asarray(com, dtype=np.float64)
        done = set()
        for site in self._hand_sites:
            sid = mujoco.mj_name2id(self._model, mujoco.mjtObj.mjOBJ_SITE, site)
            if sid < 0:
                continue
            bid = int(self._model.site_bodyid[sid])
            if bid in done:
                continue
            done.add(bid)
            bm = float(self._model.body_mass[bid])
            bcom = np.asarray(self._model.body_ipos[bid], dtype=np.float64)
            new_mass = bm + mass
            new_com = (bm * bcom + mass * pcom) / new_mass
            self._model.body_mass[bid] = new_mass
            self._model.body_ipos[bid] = new_com
            bname = mujoco.mj_id2name(self._model, mujoco.mjtObj.mjOBJ_BODY, bid)
            print(
                f"[MccHandForceEstimator] hand payload +{mass:.3f} kg on '{bname}' "
                f"(site '{site}'): mass {bm:.3f}->{new_mass:.3f} kg, "
                f"COM {bcom.round(4).tolist()}->{new_com.round(4).tolist()}",
                flush=True,
            )

    @staticmethod
    def _yaw_of(quat_xyzw: np.ndarray) -> float:
        x, y, z, w = (float(v) for v in quat_xyzw)
        return math.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))

    @staticmethod
    def _xyzw_to_wxyz(q: np.ndarray) -> np.ndarray:
        return np.array([q[3], q[0], q[1], q[2]], dtype=np.float64)

    def estimate(
        self,
        dof_pos: np.ndarray,
        base_quat_xyzw: np.ndarray,
        tau_est: np.ndarray,
        anchor_quat_xyzw: np.ndarray,
    ) -> np.ndarray:
        """Return the measured per-hand force ``[H, 3]`` in the torso-yaw frame (Newtons)."""
        H = len(self._hand_sites)
        out = np.zeros((H, 3), dtype=np.float32)

        # EMA-smooth the motor torque (mirrors ControllerConfig.motor_torque_ema_alpha).
        tau_est = np.asarray(tau_est, dtype=np.float32)
        if self._tau_ema is None or self._tau_ema.shape != tau_est.shape:
            self._tau_ema = tau_est.copy()
        else:
            self._tau_ema = self._alpha * tau_est + (1.0 - self._alpha) * self._tau_ema
        tau = self._tau_ema

        # Load the current pose into the standalone model. Base position is irrelevant to
        # the site Jacobian (translation-invariant); base ORIENTATION is not, so set it.
        qpos = np.zeros(self._model.nq, dtype=np.float32)
        qpos[3:7] = self._xyzw_to_wxyz(np.asarray(base_quat_xyzw, dtype=np.float64))
        for onnx_i, adr in self._qpos_map:
            qpos[adr] = dof_pos[onnx_i]
        self._sim.set_qpos(qpos)
        self._sim.forward()
        bias = self._sim.bias_torque()

        yaw = self._yaw_of(np.asarray(anchor_quat_xyzw, dtype=np.float64))
        cos_y, sin_y = math.cos(yaw), math.sin(yaw)
        for h, site in enumerate(self._hand_sites):
            jacp, jacr = self._sim.site_jacobian(site)
            dof_idx = self._arm_dof_idx[site]
            tau_raw = tau[self._arm_onnx_idx[site]]
            tau_ext = -(tau_raw - bias[dof_idx])
            site_rot = self._sim.data.site_xmat[self._sim.site_ids[site]].reshape(3, 3)
            wrench = self._estimate_wrench(jacp[:, dof_idx], jacr[:, dof_idx], tau_ext, site_rot, self._cfg)
            fx, fy, fz = float(wrench[0]), float(wrench[1]), float(wrench[2])
            # World -> torso-yaw frame: R_z(-yaw) (z unchanged).
            out[h, 0] = cos_y * fx + sin_y * fy
            out[h, 1] = -sin_y * fx + cos_y * fy
            out[h, 2] = fz
        return out


__all__ = ["G1_ARM_JOINTS_BY_SITE", "MccHandForceEstimator"]
