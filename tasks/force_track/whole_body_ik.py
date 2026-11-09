# SPDX-License-Identifier: Apache-2.0
"""Whole-body force IK for the force-exertion task (non-QP, SoftMimic-style).

BRACE's runtime ``ArmIK`` (tasks/force_track/arm_ik.py) solves ONLY the arm chain
(position-only, 3 DLS iters) and leaves the base/legs on the reference -- whole-body
bracing is delegated to RL. SoftMimic instead solves a full whole-body IK OFFLINE
(mink QP) so the *reference itself* is statically balanced against the force: the pushed
hand is displaced, the CoM leans to counter the reaction moment, and the feet stay
planted. This module ports that whole-body solve to BRACE's G1 WITHOUT a QP -- it is a
weighted multi-task damped-least-squares (Gauss-Newton) solver built on MuJoCo's analytic
body/CoM Jacobians. It is meant for OFFLINE augmentation/visualization (per-frame CPU),
mirroring SoftMimic's pipeline; the batched GPU ArmIK stays the online path.

Exertion vs compliance sign convention (see the force_track docstrings): to EXERT a
commanded hand force ``F_cmd`` against an object of stiffness ``K`` the wrist must LEAD the
reference by ``+F_cmd/K`` (into the contact). The object's REACTION on the body is
``R = -F_cmd``; static balance is against ``R``. So:

    hand_target = x_ref_hand + F_cmd / K          # lead into the push
    com_target  = cop_aware(x_ref_com, R=-F_cmd)  # lean into the push (balance the reaction)

Tasks (weights mirror SoftMimic's mink costs, scaled for DLS):

  * forced hand  -> displaced target        (position, weight ~5)
  * both feet    -> reference pose           (position ~2.5 + orientation ~0.5): stay planted
  * whole-body CoM -> CoP-aware target       (position ~0.5): static balance vs the reaction
  * posture      -> reference joint angles   (small): resolve the redundancy near the reference
  * pelvis       -> reference orientation    (small): keep the torso from flopping

All tasks are stacked into one weighted least-squares system and solved with a damped
Gauss-Newton step ``dq = (JᵀWJ + λ²I)⁻¹ JᵀW e`` integrated with ``mj_integratePos`` (which
handles the free-joint quaternion), joint limits clamped each iteration.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Tuple

import mujoco
import numpy as np

_G = 9.81


@dataclass
class WholeBodyIKConfig:
    hand_body_names: Tuple[str, str] = ("left_rubber_hand", "right_rubber_hand")
    foot_body_names: Tuple[str, str] = ("left_ankle_roll_link", "right_ankle_roll_link")
    root_body_name: str = "pelvis"  # subtree root == whole-robot CoM
    num_iters: int = 40  # offline; converge well
    damping: float = 0.05  # DLS lambda (rad·s or m·s in the velocity step)
    step_size: float = 1.0  # Gauss-Newton step scale (integrated as a velocity)
    # Task weights (sqrt-applied to the stacked system == least-squares weights).
    w_hand: float = 5.0
    # Hand ORIENTATION task (0.0 = off, legacy position-only hand). See WholeBodyForceIKPM's
    # w_hand_ori -- this is the offline/MuJoCo mirror of the same task, kept in sync so the viz
    # and the online solver agree on what x_priv's wrist rotation is.
    w_hand_ori: float = 0.0
    w_foot_pos: float = 2.5
    w_foot_ori: float = 0.5
    w_com_xy: float = 0.5
    w_com_z: float = 0.1  # vertical CoM is barely constrained by balance; keep it soft
    w_posture: float = 0.02
    w_pelvis_ori: float = 0.05
    # Cap the CoM lean so the target stays inside a sane support region (m). The reaction
    # moment can demand a lean well outside the feet at large forces; clamping keeps the
    # balanced target physically sensible (SoftMimic instead rejects such frames).
    com_shift_max: float = 0.12


def _quat_mul(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Hamilton product of two wxyz quaternions."""
    w0, x0, y0, z0 = a
    w1, x1, y1, z1 = b
    return np.array(
        [
            w0 * w1 - x0 * x1 - y0 * y1 - z0 * z1,
            w0 * x1 + x0 * w1 + y0 * z1 - z0 * y1,
            w0 * y1 - x0 * z1 + y0 * w1 + z0 * x1,
            w0 * z1 + x0 * y1 - y0 * x1 + z0 * w1,
        ]
    )


def _quat_conj(q: np.ndarray) -> np.ndarray:
    return np.array([q[0], -q[1], -q[2], -q[3]])


def _quat_err_world(q_target: np.ndarray, q_current: np.ndarray) -> np.ndarray:
    """World-frame rotation-vector error (axis*angle) rotating current -> target.

    Matches MuJoCo's ``jacr`` convention: ``jacr @ dq`` is the body's world angular
    velocity, so the orientation residual must also be the world-frame rotation vector of
    the relative rotation ``q_target ⊗ q_current⁻¹``.
    """
    q_rel = _quat_mul(q_target, _quat_conj(q_current))
    if q_rel[0] < 0.0:
        q_rel = -q_rel  # shortest arc
    w = float(np.clip(q_rel[0], -1.0, 1.0))
    angle = 2.0 * np.arccos(w)
    s = np.sqrt(max(1.0 - w * w, 1e-12))
    if s < 1e-8:
        return np.zeros(3)
    axis = q_rel[1:] / s
    return axis * angle


def cop_aware_com_target(
    ref_com: np.ndarray,
    left_foot_pos: np.ndarray,
    right_foot_pos: np.ndarray,
    force_app_pos: np.ndarray,
    reaction_force: np.ndarray,
    total_mass: float,
    reaction_torque: Optional[np.ndarray] = None,
    shift_max: float = 0.12,
) -> np.ndarray:
    """CoP-aware CoM target (ported from SoftMimic ``physics.calculate_cop_aware_com_target``).

    Balances the horizontal moment of the external wrench on the body about the mid-foot CoP
    by shifting the CoM (gravity lever). For EXERTION pass ``reaction_force = -F_cmd`` (the
    object's reaction on the hand): the CoM leans toward the push, keeping the robot balanced
    while it pushes. ``ref_com`` is assumed balanced at zero force, so this returns the
    absolute target = ref_com + horizontal shift (z unchanged).
    """
    target_cop = 0.5 * (left_foot_pos + right_foot_pos)
    lever = force_app_pos - target_cop
    moment = np.cross(lever, reaction_force)
    if reaction_torque is not None:
        moment = moment + reaction_torque
    mg = total_mass * _G
    if mg < 1e-3:
        return ref_com.copy()
    shift = np.array([-moment[1] / mg, moment[0] / mg, 0.0])
    n = np.linalg.norm(shift[:2])
    if n > shift_max:
        shift[:2] *= shift_max / n
    return ref_com + shift


@dataclass
class IKResult:
    qpos: np.ndarray  # solved configuration [nq]
    hand_residual: float  # ||hand - target|| (m)
    com_residual: float  # ||com_xy - target_xy|| (m)
    foot_residual: float  # max foot position drift from reference (m)
    com_ref: np.ndarray  # reference CoM [3]
    com_solved: np.ndarray  # solved CoM [3]
    com_target: np.ndarray  # CoP-aware CoM target [3]


class WholeBodyForceIK:
    """MuJoCo-Jacobian weighted-DLS whole-body force IK (non-QP)."""

    def __init__(self, model: mujoco.MjModel, config: Optional[WholeBodyIKConfig] = None):
        self.model = model
        self.cfg = config or WholeBodyIKConfig()
        self.data = mujoco.MjData(model)
        self.total_mass = float(sum(model.body_mass))
        self.nv = model.nv

        def bid(name: str) -> int:
            i = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, name)
            if i < 0:
                raise ValueError(f"body '{name}' not in model")
            return i

        self.hand_ids = {n: bid(n) for n in self.cfg.hand_body_names}
        self.foot_ids = [bid(n) for n in self.cfg.foot_body_names]
        self.root_id = bid(self.cfg.root_body_name)

        # Actuated hinge joints (exclude the free base): (qpos_adr, dof_adr, lo, hi).
        self._posture: List[Tuple[int, int, float, float]] = []
        for j in range(model.njnt):
            if model.jnt_type[j] == mujoco.mjtJoint.mjJNT_FREE:
                continue
            qadr = int(model.jnt_qposadr[j])
            dadr = int(model.jnt_dofadr[j])
            if model.jnt_limited[j]:
                lo, hi = float(model.jnt_range[j, 0]), float(model.jnt_range[j, 1])
            else:
                lo, hi = -np.inf, np.inf
            self._posture.append((qadr, dadr, lo, hi))

        # Scratch Jacobians (3 x nv).
        self._jp = np.zeros((3, self.nv))
        self._jr = np.zeros((3, self.nv))

    # ------------------------------------------------------------------ helpers
    def _fk(self, qpos: np.ndarray) -> None:
        self.data.qpos[:] = qpos
        mujoco.mj_kinematics(self.model, self.data)
        mujoco.mj_comPos(self.model, self.data)  # subtree_com + cdof for the Jacobians

    def _jac_body_pos(self, body_id: int) -> np.ndarray:
        mujoco.mj_jacBody(self.model, self.data, self._jp, self._jr, body_id)
        return self._jp.copy()

    def _jac_body_posrot(self, body_id: int) -> Tuple[np.ndarray, np.ndarray]:
        mujoco.mj_jacBody(self.model, self.data, self._jp, self._jr, body_id)
        return self._jp.copy(), self._jr.copy()

    def _jac_com(self, body_id: int) -> np.ndarray:
        jac = np.zeros((3, self.nv))
        mujoco.mj_jacSubtreeCom(self.model, self.data, jac, body_id)
        return jac

    # ------------------------------------------------------------------ solve
    def solve(
        self,
        qpos_ref: np.ndarray,
        hand_name: str,
        force_cmd_world: np.ndarray,
        stiffness: float,
        reaction_torque: Optional[np.ndarray] = None,
        use_com_lean: bool = True,
        use_com_clamp: bool = True,
        use_joint_limits: bool = True,
        foot_target_pos: Optional[List[np.ndarray]] = None,
        foot_target_quat: Optional[List[np.ndarray]] = None,
        root_target_pos: Optional[np.ndarray] = None,
        base_target_quat: Optional[np.ndarray] = None,
        w_base_pos: float = 0.0,
    ) -> IKResult:
        """Solve the whole-body force IK for one frame.

        Args:
            qpos_ref: reference configuration [nq] (the unforced pose).
            hand_name: which hand exerts the force (key in ``hand_body_names``).
            force_cmd_world: commanded exerted force in the WORLD frame [3] (N).
            stiffness: contact stiffness K (N/m); the hand leads by ``F_cmd/K``.
            reaction_torque: optional external torque on the body [3] (N·m).

        TERRAIN CONFORM (all optional; default None == the force behaviour above): pass
        ``foot_target_pos``/``foot_target_quat`` [F][3]/[F][4 wxyz] to re-plant the feet on a
        slope (lifted to the terrain height, sole rotated to the slope normal), ``root_target_pos``
        [3] + ``w_base_pos`` > 0 to lift the base onto the terrain, and ``base_target_quat`` [4
        wxyz] to tilt (or keep upright) the torso. Combine with ``use_com_lean=False`` and a zero
        force for a pure terrain conform (no push, no reaction to balance).

        Returns:
            IKResult with the solved qpos and convergence diagnostics.
        """
        cfg = self.cfg
        F = np.asarray(force_cmd_world, dtype=float).reshape(3)
        hand_id = self.hand_ids[hand_name]

        # --- reference targets (single FK pass at the unforced pose) ---
        self._fk(qpos_ref)
        ref_hand = self.data.xpos[hand_id].copy()
        ref_hand_quat = self.data.xquat[hand_id].copy()
        ref_com = self.data.subtree_com[self.root_id].copy()
        foot_ref_pos = [self.data.xpos[i].copy() for i in self.foot_ids]
        foot_ref_quat = [self.data.xquat[i].copy() for i in self.foot_ids]
        pelvis_id = self.root_id
        pelvis_ref_quat = self.data.xquat[pelvis_id].copy()

        # Effective feet / base targets: the reference pose unless a terrain conform overrides them.
        foot_tgt_pos = foot_ref_pos if foot_target_pos is None else [np.asarray(p, float) for p in foot_target_pos]
        foot_tgt_quat = foot_ref_quat if foot_target_quat is None else [np.asarray(r, float) for r in foot_target_quat]
        pelvis_tgt_quat = pelvis_ref_quat if base_target_quat is None else np.asarray(base_target_quat, float)

        # exertion: hand LEADS +F/K into the push; body balances the REACTION -F.
        hand_target = ref_hand + F / max(stiffness, 1e-6)
        # Component toggles let a caller build up the pose one adjustment at a time (lead ->
        # +brace -> +limits): the CoM-lean task and the com_shift_max clamp can each be disabled.
        if use_com_lean:
            com_target = cop_aware_com_target(
                ref_com,
                foot_ref_pos[0],
                foot_ref_pos[1],
                ref_hand,
                -F,
                self.total_mass,
                reaction_torque,
                shift_max=(cfg.com_shift_max if use_com_clamp else float("inf")),
            )
        else:
            com_target = ref_com.copy()

        q = qpos_ref.copy()
        lam2 = cfg.damping * cfg.damping
        eye = np.eye(self.nv)

        for _ in range(cfg.num_iters):
            self._fk(q)
            rows_J: List[np.ndarray] = []
            rows_e: List[np.ndarray] = []

            # forced hand -> displaced target (position)
            Jp = self._jac_body_pos(hand_id)
            e = hand_target - self.data.xpos[hand_id]
            rows_J.append(np.sqrt(cfg.w_hand) * Jp)
            rows_e.append(np.sqrt(cfg.w_hand) * e)

            # forced hand -> REFERENCE orientation (opt-in). Mirrors WholeBodyForceIKPM's
            # w_hand_ori: displace the hand's POSITION by the lead, not its rotation, so the
            # arm's redundant DOFs (the wrist) stay on the reference instead of drifting.
            if cfg.w_hand_ori > 0.0:
                _, Jr_hand = self._jac_body_posrot(hand_id)
                er = _quat_err_world(ref_hand_quat, self.data.xquat[hand_id])
                rows_J.append(np.sqrt(cfg.w_hand_ori) * Jr_hand)
                rows_e.append(np.sqrt(cfg.w_hand_ori) * er)

            # feet planted (position + orientation) -- on the slope surface for a terrain conform
            for k, fid in enumerate(self.foot_ids):
                Jp, Jr = self._jac_body_posrot(fid)
                ep = foot_tgt_pos[k] - self.data.xpos[fid]
                er = _quat_err_world(foot_tgt_quat[k], self.data.xquat[fid])
                rows_J.append(np.sqrt(cfg.w_foot_pos) * Jp)
                rows_e.append(np.sqrt(cfg.w_foot_pos) * ep)
                rows_J.append(np.sqrt(cfg.w_foot_ori) * Jr)
                rows_e.append(np.sqrt(cfg.w_foot_ori) * er)

            # floating-base position -> terrain-lifted root target (terrain conform only)
            if root_target_pos is not None and w_base_pos > 0.0:
                Jp = self._jac_body_pos(pelvis_id)
                ep = np.asarray(root_target_pos, float) - self.data.xpos[pelvis_id]
                rows_J.append(np.sqrt(w_base_pos) * Jp)
                rows_e.append(np.sqrt(w_base_pos) * ep)

            # whole-body CoM -> CoP-aware target (per-axis weight: xy strong, z soft)
            if use_com_lean:
                Jc = self._jac_com(self.root_id)
                ec = com_target - self.data.subtree_com[self.root_id]
                w_com = np.array([cfg.w_com_xy, cfg.w_com_xy, cfg.w_com_z])
                rows_J.append(np.sqrt(w_com)[:, None] * Jc)
                rows_e.append(np.sqrt(w_com) * ec)

            # pelvis orientation regularization (upright, or a partial slope tilt for terrain conform)
            _, Jr = self._jac_body_posrot(pelvis_id)
            er = _quat_err_world(pelvis_tgt_quat, self.data.xquat[pelvis_id])
            rows_J.append(np.sqrt(cfg.w_pelvis_ori) * Jr)
            rows_e.append(np.sqrt(cfg.w_pelvis_ori) * er)

            # posture regularization toward the reference joint angles
            Jpost = np.zeros((len(self._posture), self.nv))
            epost = np.zeros(len(self._posture))
            for r, (qadr, dadr, _lo, _hi) in enumerate(self._posture):
                Jpost[r, dadr] = 1.0
                epost[r] = qpos_ref[qadr] - q[qadr]
            rows_J.append(np.sqrt(cfg.w_posture) * Jpost)
            rows_e.append(np.sqrt(cfg.w_posture) * epost)

            J = np.vstack(rows_J)  # [sum_rows, nv]
            err = np.concatenate(rows_e)  # [sum_rows]

            # damped Gauss-Newton normal equations: (JᵀJ + λ²I) dq = Jᵀe
            JT = J.T
            dq = np.linalg.solve(JT @ J + lam2 * eye, JT @ err)
            mujoco.mj_integratePos(self.model, q, cfg.step_size * dq, 1.0)

            # clamp actuated joints to limits (free base unclamped)
            if use_joint_limits:
                for qadr, _dadr, lo, hi in self._posture:
                    if np.isfinite(lo):
                        q[qadr] = min(max(q[qadr], lo), hi)

        # --- diagnostics ---
        self._fk(q)
        hand_res = float(np.linalg.norm(self.data.xpos[hand_id] - hand_target))
        com_solved = self.data.subtree_com[self.root_id].copy()
        com_res = float(np.linalg.norm(com_solved[:2] - com_target[:2]))
        foot_res = max(
            float(np.linalg.norm(self.data.xpos[fid] - foot_ref_pos[k])) for k, fid in enumerate(self.foot_ids)
        )
        return IKResult(
            qpos=q.copy(),
            hand_residual=hand_res,
            com_residual=com_res,
            foot_residual=foot_res,
            com_ref=ref_com,
            com_solved=com_solved,
            com_target=com_target,
        )
