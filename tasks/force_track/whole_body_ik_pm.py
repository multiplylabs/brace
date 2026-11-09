# SPDX-License-Identifier: Apache-2.0
"""Batched WHOLE-BODY force IK in ProtoMotions FK (online-path style, no QP).

This is the whole-body generalization of ``tasks/force_track/arm_ik.py``. Where ``ArmIK`` solves
only the arm chain (hand position, legs/base fixed), this solves the FULL configuration -- arm +
leg + waist hinges AND the floating base -- with the SoftMimic task set:

  * forced hand -> displaced target (x_ref_hand + F_cmd/K)          -- the lead
                   + REFERENCE orientation (opt-in, ``w_hand_ori``)  -- don't twist while pushing
  * both feet   -> reference pose (position + orientation)          -- stay planted
  * whole-body CoM -> CoP-aware target                             -- lean to balance the reaction
  * posture / base regularization toward the reference             -- resolve redundancy

It uses the SAME damped Gauss-Newton optimizer as ``ArmIK`` (normal equations
``(JᵀWJ + λ²I) dq = JᵀW e``), just with more task rows and more solve-DOFs, and the SAME analytic
geometric Jacobian ``ω_j x (p - p_j)`` -- extended over every body (for the CoM) and to the base
(root translation = identity columns; root rotation = ``e_k x (p - p_root)``). Fully batched on
GPU via ProtoMotions' validated FK, so it can run per-env in the training loop. No QP, no MuJoCo.

The legs reconfigure to move the CoM while the feet stay pinned -- exactly what SoftMimic's mink
QP does, realized here with the online DLS optimizer.
"""

from __future__ import annotations

from typing import List, Optional, Sequence, Tuple

import torch
from protomotions.components.pose_lib import (
    compute_forward_kinematics_from_transforms,
    compute_joint_rot_mats_from_global_mats,
    quaternion_to_matrix,
)
from protomotions.utils.rotations import angle_from_matrix_axis, matrix_to_quaternion, quat_from_angle_axis
from torch import Tensor

_G = 9.81


def _axis_angle_to_mat(v: Tensor) -> Tensor:
    """Batched axis-angle vector [.,3] -> rotation matrix [.,3,3] (Rodrigues)."""
    ang = torch.linalg.vector_norm(v, dim=-1, keepdim=True)  # [.,1]
    axis = v / ang.clamp_min(1e-8)
    x, y, z = axis[..., 0], axis[..., 1], axis[..., 2]
    zero = torch.zeros_like(x)
    K = torch.stack(
        [
            torch.stack([zero, -z, y], dim=-1),
            torch.stack([z, zero, -x], dim=-1),
            torch.stack([-y, x, zero], dim=-1),
        ],
        dim=-2,
    )  # [.,3,3]
    s = torch.sin(ang)[..., None]
    c = torch.cos(ang)[..., None]
    eye = torch.eye(3, device=v.device, dtype=v.dtype).expand_as(K)
    R = eye + s * K + (1.0 - c) * (K @ K)
    small = (ang.squeeze(-1) < 1e-7)[..., None, None]
    return torch.where(small, eye, R)


def _quat_err_world(q_target: Tensor, q_current: Tensor) -> Tensor:
    """World-frame rotation-vector error (axis*angle) rotating current -> target. wxyz in, [.,3] out."""
    # relative rotation q_rel = q_target * conj(q_current), Hamilton product (wxyz)
    tw, tx, ty, tz = q_target.unbind(-1)
    cw, cx, cy, cz = (-q_current[..., 0], q_current[..., 1], q_current[..., 2], q_current[..., 3])
    # conj(current) = (w, -x, -y, -z); reuse: build directly
    cw = q_current[..., 0]
    cx = -q_current[..., 1]
    cy = -q_current[..., 2]
    cz = -q_current[..., 3]
    w = tw * cw - tx * cx - ty * cy - tz * cz
    x = tw * cx + tx * cw + ty * cz - tz * cy
    y = tw * cy - tx * cz + ty * cw + tz * cx
    z = tw * cz + tx * cy - ty * cx + tz * cw
    q = torch.stack([w, x, y, z], dim=-1)
    q = torch.where((q[..., :1] < 0.0), -q, q)  # shortest arc
    w = q[..., 0].clamp(-1.0, 1.0)
    ang = 2.0 * torch.arccos(w)
    s = torch.sqrt((1.0 - w * w).clamp_min(1e-12))
    axis = q[..., 1:] / s[..., None]
    return torch.where((s[..., None] < 1e-7), torch.zeros_like(axis), axis * ang[..., None])


class WholeBodyForceIKPM:
    """Batched whole-body force IK over the ProtoMotions kinematic tree (DLS, no QP)."""

    def __init__(
        self,
        robot_config,
        body_masses: Sequence[float],
        hand_body_names: Sequence[str] = ("left_rubber_hand", "right_rubber_hand"),
        foot_body_names: Sequence[str] = ("left_ankle_roll_link", "right_ankle_roll_link"),
        device: torch.device | str = "cpu",
        dtype: torch.dtype = torch.float32,
        num_iters: int = 30,
        damping: float = 0.05,
        w_hand: float = 5.0,
        # HAND ORIENTATION task (0.0 = off, the legacy position-only hand). Without it the hand is a
        # POSITION-ONLY 3-DOF task on a 7-DOF arm, so the four redundant DOFs -- overwhelmingly the
        # wrist -- are pinned only by w_posture (0.01, the weakest weight in the system, and weaker
        # still than the feet's w_foot_ori). The wrist rotation the solver happens to land on is then
        # taught to the policy TWICE: as the goal (publish_full_xpriv_goal ships theta - theta_ref for
        # every DOF) and as the reward target (compute_relative_body_ori_priv_rew overwrites the
        # reference wrist rows with x_priv_rot). Pinning the hand to its REFERENCE orientation while
        # its POSITION is displaced removes both. It is also the right physics: a hand pushing along
        # n_hat has no reason to rotate. ~w_foot_ori is the natural scale -- high enough to beat the
        # posture term, low enough that w_hand (5.0) still owns the lead.
        w_hand_ori: float = 0.0,
        w_foot_pos: float = 2.5,
        w_foot_ori: float = 0.5,
        w_com_xy: float = 0.5,
        w_com_z: float = 0.1,
        w_posture: float = 0.01,
        w_base_pos: float = 0.004,  # null-space anchor only; too high fights the CoM lean
        w_base_ori: float = 0.05,
        com_shift_max: float = 0.12,
        # UPPER-BODY BRACE (loco-manipulation decoupling). When leg_posture_weight is set, the LEG hinges
        # (leg_joint_patterns) get this posture weight instead of w_posture, strongly anchoring the lower
        # body to the reference so the CoM-balance shift is paid for by the UPPER body (waist bend + arm
        # reach) rather than by translating the whole floating base forward (which drags the legs off the
        # reference gait). Pair with a raised w_base_pos to pin the pelvis. None -> uniform w_posture
        # (legacy: the CoM lean is free to translate the base, so the lower body tilts forward too).
        leg_posture_weight: Optional[float] = None,
        leg_joint_patterns: Sequence[str] = ("hip", "knee", "ankle"),
    ):
        self.kin = robot_config.kinematic_info
        self.device = torch.device(device)
        self.dtype = dtype
        self.num_iters = int(num_iters)
        self.damping = float(damping)
        self.w = dict(
            hand=w_hand,
            hand_ori=w_hand_ori,
            foot_pos=w_foot_pos,
            foot_ori=w_foot_ori,
            com_xy=w_com_xy,
            com_z=w_com_z,
            posture=w_posture,
            base_pos=w_base_pos,
            base_ori=w_base_ori,
        )
        self.com_shift_max = float(com_shift_max)

        names: List[str] = self.kin.body_names
        parent: List[int] = list(self.kin.parent_indices)
        self.Nb = len(names)
        self.hand_ids = [names.index(n) for n in hand_body_names]
        self.foot_ids = [names.index(n) for n in foot_body_names]

        masses = torch.tensor([float(m) for m in body_masses], device=self.device, dtype=dtype)
        assert masses.numel() == self.Nb, f"masses {masses.numel()} != num_bodies {self.Nb}"
        self.masses = masses
        self.total_mass = float(masses.sum())

        # Hinge DOFs (movable bodies, single-hinge). Order = hinge_axes_map iteration order == dof order.
        hinge_axes_map = self.kin.hinge_axes_map
        local_rot_ref = self.kin.local_rot_ref_mat.to(self.device, dtype)  # [Nb,3,3]
        dof_lo = self.kin.dof_limits_lower.to(self.device, dtype)
        dof_hi = self.kin.dof_limits_upper.to(self.device, dtype)
        self._hinge_body: List[int] = []
        axes_in_parent, a_local_list, lo_list, hi_list = [], [], [], []
        run = 0
        for b, axes in hinge_axes_map.items():
            if len(axes) != 1:
                raise ValueError(f"only single-hinge joints supported; body {b} has {len(axes)}")
            a_local = axes.to(self.device, dtype).reshape(3)
            self._hinge_body.append(int(b))
            a_local_list.append(a_local)
            axes_in_parent.append(local_rot_ref[b] @ a_local)  # world axis = R_parent @ this
            lo_list.append(dof_lo[run])
            hi_list.append(dof_hi[run])
            run += len(axes)
        self.H = len(self._hinge_body)
        self._hinge_body_t = torch.tensor(self._hinge_body, dtype=torch.long, device=self.device)
        self._parent_of_hinge = torch.tensor(
            [parent[b] for b in self._hinge_body], dtype=torch.long, device=self.device
        )
        self._axis_in_parent = torch.stack(axes_in_parent)  # [H,3]
        self._a_local = torch.stack(a_local_list)  # [H,3]
        self._lo = torch.stack(lo_list)  # [H]
        self._hi = torch.stack(hi_list)  # [H]
        self.nDOF = 6 + self.H  # base trans(3) + base rot(3) + hinges

        # Per-hinge posture weight [H]. Uniform w_posture unless leg_posture_weight is set, in which case
        # the LEG hinges are anchored harder to the reference (upper-body brace) -- the CoM shift then
        # routes through the free waist/arm hinges instead of a base translation that tilts the legs.
        posture_w = torch.full((self.H,), float(w_posture), device=self.device, dtype=dtype)
        if leg_posture_weight is not None:
            for i, b in enumerate(self._hinge_body):
                if any(p in names[b] for p in leg_joint_patterns):
                    posture_w[i] = float(leg_posture_weight)
        self._posture_w = posture_w  # [H]

        # Ancestor mask [Nb, H]: hinge h affects body b iff body(h) is on the path root->b (inclusive).
        anc = torch.zeros(self.Nb, self.H, device=self.device, dtype=dtype)
        for b in range(self.Nb):
            chain = set()
            x = b
            while x >= 0:
                chain.add(x)
                x = parent[x]
            for h, hb in enumerate(self._hinge_body):
                if hb in chain:
                    anc[b, h] = 1.0
        self._anc = anc  # [Nb,H]

    # ------------------------------------------------------------------ FK / Jacobian
    def _rebuild_jrm(self, root_rot_mat: Tensor, theta: Tensor) -> Tensor:
        """Joint-rotation matrices [B,Nb,3,3]: identity everywhere, root world rot at 0, hinge rots."""
        B = theta.shape[0]
        jrm = torch.eye(3, device=self.device, dtype=self.dtype).view(1, 1, 3, 3).expand(B, self.Nb, 3, 3).clone()
        jrm[:, 0] = root_rot_mat
        quats = quat_from_angle_axis(theta, self._a_local.unsqueeze(0).expand(B, -1, -1), w_last=False)  # [B,H,4]
        mats = quaternion_to_matrix(quats.reshape(-1, 4), w_last=False).reshape(B, self.H, 3, 3)
        jrm[:, self._hinge_body_t] = mats
        return jrm

    def _fk(self, root_pos: Tensor, root_rot_mat: Tensor, theta: Tensor) -> Tuple[Tensor, Tensor]:
        jrm = self._rebuild_jrm(root_rot_mat, theta)
        return compute_forward_kinematics_from_transforms(self.kin, root_pos, jrm)  # pos[B,Nb,3], rot[B,Nb,3,3]

    def _body_jacobians(self, world_pos: Tensor, world_rot: Tensor) -> Tuple[Tensor, Tensor]:
        """Position + rotation Jacobians of EVERY body wrt all DOFs. Jp,Jr: [B,Nb,3,nDOF]."""
        B = world_pos.shape[0]
        root_pos = world_pos[:, 0]  # [B,3]
        # hinge world axes omega_h = R_parent(h) @ axis_in_parent[h]  -> [B,H,3]
        omega = torch.einsum("bhij,hj->bhi", world_rot[:, self._parent_of_hinge], self._axis_in_parent)
        p_hinge = world_pos[:, self._hinge_body_t]  # [B,H,3]

        Jp = torch.zeros(B, self.Nb, 3, self.nDOF, device=self.device, dtype=self.dtype)
        Jr = torch.zeros(B, self.Nb, 3, self.nDOF, device=self.device, dtype=self.dtype)

        # base translation cols (0:3): dp/dt = I for all bodies; rotation unaffected
        Jp[:, :, :, 0:3] = torch.eye(3, device=self.device, dtype=self.dtype).view(1, 1, 3, 3)
        # base rotation cols (3:6): rotating root about world axis e_k -> e_k x (p_b - p_root); Jr = e_k
        for k in range(3):
            ek = torch.zeros(3, device=self.device, dtype=self.dtype)
            ek[k] = 1.0
            lever = world_pos - root_pos.unsqueeze(1)  # [B,Nb,3]
            Jp[:, :, :, 3 + k] = torch.cross(ek.view(1, 1, 3).expand_as(lever), lever, dim=-1)
            Jr[:, :, :, 3 + k] = ek.view(1, 1, 3)
        # hinge cols (6+h): omega_h x (p_b - p_hinge_h) for position; omega_h for rotation; masked by ancestry
        # lever[b,h] = p_b - p_hinge_h  -> [B,Nb,H,3]
        lever = world_pos.unsqueeze(2) - p_hinge.unsqueeze(1)  # [B,Nb,H,3]
        om = omega.unsqueeze(1).expand(B, self.Nb, self.H, 3)
        Jp_h = torch.cross(om, lever, dim=-1) * self._anc.view(1, self.Nb, self.H, 1)  # [B,Nb,H,3]
        Jr_h = om * self._anc.view(1, self.Nb, self.H, 1)
        Jp[:, :, :, 6:] = Jp_h.permute(0, 1, 3, 2)  # [B,Nb,3,H]
        Jr[:, :, :, 6:] = Jr_h.permute(0, 1, 3, 2)
        return Jp, Jr

    # ------------------------------------------------------------------ solve
    def solve(
        self,
        ref_body_quat_wxyz: Tensor,
        ref_root_pos: Tensor,
        hand_targets_w: Tensor,
        com_target_w: Tensor,
        foot_target_pos: Optional[Tensor] = None,
        foot_target_quat: Optional[Tensor] = None,
        seed_theta: Optional[Tensor] = None,
        num_iters: Optional[int] = None,
        hand_target_quat_w: Optional[Tensor] = None,
    ) -> Tuple[Tensor, Tensor, Tensor, Tensor]:
        """Whole-body solve. Returns (world_pos [B,Nb,3], world_quat_wxyz [B,Nb,4], theta [B,H],
        theta_ref [B,H]). ``theta_ref`` is the REFERENCE hinge configuration (posture target); the
        full joint-space x_priv lead is ``theta - theta_ref``.

        ``hand_targets_w`` is the displaced hand target [B,H,3]; ``com_target_w`` the CoP-aware CoM
        target [B,3]. Foot targets default to the reference foot pose (planted); pass
        ``foot_target_pos``/``foot_target_quat`` [B,F,3]/[B,F,4] to override. ``seed_theta`` [B,H]
        WARM-STARTS the hinge angles from a previous solution (root pos/rot always seed from the
        current reference, which is exact) so only a few iters are needed online. The returned
        ``theta`` is the warm-start seed for the next step. ``num_iters`` overrides the default.

        ``hand_target_quat_w`` [B,H,4] wxyz (world): WRENCH exertion. When given (and w_hand_ori>0) it
        REPLACES the reference hand rotation as the hand-orientation task target -- i.e. the hand is
        asked to TWIST to ``q_ref_hand (x) exp(theta*)`` rather than merely hold its reference rotation.
        None -> legacy (pin to the reference rotation, force-only). Position is displaced by
        ``hand_targets_w`` in both cases.
        """
        B = ref_root_pos.shape[0]
        ref_body_quat_wxyz = ref_body_quat_wxyz.to(self.device, self.dtype)
        ref_root_pos = ref_root_pos.to(self.device, self.dtype)
        hand_targets_w = hand_targets_w.to(self.device, self.dtype)
        com_target_w = com_target_w.to(self.device, self.dtype)
        iters = self.num_iters if num_iters is None else int(num_iters)
        # seed from the reference: root pos/rot + hinge angles (or warm-start theta)
        q = ref_body_quat_wxyz
        q = torch.where(
            q.norm(dim=-1, keepdim=True) > 1e-6,
            q / q.norm(dim=-1, keepdim=True).clamp_min(1e-9),
            torch.tensor([1.0, 0, 0, 0], device=q.device, dtype=q.dtype).expand_as(q),
        )
        global_rot = quaternion_to_matrix(q, w_last=False)  # [B,Nb,3,3]  (wxyz)
        jrm_ref = compute_joint_rot_mats_from_global_mats(self.kin, global_rot)  # [B,Nb,3,3]
        root_rot = global_rot[:, 0].clone()
        root_pos = ref_root_pos.clone()
        theta_ref = torch.stack(
            [angle_from_matrix_axis(jrm_ref[:, b], self._a_local[i]) for i, b in enumerate(self._hinge_body)],
            dim=-1,
        )  # [B,H] reference hinge angles (posture target)
        if seed_theta is None:
            theta = theta_ref.clone()
        else:
            # NaN seed rows (e.g. envs that just reset -> stale warm-start) fall back to the
            # reference hinge angles so the warm-start never propagates NaN.
            seed_theta = seed_theta.to(self.device, self.dtype)
            theta = torch.where(torch.isnan(seed_theta), theta_ref, seed_theta).clone()

        # Reference-pose FK, needed for the default foot target and for the hand-orientation target.
        # Derive BOTH from FK(theta_ref) rather than from the raw input quaternions: theta_ref is the
        # input pose PROJECTED onto this model's single-hinge joints, so FK(theta_ref) is the closest
        # pose the solver can actually represent. Targeting the unprojected input instead would hand
        # the task a residual it can never drive to zero -- which, for the hand-orientation task, would
        # make it fight the lead rather than merely resist twisting away from the reference.
        need_ref_fk = (
            foot_target_pos is None
            or foot_target_quat is None
            or (self.w["hand_ori"] > 0.0 and hand_target_quat_w is None)
        )
        if need_ref_fk:
            pos0, rot0 = self._fk(root_pos, root_rot, theta_ref)
            quat0 = matrix_to_quaternion(rot0.reshape(-1, 3, 3), w_last=False).reshape(B, self.Nb, 4)
        # foot targets: reference (planted) unless overridden
        if foot_target_pos is None or foot_target_quat is None:
            foot_ref_pos = pos0[:, self.foot_ids].clone()
            foot_ref_quat = quat0[:, self.foot_ids].clone()
        else:
            foot_ref_pos = foot_target_pos.to(self.device, self.dtype)
            foot_ref_quat = foot_target_quat.to(self.device, self.dtype)
        pelvis_ref_quat = matrix_to_quaternion(root_rot, w_last=False)  # [B,4]
        # Hand ORIENTATION target. Force-only: the REFERENCE hand rotation (position displaced by the
        # force lead, orientation held). WRENCH: the DISPLACED target q_ref_hand (x) exp(theta*), passed
        # in by the control as hand_target_quat_w -- the hand twists to exert the moment. Only built when
        # w["hand_ori"] > 0.
        if self.w["hand_ori"] > 0.0:
            hand_ref_quat = (
                hand_target_quat_w.to(self.device, self.dtype)
                if hand_target_quat_w is not None
                else quat0[:, self.hand_ids]
            )  # [B,H,4] wxyz
        else:
            hand_ref_quat = None

        lam2 = self.damping * self.damping
        eyeD = torch.eye(self.nDOF, device=self.device, dtype=self.dtype)
        w = self.w
        for _ in range(iters):
            pos, rot = self._fk(root_pos, root_rot, theta)
            Jp, Jr = self._body_jacobians(pos, rot)
            quat = matrix_to_quaternion(rot.reshape(-1, 3, 3), w_last=False).reshape(B, self.Nb, 4)

            rows_J, rows_e = [], []

            def add(Jrows, err, weight, rows_J=rows_J, rows_e=rows_e):  # bind loop-scoped lists (B023)
                sw = weight**0.5
                rows_J.append(sw * Jrows)
                rows_e.append(sw * err)

            # forced hands -> displaced targets (position) + reference orientation (see w_hand_ori)
            for hi, hid in enumerate(self.hand_ids):
                add(Jp[:, hid], hand_targets_w[:, hi] - pos[:, hid], w["hand"])
                if w["hand_ori"] > 0.0:
                    add(Jr[:, hid], _quat_err_world(hand_ref_quat[:, hi], quat[:, hid]), w["hand_ori"])
            # feet planted (position + orientation)
            for fi, fid in enumerate(self.foot_ids):
                add(Jp[:, fid], foot_ref_pos[:, fi] - pos[:, fid], w["foot_pos"])
                add(Jr[:, fid], _quat_err_world(foot_ref_quat[:, fi], quat[:, fid]), w["foot_ori"])
            # whole-body CoM -> CoP-aware target (per-axis weight)
            Jcom = (self.masses.view(1, self.Nb, 1, 1) * Jp).sum(dim=1) / self.total_mass  # [B,3,nDOF]
            com = (self.masses.view(1, self.Nb, 1) * pos).sum(dim=1) / self.total_mass  # [B,3]
            wc = torch.tensor([w["com_xy"], w["com_xy"], w["com_z"]], device=self.device, dtype=self.dtype)
            rows_J.append((wc.sqrt().view(1, 3, 1)) * Jcom)
            rows_e.append((wc.sqrt().view(1, 3)) * (com_target_w - com))
            # pelvis orientation regularization (upright)
            add(Jr[:, 0], _quat_err_world(pelvis_ref_quat, quat[:, 0]), w["base_ori"])
            # base translation regularization toward the reference root (null-space anchor)
            Jbt = torch.zeros(B, 3, self.nDOF, device=self.device, dtype=self.dtype)
            Jbt[:, 0, 0] = Jbt[:, 1, 1] = Jbt[:, 2, 2] = 1.0
            add(Jbt, ref_root_pos - root_pos, w["base_pos"])
            # posture: hinge angles toward reference (theta_ref computed once, outside the loop). PER-DOF
            # weight (self._posture_w): legs anchored harder than waist/arms under the upper-body brace.
            Jpost = torch.zeros(B, self.H, self.nDOF, device=self.device, dtype=self.dtype)
            for h in range(self.H):
                Jpost[:, h, 6 + h] = 1.0
            sw_post = self._posture_w.sqrt()  # [H]
            rows_J.append(sw_post.view(1, self.H, 1) * Jpost)
            rows_e.append(sw_post.view(1, self.H) * (theta_ref - theta))

            J = torch.cat(rows_J, dim=1)  # [B, rows, nDOF]
            e = torch.cat(rows_e, dim=1)  # [B, rows]
            JT = J.transpose(1, 2)
            A = JT @ J + lam2 * eyeD  # [B,nDOF,nDOF]
            dq = torch.linalg.solve(A, (JT @ e.unsqueeze(-1))).squeeze(-1)  # [B,nDOF]

            root_pos = root_pos + dq[:, 0:3]
            root_rot = _axis_angle_to_mat(dq[:, 3:6]) @ root_rot
            theta = (theta + dq[:, 6:]).clamp(self._lo, self._hi)

        pos, rot = self._fk(root_pos, root_rot, theta)
        quat = matrix_to_quaternion(rot.reshape(-1, 3, 3), w_last=False).reshape(B, self.Nb, 4)
        return pos, quat, theta, theta_ref

    # ------------------------------------------------------------------ velocity (differential IK)
    def solve_velocity(
        self,
        pos: Tensor,
        quat_wxyz: Tensor,
        hand_vel_w: Tensor,
        foot_vel_w: Tensor,
        com_vel_w: Tensor,
        base_lin_vel_w: Optional[Tensor] = None,
        base_ang_vel_w: Optional[Tensor] = None,
        hand_angvel_w: Optional[Tensor] = None,
    ):
        """Differential (velocity-level) IK at a FIXED configuration -> per-body world velocities.

        Given the converged ``x_priv`` pose (``pos`` [B,Nb,3] and ``quat_wxyz`` [B,Nb,4] from
        :meth:`solve`), solve ONE damped-least-squares system for the generalized velocity
        ``u = [base_lin(3), base_ang(3), qdot(H)]`` that best meets the task-space velocity targets --
        the hands move at ``hand_vel_w`` (the reference-model desired hand velocity), the feet at
        ``foot_vel_w`` (the reference foot velocity, so planted feet track the motion), the CoM at
        ``com_vel_w`` -- regularized toward the reference base twist. The per-body velocities are then
        the body Jacobian applied to ``u`` (``v_b = Jp_b @ u``): the exact velocity of the ``x_priv``
        trajectory implied by driving the hand at the commanded velocity while holding the SoftMimic
        brace. Reuses the SAME weights and geometric Jacobian as the position solve, so ``x_priv_vel``
        is consistent with ``x_priv``. One linear solve, no iteration.

        ``hand_angvel_w`` [B,H,3] (WRENCH + angular damping): when given, the hand ANGULAR velocity
        (twist rate) is added as a task using the rotation Jacobian ``J_r`` at the hand-orientation
        weight, and the per-body angular velocities are ALSO returned. Return: ``x_priv_vel`` [B,Nb,3]
        alone when ``hand_angvel_w`` is None, else the pair ``(x_priv_vel, x_priv_ang_vel)`` [B,Nb,3]x2.
        """
        B = pos.shape[0]
        rot = quaternion_to_matrix(quat_wxyz.reshape(-1, 4), w_last=False).reshape(B, self.Nb, 3, 3)
        Jp, Jr = self._body_jacobians(pos, rot)  # [B,Nb,3,nDOF]  (Jr kept for the angular hand task)
        w = self.w
        rows_J, rows_e = [], []

        def add(Jrows, err, weight):
            sw = weight**0.5
            rows_J.append(sw * Jrows)
            rows_e.append(sw * err)

        # task velocities: forced hands (linear, and angular twist rate under WRENCH), planted feet, CoM
        for hi, hid in enumerate(self.hand_ids):
            add(Jp[:, hid], hand_vel_w[:, hi], w["hand"])
            if hand_angvel_w is not None and w["hand_ori"] > 0.0:
                add(Jr[:, hid], hand_angvel_w[:, hi], w["hand_ori"])
        for fi, fid in enumerate(self.foot_ids):
            add(Jp[:, fid], foot_vel_w[:, fi], w["foot_pos"])
        Jcom = (self.masses.view(1, self.Nb, 1, 1) * Jp).sum(dim=1) / self.total_mass  # [B,3,nDOF]
        wc = torch.tensor([w["com_xy"], w["com_xy"], w["com_z"]], device=self.device, dtype=self.dtype)
        rows_J.append(wc.sqrt().view(1, 3, 1) * Jcom)
        rows_e.append(wc.sqrt().view(1, 3) * com_vel_w)
        # base twist regularization toward the reference root velocity (null-space anchor)
        zeros3 = torch.zeros(B, 3, device=self.device, dtype=self.dtype)
        blv = zeros3 if base_lin_vel_w is None else base_lin_vel_w
        bav = zeros3 if base_ang_vel_w is None else base_ang_vel_w
        Jbt = torch.zeros(B, 3, self.nDOF, device=self.device, dtype=self.dtype)
        Jbt[:, 0, 0] = Jbt[:, 1, 1] = Jbt[:, 2, 2] = 1.0
        add(Jbt, blv, w["base_pos"])
        Jba = torch.zeros(B, 3, self.nDOF, device=self.device, dtype=self.dtype)
        Jba[:, 0, 3] = Jba[:, 1, 4] = Jba[:, 2, 5] = 1.0
        add(Jba, bav, w["base_ori"])
        # posture: hinge velocities toward zero (resolve the velocity redundancy). PER-DOF weight matches
        # the position solve, so leg velocities are held near the reference (stable lower body) too.
        Jpost = torch.zeros(B, self.H, self.nDOF, device=self.device, dtype=self.dtype)
        for h in range(self.H):
            Jpost[:, h, 6 + h] = 1.0
        sw_post = self._posture_w.sqrt()  # [H]
        rows_J.append(sw_post.view(1, self.H, 1) * Jpost)
        rows_e.append(sw_post.view(1, self.H) * torch.zeros(B, self.H, device=self.device, dtype=self.dtype))

        J = torch.cat(rows_J, dim=1)  # [B, rows, nDOF]
        e = torch.cat(rows_e, dim=1)  # [B, rows]
        JT = J.transpose(1, 2)
        lam2 = self.damping * self.damping
        eyeD = torch.eye(self.nDOF, device=self.device, dtype=self.dtype)
        A = JT @ J + lam2 * eyeD
        u = torch.linalg.solve(A, (JT @ e.unsqueeze(-1))).squeeze(-1)  # [B,nDOF]
        v_lin = torch.einsum("bnij,bj->bni", Jp, u)  # [B,Nb,3] per-body world linear velocities
        if hand_angvel_w is None:
            return v_lin
        v_ang = torch.einsum("bnij,bj->bni", Jr, u)  # [B,Nb,3] per-body world angular velocities
        return v_lin, v_ang

    @staticmethod
    def cop_aware_com_target(ref_com, lfoot, rfoot, hand, reaction_force, total_mass, shift_max=0.12):
        """Batched CoP-aware CoM target (SoftMimic). reaction_force = -F_cmd for exertion. [B,3]."""
        cop = 0.5 * (lfoot + rfoot)
        lever = hand - cop
        moment = torch.cross(lever, reaction_force, dim=-1)
        mg = total_mass * _G
        shift = torch.stack([-moment[:, 1] / mg, moment[:, 0] / mg, torch.zeros_like(moment[:, 0])], dim=-1)
        nrm = torch.linalg.vector_norm(shift[:, :2], dim=-1, keepdim=True)
        scale = torch.where(nrm > shift_max, shift_max / nrm.clamp_min(1e-9), torch.ones_like(nrm))
        shift = torch.cat([shift[:, :2] * scale, shift[:, 2:]], dim=-1)
        return ref_com + shift
