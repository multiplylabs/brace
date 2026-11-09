# SPDX-License-Identifier: Apache-2.0
"""Batched WHOLE-BODY terrain IK in ProtoMotions FK (online-path style, no QP).

Terrain-conforming sibling of ``tasks/force_track/whole_body_ik_pm.py``. Same damped Gauss-Newton
optimizer (normal equations ``(JᵀWJ + λ²I) dq = JᵀW e``), same analytic geometric Jacobian
(``ω_j x (p - p_j)`` per body, extended to the floating base) and the same batched ProtoMotions FK
-- only the TASK SET differs. Where the force IK displaces the hand to a lead target, this re-plants
the flat reference on the local slope:

  * both feet POSITION -> the slope surface at the reference foot XY (each foot lifted by the terrain
    height under it, preserving the flat clip's swing clearance ABOVE the local ground);
  * both feet ORIENTATION -> the reference foot rotation pre-rotated by the local slope so the sole
    conforms to the slope normal;
  * floating-base POSITION -> the reference root lifted onto the terrain (holds body height on the
    slope);
  * floating-base ORIENTATION -> a target quaternion supplied by the caller (upright for
    ``anchor_slope_conform=0``; a partial slope tilt otherwise);
  * posture regularization -> the reference hinge angles (resolves the leg redundancy).

There is NO force, NO hand target and NO CoM row (no external reaction to balance) -- with the torso
held upright and the feet planted on the slope, the legs reconfigure to a kinematically-consistent,
reachable pose. On flat ground the terrain height is 0 and the slope rotation is identity, so the
solve returns the reference pose (``x_priv == x_ref``) and the downstream reward reduces to ordinary
BeyondMimic tracking.
"""

from __future__ import annotations

from typing import List, Optional, Tuple

import torch
from protomotions.components.pose_lib import (
    compute_forward_kinematics_from_transforms,
    compute_joint_rot_mats_from_global_mats,
    quaternion_to_matrix,
)
from protomotions.utils.rotations import angle_from_matrix_axis, matrix_to_quaternion, quat_from_angle_axis
from torch import Tensor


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
    tw, tx, ty, tz = q_target.unbind(-1)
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


class WholeBodyTerrainIK:
    """Batched whole-body terrain IK over the ProtoMotions kinematic tree (DLS, no QP)."""

    def __init__(
        self,
        robot_config,
        foot_body_names=("left_ankle_roll_link", "right_ankle_roll_link"),
        device: torch.device | str = "cpu",
        dtype: torch.dtype = torch.float32,
        num_iters: int = 20,
        damping: float = 0.05,
        w_foot_pos: float = 4.0,
        w_foot_ori: float = 0.5,
        w_base_pos: float = 1.0,
        w_base_ori: float = 1.0,
        w_posture: float = 0.05,
    ):
        self.kin = robot_config.kinematic_info
        self.device = torch.device(device)
        self.dtype = dtype
        self.num_iters = int(num_iters)
        self.damping = float(damping)
        self.w = dict(
            foot_pos=w_foot_pos,
            foot_ori=w_foot_ori,
            base_pos=w_base_pos,
            base_ori=w_base_ori,
            posture=w_posture,
        )

        names: List[str] = self.kin.body_names
        parent: List[int] = list(self.kin.parent_indices)
        self.Nb = len(names)
        self.foot_ids = [names.index(n) for n in foot_body_names]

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
        root_pos_target: Tensor,
        foot_target_pos: Tensor,
        foot_target_quat_wxyz: Tensor,
        root_ori_target_wxyz: Tensor,
        seed_theta: Optional[Tensor] = None,
        num_iters: Optional[int] = None,
    ) -> Tuple[Tensor, Tensor, Tensor]:
        """Whole-body terrain solve. Returns (world_pos [B,Nb,3], world_quat_xyzw [B,Nb,4], theta [B,H]).

        ``ref_body_quat_wxyz`` [B,Nb,4] supplies the reference posture (hinge-angle seed + target).
        ``root_pos_target`` [B,3] is the reference root lifted onto the terrain (base-pos target +
        seed). ``foot_target_pos``/``foot_target_quat_wxyz`` [B,F,3]/[B,F,4] are the slope-conformed
        foot pose. ``root_ori_target_wxyz`` [B,4] is the desired base orientation (upright by default;
        used as both the seed root rotation and the base-orientation regularization target).
        ``seed_theta`` [B,H] WARM-STARTS the hinge angles (NaN rows re-seed from the reference); the
        returned ``theta`` is the warm-start seed for the next step.
        """
        B = root_pos_target.shape[0]
        ref_body_quat_wxyz = ref_body_quat_wxyz.to(self.device, self.dtype)
        root_pos_target = root_pos_target.to(self.device, self.dtype)
        foot_target_pos = foot_target_pos.to(self.device, self.dtype)
        foot_target_quat_wxyz = foot_target_quat_wxyz.to(self.device, self.dtype)
        root_ori_target_wxyz = root_ori_target_wxyz.to(self.device, self.dtype)
        iters = self.num_iters if num_iters is None else int(num_iters)

        # Reference hinge angles (posture seed/target), frame-invariant (relative to parent).
        q = ref_body_quat_wxyz
        q = torch.where(
            q.norm(dim=-1, keepdim=True) > 1e-6,
            q / q.norm(dim=-1, keepdim=True).clamp_min(1e-9),
            torch.tensor([1.0, 0, 0, 0], device=q.device, dtype=q.dtype).expand_as(q),
        )
        global_rot = quaternion_to_matrix(q, w_last=False)  # [B,Nb,3,3] (wxyz)
        jrm_ref = compute_joint_rot_mats_from_global_mats(self.kin, global_rot)  # [B,Nb,3,3]
        theta_ref = torch.stack(
            [angle_from_matrix_axis(jrm_ref[:, b], self._a_local[i]) for i, b in enumerate(self._hinge_body)],
            dim=-1,
        )  # [B,H]
        if seed_theta is None:
            theta = theta_ref.clone()
        else:
            seed_theta = seed_theta.to(self.device, self.dtype)
            theta = torch.where(torch.isnan(seed_theta), theta_ref, seed_theta).clone()

        # Base seeds from the TARGET (root lifted onto terrain, orientation upright/target).
        root_pos = root_pos_target.clone()
        root_rot = quaternion_to_matrix(root_ori_target_wxyz, w_last=False)  # [B,3,3]

        lam2 = self.damping * self.damping
        eyeD = torch.eye(self.nDOF, device=self.device, dtype=self.dtype)
        w = self.w
        for _ in range(iters):
            pos, rot = self._fk(root_pos, root_rot, theta)
            Jp, Jr = self._body_jacobians(pos, rot)
            quat = matrix_to_quaternion(rot.reshape(-1, 3, 3), w_last=False).reshape(B, self.Nb, 4)

            rows_J, rows_e = [], []

            def add(Jrows, err, weight, _J=rows_J, _e=rows_e):
                sw = weight**0.5
                _J.append(sw * Jrows)
                _e.append(sw * err)

            # feet planted on the slope (position + orientation)
            for fi, fid in enumerate(self.foot_ids):
                add(Jp[:, fid], foot_target_pos[:, fi] - pos[:, fid], w["foot_pos"])
                add(Jr[:, fid], _quat_err_world(foot_target_quat_wxyz[:, fi], quat[:, fid]), w["foot_ori"])
            # base orientation regularization toward the target (upright)
            add(Jr[:, 0], _quat_err_world(root_ori_target_wxyz, quat[:, 0]), w["base_ori"])
            # base translation regularization toward the lifted reference root
            Jbt = torch.zeros(B, 3, self.nDOF, device=self.device, dtype=self.dtype)
            Jbt[:, 0, 0] = Jbt[:, 1, 1] = Jbt[:, 2, 2] = 1.0
            add(Jbt, root_pos_target - root_pos, w["base_pos"])
            # posture: hinge angles toward reference (resolves leg redundancy)
            Jpost = torch.zeros(B, self.H, self.nDOF, device=self.device, dtype=self.dtype)
            for h in range(self.H):
                Jpost[:, h, 6 + h] = 1.0
            add(Jpost, theta_ref - theta, w["posture"])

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
        return pos, quat[..., [1, 2, 3, 0]], theta  # wxyz -> xyzw
