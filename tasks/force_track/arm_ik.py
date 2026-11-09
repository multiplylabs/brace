# SPDX-License-Identifier: Apache-2.0
"""Batched arm inverse kinematics for the force-centric privileged target ``x_priv``.

The force-centric teleop teacher needs a *privileged* whole-body target: to exert a hand force
``F_cmd`` against an object of stiffness ``K_v`` the wrist must lead the reference by
``delta = F_cmd / K_v`` (Hooke). We displace each hand's reference target by ``delta`` and solve
IK for a consistent arm posture, so the whole arm (not just a floating hand) tracks a reachable
pose. ``x_priv`` is then used twice: fed to the privileged encoder, and as the reward's tracking
target (its arm/hand body rows overwrite ``x_ref``).

Method (fully batched, GPU, per control step):
  * the IK is seeded from the REFERENCE pose expressed as per-body relative joint-rotation
    matrices (``compute_joint_rot_mats_from_global_mats`` on the reference body rotations), so it
    is independent of the motion's ``dof_pos`` storage format and reproduces ``x_ref`` exactly at
    ``delta = 0``;
  * the forward pass reuses ProtoMotions' validated FK
    (``compute_forward_kinematics_from_transforms``), keeping ``x_priv`` consistent with the sim;
  * the Jacobian is the ANALYTIC geometric Jacobian ``J[:, :, j] = omega_j x (p_hand - p_j)``
    built from the FK outputs (pose_lib's FK uses in-place writes that break ``torch.func``, and
    the analytic form is cheaper and exact);
  * a few damped-least-squares Gauss-Newton iterations ``dq = J^T (J J^T + lambda^2 I)^-1 dx``,
    clamped to joint limits.

Only the per-arm hinge DOFs move (legs/waist stay at the reference); whole-body bracing is left to
RL + the reaction wrench. The two arms share no DOFs and are solved independently.
"""

from __future__ import annotations

from typing import List

import torch
from protomotions.components.pose_lib import (
    compute_forward_kinematics_from_transforms,
    compute_joint_rot_mats_from_global_mats,
    quaternion_to_matrix,
)
from protomotions.utils.rotations import angle_from_matrix_axis, matrix_to_quaternion, quat_from_angle_axis
from torch import Tensor


class ArmIK:
    """Per-hand damped-least-squares arm IK over a G1-style kinematic tree.

    Args:
        robot_config: provides ``kinematic_info`` (body/dof names, tree, axes, limits).
        hand_body_names: hand (end-effector) body names, order ``[left, right]``.
        anchor_body_name: chain root the arms hang off (walk stops here); default ``torso_link``.
        device / dtype: compute device / precision for the cached constants.
        num_iters: DLS Gauss-Newton iterations (2-3 is plenty for ``delta <= ~0.15 m``).
        damping: DLS damping ``lambda`` (m) -- regularizes near-singular arm configs.
    """

    def __init__(
        self,
        robot_config,
        hand_body_names: List[str],
        anchor_body_name: str = "torso_link",
        device: torch.device | str = "cpu",
        dtype: torch.dtype = torch.float32,
        num_iters: int = 3,
        damping: float = 0.05,
    ):
        self.kin = robot_config.kinematic_info
        self.device = torch.device(device)
        self.dtype = dtype
        self.num_iters = int(num_iters)
        self.damping = float(damping)
        self._H = len(hand_body_names)

        body_names: List[str] = self.kin.body_names
        parent_indices: List[int] = self.kin.parent_indices
        hinge_axes_map = self.kin.hinge_axes_map

        # DOF start index per movable body (qpos_non_root / dof order == hinge_axes_map order).
        dof_start = {}
        running = 0
        for body_idx, axes in hinge_axes_map.items():
            dof_start[body_idx] = running
            running += len(axes)

        anchor_idx = body_names.index(anchor_body_name)
        local_rot_ref = self.kin.local_rot_ref_mat.to(self.device, self.dtype)  # [Nb,3,3]
        dof_lo = self.kin.dof_limits_lower.to(self.device, self.dtype)
        dof_hi = self.kin.dof_limits_upper.to(self.device, self.dtype)

        # Per-hand arm chain: walk hand -> ... -> anchor, keep DOF-bearing bodies (proximal->distal).
        self._hand_ids: List[int] = [body_names.index(n) for n in hand_body_names]
        self._arm_bodies: List[List[int]] = []
        self._hand_slice: List[slice] = []
        # Per-hand cached Jacobian constants (device tensors), aligned with each chain.
        self._body_of: List[Tensor] = []
        self._parent_of: List[Tensor] = []
        self._axis_in_parent: List[Tensor] = []  # local_rot_ref[b] @ a_local  (world axis = Rp @ this)
        # Flat (both hands) caches for the seed/rebuild/clamp steps.
        all_bodies: List[int] = []
        all_axes: List[Tensor] = []
        all_lo: List[Tensor] = []
        all_hi: List[Tensor] = []
        cursor = 0
        for hid in self._hand_ids:
            chain = []
            b = hid
            while b != anchor_idx and b >= 0:
                if b in hinge_axes_map:
                    if len(hinge_axes_map[b]) != 1:
                        raise ValueError(
                            f"ArmIK supports single-hinge arm joints only; body {b} "
                            f"has {len(hinge_axes_map[b])} dofs"
                        )
                    chain.append(b)
                b = parent_indices[b]
            chain.reverse()  # proximal (shoulder) -> distal (wrist)
            self._arm_bodies.append(chain)
            self._hand_slice.append(slice(cursor, cursor + len(chain)))
            cursor += len(chain)

            axes_h = torch.stack([hinge_axes_map[cb].to(self.device, self.dtype).reshape(3) for cb in chain])
            self._body_of.append(torch.tensor(chain, dtype=torch.long, device=self.device))
            self._parent_of.append(
                torch.tensor([parent_indices[cb] for cb in chain], dtype=torch.long, device=self.device)
            )
            self._axis_in_parent.append(torch.stack([local_rot_ref[cb] @ axes_h[k] for k, cb in enumerate(chain)]))
            all_bodies.extend(chain)
            all_axes.append(axes_h)
            all_lo.append(torch.stack([dof_lo[dof_start[cb]] for cb in chain]))
            all_hi.append(torch.stack([dof_hi[dof_start[cb]] for cb in chain]))

        self._all_arm_bodies = torch.tensor(all_bodies, dtype=torch.long, device=self.device)  # [M]
        self._all_axes = torch.cat(all_axes, dim=0)  # [M,3]
        self._all_lo = torch.cat(all_lo, dim=0)  # [M]
        self._all_hi = torch.cat(all_hi, dim=0)  # [M]

    # ------------------------------------------------------------------ properties
    @property
    def hand_ids(self) -> List[int]:
        return self._hand_ids

    def priv_body_ids(self, distal_from: str | None = None) -> List[List[int]]:
        """Per-hand arm body ids to retarget to ``x_priv`` (proximal->distal, incl. the hand body).

        ``distal_from`` (e.g. ``"elbow"``): keep only bodies at/after the first chain body whose
        name contains this substring (shoulders stay on ``x_ref``). ``None`` keeps the whole chain.
        """
        out = []
        names = self.kin.body_names
        for chain, hid in zip(self._arm_bodies, self._hand_ids, strict=True):
            bodies = [*chain, hid]
            if distal_from is not None:
                keep = next((i for i, b in enumerate(bodies) if distal_from in names[b]), None)
                if keep is not None:
                    bodies = bodies[keep:]
            out.append(bodies)
        return out

    # ------------------------------------------------------------------ internals
    def _rebuild(self, jrm_ref: Tensor, theta: Tensor) -> Tensor:
        """Overwrite the arm bodies' hinge rotations in a copy of ``jrm_ref`` with ``theta``."""
        axes = self._all_axes.unsqueeze(0).expand(theta.shape[0], -1, -1)  # [B,M,3]
        quats = quat_from_angle_axis(theta, axes, w_last=False)  # [B,M,4]
        mats = quaternion_to_matrix(quats, w_last=False)  # [B,M,3,3]
        jrm = jrm_ref.clone()
        jrm[:, self._all_arm_bodies] = mats
        return jrm

    def _hand_jacobian(self, world_pos: Tensor, world_rot: Tensor, h: int) -> Tensor:
        """Analytic geometric Jacobian [B,3,n_arm] of hand ``h`` position wrt its arm DOFs."""
        p_hand = world_pos[:, self._hand_ids[h]]  # [B,3]
        omega = torch.einsum("bnij,nj->bni", world_rot[:, self._parent_of[h]], self._axis_in_parent[h])
        lever = p_hand.unsqueeze(1) - world_pos[:, self._body_of[h]]  # [B,n,3]
        return torch.cross(omega, lever, dim=-1).transpose(1, 2)  # [B,3,n]

    # ------------------------------------------------------------------ solve
    def solve(
        self, jrm_ref: Tensor, root_pos: Tensor, hand_target_w: Tensor, return_rot: bool = False
    ) -> Tensor | tuple[Tensor, Tensor]:
        """Solve arm IK for displaced hand targets, returning the FK body poses of ``x_priv``.

        Args:
            jrm_ref: reference per-body relative joint-rotation matrices [B, Nb, 3, 3] with the root
                world rotation at index 0 (from ``compute_joint_rot_mats_from_global_mats``).
            root_pos: root (pelvis) world position [B, 3].
            hand_target_w: per-hand world-frame target position [B, H, 3]. Inactive hands should
                pass their reference hand position (delta=0 -> IK no-ops back to the seed).
            return_rot: if True, also return the FK body ORIENTATIONS (world, quaternion w-last) at
                the solved config, so ``x_priv`` is a consistent position+orientation trajectory
                (the orientation-tracking reward can then retarget the arm rows too, instead of
                fighting the un-displaced ``x_ref`` orientation).

        Returns:
            world_pos_priv [B, Nb, 3] (non-arm bodies unchanged from the reference); or, when
            ``return_rot``, the tuple ``(world_pos_priv, world_rot_priv)`` with
            ``world_rot_priv`` [B, Nb, 4] world-frame quaternions (w-last).
        """
        # Seed arm angles from the reference relative joint rotations.
        theta = torch.stack(
            [
                angle_from_matrix_axis(jrm_ref[:, b], self._all_axes[i])
                for i, b in enumerate(self._all_arm_bodies.tolist())
            ],
            dim=-1,
        )  # [B, M]
        eye3 = torch.eye(3, device=theta.device, dtype=theta.dtype)
        lam2 = self.damping * self.damping
        for _ in range(self.num_iters):
            jrm = self._rebuild(jrm_ref, theta)
            world_pos, world_rot = compute_forward_kinematics_from_transforms(self.kin, root_pos, jrm)
            for h in range(self._H):
                J = self._hand_jacobian(world_pos, world_rot, h)  # [B,3,n]
                err = hand_target_w[:, h] - world_pos[:, self._hand_ids[h]]  # [B,3]
                JT = J.transpose(1, 2)  # [B,n,3]
                A = J @ JT + lam2 * eye3  # [B,3,3]
                dq = (JT @ torch.linalg.solve(A, err.unsqueeze(-1))).squeeze(-1)  # [B,n]
                theta[:, self._hand_slice[h]] = theta[:, self._hand_slice[h]] + dq
            theta = theta.clamp(self._all_lo, self._all_hi)
        jrm = self._rebuild(jrm_ref, theta)
        world_pos, world_rot = compute_forward_kinematics_from_transforms(self.kin, root_pos, jrm)
        if return_rot:
            # FK returns rotation MATRICES; the orientation reward consumes quaternions (w-last).
            return world_pos, matrix_to_quaternion(world_rot, w_last=True)
        return world_pos

    def solve_from_ref(
        self,
        ref_body_quat_xyzw: Tensor,
        ref_root_pos: Tensor,
        hand_target_w: Tensor,
        return_rot: bool = False,
    ) -> Tensor | tuple[Tensor, Tensor]:
        """Convenience: seed from reference body quaternions (XYZW / w-last) + root position."""
        # Sanitize: quaternion_to_matrix divides by ||q||^2, so a zero/degenerate body quaternion
        # (retargeting gaps present in some motion frames) yields inf/NaN that propagates into
        # x_priv and poisons the reward (a single NaN env -> NaN batch mean -> crash). Normalize,
        # and substitute the identity quaternion wherever the norm is ~0.
        q = ref_body_quat_xyzw
        norm = q.norm(dim=-1, keepdim=True)
        ident = torch.zeros_like(q)
        ident[..., -1] = 1.0  # XYZW identity
        q = torch.where(norm > 1e-6, q / norm, ident)
        global_rot_mats = quaternion_to_matrix(q, w_last=True)  # [B,Nb,3,3]
        jrm_ref = compute_joint_rot_mats_from_global_mats(self.kin, global_rot_mats)
        return self.solve(jrm_ref, ref_root_pos, hand_target_w, return_rot=return_rot)
