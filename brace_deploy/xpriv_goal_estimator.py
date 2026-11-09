# SPDX-License-Identifier: Apache-2.0
"""Deploy-side x_priv (force-braced) goal estimator for the force xprivgoal tracker.

This reproduces, at inference, the training-time "full x_priv goal" that
``tasks/force_track/control.py`` publishes on ``HandForce.{dof_priv_delta,
xpriv_anchor_pos_delta, xpriv_anchor_rot_delta}`` and that the actor obs
``build_x_priv_reduced_coords_target_poses`` consumes. Those teachers (config
``publish_full_xpriv_goal=True``) track a whole-body force-braced reference, so the
goal is NOT deployable unless the runner runs the same whole-body IK -- exactly what
this module does (see the deploy note at control.py:107-116).

It reuses the *exact* training solver ``WholeBodyForceIKPM`` and the same G1 MJCF
(``g1_holo_compat.xml``), operating on the reference full-body pose the motion source
already provides (VR retarget FK / recorded clip) in ProtoMotions/ONNX joint order --
so the emitted deltas match training convention. Per control step it mirrors the
training chain:

    _apply_endpoint_kv  -> K_v(q)=1/(n^T J Kq^-1 J^T n), torque-cone cap on F_cmd_eff
    _apply_balance_cap  -> support-polygon / CoP feasibility scale s on F_cmd_eff
    _update_x_priv      -> first-order virtual-reference hand lead e (contact_damping)
    _solve_whole_body   -> CoP-aware CoM lean + WholeBodyForceIKPM.solve -> theta_xpriv
                           -> dof_priv_delta = theta_xpriv - theta_ref,
                              xpriv_anchor_{rot,pos}_delta (torso-local bend / shift)

Runs in the robojudo deploy env (torch + dm_control + protomotions on PYTHONPATH). Single
env (batch 1). Stateful (virtual-reference lead, balance EMA, IK warm-start) -- call
``reset()`` on episode reset. NOT hardware-tested in CI; validate against sim2sim first.
"""

from __future__ import annotations

import logging
import xml.etree.ElementTree as ET
from dataclasses import dataclass, field

import numpy as np
import torch

logger = logging.getLogger(__name__)


@dataclass
class XPrivGoalConfig:
    """Force-brace config; defaults match g1_force_xpriv_40kp
    (mlp_bm_force_xprivgoal_direct_hwtuned, endpoint-kv, arm kp40)."""

    hand_body_names: tuple[str, str] = ("left_rubber_hand", "right_rubber_hand")
    foot_body_names: tuple[str, str] = ("left_ankle_roll_link", "right_ankle_roll_link")
    anchor_body_name: str = "torso_link"

    # endpoint stiffness / feasibility
    kv_endpoint_clamp: tuple[float, float] = (40.0, 400.0)
    k_v_fallback: float = 400.0
    max_lead: float = 0.15
    force_cone_frac: float = 0.7

    # WRENCH (torque) channel. Off => force-only (byte-identical to the pre-wrench estimator).
    # Mirrors tasks.force_track: angular endpoint stiffness K_w = 1/(m^T J_r Kq^-1 J_r^T m) clamped,
    # a twist target tau/K_w about m_hat (contact_damping: a first-order virtual-reference filter),
    # the couple's DIRECT contribution to the balance moment (no lever arm), and a COMBINED effort
    # cone that bounds |F| and |tau| through the shared arm actuators. The moment axis uses the FULL
    # reference anchor rotation (not heading), matching the training measurement.
    enable_torque: bool = False
    k_w_fallback: float = 15.0
    kw_endpoint_clamp: tuple[float, float] = (3.0, 60.0)
    max_ang_lead: float = 0.3

    # balance cap (support polygon / CoP)
    balance_feasibility_cap: bool = True
    cop_counterbalance: bool = True
    com_shift_max: float = 0.15
    com_stability_margin: float = 0.02
    foot_half_length: float = 0.085
    foot_half_width: float = 0.03
    foot_center_offset: float = 0.035
    balance_n_dirs: int = 16
    balance_ema_alpha: float = 0.15
    balance_min_scale: float = 0.25
    com_cop_contact_weighted: bool = True
    com_cop_height_thresh: float = 0.05
    com_cop_height_scale: float = 0.02

    # lead model (contact damping = first-order virtual reference model)
    contact_damping: bool = True
    contact_tau: float = 0.09  # s; C_v = contact_tau * K_v (mid of contact_tau_range (0.04,0.15))

    # hand rides the brace lean (local_frame_lead + brace_credit)
    local_frame_lead: bool = True
    brace_credit_frac: float = 0.5

    # whole-body IK (WholeBodyForceIKPM); brace = upper_body_brace
    wb_ik_iters: int = 10
    wb_ik_damping: float = 0.05
    brace_leg_posture_weight: float = 0.4
    brace_base_pos_weight: float = 0.4
    # Hand-orientation task weight (0.0 = legacy position-only hand). Read from the checkpoint's
    # hand_force cfg like the rest, so a policy trained with it gets the same x_priv wrist rotation
    # at deploy that it saw in training -- a mismatch here shows up as a wrist-only goal offset.
    wb_ik_hand_ori_weight: float = 0.0

    arm_joint_keys: tuple[str, ...] = ("shoulder", "elbow", "wrist")

    # SERIES-COMPLIANCE on the published goal (the "half-force" fix), mirroring
    # tasks/force_track/control.py. The full x_priv goal is a SETPOINT the arm servo chases; with
    # k_a == K_v the achieved lead is half the setpoint, so the ARM joint delta is scaled by
    # dof_priv_delta_scale (=2.0) to make the hand SETTLE at the equilibrium lead F_cmd/K_v. Applied to
    # the ARM rows only; legs/torso/anchor (the force-driven brace) stay 1x. Read from the checkpoint so
    # deploy matches training -- WITHOUT it the deployed policy under-exerts by ~half.
    series_comp_full_xpriv_goal: bool = False
    dof_priv_delta_scale: float = 2.0


def _find_hand_force_cfg(node):
    """Recursively locate the hand_force control config dict (the one with the x_priv flags) in a
    loaded resolved_configs_inference.yaml. Returns the dict or None."""
    if isinstance(node, dict):
        if "publish_full_xpriv_goal" in node:
            return node
        for v in node.values():
            r = _find_hand_force_cfg(v)
            if r is not None:
                return r
    elif isinstance(node, list):
        for v in node:
            r = _find_hand_force_cfg(v)
            if r is not None:
                return r
    return None


def xpriv_config_from_resolved(resolved_yaml_path: str) -> XPrivGoalConfig | None:
    """Build an XPrivGoalConfig from a checkpoint's resolved_configs_inference.yaml, so each
    xprivgoal variant deploys with ITS OWN brace/IK constants (values differ across checkpoints,
    e.g. com_shift_max). Resolved-config values are strings; coerce them. Returns None if the
    file/hand_force block is absent (caller falls back to defaults)."""
    import yaml  # noqa: PLC0415

    try:
        with open(resolved_yaml_path) as f:
            hf = _find_hand_force_cfg(yaml.safe_load(f))
    except OSError:
        return None
    if hf is None:
        return None

    def _b(s):
        return str(s).strip().lower() == "true"

    def _tup(s):
        return tuple(float(x) for x in (s if isinstance(s, (list, tuple)) else str(s).strip("[]() ").split(",")))

    cfg = XPrivGoalConfig()
    if "hand_body_names" in hf:
        cfg.hand_body_names = tuple(hf["hand_body_names"])
    if "foot_body_names" in hf:
        cfg.foot_body_names = tuple(hf["foot_body_names"])
    if "kv_endpoint_clamp" in hf:
        cfg.kv_endpoint_clamp = _tup(hf["kv_endpoint_clamp"])
    if "K_v" in hf:
        cfg.k_v_fallback = float(hf["K_v"])
    if "K_w" in hf:
        cfg.k_w_fallback = float(hf["K_w"])
    if "kw_endpoint_clamp" in hf:
        cfg.kw_endpoint_clamp = _tup(hf["kw_endpoint_clamp"])
    if "contact_tau_range" in hf:
        lo, hi = _tup(hf["contact_tau_range"])
        cfg.contact_tau = 0.5 * (lo + hi)  # deploy uses a fixed mid value (training samples the range)
    _floats = (
        "max_lead",
        "force_cone_frac",
        "com_shift_max",
        "com_stability_margin",
        "foot_half_length",
        "foot_half_width",
        "foot_center_offset",
        "balance_ema_alpha",
        "balance_min_scale",
        "brace_credit_frac",
        "wb_ik_damping",
        "brace_leg_posture_weight",
        "brace_base_pos_weight",
        "wb_ik_hand_ori_weight",
        "com_cop_height_thresh",
        "com_cop_height_scale",
        "max_ang_lead",
        "dof_priv_delta_scale",
    )
    for k in _floats:
        if k in hf:
            setattr(cfg, k, float(hf[k]))
    for k in ("balance_n_dirs", "wb_ik_iters"):
        if k in hf:
            setattr(cfg, k, int(hf[k]))
    _bools = (
        "balance_feasibility_cap",
        "cop_counterbalance",
        "com_cop_contact_weighted",
        "local_frame_lead",
        "contact_damping",
        "enable_torque",
        "series_comp_full_xpriv_goal",
    )
    for k in _bools:
        if k in hf:
            setattr(cfg, k, _b(hf[k]))
    return cfg


@dataclass
class _RobotConfigShim:
    """Minimal stand-in exposing .kinematic_info -- all WholeBodyForceIKPM.__init__ reads."""

    kinematic_info: object = field(default=None)


class XPrivGoalEstimator:
    def __init__(
        self,
        mjcf_path: str,
        onnx_joint_names: list[str],
        stiffness: list[float],
        damping: list[float],
        effort_limits: list[float],
        cfg: XPrivGoalConfig | None = None,
        device: str = "cpu",
    ):
        from protomotions.components.pose_lib import extract_kinematic_info  # noqa: PLC0415
        from tasks.force_track.whole_body_ik_pm import WholeBodyForceIKPM  # noqa: PLC0415

        self.cfg = cfg or XPrivGoalConfig()
        self.device = torch.device(device)
        self._dtype = torch.float32
        self._onnx_joint_names = list(onnx_joint_names)
        self._n_dof = len(onnx_joint_names)

        kin = extract_kinematic_info(mjcf_path)
        self._kin = kin
        self._body_names = list(kin.body_names)
        self._dof_names = list(kin.dof_names)
        masses = self._parse_body_masses(mjcf_path, self._body_names)

        rc = _RobotConfigShim(kinematic_info=kin)
        self._ik = WholeBodyForceIKPM(
            rc,
            masses,
            hand_body_names=self.cfg.hand_body_names,
            foot_body_names=self.cfg.foot_body_names,
            device=device,
            num_iters=self.cfg.wb_ik_iters,
            damping=self.cfg.wb_ik_damping,
            com_shift_max=self.cfg.com_shift_max,
            w_base_pos=self.cfg.brace_base_pos_weight,
            leg_posture_weight=self.cfg.brace_leg_posture_weight,
            w_hand_ori=self.cfg.wb_ik_hand_ori_weight,
        )
        self._H = len(self._ik.hand_ids)
        self._hand_ids = list(self._ik.hand_ids)
        self._foot_ids = list(self._ik.foot_ids)
        self._anchor_idx = self._body_names.index(self.cfg.anchor_body_name)
        self._masses = self._ik.masses  # [Nb]
        self._M = self._ik.total_mass

        # dof_names (kinematic) may differ in order from the ONNX joint order; the IK's theta is in
        # kinematic dof order, but the ONNX consumes dof_priv_delta in ONNX joint order. Build the
        # permutation kinematic->onnx once.
        self._kin_to_onnx = np.array(
            [self._dof_names.index(n) if n in self._dof_names else -1 for n in self._onnx_joint_names],
            dtype=np.int64,
        )
        if (self._kin_to_onnx < 0).any():
            missing = [n for n, i in zip(self._onnx_joint_names, self._kin_to_onnx, strict=True) if i < 0]
            raise ValueError(f"ONNX joints missing from the IK kinematic dof_names: {missing}")

        # Endpoint-impedance maps: per hand, arm-DOF Jacobian columns + 1/kp, 1/kd, tau (control_info
        # in ONNX joint order -> kinematic dof order for the (6+dof) column indexing).
        self._build_endpoint_maps(stiffness, damping, effort_limits)

        self._balance_dirs: torch.Tensor | None = None
        self.reset()
        logger.info(
            "[XPrivGoalEstimator] ready: %d bodies, %d dof, hands=%s feet=%s anchor=%s[%d], mass=%.2f kg",
            len(self._body_names),
            self._n_dof,
            self.cfg.hand_body_names,
            self.cfg.foot_body_names,
            self.cfg.anchor_body_name,
            self._anchor_idx,
            self._M,
        )

    # -- setup helpers ------------------------------------------------------

    @staticmethod
    def _parse_body_masses(mjcf_path: str, body_names: list[str]) -> list[float]:
        """Per-body inertial mass in kinematic body order (mirrors control._body_masses: read the
        MJCF <inertial mass=...> with ElementTree, no mujoco compile)."""
        root = ET.parse(mjcf_path).getroot()
        by_name: dict[str, float] = {}
        for b in root.iter("body"):
            nm = b.get("name")
            inr = b.find("inertial")
            if nm is not None:
                by_name[nm] = float(inr.get("mass")) if inr is not None and inr.get("mass") else 0.0
        return [by_name.get(n, 0.0) for n in body_names]

    def _build_endpoint_maps(self, stiffness, damping, effort) -> None:
        # ONNX-joint-indexed gains -> per-hand arm DOFs. Jacobian column of kinematic DOF i is 6+i
        # (WholeBodyForceIKPM stacks [base_trans(3), base_rot(3), hinge_0..]). Arm DOFs = this hand's
        # side {shoulder,elbow,wrist}.
        st = {n: float(s) for n, s in zip(self._onnx_joint_names, stiffness, strict=True)}
        dp = {n: float(d) for n, d in zip(self._onnx_joint_names, damping, strict=True)}
        ef = {n: float(e) for n, e in zip(self._onnx_joint_names, effort, strict=True)}
        self._arm_cols: list[torch.Tensor] = []
        self._arm_invkp: list[torch.Tensor] = []
        self._arm_invkd: list[torch.Tensor] = []
        self._arm_tau: list[torch.Tensor] = []
        for hb in self.cfg.hand_body_names:
            side = "left" if hb.startswith("left") else "right"
            cols, kp, kd, tau = [], [], [], []
            for i, dn in enumerate(self._dof_names):  # kinematic dof order -> column 6+i
                if not dn.startswith(side) or not any(k in dn for k in self.cfg.arm_joint_keys):
                    continue
                if dn not in st:
                    continue
                cols.append(6 + i)
                kp.append(st[dn])
                kd.append(dp[dn])
                tau.append(ef[dn])
            self._arm_cols.append(torch.tensor(cols, dtype=torch.long, device=self.device))
            self._arm_invkp.append(1.0 / torch.tensor(kp, device=self.device).clamp_min(1e-6))
            self._arm_invkd.append(1.0 / torch.tensor(kd, device=self.device).clamp_min(1e-6))
            self._arm_tau.append(torch.tensor(tau, device=self.device))
        # Public per-hand arm DOF indices (column 6+i -> DOF i), in the SAME kinematic order the
        # estimate() return values use, so a caller can slice dof_delta / measured dof_pos per hand.
        # Consumed by ForceTrackPolicy's HAND_FORCE_DEBUG per-arm `follow` split.
        self.arm_dof_idx: list[np.ndarray] = [(c.detach().cpu().numpy() - 6).astype(np.int64) for c in self._arm_cols]

    def reset(self) -> None:
        H = self._H
        self._K_v_env = torch.full((1, H), self.cfg.k_v_fallback, device=self.device)
        self._C_v_env = torch.full((1, H), self.cfg.contact_tau * self.cfg.k_v_fallback, device=self.device)
        self._e_lead = torch.zeros(1, H, 3, device=self.device)
        # WRENCH angular state (no-op when enable_torque is off): endpoint angular stiffness/damping
        # and the first-order twist lead (the rotational twins of _K_v_env / _C_v_env / _e_lead).
        self._K_w_env = torch.full((1, H), self.cfg.k_w_fallback, device=self.device)
        self._C_w_env = torch.full((1, H), self.cfg.contact_tau * self.cfg.k_w_fallback, device=self.device)
        self._e_ang = torch.zeros(1, H, 3, device=self.device)
        # DIAGNOSTICS (read by ForceTrackPolicy's HAND_FORCE_DEBUG print; see `last_diag`). Plain
        # numpy so the caller never touches a tensor. Refreshed every estimate(); zeroed here.
        self.last_kv = np.zeros(H, np.float32)  # endpoint stiffness K_v(q) per hand, N/m
        self.last_lead = np.zeros(H, np.float32)  # COMMANDED Cartesian hand lead |e| per hand, m
        # FULL-BODY x_priv from the last solve, for the Cartesian keypoint goal (C2). None until the
        # first estimate() -- the caller falls back to the REFERENCE pose, which is the correct
        # neutral (the obs differences x_priv against the reference, so equal poses -> zero delta).
        self.last_x_priv_bodies: np.ndarray | None = None  # [Nb,3] world
        self.last_x_priv_rot: np.ndarray | None = None  # [Nb,4] xyzw
        self.last_force_cmd_eff = np.zeros((H, 3), np.float32)
        self.last_torque_cmd_eff = np.zeros((H, 3), np.float32)
        self._balance_s_ema = torch.ones(1, device=self.device)
        self._cop_rear: torch.Tensor | None = None
        self._wb_seed_theta = torch.full((1, self._ik.H), float("nan"), device=self.device)

    # -- rotation helpers (protomotions convention) -------------------------

    def _rot_hands(self, q_wlast: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
        from protomotions.utils.rotations import quat_rotate  # noqa: PLC0415

        qe = q_wlast.unsqueeze(1).expand(-1, self._H, -1).reshape(-1, 4)
        return quat_rotate(qe, v.reshape(-1, 3), w_last=True).reshape(v.shape)

    # -- per-step estimate --------------------------------------------------

    @torch.no_grad()
    def estimate(
        self,
        ref_body_pos: np.ndarray,
        ref_body_rot_xyzw: np.ndarray,
        f_cmd_torsoyaw: np.ndarray,
        contact: np.ndarray,
        dt: float,
        t_cmd_torsoyaw: np.ndarray | None = None,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Return (dof_priv_delta[ndof] onnx-order, xpriv_anchor_pos_delta[3], xpriv_anchor_rot_delta[4] xyzw).

        ref_body_pos/rot are the CURRENT reference full-body pose ([Nb,3] / [Nb,4] xyzw, g1_holo_compat
        body order). f_cmd_torsoyaw is the per-hand commanded force [H,3] in the torso-yaw frame (already
        gated: 0 when force not applied). contact is [H] in {0,1}. Zeros out to x_priv==x_ref at f=0.
        ``t_cmd_torsoyaw`` [H,3] is the per-hand commanded MOMENT (torso-yaw frame, N.m); ignored unless
        cfg.enable_torque -- then the hand also TWISTS to exert it (WRENCH), same closed loop as training.
        """
        from protomotions.utils.rotations import (  # noqa: PLC0415
            calc_heading_quat,
            exp_map_to_quat,
            quat_conjugate,
            quat_mul,
            quaternion_to_matrix,
        )

        pos = torch.as_tensor(ref_body_pos, dtype=self._dtype, device=self.device).unsqueeze(0)  # [1,Nb,3]
        rot_xyzw = torch.as_tensor(ref_body_rot_xyzw, dtype=self._dtype, device=self.device).unsqueeze(0)  # [1,Nb,4]
        f_cmd_eff = torch.as_tensor(f_cmd_torsoyaw, dtype=self._dtype, device=self.device).unsqueeze(0)  # [1,H,3]
        contact_t = torch.as_tensor(contact, dtype=self._dtype, device=self.device).view(1, self._H)
        want_torque = bool(self.cfg.enable_torque) and t_cmd_torsoyaw is not None
        if want_torque:
            t_cmd_eff = torch.as_tensor(t_cmd_torsoyaw, dtype=self._dtype, device=self.device).unsqueeze(0)  # [1,H,3]
        else:
            t_cmd_eff = torch.zeros_like(f_cmd_eff)

        # short-circuit: no force AND no torque -> x_priv == x_ref (zero deltas), coast state toward 0
        if float(f_cmd_eff.norm()) < 1e-4 and float(t_cmd_eff.norm()) < 1e-4:
            self._e_lead *= 0.0
            self._e_ang *= 0.0
            self.last_x_priv_bodies = None
            self.last_x_priv_rot = None
            self.last_force_cmd_eff = np.zeros((self._H, 3), np.float32)
            self.last_torque_cmd_eff = np.zeros((self._H, 3), np.float32)
            return (
                np.zeros(self._n_dof, np.float32),
                np.zeros(3, np.float32),
                np.array([0.0, 0.0, 0.0, 1.0], np.float32),
            )

        rot_wxyz = rot_xyzw[..., [3, 0, 1, 2]]
        ref_anchor_rot = rot_xyzw[:, self._anchor_idx]  # [1,4] xyzw
        heading = calc_heading_quat(ref_anchor_rot, w_last=True)  # [1,4]
        active = (f_cmd_eff.norm(dim=-1, keepdim=True) > 1e-4).float()  # [1,H,1]
        n_ref_w = self._rot_hands(heading, torch.nn.functional.normalize(f_cmd_eff, dim=-1) * active)  # [1,H,3]
        # WRENCH moment axis: world via the FULL reference anchor rotation (not heading), matching the
        # training twist target + measurement. Direction is magnitude-invariant, so it is safe pre-cap.
        active_m = (t_cmd_eff.norm(dim=-1, keepdim=True) > 1e-4).float()  # [1,H,1]
        m_ref_w = self._rot_hands(ref_anchor_rot, torch.nn.functional.normalize(t_cmd_eff, dim=-1) * active_m)

        # (1) endpoint impedance at the reference pose + feasibility cap on the effective command(s)
        if want_torque:
            kv, cv, fcone, jtn, kw, cw, jtm = self._endpoint_impedance(
                pos, rot_wxyz, n_ref_w, quaternion_to_matrix, m_w=m_ref_w
            )
            self._K_v_env, self._C_v_env, self._K_w_env, self._C_w_env = kv, cv, kw, cw
            # (1a) per-channel REACH caps (excursion is NOT shared): |F|<=K_v*max_lead, |tau|<=K_w*max_ang_lead
            f_reach = kv * self.cfg.max_lead  # [1,H]
            t_reach = kw * self.cfg.max_ang_lead  # [1,H]
            fcur = f_cmd_eff.norm(dim=-1, keepdim=True)
            tcur = t_cmd_eff.norm(dim=-1, keepdim=True)
            f_cmd_eff = f_cmd_eff * (f_reach.unsqueeze(-1) / fcur.clamp_min(1e-6)).clamp(max=1.0)
            t_cmd_eff = t_cmd_eff * (t_reach.unsqueeze(-1) / tcur.clamp_min(1e-6)).clamp(max=1.0)
            # (1b) COMBINED effort cone: force + torque SHARE the arm actuators, so ONE scale per hand
            # bounds BOTH via the per-joint torque tau_joint = |F|*(J_p^T n) + |tau|*(J_r^T m).
            fmag = f_cmd_eff.norm(dim=-1)  # [1,H]
            tmag = t_cmd_eff.norm(dim=-1)
            s = torch.ones_like(fmag)
            for h in range(self._H):
                tj = jtn[h] * fmag[:, h : h + 1] + jtm[h] * tmag[:, h : h + 1]  # [1,n_arm]
                s_cone = (self._arm_tau[h] / tj.abs().clamp_min(1e-9)).min(dim=-1).values
                s[:, h] = (self.cfg.force_cone_frac * s_cone).clamp(max=1.0)
            f_cmd_eff = f_cmd_eff * s.unsqueeze(-1)
            t_cmd_eff = t_cmd_eff * s.unsqueeze(-1)
        else:
            kv, cv, fcone, _jtn = self._endpoint_impedance(pos, rot_wxyz, n_ref_w, quaternion_to_matrix)
            self._K_v_env, self._C_v_env = kv, cv
            cap = torch.minimum(fcone * self.cfg.force_cone_frac, kv * self.cfg.max_lead)  # [1,H]
            cur = f_cmd_eff.norm(dim=-1, keepdim=True)
            f_cmd_eff = f_cmd_eff * (cap.unsqueeze(-1) / cur.clamp_min(1e-6)).clamp(max=1.0)

        # (2) balance-cap feasibility scale s on the command
        f_cmd_eff = self._apply_balance_cap(pos, rot_xyzw, f_cmd_eff, contact_t, quaternion_to_matrix)
        # The student's command observation uses the same feasible wrench that generated
        # its brace, matching TaskModeControl._gather rather than the uncapped dial.
        self.last_force_cmd_eff = f_cmd_eff[0].cpu().numpy().copy()
        self.last_torque_cmd_eff = t_cmd_eff[0].cpu().numpy().copy()

        # world-frame command (reference heading)
        f_cmd_w = self._rot_hands(heading, f_cmd_eff)  # [1,H,3]

        # (3) first-order virtual-reference hand lead (contact_damping)
        kv_e = self._K_v_env.clamp_min(1e-6).unsqueeze(-1)
        cv_e = self._C_v_env.clamp_min(1e-6).unsqueeze(-1)
        c = contact_t.unsqueeze(-1)
        e_dot = (f_cmd_w - kv_e * self._e_lead) / cv_e
        e = (self._e_lead + e_dot * dt) * c
        lead_norm = e.norm(dim=-1, keepdim=True)
        e = e * (self.cfg.max_lead / lead_norm.clamp_min(1e-6)).clamp(max=1.0)
        self._e_lead = e
        # Diagnostics: the COMMANDED lead and the endpoint stiffness it was derived from. The
        # predicted force is K_v * |e| -- compare it against a load cell to separate a contact/series
        # stiffness error (arm reaches |e| but the gauge reads less) from an under-reach (it does not).
        self.last_kv = self._K_v_env[0].detach().cpu().numpy().astype(np.float32)
        self.last_lead = e[0].norm(dim=-1).detach().cpu().numpy().astype(np.float32)
        hand_target = pos[:, self._hand_ids] + e  # [1,H,3]

        # (3b) WRENCH: angular first-order virtual-reference twist lead (rotational twin of e), and the
        # displaced hand TWIST target q_ref_hand (x) exp(theta*). None (force-only) when torque is off.
        hand_quat_target_w = None
        tau_cmd_w = None
        if want_torque:
            kw_e = self._K_w_env.clamp_min(1e-6).unsqueeze(-1)
            cw_e = self._C_w_env.clamp_min(1e-6).unsqueeze(-1)
            tau_cmd_w = t_cmd_eff.norm(dim=-1, keepdim=True) * m_ref_w  # [1,H,3] world moment along m_hat
            theta_dot = (tau_cmd_w - kw_e * self._e_ang) / cw_e
            e_ang = (self._e_ang + theta_dot * dt) * c
            ang_norm = e_ang.norm(dim=-1, keepdim=True)
            e_ang = e_ang * (self.cfg.max_ang_lead / ang_norm.clamp_min(1e-6)).clamp(max=1.0)
            self._e_ang = e_ang
            dq = exp_map_to_quat(e_ang.reshape(-1, 3), w_last=True).reshape(1, self._H, 4)  # xyzw
            q_ref_hand_w = rot_xyzw[:, self._hand_ids]  # [1,H,4] xyzw
            q_tgt_xyzw = quat_mul(dq.reshape(-1, 4), q_ref_hand_w.reshape(-1, 4), True).reshape(1, self._H, 4)
            hand_quat_target_w = q_tgt_xyzw[..., [3, 0, 1, 2]]  # -> wxyz for the IK
            self.last_ang_lead = e_ang[0].norm(dim=-1).detach().cpu().numpy().astype(np.float32)

        # (4) CoP-aware CoM lean + whole-body IK -> theta_xpriv, xpriv anchor
        dof_delta, anch_pos_delta, anch_rot_delta_xyzw = self._solve_whole_body(
            pos, rot_wxyz, hand_target, f_cmd_w, contact_t, quat_mul, quat_conjugate, tau_cmd_w, hand_quat_target_w
        )
        return dof_delta, anch_pos_delta, anch_rot_delta_xyzw

    def _endpoint_impedance(self, pos, rot_wxyz, n_w, quaternion_to_matrix, m_w=None):
        """K_v=1/(n^T J Kq^-1 J^T n) clamped, C_v=1/(n^T J Kd^-1 J^T n), F_max torque cone. [1,H] each.
        Also returns ``jtn`` (J_p^T n_hat per hand, for the combined effort cone). When ``m_w`` is given
        (WRENCH), additionally returns the angular twins K_w, C_w and ``jtm`` (J_r^T m_hat per hand)."""
        rotm = quaternion_to_matrix(rot_wxyz.reshape(-1, 4), w_last=False).reshape(pos.shape[0], pos.shape[1], 3, 3)
        jp, jr = self._ik._body_jacobians(pos, rotm)  # noqa: SLF001 (reuse the IK's analytic Jacobians)
        kv = torch.empty(1, self._H, device=self.device)
        cv = torch.empty(1, self._H, device=self.device)
        fcone = torch.empty(1, self._H, device=self.device)
        jtn_list: list[torch.Tensor] = []
        want_ang = m_w is not None
        kw = torch.empty(1, self._H, device=self.device) if want_ang else None
        cw = torch.empty(1, self._H, device=self.device) if want_ang else None
        jtm_list: list[torch.Tensor] | None = [] if want_ang else None
        for h in range(self._H):
            cols = self._arm_cols[h]
            jh = jp[:, int(self._hand_ids[h])][:, :, cols]  # [1,3,n_arm]
            n = n_w[:, h]  # [1,3]
            cx = torch.einsum("bij,j,bkj->bik", jh, self._arm_invkp[h], jh)
            cd = torch.einsum("bij,j,bkj->bik", jh, self._arm_invkd[h], jh)
            qx = torch.einsum("bi,bij,bj->b", n, cx, n).clamp_min(1e-9)
            qd = torch.einsum("bi,bij,bj->b", n, cd, n).clamp_min(1e-9)
            k = (1.0 / qx).clamp(self.cfg.kv_endpoint_clamp[0], self.cfg.kv_endpoint_clamp[1])
            cvh = 1.0 / qd
            jtn = torch.einsum("bij,bi->bj", jh, n)
            fc = (self._arm_tau[h] / jtn.abs().clamp_min(1e-9)).min(dim=-1).values
            act = n.norm(dim=-1) > 1e-6
            kv[:, h] = torch.where(act, k, torch.full_like(k, self.cfg.k_v_fallback))
            cv[:, h] = torch.where(act, cvh, self._C_v_env[:, h])
            fcone[:, h] = torch.where(act, fc, torch.full_like(fc, 1e6))
            jtn_list.append(jtn)
            if want_ang:
                jrh = jr[:, int(self._hand_ids[h])][:, :, cols]  # [1,3,n_arm] rotation Jacobian
                m = m_w[:, h]  # [1,3]
                crr = torch.einsum("bij,j,bkj->bik", jrh, self._arm_invkp[h], jrh)
                crd = torch.einsum("bij,j,bkj->bik", jrh, self._arm_invkd[h], jrh)
                qr = torch.einsum("bi,bij,bj->b", m, crr, m).clamp_min(1e-9)
                qrd = torch.einsum("bi,bij,bj->b", m, crd, m).clamp_min(1e-9)
                kwv = (1.0 / qr).clamp(self.cfg.kw_endpoint_clamp[0], self.cfg.kw_endpoint_clamp[1])
                cwv = 1.0 / qrd
                jtm = torch.einsum("bij,bi->bj", jrh, m)
                act_m = m.norm(dim=-1) > 1e-6
                kw[:, h] = torch.where(act_m, kwv, torch.full_like(kwv, self.cfg.k_w_fallback))
                cw[:, h] = torch.where(act_m, cwv, self._C_w_env[:, h])
                jtm_list.append(jtm)
        if want_ang:
            return kv, cv, fcone, jtn_list, kw, cw, jtm_list
        return kv, cv, fcone, jtn_list

    def _apply_balance_cap(self, ref_pos, ref_rot_xyzw, f_cmd_eff, contact_t, quaternion_to_matrix):
        cfg = self.cfg
        if not cfg.balance_feasibility_cap:
            return f_cmd_eff
        device, dtype = self.device, self._dtype
        n_env = 1
        if self._balance_dirs is None:
            k = max(int(cfg.balance_n_dirs), 3)
            ang = torch.arange(k, device=device, dtype=dtype) * (2.0 * np.pi / k)
            self._balance_dirs = torch.stack([torch.cos(ang), torch.sin(ang)], dim=-1)
        u = self._balance_dirs
        masses, M = self._masses, self._M
        from protomotions.utils.rotations import calc_heading_quat  # noqa: PLC0415

        heading = calc_heading_quat(ref_rot_xyzw[:, self._anchor_idx], w_last=True)
        f_cmd_w = self._rot_hands(heading, f_cmd_eff)
        feet = ref_pos[:, self._foot_ids]
        if cfg.com_cop_contact_weighted:
            fz = feet[..., 2]
            gz = fz.min(dim=1, keepdim=True).values
            wfoot = torch.sigmoid((cfg.com_cop_height_thresh - (fz - gz)) / max(cfg.com_cop_height_scale, 1e-6))
            cop = (wfoot.unsqueeze(-1) * feet).sum(1) / wfoot.sum(1, keepdim=True).clamp_min(1e-6)
        else:
            wfoot = torch.ones(feet.shape[:2], device=device, dtype=dtype)
            cop = feet.mean(dim=1)
        ref_com = (masses.view(1, -1, 1) * ref_pos).sum(1) / M
        reaction = -(f_cmd_w * contact_t.unsqueeze(-1))
        lever = ref_pos[:, self._hand_ids] - cop.unsqueeze(1)
        moment = torch.cross(lever, reaction, dim=-1).sum(1)
        mg = M * 9.81
        delta = torch.stack([-moment[:, 1] / mg, moment[:, 0] / mg], dim=-1)
        dmag = delta.norm(dim=-1)
        rot = quaternion_to_matrix(
            ref_rot_xyzw[:, self._foot_ids][..., [3, 0, 1, 2]].reshape(-1, 4), w_last=False
        ).reshape(n_env, len(self._foot_ids), 3, 3)
        fx = rot[..., :2, 0]
        fy = rot[..., :2, 1]
        fx = fx / fx.norm(dim=-1, keepdim=True).clamp_min(1e-6)
        fy = fy / fy.norm(dim=-1, keepdim=True).clamp_min(1e-6)
        hl, hw, fc = cfg.foot_half_length, cfg.foot_half_width, cfg.foot_center_offset
        signs = torch.tensor([[1.0, 1.0], [1.0, -1.0], [-1.0, 1.0], [-1.0, -1.0]], device=device, dtype=dtype)
        center_xy = feet[..., :2] + fc * fx
        corner_off = signs[:, 0].view(1, 1, 4, 1) * hl * fx.unsqueeze(2) + signs[:, 1].view(
            1, 1, 4, 1
        ) * hw * fy.unsqueeze(2)
        corners = center_xy.unsqueeze(2) + wfoot.view(n_env, -1, 1, 1) * corner_off
        proj = torch.einsum("kc,nfmc->nfmk", u, corners)
        h = proj.reshape(n_env, -1, u.shape[0]).max(dim=1).values
        h = h - cfg.com_stability_margin
        uc0 = torch.einsum("kc,nc->nk", u, ref_com[:, :2])
        dir_unit = delta / dmag.clamp_min(1e-9).unsqueeze(-1)
        denom = torch.einsum("kc,nc->nk", u, dir_unit)
        t_num = h - uc0
        inf = torch.full_like(h, float("inf"))
        d_front = torch.where(denom > 1e-6, t_num / denom.clamp_min(1e-9), inf).min(dim=1).values
        if cfg.cop_counterbalance:
            d_rear = torch.where(denom < -1e-6, t_num / (-denom).clamp_min(1e-9), inf).min(dim=1).values
            self._cop_rear = d_rear.clamp_min(0.0)
            d_boundary = (d_front + d_rear).clamp_min(0.0)
        else:
            d_boundary = d_front
        s = (d_boundary / dmag.clamp_min(1e-6)).clamp(0.0, 1.0)
        s = s.clamp_min(cfg.balance_min_scale)
        s = torch.where(dmag < 1e-6, torch.ones_like(s), s)
        a = float(cfg.balance_ema_alpha)
        s = a * s + (1.0 - a) * self._balance_s_ema
        self._balance_s_ema = s
        return f_cmd_eff * s.view(n_env, 1, 1)

    def _solve_whole_body(
        self,
        ref_pos,
        ref_quat_wxyz,
        hand_target,
        f_cmd_w,
        contact_t,
        quat_mul,
        quat_conjugate,
        tau_cmd_w=None,
        hand_quat_target_w=None,
    ):
        cfg = self.cfg
        ik = self._ik
        masses, M = self._masses, self._M
        feet = ref_pos[:, self._foot_ids]
        if cfg.com_cop_contact_weighted:
            fz = feet[..., 2]
            gz = fz.min(dim=1, keepdim=True).values
            wfoot = torch.sigmoid((cfg.com_cop_height_thresh - (fz - gz)) / max(cfg.com_cop_height_scale, 1e-6))
            cop = (wfoot.unsqueeze(-1) * feet).sum(1) / wfoot.sum(1, keepdim=True).clamp_min(1e-6)
        else:
            cop = feet.mean(dim=1)
        ref_com = (masses.view(1, -1, 1) * ref_pos).sum(1) / M
        reaction = -(f_cmd_w * contact_t.unsqueeze(-1))
        lever = ref_pos[:, self._hand_ids] - cop.unsqueeze(1)
        moment = torch.cross(lever, reaction, dim=-1).sum(1)
        if tau_cmd_w is not None:
            # WRENCH: a commanded COUPLE contributes DIRECTLY to the balance moment (no lever arm); the
            # reaction couple on the body is -tau_cmd, contact-gated. Matches tasks.force_track.
            moment = moment - (tau_cmd_w * contact_t.unsqueeze(-1)).sum(1)
        mg = M * 9.81
        shift = torch.stack([-moment[:, 1] / mg, moment[:, 0] / mg, torch.zeros_like(moment[:, 0])], dim=-1)
        nrm = shift[:, :2].norm(dim=-1, keepdim=True)
        if cfg.cop_counterbalance and self._cop_rear is not None:
            lean_mag = (nrm.squeeze(-1) - self._cop_rear).clamp(min=0.0).clamp(max=cfg.com_shift_max)
            dir_xy = shift[:, :2] / nrm.clamp_min(1e-9)
            lean = torch.cat([dir_xy * lean_mag.unsqueeze(-1), shift[:, 2:]], dim=-1)
        else:
            scale = (cfg.com_shift_max / nrm.clamp_min(1e-9)).clamp(max=1.0)
            lean = torch.cat([shift[:, :2] * scale, shift[:, 2:]], dim=-1)
        com_target = ref_com + lean
        if cfg.local_frame_lead:
            hand_target = hand_target + (1.0 - cfg.brace_credit_frac) * lean.unsqueeze(1)
        a = self._anchor_idx
        xp, xr_wxyz, theta, theta_ref = ik.solve(
            ref_quat_wxyz,
            ref_pos[:, 0],
            hand_target,
            com_target,
            foot_target_pos=feet,
            foot_target_quat=ref_quat_wxyz[:, self._foot_ids],
            seed_theta=self._wb_seed_theta,
            num_iters=cfg.wb_ik_iters,
            hand_target_quat_w=hand_quat_target_w,  # WRENCH twist (None -> pin hand to its reference rot)
        )
        self._wb_seed_theta = theta
        # FULL-BODY x_priv, published for the Cartesian keypoint goal (C2). The IK already returns
        # it; only the deltas were being kept. Exports carrying local_keypoint_target_poses take
        # hand_force.x_priv_{bodies,rot} as ONNX inputs, and their neutral value is the REFERENCE
        # pose (the obs differences x_priv against it), not zeros -- so the runner has to feed the
        # real thing. xyzw to match the obs/ONNX convention; the IK works in wxyz.
        self.last_x_priv_bodies = xp[0].detach().cpu().numpy().astype(np.float32)  # [Nb,3]
        self.last_x_priv_rot = xr_wxyz[0][:, [1, 2, 3, 0]].detach().cpu().numpy().astype(np.float32)  # [Nb,4]
        dof_delta = (theta - theta_ref)[0]  # [ndof] kinematic order
        # SERIES-COMPLIANCE (half-force fix): scale ONLY the arm joint rows so the halved servo settles
        # at the equilibrium lead (F_meas = F_cmd), matching control.py's series_comp_full_xpriv_goal.
        # Legs/torso/anchor (force-driven brace) stay 1x. _arm_cols[h] = 6 + kinematic dof index.
        if self.cfg.series_comp_full_xpriv_goal and self.cfg.dof_priv_delta_scale != 1.0:
            for cols in self._arm_cols:
                idx = cols - 6
                dof_delta[idx] = dof_delta[idx] * self.cfg.dof_priv_delta_scale
        r_wxyz = quat_mul(quat_conjugate(ref_quat_wxyz[:, a], False), xr_wxyz[:, a], False)  # [1,4] wxyz
        anch_rot_delta = r_wxyz[0, [1, 2, 3, 0]]  # -> xyzw
        anch_pos_delta = (xp[:, a] - ref_pos[:, a])[0]  # [3]
        # kinematic dof order -> ONNX joint order
        dof_onnx = dof_delta[torch.as_tensor(self._kin_to_onnx, device=self.device)]
        return (
            dof_onnx.cpu().numpy().astype(np.float32),
            anch_pos_delta.cpu().numpy().astype(np.float32),
            anch_rot_delta.cpu().numpy().astype(np.float32),
        )
