"""BRACE force and moment tracking policy for RoboJuDo simulation and Unitree G1 deployment."""

from __future__ import annotations

import logging
import os
import re
import sys
import time
from pathlib import Path

from .runtime import ROOT, configure
from .wrench import student_wrench_commands

configure()

import numpy as np
import onnxruntime as ort
import yaml
from robojudo.config import cfg_registry
from robojudo.config.g1.env.g1_mujuco_env_cfg import G1MujocoEnvCfg
from robojudo.config.g1.env.g1_real_env_cfg import G1RealEnvCfg, G1UnitreeCfg
from robojudo.controller.ctrl_cfgs import KeyboardCtrlCfg, UnitreeCtrlCfg
from robojudo.pipeline.pipeline_cfgs import RlPipelineCfg
from robojudo.policy import Policy, policy_registry
from robojudo.policy.policy_cfgs import PolicyCfg
from robojudo.tools.tool_cfgs import DoFConfig

# Heading alignment is vendored inside robojudo (no ProtoMotions import needed).
from robojudo.utils.motion_utils import apply_heading_offset_np, compute_yaw_offset_np

logger = logging.getLogger(__name__)


def _rotate_yaw_np(offset_quat_xyzw: np.ndarray, positions: np.ndarray) -> np.ndarray:
    """Rotate position vectors by the YAW-ONLY offset ``compute_yaw_offset_np`` returns.

    The companion of :func:`apply_heading_offset_np` for positions: that one carries body
    ROTATIONS into the robot's heading frame, this one carries the matching body POSITIONS.
    ``positions`` is ``[..., 3]``; the rotation is about the world z axis, so the z column is
    untouched. About the world ORIGIN, which is the right choice here -- every consumer either
    differences positions against an anchor (the offset cancels) or reads z only.
    """
    q = np.asarray(offset_quat_xyzw, dtype=np.float64).reshape(4)
    z, w = float(q[2]), float(q[3])
    cos_psi = 1.0 - 2.0 * z * z
    sin_psi = 2.0 * z * w
    out = np.array(positions, dtype=np.float32, copy=True)
    x = out[..., 0].copy()
    y = out[..., 1].copy()
    out[..., 0] = cos_psi * x - sin_psi * y
    out[..., 1] = sin_psi * x + cos_psi * y
    return out


# ---------------------------------------------------------------------------
# MCC measured-force estimator (Jacobian-transpose wrench, no force sensor)
# ---------------------------------------------------------------------------
# Extracted to mcc_force_estimator.py so the free-space characterization script can reuse the
# exact estimation math without importing this robojudo policy module.
# ---------------------------------------------------------------------------
# Dex3 finger grip (own DDS path; the tracker's 29 actions are body/arm only)
# ---------------------------------------------------------------------------
from .dex3_grip import Dex3Grip  # noqa: E402
from .mcc_force_estimator import G1_ARM_JOINTS_BY_SITE  # noqa: E402
from .mcc_force_estimator import MccHandForceEstimator as _MccHandForceEstimator  # noqa: E402

# ---------------------------------------------------------------------------
# Policy config
# ---------------------------------------------------------------------------


class ProtoMotionsForceTrackPolicyCfg(PolicyCfg):
    """Config for :class:`ProtoMotionsForceTrackPolicy`.

    ``obs_dof`` / ``action_dof`` are placeholders; the real DOF config is loaded from the
    ONNX YAML metadata at runtime (the ONNX outputs absolute PD targets).
    """

    policy_type: str = "ProtoMotionsForceTrackPolicy"
    robot: str = "g1"
    disable_autoload: bool = True

    # unified_pipeline.onnx (force-conditioned mimic tracker); its sibling .yaml is the contract.
    onnx_path: str | None = None

    # MJCF used for FK recovery of the reference torso orientation. Must match the ONNX
    # body_names/anchor (the model the policy was exported against).
    mjcf_path: str = "mjcf/g1_holo_compat.xml"

    # --- reference clip (the same motion file you pass in sim) --------------------------
    motion_file: str | None = None
    motion_index: int = 0
    loop: bool = True
    # Optional sub-range to loop within (diagnostic: hold a short standing segment, e.g. 0..10).
    loop_start: int = 0
    loop_end: int | None = None
    # Hold the FINAL frame of the clip (clip source only): pins the loop sub-range to the last
    # frame, overriding loop_start/loop_end. Use it to push against the LAST pose of a VR-recorded
    # take (record_force_track_vr.py) without having to know the frame count. No-op for VR.
    loop_hold_last: bool = False

    # --- pose source --------------------------------------------------------------------
    # "clip" = recorded reference (needs motion_file); "vr" = live PICO teleop stream
    # (g1_mimic_teleop.VRStreamPlayer). In VR mode the commanded force is gated on the B
    # button (right_key_two): the dial is applied only while B is held, else 0.
    pose_source: str = "clip"
    vr_req_addr: str = "tcp://127.0.0.1:28701"
    vr_rep_addr: str = "tcp://127.0.0.1:28702"
    vr_ctrl_addr: str = "tcp://127.0.0.1:28703"
    vr_low_watermark: int = 10
    vr_chunk_frames: int = 5
    vr_inflight_lifetime_steps: int = 3
    vr_dataset_joint_names: list[str] | None = None
    # VR reference smoothing (parity with MimicVRPolicy; both OFF by default). Live VR references
    # are jittery and their finite-difference dof_vel spikes far above a clip's, which drives the
    # tracker to vibrate/flail. vr_ref_lowpass_alpha EMAs the retargeted joint angles before
    # differencing (1.0 = off; 0.4-0.6 = strong smoothing); vr_ref_max_dof_vel clamps |reference
    # dof_vel| per joint in rad/s (None = off; ~4.0 typical). Enable these if the robot vibrates.
    vr_ref_lowpass_alpha: float = 1.0
    vr_ref_max_dof_vel: float | None = None
    # Operator PAUSE button (VR mode, opt-in). When True the PICO Y button (left_key_two)
    # toggles a reference HOLD: the robot keeps tracking the pose the operator was in at the
    # press, so they can walk around / re-center the headset; pressing Y again re-anchors the
    # stream and eases back into live tracking. False => Y only acts as part of the A+B+X+Y
    # E-stop chord (unchanged behavior).
    vr_enable_pause_button: bool = False
    # EMA on the online x_priv goal (dof_priv_delta / xpriv_anchor_*) -- a jitter source unique to
    # the force tracker (the per-step whole-body IK can step). 1.0 = off; 0.3-0.6 smooths the brace.
    xpriv_ema_alpha: float = 1.0
    # Idle reference (VR mode; parity with MimicVRPolicy): while no VR is streaming (before PICO
    # right-A, or after a pause) loop a short STANDING segment of a recorded clip instead of freezing
    # the rest pose. A frozen pose has dof_vel == 0 -- out-of-distribution for a locomotion-trained
    # tracker -- which makes it flail/vibrate; a looped standing segment keeps the reference (and its
    # velocities) in-distribution so the robot stands cleanly until streaming starts. None => legacy
    # (the VR source holds its own frozen rest pose).
    idle_motion_file: str | None = None
    idle_frame_start: int = 0
    idle_frame_end: int = 10

    # --- force dial ---------------------------------------------------------------------
    # Commanded per-hand force [fx, fy, fz], torso-yaw frame, Newtons. Applied to both
    # hands (deploy analogue of the sim ``constant_force_xyz`` override).
    hand_force_xyz: tuple[float, float, float] = (0.0, 0.0, 0.0)
    # force_dual task mode (FlowBaseLatentDecoderModel exports with a task_mode input). "exert" =
    # actively exert the commanded force -- the online x_priv IK braces the reference (dof_priv_delta
    # nonzero); "comp" = force compensation -- feed x_ref directly (no brace, deltas zero). Sets the
    # mode one-hot fed to task_mode.mode_onehot. Ignored by exports without a task_mode input.
    task_mode: str = "exert"
    resolved_config: str | None = None
    # Clip-mode force trigger (hardware force-exertion test, no VR). When True the commanded force is
    # gated on a keyboard TOGGLE (press H) -- the deploy analogue of the VR B button: the robot tracks
    # the reference clip force-free, then exerts on H (which triggers the online x_priv IK), and stops
    # on the next H. Decoupled from R (R re-enters the blend-in, where running the IK overruns the
    # control period -> frame drops). False (default) keeps the legacy clip behavior (force always on).
    clip_force_keyboard: bool = False
    # Optional PER-HAND overrides of the dial (torso-yaw N). When set they replace
    # ``hand_force_xyz`` for that hand only; ``None`` falls back to it. Hand order is
    # [left, right] (matches ``mcc_hand_sites`` and the training convention). Use these to
    # command ANTISYMMETRIC forces -- e.g. a squeeze to pick a box: left = (0,-F,0),
    # right = (0,+F,0) so both hands press inward along +/-y toward the object.
    hand_force_xyz_left: tuple[float, float, float] | None = None
    hand_force_xyz_right: tuple[float, float, float] | None = None
    # --- torque (wrench) dial -----------------------------------------------------------
    # Commanded per-hand MOMENT [tx, ty, tz], torso-yaw frame, N.m (deploy analogue of the sim
    # ``constant_torque_xyz``). Only used by WRENCH checkpoints (enable_torque in the resolved
    # config); the online x_priv IK then TWISTS the hand to exert it. The moment vector is the
    # rotation axis (right-hand rule): e.g. (t,0,0) = rotation in the yz plane about +x. Zero (the
    # default) => force-only, byte-identical to the pre-wrench deploy. Per-hand overrides mirror the
    # force dial (fall back to ``hand_torque_xyz`` when None).
    hand_torque_xyz: tuple[float, float, float] = (0.0, 0.0, 0.0)
    hand_torque_xyz_left: tuple[float, float, float] | None = None
    hand_torque_xyz_right: tuple[float, float, float] | None = None
    # Object contact stiffness (N/m) fed to the policy's ``k_v_obs`` input, i.e. the deploy
    # analogue of the sim ``K_v`` -- the series stiffness of robot+object the policy conditions
    # on. Only consumed by checkpoints whose actor takes k_v_obs (flow_prior_rl / RMA force
    # teachers); ignored when the ONNX has no k_v input. Constant per run, ungated (unlike the
    # force dial), fed every step. Keep it inside the trained K_v range.
    hand_force_kv: float = 200.0

    # --- Dex3 hand grip (VR index triggers; real robot only) ----------------------------
    # Close the Dex3 hands on the PICO index triggers (LEFT trigger -> left hand, RIGHT ->
    # right), open on release -- a latched binary grip, independent per hand, to grasp an
    # object while the arms squeeze it with the force dial. Requires the robot's Dex3 hands
    # connected and the env ``hand_type="Dex-3"``; the ``--enable-dex3-hands`` launcher flag
    # sets both. Off by default: ``hand_pose`` stays None and the deploy is unchanged. Only
    # active with ``pose_source="vr"`` (the trigger signal comes from the VR stream).
    enable_dex3_hands: bool = False
    # Per-hand 7-DOF Dex3 targets (rad), Unitree motor order
    # [thumb_0, thumb_1, thumb_2, middle_0, middle_1, index_0, index_1]. OPEN = fingers
    # extended (zeros); CLOSED = a grasp pushed NEAR the Dex3 joint limits (right hand mirrored:
    # index/middle curl +, thumb_2 -). MAX-GRIP RATIONALE: grip torque ~= kp*(q_target -
    # q_actual), so it is maximized by commanding the finger WELL PAST where the object stops
    # it -- with a large blocked error the torque saturates at the Dex3 motor limit (~1-1.75
    # N.m/joint, the true ceiling). These targets sit ~0.15 rad inside the hard stops (Unitree
    # limits: L index/middle [-1.57,0]/[-1.75,0], thumb_1 [-0.72,1.05], thumb_2 [0,1.75]; R
    # mirrored). thumb_0 stays 0 (opposition axis: spreading it fouls a bar/handle grasp).
    # Over-driving a blocked finger is a STALL, which is what ``dex3_grip.Dex3Grip``'s thermal
    # error cap exists to survive -- keep ``dex3_thermal_guard`` on with these targets.
    # TUNE ON HARDWARE (``--dex3-left-q-closed`` / ``--dex3-right-q-closed``).
    dex3_left_q_open: tuple[float, ...] = (0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
    dex3_right_q_open: tuple[float, ...] = (0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
    dex3_left_q_closed: tuple[float, ...] = (0.0, 0.9, 1.6, -1.4, -1.6, -1.4, -1.6)
    dex3_right_q_closed: tuple[float, ...] = (0.0, -0.9, -1.6, 1.4, 1.6, 1.4, 1.6)
    # Grip ramp (s): the trigger's rising edge interpolates the fingers from where they
    # MEASURE to the closed preset over ``dex3_close_seconds`` instead of stepping there in one
    # tick (a step slams the object out of the hand); release ramps back open.
    dex3_close_seconds: float = 1.5
    dex3_open_seconds: float = 0.75
    # Finger PD gains for the DIRECT command path. The C++ driver's are fixed at 1.5/0.1.
    dex3_kp: float = 2.0
    dex3_kd: float = 0.1
    # "direct": publish rt/dex3/{l,r}/cmd from this process -- RIS-packed enable mode, settable
    # gains, and a true relax (zero gains) on shutdown. "env": route through the C++ driver
    # (``env.step(pd_target, hand_pose)``; fixed mode=1/kp=1.5/kd=0.1) as the fallback.
    # Exactly one of the two may publish to a hand -- never both.
    dex3_cmd_path: str = "direct"
    # Read rt/dex3/{l,r}/state (read-only) for the measured finger q + motor temperatures: the
    # ramp starts from the real finger pose and the thermal guard caps the position error so a
    # blocked (stalled) finger does not cook itself into a latched cutout mid-grasp.
    dex3_use_feedback: bool = True
    dex3_thermal_guard: bool = True
    dex3_state_timeout_s: float = 0.25
    # Robot interface, mirrored from the env's ``unitree.net_if``. Only used if the Unitree
    # controller has not already created the in-process DDS domain (normally it has).
    dex3_net_if: str | None = None

    # --- measured-force feedback (MCC; real robot only) ---------------------------------
    # When True, fill ``hand_force_meas`` from MCC's Jacobian-transpose wrench estimate.
    # When False (sim / bring-up), the measured channel stays 0.
    enable_mcc: bool = False
    # Sign applied to MCC's wrench estimate before it fills hand_force_meas. MCC solves
    # J^T F = -(tau - bias), which yields the wrench the OBJECT exerts on the ROBOT (the
    # reaction). Training defines F_meas as the force the ROBOT exerts on the OBJECT (along the
    # push axis, same sign as the dial), so the two are opposite -> default -1.0 to match the
    # trained convention. Flip to +1.0 if your tau_est sign convention already aligns; the
    # startup sign guard (see _monitor_force_sign) warns if this looks wrong on contact.
    hand_force_meas_sign: float = -1.0
    # extras/minimalist_compliance_control checkout root (added to sys.path; also the base
    # for the scene XML if mcc_scene_xml is relative).
    mcc_root: str | None = None
    # MuJoCo scene with the two hand SITES the wrench is estimated at. Relative paths are
    # resolved against mcc_root. Default matches MCC's g1.gin.
    mcc_scene_xml: str = "descriptions/unitree_g1/scene.xml"
    mcc_hand_sites: tuple[str, str] = ("left_palm", "right_palm")
    # End-effector payload for MCC gravity comp. The bare G1 arm MJCF gives the attached hand no
    # mass (rubber_hand is a visual-only geom), so the estimator under-cancels the real arm weight
    # -> a persistent phantom wrench at the hand (mostly +z). Set the real per-hand end-effector
    # mass (kg) and its COM (m, in the wrist_yaw_link body frame) to add it into the model's wrist
    # inertial. Dex3 hands: ~0.527 kg at ~(0.112, 0.0, -0.001). 0 (default) = bare model (no add).
    mcc_hand_payload_mass: float = 0.0
    mcc_hand_payload_com: tuple[float, float, float] = (0.0, 0.0, 0.0)

    # --- MCC free-space tare (real robot) ---------------------------------------------
    # MCC has no force sensor: it infers the hand wrench from motor torque via J^T F = -(tau -
    # qfrc_bias), where qfrc_bias is the standalone MuJoCo model's gravity/Coriolis torque. When
    # the model's arm mass distribution imperfectly matches the real arm (and it ignores joint
    # friction), the leftover holding torque is misread as a static external wrench -- a per-hand
    # offset of several N (mostly +z, the unmodeled arm weight) even with NO contact. The hand
    # payload above removes that arm-weight common mode. This tare can additionally subtract the
    # leftover free-space bias captured while holding the default pose at startup. NOTE it is a
    # single-pose STATIC tare: the residual after the payload is POSE-DEPENDENT (Jacobian-
    # conditioned torque/friction error), so a constant tare only holds at the capture pose and can
    # ADD error at other poses. OFF by default -- only enable for tasks that stay near one fixed
    # pose. For moving tasks (VR teleop, clip tracking) leave it off and rely on the hand payload
    # plus the trained meas-obs DR. Real-robot only.
    mcc_tare: bool = False
    # Quasi-static free-space steps to average for the tare (control runs at ~50 Hz -> ~1 s).
    mcc_tare_min_samples: int = 50
    # Only accumulate the tare while the robot is quasi-static (max |dof_vel| below this, rad/s);
    # skips the moving blend-to-default transient so the tare captures the steady hold.
    mcc_tare_vel_thresh: float = 0.05
    # Skip this many quasi-static steps before the tare starts accumulating, so it captures the
    # settled baseline (incl. joint stiction) and not the deceleration transient at the end of the
    # blend-to-default ramp. Counted over quasi-static steps only (need not be consecutive); the
    # tare is non-blocking, so if it never completes the live estimate is used untared.
    mcc_tare_settle_steps: int = 30

    # The ONNX does its own action processing; disable base-class post-processing.
    action_scale: float = 1.0
    action_clip: float | None = None
    action_beta: float = 1.0

    # Flow-prior base-noise seed for flow_prior_rl (flow + force) exports that expose an
    # ``initial_noise`` input. None => nondeterministic per launch. Ignored by plain
    # force checkpoints (no initial_noise input).
    noise_seed: int | None = None

    obs_dof: DoFConfig = DoFConfig(joint_names=["placeholder"], default_pos=[0.0])
    action_dof: DoFConfig = DoFConfig(joint_names=["placeholder"], default_pos=[0.0])

    @property
    def policy_file(self) -> str:
        if self.onnx_path is None:
            raise ValueError("ProtoMotionsForceTrackPolicyCfg.onnx_path must be set")
        return self.onnx_path


# ---------------------------------------------------------------------------
# Policy
# ---------------------------------------------------------------------------


@policy_registry.register
class ProtoMotionsForceTrackPolicy(Policy):
    """Drive a force-conditioned ProtoMotions mimic tracker from a recorded clip.

    Per step: read current proprioception from the env (sim or real), pull the future
    reference frames from the clip, apply the startup heading offset, feed the commanded
    force dial (+ the MCC measured force on hardware), run the unified ONNX, apply
    accel-clamp + EMA, and command the absolute PD targets (output index 1).
    """

    cfg_policy: PolicyCfg

    _G1_DEFAULT_JOINT_POS = {
        ".*_hip_pitch_joint": -0.312,
        ".*_knee_joint": 0.669,
        ".*_ankle_pitch_joint": -0.363,
        ".*_elbow_joint": 0.6,
        "left_shoulder_roll_joint": 0.2,
        "left_shoulder_pitch_joint": 0.2,
        "right_shoulder_roll_joint": -0.2,
        "right_shoulder_pitch_joint": 0.2,
    }

    # Arm joints per MCC hand site (matches minimalist_compliance_control/config/g1.gin);
    # shared with the characterization script via mcc_force_estimator.
    _ARM_JOINTS_BY_SITE = G1_ARM_JOINTS_BY_SITE

    # env_data attributes that may carry per-joint motor torque estimates (tau_est), tried
    # in order. Wired defensively -- the exact field depends on the robojudo Unitree env.
    _TAU_EST_ATTRS = ("dof_torque", "dof_force", "tau_est", "motor_torque", "torques", "tau")

    def __init__(self, cfg_policy: ProtoMotionsForceTrackPolicyCfg, device: str = "cpu"):
        onnx_path = cfg_policy.policy_file
        yaml_path = onnx_path.replace(".onnx", ".yaml")
        with open(yaml_path) as f:
            self._meta = yaml.safe_load(f)

        robot_meta = self._meta["robot"]
        control_meta = self._meta["control"]
        motion_meta = self._meta["motion"]
        timing_meta = self._meta["timing"]
        runtime = self._meta["_runtime"]

        from .assets import validate_contract
        validate_contract(self._meta, self._resolve_asset_path(cfg_policy.mjcf_path))

        joint_names = robot_meta["joint_names"]
        num_dofs = robot_meta["num_dofs"]

        dof_cfg = DoFConfig(
            joint_names=joint_names,
            default_pos=[0.0] * num_dofs,
            stiffness=control_meta["stiffness"],
            damping=control_meta["damping"],
            torque_limits=control_meta.get("effort_limits"),
        )
        cfg_updated = cfg_policy.model_copy()
        cfg_updated.obs_dof = dof_cfg
        cfg_updated.action_dof = dof_cfg
        super().__init__(cfg_policy=cfg_updated, device="cpu")

        logger.info(f"[ForceTrackPolicy] Loading ONNX: {onnx_path}")
        options = ort.SessionOptions()
        options.intra_op_num_threads = 1
        options.inter_op_num_threads = 1
        self._session = ort.InferenceSession(onnx_path, sess_options=options, providers=["CPUExecutionProvider"])
        self._onnx_in_names = [inp.name for inp in self._session.get_inputs()]
        self._onnx_out_names = [out.name for out in self._session.get_outputs()]
        self._onnx_name_to_key = runtime["onnx_name_to_in_key"]

        # Flow-prior base-noise seed (initial_noise): present in flow_prior_rl exports
        # (flow + force). It is NOT a context observation, so seed it here -- ~N(0, I)
        # fixed per episode (reseeded on reset), mirroring flow_prior_policy. Absent for
        # plain force checkpoints, in which case this is a no-op.
        self._noise_in_name = next(
            (
                i.name
                for i in self._session.get_inputs()
                if i.name == "initial_noise" or self._onnx_name_to_key.get(i.name) == "initial_noise"
            ),
            None,
        )
        if self._noise_in_name is not None:
            _noise_in = next(i for i in self._session.get_inputs() if i.name == self._noise_in_name)
            self._latent_dim = int(_noise_in.shape[-1])
            self._noise_rng = np.random.default_rng(cfg_policy.noise_seed)
            self._initial_noise = self._noise_rng.standard_normal((1, self._latent_dim)).astype(np.float32)
            logger.info(
                f"[ForceTrackPolicy] flow-prior initial_noise input: dim={self._latent_dim}, "
                f"seed={cfg_policy.noise_seed} (fixed per episode)"
            )
        else:
            self._latent_dim = None
            self._initial_noise = None

        # Action-history length (read from the historical input's shape [batch, hist, ndof]).
        self._action_hist_len = 1
        for _inp in self._session.get_inputs():
            if self._onnx_name_to_key.get(_inp.name) == "historical.processed_actions":
                if len(_inp.shape) >= 2 and isinstance(_inp.shape[1], int):
                    self._action_hist_len = int(_inp.shape[1])
                break

        # Richer-obs contract (parity with MimicVRPolicy): the privileged / RMA force teacher
        # consumes T-frame RAW proprio-state histories (historical.dof_pos/dof_vel/anchor_rot/
        # root_local_ang_vel) and a target anchor position (mimic.future_anchor_pos), on top of the
        # deployable channels. We only buffer/feed these when the loaded ONNX declares them, so
        # leaner force checkpoints (g1_wbc_force*) run byte-identically with the same command.
        _in_keys = set(self._onnx_name_to_key.values())
        self._needs_future_anchor_pos = "mimic.future_anchor_pos" in _in_keys
        # Cartesian keypoint goal (C2): declared only by exports carrying
        # local_keypoint_target_poses. Needs the FULL-BODY reference over the horizon plus a
        # current-step baseline, and the full-body x_priv the goal is displaced by -- none of which
        # the reduced-coords goal ever required. Gated so older contracts are untouched.
        self._needs_keypoint_goal = "mimic.ref_state.rigid_body_pos" in _in_keys
        self._proprio_hist_keys = [
            k
            for k in (
                "historical.dof_pos",
                "historical.dof_vel",
                "historical.anchor_rot",
                "historical.root_local_ang_vel",
            )
            if k in _in_keys
        ]
        self._needs_proprio_history = len(self._proprio_hist_keys) > 0
        # Proprio-history depth from the ONNX historical-state input shape (fall back to action-hist).
        self._proprio_hist_len = self._action_hist_len
        for _inp in self._session.get_inputs():
            if self._onnx_name_to_key.get(_inp.name) == "historical.dof_pos":
                if len(_inp.shape) >= 2 and isinstance(_inp.shape[1], int):
                    self._proprio_hist_len = int(_inp.shape[1])
                break
        if self._needs_proprio_history or self._needs_future_anchor_pos:
            logger.info(
                f"[ForceTrackPolicy] rich-obs contract: proprio_history={self._needs_proprio_history} "
                f"(len={self._proprio_hist_len}, keys={self._proprio_hist_keys}), "
                f"future_anchor_pos={self._needs_future_anchor_pos}"
            )

        self._anchor_body_name = robot_meta.get("anchor_body_name")
        self._anchor_idx = robot_meta["anchor_body_index"]
        self._num_bodies = robot_meta["num_bodies"]
        self._num_dofs = num_dofs
        self._joint_names = joint_names
        self._future_step_indices = motion_meta["future_step_indices"]
        self._control_dt = timing_meta["control_dt"]

        self._pd_target_max_accel = control_meta.get("pd_target_max_accel")
        self._action_ema_alpha = control_meta.get("action_ema_alpha", 1.0)

        self._default_dof_pos = self._resolve_default_dof_pos(joint_names)

        # --- force channels -----------------------------------------------------------
        semantic_keys = set(self._onnx_name_to_key.values())
        # Match both the legacy single-frame keys (hand_force.force_cmd/meas) and the
        # newest-first history keys (hand_force.force_cmd_hist / force_meas_hist).
        self._force_cmd_key = next((k for k in semantic_keys if "hand_force" in k and "cmd" in k), None)
        self._force_meas_key = next((k for k in semantic_keys if "hand_force" in k and "meas" in k), None)
        # Object contact-stiffness obs (k_v_obs -> hand_force.k_v); present on flow_prior_rl /
        # RMA force-teacher exports. None when the ONNX has no k_v input.
        self._kv_key = next((k for k in semantic_keys if "hand_force" in k and "k_v" in k), None)
        # x_priv (force-braced) GOAL inputs -- present on publish_full_xpriv_goal teachers
        # (g1_force_xpriv*). The actor tracks a whole-body force-braced reference, so the runner must
        # reproduce the training whole-body IK online (XPrivGoalEstimator) and feed these three
        # deltas; None when the ONNX has no x_priv inputs (leaner force checkpoints run unchanged).
        self._xpriv_dof_key = next((k for k in semantic_keys if "dof_priv_delta" in k), None)
        self._xpriv_pos_key = next((k for k in semantic_keys if "xpriv_anchor_pos_delta" in k), None)
        self._xpriv_rot_key = next((k for k in semantic_keys if "xpriv_anchor_rot_delta" in k), None)
        self._needs_xpriv = self._xpriv_dof_key is not None
        # force_dual task-mode inputs (mode one-hot + effective per-hand force command). Present on
        # FlowBaseLatentDecoderModel (force_dual) exports; None otherwise. The DUAL-WRENCH student
        # adds the effective per-hand MOMENT command alongside the force one; force-only dual
        # exports have no such input and leave it None (the moment dial then reaches the policy
        # only through the x_priv twist, exactly as before).
        self._task_mode_key = next((k for k in semantic_keys if "task_mode" in k and "mode_onehot" in k), None)
        self._task_force_key = next((k for k in semantic_keys if "task_mode" in k and "force_cmd" in k), None)
        self._task_torque_key = next((k for k in semantic_keys if "task_mode" in k and "torque_cmd" in k), None)
        self._needs_task_mode = self._task_mode_key is not None
        if self._force_cmd_key is None and self._force_meas_key is None and not self._needs_xpriv:
            logger.warning(
                "[ForceTrackPolicy] ONNX has no hand_force inputs -- this checkpoint is not "
                "force-conditioned. Re-export a force checkpoint (mlp_bm_l2c2_force). Running as "
                "a plain tracker (the force dial is ignored)."
            )
        elif self._force_cmd_key is None and self._force_meas_key is None:
            # GOAL-ONLY xprivgoal teacher (publish_full_xpriv_goal + _ACTOR_DROP_KEYS dropping BOTH
            # force channels). It has no hand_force_cmd/meas input by design: under
            # publish_full_xpriv_goal the observed goal already IS x_priv = x_ref + K_q^-1 J^T F_cmd,
            # so the command is carried by the goal and a separate force channel is redundant. The
            # dial therefore reaches the policy through dof_priv_delta / xpriv_anchor_* (the
            # XPrivGoalEstimator below), NOT through an ONNX force input -- so the plain-tracker
            # warning above must NOT fire here; it would tell the operator the dial is ignored while
            # the robot is in fact about to push.
            logger.info(
                "[ForceTrackPolicy] GOAL-ONLY force checkpoint: no hand_force ONNX inputs by design; "
                "the dial drives the x_priv goal (dof_priv_delta / xpriv_anchor_*). NOTE: the "
                "HAND_FORCE_DEBUG cmd/meas print is inert on this build (it hangs off the measured-"
                "force input, which does not exist here)."
            )
        # Number of hands the ONNX expects (from the force input's trailing [..., H, 3] shape).
        self._num_hands = self._infer_num_hands()
        self._F_cmd = np.tile(
            np.asarray(cfg_policy.hand_force_xyz, dtype=np.float32), (self._num_hands, 1)
        )  # [H, 3] torso-yaw, N
        # PER-HAND overrides (hand order [left, right]): replace a hand's dial row when set,
        # so antisymmetric squeeze commands (left -y, right +y) are expressible. Guarded on
        # num_hands so a single-hand ONNX ignores the row it doesn't have.
        if cfg_policy.hand_force_xyz_left is not None and self._num_hands >= 1:
            self._F_cmd[0] = np.asarray(cfg_policy.hand_force_xyz_left, dtype=np.float32)
        if cfg_policy.hand_force_xyz_right is not None and self._num_hands >= 2:
            self._F_cmd[1] = np.asarray(cfg_policy.hand_force_xyz_right, dtype=np.float32)
        # Per-hand MOMENT dial [H,3] full reference-torso N.m. Zero => force-only; a WRENCH
        # checkpoint's online x_priv IK twists the hand to exert it (no-op for force-only estimators).
        self._T_cmd = np.tile(np.asarray(cfg_policy.hand_torque_xyz, dtype=np.float32), (self._num_hands, 1))
        if cfg_policy.hand_torque_xyz_left is not None and self._num_hands >= 1:
            self._T_cmd[0] = np.asarray(cfg_policy.hand_torque_xyz_left, dtype=np.float32)
        if cfg_policy.hand_torque_xyz_right is not None and self._num_hands >= 2:
            self._T_cmd[1] = np.asarray(cfg_policy.hand_torque_xyz_right, dtype=np.float32)
        # force_dual mode one-hot [1, 2] = [exert, comp] (MODE_EXERT=0, MODE_COMP=1). EXERT braces
        # the reference via the online x_priv IK; COMP feeds x_ref (no brace).
        self._mode_exert = str(cfg_policy.task_mode).lower().startswith("exert")
        self._mode_onehot = np.array([[1.0, 0.0]] if self._mode_exert else [[0.0, 1.0]], dtype=np.float32)
        # Clip-mode keyboard force gate: force stays 0 until the operator toggles it with H (the
        # deploy analogue of the VR B button). Kept OUT of reset() so an R re-blend doesn't clear it.
        self._clip_force_kbd = bool(cfg_policy.clip_force_keyboard)
        self._kbd_force_active = False
        # Debounce for the H toggle: robojudo's keyboard controller fires on key RELEASE, and Linux
        # key-repeat emits repeated release/press pairs while H is held -- so one physical press can
        # otherwise emit several [FORCE_TOGGLE]s and land on an unpredictable state. Collapse toggles
        # that arrive within this window so every distinct press flips the state exactly once.
        self._force_toggle_debounce_s = 0.3
        self._last_force_toggle_t = 0.0
        # Per-hand object stiffness fed to k_v_obs. RAW N/m -- the ONNX applies its own obs
        # scaling internally (like the force dial), so feed the pre-scale value.
        self._kv_value = np.full((self._num_hands,), float(cfg_policy.hand_force_kv), dtype=np.float32)  # [H]
        # Force obs history: 4-D [batch, T, H, 3] inputs => feed a newest-first T-frame stack;
        # legacy 3-D [batch, H, 3] inputs => feed a single frame. F_cmd (the dial) is constant
        # so its history tiles the dial; F_meas rolls the per-step MCC estimate.
        self._force_input_ndim, self._force_hist_len = self._infer_force_input_shape()
        self._force_is_hist = self._force_input_ndim >= 4
        self._F_cmd_hist = np.tile(self._F_cmd[None], (self._force_hist_len, 1, 1)).astype(np.float32)  # [T,H,3]
        self._F_meas_hist = np.zeros((self._force_hist_len, self._num_hands, 3), dtype=np.float32)
        # MCC returns the object->robot reaction; flip to the robot->object training convention.
        self._force_meas_sign = float(cfg_policy.hand_force_meas_sign)
        # Sign-convention bring-up guard state (see _monitor_force_sign).
        self._sign_warned = False
        self._sign_proj_sum = 0.0
        self._sign_proj_n = 0
        self._sign_contact_thresh = 2.0  # N, treat |F_meas| above this as real contact
        self._sign_check_min_samples = 200
        logger.info(
            f"[ForceTrackPolicy] force dial (torso-yaw N, per hand [left, right]) = {self._F_cmd.tolist()}; "
            f"torque dial (reference-torso N.m) = {self._T_cmd.tolist()}; "
            f"num_hands={self._num_hands}; hist_len={self._force_hist_len}; "
            f"cmd_input={self._force_cmd_key}; meas_input={self._force_meas_key}; "
            f"kv_input={self._kv_key}" + (f" (k_v={cfg_policy.hand_force_kv} N/m)" if self._kv_key is not None else "")
        )

        # --- pose source: recorded clip or live VR stream -------------------------------
        # Both implement the same MotionSource interface (start / get_future_references /
        # just_realigned / current_anchor_rot / advance / post_step), so the rest of the
        # policy is source-agnostic. VR additionally exposes force_active (the B button).
        self._src_is_vr = cfg_policy.pose_source == "vr"
        if self._src_is_vr:
            from .motion_sources import VRStreamPlayer  # noqa: PLC0415

            # The live buffer must hold enough real future frames to cover the ONNX's furthest
            # future step, else post_step pads the far-future lookahead with the last (frozen)
            # frame. This rich-obs force teacher has a long horizon (max step 20), so bump the
            # watermark above it (parity with MimicVRPolicy); costs a little reference delay.
            _max_future = max(self._future_step_indices) if self._future_step_indices else 0
            _low_watermark = max(int(cfg_policy.vr_low_watermark), _max_future + 2)
            if _low_watermark != int(cfg_policy.vr_low_watermark):
                logger.info(
                    f"[ForceTrackPolicy] VR low_watermark {cfg_policy.vr_low_watermark} -> {_low_watermark} "
                    f"to cover future horizon (max step {_max_future}); adds ~{_max_future}-frame ref delay."
                )
            vr_cfg = {
                "req_addr": cfg_policy.vr_req_addr,
                "rep_addr": cfg_policy.vr_rep_addr,
                "ctrl_addr": cfg_policy.vr_ctrl_addr,
                "low_watermark": _low_watermark,
                "chunk_frames": cfg_policy.vr_chunk_frames,
                "inflight_lifetime_steps": cfg_policy.vr_inflight_lifetime_steps,
                "dataset_joint_names": cfg_policy.vr_dataset_joint_names or self._joint_names,
                # VR reference smoothing (parity with MimicVRPolicy): the live retarget stream is
                # jittery and its finite-difference dof_vel spikes, driving the tracker to vibrate.
                # ref_lowpass_alpha EMAs the retargeted joints before differencing; ref_max_dof_vel
                # clamps the reference velocity. Both default off; enable if the robot vibrates.
                "ref_lowpass_alpha": cfg_policy.vr_ref_lowpass_alpha,
                "ref_max_dof_vel": cfg_policy.vr_ref_max_dof_vel,
                # FK reference body positions only when the ONNX needs a target anchor position.
                "provide_body_pos": self._needs_future_anchor_pos or self._needs_xpriv,
                # Operator pause on the PICO Y button (opt-in; --enable-vr-pause).
                "enable_pause_button": bool(cfg_policy.vr_enable_pause_button),
            }
            if cfg_policy.vr_enable_pause_button:
                logger.info(
                    "[ForceTrackPolicy] VR PAUSE enabled: PICO Y (left_key_two) holds the reference on "
                    "the operator's current pose; press Y again to re-anchor and resume live tracking."
                )
            self._src = VRStreamPlayer(
                vr_cfg=vr_cfg,
                control_dt=self._control_dt,
                future_step_indices=self._future_step_indices,
                anchor_body_index=self._anchor_idx,
                onnx_joint_names=self._joint_names,
                mjcf_path=cfg_policy.mjcf_path,
            )
        else:
            if cfg_policy.motion_file is None:
                raise ValueError("pose_source='clip' requires motion_file (the reference clip).")
            from .motion_sources import RecordedMotionSource  # noqa: PLC0415

            self._src = RecordedMotionSource(
                motion_file=cfg_policy.motion_file,
                motion_index=cfg_policy.motion_index,
                control_dt=self._control_dt,
                future_step_indices=self._future_step_indices,
                anchor_body_index=self._anchor_idx,
                loop=cfg_policy.loop,
                loop_start=cfg_policy.loop_start,
                loop_end=cfg_policy.loop_end,
                provide_body_pos=self._needs_future_anchor_pos or self._needs_xpriv,
                hold_last=cfg_policy.loop_hold_last,
            )

        # Optional idle standing reference (VR mode only): looped while no VR is streaming so the
        # tracker sees an in-distribution (non-frozen) reference and stands cleanly instead of
        # flailing on a zero-velocity rest pose. Falls back to the VR source's own rest-hold if unset.
        self._idle = None
        self._active_src = None
        if self._src_is_vr and cfg_policy.idle_motion_file:
            from .motion_sources import RecordedMotionSource  # noqa: PLC0415

            self._idle = RecordedMotionSource(
                motion_file=cfg_policy.idle_motion_file,
                motion_index=0,
                control_dt=self._control_dt,
                future_step_indices=self._future_step_indices,
                anchor_body_index=self._anchor_idx,
                loop=True,
                loop_start=cfg_policy.idle_frame_start,
                loop_end=cfg_policy.idle_frame_end,
                provide_body_pos=self._needs_future_anchor_pos or self._needs_xpriv,
            )
            logger.info(
                "[ForceTrackPolicy] idle standing reference: %s frames [%d, %d] (looped)",
                cfg_policy.idle_motion_file,
                cfg_policy.idle_frame_start,
                cfg_policy.idle_frame_end,
            )

        # --- MCC measured-force estimator (real robot only) -----------------------------
        self._mcc: _MccHandForceEstimator | None = None
        self._tau_warned = False
        # Build MCC when enabled. If the ONNX has a hand_force_meas input it closes the force loop;
        # otherwise (e.g. the flow_dual / xprivgoal actors, which don't consume measured force) MCC
        # is MEASUREMENT-ONLY -- its estimate is logged (HAND_FORCE_DEBUG) for the hardware
        # force-exertion test but not fed to the policy.
        if cfg_policy.enable_mcc:
            self._mcc = self._build_mcc(cfg_policy)

        # MCC free-space tare state (captured once at startup while holding the default pose;
        # see the config fields). Persists across [MOTION_RESET] -- not cleared in reset().
        self._mcc_tare = bool(cfg_policy.mcc_tare)
        self._tare_bias: np.ndarray | None = None
        self._tare_accum = np.zeros((self._num_hands, 3), dtype=np.float64)
        self._tare_count = 0
        self._tare_min_samples = int(cfg_policy.mcc_tare_min_samples)
        self._tare_vel_thresh = float(cfg_policy.mcc_tare_vel_thresh)
        self._tare_settle_steps = int(cfg_policy.mcc_tare_settle_steps)
        self._tare_settle = 0

        # --- x_priv (force-braced) goal estimator (publish_full_xpriv_goal teachers) --------
        # Reproduces the training whole-body IK online to fill the ONNX's dof_priv_delta /
        # xpriv_anchor_{pos,rot}_delta inputs from the live reference + the force dial. Only built
        # when the ONNX declares those inputs; needs torch + protomotions + the force_track IK
        # (robust_wbc) importable in the deploy env (dm_control for kinematic_info extraction).
        self._xpriv = None
        self._xpriv_warned = False
        self._xpriv_ema_alpha = float(cfg_policy.xpriv_ema_alpha)
        self._xpriv_ema: dict | None = None
        # Diagnostic parity switch with MimicVRPolicy (see the use site in get_observation).
        self._xpriv_rot_null = os.environ.get("XPRIV_ROT_NULL", "0").lower() in ("1", "true", "yes")
        if self._xpriv_rot_null:
            logger.warning(
                "[ForceTrackPolicy] XPRIV_ROT_NULL=1: feeding a NULL xpriv_anchor_rot_delta "
                "[0,0,0,0] (mimic-vr parity). This ANNIHILATES the anchor-orientation goal -- "
                "DIAGNOSTIC ONLY, do not deploy with this set."
            )
        if self._needs_xpriv:
            self._xpriv = self._build_xpriv(cfg_policy)

        # --- Dex3 hand grip (VR index triggers) -----------------------------------------
        # Dex3Grip owns the finger command path: a ramped close from the measured finger pose,
        # a temperature-scaled position-error cap (stall/over-temperature protection while the
        # grip is held blocked), and a relax on exit. _hand_pose() drives it once per control
        # step from the VR trigger flags. Only wired when enabled AND the source is VR.
        self._dex3_enabled = bool(cfg_policy.enable_dex3_hands) and self._src_is_vr
        self._dex3: "Dex3Grip | None" = None
        if self._dex3_enabled:
            self._dex3 = Dex3Grip(
                left_open=cfg_policy.dex3_left_q_open,
                right_open=cfg_policy.dex3_right_q_open,
                left_closed=cfg_policy.dex3_left_q_closed,
                right_closed=cfg_policy.dex3_right_q_closed,
                close_s=float(cfg_policy.dex3_close_seconds),
                open_s=float(cfg_policy.dex3_open_seconds),
                kp=float(cfg_policy.dex3_kp),
                kd=float(cfg_policy.dex3_kd),
                cmd_path=str(cfg_policy.dex3_cmd_path),
                use_feedback=bool(cfg_policy.dex3_use_feedback),
                thermal_guard=bool(cfg_policy.dex3_thermal_guard),
                state_timeout_s=float(cfg_policy.dex3_state_timeout_s),
                net_if=cfg_policy.dex3_net_if,
            )
        if bool(cfg_policy.enable_dex3_hands) and not self._src_is_vr:
            logger.warning("[ForceTrackPolicy] enable_dex3_hands ignored: needs pose_source='vr' (no trigger stream).")

        logger.info(
            f"[ForceTrackPolicy] anchor={self._anchor_body_name or 'pelvis'}[{self._anchor_idx}], "
            f"{num_dofs} DOFs, future={self._future_step_indices}, "
            f"source={'VR (force gated on B)' if self._src_is_vr else f'clip:{cfg_policy.motion_file}'}, "
            f"mcc={'on' if self._mcc is not None else 'off'}, "
            f"dex3_grip={'on (VR triggers)' if self._dex3_enabled else 'off'}"
        )
        self.reset()

    def _hand_pose(self) -> "np.ndarray | None":
        """Drive the Dex3 grip one control step from the VR index triggers (LEFT trigger ->
        left hand, RIGHT -> right) and return what ``env.step`` should be given.

        ``[2, 7]`` per-hand targets (left, right; Unitree motor order) on the ``env`` command
        path, and None on the ``direct`` path -- there Dex3Grip has already published the
        command itself, and letting the C++ driver publish too would give the hands two
        interleaved command streams. None also when the grip is disabled (deploy unchanged,
        hands limp)."""
        if self._dex3 is None:
            return None
        return self._dex3.update(
            bool(getattr(self._src, "left_hand_close", False)),
            bool(getattr(self._src, "right_hand_close", False)),
        )

    def _force_gate(self) -> float:
        """Multiplier on the commanded force. VR mode: 1.0 while the operator holds B
        (PICO right_key_two) AND the VR stream is live, else 0.0 -- no force during the idle
        standing hold. Clip mode: always 1.0."""
        if self._src_is_vr:
            streaming = getattr(self._src, "is_streaming", True)
            return 1.0 if (streaming and getattr(self._src, "force_active", False)) else 0.0
        # Clip mode: force always on, unless clip_force_keyboard gates it on the H toggle.
        if self._clip_force_kbd:
            return 1.0 if self._kbd_force_active else 0.0
        return 1.0

    def _infer_num_hands(self) -> int:
        for _inp in self._session.get_inputs():
            key = self._onnx_name_to_key.get(_inp.name, "")
            if "hand_force" in key and ("cmd" in key or "meas" in key):
                # hands is the second-to-last dim for both [batch, H, 3] and [batch, T, H, 3].
                if len(_inp.shape) >= 2 and isinstance(_inp.shape[-2], int):
                    return int(_inp.shape[-2])
        return 2

    def _infer_force_input_shape(self) -> tuple[int, int]:
        """Return (input_ndim, history_len) for the hand_force ONNX inputs.

        history_len is the T dim for 4-D [batch, T, H, 3] force inputs (multi-step obs
        history); 1 for legacy 3-D [batch, H, 3] inputs.
        """
        for _inp in self._session.get_inputs():
            key = self._onnx_name_to_key.get(_inp.name, "")
            if "hand_force" in key and ("cmd" in key or "meas" in key):
                ndim = len(_inp.shape)
                if ndim >= 4 and isinstance(_inp.shape[1], int):
                    return ndim, int(_inp.shape[1])
                return ndim, 1
        return 3, 1

    def _build_mcc(self, cfg_policy: ProtoMotionsForceTrackPolicyCfg) -> "_MccHandForceEstimator | None":
        mcc_root = cfg_policy.mcc_root
        scene = cfg_policy.mcc_scene_xml
        if mcc_root and not os.path.isabs(scene):
            scene = str(Path(mcc_root) / scene)
        sites = list(cfg_policy.mcc_hand_sites)[: self._num_hands]
        arm_by_site = {s: self._ARM_JOINTS_BY_SITE[s] for s in sites if s in self._ARM_JOINTS_BY_SITE}
        if len(arm_by_site) != len(sites):
            logger.warning(
                "[ForceTrackPolicy] no arm-joint map for MCC sites %s; measured force disabled.",
                [s for s in sites if s not in self._ARM_JOINTS_BY_SITE],
            )
            return None
        try:
            est = _MccHandForceEstimator(
                mcc_root=mcc_root or "",
                scene_xml=scene,
                onnx_joint_names=self._joint_names,
                hand_site_names=sites,
                arm_joint_names_by_site=arm_by_site,
                hand_payload_mass=float(cfg_policy.mcc_hand_payload_mass),
                hand_payload_com=tuple(cfg_policy.mcc_hand_payload_com),
            )
            logger.info(f"[ForceTrackPolicy] MCC measured-force estimator ready (scene={scene}, sites={sites}).")
            return est
        except Exception as e:
            raise RuntimeError("MCC feedback was requested but could not be initialized") from e

    def _resolve_asset_path(self, path: str) -> str:
        """Resolve an MJCF asset path: absolute as-is, else under $PM_ASSET_ROOT, else the local
        ProtoMotions assets dir ($PROTOMOTIONS_ROOT/protomotions/data/assets)."""
        if os.path.isabs(path):
            return path
        for root in (os.environ.get("PM_ASSET_ROOT"), str(ROOT / "assets/robots/g1")):
            if root and os.path.isfile(os.path.join(root, path)):
                return os.path.join(root, path)
        return path

    def _build_xpriv(self, cfg_policy: ProtoMotionsForceTrackPolicyCfg):
        """Construct the required online brace estimator with this checkpoint's resolved settings."""
        try:
            from .xpriv_goal_estimator import XPrivGoalEstimator, xpriv_config_from_resolved  # noqa: PLC0415

            mjcf = self._resolve_asset_path(cfg_policy.mjcf_path)
            control_meta = self._meta["control"]
            n = self._num_dofs
            # Read the brace/IK constants from THIS checkpoint's resolved config (sibling of the
            # compiled_models dir), so each xprivgoal variant deploys with its own values (e.g.
            # com_shift_max differs kp40 vs stockgains). Falls back to defaults if absent.
            resolved = (Path(cfg_policy.resolved_config).expanduser().resolve() if cfg_policy.resolved_config
                        else Path(cfg_policy.onnx_path).resolve().parent.parent / "resolved_configs_inference.yaml")
            xcfg = xpriv_config_from_resolved(str(resolved))
            if xcfg is None:
                raise ValueError(f"Missing checkpoint brace configuration: {resolved}. Supply --resolved-config.")
            est = XPrivGoalEstimator(
                mjcf_path=mjcf,
                onnx_joint_names=self._joint_names,
                stiffness=control_meta["stiffness"],
                damping=control_meta["damping"],
                effort_limits=control_meta.get("effort_limits") or [1e3] * n,
                cfg=xcfg,
            )
            logger.info(
                "[ForceTrackPolicy] x_priv goal estimator ready (mjcf=%s, config=%s).",
                mjcf,
                "resolved" if xcfg is not None else "defaults",
            )
            return est
        except Exception as e:
            raise RuntimeError("Cannot initialize the checkpoint's required BRACE goal estimator") from e

    def _resolve_default_dof_pos(self, joint_names: list[str]) -> np.ndarray:
        default_pos = np.zeros(len(joint_names), dtype=np.float32)
        for pattern, value in self._G1_DEFAULT_JOINT_POS.items():
            for i, name in enumerate(joint_names):
                if re.fullmatch(pattern, name):
                    default_pos[i] = value
        return default_pos

    def _get_anchor_quat(self, env_data) -> np.ndarray:
        """Read the anchor (torso) xyzw quaternion; fall back to pelvis IMU."""
        name = self._anchor_body_name
        if name is not None and name not in (None, "pelvis"):
            fk = getattr(env_data, "fk_info", None)
            if fk is not None and name in fk:
                return np.asarray(fk[name]["quat"], dtype=np.float32)
            if name == "torso_link" and getattr(env_data, "torso_quat", None) is not None:
                return np.asarray(env_data.torso_quat, dtype=np.float32)
        return np.asarray(env_data.base_quat, dtype=np.float32)

    def _read_tau_est(self, env_data) -> np.ndarray | None:
        """Best-effort per-joint motor torque (tau_est) from the env, in ONNX joint order."""
        for attr in self._TAU_EST_ATTRS:
            val = getattr(env_data, attr, None)
            if val is None:
                continue
            arr = np.asarray(val, dtype=np.float32).reshape(-1)
            if arr.shape[0] == self._num_dofs:
                return arr
        if not self._tau_warned:
            logger.warning(
                "[ForceTrackPolicy] no per-joint tau_est on env_data (tried %s); measured force "
                "stays 0. Wire the Unitree tau_est field to enable the force loop.",
                self._TAU_EST_ATTRS,
            )
            self._tau_warned = True
        return None

    # -- lifecycle ----------------------------------------------------------

    def reset(self):
        self._prev_pd = None
        self._prev_prev_pd = None
        self._ema_prev = None
        # Count of steps spent handling a VR E-stop, so we exit only after the pipeline has
        # actually damped the robot (see get_observation). Not cleared once E-stop latches.
        self._estop_steps = 0
        self._stashed_pd_targets = self._default_dof_pos.copy()
        # Newest-first buffer of the last `_action_hist_len` processed actions
        # (ProtoMotions state_history_buffer convention: index 0 = most recent).
        self._action_hist = np.zeros((self._action_hist_len, self._num_dofs), dtype=np.float32)
        self._last_processed_action = np.zeros(self._num_dofs, dtype=np.float32)
        # Proprio-history buffers (rich-obs contract only): newest-first, `_proprio_hist_len` deep,
        # lazily seeded from the first real state in get_observation (shapes depend on the robot).
        self._proprio_hist = None
        self._heading_offset = None
        self._started = False
        # Zero the measured-force history (newest-first); refilled live from MCC each step.
        if hasattr(self, "_F_meas_hist"):
            self._F_meas_hist[:] = 0.0
        # Reseed the flow-prior base noise, held fixed across the new episode. Guarded:
        # reset() may run during base-class __init__, before the noise input is detected.
        if getattr(self, "_noise_in_name", None) is not None:
            self._initial_noise = self._noise_rng.standard_normal((1, self._latent_dim)).astype(np.float32)
        # Reset the x_priv estimator's stateful buffers (virtual-reference lead, balance EMA, IK
        # warm-start). Guarded: reset() may run during base-class __init__ before it is built.
        if getattr(self, "_xpriv", None) is not None:
            self._xpriv.reset()
        self._xpriv_ema = None

    def post_step_callback(self, commands: list[str] | None = None):
        for cmd in commands or []:
            if cmd in ("[MOTION_RESET]", "[MOTION_FADE_IN]"):
                self.reset()
            elif cmd == "[FORCE_TOGGLE]":
                # Keyboard H: toggle force exertion (clip mode). Off during blend-in / tracking so the
                # x_priv IK stays idle (no frame drops); on to exert (the IK builds the braced ref).
                # Debounced so each physical H press flips the state exactly once (see __init__).
                now = time.time()
                if now - self._last_force_toggle_t < self._force_toggle_debounce_s:
                    continue
                self._last_force_toggle_t = now
                self._kbd_force_active = not self._kbd_force_active
                logger.warning(
                    "[ForceTrackPolicy] force EXERTION %s (keyboard H) -- press H again to %s",
                    "ON" if self._kbd_force_active else "OFF",
                    "stop" if self._kbd_force_active else "exert",
                )
        self._src.post_step()

    # -- inference ----------------------------------------------------------

    def _robot_state(self, env_data) -> dict:
        dof_pos = np.asarray(env_data.dof_pos, dtype=np.float32)
        dof_vel = np.asarray(env_data.dof_vel, dtype=np.float32)
        anchor_rot = self._get_anchor_quat(env_data)
        root_local_ang_vel = np.asarray(env_data.base_ang_vel, dtype=np.float32)
        body_rot = np.zeros((self._num_bodies, 4), dtype=np.float32)
        body_rot[:, 3] = 1.0  # identity elsewhere
        body_rot[self._anchor_idx] = anchor_rot
        body_rot[0] = np.asarray(env_data.base_quat, dtype=np.float32)
        return {
            "dof_pos": dof_pos,
            "dof_vel": dof_vel,
            "body_rot": body_rot,
            "root_local_ang_vel": root_local_ang_vel,
            "root_pos": np.asarray(getattr(env_data, "base_pos", np.zeros(3)), dtype=np.float32),
            "anchor_rot": anchor_rot,
            "base_quat": np.asarray(env_data.base_quat, dtype=np.float32),
        }

    def _measured_force(self, env_data, state: dict, gate: float = 1.0) -> np.ndarray:
        """Per-hand measured force [H, 3] (torso-yaw, N), in the training convention (force the
        robot exerts on the object). 0 unless MCC is on with tau_est.

        MCC returns the object->robot reaction; ``hand_force_meas_sign`` (default -1) flips it to
        the robot->object convention the policy was trained on. See the config field.
        """
        if self._mcc is None:
            return np.zeros((self._num_hands, 3), dtype=np.float32)
        tau = self._read_tau_est(env_data)
        if tau is None:
            return np.zeros((self._num_hands, 3), dtype=np.float32)
        try:
            meas = self._mcc.estimate(state["dof_pos"], state["base_quat"], tau, state["anchor_rot"])
        except Exception as e:
            if not self._tau_warned:
                logger.warning("[ForceTrackPolicy] MCC estimate failed (%s); measured force 0 this step.", e)
                self._tau_warned = True
            return np.zeros((self._num_hands, 3), dtype=np.float32)
        meas = self._force_meas_sign * np.asarray(meas, dtype=np.float32)
        # Free-space tare: subtract the estimator's static bias (imperfect gravity/mass model +
        # joint friction) so hand_force_meas reads ~0 without contact, matching training. Captured
        # once over the first quasi-static free-space steps (holding the default pose), then frozen.
        # Opportunistic free-space tare (NON-BLOCKING): capture the small residual bias (joint
        # stiction; the arm-weight bias is already handled by the hand payload) while the arm is
        # quasi-static, then subtract it. We ALWAYS return the live estimate below -- the tare
        # never masks the measurement, so real contact force is reported the instant it occurs,
        # even if the tare has not captured yet (critical: a blocking tare that never completes on
        # noisy hardware would pin F_meas at 0 through contact).
        if self._mcc_tare and self._tare_bias is None:
            if float(np.max(np.abs(state["dof_vel"]))) < self._tare_vel_thresh:
                self._tare_settle += 1
                # Skip the first `_tare_settle_steps` quasi-static samples (the blend-to-default
                # deceleration transient), then average the next `_tare_min_samples`. Static steps
                # need NOT be consecutive -- tolerant of intermittent dof_vel noise on hardware.
                if self._tare_settle > self._tare_settle_steps:
                    self._tare_accum += meas
                    self._tare_count += 1
                    if self._tare_count >= self._tare_min_samples:
                        self._tare_bias = (self._tare_accum / self._tare_count).astype(np.float32)
                        logger.warning(
                            "[ForceTrackPolicy] MCC free-space tare captured over %d settled steps: "
                            "per-hand residual bias (torso-yaw N) = %s. Subtracting from hand_force_meas.",
                            self._tare_count,
                            self._tare_bias.round(2).tolist(),
                        )
        if self._tare_bias is not None:
            meas = meas - self._tare_bias
        # Sign guard: score only against the GATED command (i.e. while force is actually being
        # applied), else free-space bias would be misread as opposing "contact".
        self._monitor_force_sign(meas, self._F_cmd * float(gate))
        return meas

    def _monitor_force_sign(self, meas: np.ndarray, cmd: np.ndarray | None = None) -> None:
        """Bring-up guard: while a nonzero force is commanded and contact is being sensed, the
        measured force should point ALONG the commanded push axis (robot->object convention). If
        it consistently opposes the command over a window, hand_force_meas_sign is likely wrong.
        Warns once; does not alter behavior. ``cmd`` is the GATED command (0 when force is not
        applied), so free-space bias is not scored as contact; defaults to the ungated dial."""
        if self._sign_warned:
            return
        cmd = self._F_cmd if cmd is None else cmd  # [H, 3] torso-yaw dial (gated by the caller)
        cmd_norm = np.linalg.norm(cmd, axis=-1)  # [H]
        meas_norm = np.linalg.norm(meas, axis=-1)  # [H]
        # only score hands that both command a force and sense contact
        active = (cmd_norm > 1e-3) & (meas_norm > self._sign_contact_thresh)
        if not np.any(active):
            return
        proj = np.sum(meas[active] * cmd[active], axis=-1) / cmd_norm[active]  # N, signed along cmd
        self._sign_proj_sum += float(np.sum(proj))
        self._sign_proj_n += int(active.sum())
        if self._sign_proj_n >= self._sign_check_min_samples:
            mean_proj = self._sign_proj_sum / max(self._sign_proj_n, 1)
            if mean_proj < 0.0:
                logger.warning(
                    "[ForceTrackPolicy] measured force OPPOSES the commanded push over %d contact "
                    "samples (mean projection %.2f N). hand_force_meas_sign=%+g is likely inverted "
                    "-- flip it. (MCC returns the object->robot reaction; training expects "
                    "robot->object.)",
                    self._sign_proj_n,
                    mean_proj,
                    self._force_meas_sign,
                )
            self._sign_warned = True

    def _smooth_xpriv(self, dof_delta, pos_delta, rot_delta):
        """EMA the x_priv goal deltas to suppress per-step IK jitter. dof/pos are averaged
        linearly; the anchor-rot quaternion is nlerp'd (sign-aligned) then renormalized."""
        a = self._xpriv_ema_alpha
        if self._xpriv_ema is None:
            self._xpriv_ema = {"dof": dof_delta.copy(), "pos": pos_delta.copy(), "rot": rot_delta.copy()}
            return dof_delta, pos_delta, rot_delta
        e = self._xpriv_ema
        e["dof"] = (a * dof_delta + (1.0 - a) * e["dof"]).astype(np.float32)
        e["pos"] = (a * pos_delta + (1.0 - a) * e["pos"]).astype(np.float32)
        prev_rot = e["rot"]
        if float(np.dot(rot_delta, prev_rot)) < 0.0:  # shortest-path nlerp
            rot_delta = -rot_delta
        r = a * rot_delta + (1.0 - a) * prev_rot
        r = (r / max(float(np.linalg.norm(r)), 1e-8)).astype(np.float32)
        e["rot"] = r
        return e["dof"], e["pos"], r

    def get_observation(self, env_data, ctrl_data):
        # -- Emergency stop (PICO A+B+X+Y) --------------------------------------------------
        # The VR source latches ``estop`` the moment the operator presses all four face buttons.
        # While latched, inject a pipeline ``[SHUTDOWN]`` EVERY step: RlPipeline.post_step_callback
        # turns it into ``env.shutdown()`` -> damping mode + ``enabled=False`` (every later
        # ``env.step()`` a no-op, so the robot stays limp -- a latched soft E-stop, same path as
        # the Esc key). Keep injecting for a few steps so the shutdown is definitely handled (robot
        # damped) BEFORE exiting the process. Skip all normal work meanwhile. Mirrors MimicVRPolicy.
        if self._src_is_vr and getattr(self._src, "estop", False):
            try:
                cmds = list(ctrl_data.get("COMMANDS", []))
            except Exception:
                cmds = []
            if "[SHUTDOWN]" not in cmds:
                cmds.append("[SHUTDOWN]")
            try:
                ctrl_data["COMMANDS"] = cmds
            except Exception:
                logger.error("[ForceTrackPolicy] E-STOP: could not inject [SHUTDOWN] into ctrl_data!")
            if self._dex3 is not None:
                self._dex3.relax()  # let go of whatever is in the hands as the body goes limp
            self._estop_steps += 1
            if self._estop_steps >= 3:
                raise SystemExit("[ForceTrackPolicy] E-STOP (PICO A+B+X+Y): robot damped, exiting.")
            # Hold the last commanded target for the 1-2 steps before shutdown is applied.
            return np.zeros(1, dtype=np.float32), {"CALLBACK": []}

        state = self._robot_state(env_data)

        # Seed the source's held "rest" pose from the robot's current state the first time
        # we run; the recorded source aligns its heading once at start.
        if not self._started:
            self._src.start(state)
            if self._idle is not None:
                self._idle.start(state)
            self._started = True

        # Active reference: live VR while streaming, else the idle standing loop (an in-distribution
        # hold a tracker can balance on) if configured, else the VR source's own frozen rest.
        src = self._idle if (self._idle is not None and not getattr(self._src, "is_streaming", True)) else self._src

        future_refs = src.get_future_references()
        reference_now = dict(src.current_reference())

        # Recompute the yaw heading offset on a switch between idle/VR or on any source realignment.
        if src is not self._active_src or src.just_realigned:
            src_anchor = src.current_anchor_rot()
            if src_anchor is not None:
                self._heading_offset = compute_yaw_offset_np(state["anchor_rot"], src_anchor)
            self._active_src = src
        # Align the WHOLE reference -- rotations AND positions -- into the robot's heading frame.
        # Every consumer has to see ONE frame: local_keypoint_target_poses expresses
        # mimic.future_pos/future_rot in the mimic.future_anchor_rot frame, so rotating only
        # body_rot leaves the hand-goal cloud yawed by the offset relative to its own anchor --
        # a rigid twist about the torso axis that swings one hand in toward the body and the
        # other out, and it lands the instant the offset is first latched (VR stream start).
        if self._heading_offset is not None:
            future_refs = dict(future_refs)
            reference_now["body_rot"] = apply_heading_offset_np(self._heading_offset, reference_now["body_rot"])
            if "body_pos" in reference_now:
                reference_now["body_pos"] = _rotate_yaw_np(self._heading_offset, reference_now["body_pos"])
            future_refs["body_rot"] = apply_heading_offset_np(self._heading_offset, future_refs["body_rot"])
            if "body_pos" in future_refs:
                future_refs["body_pos"] = _rotate_yaw_np(self._heading_offset, future_refs["body_pos"])

        # Heading-aligned reference body poses for the x_priv IK. It rides the reference anchor's
        # heading to put the force dial in the world and publishes x_priv_bodies/x_priv_rot straight
        # into the keypoint goal, so it takes the same aligned frame the obs reference is in.
        # Future poses feed the horizon; reference_now feeds the current-step brace.
        _xpriv_body_rot = future_refs["body_rot"]
        _xpriv_body_pos = future_refs.get("body_pos")

        future_anchor_rot = future_refs["body_rot"][:, self._anchor_idx, :]  # [nstep, 4]
        key_to_array = {
            "current.dof_pos": state["dof_pos"][None],
            "current.dof_vel": state["dof_vel"][None],
            "current.anchor_rot": state["anchor_rot"][None],
            "current.root_local_ang_vel": state["root_local_ang_vel"][None],
            "historical.processed_actions": self._action_hist[None],  # [1, hist_len, ndof]
            "mimic.future_anchor_rot": future_anchor_rot[None],
            "mimic.future_dof_pos": future_refs["dof_pos"][None],
            "mimic.future_dof_vel": future_refs["dof_vel"][None],
        }

        # -- rich-obs contract (privileged / RMA force teacher): proprio history + anchor pos ----
        if self._needs_proprio_history:
            _fields = (
                ("dof_pos", state["dof_pos"]),
                ("dof_vel", state["dof_vel"]),
                ("anchor_rot", state["anchor_rot"]),
                ("root_local_ang_vel", state["root_local_ang_vel"]),
            )
            if self._proprio_hist is None:
                # Seed by tiling the current state (newest-first, _proprio_hist_len deep).
                self._proprio_hist = {k: np.tile(v, (self._proprio_hist_len, 1)).astype(np.float32) for k, v in _fields}
            key_to_array["historical.dof_pos"] = self._proprio_hist["dof_pos"][None]
            key_to_array["historical.dof_vel"] = self._proprio_hist["dof_vel"][None]
            key_to_array["historical.anchor_rot"] = self._proprio_hist["anchor_rot"][None]
            key_to_array["historical.root_local_ang_vel"] = self._proprio_hist["root_local_ang_vel"][None]
        if self._needs_future_anchor_pos and "body_pos" in future_refs:
            # Target anchor (torso) world position per future frame. Only height (z) enters the obs
            # (heading-invariant), so no yaw offset here -- unlike body_rot. Height is real (FK from
            # the retargeted, ground-referenced root_pos), which keeps this deployable from VR.
            key_to_array["mimic.future_anchor_pos"] = future_refs["body_pos"][:, self._anchor_idx, :][None]

        # Force channels: commanded dial (always) + measured (MCC on hardware, else 0). With
        # obs history the ONNX expects [1, T, H, 3] (newest-first): F_cmd tiles the constant
        # dial, F_meas rolls the per-step MCC estimate. Legacy checkpoints feed [1, H, 3].
        # Commanded force, gated by the pose source (VR: only while B held; clip: always).
        gate = self._force_gate()
        F_cmd_now = (self._F_cmd * gate).astype(np.float32)  # [H, 3]
        T_cmd_now = (self._T_cmd * gate).astype(np.float32)  # [H, 3] gated moment dial (WRENCH)
        # force_dual task-mode inputs: the mode one-hot (fixed per run) and the effective per-hand
        # force command (the gated dial; the ONNX applies its own 0.02 obs scale). EXERT vs COMP is
        # set via --task-mode; the x_priv brace below is gated on EXERT.
        if self._needs_task_mode:
            if self._task_mode_key is not None:
                key_to_array[self._task_mode_key] = self._mode_onehot  # [1, 2]
        # x_priv (force-braced) GOAL: run the training whole-body IK online from the current
        # reference + the gated force dial. Zero goal when the estimator is absent or force is off
        # (gate=0 -> the estimator short-circuits to x_priv == x_ref).
        if self._needs_xpriv:
            dof_delta = np.zeros(self._num_dofs, dtype=np.float32)
            pos_delta = np.zeros(3, dtype=np.float32)
            rot_delta = np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float32)
            # Brace only in EXERT mode: COMP feeds x_ref (zero deltas). For exports without a
            # task_mode input, _mode_exert defaults True, so plain xprivgoal checkpoints are unchanged.
            if self._xpriv is not None and _xpriv_body_pos is not None and self._mode_exert:
                try:
                    contact = np.full(self._num_hands, float(gate), dtype=np.float32)
                    dof_delta, pos_delta, rot_delta = self._xpriv.estimate(
                        reference_now["body_pos"], reference_now["body_rot"], F_cmd_now, contact, self._control_dt, T_cmd_now
                    )
                except Exception as e:
                    raise RuntimeError("BRACE goal estimation failed during deployment") from e
            if self._xpriv_ema_alpha < 1.0:
                dof_delta, pos_delta, rot_delta = self._smooth_xpriv(dof_delta, pos_delta, rot_delta)
            if self._xpriv_rot_null:
                # DIAGNOSTIC (XPRIV_ROT_NULL=1): feed the NULL quaternion [0,0,0,0] instead of the
                # identity, reproducing MimicVRPolicy's blanket zero-fill of the hand_force inputs.
                # This is NOT a no-op: the obs builder right-multiplies the reference anchor rot by
                # this delta (quat_mul is bilinear), so a null quat ANNIHILATES the whole torso-
                # orientation goal block -- it collapses to a constant instead of carrying the live
                # reference. A/B this against the default identity to test whether that live channel
                # is the jitter source. Never leave it on for a real deploy.
                rot_delta = np.zeros(4, dtype=np.float32)
            if self._xpriv_dof_key is not None:
                key_to_array[self._xpriv_dof_key] = dof_delta[None]
            if self._xpriv_pos_key is not None:
                key_to_array[self._xpriv_pos_key] = pos_delta[None]
            if self._xpriv_rot_key is not None:
                key_to_array[self._xpriv_rot_key] = rot_delta[None]

            # Lightweight force log (fires even without MCC / a meas input, unlike the MCC block
            # below): watch the commanded force + gate + mode + brace turn on when B / H is pressed.
            _dbg = os.environ.get("HAND_FORCE_DEBUG")
            if _dbg and self._mcc is None and self._force_meas_key is None:
                _every = int(_dbg) if _dbg.isdigit() and int(_dbg) > 0 else 1
                self._dbg_i = getattr(self, "_dbg_i", 0) + 1
                if self._dbg_i % _every == 0:
                    # FORCE DIAGNOSTIC. The gauge reads F = K_series * (achieved deflection), while
                    # the goal only ever commands a lead |e| = F_cmd / K_v. These three numbers
                    # separate the two ways that can come up short:
                    #   K_v, |lead|  -- the analytic endpoint stiffness and the commanded Cartesian
                    #                   lead. K_v * |lead| is the force the model PREDICTS; if the
                    #                   gauge reads materially less while follow ~= 1, the real
                    #                   series stiffness (arm + object + fixture) is below K_v.
                    #   follow       -- the fraction of the commanded JOINT lead the arm actually
                    #                   took up: proj of (measured dof - reference dof) onto
                    #                   dof_delta, over |dof_delta|^2. ~1 means the arm reached the
                    #                   braced goal (so a shortfall is stiffness, not reach); well
                    #                   under 1 means it did not (servo saturation or policy
                    #                   under-reach), and no stiffness retune will recover it.
                    # The reference is future_refs["dof_pos"][0], i.e. one control step ahead -- fine
                    # for a ratio, and the bias is tiny next to the effect being measured.
                    _dd = np.asarray(dof_delta, dtype=np.float64)
                    _dn = float(_dd @ _dd)
                    _follow = float("nan")
                    _follow_arm = None
                    if _dn > 1e-12:
                        _ref_dof = np.asarray(future_refs["dof_pos"][0], dtype=np.float64)
                        _achieved = np.asarray(state["dof_pos"], dtype=np.float64) - _ref_dof
                        _follow = float((_achieved @ _dd) / _dn)
                        # PER-ARM split. The whole-body scalar above cannot say WHICH hand fell
                        # short: one arm at 2x with a passive partner reads the same ~0.5 as both
                        # arms at half. A single load cell between the hands cannot separate them
                        # either (it only reads the compression), so this is the only place the
                        # asymmetry is observable. Same projection, restricted to each hand's arm
                        # DOFs -- which the estimator exposes in the same kinematic order these
                        # vectors use. NaN for a hand whose commanded lead is ~0 (inactive).
                        _idx = getattr(self._xpriv, "arm_dof_idx", None)
                        if _idx is not None:
                            _follow_arm = []
                            for _ii in _idx:
                                _d = _dd[_ii]
                                _n = float(_d @ _d)
                                _follow_arm.append(float((_achieved[_ii] @ _d) / _n) if _n > 1e-12 else float("nan"))
                    _kv = getattr(self._xpriv, "last_kv", None)
                    _lead = getattr(self._xpriv, "last_lead", None)
                    _kvs = np.round(_kv, 1).tolist() if _kv is not None else "n/a"
                    _leads = np.round(_lead, 4).tolist() if _lead is not None else "n/a"
                    _pred = np.round(_kv * _lead, 2).tolist() if (_kv is not None and _lead is not None) else "n/a"
                    print(
                        f"[ForceTrackPolicy] cmd(N)={F_cmd_now.round(2).tolist()} gate={gate:.0f} "
                        f"mode={'exert' if self._mode_exert else 'comp'} "
                        f"|dof_priv_delta|={float(np.linalg.norm(dof_delta)):.3f} "
                        f"K_v(N/m)={_kvs} lead(m)={_leads} F_pred(N)={_pred} follow={_follow:.2f} "
                        f"follow_arm[L,R]={[round(f, 2) for f in _follow_arm] if _follow_arm else 'n/a'}",
                        flush=True,
                    )
        if self._needs_task_mode:
            force_eff, torque_eff = F_cmd_now, T_cmd_now
            if self._needs_xpriv and self._xpriv is not None and self._mode_exert:
                force_eff = self._xpriv.last_force_cmd_eff
                torque_eff = self._xpriv.last_torque_cmd_eff
            force_obs, torque_obs = student_wrench_commands(force_eff, torque_eff, state["anchor_rot"], self._mode_exert)
            if self._task_force_key is not None:
                key_to_array[self._task_force_key] = force_obs[None]
            if self._task_torque_key is not None:
                key_to_array[self._task_torque_key] = torque_obs[None]

        # -- Cartesian keypoint goal (C2): full-body reference + full-body x_priv ---------------
        # The keypoint obs computes local(x_priv) - local(x_ref_now), so x_priv's neutral value is
        # the REFERENCE POSE, not zeros: feeding zeros would inject a whole-body-sized bogus
        # displacement into every horizon step of the goal. Before the first solve (or with the
        # brace inactive in COMP mode / force off) the estimator has no x_priv yet, so both sides
        # get the same reference array and the delta is identically zero by construction -- which is
        # exactly the right "no brace" value.
        if self._needs_keypoint_goal and _xpriv_body_pos is not None:
            key_to_array["mimic.future_pos"] = _xpriv_body_pos[None]
            key_to_array["mimic.future_rot"] = _xpriv_body_rot[None]
            _ref_pos_now = reference_now["body_pos"]
            _ref_rot_now = reference_now["body_rot"]
            key_to_array["mimic.ref_state.rigid_body_pos"] = _ref_pos_now[None]
            key_to_array["mimic.ref_state.rigid_body_rot"] = _ref_rot_now[None]
            _xp_b = getattr(self._xpriv, "last_x_priv_bodies", None) if self._xpriv is not None else None
            _xp_r = getattr(self._xpriv, "last_x_priv_rot", None) if self._xpriv is not None else None
            key_to_array["hand_force.x_priv_bodies"] = (_xp_b if _xp_b is not None else _ref_pos_now)[None]
            key_to_array["hand_force.x_priv_rot"] = (_xp_r if _xp_r is not None else _ref_rot_now)[None]

        if self._force_cmd_key is not None:
            if self._force_is_hist:
                self._F_cmd_hist = np.roll(self._F_cmd_hist, 1, axis=0)
                self._F_cmd_hist[0] = F_cmd_now
                key_to_array[self._force_cmd_key] = self._F_cmd_hist[None]  # [1, T, H, 3]
            else:
                key_to_array[self._force_cmd_key] = F_cmd_now[None]  # [1, H, 3]
        # Measured force: the MCC estimate. Fed to the policy when the ONNX has a hand_force_meas
        # input; otherwise computed measurement-only (logged for the force-exertion test).
        if self._force_meas_key is not None or self._mcc is not None:
            meas = self._measured_force(env_data, state, gate)  # [H, 3]
            # Diagnostics: gated command vs the MCC-estimated EXERTED force this step. Enable with
            # HAND_FORCE_DEBUG=1 (or =N for every N steps). gate=0 => no force commanded;
            # mcc=off->0 => estimator didn't load (measurement stays 0).
            _dbg = os.environ.get("HAND_FORCE_DEBUG")
            if _dbg:
                _every = int(_dbg) if _dbg.isdigit() and int(_dbg) > 0 else 1
                self._dbg_i = getattr(self, "_dbg_i", 0) + 1
                if self._dbg_i % _every == 0:
                    print(
                        f"[ForceTrackPolicy] cmd(N)={F_cmd_now.round(2).tolist()} "
                        f"mcc_meas(N)={np.asarray(meas).round(2).tolist()} "
                        f"gate={gate:.0f} mode={'exert' if self._mode_exert else 'comp'} "
                        f"mcc={'on' if self._mcc is not None else 'off->0'}",
                        flush=True,
                    )
            if self._force_meas_key is not None:
                if self._force_is_hist:
                    self._F_meas_hist = np.roll(self._F_meas_hist, 1, axis=0)
                    self._F_meas_hist[0] = meas
                    key_to_array[self._force_meas_key] = self._F_meas_hist[None]  # [1, T, H, 3]
                else:
                    key_to_array[self._force_meas_key] = meas[None]  # [1, H, 3]

        if self._kv_key is not None:
            key_to_array[self._kv_key] = self._kv_value[None]  # [1, H] raw N/m; the ONNX scales it

        onnx_inputs = {
            name: key_to_array[self._onnx_name_to_key[name]].astype(np.float32)
            for name in self._onnx_in_names
            if self._onnx_name_to_key.get(name) in key_to_array
        }
        # Flow-prior seed: not a context observation, so feed the per-episode noise directly.
        if self._noise_in_name is not None:
            onnx_inputs[self._noise_in_name] = self._initial_noise

        for name, value in onnx_inputs.items():
            if not np.isfinite(value).all():
                raise ValueError(f"Non-finite deployment input: {name}")
        ort_out = self._session.run(self._onnx_out_names, onnx_inputs)
        pd_targets = ort_out[self._onnx_out_names.index("joint_pos_targets")].reshape(-1).copy()
        if pd_targets.shape != (self._num_dofs,) or not np.isfinite(pd_targets).all():
            raise ValueError("Invalid ONNX joint position targets")

        # PD-target acceleration clamp (jerk limit).
        if self._pd_target_max_accel is not None and self._prev_pd is not None and self._prev_prev_pd is not None:
            delta = pd_targets - self._prev_pd
            prev_delta = self._prev_pd - self._prev_prev_pd
            accel = np.clip(delta - prev_delta, -self._pd_target_max_accel, self._pd_target_max_accel)
            pd_targets = self._prev_pd + prev_delta + accel
        self._prev_prev_pd = self._prev_pd
        self._prev_pd = pd_targets.copy()

        # EMA action filter.
        alpha = self._action_ema_alpha
        if alpha < 1.0:
            if self._ema_prev is None:
                self._ema_prev = pd_targets.copy()
            pd_targets = alpha * pd_targets + (1.0 - alpha) * self._ema_prev
            self._ema_prev = pd_targets.copy()

        self._stashed_pd_targets = pd_targets
        self._advance_histories(state, pd_targets)

        # Advance the ACTIVE reference cursor by one control step (idle or VR).
        src.advance()
        # Dex3 hand grip: pass the per-hand target to env.step via extras["hand_pose"] (None
        # when disabled -> no hand command). Read from the VR triggers this step.
        extras = {"CALLBACK": []}
        hand_pose = self._hand_pose()
        if hand_pose is not None:
            extras["hand_pose"] = hand_pose
        return np.zeros(1, dtype=np.float32), extras

    def _advance_histories(self, state, pd_targets):
        # ProtoMotions HistoricalView excludes buffer index 0 (current state and
        # the action that reached it). At inference t, history starts at state
        # t-1 and its preceding processed action, not the just-observed state.
        self._action_hist = np.roll(self._action_hist, 1, axis=0)
        self._action_hist[0] = self._last_processed_action
        self._last_processed_action = pd_targets.copy()
        if self._proprio_hist is not None:
            for key in self._proprio_hist:
                self._proprio_hist[key] = np.roll(self._proprio_hist[key], 1, axis=0)
                self._proprio_hist[key][0] = state[key]

    def get_action(self, obs):
        return self._stashed_pd_targets

    def get_init_dof_pos(self):
        return self._default_dof_pos.copy()


# ---------------------------------------------------------------------------
# Pipeline configs
# ---------------------------------------------------------------------------


@cfg_registry.register
class g1_protomotions_force_track(RlPipelineCfg):
    """G1 force-conditioned mimic tracker in RoboJuDo's MuJoCo env (sim2sim).

    Tracks the reference clip and holds the commanded force dial. In sim there is no real
    contact, so the measured-force channel is 0 (set ``constant_force_apply_wrench`` in the
    ProtoMotions sim path if you want to fake the reaction there; MCC is real-robot only).
    """

    robot: str = "g1"
    env: G1MujocoEnvCfg = G1MujocoEnvCfg(born_place_align=False, random_heading=False)
    ctrl: list[KeyboardCtrlCfg] = [
        KeyboardCtrlCfg(
            triggers={
                "Key.esc": "[SHUTDOWN]",
                "`": "[SIM_REBORN]",
                "r": "[MOTION_RESET]",
                "h": "[FORCE_TOGGLE]",  # toggle force exertion (keyboard analogue of the VR B button)
            },
        ),
    ]
    policy: ProtoMotionsForceTrackPolicyCfg = ProtoMotionsForceTrackPolicyCfg()


@cfg_registry.register
class g1_protomotions_force_track_real(g1_protomotions_force_track):
    """G1 force-conditioned mimic tracker on the REAL G1 (Unitree).

    Real counterpart of :class:`g1_protomotions_force_track`: Unitree env + fall safety
    check, same policy/ONNX/clip. On launch the pipeline ramps to the default pose
    (``prepare()``); the policy then tracks the clip and pushes with the commanded force,
    with ``hand_force_meas`` fed live from MCC (``--enable-mcc``). Set the NIC with
    ``--net-if`` (default enp3s0).

    Hardware-only: requires the Unitree SDK, the robot on the network, a ProtoMotions
    checkout (PROTOMOTIONS_ROOT) for the FK model + MotionPlayer, the MCC package for the
    measured-force channel, and a safety gantry. Untested in this repo (no hardware in CI).
    Always validate reference tracking in sim2sim first.
    """

    env: G1RealEnvCfg = G1RealEnvCfg(
        env_type="UnitreeCppEnv",
        unitree=G1UnitreeCfg(net_if="enp3s0"),
        born_place_align=False,
    )
    ctrl: list[UnitreeCtrlCfg | KeyboardCtrlCfg] = [
        UnitreeCtrlCfg(),
        KeyboardCtrlCfg(
            triggers={
                "Key.esc": "[SHUTDOWN]",
                "r": "[MOTION_RESET]",
                "h": "[FORCE_TOGGLE]",  # toggle force exertion (keyboard analogue of the VR B button)
            },
        ),
    ]
    do_safety_check: bool = True
