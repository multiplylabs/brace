"""Run the BRACE ONNX policy with a recorded or live PICO reference in simulation or on a G1."""

from __future__ import annotations

import argparse
import importlib.util
import logging
import time
from pathlib import Path

from .sim_terrain import add_slope_args, maybe_apply_slope


def _parse_force_xyz(raw: str) -> tuple[float, float, float]:
    parts = [p for p in raw.replace("[", "").replace("]", "").split(",") if p.strip() != ""]
    vals = tuple(float(v) for v in parts)
    if len(vals) != 3:
        raise argparse.ArgumentTypeError(f"expected 'x,y,z' (three comma-separated floats), got {raw!r}")
    return vals  # type: ignore[return-value]


def _parse_dex3_q(raw: str) -> tuple[float, ...]:
    parts = [p for p in raw.replace("[", "").replace("]", "").split(",") if p.strip() != ""]
    vals = tuple(float(v) for v in parts)
    if len(vals) != 7:
        raise argparse.ArgumentTypeError(f"expected 7 comma-separated Dex3 joint targets (rad), got {raw!r}")
    return vals


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Deploy a ProtoMotions force-conditioned mimic ONNX policy in RoboJuDo.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("-c", "--config", default="g1_protomotions_force_track", help="RoboJuDo config name.")
    p.add_argument("--onnx-path", type=Path, required=True, help="unified_pipeline.onnx or its compiled_models dir.")
    p.add_argument(
        "--pose-source",
        choices=["clip", "vr"],
        default="clip",
        help="clip=recorded reference (needs --motion-file); vr=live PICO teleop stream "
        "(force gated on the B button / right_key_two; needs the teleop bridge on :28701/2/3).",
    )
    p.add_argument(
        "--motion-file", type=Path, default=None, help="Recorded reference clip (.pt); required for --pose-source clip."
    )
    p.add_argument("--motion-index", type=int, default=0, help="Clip index within the motion file.")
    p.add_argument("--no-loop", action="store_true", help="Play the clip once instead of looping.")
    p.add_argument("--loop-start", type=int, default=0, help="First frame of the sub-range to loop (diagnostic).")
    p.add_argument(
        "--loop-end", type=int, default=None, help="Last frame of the sub-range to loop, e.g. 10 for a standing hold."
    )
    p.add_argument(
        "--hold-last",
        action="store_true",
        help="Clip source: HOLD the final frame of the clip (overrides --loop-start/--loop-end). Push "
        "against the LAST pose of a VR-recorded take (record_force_track_vr.py) without knowing its length.",
    )
    p.add_argument(
        "--hand-force-xyz",
        type=_parse_force_xyz,
        default=(0.0, 0.0, 0.0),
        help="The force dial: per-hand 'fx,fy,fz' in N (torso-yaw frame), applied to both hands. e.g. -10,0,0",
    )
    p.add_argument(
        "--hand-force-xyz-left",
        type=_parse_force_xyz,
        default=None,
        help="Override the LEFT hand's dial 'fx,fy,fz' (N, torso-yaw); falls back to --hand-force-xyz. "
        "For a squeeze-to-pick, set this to 0,-F,0 (press inward along -y).",
    )
    p.add_argument(
        "--hand-force-xyz-right",
        type=_parse_force_xyz,
        default=None,
        help="Override the RIGHT hand's dial 'fx,fy,fz' (N, torso-yaw); falls back to --hand-force-xyz. "
        "For a squeeze-to-pick, set this to 0,F,0 (press inward along +y).",
    )
    p.add_argument(
        "--hand-torque-xyz",
        type=_parse_force_xyz,
        default=(0.0, 0.0, 0.0),
        help="The torque dial: per-hand MOMENT 'tx,ty,tz' in N.m (reference torso frame), both hands. WRENCH "
        "checkpoints only (enable_torque). The vector is the rotation axis (right-hand rule): e.g. "
        "-1,0,0 = rotation in the yz plane about -x. Zero => force-only.",
    )
    p.add_argument(
        "--hand-torque-xyz-left",
        type=_parse_force_xyz,
        default=None,
        help="Override the LEFT hand's moment 'tx,ty,tz' (N.m, reference torso); falls back to --hand-torque-xyz.",
    )
    p.add_argument(
        "--hand-torque-xyz-right",
        type=_parse_force_xyz,
        default=None,
        help="Override the RIGHT hand's moment 'tx,ty,tz' (N.m, reference torso); falls back to --hand-torque-xyz.",
    )
    p.add_argument(
        "--hand-force-kv",
        type=float,
        default=200.0,
        help="Object contact stiffness (N/m) fed to the policy's k_v_obs -- the deploy analogue "
        "of the sim K_v. Only used by checkpoints whose actor takes k_v_obs (flow_prior_rl / RMA "
        "force teachers); ignored otherwise. Keep it inside the trained K_v range.",
    )
    p.add_argument(
        "--enable-dex3-hands",
        action="store_true",
        help="Close/open the Dex3 hands from the PICO index triggers (left trigger -> left hand, "
        "right -> right; held grip). The close is RAMPED from the measured finger pose over 1.5 s and "
        "held under a temperature-scaled position-error cap; exit relaxes the fingers. Sets the env "
        "hand_type='Dex-3'. Requires the Dex3 hands connected and --pose-source vr. Tune the closed "
        "preset per object with --dex3-left-q-closed / --dex3-right-q-closed.",
    )
    p.add_argument(
        "--dex3-left-q-closed",
        type=_parse_dex3_q,
        default=None,
        help="LEFT closed grip, 7 rad in Unitree motor order 'thumb_0,thumb_1,thumb_2,middle_0,"
        "middle_1,index_0,index_1'. Default is the near-limit max-grip preset; tune per object.",
    )
    p.add_argument(
        "--dex3-right-q-closed", type=_parse_dex3_q, default=None, help="RIGHT closed grip (mirrored signs). See above."
    )
    p.add_argument(
        "--dex3-close-seconds",
        type=float,
        default=None,
        help="Grip close ramp (s) from the measured finger pose to the closed preset (default 1.5). "
        "Stepping straight to the target knocks the object out of the hand.",
    )
    p.add_argument(
        "--dex3-open-seconds", type=float, default=None, help="Release ramp (s) back to open (default 0.75)."
    )
    p.add_argument("--dex3-kp", type=float, default=None, help="Finger PD stiffness on the direct path (default 2.0).")
    p.add_argument("--dex3-kd", type=float, default=None, help="Finger PD damping on the direct path (default 0.1).")
    p.add_argument(
        "--dex3-cmd-path",
        choices=["direct", "env"],
        default=None,
        help="direct (default): publish rt/dex3/*/cmd from this process (RIS enable mode, settable "
        "gains, true relax on exit). env: route through the C++ driver (mode=1, fixed kp=1.5/kd=0.1).",
    )
    p.add_argument(
        "--dex3-no-feedback",
        action="store_true",
        help="Do not subscribe to rt/dex3/*/state. Ramps then run open-loop and the thermal stall "
        "guard is off -- a blocked grip can cook a finger motor into a latched cutout.",
    )
    p.add_argument(
        "--dex3-no-thermal-guard",
        action="store_true",
        help="Disable the temperature-scaled position-error cap (0.80 rad cold -> 0.05 rad at 75 C). "
        "Diagnostic only: it is what makes the deliberately over-driven max-grip targets survivable.",
    )
    p.add_argument("--mjcf-path", default=None, help="Override the FK MJCF path (must match the ONNX body order).")
    p.add_argument("--net-if", default=None, help="Robot network interface (real configs only, e.g. enp3s0).")
    p.add_argument(
        "--unitree-backend",
        choices=["cpp", "sdk2py"],
        default="cpp",
        help="Real-robot driver: cpp=UnitreeCppEnv, sdk2py=UnitreeEnv.",
    )
    # --- measured-force feedback (MCC; real robot only) ---
    p.add_argument(
        "--enable-mcc",
        action="store_true",
        help="Fill hand_force_meas from MCC's wrench estimate (real robot). Off => measured force is 0.",
    )
    p.add_argument("--mcc-root", default=None, help="extras/minimalist_compliance_control checkout root.")
    p.add_argument(
        "--mcc-scene-xml", default=None, help="Override the MCC scene XML (hand sites). Relative to mcc-root."
    )
    p.add_argument(
        "--mcc-hand-payload-mass",
        type=float,
        default=None,
        help="Real per-hand end-effector mass (kg) added to the MCC gravity model (the bare G1 "
        "MJCF has no hand mass -> phantom +z force). Dex3 hands: 0.527. Default 0 (bare model).",
    )
    p.add_argument(
        "--mcc-hand-payload-com",
        type=_parse_force_xyz,
        default=None,
        help="COM of the hand payload 'x,y,z' (m, wrist_yaw_link frame). Dex3 hands: 0.112,0,-0.001.",
    )
    p.add_argument(
        "--hand-force-meas-sign",
        type=float,
        default=None,
        help="Sign applied to MCC's measured force before hand_force_meas (default -1: MCC's "
        "object->robot reaction -> the robot->object training convention). Flip to +1 if the "
        "startup sign guard warns the measured force opposes the commanded push.",
    )
    p.add_argument(
        "--mcc-tare",
        action="store_true",
        help="Enable the MCC free-space tare (OFF by default). Subtracts a SINGLE-POSE free-space "
        "bias captured while holding the default pose. The residual bias (after the hand payload) "
        "is pose-dependent, so a constant tare only holds near the capture pose and can add error "
        "for moving tasks (VR teleop, clip tracking) -- enable only for near-stationary tasks.",
    )
    p.add_argument(
        "--mcc-tare-samples",
        type=int,
        default=None,
        help="Quasi-static free-space steps to average for the MCC tare (default 50, ~1 s).",
    )
    p.add_argument(
        "--mcc-tare-vel-thresh",
        type=float,
        default=None,
        help="Only accumulate the MCC tare while max |dof_vel| is below this (rad/s, default 0.05); "
        "skips the moving blend-to-default transient.",
    )
    p.add_argument(
        "--mcc-tare-settle-steps",
        type=int,
        default=None,
        help="Consecutive quasi-static steps required before the MCC tare starts averaging "
        "(default 30), so it captures the settled baseline (incl. stiction), not the settling "
        "transient.",
    )
    # --- anti-vibration smoothing (VR reference + x_priv goal) ---
    p.add_argument(
        "--ref-lowpass-alpha",
        type=float,
        default=None,
        help="EMA on the retargeted VR joint angles before differencing (1.0=off; 0.4-0.6=strong). "
        "Tames jittery VR references that make the tracker vibrate. Parity with mimic-vr.",
    )
    p.add_argument(
        "--ref-max-dof-vel",
        type=float,
        default=None,
        help="Clamp |reference dof_vel| per joint, rad/s (off by default; ~4.0 typical).",
    )
    # --- remote VR link (operator off-site over a WAN/VPN) ---
    p.add_argument(
        "--vr-host",
        default=None,
        help="Host running the teleop bridge. Rewrites the req/rep/ctrl endpoints, so a remote "
        "operator needs no local port forwarder (avoids socat's added latency and jitter).",
    )
    p.add_argument(
        "--vr-base-port",
        type=int,
        default=None,
        help="Base TCP port of the teleop bridge (req/rep/ctrl = base / base+1 / base+2; default "
        "28701). Offset it per robot (e.g. 28711) to run a second VR->robot pair on one host.",
    )
    p.add_argument(
        "--vr-inflight-lifetime",
        type=int,
        default=None,
        help="Control steps before an unanswered pose request is retried. Must exceed the "
        "round-trip: the 3-step default is 60ms and expires on any link slower than that.",
    )
    p.add_argument(
        "--vr-chunk-frames",
        type=int,
        default=None,
        help="Frames requested per bridge request. Larger means fewer round trips in flight.",
    )
    p.add_argument(
        "--enable-vr-pause",
        action="store_true",
        help="VR mode: make the PICO Y button (left_key_two) toggle a reference HOLD -- the robot "
        "keeps tracking the pose the operator was in, so they can walk around / re-center; press Y "
        "again to re-anchor the stream and ease back into live tracking. Off unless passed.",
    )
    p.add_argument(
        "--vr-low-watermark",
        type=int,
        default=None,
        help="Request more frames once the buffered horizon drops to this. Raised gives more "
        "cushion against link jitter, at the cost of reference latency.",
    )
    p.add_argument(
        "--xpriv-ema-alpha",
        type=float,
        default=None,
        help="EMA on the online x_priv goal (dof_priv_delta / xpriv_anchor_*) to suppress whole-body "
        "IK jitter unique to the force tracker (1.0=off; 0.3-0.6 smooths the brace).",
    )
    p.add_argument(
        "--idle-motion-file",
        type=Path,
        default=None,
        help="VR mode: loop a short STANDING segment of this recorded clip while no VR is streaming "
        "(keeps the reference velocities in-distribution so the robot stands cleanly instead of "
        "flailing on a frozen pose). Parity with mimic-vr.",
    )
    p.add_argument(
        "--task-mode",
        choices=["exert", "comp"],
        default=None,
        help="force_dual task mode (FlowBaseLatentDecoderModel exports). 'exert' = exert the "
        "commanded force (online x_priv IK braces the reference); 'comp' = force compensation "
        "(feed x_ref, no brace). Ignored by exports without a task_mode input.",
    )
    p.add_argument(
        "--clip-force-keyboard",
        action="store_true",
        help="Clip mode (no VR): track the reference FORCE-FREE and gate the commanded force on a "
        "keyboard TOGGLE (press H) -- the analogue of the VR B button. The online x_priv IK runs only "
        "while force is on, so it stays idle during blend-in (no frame drops). Force-exertion test.",
    )
    p.add_argument("--idle-frame-start", type=int, default=0, help="First frame of the idle standing segment.")
    p.add_argument("--idle-frame-end", type=int, default=10, help="Last frame of the idle standing segment.")
    p.add_argument("--check", action="store_true", help="Validate policy, reference and BRACE IK without opening a robot driver.")
    p.add_argument("--resolved-config", type=Path, help="Checkpoint resolved_configs_inference.yaml for BRACE IK.")
    p.add_argument("--headless", action="store_true", help="Simulation without viewer or keyboard.")
    p.add_argument("--max-steps", type=int, help="Stop after this many steps (simulation only).")
    add_slope_args(p)
    return p.parse_args()


def _resolve_onnx(path: Path) -> Path:
    p = path.resolve()
    if p.is_dir():
        p = p / "unified_pipeline.onnx"
    if not p.is_file():
        raise SystemExit(
            f"ONNX policy not found: {p}\n"
            "Export it first: python -m brace_repro export --checkpoint <checkpoint> --output <compiled_models>"
        )
    if not p.with_suffix(".yaml").is_file():
        raise SystemExit(f"Missing deployment contract next to the ONNX: {p.with_suffix('.yaml')}")
    return p


def main() -> int:
    logging.basicConfig(level=logging.INFO)
    args = _parse_args()
    if args.max_steps is not None and args.max_steps <= 0:
        raise SystemExit("--max-steps must be positive")
    from .runtime import configure
    configure()
    from . import force_track_policy  # registers configs
    import robojudo.pipeline
    from robojudo.config.config_manager import ConfigManager
    onnx_path = _resolve_onnx(args.onnx_path)
    motion_file = None
    if args.pose_source == "clip":
        if args.motion_file is None:
            raise SystemExit("--motion-file is required for --pose-source clip.")
        motion_file = args.motion_file.resolve()
        if not motion_file.is_file():
            raise SystemExit(f"Motion file not found: {motion_file}")

    logger = logging.getLogger("robojudo")
    logger.info(f"Using config: {args.config}")
    cfg = ConfigManager(config_name=args.config).get_cfg()

    if not cfg.env.is_sim and (args.headless or args.max_steps is not None):
        raise SystemExit("--headless and --max-steps are simulation-only")
    from .assets import standalone_model
    cfg.env.xml = str(standalone_model())
    cfg.env.forward_kinematic.xml_path = cfg.env.xml
    if cfg.env.is_sim:
        cfg.env.headless = args.headless
        if args.headless:
            cfg.ctrl = []
    cfg.policy.onnx_path = str(onnx_path)
    if args.resolved_config is not None:
        cfg.policy.resolved_config = str(args.resolved_config.resolve())
    cfg.policy.pose_source = args.pose_source
    if motion_file is not None:
        cfg.policy.motion_file = str(motion_file)
    cfg.policy.motion_index = args.motion_index
    cfg.policy.loop = not args.no_loop
    cfg.policy.loop_start = args.loop_start
    cfg.policy.loop_end = args.loop_end
    cfg.policy.loop_hold_last = bool(args.hold_last)
    cfg.policy.hand_force_xyz = tuple(args.hand_force_xyz)
    if args.hand_force_xyz_left is not None:
        cfg.policy.hand_force_xyz_left = tuple(args.hand_force_xyz_left)
    if args.hand_force_xyz_right is not None:
        cfg.policy.hand_force_xyz_right = tuple(args.hand_force_xyz_right)
    cfg.policy.hand_torque_xyz = tuple(args.hand_torque_xyz)
    if args.hand_torque_xyz_left is not None:
        cfg.policy.hand_torque_xyz_left = tuple(args.hand_torque_xyz_left)
    if args.hand_torque_xyz_right is not None:
        cfg.policy.hand_torque_xyz_right = tuple(args.hand_torque_xyz_right)
    cfg.policy.hand_force_kv = float(args.hand_force_kv)
    if args.enable_dex3_hands:
        cfg.policy.enable_dex3_hands = True
        # Turn on the Dex3 command path in the env (creates the rt/dex3/{l,r}/cmd publishers /
        # C++ hand writer); no-op on the sim config, which has no unitree hand driver. Kept on
        # even for the direct command path (which never calls step_hands, so the C++ hand writer
        # stays idle) so falling back to --dex3-cmd-path env needs no other change.
        if hasattr(cfg.env, "unitree"):
            cfg.env.unitree.hand_type = "Dex-3"
            logger.info("Dex3 hands ENABLED (VR triggers): env hand_type='Dex-3'.")
        else:
            logger.warning("--enable-dex3-hands: env has no 'unitree' driver (sim config?); hand command path off.")
        if args.dex3_left_q_closed is not None:
            cfg.policy.dex3_left_q_closed = tuple(args.dex3_left_q_closed)
        if args.dex3_right_q_closed is not None:
            cfg.policy.dex3_right_q_closed = tuple(args.dex3_right_q_closed)
        if args.dex3_close_seconds is not None:
            cfg.policy.dex3_close_seconds = float(args.dex3_close_seconds)
        if args.dex3_open_seconds is not None:
            cfg.policy.dex3_open_seconds = float(args.dex3_open_seconds)
        if args.dex3_kp is not None:
            cfg.policy.dex3_kp = float(args.dex3_kp)
        if args.dex3_kd is not None:
            cfg.policy.dex3_kd = float(args.dex3_kd)
        if args.dex3_cmd_path is not None:
            cfg.policy.dex3_cmd_path = args.dex3_cmd_path
        cfg.policy.dex3_use_feedback = not args.dex3_no_feedback
        cfg.policy.dex3_thermal_guard = not args.dex3_no_thermal_guard
        if args.dex3_no_thermal_guard:
            logger.warning("Dex3 THERMAL GUARD OFF: a blocked finger stalls unprotected (latched cutout risk).")
        if args.net_if is not None:
            cfg.policy.dex3_net_if = args.net_if
    cfg.policy.enable_mcc = bool(args.enable_mcc)
    if args.mcc_root is not None:
        cfg.policy.mcc_root = args.mcc_root
    if args.mcc_scene_xml is not None:
        cfg.policy.mcc_scene_xml = args.mcc_scene_xml
    if args.mcc_hand_payload_mass is not None:
        cfg.policy.mcc_hand_payload_mass = float(args.mcc_hand_payload_mass)
    if args.mcc_hand_payload_com is not None:
        cfg.policy.mcc_hand_payload_com = tuple(args.mcc_hand_payload_com)
    if args.hand_force_meas_sign is not None:
        cfg.policy.hand_force_meas_sign = float(args.hand_force_meas_sign)
    cfg.policy.mcc_tare = bool(args.mcc_tare)
    if args.mcc_tare_samples is not None:
        cfg.policy.mcc_tare_min_samples = int(args.mcc_tare_samples)
    if args.mcc_tare_vel_thresh is not None:
        cfg.policy.mcc_tare_vel_thresh = float(args.mcc_tare_vel_thresh)
    if args.mcc_tare_settle_steps is not None:
        cfg.policy.mcc_tare_settle_steps = int(args.mcc_tare_settle_steps)
    if args.ref_lowpass_alpha is not None:
        cfg.policy.vr_ref_lowpass_alpha = float(args.ref_lowpass_alpha)
    if args.ref_max_dof_vel is not None:
        cfg.policy.vr_ref_max_dof_vel = float(args.ref_max_dof_vel)
    if args.vr_host is not None or args.vr_base_port is not None:
        vr_host = args.vr_host if args.vr_host is not None else "127.0.0.1"
        vr_base = args.vr_base_port if args.vr_base_port is not None else 28701
        cfg.policy.vr_req_addr = f"tcp://{vr_host}:{vr_base}"
        cfg.policy.vr_rep_addr = f"tcp://{vr_host}:{vr_base + 1}"
        cfg.policy.vr_ctrl_addr = f"tcp://{vr_host}:{vr_base + 2}"
        logger.info(f"VR bridge endpoint: {vr_host} ports {vr_base}/{vr_base + 1}/{vr_base + 2} (req/rep/ctrl)")
    if args.vr_inflight_lifetime is not None:
        cfg.policy.vr_inflight_lifetime_steps = int(args.vr_inflight_lifetime)
    if args.vr_chunk_frames is not None:
        cfg.policy.vr_chunk_frames = int(args.vr_chunk_frames)
    if args.vr_low_watermark is not None:
        cfg.policy.vr_low_watermark = int(args.vr_low_watermark)
    cfg.policy.vr_enable_pause_button = bool(args.enable_vr_pause)
    if args.xpriv_ema_alpha is not None:
        cfg.policy.xpriv_ema_alpha = float(args.xpriv_ema_alpha)
    if args.task_mode is not None:
        cfg.policy.task_mode = args.task_mode
    cfg.policy.clip_force_keyboard = bool(args.clip_force_keyboard)
    if args.idle_motion_file is not None:
        cfg.policy.idle_motion_file = str(args.idle_motion_file.resolve())
    cfg.policy.idle_frame_start = int(args.idle_frame_start)
    cfg.policy.idle_frame_end = int(args.idle_frame_end)
    if args.mjcf_path is not None:
        cfg.policy.mjcf_path = args.mjcf_path
    if args.net_if is not None and hasattr(cfg.env, "unitree"):
        cfg.env.unitree.net_if = args.net_if
        logger.info(f"Robot network interface: {args.net_if}")
    _dial_l = tuple(args.hand_force_xyz_left) if args.hand_force_xyz_left is not None else tuple(args.hand_force_xyz)
    _dial_r = tuple(args.hand_force_xyz_right) if args.hand_force_xyz_right is not None else tuple(args.hand_force_xyz)
    logger.info(f"Force dial (torso-yaw N): left={_dial_l} right={_dial_r}; k_v={args.hand_force_kv} N/m")

    maybe_apply_slope(cfg, args)

    # Validate the full policy before constructing any real robot transport.
    # Finger DDS is deliberately disabled for this read-only preflight.
    if args.check or not cfg.env.is_sim:
        from .force_track_policy import ProtoMotionsForceTrackPolicy
        checked_cfg = cfg.policy.model_copy(deep=True)
        checked_cfg.enable_dex3_hands = False
        checked = ProtoMotionsForceTrackPolicy(checked_cfg)
        try:
            import numpy as np
            from types import SimpleNamespace
            from .fk import ForwardKinematics
            fk = ForwardKinematics(checked._resolve_asset_path(checked_cfg.mjcf_path))
            quaternion = np.array([0., 0., 0., 1.], dtype=np.float32)
            rotations = fk.body_rotations(quaternion, checked._default_dof_pos)
            sample_state = SimpleNamespace(
                dof_pos=checked._default_dof_pos, dof_vel=np.zeros(29),
                dof_torque=np.zeros(29), base_quat=quaternion,
                base_pos=np.array([0., 0., 0.8]), base_ang_vel=np.zeros(3),
                torso_quat=rotations[checked._anchor_idx],
            )
            observation, _ = checked.get_observation(sample_state, {})
            if not np.isfinite(checked.get_action(observation)).all():
                raise ValueError("Preflight produced non-finite targets")
            print("BRACE policy, reference, metadata and goal estimator checked with one inference; no robot driver opened.")
        finally:
            checked._src.close()
        if args.check:
            return 0
    if not cfg.env.is_sim:
        if not args.net_if:
            raise SystemExit("Real deployment requires an explicit --net-if <interface>.")
        env_type, module = {
            "cpp": ("UnitreeCppEnv", "unitree_cpp"),
            "sdk2py": ("UnitreeEnv", "unitree_sdk2py"),
        }[args.unitree_backend]
        cfg.env.env_type = env_type
        if importlib.util.find_spec(module) is None:
            raise SystemExit(
                f"Real deploy needs the Unitree driver '{module}' (env_type={env_type}), not installed here. "
                "Use the deploy wrapper on the robot machine, or run the MuJoCo config: robojudo-force-track."
            )

    pipeline_class = getattr(robojudo.pipeline, cfg.pipeline_type)
    logger.info(f"Using pipeline: {cfg.pipeline_type} -> {pipeline_class}")
    pipeline = pipeline_class(cfg=cfg)

    try:
        if not cfg.env.is_sim:
            pipeline.prepare()
        steps = 0
        while args.max_steps is None or steps < args.max_steps:
            t0 = time.monotonic()
            pipeline.step()
            steps += 1
            if not cfg.run_fullspeed:
                remaining = pipeline.dt - (time.monotonic() - t0)
                if remaining > 0:
                    time.sleep(remaining)
                elif steps % 50 == 0:
                    logger.warning("Deployment step exceeded %.1f ms period by %.1f ms", pipeline.dt*1000, -remaining*1000)
    finally:
        pipeline.env.shutdown()
        source = getattr(pipeline.policy, "_src", None)
        if source is not None:
            source.close()
        grip = getattr(pipeline.policy, "_dex3", None)
        if grip is not None:
            grip.relax()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
