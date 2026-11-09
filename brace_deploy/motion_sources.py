"""Reference-motion sources for the mimic controller.

A mimic policy tracks a *reference motion*. This module provides two
interchangeable sources behind a common :class:`MotionSource` interface:

- :class:`RecordedMotionSource` -- plays a ProtoMotions ``.pt`` clip through
  ``deployment.MotionPlayer`` (Stage 0 bring-up / golden cross-check).
- :class:`VRStreamPlayer` -- consumes the live PICO stream from the
  ``extras/motion_tracking`` teleop bridge over ZMQ (Stage 1). It ports the
  buffering / watermark / button logic of that repo's ``VRMotionSource`` and
  recovers the reference body orientations via :class:`fk.ForwardKinematics`.

All sources expose future reference frames in the exact dict shape
``deployment.MotionPlayer.get_future_references`` produces, so the controller
and :class:`pm_contract.MimicPolicy` treat them identically.
"""

from __future__ import annotations

import json
import time
from typing import Dict, List, Optional

import numpy as np

try:
    import zmq
except Exception:  # pragma: no cover - zmq always present in the teleop env
    zmq = None

from .fk import ForwardKinematics

_STATE_KEYS = ("dof_pos", "dof_vel", "body_rot")


def remap_by_names(data: np.ndarray, source_names: List[str], target_names: List[str]) -> np.ndarray:
    """Reindex a ``[T, J]`` joint array from ``source_names`` to ``target_names``.

    Missing target joints are filled with zeros. Robust to the two G1 orderings
    (GMR ``unitree_g1`` vs ProtoMotions ONNX) being permutations of each other.
    """
    data = np.asarray(data, dtype=np.float32)
    idx = {n: i for i, n in enumerate(source_names)}
    out = np.zeros((data.shape[0], len(target_names)), dtype=np.float32)
    for i, n in enumerate(target_names):
        j = idx.get(n)
        if j is not None:
            out[:, i] = data[:, j]
    return out


class MotionSource:
    """Common interface consumed by the controller."""

    #: Set True for exactly one poll after (re)alignment so the controller
    #: recomputes the heading offset. Recorded motion aligns once at start.
    just_realigned: bool = False
    finished: bool = False

    def start(self, robot_state: dict) -> Optional[dict]:
        """Prepare to stream from RUN entry.

        Returns the reference frame used to seed heading alignment and the
        initial-pose snap: ``{anchor_rot[4] xyzw, root_pos[3], root_quat[4]
        xyzw, dof_pos[ndof]}`` -- or ``None`` if not ready yet (VR: no stream).
        """
        raise NotImplementedError

    def get_future_references(self) -> Dict[str, np.ndarray]:
        """Future frames for the configured step indices: dof_pos/dof_vel
        ``[nstep, ndof]`` and body_rot ``[nstep, nb, 4]`` xyzw."""
        raise NotImplementedError

    def advance(self) -> None:
        """Advance the reference cursor by one control step."""

    def post_step(self) -> None:
        """Per-step housekeeping (ZMQ drain / requests for live sources)."""

    def current_anchor_rot(self) -> Optional[np.ndarray]:
        """Anchor (torso) rotation of the current reference frame, xyzw."""
        return None

    def close(self) -> None:
        pass


class RecordedMotionSource(MotionSource):
    """Play a recorded ProtoMotions ``.pt`` clip via ``MotionPlayer``."""

    def __init__(
        self,
        motion_file: str,
        motion_index: int,
        control_dt: float,
        future_step_indices: List[int],
        anchor_body_index: int,
        loop: bool = True,
        loop_start: int = 0,
        loop_end: Optional[int] = None,
        provide_body_pos: bool = False,
        hold_last: bool = False,
    ):
        from .motion_utils import MotionPlayer  # noqa: PLC0415

        self._player = MotionPlayer(motion_file, motion_index=motion_index, control_dt=control_dt)
        self._steps = list(future_step_indices)
        self._anchor = anchor_body_index
        self._loop = loop
        # Recorded clips carry real body positions (with height); expose them for height-aware
        # trackers (idle-hold path). Position-free trackers leave this False.
        self._provide_body_pos = bool(provide_body_pos)
        # Optional sub-range [lo, hi] to loop within (default: the whole clip). Used to hold a
        # short standing segment (e.g. frames 0..10) as an in-distribution idle reference: the
        # future window wraps within the range so dof_vel stays realistic (never a frozen zero),
        # which a locomotion-trained mimic tracker needs in order to hold still.
        last = self._player.total_frames - 1
        if hold_last:
            # Hold the FINAL recorded frame (a standing hold on the last pose of a VR-recorded
            # take): pin the loop sub-range to [last, last] regardless of loop_start/loop_end.
            self._lo = self._hi = last
        else:
            self._lo = int(np.clip(loop_start, 0, last))
            self._hi = last if loop_end is None else int(np.clip(loop_end, self._lo, last))
        self._rng = self._hi - self._lo + 1
        self._subrange = self._lo != 0 or self._hi != last
        self._cursor = self._lo

    def start(self, robot_state: dict) -> Optional[dict]:
        self._cursor = self._lo
        self.finished = False
        self.just_realigned = True  # align once at start
        frame0 = self._player.get_state_at_frame(self._lo)
        return {
            "anchor_rot": frame0["body_rot"][self._anchor],
            "root_pos": frame0["body_pos"][0],
            "root_quat": frame0["body_rot"][0],
            "dof_pos": frame0["dof_pos"],
        }

    def get_future_references(self) -> Dict[str, np.ndarray]:
        keys = (*_STATE_KEYS, "body_pos") if self._provide_body_pos else _STATE_KEYS
        if self._subrange:
            # Wrap each future offset within [lo, hi] so the standing segment loops seamlessly.
            states = [
                self._player.get_state_at_frame(self._lo + (self._cursor - self._lo + s) % self._rng)
                for s in self._steps
            ]
            refs = {k: np.stack([st[k] for st in states], axis=0) for k in keys}
        else:
            refs = self._player.get_future_references(self._cursor, self._steps)
        return {k: refs[k] for k in keys}

    def advance(self) -> None:
        self.just_realigned = False
        if self._subrange:
            self._cursor = self._lo + (self._cursor - self._lo + 1) % self._rng
            return
        self._cursor += 1
        if self._cursor >= self._player.total_frames:
            if self._loop:
                self._cursor = 0
            else:
                self._cursor = self._player.total_frames - 1
                self.finished = True

    def current_reference(self):
        return self._player.get_state_at_frame(self._cursor)

    def current_anchor_rot(self) -> Optional[np.ndarray]:
        return self.current_reference()["body_rot"][self._anchor]


class VRStreamPlayer(MotionSource):
    """Live PICO teleop source (Stage 1).

    Protocol mirrors ``extras/motion_tracking`` ``VRMotionSource``:

    - PUSH pose requests to ``req_addr`` when the buffered future horizon drops
      to ``low_watermark``; the bridge replies on ``rep_addr`` with a chunk of
      retargeted ``{root_pos, root_quat(wxyz), dof_pos}`` frames.
    - PICO buttons arrive on ``ctrl_addr`` (right_key_one = start streaming,
      left_key_one = stop). With ``enable_pause_button``, left_key_two (Y)
      additionally toggles an operator PAUSE (see below).

    Frames are remapped to the ONNX joint order and their body orientations are
    recovered via FK. Heading alignment is left to the controller (it applies a
    yaw offset to the future anchor rotations), so this source feeds raw
    retargeted references. Position is not needed (the obs is position-free).

    On stream (re)start the joint targets are eased from the held rest pose into
    the live VR pose over ``transition_steps`` frames (a linear blend, mirroring
    the ``extras/motion_tracking`` ``VRMotionSource`` start transition) so the
    policy does not snap to the operator's pose. Joint angles are yaw-invariant,
    so the blend is independent of the controller's heading alignment.

    Operator PAUSE (opt-in, ``vr_cfg["enable_pause_button"]``): the PICO Y button
    (left_key_two) freezes the reference on the pose the operator was in, so they can
    walk around / re-center the headset while the robot holds still. Pressing Y again
    asks the bridge for a fresh session (they may have moved or turned) and eases from
    the held pose back into the live one over the usual start transition; the hold stays
    up -- and ``is_streaming`` stays True -- until those frames land, so the controller
    never drops to its idle reference mid-pause.

    NOTE: exercised only against a live bridge; unit-testable pieces are the
    remap and FK. Hardware validation is Stage 1.
    """

    def __init__(
        self,
        vr_cfg: dict,
        control_dt: float,
        future_step_indices: List[int],
        anchor_body_index: int,
        onnx_joint_names: List[str],
        mjcf_path: str,
    ):
        if zmq is None:
            raise ImportError("pyzmq is required for motion_source='vr'.")
        self._steps = list(future_step_indices)
        self._max_future = max(self._steps) if self._steps else 0
        self._anchor = anchor_body_index
        self._control_dt = control_dt
        self._onnx_joint_names = list(onnx_joint_names)
        self._dataset_joint_names = list(vr_cfg["dataset_joint_names"])
        self._ndof = len(self._onnx_joint_names)
        if len(set(self._dataset_joint_names)) != len(self._dataset_joint_names) or set(self._dataset_joint_names) != set(self._onnx_joint_names):
            raise ValueError("VR joint names must be a unique permutation of the checkpoint joints")
        self._watchdog_s = float(vr_cfg.get("watchdog_s", 0.5))
        self._last_control_time = None
        self._last_pose_time = None
        self._fk = ForwardKinematics(mjcf_path)
        # Only compute reference body POSITIONS (FK from the retargeted, ground-referenced
        # root_pos) when the loaded ONNX needs a target anchor position / height
        # (``mimic.future_anchor_pos``). Position-free trackers (e.g. g1_wbc*) leave this False,
        # so their frames stay {dof_pos, dof_vel, body_rot} exactly as before -- zero behavior
        # change. The controller sets this from the ONNX contract.
        self._provide_body_pos = bool(vr_cfg.get("provide_body_pos", False))

        self._low_watermark = int(vr_cfg.get("low_watermark", 10))
        self._chunk = int(vr_cfg.get("chunk_frames", 5))
        self._inflight_lifetime = int(vr_cfg.get("inflight_lifetime_steps", 3))
        # Start-transition blend (mirrors extras/motion_tracking VRMotionSource):
        # on stream (re)start, ramp the reference joint targets from the held rest
        # pose to the live VR pose over this many streamed frames, so the policy
        # eases into tracking instead of snapping to the operator's pose. Joint
        # positions are yaw-frame-invariant, so blending them is independent of
        # the controller's heading alignment (which stays keyed to the VR frame).
        self._transition_steps = int(vr_cfg.get("transition_steps", 20))
        # Reference smoothing (both OFF by default -> unchanged behavior). Live retargeted
        # poses are jittery, so the finite-difference dof_vel below can spike far above the
        # smooth velocities a recorded clip carries, driving a mimic tracker to flail.
        #   ref_lowpass_alpha: EMA on the retargeted joint angles before differencing
        #     (1.0 = off; smaller = smoother, e.g. 0.5). Positions are yaw-invariant so this
        #     is independent of heading alignment.
        #   ref_max_dof_vel: clamp |reference dof_vel| per joint, rad/s (None = off, e.g. 4.0).
        _lp = vr_cfg.get("ref_lowpass_alpha", 1.0)
        self._ref_lp_alpha = float(_lp) if _lp is not None else 1.0
        _mv = vr_cfg.get("ref_max_dof_vel", None)
        self._ref_max_dof_vel = float(_mv) if _mv is not None else None
        # Operator pause (see the class docstring). Off by default: Y then stays purely part
        # of the A+B+X+Y E-stop chord, which is checked first and so keeps working either way.
        self._pause_enabled = bool(vr_cfg.get("enable_pause_button", False))
        self._dof_lp: Optional[np.ndarray] = None  # EMA state for ref_lowpass_alpha

        ctx = zmq.Context.instance()
        self._req = ctx.socket(zmq.PUSH)
        self._req.setsockopt(zmq.LINGER, 0)
        self._req.connect(vr_cfg["req_addr"])
        self._rep = ctx.socket(zmq.PULL)
        self._rep.setsockopt(zmq.LINGER, 0)
        self._rep.setsockopt(zmq.RCVHWM, 200)
        self._rep.connect(vr_cfg["rep_addr"])
        self._ctrl = ctx.socket(zmq.PULL)
        self._ctrl.setsockopt(zmq.LINGER, 0)
        self._ctrl.setsockopt(zmq.RCVHWM, 200)
        self._ctrl.connect(vr_cfg["ctrl_addr"])

        # Each buffered frame: dof_pos[ndof], dof_vel[ndof], body_rot[nb,4] xyzw.
        self._frames: List[Dict[str, np.ndarray]] = []
        self._cursor = 0
        self._rest: Optional[Dict[str, np.ndarray]] = None  # held pose when idle
        self._active = False
        self._pending_start = False
        self._inflight = False
        self._inflight_left = 0
        self._prev_start_btn = False
        self._prev_stop_btn = False
        # Force gate: True while the PICO right_key_two (B) is held, else False. Consumed
        # by the force-track policy to apply the commanded force only on demand.
        self._force_active = False
        self._prev_force_btn = False
        # Pause state: while _paused the source emits _pause_frame (the pose held at the Y
        # press) instead of the buffer. A second Y arms the resume -- _resume_anchor is the pose
        # the start transition blends FROM, and the hold stays up until the fresh frames arrive.
        self._paused = False
        self._prev_pause_btn = False
        self._pause_frame: Optional[Dict[str, np.ndarray]] = None
        self._resume_anchor: Optional[np.ndarray] = None
        # Emergency stop (LATCHED): set True the moment the operator presses all four PICO
        # face buttons at once -- A+B+X+Y (right_key_one/two + left_key_one/two). The controller
        # reads .estop and injects a pipeline [SHUTDOWN] (-> env damping). Never auto-clears.
        self._estop = False
        # Per-hand grip flags (momentary): True while the operator holds that side's index
        # trigger (the bridge publishes ``left_index_trig`` / ``right_index_trig`` as booleans =
        # trigger pressed). A hand policy reads ``.left_hand_close`` / ``.right_hand_close`` to
        # close that Dex3 hand while held and open it on release. Independent L/R.
        self._left_hand_close = False
        self._right_hand_close = False
        # Start-transition state (see _transition_steps).
        self._in_transition = False
        self._trans_count = 0
        self._anchor_dof: Optional[np.ndarray] = None  # rest pose to blend FROM

    # ------------------------------------------------------------------
    def start(self, robot_state: dict) -> Optional[dict]:
        """Seed the held (rest) frame from the robot's current pose.

        Returns immediately with the rest reference; VR streaming then begins
        when the operator presses the PICO start button (handled in post_step).
        """
        dof = np.asarray(robot_state["dof_pos"], dtype=np.float32)
        body_rot = np.asarray(robot_state["body_rot"], dtype=np.float32)
        body_rot = self._fk.body_rotations(body_rot[0], dof)
        self._rest = {
            "dof_pos": dof,
            "dof_vel": np.zeros(self._ndof, dtype=np.float32),
            "body_rot": body_rot,
        }
        # Held-pose body positions (height-aware trackers only): FK from the robot's current
        # root quat + position so the rest hold carries a real anchor height, matching streamed
        # frames. Skipped for position-free trackers.
        if self._provide_body_pos:
            root_pos0 = np.asarray(robot_state.get("root_pos", np.zeros(3)), dtype=np.float32)
            self._rest["body_pos"] = self._fk.body_positions(body_rot[0], dof, root_pos0)
        self._frames = [dict(self._rest)]
        self._cursor = 0
        self._active = False
        self.finished = False
        self.just_realigned = False
        return {
            "anchor_rot": body_rot[self._anchor],
            "root_pos": np.asarray(robot_state.get("root_pos", np.zeros(3)), np.float32),
            "root_quat": body_rot[0],
            "dof_pos": dof,
        }

    def get_future_references(self) -> Dict[str, np.ndarray]:
        if self._paused and self._pause_frame is not None:
            # Held: every future step sees the frozen pose, so the tracker keeps commanding
            # exactly the reference it had when the operator hit Y.
            return {
                k: np.stack([v] * max(1, len(self._steps)), axis=0).astype(np.float32)
                for k, v in self._pause_frame.items()
            }
        n = len(self._frames)
        # Emit body_pos alongside the standard keys only when computed (height-aware trackers).
        keys = (*_STATE_KEYS, "body_pos") if self._provide_body_pos else _STATE_KEYS
        out = {k: [] for k in keys}
        for s in self._steps:
            idx = min(self._cursor + s, n - 1)
            frame = self._frames[idx]
            for k in keys:
                out[k].append(frame[k])
        return {k: np.stack(v, axis=0).astype(np.float32) for k, v in out.items()}

    def advance(self) -> None:
        self.just_realigned = False
        if self._paused:
            return
        if self._cursor < len(self._frames) - 1:
            self._cursor += 1

    def current_reference(self):
        if self._paused and self._pause_frame is not None:
            return self._pause_frame
        return self._frames[min(self._cursor, len(self._frames) - 1)] if self._frames else self._rest

    def current_anchor_rot(self) -> Optional[np.ndarray]:
        if self._paused and self._pause_frame is not None:
            return self._pause_frame["body_rot"][self._anchor]
        idx = min(self._cursor, len(self._frames) - 1)
        return self._frames[idx]["body_rot"][self._anchor] if self._frames else None

    @property
    def force_active(self) -> bool:
        """True while the operator holds the PICO B button (right_key_two)."""
        return self._force_active

    @property
    def paused(self) -> bool:
        """True while the operator holds the reference on a PICO Y pause (opt-in)."""
        return self._paused

    @property
    def estop(self) -> bool:
        """Latched True once the operator pressed all four PICO buttons (A+B+X+Y) at once."""
        return self._estop

    @property
    def left_hand_close(self) -> bool:
        """True while the operator holds the LEFT index trigger (close the left Dex3 hand)."""
        return self._left_hand_close

    @property
    def right_hand_close(self) -> bool:
        """True while the operator holds the RIGHT index trigger (close the right Dex3 hand)."""
        return self._right_hand_close

    @property
    def is_streaming(self) -> bool:
        """True while a live VR session is active (operator pressed PICO right-A).

        False when idle (no stream yet, or paused via left-X) -- the controller can then
        feed an alternate idle reference instead of this source's frozen rest pose.

        A Y pause counts as streaming: the session is still live and the operator expects the
        robot to HOLD their pose, not to switch over to the controller's idle loop.
        """
        return self._active or self._paused

    # ------------------------------------------------------------------
    def _horizon(self) -> int:
        return max(0, len(self._frames) - 1 - self._cursor)

    def _append_stream_frame(
        self, dof_onnx: np.ndarray, root_quat_xyzw: np.ndarray, root_pos: Optional[np.ndarray] = None
    ):
        # Ease joint targets from the held rest pose into the live VR pose over
        # the first _transition_steps streamed frames (linear ramp), so the
        # reference does not jump when the operator starts streaming.
        if self._in_transition and self._anchor_dof is not None:
            self._trans_count += 1
            alpha = min(1.0, self._trans_count / max(1, self._transition_steps))
            dof_onnx = (self._anchor_dof * (1.0 - alpha) + dof_onnx * alpha).astype(np.float32)
            if alpha >= 1.0:
                self._in_transition = False
        # Low-pass the retargeted joints to suppress VR jitter before differencing (off when
        # alpha == 1.0). Seeded from the first streamed frame of the session.
        if self._ref_lp_alpha < 1.0:
            if self._dof_lp is None:
                self._dof_lp = dof_onnx.copy()
            else:
                self._dof_lp = (self._ref_lp_alpha * dof_onnx + (1.0 - self._ref_lp_alpha) * self._dof_lp).astype(
                    np.float32
                )
            dof_onnx = self._dof_lp
        prev = self._frames[-1]["dof_pos"] if self._frames else dof_onnx
        dof_vel = (dof_onnx - prev) / self._control_dt
        # Clamp the reference velocity so retarget spikes can't drive a violent mimic target.
        if self._ref_max_dof_vel is not None:
            dof_vel = np.clip(dof_vel, -self._ref_max_dof_vel, self._ref_max_dof_vel)
        body_rot = self._fk.body_rotations(root_quat_xyzw, dof_onnx)
        frame = {"dof_pos": dof_onnx, "dof_vel": dof_vel.astype(np.float32), "body_rot": body_rot}
        # Height-aware trackers: recover body positions from the retargeted (ground-referenced)
        # root_pos so the anchor target carries a real height. Fall back to the last frame's
        # position (or zeros) if the bridge frame lacked root_pos.
        if self._provide_body_pos:
            if root_pos is None:
                root_pos = np.zeros(3, dtype=np.float32)
            frame["body_pos"] = self._fk.body_positions(root_quat_xyzw, dof_onnx, root_pos)
        self._frames.append(frame)

    def _parse_frame(self, payload: dict) -> Optional[tuple]:
        """Return ``(dof_pos_onnx_order, root_quat_xyzw, root_pos)`` or None if invalid.

        ``root_pos`` is the retargeted, ground-referenced pelvis position from the bridge; it is
        kept for height-aware trackers (position-free trackers simply ignore it downstream).
        """
        try:
            root_quat_wxyz = np.asarray(payload["root_quat"], dtype=np.float32).reshape(4)
            dof = np.asarray(payload["dof_pos"], dtype=np.float32).reshape(1, -1)
        except Exception:
            return None
        if not np.isfinite(dof).all():
            return None
        if dof.shape[1] != len(self._dataset_joint_names):
            return None
        n = float(np.linalg.norm(root_quat_wxyz))
        if not np.isfinite(n) or n < 1e-6:
            return None
        root_quat_wxyz = root_quat_wxyz / n
        root_quat_xyzw = root_quat_wxyz[[1, 2, 3, 0]]
        dof_onnx = remap_by_names(dof, self._dataset_joint_names, self._onnx_joint_names)[0]
        try:
            root_pos = np.asarray(payload["root_pos"], dtype=np.float32).reshape(3)
        except Exception:
            root_pos = np.zeros(3, dtype=np.float32)
        if not np.isfinite(root_pos).all():
            return None
        return dof_onnx, root_quat_xyzw, root_pos

    def _drain_control(self) -> None:
        latest: Optional[dict] = None
        while True:
            try:
                raw = self._ctrl.recv_string(flags=zmq.NOBLOCK)
            except zmq.Again:
                break
            except Exception:
                break
            try:
                payload = json.loads(raw)
            except Exception:
                continue
            b = payload.get("controller_buttons")
            if isinstance(b, dict):
                self._last_control_time = time.monotonic()
                if all(bool(b.get(k, False)) for k in ("right_key_one", "right_key_two", "left_key_one", "left_key_two")):
                    self._latch_stop()
                if payload.get("tracking_valid") is False and (self._active or self._force_active):
                    self._latch_stop()
            if isinstance(b, dict):
                latest = b
        if latest is None or self._estop:
            return
        start_btn = bool(latest.get("right_key_one", False))  # A (right primary)
        stop_btn = bool(latest.get("left_key_one", False))  # X (left primary)
        force_btn = bool(latest.get("right_key_two", False))  # B (right secondary)
        y_btn = bool(latest.get("left_key_two", False))  # Y (left secondary)
        # E-STOP: all four face buttons (A+B+X+Y) held together. Latch and bail out of the
        # normal start/stop/force handling -- the operator is aborting, so nothing else matters.
        if start_btn and force_btn and stop_btn and y_btn:
            if not self._estop:
                print("[VRStreamPlayer] *** E-STOP *** PICO A+B+X+Y pressed -> requesting shutdown (damping)")
            self._estop = True
            return
        if start_btn and not self._prev_start_btn:
            self._pending_start = True
            self._active = False
            self._clear_pause()
            print("[VRStreamPlayer] start requested (PICO right_key_one)")
        if stop_btn and not self._prev_stop_btn:
            self._pending_start = False
            self._active = False
            self._clear_pause()
            print("[VRStreamPlayer] stop (PICO left_key_one) -> holding rest pose")
        # Operator pause (opt-in): Y toggles the reference hold. A/X above win over it -- an
        # explicit start or stop ends the hold rather than resuming into it.
        if self._pause_enabled and y_btn and not self._prev_pause_btn:
            self._toggle_pause()
        self._prev_pause_btn = y_btn
        # Force gate (hold): apply the commanded force while B (right_key_two) is held.
        if force_btn != self._prev_force_btn:
            print(f"[VRStreamPlayer] force {'ON' if force_btn else 'OFF'} (PICO right_key_two/B)")
        self._force_active = force_btn
        # Per-hand grip (hold): close that Dex3 hand while its index trigger is held, open on
        # release. The bridge already thresholds the analog trigger to a bool (index_trig).
        # Missing keys (older bridge) default to False -> hands stay open (safe).
        left_grip_btn = bool(latest.get("left_index_trig", False))
        right_grip_btn = bool(latest.get("right_index_trig", False))
        if left_grip_btn != self._left_hand_close:
            print(f"[VRStreamPlayer] LEFT hand {'CLOSE' if left_grip_btn else 'OPEN'} (PICO left trigger)")
        if right_grip_btn != self._right_hand_close:
            print(f"[VRStreamPlayer] RIGHT hand {'CLOSE' if right_grip_btn else 'OPEN'} (PICO right trigger)")
        self._left_hand_close = left_grip_btn
        self._right_hand_close = right_grip_btn
        self._prev_force_btn = force_btn
        self._prev_start_btn = start_btn
        self._prev_stop_btn = stop_btn

    def _clear_pause(self) -> None:
        self._paused = False
        self._pause_frame = None
        self._resume_anchor = None

    def _toggle_pause(self) -> None:
        """PICO Y: hold the reference on the current pose, or resume live tracking."""
        if self._paused:
            if self._pending_start:
                # Resume already armed and the frames have not landed yet -- Y cancels it and
                # stays held, so a double press does not leave the operator half-resumed.
                self._pending_start = False
                self._active = True
                self._resume_anchor = None
                print("[VRStreamPlayer] resume cancelled (PICO left_key_two/Y) -- still PAUSED")
                return
            # Ask the bridge for a FRESH session: the operator may have walked or turned while
            # held, so both the stream and the controller's heading offset must re-anchor to
            # where they now stand. The hold stays up until those frames arrive (_drain_replies),
            # which then eases from the frozen pose into the live one over the start transition.
            self._resume_anchor = self._pause_frame["dof_pos"].copy() if self._pause_frame is not None else None
            self._pending_start = True
            self._active = False
            self._inflight = False  # send the start request now, don't wait out the stale one
            print("[VRStreamPlayer] RESUME requested (PICO left_key_two/Y) -- re-anchoring the stream")
            return
        if not self._active:
            print("[VRStreamPlayer] pause ignored (PICO left_key_two/Y) -- no live stream to hold")
            return
        idx = min(self._cursor, len(self._frames) - 1)
        frame = self._frames[idx] if self._frames else self._rest
        if frame is None:
            return
        self._pause_frame = {k: np.array(v, copy=True) for k, v in frame.items()}
        # A held pose has no motion: zero the reference velocity so the tracker settles on the
        # pose instead of extrapolating the velocity the operator carried into the press.
        self._pause_frame["dof_vel"] = np.zeros_like(self._pause_frame["dof_vel"])
        self._paused = True
        print("[VRStreamPlayer] PAUSED (PICO left_key_two/Y) -- holding this pose; press Y to resume")

    def _drain_replies(self) -> None:
        while True:
            try:
                raw = self._rep.recv_string(flags=zmq.NOBLOCK)
            except zmq.Again:
                break
            except Exception:
                break
            try:
                payload = json.loads(raw)
            except Exception:
                continue
            frames = payload.get("frames", [])
            start_flag = bool(payload.get("start", False))
            parsed = [p for p in (self._parse_frame(f) for f in frames) if p is not None]
            if not parsed:
                continue
            self._last_pose_time = time.monotonic()
            self._inflight = False
            if start_flag and self._pending_start:
                # Fresh session: reset buffer, arm the start-transition blend from
                # the held rest pose, and trigger controller re-alignment next poll.
                # Blend FROM the pose held on a Y pause when this is a resume, else from the
                # rest pose the session started at.
                _anchor = self._resume_anchor
                if _anchor is None:
                    _anchor = self._rest["dof_pos"] if self._rest is not None else parsed[0][0]
                self._anchor_dof = _anchor.astype(np.float32).copy()
                self._clear_pause()
                self._dof_lp = None  # reseed the ref low-pass from this session's first frame
                self._in_transition = self._transition_steps > 0
                self._trans_count = 0
                self._frames = []
                self._cursor = 0
                for dof, quat, rpos in parsed:
                    self._append_stream_frame(dof, quat, rpos)
                self._active = True
                self._pending_start = False
                self.just_realigned = True
                print(f"[VRStreamPlayer] stream started ({len(parsed)} frames)")
            elif self._active and not self._paused:
                for dof, quat, rpos in parsed:
                    self._append_stream_frame(dof, quat, rpos)

    def _request_if_needed(self) -> None:
        if self._inflight:
            self._inflight_left -= 1
            if self._inflight_left > 0:
                return
            self._inflight = False
        # Held on a Y pause: nothing to buffer until the operator arms the resume (which sets
        # _pending_start), otherwise the bridge would stream frames we only drop.
        if self._paused and not self._pending_start:
            return
        if not (self._pending_start or self._active):
            return
        if not self._pending_start and self._horizon() > self._low_watermark:
            return
        req = {
            "start": bool(self._pending_start),
            "need_frames": max(1, self._chunk),
            "future_horizon": self._horizon(),
            "t_req_ms": int(time.time() * 1000),
        }
        try:
            self._req.send_string(json.dumps(req), flags=zmq.NOBLOCK)
            self._inflight = True
            self._inflight_left = self._inflight_lifetime
        except zmq.Again:
            pass

    def _latch_stop(self):
        self._estop = True
        self._force_active = False
        self._left_hand_close = False
        self._right_hand_close = False

    def post_step(self) -> None:
        self._drain_control()
        self._drain_replies()
        now = time.monotonic()
        if self._active:
            control_stale = self._last_control_time is None or now - self._last_control_time > self._watchdog_s
            pose_stale = not self._paused and (self._last_pose_time is None or now - self._last_pose_time > self._watchdog_s)
            if control_stale or pose_stale:
                self._latch_stop()
        if self._estop:
            return
        if self._paused:
            # Held: the buffer is stale (it is dropped on resume) and the cursor is frozen, so
            # only the resume handshake needs servicing.
            self._request_if_needed()
            return
        # Pad with the last frame if the operator paused / stream starved so the
        # policy always has a full future horizon (holds the last pose).
        if not self._active and self._rest is not None and len(self._frames) == 0:
            self._frames = [dict(self._rest)]
            self._cursor = 0
        while self._horizon() < self._max_future and self._frames:
            self._frames.append(dict(self._frames[-1]))
        self._request_if_needed()

    def close(self) -> None:
        for s in (self._req, self._rep, self._ctrl):
            try:
                s.close(0)
            except Exception:
                pass


class RecordedVRSource(MotionSource):
    """Replay a bridge-recorded VR trajectory as the reference (offline, no headset).

    Reads a ``.pt`` produced by ``xrobot_teleop_to_pose_zmq_server.py --record``
    (``{dof_pos[T, ndof] (unitree_g1 order), root_quat[T, 4] wxyz, root_pos,
    timestamps_ns}``), resamples it to the control rate via the recorded timestamps
    (the raw recording is ~headset-rate and irregular), and applies the exact
    :class:`VRStreamPlayer` downstream processing -- remap dataset->ONNX joints, FK
    for ``body_rot``, finite-difference ``dof_vel``. It behaves like
    :class:`RecordedMotionSource` (aligns once at start; the controller computes the yaw
    offset) and loops, so ``robojudo-mimic-vr`` can test a policy on a captured teleop
    take without the live bridge.
    """

    def __init__(
        self,
        record_path: str,
        dataset_joint_names: List[str],
        control_dt: float,
        future_step_indices: List[int],
        anchor_body_index: int,
        onnx_joint_names: List[str],
        mjcf_path: str,
        loop: bool = True,
        transition_steps: int = 20,
        provide_body_pos: bool = False,
    ):
        import torch  # noqa: PLC0415

        d = torch.load(record_path, map_location="cpu", weights_only=False)
        dof = np.asarray(d["dof_pos"], dtype=np.float32)  # [T, ndof_dataset]
        rq_wxyz = np.asarray(d["root_quat"], dtype=np.float32)  # [T, 4] wxyz
        # root_pos (ground-referenced) is in the recording; kept only for height-aware trackers.
        _rp = d.get("root_pos")
        root_pos = np.asarray(_rp, dtype=np.float32).reshape(-1, 3) if _rp is not None else None
        ts = np.asarray(d["timestamps_ns"], dtype=np.int64) if d.get("timestamps_ns") is not None else None
        rec_names = list(d.get("dataset_joint_names") or dataset_joint_names)
        fps = float(d.get("fps", 1.0 / control_dt) or 1.0 / control_dt)

        self._steps = list(future_step_indices)
        self._max_future = max(self._steps) if self._steps else 0
        self._anchor = anchor_body_index
        self._control_dt = float(control_dt)
        self._loop = bool(loop)
        self._transition_steps = int(transition_steps)
        self._provide_body_pos = bool(provide_body_pos)
        self._fk = ForwardKinematics(mjcf_path)

        dof, rq_wxyz, root_pos = self._resample(dof, rq_wxyz, ts, self._control_dt, fps, root_pos)
        # Ground-referenced root position per frame (height-aware trackers); zeros if the recording
        # predates root_pos capture (older takes) -- the anchor height is then flat but valid.
        self._rec_root_pos = (
            root_pos.astype(np.float32) if root_pos is not None else np.zeros((dof.shape[0], 3), dtype=np.float32)
        )

        # Remap to ONNX joint order + wxyz->xyzw, then precompute FK body_rot per frame.
        self._rec_dof = remap_by_names(dof, rec_names, list(onnx_joint_names)).astype(np.float32)  # [T, ndof]
        quat = rq_wxyz[:, [1, 2, 3, 0]].astype(np.float32)
        norms = np.linalg.norm(quat, axis=1, keepdims=True)
        self._rec_quat = np.where(norms > 1e-6, quat / np.clip(norms, 1e-6, None), np.array([0, 0, 0, 1], np.float32))
        self._T = self._rec_dof.shape[0]
        self._rec_vel = np.zeros_like(self._rec_dof)
        if self._T > 1:
            self._rec_vel[1:] = (self._rec_dof[1:] - self._rec_dof[:-1]) / self._control_dt
        # body_rot is FK'd lazily per frame and cached, so init is instant even for long
        # takes; the start-transition frames are overridden in start().
        self._frames: List[Optional[Dict[str, np.ndarray]]] = [None] * self._T
        self._cursor = 0
        print(
            f"[RecordedVRSource] {self._T} frames "
            f"({self._T * self._control_dt:.1f}s @ {1.0 / self._control_dt:.0f}Hz, loop={self._loop}) "
            f"from {record_path}"
        )

    def _frame(self, idx: int) -> Dict[str, np.ndarray]:
        """Return the processed frame at idx, FK-ing body_rot (and body_pos) on first access (cached)."""
        f = self._frames[idx]
        if f is None:
            f = {
                "dof_pos": self._rec_dof[idx],
                "dof_vel": self._rec_vel[idx],
                "body_rot": self._fk.body_rotations(self._rec_quat[idx], self._rec_dof[idx]),
            }
            if self._provide_body_pos:
                f["body_pos"] = self._fk.body_positions(
                    self._rec_quat[idx], self._rec_dof[idx], self._rec_root_pos[idx]
                )
            self._frames[idx] = f
        return f

    @staticmethod
    def _resample(dof: np.ndarray, rq_wxyz: np.ndarray, ts, control_dt: float, fps: float, root_pos=None):
        """Resample to a uniform control_dt grid: linear on dof (and root_pos), nlerp on root quat."""
        t_in = dof.shape[0]
        if t_in < 2:
            return dof, rq_wxyz, root_pos
        if ts is not None and ts.shape[0] == t_in:
            t = (ts - ts[0]).astype(np.float64) / 1e9
        else:
            t = np.arange(t_in, dtype=np.float64) / max(fps, 1e-6)
        dur = float(t[-1])
        n = max(2, round(dur / control_dt) + 1)
        grid = np.clip(np.arange(n) * control_dt, 0.0, dur)
        dof_r = np.stack([np.interp(grid, t, dof[:, j]) for j in range(dof.shape[1])], axis=1).astype(np.float32)
        idx = np.clip(np.searchsorted(t, grid, side="right") - 1, 0, t_in - 2)
        span = np.clip(t[idx + 1] - t[idx], 1e-9, None)
        alpha = np.clip((grid - t[idx]) / span, 0.0, 1.0)[:, None]
        q0, q1 = rq_wxyz[idx], rq_wxyz[idx + 1]
        q1 = np.where((q0 * q1).sum(1, keepdims=True) < 0, -q1, q1)  # shortest path
        q = (1.0 - alpha) * q0 + alpha * q1
        q /= np.clip(np.linalg.norm(q, axis=1, keepdims=True), 1e-9, None)
        root_pos_r = None
        if root_pos is not None and root_pos.shape[0] == t_in:
            root_pos_r = np.stack([np.interp(grid, t, root_pos[:, j]) for j in range(3)], axis=1).astype(np.float32)
        return dof_r, q.astype(np.float32), root_pos_r

    def start(self, robot_state: dict) -> Optional[dict]:
        self._cursor = 0
        self.finished = False
        self.just_realigned = True  # align once at start (controller applies the yaw offset)
        # Ease the first _transition_steps frames from the robot's rest pose into the
        # recording so the reference does not jump at playback start.
        rest_dof = np.asarray(robot_state["dof_pos"], dtype=np.float32)
        n_tr = min(self._transition_steps, self._T)
        prev = None
        for k in range(n_tr):
            a = min(1.0, (k + 1) / max(1, self._transition_steps))
            dof_b = (rest_dof * (1.0 - a) + self._rec_dof[k] * a).astype(np.float32)
            base = prev if prev is not None else dof_b
            self._frames[k] = {
                "dof_pos": dof_b,
                "dof_vel": ((dof_b - base) / self._control_dt).astype(np.float32),
                "body_rot": self._fk.body_rotations(self._rec_quat[k], dof_b),
            }
            if self._provide_body_pos:
                self._frames[k]["body_pos"] = self._fk.body_positions(self._rec_quat[k], dof_b, self._rec_root_pos[k])
            prev = dof_b
        if 0 < n_tr < self._T:  # fix velocity across the blend->recording seam
            f = dict(self._frame(n_tr))
            f["dof_vel"] = ((f["dof_pos"] - prev) / self._control_dt).astype(np.float32)
            self._frames[n_tr] = f
        f0 = self._frame(0)
        return {
            "anchor_rot": f0["body_rot"][self._anchor],
            "root_pos": np.asarray(robot_state.get("root_pos", np.zeros(3)), np.float32),
            "root_quat": f0["body_rot"][0],
            "dof_pos": f0["dof_pos"],
        }

    def get_future_references(self) -> Dict[str, np.ndarray]:
        keys = (*_STATE_KEYS, "body_pos") if self._provide_body_pos else _STATE_KEYS
        out: Dict[str, list] = {k: [] for k in keys}
        for s in self._steps:
            idx = self._cursor + s
            idx = idx % self._T if self._loop else min(idx, self._T - 1)
            frame = self._frame(idx)
            for k in keys:
                out[k].append(frame[k])
        return {k: np.stack(v, axis=0).astype(np.float32) for k, v in out.items()}

    def advance(self) -> None:
        self.just_realigned = False
        self._cursor += 1
        if self._cursor >= self._T:
            if self._loop:
                self._cursor = 0
            else:
                self._cursor = self._T - 1
                self.finished = True

    def current_anchor_rot(self) -> Optional[np.ndarray]:
        idx = min(self._cursor, self._T - 1)
        return self._frame(idx)["body_rot"][self._anchor] if self._T else None

    @property
    def is_streaming(self) -> bool:
        return True

    @property
    def force_active(self) -> bool:
        return False
