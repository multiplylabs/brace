"""Dex3-1 grip control for the RoboJuDo VR deploys (real robot only).

The Dex3 fingers are NOT actions of the whole-body tracker: the policy commands 29 body/arm
joints while a separate DDS path holds the fingers at fixed joint targets with a PD gain. This
module owns that path for the force/wrench-track deploy, replacing the previous one-line
"command the closed preset the step the trigger goes down" with the grasp mechanism that was
validated on the cart-handle task:

1. **Ramped close** -- on the trigger's rising edge the fingers are interpolated from their
   MEASURED position to the grip over ``close_s`` (1.5 s) instead of stepping there in one
   control tick. A step command at a large blocked error slams the fingers into the object and
   bounces it out of the hand; the ramp lets the fingers wrap and seat first.
2. **Thermal stall guard** -- the commanded position is capped to the measured one plus a
   position-error budget that shrinks with motor temperature::

       T = max(temperature[0], temperature[1])       # per motor, from rt/dex3/*/state
       T <= 55 C: cap = 0.80 rad
       55 < T < 75 C: cap fades 0.80 -> 0.05 rad
       T >= 75 C: cap = 0.05 rad
       q_cmd = q_meas + clip(q_des - q_meas, -cap, cap)

   A blocked finger is a stall: the PD term ``kp * (q_cmd - q_meas)`` is what heats it, and
   capping the error is what keeps a long grip hold from cooking the motor. On the tested
   firmware stalled joints cut out near 91 C and latch ``motorstate=0x200`` until a power
   cycle -- i.e. the hand releases mid-task. The cap is a mitigation, not a torque limit.
3. **Hold, then relax** -- holding commands keep going out after the ramp completes, and
   shutdown publishes a true relax (zero gains) rather than an "open" position command.

Feedback is read-only from ``rt/dex3/{left,right}/state``. State that arrived and then went
stale FREEZES that hand's ramp (never keep closing a hand whose position is unknown) while the
last command keeps going out; state that NEVER arrived -- no hand on the bus -- degrades to an
open-loop ramp with no guard, loudly, rather than refusing to grip.

Command path
------------
``cmd_path="direct"`` (default) publishes ``HandCmd_`` from here, which is what buys the
correct RIS-packed ``mode`` byte (``(motor_id & 0x0f) | (status << 4)``; ``status=1`` is what
ENABLES the motor) and a settable ``kp``/``kd``. ``cmd_path="env"`` instead returns the target
array for ``UnitreeCppEnv.step(pd_target, hand_pose)``, whose C++ writer hardcodes
``mode=1``, ``kp=1.5``, ``kd=0.1`` -- keep it as the fallback if the direct publisher ever
mismatches the firmware. Exactly one of the two may publish to a hand: in direct mode the
policy must NOT pass ``hand_pose`` to ``env.step`` (the C++ hand writer thread re-publishes
its last buffered command forever once it has one).

Both paths run inside the deploy process, sharing the single in-process CycloneDDS domain the
Unitree C++ controller already created on the robot interface (domain 0); this joins that
domain rather than creating a second one.
"""

from __future__ import annotations

import atexit
import logging
import time

import numpy as np

logger = logging.getLogger(__name__)

NUM_MOTORS = 7
# Dex3 per-hand motor order (BOTH hands). Note middle comes BEFORE index.
MOTOR_NAMES = ("thumb_0", "thumb_1", "thumb_2", "middle_0", "middle_1", "index_0", "index_1")

LEFT_CMD_TOPIC = "rt/dex3/left/cmd"
RIGHT_CMD_TOPIC = "rt/dex3/right/cmd"
LEFT_STATE_TOPIC = "rt/dex3/left/state"
RIGHT_STATE_TOPIC = "rt/dex3/right/state"

# Unitree Dex3-1 joint limits (rad), left hand in motor order; the right hand is mirrored.
LEFT_LIMITS = np.array(
    [
        [-1.0472, 1.0472],  # thumb_0 (opposition)
        [-0.7243, 1.0472],  # thumb_1
        [0.0, 1.7453],  # thumb_2
        [-1.5708, 0.0],  # middle_0
        [-1.7453, 0.0],  # middle_1
        [-1.5708, 0.0],  # index_0
        [-1.7453, 0.0],  # index_1
    ],
    dtype=np.float32,
)
RIGHT_LIMITS = np.stack([-LEFT_LIMITS[:, 1], -LEFT_LIMITS[:, 0]], axis=1).astype(np.float32)

# Thermal position-error budget (see the module docstring).
GUARD_TEMP_LO_C = 55.0
GUARD_TEMP_HI_C = 75.0
GUARD_CAP_COLD_RAD = 0.80
GUARD_CAP_HOT_RAD = 0.05


def thermal_error_cap(temp_c: float) -> float:
    """Position-error budget (rad) allowed at motor temperature ``temp_c``."""
    a = float(np.clip((temp_c - GUARD_TEMP_LO_C) / (GUARD_TEMP_HI_C - GUARD_TEMP_LO_C), 0.0, 1.0))
    return GUARD_CAP_COLD_RAD + a * (GUARD_CAP_HOT_RAD - GUARD_CAP_COLD_RAD)


def ris_mode(motor_id: int, status: int = 1, timeout: int = 0) -> int:
    """RIS-packed Dex3 command ``mode`` byte. ``status=1`` (enabled) gives 0x10..0x16."""
    return (motor_id & 0x0F) | ((status & 0x07) << 4) | ((timeout & 0x01) << 7)


class Dex3Grip:
    """Latched per-hand grip with a ramped close, a thermal stall guard and a relax on exit.

    Call :meth:`update` once per control step with the two trigger flags. It returns the
    ``[2, 7]`` target array to hand to ``env.step`` in ``cmd_path="env"``, or ``None`` in
    ``cmd_path="direct"`` (the command has already been published from here).
    """

    def __init__(
        self,
        *,
        left_open,
        right_open,
        left_closed,
        right_closed,
        close_s: float = 1.5,
        open_s: float = 0.75,
        kp: float = 2.0,
        kd: float = 0.1,
        cmd_path: str = "direct",
        use_feedback: bool = True,
        thermal_guard: bool = True,
        state_timeout_s: float = 0.25,
        domain: int = 0,
        net_if: str | None = None,
        log_every: int = 50,
    ) -> None:
        limits = np.stack([LEFT_LIMITS, RIGHT_LIMITS], axis=0)  # [2, 7, 2]
        self._open = self._clamp_to_limits(
            np.stack([np.asarray(left_open, np.float32), np.asarray(right_open, np.float32)]), limits, "open"
        )
        self._closed = self._clamp_to_limits(
            np.stack([np.asarray(left_closed, np.float32), np.asarray(right_closed, np.float32)]), limits, "closed"
        )
        self._close_s = max(float(close_s), 1e-3)
        self._open_s = max(float(open_s), 1e-3)
        self._kp = float(kp)
        self._kd = float(kd)
        self._cmd_path = cmd_path if cmd_path in ("direct", "env") else "direct"
        self._use_feedback = bool(use_feedback)
        self._guard = bool(thermal_guard)
        self._state_timeout_s = float(state_timeout_s)
        self._domain = int(domain)
        self._net_if = net_if
        self._log_every = int(log_every)

        # Per-hand ramp state (0 = left, 1 = right).
        self._closing = [False, False]
        self._from_q = self._open.copy()
        self._ramp_t = [self._open_s, self._open_s]  # start settled on the open preset
        self._ramp_dur = [self._open_s, self._open_s]
        self._last_cmd = self._open.copy()
        self._last_update_t: float | None = None
        self._steps = 0
        self._stale_warned = [False, False]
        self._ever_seen = [False, False]
        self._no_feedback_warned = [False, False]
        self._fault_warned = [False, False]
        self._relaxed = False

        # DDS handles, created lazily on the first update (by then the Unitree controller has
        # created the in-process domain on the robot interface).
        self._dds_ready = False
        # Keep every DDS entity alive on the instance: a garbage-collected participant deletes
        # its readers/writers with it.
        self._domain_handle = None
        self._participant = None
        self._topics: list = []
        self._readers: list = [None, None]
        self._writers: list = [None, None]
        self._hand_cmd_type = None
        self._motor_cmd_type = None
        self._state = [None, None]  # (msg, monotonic_recv_time) per hand
        atexit.register(self.relax)

    # -- setup ---------------------------------------------------------------------------
    @staticmethod
    def _clamp_to_limits(q: np.ndarray, limits: np.ndarray, what: str) -> np.ndarray:
        clamped = np.clip(q, limits[..., 0], limits[..., 1]).astype(np.float32)
        if not np.allclose(clamped, q, atol=1e-4):
            for h, side in enumerate(("left", "right")):
                bad = np.nonzero(np.abs(clamped[h] - q[h]) > 1e-4)[0]
                for i in bad:
                    logger.warning(
                        f"[Dex3Grip] {side} {what} target {MOTOR_NAMES[i]}={q[h, i]:.3f} rad is outside the "
                        f"Dex3 limit [{limits[h, i, 0]:.3f}, {limits[h, i, 1]:.3f}] -- clamped to {clamped[h, i]:.3f}."
                    )
        return clamped

    def _create_domain_if_absent(self) -> None:
        """Bind the domain to the robot interface if nobody created it in this process yet.

        The Unitree C++ controller normally gets there first (``ChannelFactory::Init(0, net_if)``),
        and CycloneDDS refuses a second ``dds_create_domain`` for the same id -- that refusal is
        the expected case and simply means we join the existing, already-bound domain.
        """
        if not self._net_if:
            return
        try:
            from cyclonedds.domain import Domain  # noqa: PLC0415
            from unitree_sdk2py.core.channel_config import ChannelConfigHasInterface  # noqa: PLC0415

            self._domain_handle = Domain(self._domain, ChannelConfigHasInterface.replace("$__IF_NAME__$", self._net_if))
            logger.info(f"[Dex3Grip] created DDS domain {self._domain} on '{self._net_if}' (no Unitree domain found).")
        except Exception:
            pass  # already created by the Unitree controller -- join it

    def _ensure_dds(self) -> None:
        """Join the in-process DDS domain and create the state readers (+ command writers)."""
        if self._dds_ready:
            return
        self._dds_ready = True  # one attempt; failures degrade instead of retrying every step
        if not self._use_feedback and self._cmd_path == "env":
            return
        try:
            from cyclonedds.domain import DomainParticipant  # noqa: PLC0415
            from cyclonedds.pub import DataWriter  # noqa: PLC0415
            from cyclonedds.sub import DataReader  # noqa: PLC0415
            from cyclonedds.topic import Topic  # noqa: PLC0415
            from unitree_sdk2py.idl.unitree_hg.msg.dds_ import HandCmd_, HandState_, MotorCmd_  # noqa: PLC0415
        except Exception as exc:  # pragma: no cover - hardware-only path
            logger.error(f"[Dex3Grip] DDS imports failed ({exc!r}): no hand feedback, falling back to the env path.")
            self._use_feedback = False
            self._cmd_path = "env"
            return
        try:
            self._create_domain_if_absent()
            participant = DomainParticipant(self._domain)
            self._participant = participant
            if self._use_feedback:
                for h, name in enumerate((LEFT_STATE_TOPIC, RIGHT_STATE_TOPIC)):
                    topic = Topic(participant, name, HandState_)
                    self._topics.append(topic)
                    self._readers[h] = DataReader(participant, topic)
            if self._cmd_path == "direct":
                self._hand_cmd_type = HandCmd_
                self._motor_cmd_type = MotorCmd_
                for h, name in enumerate((LEFT_CMD_TOPIC, RIGHT_CMD_TOPIC)):
                    topic = Topic(participant, name, HandCmd_)
                    self._topics.append(topic)
                    self._writers[h] = DataWriter(participant, topic)
        except Exception as exc:  # pragma: no cover - hardware-only path
            logger.error(
                f"[Dex3Grip] DDS setup failed ({exc!r}): no hand feedback / no direct publisher, "
                "falling back to the env command path (fixed kp=1.5, no thermal guard)."
            )
            self._use_feedback = False
            self._cmd_path = "env"
            self._readers = [None, None]
            self._writers = [None, None]
            return
        logger.info(
            f"[Dex3Grip] cmd_path={self._cmd_path} (kp={self._kp}, kd={self._kd}), "
            f"feedback={'on' if self._use_feedback else 'off'}, guard={'on' if self._guard else 'off'}, "
            f"close={self._close_s:.2f}s open={self._open_s:.2f}s"
        )

    # -- feedback ------------------------------------------------------------------------
    def _poll_state(self, hand: int) -> None:
        reader = self._readers[hand]
        if reader is None:
            return
        try:
            samples = reader.take(N=8)
        except Exception as exc:  # pragma: no cover - hardware-only path
            logger.debug(f"[Dex3Grip] hand-state take failed: {exc!r}")
            return
        if not samples:
            return
        msg = samples[-1]
        if getattr(msg, "motor_state", None) is None or len(msg.motor_state) < NUM_MOTORS:
            return
        self._state[hand] = (msg, time.monotonic())

    def _fresh_state(self, hand: int):
        entry = self._state[hand]
        if entry is None:
            return None
        msg, t = entry
        if (time.monotonic() - t) > self._state_timeout_s:
            return None
        return msg

    @staticmethod
    def _measured_q(msg) -> np.ndarray:
        q = np.array([float(msg.motor_state[i].q) for i in range(NUM_MOTORS)], dtype=np.float32)
        return q if np.all(np.isfinite(q)) else None  # type: ignore[return-value]

    @staticmethod
    def _caps(msg) -> np.ndarray:
        temps = np.array(
            [
                max(int(msg.motor_state[i].temperature[0]), int(msg.motor_state[i].temperature[1]))
                for i in range(NUM_MOTORS)
            ],
            dtype=np.float32,
        )
        return np.array([thermal_error_cap(t) for t in temps], dtype=np.float32)

    def _warn_faults(self, hand: int, msg) -> None:
        faulted = [MOTOR_NAMES[i] for i in range(NUM_MOTORS) if int(msg.motor_state[i].motorstate) != 0]
        if faulted and not self._fault_warned[hand]:
            self._fault_warned[hand] = True
            side = "left" if hand == 0 else "right"
            logger.error(
                f"[Dex3Grip] {side} hand motor fault (motorstate != 0) on {faulted} -- a latched over-temperature "
                "cutout needs a hand POWER CYCLE; the grip on that side is gone until then."
            )
        elif not faulted:
            self._fault_warned[hand] = False

    # -- control -------------------------------------------------------------------------
    def update(self, left_close: bool, right_close: bool):
        """Advance both ramps one control step and command the hands.

        Returns the ``[2, 7]`` target array in ``cmd_path="env"``, else ``None``.
        """
        self._ensure_dds()
        self._relaxed = False
        now = time.monotonic()
        dt = 0.0 if self._last_update_t is None else min(max(now - self._last_update_t, 0.0), 0.1)
        self._last_update_t = now

        cmd = np.empty((2, NUM_MOTORS), dtype=np.float32)
        for hand, want_close in enumerate((bool(left_close), bool(right_close))):
            self._poll_state(hand)
            msg = self._fresh_state(hand)
            meas = self._measured_q(msg) if msg is not None else None
            if msg is not None:
                self._warn_faults(hand, msg)
                self._ever_seen[hand] = True

            if want_close != self._closing[hand]:
                # Edge: re-seat the ramp on where the fingers ACTUALLY are (falling back to the
                # last command when blind), so a re-grip never jumps.
                self._closing[hand] = want_close
                self._from_q[hand] = meas if meas is not None else self._last_cmd[hand]
                self._ramp_t[hand] = 0.0
                self._ramp_dur[hand] = self._close_s if want_close else self._open_s

            # LOST feedback (a hand that was reporting and went quiet) freezes the ramp -- never
            # keep closing on a hand whose position is unknown. Feedback that NEVER arrived is a
            # different case: the state topic simply isn't there, so run the ramp open-loop (the
            # behaviour before this path existed) instead of refusing to grip at all.
            blind = self._use_feedback and meas is None and self._ever_seen[hand]
            self._warn_stale(hand, blind)
            if self._use_feedback and meas is None and not self._ever_seen[hand] and want_close:
                self._warn_no_feedback(hand)
            if blind:
                # Blind: hold the exact last command -- neither advancing the ramp nor dropping
                # the guard's cap (re-deriving the target here would undo it and re-stall).
                cmd[hand] = self._last_cmd[hand]
                continue

            self._ramp_t[hand] = min(self._ramp_t[hand] + dt, self._ramp_dur[hand])
            target = self._closed[hand] if self._closing[hand] else self._open[hand]
            a = self._ramp_t[hand] / self._ramp_dur[hand]
            desired = self._from_q[hand] + a * (target - self._from_q[hand])
            if self._guard and meas is not None:
                caps = self._caps(msg)
                desired = meas + np.clip(desired - meas, -caps, caps)
            cmd[hand] = desired

        self._last_cmd = cmd.copy()
        self._steps += 1
        self._maybe_log()
        if self._cmd_path == "direct":
            self._publish(cmd)
            return None
        return cmd

    def _warn_no_feedback(self, hand: int) -> None:
        if self._no_feedback_warned[hand]:
            return
        self._no_feedback_warned[hand] = True
        side = "left" if hand == 0 else "right"
        logger.warning(
            f"[Dex3Grip] no {side} hand state ever received on rt/dex3/{side}/state: gripping OPEN-LOOP "
            "(ramp from the last command, NO thermal guard). Check the hand is powered and on the "
            "robot interface -- a blocked finger can stall itself into a latched cutout without it."
        )

    def _warn_stale(self, hand: int, blind: bool) -> None:
        if blind and not self._stale_warned[hand]:
            self._stale_warned[hand] = True
            side = "left" if hand == 0 else "right"
            logger.warning(
                f"[Dex3Grip] {side} hand state missing/stale (> {self._state_timeout_s:.2f}s): FREEZING that "
                "ramp and holding the last command (no blind closing, no thermal guard)."
            )
        elif not blind and self._stale_warned[hand]:
            self._stale_warned[hand] = False
            logger.info(f"[Dex3Grip] {'left' if hand == 0 else 'right'} hand state recovered.")

    def _maybe_log(self) -> None:
        if self._log_every <= 0 or (self._steps % self._log_every) != 0:
            return
        if not (self._closing[0] or self._closing[1]):
            return
        parts = []
        for hand, side in enumerate(("L", "R")):
            msg = self._fresh_state(hand)
            if msg is None:
                parts.append(f"{side}: {'closing' if self._closing[hand] else 'open'} (no state)")
                continue
            meas = self._measured_q(msg)
            err = float(np.max(np.abs(self._last_cmd[hand] - meas))) if meas is not None else float("nan")
            hot = max(int(t) for i in range(NUM_MOTORS) for t in msg.motor_state[i].temperature)
            parts.append(
                f"{side}: a={self._ramp_t[hand] / self._ramp_dur[hand]:.2f} max|q_err|={err:.3f} rad Tmax={hot}C"
            )
        logger.info(f"[Dex3Grip] {' | '.join(parts)}")

    # -- publishing ----------------------------------------------------------------------
    def _build_cmd(self, q: np.ndarray, kp: float, kd: float):
        motors = [
            self._motor_cmd_type(mode=ris_mode(i), q=float(q[i]), dq=0.0, tau=0.0, kp=kp, kd=kd, reserve=0)
            for i in range(NUM_MOTORS)
        ]
        return self._hand_cmd_type(motor_cmd=motors, reserve=[0, 0, 0, 0])

    def _publish(self, cmd: np.ndarray) -> None:
        for hand in range(2):
            writer = self._writers[hand]
            if writer is None:
                continue
            try:
                writer.write(self._build_cmd(cmd[hand], self._kp, self._kd))
            except Exception as exc:  # pragma: no cover - hardware-only path
                logger.error(f"[Dex3Grip] hand command publish failed ({'left' if hand == 0 else 'right'}): {exc!r}")

    def relax(self) -> None:
        """Zero the finger gains so the hands go limp. Idempotent; runs on process exit.

        Relaxing is NOT the same as commanding the open pose: with zero kp/kd the fingers
        stop holding anything at all. Only the direct command path can do it (the C++ writer's
        gains are fixed), so the env path opens the fingers instead.
        """
        if self._relaxed:
            return
        self._relaxed = True
        if self._cmd_path == "direct" and self._writers[0] is not None:
            zeros = np.zeros(NUM_MOTORS, dtype=np.float32)
            for _ in range(3):  # a few repeats so one lands before the process tears DDS down
                for hand in range(2):
                    writer = self._writers[hand]
                    if writer is None:
                        continue
                    try:
                        writer.write(self._build_cmd(zeros, 0.0, 0.0))
                    except Exception as exc:  # pragma: no cover - hardware-only path
                        logger.error(f"[Dex3Grip] relax publish failed: {exc!r}")
                time.sleep(0.01)
            logger.info("[Dex3Grip] hands relaxed (zero finger gains).")
