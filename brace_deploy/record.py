"""Record retargeted PICO poses as a MotionPlayer clip. A toggles recording; no robot connection."""

from __future__ import annotations

import argparse
import json
import logging
import os
import sys
import time
from pathlib import Path

import numpy as np
import yaml

logger = logging.getLogger("record_force_track_vr")

from .runtime import ROOT, configure

configure()

def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Record a VR-teleop trajectory into a MotionPlayer clip (A toggles record).",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument(
        "--onnx-path",
        type=Path,
        required=True,
        help="unified_pipeline.onnx or its compiled_models dir -- read for the ONNX joint order, "
        "body count, anchor and control rate so the recorded clip matches the deploy contract.",
    )
    p.add_argument(
        "--output",
        type=Path,
        required=True,
        help="Destination .pt (MotionPlayer cache). If it already exists a _2/_3/... suffix is "
        "added per take, so a session of A-toggles yields one file each.",
    )
    p.add_argument(
        "--mjcf-path",
        default=None,
        help="Override the FK MJCF (must match the ONNX body order). Default: the policy's "
        "mjcf/g1_holo_compat.xml, resolved under $PM_ASSET_ROOT.",
    )
    p.add_argument(
        "--vr-dataset-joint-names",
        nargs="*",
        default=None,
        help="Joint order the bridge streams dof_pos in (defaults to the ONNX joint order, exactly "
        "like the deploy). Only set this if your bridge streams a different order.",
    )
    # --- teleop bridge endpoints (mirror the deploy flags) ---
    p.add_argument("--vr-host", default=None, help="Host running the teleop bridge (default 127.0.0.1).")
    p.add_argument(
        "--vr-base-port",
        type=int,
        default=None,
        help="Base TCP port of the bridge (req/rep/ctrl = base/base+1/base+2; default 28701).",
    )
    p.add_argument("--req-addr", default=None, help="Override the request PUSH endpoint (else from --vr-host/base).")
    p.add_argument("--rep-addr", default=None, help="Override the reply PULL endpoint.")
    p.add_argument("--ctrl-addr", default=None, help="Override the button PULL endpoint.")
    p.add_argument(
        "--period-ms",
        type=float,
        default=None,
        help="Bridge request period in ms (default: the ONNX control_dt, i.e. 20 ms @ 50 Hz).",
    )
    return p.parse_args()


def _resolve_onnx(path: Path) -> Path:
    p = path.resolve()
    if p.is_dir():
        p = p / "unified_pipeline.onnx"
    if not p.with_suffix(".yaml").is_file():
        raise SystemExit(f"Missing deployment contract next to the ONNX: {p.with_suffix('.yaml')}")
    return p


def _resolve_asset_path(path: str) -> str:
    """Resolve an MJCF asset path (mirror of the force policy): absolute as-is, else under
    $PM_ASSET_ROOT, else the local ProtoMotions assets dir."""
    if os.path.isabs(path):
        return path
    for root in (os.environ.get("PM_ASSET_ROOT"), str(ROOT / "assets/robots/g1")):
        if root and os.path.isfile(os.path.join(root, path)):
            return os.path.join(root, path)
    return path


def _unique_path(path: Path) -> Path:
    """A non-clobbering variant of *path*: foo.pt -> foo.pt, foo_2.pt, foo_3.pt, ..."""
    if not path.exists():
        return path
    stem, suffix = path.stem, path.suffix
    i = 2
    while True:
        cand = path.with_name(f"{stem}_{i}{suffix}")
        if not cand.exists():
            return cand
        i += 1


class VRClipRecorder:
    """Bridge client that captures retargeted poses into a MotionPlayer cache clip.

    Speaks the same ZMQ protocol as ``VRStreamPlayer`` / ``record_teleop_retarget_zmq.py``
    (PUSH requests -> PULL replies of ``{root_pos, root_quat(wxyz), dof_pos}`` frames; PULL
    controller buttons), but instead of driving a robot it accumulates the raw frames while
    the operator is recording and FK-processes them into a clip at save time.
    """

    def __init__(self, args: argparse.Namespace):
        import zmq  # noqa: PLC0415
        from .fk import ForwardKinematics  # noqa: PLC0415
        from .motion_sources import remap_by_names  # noqa: PLC0415

        self._remap_by_names = remap_by_names

        onnx = _resolve_onnx(args.onnx_path)
        meta = yaml.safe_load(open(onnx.with_suffix(".yaml")))
        robot = meta["robot"]
        self._onnx_joint_names = list(robot["joint_names"])
        self._num_dofs = int(robot["num_dofs"])
        self._anchor_idx = int(robot["anchor_body_index"])
        self._anchor_name = robot.get("anchor_body_name")
        self._control_dt = float(meta["timing"]["control_dt"])
        # Joint order the bridge streams in -- defaults to the ONNX order (identity remap),
        # matching the deploy, which leaves vr_dataset_joint_names unset.
        self._dataset_joint_names = (
            list(args.vr_dataset_joint_names) if args.vr_dataset_joint_names else list(self._onnx_joint_names)
        )

        mjcf = args.mjcf_path or robot.get("mjcf_path") or "mjcf/g1_holo_compat.xml"
        mjcf = _resolve_asset_path(mjcf)
        self._fk = ForwardKinematics(mjcf)
        logger.info(
            "[recorder] ONNX=%s | %d dofs, anchor=%s[%d], %d FK bodies, control_dt=%.3f (%.0f Hz), mjcf=%s",
            onnx,
            self._num_dofs,
            self._anchor_name or "pelvis",
            self._anchor_idx,
            self._fk.num_bodies,
            self._control_dt,
            1.0 / self._control_dt,
            mjcf,
        )

        # Endpoints: explicit --*-addr wins, else derive from --vr-host/--vr-base-port (default
        # 127.0.0.1:28701/2/3), matching the deploy's --vr-host/--vr-base-port rewrite.
        host = args.vr_host or "127.0.0.1"
        base = args.vr_base_port if args.vr_base_port is not None else 28701
        req_addr = args.req_addr or f"tcp://{host}:{base}"
        rep_addr = args.rep_addr or f"tcp://{host}:{base + 1}"
        ctrl_addr = args.ctrl_addr or f"tcp://{host}:{base + 2}"

        self._period_s = (args.period_ms / 1000.0) if args.period_ms is not None else self._control_dt
        self._output = args.output.resolve()
        self._output.parent.mkdir(parents=True, exist_ok=True)

        ctx = zmq.Context.instance()
        self._zmq = zmq
        self._req = ctx.socket(zmq.PUSH)
        self._req.setsockopt(zmq.LINGER, 0)
        self._req.setsockopt(zmq.SNDHWM, 100)
        self._req.connect(req_addr)
        self._rep = ctx.socket(zmq.PULL)
        self._rep.setsockopt(zmq.LINGER, 0)
        self._rep.setsockopt(zmq.RCVHWM, 200)
        self._rep.connect(rep_addr)
        self._ctrl = ctx.socket(zmq.PULL)
        self._ctrl.setsockopt(zmq.LINGER, 0)
        self._ctrl.setsockopt(zmq.RCVHWM, 200)
        self._ctrl.connect(ctrl_addr)
        logger.info("[recorder] bridge req->%s rep<-%s ctrl<-%s", req_addr, rep_addr, ctrl_addr)

        # Raw capture buffers (processed to a clip at save): dataset-order dof, wxyz root quat, root pos.
        self._dof: list[np.ndarray] = []
        self._quat_wxyz: list[np.ndarray] = []
        self._root_pos: list[np.ndarray] = []
        self._recording = False
        self._pending_start = False
        self._prev_a = False
        self._latest_buttons: dict | None = None
        self._saves = 0

    # -- bridge I/O ---------------------------------------------------------
    def _drain_control(self) -> None:
        while True:
            try:
                raw = self._ctrl.recv_string(flags=self._zmq.NOBLOCK)
            except self._zmq.Again:
                break
            except Exception:
                break
            try:
                payload = json.loads(raw)
            except Exception:
                continue
            b = payload.get("controller_buttons")
            if isinstance(b, dict):
                self._latest_buttons = b

    def _parse_frame(self, frame: dict) -> tuple | None:
        """Validate + return ``(dof[dataset], root_quat_wxyz, root_pos)`` from a bridge frame."""
        try:
            root_pos = np.asarray(frame["root_pos"], dtype=np.float32).reshape(3)
            root_quat = np.asarray(frame["root_quat"], dtype=np.float32).reshape(4)  # wxyz
            dof = np.asarray(frame["dof_pos"], dtype=np.float32).reshape(-1)
        except Exception:
            return None
        if dof.shape[0] != len(self._dataset_joint_names):
            return None
        n = float(np.linalg.norm(root_quat))
        if not np.isfinite(n) or n < 1e-6:
            return None
        return dof, root_quat / n, root_pos

    def _drain_replies(self) -> None:
        latest = None
        while True:
            try:
                raw = self._rep.recv_string(flags=self._zmq.NOBLOCK)
            except self._zmq.Again:
                break
            except Exception:
                break
            latest = raw
        if latest is None or not self._recording:
            return
        try:
            payload = json.loads(latest)
        except Exception:
            return
        frames = payload.get("frames", [])
        if not isinstance(frames, list) or not frames:
            return
        parsed = self._parse_frame(frames[-1])  # newest retargeted pose
        if parsed is None:
            return
        dof, quat_wxyz, root_pos = parsed
        self._dof.append(dof)
        self._quat_wxyz.append(quat_wxyz)
        self._root_pos.append(root_pos)

    def _request(self) -> None:
        req = {"start": bool(self._pending_start), "t_req_ms": int(time.time() * 1000)}
        try:
            self._req.send_string(json.dumps(req), flags=self._zmq.NOBLOCK)
            self._pending_start = False
        except self._zmq.Again:
            pass

    # -- recording lifecycle -----------------------------------------------
    def _start_take(self) -> None:
        self._dof.clear()
        self._quat_wxyz.clear()
        self._root_pos.clear()
        self._recording = True
        self._pending_start = True  # tell the bridge to (re)align a fresh session
        print("[recorder] *** RECORDING *** (press A again to stop & save)", flush=True)

    def _stop_take(self) -> None:
        self._recording = False
        self._pending_start = False
        n = len(self._dof)
        if n < 2:
            print(f"[recorder] stopped -- only {n} frame(s) captured, nothing saved.", flush=True)
            return
        out = _unique_path(self._output)
        self._save_clip(out)
        self._saves += 1
        print(
            f"[recorder] STOPPED & SAVED {n} frames ({n * self._control_dt:.1f}s @ "
            f"{1.0 / self._control_dt:.0f} Hz) -> {out}",
            flush=True,
        )
        print(
            "[recorder] hold the LAST pose ("
            f"frame {n - 1}) while exerting force with:\n"
            f"    HAND_FORCE_DEBUG=30 HOLD_LAST=1 FORCE_R=8,0,0 \\\n"
            f"        bash scripts/deploy_g1.sh \\\n"
            f"            --onnx-path <compiled_models> --motion-file {out} --net-if <nic>",
            flush=True,
        )

    def _save_clip(self, out: Path) -> None:
        """FK-process the raw capture into a MotionPlayer cache .pt (same fields walking_data.pt has)."""
        import torch  # noqa: PLC0415

        dof_ds = np.stack(self._dof, axis=0).astype(np.float32)  # [T, ndof_dataset]
        quat_wxyz = np.stack(self._quat_wxyz, axis=0).astype(np.float32)  # [T, 4] wxyz
        root_pos = np.stack(self._root_pos, axis=0).astype(np.float32)  # [T, 3]

        # Remap dataset -> ONNX joint order (identity when the bridge already streams ONNX order).
        dof_pos = self._remap_by_names(dof_ds, self._dataset_joint_names, self._onnx_joint_names)  # [T, ndof]
        t = dof_pos.shape[0]
        # Finite-difference velocity (first frame 0), exactly like the live VR source.
        dof_vel = np.zeros_like(dof_pos)
        dof_vel[1:] = (dof_pos[1:] - dof_pos[:-1]) / self._control_dt
        # wxyz -> xyzw for FK (mirror of VRStreamPlayer._parse_frame).
        quat_xyzw = quat_wxyz[:, [1, 2, 3, 0]]

        nb = self._fk.num_bodies
        body_rot = np.zeros((t, nb, 4), dtype=np.float32)
        body_pos = np.zeros((t, nb, 3), dtype=np.float32)
        for i in range(t):
            body_rot[i] = self._fk.body_rotations(quat_xyzw[i], dof_pos[i])
            body_pos[i] = self._fk.body_positions(quat_xyzw[i], dof_pos[i], root_pos[i])

        cache = {
            "dof_pos": dof_pos.astype(np.float32),
            "dof_vel": dof_vel.astype(np.float32),
            "body_rot": body_rot,
            "body_pos": body_pos,
            # body_vel / body_ang_vel are not consumed by the clip source but the cache loader
            # requires the keys; the mimic obs uses dof/anchor, so zeros are harmless here.
            "body_vel": np.zeros((t, nb, 3), dtype=np.float32),
            "body_ang_vel": np.zeros((t, nb, 3), dtype=np.float32),
            "control_dt": float(self._control_dt),
            "num_frames": int(t),
        }
        torch.save(cache, str(out))

    def run(self) -> int:
        print(
            "[recorder] ready. Wear the PICO and press A (right_key_one) to START recording; "
            "press A again to STOP & save. Ctrl-C to quit.",
            flush=True,
        )
        next_send = time.monotonic()
        try:
            while True:
                self._drain_control()
                if self._latest_buttons is not None:
                    a = bool(self._latest_buttons.get("right_key_one", False))
                    if a and not self._prev_a:  # rising edge = toggle
                        if not self._recording:
                            self._start_take()
                        else:
                            self._stop_take()
                    self._prev_a = a

                now = time.monotonic()
                if now >= next_send:
                    self._request()
                    next_send += self._period_s
                    if next_send < now - self._period_s:  # fell behind; resync
                        next_send = now + self._period_s

                self._drain_replies()
                time.sleep(0.001)
        except KeyboardInterrupt:
            if self._recording:
                print("\n[recorder] Ctrl-C while recording -- saving the in-progress take.", flush=True)
                self._stop_take()
            print(f"[recorder] done ({self._saves} clip(s) saved).", flush=True)
        finally:
            for s in (self._req, self._rep, self._ctrl):
                try:
                    s.close(0)
                except Exception:
                    pass
        return 0


def main() -> int:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    return VRClipRecorder(_parse_args()).run()


if __name__ == "__main__":
    raise SystemExit(main())
