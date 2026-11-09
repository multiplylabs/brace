#!/usr/bin/env bash
# Separate Python 3.10 GMR / XRoboToolkit environment; no robot driver is opened.
set -euo pipefail
BRACE_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
BRACE_PICO_PYTHON="${BRACE_PICO_PYTHON:-python3}"
BRACE_PICO_PORT="${BRACE_PICO_PORT:-28701}"
exec "${BRACE_PICO_PYTHON}" "${BRACE_ROOT}/deployment/pico/xrobot_teleop_to_pose_zmq_server.py" \
  --robot unitree_g1 --actual_human_height "${BRACE_HUMAN_HEIGHT:-1.6}" \
  --ctrl_fps 50 --lookback_ms 25 --retarget_buffer_window_s 0.5 --log_interval_s 1 \
  --req_bind_addr "tcp://127.0.0.1:${BRACE_PICO_PORT}" \
  --rep_bind_addr "tcp://127.0.0.1:$((BRACE_PICO_PORT + 1))" \
  --ctrl_bind_addr "tcp://127.0.0.1:$((BRACE_PICO_PORT + 2))" \
  --min_link_height 0.0 --min_link_height_align_strategy startup_fixed \
  --min_link_height_bootstrap_frames 10 "$@"
