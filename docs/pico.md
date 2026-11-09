# PICO interface and GMR retargeting

The live path reads a PICO full-body tracking stream through XRoboToolkit, converts Unity coordinates to the robot's z-up convention, retargets the human skeleton to the G1 with GMR, and serves robot poses to the trained policy over ZMQ. The bridge source is in [`deployment/pico/`](../deployment/pico/). The policy-side buffer, heading alignment, FK and button controls are in [`motion_sources.py`](../brace_deploy/motion_sources.py).

## PICO and host setup

Use a PICO headset with paired controllers and compatible leg trackers. Install the [XRoboToolkit PICO client](https://github.com/XR-Robotics/XRoboToolkit-Unity-Client/releases) and the [XRoboToolkit PC service](https://github.com/XR-Robotics/XRoboToolkit-PC-Service/releases) on the tracking workstation. Calibrate the floor/body tracking, enable full-body and controller streaming, and connect the client to the workstation's LAN address. Keep the headset and PC on a reachable network.

The GMR process uses a separate **Python 3.10** environment from the Python 3.11 policy runtime:

```bash
# Fetch sources from the repository root; this does not start any service.
python tools/fetch_deployment_dependencies.py --component pico
conda create -n brace-pico python=3.10 -y
conda activate brace-pico
pip install -r deployment/pico/requirements.txt
pip install -e external/GMR
```

The GMR and service commits are pinned in [`deployment-dependencies.json`](../configs/deployment-dependencies.json). GMR includes the `xrobot_to_g1.json` retargeting configuration and its G1 model. The retargeting model and the policy model use their own asset sets; the stream is remapped by joint name to the trained ONNX order.

## Build the callback-enabled XR binding

The bridge needs `register_frame_callback`, `clear_frame_callback` and `has_frame_callback`. The local patched binding source is included in [`vendor/XRoboToolkit-PC-Service-Pybind/`](../vendor/XRoboToolkit-PC-Service-Pybind/), with its MIT notice. Installing an unpatched upstream binding will not provide this bridge's callback contract.

Build the native client library from the pinned service source, then build the Python binding:

```bash
sudo apt-get install build-essential cmake qtbase5-dev libgl1 libegl1
cmake -S external/XRoboToolkit-PC-Service/RoboticsService/PXREARobotSDK \
  -B external/XRoboToolkit-PC-Service/RoboticsService/PXREARobotSDK/build \
  -DCMAKE_BUILD_TYPE=Release
cmake --build external/XRoboToolkit-PC-Service/RoboticsService/PXREARobotSDK/build -j2
export PXREA_SDK_LIBRARY="$PWD/external/XRoboToolkit-PC-Service/RoboticsService/PXREARobotSDK/build/libPXREARobotSDK.so"
pip install vendor/XRoboToolkit-PC-Service-Pybind
```

The pinned service also supplies native SDK libraries under `RoboticsService/SDK/`; an existing compatible host build can be selected with `PXREA_SDK_LIBRARY`. The binding wheel copies this shared library beside the extension and uses a relative runtime path. Native libraries must match the deployment CPU architecture. The source-build commands above are provided for reproducibility; the release's build check used the pinned upstream x86 SDK library, not a fresh build of the entire PC service.

Check retargeting and callback availability **without initializing the XR service**:

```bash
python tools/validate_pico.py --sdk
```

This converts a synthetic 24-joint skeleton and runs ten GMR solves. It does not validate real headset tracking quality. Start the XRoboToolkit PC service application separately before using the live bridge.

## Start the retargeting bridge

```bash
# In the brace-pico environment, from this repository:
BRACE_HUMAN_HEIGHT=1.7 bash scripts/teleop_pico.sh
```

Use the operator's measured height in meters. To identify a connected headset, run `python deployment/pico/list_teleop_devices.py` in the PICO environment; then pass `--device_serial <serial>` to the bridge if needed. Remain standing during the first ten retargeted frames while the bridge estimates the floor offset. Add `--visualize --vis_fps 5` for the retargeting viewer. The wrapper binds loopback addresses so the reference and controller traffic stay on the workstation by default.

| Channel | Bridge socket | Default address | Payload |
|---|---|---|---|
| Pose requests | PULL | `tcp://127.0.0.1:28701` | `start`, `need_frames`, future horizon |
| Pose replies | PUSH | `tcp://127.0.0.1:28702` | `frames`: root position, root quaternion **wxyz**, G1 joint positions |
| Controllers | PUSH | `tcp://127.0.0.1:28703` | Button states and tracking validity |

The bridge retargets the latest XR snapshot in a worker process, buffers timestamped poses, and interpolates requested chunks. It publishes controls at 50 Hz. The policy converts wxyz to its xyzw convention, remaps joints, computes body FK, aligns heading on stream start, and blends into the live reference. Its future buffer covers the checkpoint's 20-step horizon, so buffering adds latency. Reference smoothing can be enabled independently of policy output filtering.

Start the policy in a second terminal using the Python 3.11 deployment environment:

```bash
source .venv-deploy/bin/activate
python -m brace_deploy --onnx-path runs/student/compiled_models \
  --pose-source vr --enable-vr-pause \
  --ref-lowpass-alpha 0.5 --ref-max-dof-vel 4.0
```

This runs in MuJoCo. After simulation checks, use the corresponding [real-G1 command](sim2real.md#run-on-the-g1) with `scripts/deploy_g1.sh` and an explicit robot network interface. PICO **A** starts tracking, **B** gates the configured wrench, **X** returns to idle, optional **Y** holds the reference, and **A+B+X+Y** requests damping shutdown.

For a bridge on another host, explicitly set `--req_bind_addr`, `--rep_bind_addr`, and `--ctrl_bind_addr` to reachable interfaces and use `--vr-host <bridge-host>` on the policy. `BRACE_PICO_PORT` moves the bridge's contiguous port triple; use `--vr-base-port` on the policy to match. There is one consumer per stream: the PUSH/PULL protocol does not broadcast poses or controller buttons.

## Record a take and play it back

Stop the live policy consumer, leave the bridge running, and record in the Python 3.11 deployment environment:

```bash
bash scripts/record_pico.sh --onnx-path runs/student/compiled_models \
  --output data/motions/pico_take.pt
```

PICO **A** toggles recording on/off and saves the take. The recorder remaps joints and recovers the full G1 body pose using the policy's MJCF, then saves a resampled MotionPlayer clip. Check the clip in MuJoCo before real playback. Set `ROBOT_NET_IF` to the interface connected to your G1:

```bash
python -m brace_deploy --onnx-path runs/student/compiled_models \
  --motion-file data/motions/pico_take.pt

bash scripts/deploy_g1.sh --onnx-path runs/student/compiled_models \
  --motion-file data/motions/pico_take.pt --net-if "$ROBOT_NET_IF"
```

Do not run the recorder and a robot controller against the same bridge simultaneously: they would split pose and button messages.

## Replay without PICO hardware

The included replay server exercises the same wire protocol using a recorded clip:

```bash
# Terminal 1, deployment environment; simulation/testing only
python -m brace_deploy.replay --motion /path/to/g1_clip.pt
# Terminal 2
python -m brace_deploy --onnx-path runs/student/compiled_models --pose-source vr
```

The replay sends a synthetic A press automatically. Keep it separate from a real deployment session. `tools/validate_deployment.py` allocates its own loopback ports and tests this path with finite simulations. Headset disconnect detection and reference quality still need a physical PICO session.
