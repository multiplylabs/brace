# G1 deployment and sim2real

BRACE's deployment runtime is included in [`brace_deploy/`](../brace_deploy/). It runs the exported **student** checkpoint with either a recorded G1 motion or a live PICO/GMR reference. RoboJuDo provides the robot state, joint adapters, preparation ramp, PD command transport, remote controls, and damping shutdown. The live reference receiver and BRACE goal estimator run in the same policy process in simulation and on hardware.

## Install the deployment environment

Use Linux and Python 3.11 in a dedicated environment. From this repository:

```bash
python3.11 -m venv .venv-deploy
source .venv-deploy/bin/activate
pip install -e '.[sim,export,deploy]'
pip install --no-deps -e vendor/ProtoMotions
```

The RoboJuDo snapshot is bundled and selected by the BRACE runtime; another RoboJuDo checkout is unnecessary. Its CC-BY-4.0 license and the Apache-2.0 notices on ProtoMotions utilities are retained. The native `unitree_cpp` source is also included, rather than shipping a machine-specific compiled extension.

## Export and check the trained policy

```bash
python -m brace_repro export --checkpoint runs/student/last.ckpt \
  --output runs/student/compiled_models

python -m brace_deploy --check \
  --onnx-path runs/student/compiled_models \
  --motion-file /path/to/g1_clip.pt
```

Keep `unified_pipeline.onnx` and `unified_pipeline.yaml` together. BRACE also requires the checkpoint's `resolved_configs_inference.yaml` to reproduce its brace/IK constants. By default it looks one directory above `compiled_models`; use `--resolved-config /path/to/resolved_configs_inference.yaml` when moving the export elsewhere. Missing brace configuration, mismatched model joint/body order, and invalid actuator metadata stop initialization.

`--check` loads the ONNX, reference source, robot model, and required goal estimator and executes one inference on a synthetic standing state without opening a robot driver. It also works with `--pose-source vr` before a headset is connected. The student keeps its 25-frame observation/action histories and per-episode flow noise. The privileged terrain/wrench encoders used during teacher training are unnecessary for student deployment.

Histories exclude the current state, matching ProtoMotions' native buffer timestamps; processed-action history starts at zero on reset. The student observes the feasible commands produced by the brace estimator. Exertion moments are converted from full torso coordinates into the actual torso's heading frame for the student input. Compensation receives zero exertion commands and uses the unmodified motion reference.

## Recorded-motion simulation

```bash
python -m brace_deploy --onnx-path runs/student/compiled_models \
  --motion-file /path/to/g1_clip.pt --headless --max-steps 300
```

Omit `--headless` for the MuJoCo viewer and keyboard controls. Install the optional `mujoco-python-viewer` dependency included in `.[deploy]`. The recorded source accepts a single `.motion`, packed MotionLib `.pt` with `--motion-index`, or a resampled MotionPlayer cache (including a PICO recording).

`--task-mode exert` uses the checkpoint's online whole-body brace goal. `--task-mode comp` feeds the original reference and compensation mode. A simulation force dial exercises conditioning and adaptation; this RoboJuDo simulation does not create an external contact load. Use the [evaluation pipeline](evaluation.md) for measured wrench fidelity.

## Install the Unitree transport

Fetch the exact SDK source revisions recorded in [`deployment-dependencies.json`](../configs/deployment-dependencies.json):

```bash
python tools/fetch_deployment_dependencies.py --component unitree
sudo apt-get install build-essential cmake
cmake -S external/unitree_sdk2 -B external/unitree_sdk2/build -DBUILD_EXAMPLES=OFF
cmake --build external/unitree_sdk2/build -j2
sudo cmake --install external/unitree_sdk2/build
sudo ldconfig
pip install vendor/RoboJuDo/packages/unitree_cpp
```

The C++ extension needs the Unitree SDK2 and its Cyclone DDS libraries/headers installed in `/usr/local` (or an equivalent CMake search prefix). Follow the [Unitree SDK2 build instructions](https://github.com/unitreerobotics/unitree_sdk2) for the host architecture. Build the extension on the deployment host; an x86 wheel does not work on the G1's ARM computer.

For the alternative Python transport, install `external/unitree_sdk2_python` and select `--unitree-backend sdk2py`. The recommended path is `unitree_cpp`. Optional Dex3 direct control also requires the Python SDK and its Cyclone DDS Python binding; see the [SDK's installation instructions](https://github.com/unitreerobotics/unitree_sdk2_python).

## Run on the G1

Connect the deployment host to the robot, identify its Ethernet interface, and bring the G1 to the supported low-level/debug control state using the robot's operating instructions. Perform the initial joint-order, pelvis IMU, gains, remote-stop, and default-pose checks while supported on a gantry. Confirm the same reference/checkpoint in simulation first.

Set `ROBOT_NET_IF` to the interface connected to your G1 (for example, `export ROBOT_NET_IF=eth0`). The launcher requires it explicitly.

Recorded-motion playback:

```bash
bash scripts/deploy_g1.sh --onnx-path runs/student/compiled_models \
  --motion-file /path/to/g1_clip.pt --net-if "$ROBOT_NET_IF"
```

Live retargeted PICO motion, after starting the bridge in [PICO setup](pico.md):

```bash
bash scripts/deploy_g1.sh --onnx-path runs/student/compiled_models \
  --pose-source vr --task-mode exert --enable-vr-pause \
  --ref-lowpass-alpha 0.5 --ref-max-dof-vel 4.0 \
  --net-if "$ROBOT_NET_IF"
```

The real configuration uses the existing 3-second default-pose ramp and 5-second policy blend. Keep force/moment dials at zero for bring-up. Per-hand commands can then be provided explicitly, for example `--hand-force-xyz-left=3,0,0 --hand-force-xyz-right=3,0,0`. Forces are per hand in newtons in the torso-heading frame; moments are in N·m in the full reference torso frame, matching training. Use `--hand-torque-xyz-left` and `--hand-torque-xyz-right` for moments. Confirm signs at low magnitude against the actual contact before increasing commands.

An optional `--idle-motion-file /path/to/standing.pt --idle-frame-start 0 --idle-frame-end 0` supplies the idle reference. Without it, the VR source seeds its held reference from the initial robot pose. This does not guarantee balance for an arbitrary initial pose.

| Input | Action |
|---|---|
| PICO A | Start/restart live tracking and align heading |
| PICO X | Stop live tracking and return to the idle reference |
| Hold PICO B | Apply the configured force/moment dials; release clears them |
| PICO Y with `--enable-vr-pause` | Hold the current reference; press again to re-anchor and resume |
| PICO A+B+X+Y | Latch a damping shutdown |
| Unitree remote A / keyboard Esc | Damping shutdown |
| Index triggers with `--enable-dex3-hands` | Close the respective Dex3 hand; release opens it |

Clip mode applies its configured dial continuously. Add `--clip-force-keyboard` to gate it with the H key instead. `--hold-last` holds the final clip frame. These controls affect the reference and force command; they are separate from the robot's physical emergency stop.

The receiver stops on stale pose/control streams while live tracking is active (0.5-second watchdog), on a bridge-reported tracking loss, or on the PICO stop chord. Shutdown and exceptions use the transport's damping path. Dex3 control is off by default; its existing ramp, feedback timeout, and temperature guard are preserved in [`dex3_grip.py`](../brace_deploy/dex3_grip.py).

## Optional motor-torque force estimate

The student does not need measured hand forces. An optional MCC adapter estimates external forces from motor `tau_est` and the hand Jacobians for diagnostics or compatible force-observation policies:

```bash
python tools/fetch_deployment_dependencies.py --component mcc
pip install -e external/minimalist_compliance_control
bash scripts/deploy_g1.sh --onnx-path runs/student/compiled_models \
  --pose-source vr --net-if "$ROBOT_NET_IF" \
  --enable-mcc --mcc-root "$PWD/external/minimalist_compliance_control"
```

Calibrate payload mass/COM, tare and force sign for the actual end effector. This is a model-based estimate, not a calibrated force sensor. Requesting MCC with missing dependencies fails initialization. The local RoboJuDo changes that expose and reorder `tau_est` are included and recorded in the deployment provenance manifest.

## Validation and timing limits

```bash
python tools/validate_deployment.py
pytest tests/test_deployment.py
```

The finite integration check loads the actual trained student, executes recorded exertion/compensation and a loopback PICO-protocol replay through MuJoCo, and writes `runs/deployment-validation.json`. It never opens Unitree or XR devices. Regression tests cover stale streams, queued stop chords, invalid VR values, missing brace configuration, and clearing cached brace goals.

The policy/transport contract targets 50 Hz (20 ms). The initial CPU check measured roughly 26 ms per step with online force-brace IK **including MuJoCo physics**, so it does not establish a real-time hardware rate. Profile inference plus reference adaptation and DDS on the actual deployment computer. Full PICO tracking, physical G1 execution, load-cell force accuracy, onboard ARM timing, and emergency-stop behavior on hardware remain to be verified for this release. Native x86 builds and synthetic GMR checks are recorded in [validation](validation.md).
