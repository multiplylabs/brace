# BRACE deployment snapshot

Source: [HansZ8/RoboJuDo](https://github.com/HansZ8/RoboJuDo), local HEAD `ed7601fec766070bcd8de0b302b305a5aa73b06c`, plus the existing local changes recorded in `manifests/deployment-source.json`. License: CC-BY-4.0, retained in `LICENSE`. The ProtoMotions utility files retain their Apache-2.0 headers.

This source subset includes the Python runtime and `packages/unitree_cpp` source. Unrelated pretrained policies, robot assets, logs, binaries, build outputs and SDK checkouts are excluded. BRACE configures the G1 environment and FK from its included robot assets.

Imported local changes expose motor `tau_est`, adapt torque values into policy joint order, and guard the initial zero-norm IMU quaternion. The imported local `g1_cfg.py` settings are retained; BRACE registers its own deployment config explicitly.

Release changes add headless MuJoCo execution, handle shutdown before another command, during preparation, and on initialization failures, and update the native package's scikit-build-core configuration for current build tooling. Runtime policy and GMR/XR bridge integration live in `brace_deploy/` and `deployment/pico/`.

Trailing whitespace in the imported sources was normalized for the release.

The MuJoCo viewer constructor uses the published mujoco-python-viewer API; a host-only callback-disabling argument was removed.
