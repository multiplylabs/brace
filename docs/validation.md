# Validation

The public release uses the hosted student and both teachers plus a procedural standing fixture. It does not distribute the original motion library or a subset of it. Current public-release results are recorded in `manifests/public-release.json`.

## Public checkout checks

- The local suite passes 50 tests, including rich-observation/full-wrench contracts, history timestamps, input guards, checkpoint packaging and the procedural fixture.
- `release-check --require-public-artifacts` passes with public URLs and checksums for every runtime download. Full training-data distribution is checked separately and remains unavailable.
- All three pretrained models load strictly. Reconstructed training/inference recipes retain their 42 configuration-group fingerprints, action processing, observation order and histories.
- The procedural standing reference runs for 100 MuJoCo/ONNX steps with a combined force/moment command, finite actions/rewards, no resets or terminations, and maximum absolute action difference below 0.000001.
- Source checks reject credentials, machine-specific paths and private-repository links. Upstream licenses and source hashes remain available in the provenance manifests.

The checks run in a separate checkout using installed Linux/Python 3.11, PyTorch 2.7 and MuJoCo 3.9 dependencies. This is not a fresh Docker or GPU installation. The public workflow uses unauthenticated downloads and the procedural fixture; no private service credentials are required.

## Earlier numerical and training checks

The retained numerical records in `manifests/validation.json` and `manifests/wrench-audit.json` cover the previous runtime validation. Those checks include 19 pipeline cases, short teacher/student GPU training at one epoch and 64 transitions each, strict checkpoint loading, and 650 deployment simulation steps. The student training check used the newly trained teachers. Earlier recipe comparisons matched all 42 training/inference config groups after normalizing asset paths.

These historical checks used locally available training clips. Their data is not published here. Earlier four-clip diagnostics yielded approximately 50% exertion tracking success and substantial force error; compensation reached 100% on that small training subset. These observations do not establish held-out accuracy or paper-level reproduction, and the procedural standing fixture is not a replacement performance benchmark.

## Corrections retained

- Both teachers enforce rich observations and eight-frame history slices; the student retains 25-frame histories and all force/moment auxiliary channels.
- Constant-wrench mode gates reconstruct commands from the dial each step, gate both force and torque, and recover after a zero gate.
- Deployment supplies feasible commands, rotates torso moments into the actual heading frame, and supplies zero exertion commands during compensation.
- Deployment histories match the native ProtoMotions buffer timestamps and initialize processed-action history to zero.
- Required brace settings, finite input/output checks, stream-loss/stop latches and damping shutdown are retained. ONNX is checked against actual PyTorch inference inputs.
- Checkpoint resume, neutral initial brace tensors and percentage force reporting have regression coverage.

## Limits

Full-length retraining, held-out/terrain performance, distributed reproduction on the original GPU topology, fresh GPU/Docker installation and physical G1/PICO validation remain outstanding. The earlier CPU brace step averaged about 26 ms including MuJoCo physics, versus a 20 ms control period; functional execution does not establish real-time robot performance. Native binding builds do not establish a clean SDK installation or onboard ARM compatibility.

The exact original training data remains an external dependency with unverified redistribution rights. `release-check --require-public-training-data` deliberately reports this. The public model release, procedural fixture and code can be used without obtaining that original library; retraining the exact experiment requires authorized access to it.
