# Models and motion data

The student, rich-observation exertion teacher and rich-observation compensation teacher are public and ungated at [sudarshanharithas/BRACE](https://huggingface.co/sudarshanharithas/BRACE). The release includes original checkpoint/optimizer state, identical SafeTensors model weights, portable frozen configs, the student ONNX export and source. Model weights use Apache-2.0; source and robot assets retain the notices listed in `NOTICE`.

## Download and verify

From this checkout, download the public runtime artifacts without credentials:

```bash
python tools/fetch_artifacts.py
python -m brace_repro doctor --deep
python -m brace_repro sim2sim --steps 100 --output runs/public-smoke
```

`manifests/artifacts.json` pins each public runtime file's HTTPS URL, byte count and SHA-256. The downloader refuses mismatched existing files. Models install into `artifacts/student/` and `artifacts/teachers/{exert,comp}/`; each checkpoint must stay beside its frozen configs. The public Hub configs have portable paths, while the trained tensor values and original checkpoint state are preserved.

The Hub also supplies SafeTensors and model cards. To download everything from the model repository, use the optional Hub dependency:

```bash
pip install -e '.[hub]'
hf download sudarshanharithas/BRACE --local-dir artifacts/pretrained
```

The pinned model revision and public manifest are recorded in `configs/huggingface.json`.

## Procedural smoke fixture

The public `data/motions/smoke.pt` is a **procedurally generated static standing reference**, not a subset of the training library. Its generator reads only the bundled G1 robot definition and standing joint targets. It reads no recorded motion files. The Apache-2.0 fixture and its provenance are distributed alongside the models; the robot assets retain their BSD-3-Clause notice.

To regenerate it into a new location:

```bash
python tools/generate_smoke_motion.py --output /path/to/new/smoke.pt
```

It checks file loading, observation construction, control execution and ONNX parity. It does not demonstrate locomotion, contact-force accuracy, terrain generalization or paper-level performance. CI uses it only for functional checks.

## Full training library: external

The original packed training library is 26.65 GB and contains 58,028 clips. Its exact filename, size and SHA-256 remain in `manifests/training-data.json` so authorized users can verify their local copy. Redistribution permission has **not** been established; neither the full library nor the earlier four-clip training subset is published by this release.

Supply a compatible, appropriately licensed packed G1 MotionLib using `--motion /path/to/library.pt`, or place the exact authorized library at the default path described in `docs/training.md`. Different training data constitutes a new experiment. The full training data must contain the packed poses, velocities, DOF arrays, contacts and clip indexing required by ProtoMotions.

`release-check --require-public-artifacts` checks every published runtime artifact. It does not certify training-data rights or complete training reproduction. `doctor --deep --training-data` additionally checks the external local training library. `fetch_artifacts.py --include-training-motion` reports the missing distribution URL explicitly until that library has a verified redistribution license and a hosted release.

To audit full-training distribution separately, run `python -m brace_repro release-check --require-public-artifacts --require-public-training-data`. It deliberately fails until the external training data has verified redistribution rights and a public URL.
