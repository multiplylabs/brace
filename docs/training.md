# Train BRACE teachers and student

The release contains all three training stages. Both teachers use **rich_obs**. Teacher training starts from the included Python recipes and local motion data; pretrained teacher weights are optional. The student consumes the two teacher checkpoints you select.

## Environment and data

Use Linux x86_64, Python 3.11, an NVIDIA GPU, Isaac Sim 5.1.0, and IsaacLab 2.3.0. From the repository root, the GPU setup is:

```bash
python3.11 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install 'isaacsim[all,extscache]==5.1.0' --extra-index-url https://pypi.nvidia.com
pip install torch==2.7.0 torchvision==0.22.0 --index-url https://download.pytorch.org/whl/cu128
git clone --depth 1 --branch v2.3.0 https://github.com/isaac-sim/IsaacLab.git /path/to/IsaacLab
/path/to/IsaacLab/isaaclab.sh --install none
pip install -r requirements.lock
pip install --no-deps -e . -e vendor/ProtoMotions
```

Choose an external installation directory in place of `/path/to/IsaacLab`. These pins follow the [IsaacLab installation guide](https://isaac-sim.github.io/IsaacLab/v2.3.0/source/setup/installation/pip_installation.html) and [Isaac Sim Python installation](https://docs.isaacsim.omniverse.nvidia.com/5.1.0/installation/install_python.html). Complete NVIDIA's first-run setup in that environment. The included Dockerfile offers an alternative installation recipe; its build has not been validated.

If you already have this stack installed, use its interpreter. Pass `--python /path/to/isaaclab/python` to any script, or set `BRACE_PYTHON` to the interpreter used to launch the CLI.

For CPU-only configuration checks and MuJoCo, headless Ubuntu also needs `libosmesa6`, `libgl1`, and `libegl1`; set `MUJOCO_GL=osmesa` and `PYOPENGL_PLATFORM=osmesa`. GPU IsaacLab training uses its installed graphics stack.

Robot MJCF, USD, and mesh assets are in `assets/robots/g1/`. Put the packed G1 MotionLib at `data/motions/g1_bones_locomotion_lower_body_upper_locomanip.pt`, or pass `--motion /absolute/path/to/library.pt` to every training stage. The original library has 58,028 clips, 13,451,117 frames, 33 bodies, and 29 DoFs; its size and SHA-256 are pinned in `manifests/training-data.json`. It must include the packed `gts`, `grs`, `gvs`, `gavs`, `dps`, `dvs`, `contacts`, and motion indexing/timing fields. A deploy-format clip is a different schema.

The [pretrained student and both teachers are available on Hugging Face](https://huggingface.co/sudarshanharithas/BRACE). The exact full training library still requires separate distribution before public end-to-end training reproduction is available. You can train from a compatible local packed library; using different motion data constitutes a new experiment, so record that change when reporting results. The public smoke fixture is a procedural standing pose, generated without recorded motion data. It checks execution only and does not replace the training distribution.

Training runs through ProtoMotions/IsaacLab on your workstation or GPU cluster. W&B is disabled by default; TensorBoard logs, configs and checkpoints are saved locally.

## Teacher observation contracts

| Input | Exertion teacher | Compensation teacher |
|---|---|---|
| Current reduced-coordinate observation | Yes | Yes |
| Proprioception history | 8 frames | 8 frames |
| Previous processed action history | 8 frames | 8 frames |
| Future-target control steps | 1, 2, 3, 4, 8, 12, 16, 20 | 1, 2, 3, 4, 8, 12, 16, 20 |
| Local keypoint target poses | Yes | — |
| Normalized actor trunk input | 1428 | 1320 |
| Privileged encoder | Terrain scan, root height, slope normal | Terrain scan, root height, external force and moment |
| Encoder latent dimension | 16 | 24 |

The normalized actor trunk input and the privileged encoder input are separate. The exertion teacher's filename in the historical recipe lacked `richobs`, but its actual inherited configuration and frozen checkpoint already contain that stack. The release entrypoint names now state it explicitly.

`brace_repro/contracts.py` checks the rich-observation keys and their exact ordering, the two eight-frame history slices, the dense future horizons, and the privileged encoder ordering. It runs when the public training recipes are built. `doctor --deep` also checks these contracts and the checkpoint normalizer widths. During student distillation, the student's own 25-frame history is sliced to eight frames for the frozen teachers.

## 1. Train the exertion teacher

```bash
scripts/train_exert_teacher.sh \
  --run teacher-exert \
  --gpus 8 --num-envs 2048 --batch-size 8192 \
  --max-steps 4451205120
```

Public entrypoint: `experiments/release/teacher_exert_richobs.py`.

The entrypoint builds the original terrain/wrench reference adaptation and two-head PPO actor, then enforces the rich_obs contract. It preserves the existing reference adaptation, action space, stock PD gains, rewards, and wrench mechanics. The historical implementation is retained at `experiments/terrain_mimic/mlp_bm_wrench_terrain_xprivgoal_2head_stockgains.py`.

## 2. Train the compensation teacher

```bash
scripts/train_comp_teacher.sh \
  --run teacher-comp \
  --gpus 8 --num-envs 2048 --batch-size 8192 \
  --max-steps 2988441600
```

Public entrypoint: `experiments/release/teacher_comp_richobs.py`.

The profile pins its widened privileged encoder (hidden widths 384/192, latent dimension 24), 25 N per-hand force ceiling, and 4 Nm moment ceiling. Keep these settings consistent with the student teacher reconstruction. The historical implementation is retained at `experiments/terrain_mimic/mlp_bm_wrenchcomp_terrain_rma_2head_richobs_stockgains.py`.

Both commands start new runs from scratch. To initialize from a compatible checkpoint, add `--warm-start /path/to/last.ckpt` and use a new run name. Checkpoint architecture and action/observation contracts must match. The recorded transition counts above provide run-length targets; the original folders do not establish a bit-identical training seed or complete historical training configuration.

## 3. Distill the two teachers

```bash
scripts/distill_student.sh \
  --run student \
  --gpus 8 --num-envs 2048 --batch-size 8192 \
  --max-steps 471859200 \
  --teacher-exert runs/teacher-exert/last.ckpt \
  --teacher-comp runs/teacher-comp/last.ckpt
```

Public entrypoint: `experiments/release/student_dual_flow.py`.

The student queries both privileged teachers directly during DAgger. It uses 25-frame proprio/action histories, a flow prior, goal encoder, decoder, task mode, and auxiliary estimator targets. Both teachers' rich-observation contracts are checked before the student run is built. There is no intermediate RMA student training stage.

Always pass the newly trained teacher paths explicitly for a full pipeline reproduction. If omitted, the CLI uses the installed teachers under `artifacts/teachers/`, which is useful for a separate student-only run. Missing teacher checkpoints fail before simulation starts.

## Short execution check

With a compatible small packed MotionLib available, run one update in every stage:

```bash
scripts/train_exert_teacher.sh --run smoke-exert \
  --num-envs 2 --batch-size 32 --max-steps 64 \
  --motion data/motions/smoke.pt --override agent.evaluator.eval_metrics_every=None
scripts/train_comp_teacher.sh --run smoke-comp \
  --num-envs 2 --batch-size 32 --max-steps 64 \
  --motion data/motions/smoke.pt --override agent.evaluator.eval_metrics_every=None
scripts/distill_student.sh --run smoke-student \
  --num-envs 2 --batch-size 32 --max-steps 64 \
  --motion data/motions/smoke.pt --override agent.evaluator.eval_metrics_every=None \
  --teacher-exert runs/smoke-exert/last.ckpt --teacher-comp runs/smoke-comp/last.ckpt
```

These commands verify rollout collection, loss/backpropagation, teacher loading, and checkpoint saving. They do not measure converged policy quality. Use the complete data and a declared held-out evaluation protocol for performance reproduction.

## Outputs, resume, and inference

Every run writes `last.ckpt`, training/inference config pickles and YAML, the selected entrypoint, command/environment records, and logs under `runs/<run>/`. Keep the companion `resolved_configs_inference.pt` with every checkpoint.

`--dry-run` prints a command without running it. `--config-only` builds and saves the configs without launching simulation. `--resume` loads the existing run's frozen configuration; changing topology, rewards, or overrides requires a new run. GPU count, environment count, batch size, and seed affect the training run.

```bash
# Continue an interrupted student run with its original target and saved settings.
scripts/distill_student.sh --run student --resume --max-steps 471859200
```

Resume restores the motion, teacher paths, topology, and training target from the run's frozen configs. Keep those referenced files available. It does not require the optional pretrained release bundles. To change settings or train beyond the saved target, create a new run with `--warm-start` and select the teacher checkpoints explicitly.

```bash
python -m brace_repro infer --stage exert --mode exert \
  --checkpoint runs/teacher-exert/last.ckpt --motion /path/to/library.pt \
  --steps 100 --output runs/view-teacher-exert
python -m brace_repro infer --stage comp --mode comp \
  --checkpoint runs/teacher-comp/last.ckpt --motion /path/to/library.pt \
  --steps 100 --output runs/view-teacher-comp
python -m brace_repro export --checkpoint runs/student/last.ckpt --output runs/student-export
python -m brace_repro sim2sim --checkpoint runs/student/last.ckpt \
  --onnx runs/student-export/unified_pipeline.onnx --motion /path/to/library.pt \
  --steps 100 --output runs/student-mujoco
```

The teachers require privileged observations and run in the simulator. The student is the deployable export. See `docs/evaluation.md` for adapted-reference metrics, force fidelity, drift, terrain restrictions, and held-out evaluation requirements.
