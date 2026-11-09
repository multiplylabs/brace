<div align="center">

# BRACE

### Adapting Whole-Body References for Force and Terrain Aware Humanoid Motion Tracking

[![Try the interactive demo](https://img.shields.io/badge/Try-Interactive_Demo-2563eb)](https://multiplylabs.github.io/robogym-online/)
[![Project page](https://img.shields.io/badge/Project-Page-2563eb)](https://multiplylabs.github.io/brace/)
[![YouTube video](https://img.shields.io/badge/YouTube-Video-ff0000)](https://www.youtube.com/watch?v=jASGzq4K5m0)
[![Hugging Face models](https://img.shields.io/badge/Hugging_Face-Models-ffcc4d)](https://huggingface.co/sudarshanharithas/BRACE)
[![License](https://img.shields.io/badge/Code-Apache--2.0-64748b)](LICENSE)

<a href="https://multiplylabs.github.io/brace/">
  <img src="media/teaser.png" width="100%" alt="BRACE hardware demonstrations: cart pushing on a slope, syringe insertion, barbell lifting, and winch rotation." />
</a>

*Whole-body motion tracking with commanded hand forces and terrain adaptation on the Unitree G1.*

</div>

BRACE adapts motion references to the robot's task and support surface. Terrain conformance adjusts footholds and root height; wrench adaptation shifts the hands and balance reference to account for commanded forces and moments. Separate exertion and compensation teachers transfer their behavior to one flow-matching student through DAgger. The student uses proprioception and reference commands without privileged terrain maps or measured wrenches.

This repository includes teacher training, student distillation, checkpoint inference, ONNX export, MuJoCo sim2sim, G1 deployment, PICO/GMR teleoperation, and evaluation. The deployment sources are included with hardware-free integration checks; physical robot bring-up and live-headset validation remain operator steps. The **[pretrained student and both teachers are on Hugging Face](https://huggingface.co/sudarshanharithas/BRACE)**, with SafeTensors, frozen configs and the student ONNX. The motion library requires separate distribution; see [artifacts](docs/artifacts.md).

## Table of contents

1. [Installation](#installation)
2. [Teacher training](#teacher-training)
3. [Student training](#student-training)
4. [Sim2sim](#sim2sim)
5. [Real robot deployment](#real-robot-deployment)

## Method

| Stage | Training entrypoint | Observation and model |
|---|---|---|
| Exertion teacher | [`train_exert_teacher.sh`](scripts/train_exert_teacher.sh) | **rich_obs**, 8-frame histories, terrain encoder, two-head PPO |
| Compensation teacher | [`train_comp_teacher.sh`](scripts/train_comp_teacher.sh) | **rich_obs**, 8-frame histories, terrain and external-wrench encoder, two-head PPO |
| Unified student | [`distill_student.sh`](scripts/distill_student.sh) | 25-frame history, flow matching, direct DAgger from both teachers |

Both teacher recipes enforce their rich-observation contracts before training. The public experiment definitions live in [`experiments/release/`](experiments/release/); shared settings are in [`configs/brace.json`](configs/brace.json). See [training](docs/training.md) for the observation layout, data schema, and complete commands.

## Installation

Use **Linux and Python 3.11**. MuJoCo inference and ONNX export can run on CPU. Training and IsaacLab inference require an NVIDIA GPU, **Isaac Sim 5.1.0**, and **IsaacLab 2.3.0**.

```bash
python3.11 -m venv .venv
source .venv/bin/activate
pip install -e '.[sim,export,dev]'
pip install --no-deps -e vendor/ProtoMotions
```

For GPU training, run these installs in your IsaacLab Python environment instead. The [training guide](docs/training.md) explains how to select a separate interpreter. Resolved dependency versions are in [`requirements.lock`](requirements.lock); an optional training image is described in [`Dockerfile`](Dockerfile).

<details>
<summary>Headless CPU rendering on Ubuntu</summary>

```bash
sudo apt-get update
sudo apt-get install -y --no-install-recommends libosmesa6 libgl1 libegl1
export MUJOCO_GL=osmesa
export PYOPENGL_PLATFORM=osmesa
```

</details>

Robot assets are included. Place a compatible packed G1 MotionLib at `data/motions/g1_bones_locomotion_lower_body_upper_locomanip.pt`, or supply `--motion /path/to/library.pt`. Training teachers from scratch does not require pretrained checkpoints. See [data and model distribution](docs/artifacts.md) for the exact dataset checksum and checkpoint bundle layout.

Download the released models and procedural smoke fixture without a login:

```bash
python tools/fetch_artifacts.py
python -m brace_repro doctor --deep
python -m brace_repro sim2sim --steps 100 --output runs/public-smoke
```

Models install at `artifacts/student/` and `artifacts/teachers/{exert,comp}/`. Keep companion configs with each checkpoint. The public smoke reference is generated from the robot's standing pose and contains no training clips. The full training motion library requires separate access and verified redistribution permission; see [model and data distribution](docs/artifacts.md).

| Released checkpoint | Hugging Face files |
|---|---|
| Unified student | [Student weights, configs and ONNX](https://huggingface.co/sudarshanharithas/BRACE/tree/main/artifacts/student) |
| Exertion teacher | [Rich-observation wrench teacher](https://huggingface.co/sudarshanharithas/BRACE/tree/main/artifacts/teachers/exert) |
| Compensation teacher | [Rich-observation wrench teacher](https://huggingface.co/sudarshanharithas/BRACE/tree/main/artifacts/teachers/comp) |

The pinned Hub revision and download verification are recorded in [`configs/huggingface.json`](configs/huggingface.json).

## Teacher training

Train the rich-observation exertion and compensation teachers:

```bash
# Rich-observation exertion teacher
scripts/train_exert_teacher.sh --run teacher-exert \
  --gpus 8 --max-steps 4451205120

# Rich-observation compensation teacher
scripts/train_comp_teacher.sh --run teacher-comp \
  --gpus 8 --max-steps 2988441600
```

Use `--gpus`, `--num-envs`, and `--batch-size` to fit your hardware. The recorded transition counts provide training targets; changing the data or optimization topology creates a new experiment. Each run saves its commands, seed, configs, logs, and checkpoints under `runs/<run>/`.

## Student training

Distill the unified flow student using the checkpoints from both trained teachers:

```bash
scripts/distill_student.sh --run student \
  --gpus 8 --max-steps 471859200 \
  --teacher-exert runs/teacher-exert/last.ckpt \
  --teacher-comp runs/teacher-comp/last.ckpt
```

The [complete training guide](docs/training.md) covers installation, teacher contracts, short checks, warm starts, and resume. `--dry-run` prints a launch; `--config-only` builds configs without starting simulation.

## Sim2sim

Run inference in IsaacLab and transfer the trained student to MuJoCo using its companion `resolved_configs_inference.pt`. The commands below use the checkpoint produced above; downloaded models can be supplied through the same `--checkpoint` argument.

```bash
MOTION=data/motions/g1_bones_locomotion_lower_body_upper_locomanip.pt

# IsaacLab inference
python -m brace_repro infer --checkpoint runs/student/last.ckpt \
  --motion "$MOTION" --steps 100 --output runs/isaac-student

# Transfer the checkpoint to MuJoCo
python -m brace_repro sim2sim --checkpoint runs/student/last.ckpt \
  --motion "$MOTION" --steps 100 --output runs/mujoco-student

# Exert 3 N per hand against the simulated moving spring
python -m brace_repro sim2sim --checkpoint runs/student/last.ckpt \
  --mode exert --force 3 0 0 --motion "$MOTION" \
  --steps 100 --output runs/mujoco-exert

# Compensate a 6 N external disturbance per hand
python -m brace_repro sim2sim --checkpoint runs/student/last.ckpt \
  --mode comp --force 6 0 0 --motion "$MOTION" \
  --steps 100 --output runs/mujoco-comp

# Export and execute ONNX, checking actions against the checkpoint
python -m brace_repro export --checkpoint runs/student/last.ckpt \
  --output runs/student-export
python -m brace_repro sim2sim --checkpoint runs/student/last.ckpt \
  --onnx runs/student-export/unified_pipeline.onnx \
  --motion "$MOTION" --steps 100 --output runs/mujoco-onnx
```

Add `--viewer` for visualization and `--motion /path/to/library.pt` to select a motion library. Exertion force uses the torso-yaw frame and moment uses the torso frame; compensation uses world-frame wrenches. Commands apply per hand. MuJoCo supports one environment on flat ground; terrain evaluation uses IsaacLab. The ONNX runner shares the simulation reference computation; hardware integration requires a separate controller.

## Real robot deployment

The trained student can track a recorded G1 motion or a live **PICO → XRoboToolkit → GMR** reference. The included RoboJuDo runtime carries the same policy from MuJoCo to the real G1 through Unitree SDK2. Source for the hardware driver binding, reference buffer, online BRACE adaptation, optional force estimation, and Dex3 control is included.

Project hardware demonstrations. Click a GIF to watch the full video.

<table>
  <tr>
    <td align="center" width="50%">
      <a href="https://multiplylabs.github.io/brace/assets/video/kettlebell_carry.mp4"><img src="media/demos/force-compensation.gif" width="440" alt="G1 rowing a handheld kettlebell while compensating for its load." /></a><br />
      <strong>Force compensation</strong><br />
      <sub>Track motion while carrying a load.</sub>
    </td>
    <td align="center" width="50%">
      <a href="https://multiplylabs.github.io/brace/assets/video/syringe_insertion.mp4"><img src="media/demos/force-exertion.gif" width="440" alt="G1 applying commanded hand force to insert a syringe into a tabletop fixture." /></a><br />
      <strong>Force exertion</strong><br />
      <sub>Apply hand force for insertion · 2× playback.</sub>
    </td>
  </tr>
  <tr>
    <td align="center" width="50%">
      <a href="https://multiplylabs.github.io/brace/assets/video/cart_push_slope.mp4"><img src="media/demos/terrain-adaptation.gif" width="440" alt="G1 pushing a cart across ramps using an adapted motion reference." /></a><br />
      <strong>Terrain adaptation</strong><br />
      <sub>Push a cart across ramps.</sub>
    </td>
    <td align="center" width="50%">
      <a href="https://multiplylabs.github.io/brace/assets/video/teleop_remote.mp4"><img src="media/demos/teleoperation.gif" width="440" alt="A remote headset operator guiding G1 barbell lifting through teleoperation." /></a><br />
      <strong>Teleoperation</strong><br />
      <sub>Follow a live motion reference · 2× playback.</sub>
    </td>
  </tr>
</table>

```bash
# In the Python 3.11 deployment environment (see the setup guide):
python -m brace_repro export --checkpoint runs/student/last.ckpt \
  --output runs/student/compiled_models
python -m brace_deploy --check --onnx-path runs/student/compiled_models \
  --motion-file /path/to/g1_clip.pt

# Real G1 playback after hardware bring-up; set ROBOT_NET_IF to the robot NIC:
bash scripts/deploy_g1.sh --onnx-path runs/student/compiled_models \
  --motion-file /path/to/g1_clip.pt --net-if "$ROBOT_NET_IF"
```

For live PICO control, start `scripts/teleop_pico.sh` in the separate GMR environment, then run the deployment with `--pose-source vr`. PICO A starts tracking, B gates the commanded wrench, optional Y holds the reference, and A+B+X+Y requests damping shutdown. You can also record a retargeted take and replay it with the trained checkpoint.

See **[G1 setup and deployment](docs/sim2real.md)** for SDK installation, checkpoint metadata, controls, and timing limits, and **[PICO interface](docs/pico.md)** for headset setup, callback-enabled SDK build, GMR retargeting, recording, and replay. The included checks cover MuJoCo and synthetic streams; the hardware demonstrations in the teaser are separate from release validation.

## Documentation

| Guide | Contents |
|---|---|
| [Training](docs/training.md) | Both teachers, distillation, data requirements, resume, and short runs |
| [Experiments](docs/experiments.md) | Recipe dependencies, architecture, and checkpoint contracts |
| [G1 deployment](docs/sim2real.md) | Real robot transport, checkpoint contract, bring-up, and controls |
| [PICO interface](docs/pico.md) | XRoboToolkit, GMR, live references, recording, and replay |
| [Artifacts](docs/artifacts.md) | Model/data manifests, downloads, and checksums |
| [Validation](docs/validation.md) | Completed checks and reproducibility limits |
| [Development](CONTRIBUTING.md) | Source checks, packaging, and changes to experiment contracts |

## Acknowledgments and license

BRACE builds on [ProtoMotions](https://github.com/multiplylabs/ProtoMotions), [IsaacLab](https://github.com/isaac-sim/IsaacLab), and [MuJoCo](https://github.com/google-deepmind/mujoco). Robot deployment uses [RoboJuDo](https://github.com/HansZ8/RoboJuDo), [GMR](https://github.com/YanjieZe/GMR), [XRoboToolkit](https://github.com/XR-Robotics/XRoboToolkit-PC-Service), and [Unitree SDK2](https://github.com/unitreerobotics/unitree_sdk2). The pinned framework snapshot and release changes are recorded in [`manifests/`](manifests/). Project images come from the [BRACE project](https://github.com/multiplylabs/brace); their provenance is recorded in [`media/README.md`](media/README.md).

Code is distributed under [Apache-2.0](LICENSE). Third-party code and robot assets retain their notices; see [NOTICE](NOTICE). Model and dataset distribution terms are tracked separately in the artifact guide.

## Citation

If you use BRACE in your research, please cite our [paper](https://arxiv.org/abs/2610.07052):

```bibtex
@misc{harithas2026brace,
  title = {{BRACE}: Adapting Whole-Body References for Force and Terrain Aware Humanoid Motion Tracking},
  author = {Sudarshan Harithas and Chen Yu and Juan Borbon and Shubhankar Mondal and Winston Zha and Srinath Sridhar and Dingqi Zhang and Jiuguang Wang},
  year = {2026},
  eprint = {2610.07052},
  archivePrefix = {arXiv},
  primaryClass = {cs.RO},
  doi = {10.48550/arXiv.2610.07052},
  url = {https://arxiv.org/abs/2610.07052}
}
```
