"""Small, dependency-free command planner; simulator imports stay in child processes."""
from __future__ import annotations

import argparse
import datetime as dt
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys

from .runtime import ROOT, atomic_json, check_checkpoint, checkpoint_dir, child_environment, profile, required_file, resolve


def positive(value):
    value = int(value)
    if value < 1:
        raise argparse.ArgumentTypeError("must be a positive integer")
    return value


def parser():
    p = argparse.ArgumentParser(description="BRACE reproduction")
    sub = p.add_subparsers(dest="command", required=True)
    imp = sub.add_parser("import-local", help="Copy trusted local artifacts into this repo")
    imp.add_argument("--checkpoint-root", required=True)
    imp.add_argument("--motion-root", required=True)
    imp.add_argument("--include-training-motion", action="store_true")
    doctor = sub.add_parser("doctor", help="Validate imports, artifacts, and model contracts")
    doctor.add_argument("--deep", action="store_true", help="Strictly load all three models and compare recipe contracts")
    doctor.add_argument("--training-data", action="store_true", help="Also require and verify the full training motion library")
    for name in ("train", "infer", "sim2sim", "export", "evaluate"):
        c = sub.add_parser(name)
        c.add_argument("--stage", choices=list(profile()["stages"]), default="student")
        c.add_argument("--python", default=sys.executable, help="Child Python, e.g. the IsaacLab environment Python")
        c.add_argument("--dry-run", action="store_true")
        c.add_argument("--override", action="append", default=[], metavar="KEY=VALUE")
        if name != "train":
            c.add_argument("--checkpoint", help="Default: installed checkpoint for --stage")
        if name in ("train", "infer", "sim2sim", "evaluate"):
            c.add_argument("--motion", help="Explicit motion library; train requires the full training set by default")
            c.add_argument("--num-envs", type=positive)
            c.add_argument("--seed", type=int, default=0)
        if name == "train":
            c.add_argument("--gpus", type=positive, default=1)
            c.add_argument("--batch-size", type=positive)
            c.add_argument("--max-steps", type=positive, required=True)
            c.add_argument("--run", required=True, help="New directory name under runs/")
            c.add_argument("--teacher-exert")
            c.add_argument("--teacher-comp")
            c.add_argument("--warm-start")
            c.add_argument("--resume", action="store_true")
            c.add_argument("--config-only", action="store_true")
        if name in ("infer", "sim2sim", "evaluate"):
            c.add_argument("--simulator", choices=("isaaclab", "mujoco"), default="mujoco" if name == "sim2sim" else "isaaclab")
            c.add_argument("--mode", choices=("exert", "comp", "mixed"), default="exert")
            c.add_argument("--force", type=float, nargs=3, default=[0.0, 0.0, 0.0], metavar=("FX", "FY", "FZ"), help="Per-hand force, N: torso heading frame for exert; world frame for comp")
            c.add_argument("--torque", type=float, nargs=3, default=[0.0, 0.0, 0.0], metavar=("MX", "MY", "MZ"), help="Per-hand moment, Nm: full torso frame for exert; world frame for comp")
            c.add_argument("--output", required=True, help="New directory for run record and metrics")
        if name in ("infer", "sim2sim"):
            c.add_argument("--steps", type=positive, default=500)
            c.add_argument("--viewer", action="store_true")
            c.add_argument("--onnx", help="Run exported ONNX actions and check parity against the checkpoint")
        if name == "evaluate":
            c.add_argument("--terrain", action="store_true", help="IsaacLab only: use terrain reference and terrain thresholds")
        if name == "export":
            c.add_argument("--output", required=True)
    release = sub.add_parser("release-check", help="Audit tracked release files")
    release.add_argument("--require-public-artifacts", action="store_true")
    release.add_argument("--require-public-training-data", action="store_true", help="Also require verified rights and hosting for the full training library")
    return p


def mode_overrides(args):
    overrides = []
    if args.stage == "student" and args.mode != "mixed":
        overrides += [f"env.control_components.task_mode.fixed_mode={args.mode}", "env.control_components.task_mode.toggle_prob=0.0"]
    if args.mode == "mixed" and (any(args.force) or any(args.torque)):
        raise ValueError("Explicit wrench requires --mode exert or --mode comp")
    component = "hand_force" if args.mode == "exert" else "hand_disturbance"
    if (args.stage == "exert" and args.mode != "exert") or (args.stage == "comp" and args.mode != "comp"):
        raise ValueError(f"Teacher {args.stage} requires --mode {args.stage}")
    if args.mode != "mixed":
        base = f"env.control_components.{component}."
        overrides += [base + "constant_force=True", base + "constant_force_xyz=" + str(tuple(args.force))]
        if args.mode == "exert":
            overrides += [base + "constant_force_via_spring=True", base + "constant_torque_xyz=" + str(tuple(args.torque))]
        else:
            overrides += [base + "constant_torque_xyz=" + str(tuple(args.torque)), base + "adaptive_scale=False"]
    return overrides


def plan(args, validate=True):
    cfg = profile()
    spec = cfg["stages"][args.stage]
    env = child_environment(args.stage)
    # PyTorch 2.7/Triton can fail to compile singleton quaternion kernels on
    # Blackwell. Eager inference preserves the equations and avoids that path.
    if args.command != "train":
        env["TORCHDYNAMO_DISABLE"] = "1"
    cmd = [args.python]
    overrides = [f"robot.asset.asset_root={resolve(cfg['asset_root'])}"]
    output = None
    if args.command == "train":
        if Path(args.run).name != args.run or args.run in (".", ".."):
            raise ValueError("--run must be a single directory name")
        output = ROOT / "runs" / args.run
        if output.exists() and not args.resume:
            raise ValueError(f"Run already exists: {output}; choose a new --run or use --resume")
        if args.resume and not (output / "last.ckpt").is_file():
            raise ValueError("--resume requires an existing last.ckpt in the run")
        if args.resume and (args.warm_start or args.override or args.teacher_exert or args.teacher_comp):
            raise ValueError("Resume uses frozen configs; changing weights, teachers, or overrides requires a new run")
        motion = resolve(args.motion or cfg["training_motion"])
        if validate and not args.resume:
            required_file(motion)
        if args.stage == "student" and not args.resume:
            # Resumed runs load their teacher paths from resolved_configs.pt.
            # They must not require the optional pretrained release bundles.
            for var, path in [("EXERT_TEACHER_CHECKPOINT", args.teacher_exert or checkpoint_dir("exert") / "last.ckpt"), ("COMP_TEACHER_CHECKPOINT", args.teacher_comp or checkpoint_dir("comp") / "last.ckpt")]:
                env[var] = str(check_checkpoint(path) if validate else resolve(path))
        env["MOTION_FILE"] = str(motion)
        if not args.resume and args.max_steps < args.gpus * (args.num_envs or spec["num_envs"]) * 32 and not args.config_only:
            raise ValueError("--max-steps must cover at least one 32-step rollout per environment and GPU")
        cmd += [str(ROOT / "vendor/ProtoMotions/protomotions/train_agent.py"), "--robot-name", "g1", "--simulator", "isaaclab", "--num-envs", str(args.num_envs or spec["num_envs"]), "--batch-size", str(args.batch_size or spec["batch_size"]), "--motion-file", str(motion), "--experiment-path", str(ROOT / spec["experiment"]), "--experiment-name", args.run, "--ngpu", str(args.gpus), "--seed", str(args.seed), "--training-max-steps", str(args.max_steps)]
        if args.warm_start:
            cmd += ["--checkpoint", str(check_checkpoint(args.warm_start) if validate else resolve(args.warm_start))]
        if args.config_only:
            cmd += ["--create-config-only"]
    else:
        checkpoint = args.checkpoint or checkpoint_dir(args.stage) / "last.ckpt"
        checkpoint = check_checkpoint(checkpoint) if validate else resolve(checkpoint)
        output = resolve(args.output)
        if output.exists():
            raise ValueError(f"Output already exists: {output}; choose a new --output")
        if args.command == "export":
            if args.stage != "student":
                raise ValueError("The deployable ONNX is the student. Teachers require privileged observations.")
            cmd += [str(ROOT / "tools/export_tracker_onnx.py"), "--checkpoint", str(checkpoint), "--output", str(output)]
            if args.override:
                raise ValueError("Export uses frozen config and does not accept --override")
            return cmd, env, output
        motion = resolve(args.motion or cfg["smoke_motion"])
        if validate:
            required_file(motion)
        num_envs = args.num_envs or 1
        if args.simulator == "mujoco" and num_envs != 1:
            raise ValueError("MuJoCo supports --num-envs 1 only")
        if args.command == "sim2sim" and args.simulator != "mujoco":
            raise ValueError("sim2sim uses MuJoCo; use infer for IsaacLab")
        overrides += mode_overrides(args)
        if args.command == "evaluate":
            if args.mode == "mixed":
                raise ValueError("Evaluation requires a fixed exert or comp mode")
            if args.terrain and args.simulator != "isaaclab":
                raise ValueError("Terrain evaluation requires IsaacLab; MuJoCo here has flat ground")
            cmd += [str(ROOT / "benchmarks/eval/run_baseline.py"), "--config-checkpoint-dir", str(checkpoint.parent), "--adapter", "protomotions", "--adapter-dir", str(checkpoint), "--motion-file", str(motion), "--simulator", args.simulator, "--num-envs", str(num_envs), "--seed", str(args.seed), "--per-clip-dump", str(output / "per_clip.npz")]
            if args.mode == "exert":
                cmd += ["--force-metrics"]
            adapted = args.mode == "exert" and (any(args.force) or any(args.torque))
            cmd += ["--terrain"] if args.terrain else ["--force-xpriv-eval", "--force-eval-ref", "x_priv" if adapted else "clip"]
        else:
            cmd += [str(ROOT / "vendor/ProtoMotions/protomotions/inference_agent.py"), "--checkpoint", str(checkpoint), "--simulator", args.simulator, "--num-envs", str(num_envs), "--motion-file", str(motion), "--steps", str(args.steps), "--seed", str(args.seed), "--metrics-file", str(output / "metrics.json")]
            if not args.viewer:
                cmd += ["--headless"]
            if args.onnx:
                if args.stage != "student":
                    raise ValueError("ONNX simulation transfer requires the student")
                onnx_path = required_file(args.onnx) if validate else resolve(args.onnx)
                if validate:
                    required_file(onnx_path.with_suffix(".yaml"))
                cmd += ["--onnx", str(onnx_path)]
    overrides += args.override
    if overrides:
        cmd += ["--overrides", *overrides]
    return cmd, env, output


def launch(args):
    cmd, env, output = plan(args, validate=not args.dry_run)
    print(shlex.join(cmd), flush=True)
    if args.dry_run:
        print(json.dumps({k: v for k, v in env.items() if k in profile()["stages"][args.stage]["environment"] or k in ("PYTHONPATH", "PM_ASSET_ROOT", "EXERT_TEACHER_CHECKPOINT", "COMP_TEACHER_CHECKPOINT")}, indent=2))
        return 0
    output.mkdir(parents=True, exist_ok=True)
    stamp = dt.datetime.now(dt.timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    record = {"command": cmd, "profile": profile(), "stage": args.stage, "started_at": stamp}
    reproducibility_keys = set(json.loads((ROOT / "configs/environment_keys.json").read_text())) | {"PYTHONPATH", "PM_ASSET_ROOT", "BRACE_RUNS_ROOT", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "TORCHDYNAMO_DISABLE", "WANDB_MODE", "EXERT_TEACHER_CHECKPOINT", "COMP_TEACHER_CHECKPOINT"}
    record["environment"] = {key: env[key] for key in sorted(reproducibility_keys) if key in env}
    record_path = output / f"launch-{stamp}.json"
    atomic_json(record_path, record)
    with (output / f"console-{stamp}.log").open("w") as log:
        process = subprocess.Popen(cmd, env=env, cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
        try:
            for line in process.stdout:
                print(line, end="", flush=True)
                log.write(line)
            code = process.wait()
        except KeyboardInterrupt:
            process.terminate()
            try:
                code = process.wait(timeout=15)
            except subprocess.TimeoutExpired:
                process.kill()
                code = process.wait()
    record["returncode"] = code
    atomic_json(record_path, record)
    return code


def main(argv=None):
    args = parser().parse_args(argv)
    try:
        if args.command == "import-local":
            from .artifacts import import_local
            return import_local(args)
        if args.command == "doctor":
            flags = (["--deep"] if args.deep else []) + (["--training-data"] if args.training_data else [])
            return subprocess.run([sys.executable, "-m", "brace_repro.verify", *flags], env=child_environment(), cwd=ROOT).returncode
        if args.command == "release-check":
            from .release import audit
            return audit(args.require_public_artifacts, args.require_public_training_data)
        return launch(args)
    except (ValueError, FileNotFoundError) as error:
        print(f"brace: {error}", file=sys.stderr)
        return 2
