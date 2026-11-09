"""Rebase the research code without renaming paths embedded in old pickles."""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def profile():
    return json.loads((ROOT / "configs/brace.json").read_text())


def resolve(value):
    path = Path(value).expanduser()
    return (ROOT / path).resolve() if not path.is_absolute() else path.resolve()


def required_file(value):
    path = resolve(value)
    if not path.is_file():
        raise ValueError(f"Missing file: {path}. See docs/artifacts.md or run import-local.")
    return path


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def child_environment(stage=None):
    env = os.environ.copy()
    # Do not inherit experiment tuning from an unrelated shell session.
    prefixes = ("DUAL_", "FORCE_COMP_", "WRENCH_COMP_", "WRENCHCOMP_", "COMP_TEACHER_", "HAND_FORCE_", "HAND_TORQUE_", "WB_IK_")
    exact = {"FLOW_CHECKPOINT", "EXERT_TEACHER_CHECKPOINT", "COMP_TEACHER_CHECKPOINT"}
    exact.update(json.loads((ROOT / "configs/environment_keys.json").read_text()))
    for key in list(env):
        if key.startswith(prefixes) or key in exact:
            env.pop(key)
    env["PYTHONPATH"] = os.pathsep.join(str(p) for p in [ROOT, ROOT / "vendor/ProtoMotions", ROOT / "benchmarks", ROOT / "benchmarks/eval"])
    env["PM_ASSET_ROOT"] = str(resolve(profile()["asset_root"]))
    env["BRACE_RUNS_ROOT"] = str(ROOT / "runs")
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    env.setdefault("MPLBACKEND", "Agg")
    env.setdefault("OMP_NUM_THREADS", "1")
    env.setdefault("MKL_NUM_THREADS", "1")
    env.setdefault("WANDB_MODE", "disabled")
    if stage:
        env.update(profile()["stages"][stage]["environment"])
    return env


def checkpoint_dir(stage):
    return resolve(profile()["stages"][stage]["artifact_dir"])


def check_checkpoint(path):
    ckpt = required_file(path)
    required_file(ckpt.parent / "resolved_configs_inference.pt")
    return ckpt


def atomic_json(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    temp.replace(path)
