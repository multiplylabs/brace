"""Inspect the exact source set used for publication."""
from __future__ import annotations

import json
from pathlib import Path
import re
import subprocess

from .runtime import ROOT


def source_files():
    result = subprocess.run(["git", "ls-files", "-z", "--cached", "--others", "--exclude-standard"], cwd=ROOT, capture_output=True)
    if result.returncode == 0:
        return sorted({p.decode() for p in result.stdout.split(b"\0") if p})
    manifest = ROOT / "manifests/release-files.json"
    if manifest.is_file():
        return json.loads(manifest.read_text())["files"]
    raise ValueError("Run release-check in the Git checkout or an official source archive")


def audit(require_public_artifacts=False, require_public_training_data=False):
    paths = source_files()
    issues = []
    profile_path = ROOT / "configs/brace.json"
    if profile_path.is_file():
        cfg = json.loads(profile_path.read_text())
        required = {stage["experiment"] for stage in cfg["stages"].values()}
        required.update({"scripts/_train.sh", "scripts/train_exert_teacher.sh",
                         "scripts/train_comp_teacher.sh", "scripts/distill_student.sh"})
        required.update({"brace_deploy/runner.py", "brace_deploy/motion_sources.py",
                         "brace_deploy/xpriv_goal_estimator.py", "scripts/deploy_g1.sh",
                         "scripts/teleop_pico.sh", "scripts/record_pico.sh",
                         "deployment/pico/xrobot_teleop_to_pose_zmq_server.py",
                         "vendor/RoboJuDo/packages/unitree_cpp/src/unitree_controller.cpp",
                         "vendor/XRoboToolkit-PC-Service-Pybind/bindings/py_bindings.cpp",
                         "docs/sim2real.md", "docs/pico.md"})
        issues += [f"Required entrypoint or guide excluded from source release: {name}"
                   for name in sorted(required - set(paths))]
    secrets = [re.compile(rb"-----BEGIN (?:RSA |OPENSSH |EC )?PRIVATE KEY-----"), re.compile(rb"AKIA[0-9A-Z]{16}"), re.compile(rb"gh[pousr]_[A-Za-z0-9]{30,}"), re.compile(rb"\bhf_[A-Za-z0-9]{20,}\b")]
    private_refs = re.compile(rb"https://github[.]com/multiplylabs/brace" + rb"-internal|/home/" + rb"seahorse/|Humanoid2/" + rb"seahorse/|/mnt/" + rb"local_storage")
    staging_names = {'docs/'+'internal-testing.md', 'configs/'+'internal.json',
                     'tools/fetch_'+'internal_artifacts.py', 'brace_repro/'+'internal_artifacts.py',
                     'tests/test_'+'internal_artifacts.py'}
    issues += [f'Internal distribution file in public release: {name}' for name in sorted(staging_names & set(paths))]
    for name in paths:
        p = ROOT / name
        if not p.is_file():
            issues.append(f"Missing tracked file: {name}")
            continue
        if p.is_symlink():
            issues.append(f"Symlink needs review: {name}")
        if name.startswith(("data/", "artifacts/", "runs/", ".venv/", "release/", "wandb/")) or p.suffix in (".ckpt", ".pt", ".pth", ".onnx"):
            issues.append(f"Private/large artifact included: {name}")
        if p.stat().st_size >= 90 * 1024 * 1024:
            issues.append(f"File exceeds source release size policy: {name}")
        if p.suffix in (".py", ".md", ".json", ".yaml", ".toml", ".txt"):
            data = p.read_bytes()
            if any(pattern.search(data) for pattern in secrets):
                issues.append(f"Credential pattern: {name}")
            if private_refs.search(data):
                issues.append(f'Private repository or machine reference: {name}')
    manifest_path = ROOT / "manifests/artifacts.json"
    manifest = json.loads(manifest_path.read_text()) if manifest_path.is_file() else {"files": []}
    unhosted = [e["path"] for e in manifest["files"] if not str(e.get("url") or "").startswith("https://")]
    if require_public_artifacts:
        issues += [f"No public artifact URL: {name}" for name in unhosted]
        if not manifest["files"]:
            issues.append("No artifact manifest")
    external_path = ROOT/'manifests/training-data.json'
    if external_path.is_file():
        external = json.loads(external_path.read_text())
        if require_public_training_data:
            if not external.get('redistribution_rights_verified'):
                issues.append('Full training-data redistribution rights are not verified')
            issues += [f'No public training-data URL: {x["path"]}' for x in external['files'] if not str(x.get('url') or '').startswith('https://')]
        elif not external.get('redistribution_rights_verified'):
            print('Full training data is external; redistribution rights remain unverified')
    print(f"Inspected {len(paths)} release source files")
    if unhosted:
        print(f"Public artifact hosting pending for {len(unhosted)} files; see docs/artifacts.md")
    for issue in issues:
        print(f"ERROR: {issue}")
    return 1 if issues else 0
