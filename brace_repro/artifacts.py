"""Import artifacts by copying bytes, never by linking into the working research tree."""
from __future__ import annotations

import json
from pathlib import Path
import subprocess

from .runtime import ROOT, atomic_json, profile, sha256


def copy_verified(source, target):
    source, target = Path(source).resolve(), Path(target)
    if not source.is_file():
        raise ValueError(f"Missing import source: {source}")
    target.parent.mkdir(parents=True, exist_ok=True)
    digest = sha256(source)
    if target.exists():
        if sha256(target) != digest:
            raise ValueError(f"Refusing to replace different existing artifact: {target}")
    else:
        temp = target.with_suffix(target.suffix + ".importing")
        try:
            subprocess.run(["cp", "--reflink=auto", "--", str(source), str(temp)], check=True)
            if sha256(temp) != digest:
                raise ValueError(f"Copy checksum mismatch: {source}")
            temp.replace(target)
        finally:
            temp.unlink(missing_ok=True)
    print(f"Imported {target.relative_to(ROOT)}", flush=True)
    return {"path": str(target.relative_to(ROOT)), "bytes": target.stat().st_size, "sha256": digest, "url": None}


def import_local(args):
    checkpoints = Path(args.checkpoint_root).expanduser().resolve()
    motions = Path(args.motion_root).expanduser().resolve()
    items = []
    cfg = profile()
    for folder, stage in (("wrench_exert", "exert"), ("wrench_comp", "comp"), ("student", "student")):
        for name in ("last.ckpt", "resolved_configs_inference.pt", "resolved_configs_inference.yaml"):
            items.append((checkpoints / folder / name, ROOT / cfg["stages"][stage]["artifact_dir"] / name))
    for name in ("unified_pipeline.onnx", "unified_pipeline.yaml"):
        items.append((checkpoints / "student/compiled_models" / name, ROOT / "artifacts/student/compiled_models" / name))
    if args.include_training_motion:
        items.append((motions / Path(cfg["training_motion"]).name, ROOT / cfg["training_motion"]))
    # Fail before any mutation if a required source is absent.
    for source, _ in items:
        if not source.is_file():
            raise ValueError(f"Missing import source: {source}")
    entries = {item["path"]: item for item in json.loads((ROOT / "manifests/artifacts.json").read_text()).get("files", [])} if (ROOT / "manifests/artifacts.json").exists() else {}
    for source, target in items:
        entry = copy_verified(source, target)
        entries[entry["path"]] = entry
        atomic_json(ROOT / "manifests/artifacts.json", {"version": 1, "public_release_complete": False, "files": sorted(entries.values(), key=lambda e: e["path"])})
    smoke = ROOT / cfg["smoke_motion"]
    if not smoke.exists():
        from .motions import subset
        subset(motions / Path(cfg["training_motion"]).name, smoke)
    entry = {"path": str(smoke.relative_to(ROOT)), "bytes": smoke.stat().st_size, "sha256": sha256(smoke), "url": None}
    entries[entry["path"]] = entry
    entries.pop("data/motions/squat_deploy_smooth.pt", None)
    atomic_json(ROOT / "manifests/artifacts.json", {"version": 1, "public_release_complete": False, "files": sorted(entries.values(), key=lambda e: e["path"])})
    return 0
