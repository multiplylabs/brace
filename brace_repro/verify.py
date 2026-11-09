"""Verify the real frozen configs and strict model loading without a simulator."""
from __future__ import annotations

import argparse
import dataclasses
import hashlib
import importlib
import importlib.metadata
import json
from pathlib import Path
import subprocess
import sys

from .runtime import ROOT, atomic_json, checkpoint_dir, child_environment, profile, sha256


def plain(value):
    import torch
    from protomotions.envs.mdp_component import MdpComponent
    if isinstance(value, torch.Tensor):
        return value.detach().cpu().tolist()
    if isinstance(value, MdpComponent):
        return {
            "compute_func": plain(value.compute_func),
            "dynamic_vars": plain(value.dynamic_vars),
            "static_params": plain(value.static_params),
        }
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        return {f.name: plain(getattr(value, f.name)) for f in dataclasses.fields(value)}
    if isinstance(value, dict):
        return {str(k): plain(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [plain(v) for v in value]
    if callable(value):
        if hasattr(value, "qualified_name"):
            return value.qualified_name
        return f"{value.__module__}.{value.__qualname__}"
    if isinstance(value, Path):
        return str(value)
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    return str(value)


def build_recipe(stage, inference=False):
    """Use the same config builders and inference hook as ProtoMotions training."""
    from protomotions.utils.config_builder import build_standard_configs
    cfg = profile()
    item = cfg["stages"][stage]
    module = importlib.import_module(".".join(Path(item["experiment"]).with_suffix("").parts))
    args = argparse.Namespace(robot_name="g1", simulator="isaaclab", headless=True, num_envs=item["num_envs"], batch_size=item["batch_size"], experiment_name="brace_contract", motion_file=str(ROOT / cfg["training_motion"]), scenes_file=None, checkpoint=None, training_max_steps=10000000000000, seed=0, ngpu=1, nodes=1)
    configs = build_standard_configs(args, module.terrain_config, module.scene_lib_config, module.motion_lib_config, module.env_config, module.configure_robot_and_simulator, module.agent_config)
    if inference:
        args.num_envs = 1
        module.apply_inference_overrides(configs["robot"], configs["simulator"], configs["env"], configs["agent"], configs["terrain"], configs["motion_lib"], configs["scene_lib"], args)
    return configs


def recipe_fingerprints(configs):
    """Hash config values, kernels, and context bindings without local root paths."""
    return {
        key: hashlib.sha256(json.dumps(plain(value), sort_keys=True, separators=(",", ":"))
                            .replace(str(ROOT), "<repo>").encode()).hexdigest()
        for key, value in configs.items()
    }


def check_recipe_fingerprints(stage, configs, mode="training"):
    expected = json.loads((ROOT / "manifests/recipe-contracts.json").read_text())["stages"][stage][mode]
    actual = recipe_fingerprints(configs)
    changed = [key for key in expected.keys() | actual.keys() if expected.get(key) != actual.get(key)]
    if changed:
        raise ValueError(f"{stage}: {mode} recipe config changed: {', '.join(sorted(changed))}")


def stage_check(stage):
    import torch
    from protomotions.utils.hydra_replacement import get_class
    from .contracts import teacher_observation_contract, full_wrench_contract
    folder = checkpoint_dir(stage)
    frozen = torch.load(folder / "resolved_configs_inference.pt", map_location="cpu", weights_only=False)
    weights = torch.load(folder / "last.ckpt", map_location="cpu", weights_only=False)
    model = get_class(frozen["agent"].model._target_)(config=frozen["agent"].model)
    materialize_normalizers(model, weights["model"])
    model.load_state_dict(weights["model"], strict=True)
    recipe = build_recipe(stage)
    full_wrench_contract(stage, frozen['env'], frozen['agent'], inference=True)
    wrench_contract = full_wrench_contract(stage, recipe['env'], recipe['agent'])
    check_recipe_fingerprints(stage, recipe)
    expected = plain(frozen["agent"].model)
    actual = plain(recipe["agent"].model)
    if expected != actual:
        diffs = {k: {"frozen": expected.get(k), "recipe": actual.get(k)} for k in set(expected) | set(actual) if expected.get(k) != actual.get(k)}
        raise ValueError(f"{stage}: model recipe drift: {json.dumps(diffs, indent=2)}")
    if plain(frozen["env"].action_config) != plain(recipe["env"].action_config):
        raise ValueError(f"{stage}: action configuration drift")
    if frozen["env"].num_state_history_steps != recipe["env"].num_state_history_steps:
        raise ValueError(f"{stage}: history window drift")
    observation_contracts = {}
    if stage in ("exert", "comp"):
        observation_contracts[stage] = teacher_observation_contract(stage, frozen["agent"].model.actor.mu_model, frozen["env"], weights["model"])
        teacher_observation_contract(stage, recipe["agent"].model.actor.mu_model, recipe["env"])
    if stage == "student":
        for spec in recipe["agent"].teachers:
            teacher_stage = "exert" if spec.name == "exert" else "comp"
            teacher = torch.load(checkpoint_dir(teacher_stage) / "last.ckpt", map_location="cpu", weights_only=False)
            observation_contracts[teacher_stage] = teacher_observation_contract(teacher_stage, spec.actor, recipe["env"], teacher["model"])
            actor = get_class(spec.actor._target_)(config=spec.actor)
            state = {k.removeprefix("_actor.mu."): v for k, v in teacher["model"].items() if k.startswith("_actor.mu.")}
            materialize_normalizers(actor, state)
            actor.load_state_dict(state, strict=True)
    check_recipe_fingerprints(stage, build_recipe(stage, inference=True), mode="inference")
    result = {"stage": stage, "strict_model_load": True, "recipe_model_matches": True, "action_contract_matches": True, "training_recipe_matches_baseline": True, "inference_recipe_matches_baseline": True, "history_steps": frozen["env"].num_state_history_steps, "checkpoint_epoch": weights["epoch"], "step_count": weights["step_count"], "num_actions": frozen["robot"].number_of_actions, "model": expected}
    result["teacher_observation_contracts"] = observation_contracts
    result["full_wrench_contract"] = wrench_contract
    atomic_json(ROOT / "runs/verification" / f"{stage}.json", result)
    # Public summary deliberately excludes old cluster paths and private identifiers.
    atomic_json(ROOT / "manifests" / f"{stage}-contract.json", {k: v for k, v in result.items() if k != "model"})
    print(f"{stage}: strict load, recipe model, action contract and history PASS", flush=True)


def materialize_normalizers(model, state):
    import torch
    from protomotions.agents.utils.normalization import RunningMeanStd
    for name, module in list(model.named_modules()):
        key = f"{name}.mean" if name else "mean"
        if isinstance(module, RunningMeanStd) and key in state:
            module.normalize(torch.zeros(1, *state[key].shape))


def required_artifacts(manifest, training_data=False):
    training_motion = profile()["training_motion"]
    return [item for item in manifest["files"] if training_data or item["path"] != training_motion]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--deep", action="store_true")
    p.add_argument("--training-data", action="store_true")
    p.add_argument("--stage", choices=list(profile()["stages"]))
    args = p.parse_args()
    if args.stage:
        stage_check(args.stage)
        return 0
    for module in ("protomotions", "tasks.force_track.control", "tasks.terrain_force.control", "tasks.common.flow_base_latent_decoder"):
        location = Path(importlib.import_module(module).__file__).resolve()
        if not location.is_relative_to(ROOT):
            raise ValueError(f"Import escaped release tree: {module} -> {location}")
        print(f"Import OK: {module}")
    if not (ROOT / "manifests/artifacts.json").is_file():
        raise ValueError("No artifacts manifest; run import-local or tools/fetch_artifacts.py")
    manifest = json.loads((ROOT / "manifests/artifacts.json").read_text())
    if args.training_data:
        manifest['files'] += json.loads((ROOT / 'manifests/training-data.json').read_text())['files']
    for item in required_artifacts(manifest, args.training_data):
        path = ROOT / item["path"]
        if not path.is_file() or path.stat().st_size != item["bytes"]:
            raise ValueError(f"Missing or wrong size: {path}")
        if args.deep and sha256(path) != item["sha256"]:
            raise ValueError(f"Checksum mismatch: {path}")
    for package in ("torch", "numpy", "mujoco", "dm-control", "tensordict", "lightning", "onnx", "onnxruntime"):
        print(f"{package} {importlib.metadata.version(package)}")
    if args.deep:
        for stage in profile()["stages"]:
            env = child_environment(stage)
            env["EXERT_TEACHER_CHECKPOINT"] = str(checkpoint_dir("exert") / "last.ckpt")
            env["COMP_TEACHER_CHECKPOINT"] = str(checkpoint_dir("comp") / "last.ckpt")
            code = subprocess.run([sys.executable, "-m", "brace_repro.verify", "--stage", stage], cwd=ROOT, env=env).returncode
            if code:
                return code
    print("BRACE environment and artifacts verified")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
