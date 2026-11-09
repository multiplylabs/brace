"""Score a third-party tracker on our benchmarks, without modifying ProtoMotions.

``protomotions/inference_agent.py`` builds a ProtoMotions agent from a checkpoint and hands
it to the evaluator. A baseline tracker has no such checkpoint -- it is an ONNX graph with
its own observation contract -- so this script rebuilds the same environment and evaluator
around a :class:`PolicyAdapter` instead. Nothing in ProtoMotions is edited or monkeypatched:
existing experiments keep running exactly as they did.

The environment, the disturbance and the metrics all come from an existing ProtoMotions
checkpoint's frozen config, so a baseline is scored under identical conditions to our own
policy -- same clips, same wrench, same success criterion. Only the policy differs, which is
the entire point of the comparison.

The evaluator touches nine attributes of its agent, so :class:`AdapterAgent` supplies
exactly those and nothing more.

Example -- TWIST2 under a 36 N hand push:

    PYTHONPATH=... python projects/baselines/eval/run_baseline.py \
        --config-checkpoint-dir /path/to/baseline/configs \
        --adapter twist2 --num-envs 512 \
        --adapter-dir /path/to/twist2.onnx \
        --motion-file /path/to/motions/g1_phuma_val.pt \
        --overrides 'env.control_components.hand_disturbance.constant_force_xyz=(18.0,0.0,0.0)'

Example -- Any2Track under the same push:

    PYTHONPATH=... python projects/baselines/eval/run_baseline.py \
        --config-checkpoint-dir /path/to/baseline/configs \
        --adapter any2track --num-envs 1024 \
        --adapter-dir /path/to/checkpoints/any2track/general_tracker_lafan1_v2 \
        --motion-file /path/to/motions/g1_phuma_val.pt \
        --overrides 'env.control_components.hand_disturbance.constant_force_xyz=(18.0,0.0,0.0)'

Example -- SONIC under the same push:

    PYTHONPATH=... python projects/baselines/eval/run_baseline.py \
        --config-checkpoint-dir /path/to/baseline/configs \
        --adapter sonic --adapter-dir /path/to/checkpoints/sonic_v1_1 \
        --motion-file /path/to/motions/g1_phuma_unseen_video.pt \
        --overrides 'env.control_components.hand_disturbance.constant_force_xyz=(18.0,0.0,0.0)'
"""

# The imports inside functions are deliberate and load-bearing, not an oversight: the
# onnxruntime / torch / IsaacLab ordering below is what keeps the process from core-dumping,
# and the ProtoMotions imports must follow the simulator launch. PLC0415 flags all of them.
# ruff: noqa: PLC0415
import argparse
from pathlib import Path

# onnxruntime MUST be imported before torch and IsaacLab. Loaded after Isaac Sim has
# initialised, its shared libraries collide with the ones already in the process and the
# interpreter core-dumps inside onnxruntime/__init__.py -- with no Python traceback, which
# makes it look like a failure in whatever ran last. Importing it first costs nothing.
import onnxruntime  # noqa: F401  isort: skip


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate a baseline tracker on our benchmarks.")
    parser.add_argument(
        "--config-checkpoint-dir",
        type=Path,
        required=True,
        help="Directory with resolved_configs_inference.pt. Supplies the environment, the "
        "force components and the evaluator -- its policy weights are NOT used.",
    )
    parser.add_argument("--adapter", type=str, default="sonic", help="Which tracker to run.")
    parser.add_argument(
        "--adapter-dir",
        type=Path,
        required=True,
        help="The tracker's weights: a directory for sonic and any2track, a single .onnx " "file for twist2.",
    )
    parser.add_argument(
        "--any2track-ref-now",
        action="store_true",
        help="Sample Any2Track's reference at t rather than t+dt. Its training env advances "
        "the reference before building the observation, so t+dt is the default; this is an "
        "ablation.",
    )
    parser.add_argument(
        "--twist2-deploy-future",
        action="store_true",
        help="Sample both of TWIST2's reference blocks at t, as its shipped MuJoCo runner "
        "does, rather than at t+dt and t as its training env does.",
    )
    parser.add_argument(
        "--heft-compliance",
        type=float,
        default=1.0,
        help="HEFT's compliance flag: 1 tells the policy a hand push may come, 0 blanks the "
        "whole compliance block. This is an input the environment never sets, so it is the "
        "axis a HEFT force-compensation ablation actually varies.",
    )
    parser.add_argument(
        "--heft-force-threshold",
        type=float,
        default=15.0,
        help="Newtons HEFT is told a hand push may reach, and hence the stiffness "
        "(threshold/0.05 N/m) it is told sits behind it. Training sampled [10, 20].",
    )
    parser.add_argument(
        "--heft-reference-lead",
        type=int,
        default=0,
        help="Control steps to shift HEFT's whole reference block by. 0 aligns step 0 with "
        "the current robot state, matching both training envs.",
    )
    parser.add_argument(
        "--heft-deploy-quirks",
        action="store_true",
        help="Use the deploy runtime's two departures from training: +0.035 m on every "
        "reference root height, and a constant-zero boot indicator.",
    )
    parser.add_argument(
        "--ee-feet-threshold",
        type=float,
        default=None,
        help="Score the ankle half of sonic_ee_height at this limit instead of the shipped "
        "0.25 m, keeping the wrist half at 0.25. RELAXING THE BAR ON THE TERM WE FAIL MOST "
        "IS NOT A NEUTRAL CHANGE: it moves our number more than anyone's, so a table using it "
        "must be shown beside the unmodified one and must apply it to every row. Nothing "
        "derived from it is comparable to a published SONIC figure.",
    )
    parser.add_argument(
        "--global-metrics",
        action="store_true",
        default=True,
        help="Record world-frame drift (root, heading, per-body max, and per-hand endpoint "
        "displacement) as per-clip maxima and means. Pure measurement: it thresholds nothing "
        "and changes no behaviour, so it cannot alter any existing number. The maxima are what "
        "make success-at-a-tolerance an offline sweep instead of another GPU run.",
    )
    parser.add_argument("--no-global-metrics", dest="global_metrics", action="store_false")
    parser.add_argument(
        "--sonic-backend",
        choices=("onnx", "torch"),
        default="torch",
        help="Which form of the SONIC checkpoint to step. The shipped ONNX pair is fixed at "
        "batch 1, so it forces --num-envs 1 and takes hours on a full clip set; the torch "
        "rebuild from sonic_v1_1/last.pt runs the whole batch and is verified equivalent "
        "(see adapters/sonic_torch.check_matches_onnx).",
    )
    parser.add_argument(
        "--braced-goal",
        "--twist2-braced-goal",
        dest="braced_goal",
        action="store_true",
        help="Feed the tracker the force-adjusted reference: the whole-body IK's joint lead "
        "added to the reference DOF target and the braced torso lean applied to the anchor. "
        "This is the goal our own policy receives in exertion mode, so it is required for a "
        "matched force-exertion comparison and wrong for anything else. Supported by twist2, "
        "heft, any2track and sonic; --twist2-braced-goal is the old name for it.",
    )
    parser.add_argument(
        "--per-clip-dump",
        type=Path,
        default=None,
        help="Write PER-CLIP metric sums and counts to this .npz. The evaluator already keeps "
        "them per clip and only micro-averages at the end, so dumping them lets any SUBSET of "
        "clips be re-scored offline -- exactly, not approximately -- without re-running the "
        "evaluation. See eval/recompute_subset.py.",
    )
    parser.add_argument(
        "--force-metrics",
        action="store_true",
        help="Collect exertion fidelity (commanded vs produced hand force) and brace-tracking "
        "error alongside the mimic metrics. Requires a hand_force control component.",
    )
    parser.add_argument(
        "--force-xpriv-eval",
        action="store_true",
        help="Re-enable the flat SONIC criterion, bound to the force-track x_priv, on a checkpoint "
        "whose evaluator is empty (the force-exertion teachers ship evaluation disabled). Required "
        "to score such a teacher on flat ground; without it the eval loop runs zero steps and no "
        "metrics (including --force-metrics) are produced. Flat thresholds (0.25/1.0/0.25), so the "
        "cell lands on the same bar as the flat benchmark. See eval/force_flat_eval.py. Mutually "
        "exclusive with --terrain, which installs its own (terrain) criterion.",
    )
    parser.add_argument(
        "--force-eval-ref",
        choices=("x_priv", "clip"),
        default="x_priv",
        help="With --force-xpriv-eval, the reference the criterion scores against: 'x_priv' (the "
        "force-braced pose, correct under an exert command) or 'clip' (the raw reference, for the "
        "zero-force tracking cell where no x_priv is published). Ignored without --force-xpriv-eval.",
    )
    parser.add_argument(
        "--add-hand-disturbance",
        action="store_true",
        help="Attach a tasks.force_comp HandDisturbanceControl (the FALCON-style external push at the "
        "hands) to a checkpoint whose env has none, so a force-EXERTION-only teacher can be scored on "
        "the force-COMPENSATION cells. Inserted with constant_force=True and a zero command, i.e. "
        "inert until --overrides sets hand_disturbance.constant_force_random_dir / constant_force_mag "
        "exactly as run_benchmark_tables.sh does. Appended LAST so it steps after hand_force, matching "
        "the component order of the dual-mode checkpoints. Refused when the config already has one.",
    )
    parser.add_argument(
        "--terrain",
        action="store_true",
        help="Evaluate ON the config's terrain instead of on its flat cells, and score "
        "against the terrain-conformed reference x_priv rather than the flat clip. Requires "
        "a terrain config and a control component that publishes terrain_brace. See "
        "eval/terrain_eval.py for what this changes and why the success thresholds move.",
    )
    parser.add_argument(
        "--terrain-min-level",
        type=int,
        default=1,
        help="Spawn only in terrain curriculum levels at or above this one. Level 0 is dead flat "
        "by construction (slope = level/num_levels), so the default of 1 is what stops a fifth of "
        "a terrain run being a flat run. 0 draws uniformly over all levels, including the flat row.",
    )
    parser.add_argument(
        "--terrain-spawn-seed",
        type=int,
        default=0,
        help="Seed for the terrain spawn draw. Every method must use the SAME value: it is what "
        "puts a given clip on the same patch of hill for every tracker, without which a per-grade "
        "comparison is between different ground.",
    )
    parser.add_argument(
        "--terrain-window-steps",
        type=int,
        default=150,
        help="Also score position error over the first N control steps of every clip, failed or "
        "not, reported with a _win suffix. The default metrics stop at a clip's first threshold "
        "violation, which conditions them on survival and rewards failing early; this fixes the "
        "exposure so the figures are comparable between policies. 0 disables it.",
    )
    parser.add_argument(
        "--terrain-height-threshold",
        type=float,
        default=None,
        help="Root height error (m) above which a terrain clip counts as failed. Defaults to "
        "eval/terrain_eval.TERRAIN_ANCHOR_HEIGHT_THRESHOLD; SONIC's flat value is 0.25.",
    )
    parser.add_argument(
        "--terrain-ee-height-threshold",
        type=float,
        default=None,
        help="End-effector height error (m) above which a terrain clip counts as failed.",
    )
    parser.add_argument(
        "--terrain-ori-threshold",
        type=float,
        default=None,
        help="Root orientation error (rad) above which a terrain clip counts as failed.",
    )
    parser.add_argument("--motion-file", type=str, required=True)
    parser.add_argument(
        "--num-envs",
        type=int,
        default=1,
        help="SONIC's released ONNX has a fixed batch of 1, so leave this at 1 for it. "
        "TWIST2's export has a dynamic batch and runs at any env count.",
    )
    parser.add_argument("--simulator", type=str, default="isaaclab")
    parser.add_argument("--headless", action="store_true", default=True)
    parser.add_argument(
        "--native-gains",
        action="store_true",
        default=True,
        help="Give the robot the tracker's own PD gains. On by default: running a policy "
        "under foreign gains changes the plant it drives, so the score would not be the "
        "tracker's. Use --no-native-gains to hold our gains fixed instead.",
    )
    parser.add_argument("--no-native-gains", dest="native_gains", action="store_false")
    parser.add_argument("--overrides", nargs="*", default=[])
    parser.add_argument("--seed", type=int, default=None, help="Seed Python, NumPy and Torch before scene construction.")
    return parser.parse_args()


args = parse_args()  # before torch/IsaacLab import, matching inference_agent's ordering


def main() -> None:
    import torch
    from lightning.fabric import Fabric
    if args.seed is not None:
        from lightning.fabric.utilities.seed import seed_everything
        seed_everything(args.seed, workers=True)
    from protomotions.utils.hydra_replacement import get_class
    from protomotions.utils.legacy_pickle_compat import (
        register_legacy_module_aliases,
        sanitize_anyscale_paths,
    )

    # Out-of-tree tasks.* compute functions are pickled by import path.
    register_legacy_module_aliases()
    configs = torch.load(
        args.config_checkpoint_dir / "resolved_configs_inference.pt",
        map_location="cpu",
        weights_only=False,
    )
    sanitize_anyscale_paths(configs)

    robot_config = configs["robot"]
    simulator_config = configs["simulator"]
    terrain_config = configs.get("terrain")
    scene_lib_config = configs["scene_lib"]
    motion_lib_config = configs["motion_lib"]
    env_config = configs["env"]
    agent_config = configs["agent"]
    if args.force_xpriv_eval or args.terrain:
        from eval.evaluator_compat import ensure_mimic_evaluator
        ensure_mimic_evaluator(agent_config)

    split_ee_criterion(agent_config, robot_config, args.ee_feet_threshold)

    current_simulator = simulator_config._target_.split(".")[-3]
    if args.simulator != current_simulator:
        from protomotions.simulator.factory import update_simulator_config_for_test

        simulator_config = update_simulator_config_for_test(
            current_simulator_config=simulator_config,
            new_simulator=args.simulator,
            robot_config=robot_config,
        )

    if args.native_gains and args.adapter != "protomotions":
        if args.adapter not in NATIVE_GAINS:
            raise ValueError(f"unknown adapter {args.adapter!r}; known: {sorted(NATIVE_GAINS)}")
        NATIVE_GAINS[args.adapter](robot_config)
    if args.adapter == "twist2":
        # Not a gain choice: the 0.5 scale and TWIST2's default pose are how its action is
        # DEFINED, so they apply whether or not the robot keeps its native gains.
        apply_twist2_action_map(env_config, robot_config)
    if args.adapter == "heft":
        apply_heft_action_map(env_config, robot_config)
    if args.adapter == "any2track":
        apply_any2track_action_map(env_config, robot_config)
    if args.adapter == "sonic":
        apply_sonic_action_map(env_config, robot_config)

    simulator_config.num_envs = args.num_envs
    simulator_config.headless = args.headless
    motion_lib_config.motion_file = args.motion_file

    if args.add_hand_disturbance:
        # BEFORE --overrides so the comp-cell overrides can address the new component by name.
        from tasks.force_comp.control import HandDisturbanceControlConfig

        if "hand_disturbance" in env_config.control_components:
            raise SystemExit("--add-hand-disturbance: this config already has a hand_disturbance component.")
        env_config.control_components["hand_disturbance"] = HandDisturbanceControlConfig(
            constant_force=True, adaptive_scale=False
        )
        print("attached hand_disturbance (constant_force, zero command until overridden)")

    if args.overrides:
        from protomotions.utils.config_utils import apply_config_overrides, parse_cli_overrides

        apply_config_overrides(
            parse_cli_overrides(args.overrides),
            env_config,
            simulator_config,
            robot_config,
            agent_config,
            terrain_config,
            motion_lib_config,
            scene_lib_config,
        )

    if args.force_xpriv_eval and args.terrain:
        raise SystemExit("--force-xpriv-eval and --terrain each install a criterion; pass only one.")

    terrain_settings = None
    if args.terrain:
        terrain_settings = configure_terrain(args, agent_config, robot_config, terrain_config, env_config)

    if args.force_xpriv_eval:
        # Applied AFTER --overrides (so the exert command is set) and BEFORE the agent is built, so the
        # adapter path and our own agent construct the same evaluator -- exactly as configure_terrain is.
        from eval.force_flat_eval import check_publishes_force_xpriv, configure_flat_force_evaluator

        if args.force_eval_ref == "x_priv":
            check_publishes_force_xpriv(env_config)
        force_eval_settings = configure_flat_force_evaluator(agent_config, robot_config, reference=args.force_eval_ref)
        print(f"force-xpriv flat eval ({args.force_eval_ref}): {force_eval_settings}")

    fabric = Fabric(accelerator="cpu" if args.simulator == "mujoco" else "gpu", devices=1, loggers=[])
    fabric.launch()

    simulator_extra_params = {}
    if args.simulator == "isaaclab":
        from isaaclab.app import AppLauncher

        simulator_extra_params["simulation_app"] = AppLauncher(
            {"headless": args.headless, "device": str(fabric.device)}
        ).app

    # Both of these are what inference_agent.py does between the simulator switch and building
    # the components, and a driver that skips them silently produces a broken non-IsaacLab run.
    from protomotions.simulator.base_simulator.utils import convert_friction_for_simulator

    terrain_config, simulator_config = convert_friction_for_simulator(terrain_config, simulator_config)

    # MuJoCo renders only a flat ground plane -- it never builds the terrain heightfield. Reset
    # still offsets the spawn by the terrain height at the sampled cell, so on MuJoCo's flat
    # floor the robot spawns in the air and falls: every clip terminates in a few control steps
    # with all three success terms firing, which reads as "the policy does not transfer" rather
    # than "the ground is missing". Force the terrain flat so no cell carries a spawn offset.
    if args.simulator != "isaaclab" and terrain_config is not None:
        if hasattr(terrain_config, "terrain_proportions"):
            terrain_config.terrain_proportions = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0]
        if hasattr(terrain_config, "num_levels"):
            terrain_config.num_levels = 1
        print(f"Non-IsaacLab sim ({args.simulator}): forcing FLAT terrain")

    from protomotions.simulator.base_simulator.utils import convert_friction_for_simulator
    from protomotions.utils.component_builder import build_all_components

    terrain_config, simulator_config = convert_friction_for_simulator(terrain_config, simulator_config)
    components = build_all_components(
        terrain_config=terrain_config,
        scene_lib_config=scene_lib_config,
        motion_lib_config=motion_lib_config,
        simulator_config=simulator_config,
        robot_config=robot_config,
        device=fabric.device,
        save_dir=getattr(env_config, "save_dir", None),
        **simulator_extra_params,
    )

    env = get_class(env_config._target_)(
        config=env_config,
        robot_config=robot_config,
        device=fabric.device,
        terrain=terrain_config and components["terrain"],
        scene_lib=components["scene_lib"],
        motion_lib=components["motion_lib"],
        simulator=components["simulator"],
    )

    terrain_spawn = None
    if args.terrain and args.terrain_min_level > 0:
        from eval.terrain_eval import restrict_spawn_to_graded_levels

        terrain_spawn = restrict_spawn_to_graded_levels(env, args.terrain_min_level, seed=args.terrain_spawn_seed)
        print(f"terrain spawn: {terrain_spawn}")

    metrics = None
    if args.force_metrics:
        from eval.force_metrics import ForceExertionMetrics

        # Attached before the adapter's reset hook so both chain onto the original.
        metrics = ForceExertionMetrics(env)
        metrics.attach()

    drift = None
    if args.global_metrics:
        from eval.global_metrics import GlobalDriftMetrics

        drift = GlobalDriftMetrics(env)
        drift.attach()

    captured: dict = {}
    slope_stats: list = []  # a one-slot box, so the ours path can hand its stats collector back
    if args.adapter == "protomotions":
        evaluation_log, score = evaluate_our_policy(args, env, fabric, agent_config, captured, slope_stats, drift, metrics)
        stats = slope_stats[0] if slope_stats else None
        report(
            evaluation_log,
            score,
            f"ours ({args.config_checkpoint_dir.parent.name})",
            None,
            metrics,
            terrain_settings,
            stats,
            terrain_spawn,
            drift,
        )
        if args.per_clip_dump is not None:
            write_per_clip(args.per_clip_dump, captured, metrics, stats, drift)
        if hasattr(env.simulator, "shutdown"):
            env.simulator.shutdown()
        return

    adapter = build_adapter(args, env, robot_config, fabric.device)
    hook_adapter_reset(env, adapter)
    if abs(adapter.control_dt - env.dt) > 1e-6:
        raise ValueError(
            f"{adapter.name} expects a {adapter.control_dt}s control period but the environment "
            f"runs at {env.dt}s. Stepping a tracker at the wrong rate produces a plausible but "
            f"meaningless score."
        )

    agent = AdapterAgent(
        adapter,
        env,
        fabric,
        agent_config,
        args.config_checkpoint_dir,
        robot_config.kinematic_info.dof_names,
    )
    if args.per_clip_dump is not None:
        hook_per_clip(agent.evaluator, captured)
    if drift is not None:
        drift.bind_evaluator(agent.evaluator)
    if metrics is not None:
        metrics.bind_evaluator(agent.evaluator)
    stats = attach_slope_stats(args, env, agent.evaluator)
    evaluation_log, score = agent.evaluator.evaluate()
    report(
        evaluation_log,
        score,
        adapter.name,
        getattr(adapter, "settings", None),
        metrics,
        terrain_settings,
        stats,
        terrain_spawn,
        drift,
    )
    if args.per_clip_dump is not None:
        write_per_clip(args.per_clip_dump, captured, metrics, stats, drift)

    if hasattr(env.simulator, "shutdown"):
        env.simulator.shutdown()


def split_ee_criterion(agent_config, robot_config, feet_threshold=None) -> None:
    """Report ``sonic_ee_height`` as its foot and hand halves, without changing the criterion.

    ``sonic_ee_height`` is a max over four bodies -- both ankle_roll links and both wrist_yaw
    links -- so when it condemns a clip the log does not say which end failed. That matters
    here because it is the term behind the overwhelming majority of our failures, and the two
    halves imply completely different work: a foot half is an abandoned foot lift (a training
    coverage problem), a hand half is arm tracking.

    Registering the halves at the SAME 0.25 m threshold cannot change any success rate, and
    the argument is worth stating because it is what makes this safe to leave on. The parent
    term is the max over the union of the two body sets, so
    ``max(feet) > t or max(hands) > t`` holds exactly when ``max(feet + hands) > t``. Every
    clip a half condemns is therefore already condemned by the parent, and the set of failing
    clips is unchanged -- the halves only attribute failures that were already counted.
    """
    from protomotions.envs.terminations.sonic_tracking import (
        resolve_body_indices,
        sonic_ee_height_component,
    )

    components = getattr(agent_config.evaluator, "evaluation_components", None)
    if not components or "sonic_ee_height" not in components:
        return
    threshold = components["sonic_ee_height"].static_params["threshold"]
    body_names = robot_config.kinematic_info.body_names
    feet = ("left_ankle_roll_link", "right_ankle_roll_link")
    hands = ("left_wrist_yaw_link", "right_wrist_yaw_link")
    components["sonic_ee_height_feet"] = sonic_ee_height_component(
        resolve_body_indices(body_names, feet), feet_threshold or threshold
    )
    components["sonic_ee_height_hands"] = sonic_ee_height_component(resolve_body_indices(body_names, hands), threshold)
    if feet_threshold is None:
        print(f"Split sonic_ee_height into feet and hands at the same {threshold} m threshold")
        return
    # The parent max is still scored at 0.25 and would re-condemn every clip the relaxed foot
    # limit was meant to spare, so the relaxed criterion has to REPLACE it rather than sit
    # beside it. Dropping it is what makes this a different criterion, not a decomposition.
    del components["sonic_ee_height"]
    print(
        f"RELAXED CRITERION: feet scored at {feet_threshold} m, hands at {threshold} m, and the "
        f"combined sonic_ee_height term removed. Success rates from this run are NOT the "
        f"benchmark's and are not comparable to SONIC's published figure."
    )


def hook_per_clip(evaluator, into: dict) -> None:
    """Snapshot the evaluator's per-clip buffers before it releases them.

    ``cleanup_after_evaluation`` sets ``_error_sum``/``_error_count`` back to None, so the only
    moment the per-clip axis exists is between the last step and that call. Wraps the INSTANCE,
    not the class, so nothing about ProtoMotions' behaviour changes for anyone else.
    """
    original = evaluator.cleanup_after_evaluation

    def cleanup_capturing(*pos, **kw):
        import torch

        ids = getattr(evaluator, "_eval_motion_ids", None)
        if ids is not None:
            into["eval_motion_ids"] = ids.detach().cpu()
            for name in ("_motion_failed", "_evaluated"):
                value = getattr(evaluator, name, None)
                if value is not None:
                    into[name.lstrip("_")] = value.detach().cpu()
            for buf in ("_error_sum", "_error_count"):
                table = getattr(evaluator, buf, None)
                if isinstance(table, dict):
                    kind = "sum" if buf == "_error_sum" else "count"
                    for metric, tensor in table.items():
                        into[f"{kind}/{metric}"] = tensor.detach().cpu()
            into["_captured"] = torch.ones(1)
        return original(*pos, **kw)

    evaluator.cleanup_after_evaluation = cleanup_capturing


def check_publishes_xpriv(env_config) -> None:
    """Fail now if nothing in this config will publish the conformed reference.

    Without this the run gets ten minutes into building a scene before the evaluator asks for
    ``terrain_brace.x_priv_bodies`` and finds it absent, or -- worse -- finds a component that
    publishes the field but leaves it None because ``compute_x_priv`` is off.
    """
    for name, component in (getattr(env_config, "control_components", None) or {}).items():
        target = getattr(component, "_target_", "")
        if "terrain" not in target.lower():
            continue
        if getattr(component, "compute_x_priv", True):
            return
        raise ValueError(
            f"--terrain needs the conformed reference, but control component {name!r} "
            f"({target}) has compute_x_priv off, so terrain_brace.x_priv_bodies stays None."
        )
    raise ValueError(
        "--terrain scores against the terrain-conformed reference, and no control component "
        "in this config publishes one (nothing terrain-conforming in control_components). Use "
        "a checkpoint whose hand_force is a tasks.terrain_force.control.TerrainForceControl, "
        "or whose mimic is a tasks.terrain_mimic.control.TerrainMimicControl."
    )


def configure_terrain(args, agent_config, robot_config, terrain_config, env_config):
    """Switch the run onto the terrain: spawn on it, and score against the conformed reference.

    Applied AFTER ``--overrides`` so a sweep can shape the terrain (``terrain.terrain_proportions``)
    and still get the terrain criterion, and before the agent is built so the adapter path and our
    own agent construct the same evaluator.
    """
    from eval.terrain_eval import (
        TERRAIN_ANCHOR_HEIGHT_THRESHOLD,
        TERRAIN_ANCHOR_ORI_THRESHOLD,
        TERRAIN_EE_HEIGHT_THRESHOLD,
        configure_terrain_evaluator,
    )

    if terrain_config is None:
        raise ValueError(
            "--terrain needs a terrain config; this checkpoint has none, so there would be "
            "nothing but flat ground to evaluate on."
        )
    proportions = list(getattr(terrain_config, "terrain_proportions", []) or [])
    if proportions and proportions[-1] == 1.0 and sum(proportions[:-1]) == 0.0:
        raise ValueError(
            "--terrain was given a terrain whose proportions are 100% flat. Shape it first, "
            "e.g. --overrides 'terrain.terrain_proportions=[1.0,0,0,0,0,0,0,0.0]' for smooth "
            "slopes only."
        )
    check_publishes_xpriv(env_config)
    settings = configure_terrain_evaluator(
        agent_config,
        robot_config,
        anchor_height_threshold=(
            args.terrain_height_threshold
            if args.terrain_height_threshold is not None
            else TERRAIN_ANCHOR_HEIGHT_THRESHOLD
        ),
        anchor_ori_threshold=(
            args.terrain_ori_threshold if args.terrain_ori_threshold is not None else TERRAIN_ANCHOR_ORI_THRESHOLD
        ),
        ee_height_threshold=(
            args.terrain_ee_height_threshold
            if args.terrain_ee_height_threshold is not None
            else TERRAIN_EE_HEIGHT_THRESHOLD
        ),
    )
    if args.terrain_window_steps:
        # Read with getattr by the evaluator, so an old pickled config still works.
        agent_config.evaluator.window_steps = int(args.terrain_window_steps)
        settings["window_steps"] = int(args.terrain_window_steps)
    print(f"terrain mode: {settings}, proportions {proportions}")
    return settings


def attach_slope_stats(args, env, evaluator):
    """Record the grade each clip actually walked over, or None outside terrain mode."""
    if not args.terrain:
        return None
    from eval.terrain_eval import TerrainSlopeStats

    stats = TerrainSlopeStats(env, evaluator)
    stats.attach()
    return stats


def write_per_clip(path, captured: dict, metrics, slope_stats=None, drift=None) -> None:
    """Persist the per-clip tables, plus the force, terrain and drift collectors' if they ran."""
    import numpy as np

    captured.pop("_captured", None)
    payload = {k: v.numpy() for k, v in captured.items() if hasattr(v, "numpy")}
    if not payload:
        print("  per-clip dump skipped: the evaluator exposed no per-clip buffers")
        return
    if metrics is not None:
        payload.update({f"force/{k}": v.numpy() for k, v in metrics.per_clip().items()})
    if slope_stats is not None:
        payload.update({f"terrain/{k}": v.numpy() for k, v in slope_stats.per_clip().items()})
    if drift is not None:
        payload.update({f"drift/{k}": v.numpy() for k, v in drift.per_clip().items()})
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, **payload)
    print(f"  per-clip dump: {path} ({len(payload)} arrays)")


def report(
    evaluation_log,
    score,
    name,
    settings,
    metrics,
    terrain_settings=None,
    slope_stats=None,
    terrain_spawn=None,
    drift=None,
) -> None:
    """Print the mimic metrics, then the exertion and drift metrics when they were collected."""
    print("\n" + "=" * 60)
    print(f"EVALUATION RESULTS — {name}" + (f" [{settings}]" if settings else ""))
    if terrain_settings is not None or slope_stats is not None:
        from eval.terrain_eval import summarize

        # The criterion is not the flat one, so a terrain number must never be quoted without it.
        print(f"TERRAIN — {summarize(terrain_settings, slope_stats, terrain_spawn)}")
    print("=" * 60)
    for key, value in sorted(evaluation_log.items()):
        print(f"  {key}: {value:.6f}")
    if score is not None:
        print("=" * 60)
        print(f"  Overall Score: {score:.6f}")
    if metrics is not None:
        results = metrics.results()
        print("=" * 60)
        print("  FORCE EXERTION")
        for key, value in sorted(results.items()):
            print(f"  force_eval/{key}: {value:.6f}")
    if slope_stats is not None:
        results = slope_stats.results()
        if results:
            print("=" * 60)
            for key, value in sorted(results.items()):
                print(f"  terrain_eval/{key}: {value:.6f}")
    if drift is not None:
        results = drift.results()
        if results:
            print("=" * 60)
            print("  WORLD-FRAME DRIFT (the axes the success criterion does not contain)")
            for key, value in sorted(results.items()):
                print(f"  {key}: {value:.6f}")
    print("=" * 60 + "\n")


def evaluate_our_policy(args, env, fabric, agent_config, captured=None, slope_stats=None, drift=None, metrics=None):
    """Run OUR ProtoMotions checkpoint through this driver's environment and evaluator.

    The point is the environment, not the agent: our policy has to be scored on the same
    instrumented env as the baselines, with the same force component, the same collector
    wrapped around the same ``env.step``. Building the agent here rather than shelling out
    to ``inference_agent.py`` is what makes the two sides of the comparison one measurement.
    """
    from protomotions.agents.base_agent.agent import BaseAgent
    from protomotions.utils.hydra_replacement import get_class

    checkpoint = args.adapter_dir
    if checkpoint.is_dir():
        checkpoint = checkpoint / "last.ckpt"
    if not checkpoint.exists():
        raise FileNotFoundError(f"no checkpoint at {checkpoint}")

    AgentClass = get_class(agent_config._target_)
    evaluation_root = args.per_clip_dump.parent if args.per_clip_dump is not None else checkpoint.parent
    agent: BaseAgent = AgentClass(config=agent_config, env=env, fabric=fabric, root_dir=evaluation_root)
    agent.setup()
    agent.load(checkpoint, load_env=False)
    agent.evaluator.eval_count = 0
    if captured is not None:
        hook_per_clip(agent.evaluator, captured)
    if drift is not None:
        drift.bind_evaluator(agent.evaluator)
    if metrics is not None:
        metrics.bind_evaluator(agent.evaluator)
    stats = attach_slope_stats(args, env, agent.evaluator)
    if slope_stats is not None and stats is not None:
        slope_stats.append(stats)
    return agent.evaluator.evaluate()


def build_adapter(args, env, robot_config, device):
    """Construct the requested tracker's adapter."""
    import torch

    dof_names = robot_config.kinematic_info.dof_names

    if args.adapter == "heft":
        from adapters import heft_contract as contract

    if args.adapter == "sonic":
        from adapters.sonic_actuators import action_scales
        from adapters.sonic_onnx import SonicOnnxAdapter

        # SONIC's own 0.25 * effort_limit / stiffness, in our joint order -- part of how its
        # action is DEFINED, so it comes from its actuator table rather than our robot config.
        action_scale = torch.tensor(action_scales(dof_names), dtype=torch.float32)
        return SonicOnnxAdapter(
            checkpoint_dir=args.adapter_dir,
            env=env,
            num_envs=args.num_envs,
            default_dof_pos=torch.as_tensor(robot_config.default_dof_pos, dtype=torch.float32),
            action_scale=action_scale,
            dof_names=dof_names,
            device=device,
            braced_goal=args.braced_goal,
            backend=args.sonic_backend,
        )

    if args.adapter == "twist2":
        from adapters.twist2_onnx import Twist2OnnxAdapter

        return Twist2OnnxAdapter(
            checkpoint=args.adapter_dir,
            env=env,
            num_envs=args.num_envs,
            dof_names=dof_names,
            device=device,
            deploy_future_convention=args.twist2_deploy_future,
            braced_goal=args.braced_goal,
        )

    if args.adapter == "heft":
        from adapters.heft_onnx import HeftOnnxAdapter

        return HeftOnnxAdapter(
            checkpoint=args.adapter_dir,
            env=env,
            num_envs=args.num_envs,
            dof_names=dof_names,
            device=device,
            compliance_value=args.heft_compliance,
            force_threshold=args.heft_force_threshold,
            reference_lead_steps=args.heft_reference_lead,
            root_z_offset=contract.DEPLOY_ROOT_Z_OFFSET if args.heft_deploy_quirks else 0.0,
            boot_indicator="zero" if args.heft_deploy_quirks else "ramp",
            braced_goal=args.braced_goal,
        )

    if args.adapter == "any2track":
        from adapters.any2track_onnx import Any2TrackOnnxAdapter

        return Any2TrackOnnxAdapter(
            checkpoint=args.adapter_dir,
            env=env,
            num_envs=args.num_envs,
            dof_names=dof_names,
            device=device,
            reference_lookahead_steps=0 if args.any2track_ref_now else 1,
            braced_goal=args.braced_goal,
        )

    raise ValueError(f"unknown adapter {args.adapter!r}; known: {sorted(NATIVE_GAINS)}")


def apply_sonic_gains(robot_config) -> None:
    """Replace the robot's PD gains, armature and actuator limits with SONIC's actuator model.

    The armature and the velocity limit are part of the patch, not left at ours: they are
    terms of the plant the policy learned to drive, and two of them differ (SONIC gives the
    hip pitch the 7520_22's 0.0251 rotor inertia against our 0.0102, and caps it at
    20 rad/s against our 32). Patching the gains without them leaves the leg driving a
    lighter, faster rotor than SONIC ever saw.
    """
    from adapters.sonic_actuators import joint_gains

    dof_names = robot_config.kinematic_info.dof_names
    control_info = robot_config.control.control_info
    for name, (stiffness, damping, armature, effort, velocity) in zip(dof_names, joint_gains(dof_names), strict=True):
        info = control_info[name]
        info.stiffness, info.damping, info.armature = stiffness, damping, armature
        info.effort_limit, info.velocity_limit = effort, velocity
    print(f"Applied SONIC actuator gains to {len(control_info)} joints")


def apply_twist2_gains(robot_config) -> None:
    """Replace the robot's PD gains and armature with TWIST2's actuator model.

    Effort limits are left alone deliberately: TWIST2's URDF and ours declare the same
    limits joint for joint, so patching them would be a no-op that hides a real difference
    if either side ever changes. The equality is asserted instead.
    """
    from adapters.twist2_actuators import EFFORT_LIMITS, joint_gains

    dof_names = robot_config.kinematic_info.dof_names
    control_info = robot_config.control.control_info
    for name, effort in zip(dof_names, EFFORT_LIMITS, strict=True):
        ours = control_info[name].effort_limit
        if abs(float(ours) - effort) > 1e-6:
            raise ValueError(
                f"{name}: our effort limit is {ours} N.m but TWIST2's URDF declares {effort}. "
                "The two actuator models no longer agree, so this patch is incomplete."
            )
    for name, (stiffness, damping, armature) in zip(dof_names, joint_gains(dof_names), strict=True):
        info = control_info[name]
        info.stiffness, info.damping, info.armature = stiffness, damping, armature
    print(f"Applied TWIST2 actuator gains to {len(control_info)} joints")


def apply_twist2_action_map(env_config, robot_config) -> None:
    """Make the environment decode actions the way TWIST2's training loop did.

    ``bm_pd_action`` computes ``target = pd_action_offset + action_scale * action``, so
    setting the offset to TWIST2's default pose and the scale to its uniform 0.5 lets the
    adapter hand back the network's raw output and still produce the joint target TWIST2
    was trained to produce. Without this the raw action would be scaled by our own
    per-joint ``0.25 * effort / stiffness`` and offset by our default pose -- a different
    policy entirely.
    """
    import torch
    from adapters.twist2_actuators import ACTION_SCALE, DEFAULT_DOF_POS

    config = env_config.action_config
    if config is None or config.get("fn").__name__ != "bm_pd_action":
        raise ValueError(
            "the TWIST2 action map assumes a bm_pd_action config; this checkpoint uses "
            f"{config and config.get('fn')}"
        )
    num_dofs = len(robot_config.kinematic_info.dof_names)
    config["pd_action_offset"] = torch.tensor(DEFAULT_DOF_POS, dtype=torch.float32)
    config["action_scale"] = torch.full((num_dofs,), ACTION_SCALE, dtype=torch.float32)
    print(f"Applied TWIST2 action decoding: target = {ACTION_SCALE} * action + TWIST2 default pose")


def apply_heft_gains(robot_config) -> None:
    """Replace the robot's PD gains, armature and effort limits with HEFT's actuator model.

    Effort limits are patched rather than asserted because HEFT's differ from ours: 139 N.m
    at the hip pitch/roll and knee, 13.4 at the wrist pitch/yaw. Leaving ours in place would
    give HEFT's arms authority its own robot never had, which is the opposite of the thing
    being measured -- HEFT's compliance is partly a soft-plant property (14.3 N.m/rad at the
    shoulder against TWIST2's 40), so the plant is not separable from the policy here.
    """
    from adapters.heft_actuators import joint_gains

    dof_names = robot_config.kinematic_info.dof_names
    control_info = robot_config.control.control_info
    for name, (stiffness, damping, armature, effort) in zip(dof_names, joint_gains(dof_names), strict=True):
        info = control_info[name]
        info.stiffness, info.damping = stiffness, damping
        info.armature, info.effort_limit = armature, effort
    print(f"Applied HEFT actuator gains to {len(control_info)} joints")


def apply_heft_action_map(env_config, robot_config) -> None:
    """Make the environment decode actions the way HEFT's training loop did.

    ``JointPosition.__call__`` computes ``default_pose + per_joint_scale * action``, and the
    per-joint scale is not uniform: HEFT gives the arms 1.0 and everything else 0.5. Decoding
    with our own per-joint ``0.25 * effort / stiffness`` would roughly halve the arm range
    the policy expects, which is precisely the range a hand push has to be resisted with.
    """
    import torch
    from adapters.heft_actuators import action_scaling, default_dof_pos

    config = env_config.action_config
    if config is None or config.get("fn").__name__ != "bm_pd_action":
        raise ValueError(
            "the HEFT action map assumes a bm_pd_action config; this checkpoint uses " f"{config and config.get('fn')}"
        )
    dof_names = robot_config.kinematic_info.dof_names
    config["pd_action_offset"] = torch.tensor(default_dof_pos(dof_names), dtype=torch.float32)
    config["action_scale"] = torch.tensor(action_scaling(dof_names), dtype=torch.float32)
    print("Applied HEFT action decoding: target = per-joint scale * action + HEFT default pose")


def apply_any2track_gains(robot_config) -> None:
    """Replace the robot's PD gains and armature with Any2Track's actuator model.

    Effort limits are left alone deliberately: Any2Track's ``TORQUE_LIMIT`` and our config
    declare the same limits joint for joint, so patching them would be a no-op that hides a
    real difference if either side ever changes. The equality is asserted instead.
    """
    from adapters.any2track_actuators import EFFORT_LIMITS, joint_gains

    dof_names = robot_config.kinematic_info.dof_names
    control_info = robot_config.control.control_info
    for name, effort in zip(dof_names, EFFORT_LIMITS, strict=True):
        ours = control_info[name].effort_limit
        if abs(float(ours) - effort) > 1e-6:
            raise ValueError(
                f"{name}: our effort limit is {ours} N.m but Any2Track clips torque at {effort}. "
                "The two actuator models no longer agree, so this patch is incomplete."
            )
    for name, (stiffness, damping, armature) in zip(dof_names, joint_gains(), strict=True):
        info = control_info[name]
        info.stiffness, info.damping, info.armature = stiffness, damping, armature
    print(f"Applied Any2Track actuator gains to {len(control_info)} joints")


def apply_any2track_action_map(env_config, robot_config) -> None:
    """Let Any2Track's absolute joint target through the environment unchanged.

    Any2Track decodes ``target = reference_joint_pos + action``. The base moves every step,
    so unlike TWIST2's fixed default pose the environment cannot reconstruct it from an
    offset -- the adapter adds the reference itself and returns the finished target. Zeroing
    the offset and setting the scale to one makes ``bm_pd_action`` a pass-through; leaving
    our own values in place would re-scale a joint angle by ``0.25 * effort / stiffness``
    and add our default pose to it.
    """
    import torch

    config = env_config.action_config
    if config is None or config.get("fn").__name__ != "bm_pd_action":
        raise ValueError(
            "the Any2Track action map assumes a bm_pd_action config; this checkpoint uses "
            f"{config and config.get('fn')}"
        )
    num_dofs = len(robot_config.kinematic_info.dof_names)
    config["pd_action_offset"] = torch.zeros(num_dofs, dtype=torch.float32)
    config["action_scale"] = torch.ones(num_dofs, dtype=torch.float32)
    print("Applied Any2Track action decoding: the adapter's joint target passes through")


def apply_sonic_action_map(env_config, robot_config) -> None:
    """Let SONIC's decoded joint target through the environment unchanged.

    SONIC's decoder emits a residual and the adapter finishes the decode itself, returning
    ``action * (0.25 * effort_limit / stiffness) + default_pose`` -- a joint target, with
    SONIC's per-joint scale rather than ours. ``bm_pd_action`` would then compute
    ``our_offset + our_scale * that_target``, re-scaling a joint ANGLE by a residual gain
    and adding our default pose on top of a pose. The result still moves, which is what
    makes this expensive to spot: it reads as a policy that shakes and falls, not as a
    driver bug. Zeroing the offset and setting the scale to one makes the map a
    pass-through, the same treatment Any2Track's finished target gets.

    Measured on the 504-clip gate set: without this, 28.1% success; with it, see the
    ADAPTER STATUS note in sonic_contract.
    """
    import torch

    config = env_config.action_config
    if config is None or config.get("fn").__name__ != "bm_pd_action":
        raise ValueError(
            "the SONIC action map assumes a bm_pd_action config; this checkpoint uses " f"{config and config.get('fn')}"
        )
    num_dofs = len(robot_config.kinematic_info.dof_names)
    config["pd_action_offset"] = torch.zeros(num_dofs, dtype=torch.float32)
    config["action_scale"] = torch.ones(num_dofs, dtype=torch.float32)
    print("Applied SONIC action decoding: the adapter's joint target passes through")


NATIVE_GAINS = {
    "sonic": apply_sonic_gains,
    "twist2": apply_twist2_gains,
    "heft": apply_heft_gains,
    "any2track": apply_any2track_gains,
}


def hook_adapter_reset(env, adapter) -> None:
    """Reset the adapter's history whenever the environment resets.

    The evaluator resets envs in batches and never notifies the policy, so this wraps the
    env INSTANCE (not the ProtoMotions class) to chain the adapter's reset on. Without it,
    history leaks across a clip boundary and shows up as a burst of failures in the first
    frames of every episode -- indistinguishable from genuine tracking failure.
    """
    import torch

    original_reset = env.reset

    def reset_with_adapter(env_ids=None, *pos, **kw):
        ids = env_ids if env_ids is not None else torch.arange(env.num_envs, device=env.device)
        adapter.reset(ids)
        return original_reset(env_ids, *pos, **kw)

    env.reset = reset_with_adapter


class AdapterAgent:
    """The nine attributes the evaluator reads off its agent, backed by a PolicyAdapter.

    Deliberately not a subclass of ProtoMotions' ``BaseAgent``: that class builds optimizers,
    models and checkpoint state we neither have nor want, and inheriting it would couple this
    driver to changes in the training stack.
    """

    def __init__(self, adapter, env, fabric, agent_config, root_dir: Path, dof_names):
        from protomotions.utils.hydra_replacement import get_class

        self._adapter = adapter
        self._action_permutation = self._build_action_permutation(adapter, dof_names, env.device)
        self.env = env
        self.fabric = fabric
        self.motion_lib = env.motion_lib
        self.num_envs = env.num_envs
        self.current_epoch = 0
        self.root_dir = Path(root_dir)
        self.config = agent_config
        self.evaluator = get_class(agent_config.evaluator._target_)(
            agent=self, fabric=fabric, config=agent_config.evaluator
        )

    def eval(self) -> None:
        """No-op: an ONNX session has no train/eval mode."""

    def add_agent_info_to_obs(self, obs):
        """The adapter reads the env context directly, so observations pass through."""
        return obs

    def obs_dict_to_tensordict(self, obs):
        return obs

    @staticmethod
    def _build_action_permutation(adapter, dof_names, device):
        """Index that reorders the adapter's action into the simulator's joint order.

        Trackers each order the G1's 29 joints their own way and the adapter declares which
        it uses, so the permutation belongs here rather than in every adapter. It is None
        when the two orders already agree, which is the case for SONIC and TWIST2 -- so this
        is a no-op for them and the only thing standing between HEFT's interleaved mjlab
        order and a scrambled robot.
        """
        import torch

        adapter_names = list(adapter.dof_names)
        ours = list(dof_names)
        if adapter_names == ours:
            return None
        if sorted(adapter_names) != sorted(ours):
            raise ValueError(
                f"{adapter.name} declares a joint set our robot config does not have: "
                f"{sorted(set(adapter_names) ^ set(ours))}"
            )
        index = {name: i for i, name in enumerate(adapter_names)}
        return torch.tensor([index[name] for name in ours], device=device)

    def model(self, _obs):
        """Called by the evaluator each step; the adapter reads the live env context itself."""
        action = self._adapter.act(self.env.context)
        if self._action_permutation is not None:
            action = action[:, self._action_permutation]
        return {"action": action, "mean_action": action}


if __name__ == "__main__":
    # IsaacLab swallows tracebacks on some failure paths, leaving a bare SystemError with
    # no stack. faulthandler plus an explicit re-raise keeps the origin visible.
    import faulthandler
    import traceback

    faulthandler.enable()
    try:
        main()
    except BaseException:
        traceback.print_exc()
        raise
