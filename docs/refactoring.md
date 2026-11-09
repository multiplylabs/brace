# Refactoring boundaries

The public workspace separates orchestration (`brace_repro/`), experiment definitions (`experiments/`), BRACE mechanics and models (`tasks/`), the pinned framework (`vendor/ProtoMotions/`), robot assets (`assets/robots/g1/`), optional baseline adapters/evaluation (`benchmarks/`), and ignored runtime artifacts.

The `tasks.*` and `protomotions.*` module names are preserved because frozen configs pickle actual dataclasses and observation/reward functions by module path. Renaming these packages without a migration would break unpickling. New command-line tools live in a separate namespace. Imports are validated to resolve inside this workspace.

Only the 17 experiment files needed by the three confirmed recipes are included. Runtime task modules are retained for serialized config and legacy import compatibility. Private cloud launchers, asset secrets, DVC configuration, W&B account settings, old job reports, hardware deployment tools, and unrelated paper plotting scripts are omitted.

The framework snapshot records its upstream SHA and the pre-existing local patch in `manifests/framework-local.patch`. Additional release edits allow `PM_ASSET_ROOT` before robot kinematics initialize, set `BRACE_RUNS_ROOT` for run isolation, and add finite seeded inference with optional ONNX execution. Evaluation upgrades basic student evaluators to per-motion mimic evaluators, writes all side effects into the run output, and corrects duplicate percentage conversion in force reporting. Inference/evaluation use eager kernels to avoid the observed singleton Triton compiler failure. The exporter fails when requested numerical parity validation is unavailable or exceeds tolerance. `manifests/release-changes.json` records files changed after extraction.

The CLI rejects accidental run replacement, simulator/environment-count mismatches, incompatible teacher modes, and missing checkpoint companions. It isolates experiment environment variables, records the effective profile, and surfaces child exit codes. Training requires both student teachers before launching IsaacLab. Inference does not need teacher weights once the student itself is loaded.

The exertion check enables the moving virtual spring (`constant_force_via_spring=True`), so achieved force comes from the simulated hand/reference displacement. Compensation uses an actual constant external wrench. A finite rollout reports numerical functionality and resets; it does not treat a high reward as acceptance or silently convert a smoke test into a paper result.

Future algorithm changes should receive a new profile and new checkpoints. Keep this profile and frozen contracts as the checkpoint reference. Use ProtoMotions' existing configuration dataclasses and component factories when extending a recipe.

## Recipe composition

The recipes follow the builder interface in ProtoMotions' `examples/experiments/`: `terrain_config`, `scene_lib_config`, `motion_lib_config`, `env_config`, `agent_config`, `configure_robot_and_simulator`, and `apply_inference_overrides`. ProtoMotions' `build_standard_configs` remains responsible for construction order, and its trainer still owns simulation parallelism, Fabric/DDP, optimization, logging, and checkpoints.

Earlier recipes executed private copies of their parents through 15 duplicated file-loader helpers. They then patched module constants to configure wrench behavior. The simplified recipes use ordinary Python imports and modify freshly constructed config objects:

- Wrench exertion sets hand-orientation IK weight and smoothness settings on its own environment config.
- Wrench compensation sets its own wrist-orientation reward weight. Terrain compensation passes that explicit weight to the shared upper-body reward factory.
- Actor input and extrinsics lists are copied at construction, so extending one config cannot alter another recipe's defaults.
- Eight pure forwarding functions are direct aliases to the parent builder. Experiment docstrings describe their current behavior rather than historical run notes.

The runtime `tasks.*` classes and functions retain their serialized names. No compatibility loader or replacement training framework is introduced.

## Checks for behavior changes

Before simplifying composition, the full training and inference configs were captured for all three stages. The resulting seven config groups in each mode match after refactoring: robot, simulator, terrain, scene library, motion library, environment, and agent. Comparison includes observation/reward/termination kernels, context bindings, numeric parameters, reference-adaptation controls, actions, model settings, and optimization settings.

Portable hashes of those earlier configs are stored in `manifests/recipe-contracts.json`; only the checkout root is normalized. `doctor --deep` checks both construction modes against them alongside strict checkpoint loading. The recipe integration test builds stages repeatedly in different orders and mutates one returned config to check that subsequent builds remain independent. It runs with the simulation dependencies installed; the lightweight source job skips it.

An intentional scientific change can legitimately change these hashes. Review the actual config differences and evaluate the changed policy before adopting a new contract; hashes alone do not establish policy performance.

## Public training interface

Stable entrypoints now live in `experiments/release/`, with executable teacher/student launchers in `scripts/`. Both teacher recipes and the student teacher reconstructions share `brace_repro/contracts.py` to enforce rich-observation keys/order, history depth, future-target horizons, and encoder inputs. The recipe builders delegate to the original scientific implementation so checkpoint and reference-adaptation semantics remain preserved. See `docs/training.md` for the full public training path.
