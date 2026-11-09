# Experiment inventory

The pipeline has three checkpoint bundles: the exertion teacher, compensation teacher, and distilled student. Exact weights, companion configs, and hashes are tracked independently in `manifests/artifacts.json`. The student bundle is pinned at epoch 900; other checkpoints are not substituted automatically.

| Frozen artifact | Epoch | Recorded environment transitions | History |
|---|---:|---:|---:|
| Wrench exertion teacher | 8490 | 4,451,205,120 | 8 |
| Wrench compensation teacher | 5700 | 2,988,441,600 | 8 |
| Dual flow student | 900 | 471,859,200 | 25 |

All use the 29-DoF G1 with 33 kinematic bodies and stock PD gains. The trunk and encoder input order, body order, action scale, normalizer statistics, future-target horizons, and history order are part of the model contract. `doctor --deep` loads every parameter strictly, compares reconstructed model/action configs, checks history, and strictly loads both reconstructed student teachers.

The exertion teacher starts from `terrain_mimic/mlp_bm_force_terrain_xprivgoal_2head_stockgains.py`, adds the wrench layer from `force_cntrl/mlp_bm_wrench_xprivgoal_direct_stockgains.py`, and preserves the whole-body reference adaptation. The compensation teacher composes the terrain rich-observation tracker with the flat adversarial wrench layer. The student builds its environment from those same teacher recipes and queries both privileged actors directly; there is no intermediate RMA student stage.

The student has latent dimension 128, proprio/action history 25, four-step flow sampling, and 25 auxiliary estimator outputs. Exertion teacher extrinsics are terrain scan, root height, and slope normal. Compensation teacher extrinsics are terrain scan, root height, external force, and external moment; its widened encoder uses hidden widths 384/192 and latent 24. `configs/brace.json` pins these settings explicitly.

The experiment files compose ordinary imported builders. Each builder returns a new ProtoMotions config; wrench settings are applied to that config explicitly. There are no private parent-module copies or import-time constant patches. The [refactoring guide](refactoring.md) describes the construction interface and full-config regression checks.

The training library contains 58,028 clips and 13,451,117 frames, in a 26,654,884,837-byte packed file. Its filename is `g1_bones_locomotion_lower_body_upper_locomanip.pt`. The manifest records the exact checksum. The four-clip smoke library keeps original IDs 0–3, all tensor/contact fields, per-motion metadata, and portable clip names. The accompanying `.ids.json` records the selection.

## Limits of historical reconstruction

The original folders contain weights and frozen inference configs, but not the original `config.yaml`, frozen training `resolved_configs.pt`, or complete training logs. Some inference settings intentionally differ from training (zero commands, disabled noise/DR, no teacher loading). Model architecture, action contract, and history match the reconstructed recipes; this does not prove every historical training hyperparameter or RNG state. The recorded step counts provide run-length targets. Reaching those counts again is a new training run whose quality must be measured.


## Public release entrypoints

`experiments/release/teacher_exert_richobs.py` and `teacher_comp_richobs.py` explicitly enforce the rich_obs teacher contracts. `student_dual_flow.py` validates both frozen teacher input contracts in the student environment. All three entrypoints also check full wrench settings: torque is enabled at both hands, the exertion critic/reward and compensation encoder retain moment channels, and the student retains its force/moment commands and 25 auxiliary target channels. These thin adapters preserve the historical model and recipe configurations. Shell entrypoints and complete instructions are in [training](training.md).

An independent comparison rebuilt all three training and inference recipes from the original research checkout and the release checkout in separate processes. All 42 configuration groups matched after normalizing asset roots. The constant-command mode-gating and deployment frame/history corrections are recorded in [validation](validation.md); checkpoint weights and training hyperparameters were preserved.
