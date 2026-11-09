# Evaluation protocol

A BRACE force-exertion check must distinguish commanded force, achieved virtual-contact reaction, adapted-reference tracking, and falls. `--mode exert` pins the student mode, disables toggles, and enables the training-style virtual spring. Force is a per-hand torso-yaw command; moment is a per-hand full-torso command. `--mode comp` pins compensation and applies per-hand world-frame disturbances. Both modes retain the trained body/DoF order and action scale.

The `evaluate` command reuses the original instrumented environment/evaluator driver with the `protomotions` adapter. It records per-clip metrics to `per_clip.npz` and writes the complete console and launch record. Flat force cells install the flat success criterion against the force-adapted `x_priv` reference; a zero-force/zero-moment cell uses the original clip. Terrain cells use terrain-adapted reference and terrain thresholds. These are different conditions, and their success rates should be labelled separately.

MuJoCo in the retained backend has one environment and a flat physical plane. Forcing a nonflat reference terrain without physical terrain would produce invalid spawn/height errors. The checkpoint inference explicitly flattens it, and the wrapper rejects MuJoCo terrain evaluation. Actual slope/rough-terrain validation requires IsaacLab.

Use the same held-out library, original clip IDs, seed, force/moment vectors, terrain seed/difficulty, reset policy, time horizon, and success thresholds for every compared method. Retain per-clip failures rather than averaging only successful motion. The included smoke file consists of four training clips and supplies no held-out generalization result.

The public workspace does not contain the original paper's full held-out dataset manifests, all competitor model weights, or a claim that current checkpoint performance reproduces every published table. Optional baseline adapter sources are included for the retained evaluator; acquire their weights and follow their own licenses separately. The validation report records the checks actually executed here.
