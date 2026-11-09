# BRACE compensation teacher

The privileged terrain/wrench compensation teacher uses rich_obs: current reduced coordinates, dense future targets, and eight-frame action and proprioception histories. Its privileged encoder consumes terrain, root height, external force and external moment histories. The encoder has hidden widths 384/192 and a 24-dimensional latent; the normalized actor trunk has 1,320 inputs.

Both hands receive full force and moment disturbances. The reference training profile uses per-hand ceilings of 25 N and 4 N·m. This teacher runs in simulation and supervises the unified student; it is not the robot deployment policy.

`last.ckpt` preserves the original model, normalizers and optimizer state. `model.safetensors` contains identical model tensors. Frozen inference configs are supplied in PyTorch and YAML formats. See the [main model card](../../../README.md) for usage, validation and license details.
