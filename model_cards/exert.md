# BRACE exertion teacher

The privileged terrain/wrench exertion teacher uses rich_obs: current reduced coordinates, dense future targets, eight-frame action and proprioception histories, and local keypoint goals. Its privileged encoder consumes terrain, root height and slope normal; the encoder latent has 16 dimensions. The normalized actor trunk has 1,428 inputs.

Both hands support full force and moment commands. The critic and reward retain torque channels. This teacher runs in simulation and supervises the unified student; it is not the robot deployment policy.

`last.ckpt` preserves the original model, normalizers and optimizer state. `model.safetensors` contains identical model tensors. Frozen inference configs are supplied in PyTorch and YAML formats. See the [main model card](../../../README.md) for usage, validation and license details.
