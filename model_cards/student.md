# BRACE student

The unified 29-DoF Unitree G1 policy handles exertion and compensation. It uses a flow student with 25-frame proprioception/action histories, motion targets, local adapted keypoint goals and a task mode. It does not need a terrain map or measured hand wrench at inference.

`last.ckpt` preserves the original model, normalizers and optimizer state. `model.safetensors` contains identical model tensors. Keep the frozen inference config with the checkpoint. The ONNX export and its observation/action metadata are in `compiled_models/`; the runtime must also construct the online BRACE reference and histories.

The student includes full force/moment command conditioning and 25 auxiliary target channels during training. Its two privileged teachers are released alongside it. See the [main model card](../../README.md) for download, inference, training, validation and license details.
