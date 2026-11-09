"""SONIC v1.1's released PyTorch checkpoint, as a batched drop-in for its ONNX pair.

WHY THIS EXISTS. The shipped ONNX graphs declare a batch of exactly 1, and re-exporting
with a dynamic batch needs the ``groot`` package that is not part of the public release --
so the ONNX adapter can only be evaluated one clip at a time, which is four hours for the
504-clip gate set and impossible for the 7,264-clip validation split. The PyTorch
checkpoint has no such limit.

THE CHECKPOINT LOADS, CONTRARY TO THE OBVIOUS READING. ``torch.load`` on
``sonic_v1_1/last.pt`` fails with ``No module named 'trl'``, which looks like the same
missing internal package. It is not: the pickle references ``trl.experimental.ppo`` and
``trl.trainer.ppo_config`` -- HUGGINGFACE's TRL, carrying the trainer arguments saved
beside the weights -- plus ``transformers`` and ``accelerate``. None of them is needed to
read a state dict, so a stub import finder satisfies the unpickler and the tensors come
out. The weights themselves reference nothing.

WHAT IS REBUILT. Only the two modules G1 tracking uses: the ``g1`` encoder (640 -> 64) and
the ``g1_dyn`` decoder (994 -> 29), both plain SiLU MLPs, with the FSQ quantizer between
them. The ``teleop`` and ``smpl`` encoders and the ``g1_kin`` auxiliary head are left on
disk. ``running_mean_std`` is false for the actor, so there is no observation normalizer to
carry -- the adapter feeds raw terms, exactly as it does to the ONNX.

EQUIVALENCE IS ASSERTED, NOT ASSUMED. ``check_matches_onnx`` runs both paths on the same
random draws and fails if they disagree. Measured: the encoder token is BIT-IDENTICAL and
the decoder action agrees to 2.5e-6 (float32 accumulation order), so the batched policy is
the same policy and a torch-backend row is comparable to an ONNX-backend one.

The encoder consumes ``obs_dict[:, 4:644]`` of the 1751-wide vector -- the g1 command block
and the 6D anchor orientation block, in that order -- which is what the ONNX graph slices
and concatenates internally. Building the full 1751 vector and slicing it here keeps one
observation construction shared between the two backends.
"""

import importlib.abc
import importlib.machinery
import math
import sys
import types
from pathlib import Path
from typing import Tuple

import torch
from torch import Tensor, nn

from . import sonic_contract as contract

# The g1 encoder does not read a flat slice of the encoder vector. The graph reshapes the
# 580-wide command span to (10, 58) and the 60-wide anchor-orientation span to (10, 6),
# concatenates them on the LAST axis and flattens -- so the 640 the MLP sees is
# [chunk0 command (58), chunk0 orientation (6), chunk1 command, ...]. Slicing 4:644 flat
# instead gets all 580 command values followed by all 60 orientation values, which is a
# different vector and silently a different policy.
COMMAND_SLICE = slice(
    contract.ENCODER_OFFSETS["motion_joint_positions_10frame_step5"].start,
    contract.ENCODER_OFFSETS["motion_joint_velocities_10frame_step5"].stop,
)
ORIENTATION_SLICE = contract.ENCODER_OFFSETS["motion_anchor_orientation_heading_10frame_step5"]
ENCODER_CHUNKS = contract.MOTION_FRAMES  # the reshape's leading axis, 10
COMMAND_WIDTH = (COMMAND_SLICE.stop - COMMAND_SLICE.start) // ENCODER_CHUNKS  # 58
ORIENTATION_WIDTH = (ORIENTATION_SLICE.stop - ORIENTATION_SLICE.start) // ENCODER_CHUNKS  # 6
G1_ENCODER_DIM = ENCODER_CHUNKS * (COMMAND_WIDTH + ORIENTATION_WIDTH)  # 640

# FSQ, as configured in model_config.yaml: num_fsq_levels 32, one shared level count for
# every channel. Parameter-free, which is why it is absent from the state dict and has to
# be reconstructed here rather than loaded.
FSQ_LEVELS = 32
_FSQ_EPS = 1e-3
_FSQ_HALF_L = (FSQ_LEVELS - 1) * (1 + _FSQ_EPS) / 2
_FSQ_OFFSET = 0.5  # levels is even
_FSQ_SHIFT = math.atanh(_FSQ_OFFSET / _FSQ_HALF_L)

_STUB_PREFIXES = ("trl", "accelerate", "transformers")


class _StubModule(types.ModuleType):
    """A module whose every attribute is a throwaway class the unpickler can instantiate."""

    __path__: list = []

    def __getattr__(self, name):
        if name.startswith("__"):
            raise AttributeError(name)
        cls = type(
            name,
            (),
            {
                "__init__": lambda self, *a, **k: None,
                "__setstate__": lambda self, s: self.__dict__.update(s if isinstance(s, dict) else {}),
                "__reduce__": lambda self: (dict, ({},)),
            },
        )
        cls.__module__ = self.__name__
        setattr(self, name, cls)
        return cls


class _StubFinder(importlib.abc.MetaPathFinder, importlib.abc.Loader):
    def find_spec(self, name, path=None, target=None):
        if name.split(".")[0] in _STUB_PREFIXES:
            return importlib.machinery.ModuleSpec(name, self)
        return None

    def create_module(self, spec):
        return _StubModule(spec.name)

    def exec_module(self, module):
        pass


def load_state_dict(checkpoint: Path) -> dict:
    """The policy's tensors, with the HuggingFace training stack stubbed out.

    The stub finder is installed only for the duration of the load and any real ``trl`` /
    ``transformers`` / ``accelerate`` already imported are left untouched, so this cannot
    shadow a genuine import later in the process.
    """
    finder = _StubFinder()
    sys.meta_path.insert(0, finder)
    try:
        blob = torch.load(checkpoint, map_location="cpu", weights_only=False)
    finally:
        sys.meta_path.remove(finder)
        for name in [m for m in sys.modules if m.split(".")[0] in _STUB_PREFIXES]:
            if isinstance(sys.modules[name], _StubModule):
                del sys.modules[name]
    return blob["policy_state_dict"]


def _mlp(state: dict, prefix: str) -> nn.Sequential:
    """Rebuild a SiLU MLP from its ``<prefix>.<i>.weight`` entries, activations between."""
    indices = sorted({int(k.split(".")[-2]) for k in state if k.startswith(prefix + ".")})
    layers: list = []
    for position, index in enumerate(indices):
        weight = state[f"{prefix}.{index}.weight"]
        linear = nn.Linear(weight.shape[1], weight.shape[0])
        linear.weight.data = weight.clone()
        linear.bias.data = state[f"{prefix}.{index}.bias"].clone()
        layers.append(linear)
        if position < len(indices) - 1:
            layers.append(nn.SiLU())
    return nn.Sequential(*layers)


def fsq(latent: Tensor) -> Tensor:
    """Finite scalar quantization onto the 32-level codebook, normalized to [-1, 1).

    ``tanh`` bounds the latent, the round snaps it to one of 32 levels and the divide puts
    the code back on the 1/16 grid the decoder was trained against.
    """
    bounded = torch.tanh(latent + _FSQ_SHIFT) * _FSQ_HALF_L - _FSQ_OFFSET
    return torch.round(bounded) / (FSQ_LEVELS // 2)


def g1_encoder_input(encoder_vector: Tensor) -> Tensor:
    """The 640 the g1 MLP consumes, rebuilt from the flat 1751 exactly as the graph does."""
    batch = encoder_vector.shape[0]
    command = encoder_vector[:, COMMAND_SLICE].reshape(batch, ENCODER_CHUNKS, COMMAND_WIDTH)
    orientation = encoder_vector[:, ORIENTATION_SLICE].reshape(batch, ENCODER_CHUNKS, ORIENTATION_WIDTH)
    return torch.cat([command, orientation], dim=2).reshape(batch, G1_ENCODER_DIM)


class SonicTorchPolicy(nn.Module):
    """The G1 half of SONIC's universal-token actor, batched."""

    def __init__(self, checkpoint_dir: Path, device: torch.device):
        super().__init__()
        state = load_state_dict(Path(checkpoint_dir) / "last.pt")
        self.encoder = _mlp(state, "actor_module.encoders.g1.module")
        self.decoder = _mlp(state, "actor_module.decoders.g1_dyn.module")
        self._check_widths()
        self.to(device).eval()
        for parameter in self.parameters():
            parameter.requires_grad_(False)

    def _check_widths(self) -> None:
        """Refuse a checkpoint whose shapes disagree with the transcribed contract."""
        encoder_in = self.encoder[0].in_features
        decoder_in, decoder_out = self.decoder[0].in_features, self.decoder[-1].out_features
        if encoder_in != G1_ENCODER_DIM:
            raise ValueError(f"g1 encoder takes {encoder_in}, contract slices {G1_ENCODER_DIM}")
        if decoder_in != contract.DECODER_INPUT_DIM:
            raise ValueError(f"g1_dyn decoder takes {decoder_in}, contract declares {contract.DECODER_INPUT_DIM}")
        if decoder_out != contract.ACTION_DIM:
            raise ValueError(f"g1_dyn decoder emits {decoder_out}, contract declares {contract.ACTION_DIM}")
        if self.encoder[-1].out_features != contract.TOKEN_DIM:
            raise ValueError(f"g1 encoder emits {self.encoder[-1].out_features}, expected {contract.TOKEN_DIM}")

    @torch.no_grad()
    def encode(self, encoder_vector: Tensor) -> Tensor:
        """Token ``[N, 64]`` from the full ``[N, 1751]`` encoder vector."""
        return fsq(self.encoder(g1_encoder_input(encoder_vector)))

    @torch.no_grad()
    def decode(self, decoder_vector: Tensor) -> Tensor:
        """Action ``[N, 29]`` from the full ``[N, 994]`` decoder vector."""
        return self.decoder(decoder_vector)


def check_matches_onnx(checkpoint_dir: Path, draws: int = 8, seed: int = 0) -> Tuple[float, float]:
    """Assert this rebuild is the shipped ONNX, and return (token, action) worst deviations.

    A silent divergence here would be indistinguishable from SONIC being worse than
    advertised, which is the failure mode the whole contract module exists to prevent -- so
    the two backends are checked against each other rather than trusted to agree.
    """
    import numpy as np
    import onnxruntime as ort

    directory = Path(checkpoint_dir)
    policy = SonicTorchPolicy(directory, torch.device("cpu"))
    providers = ["CPUExecutionProvider"]
    encoder = ort.InferenceSession(str(directory / "model_encoder.onnx"), providers=providers)
    decoder = ort.InferenceSession(str(directory / "model_decoder.onnx"), providers=providers)

    rng = np.random.default_rng(seed)
    worst_token = worst_action = 0.0
    for _ in range(draws):
        encoder_vector = np.zeros((1, contract.ENCODER_INPUT_DIM), np.float32)
        encoder_vector[0, COMMAND_SLICE] = rng.normal(0, 0.5, COMMAND_SLICE.stop - COMMAND_SLICE.start)
        encoder_vector[0, ORIENTATION_SLICE] = rng.normal(0, 0.5, ORIENTATION_SLICE.stop - ORIENTATION_SLICE.start)
        token = encoder.run(None, {encoder.get_inputs()[0].name: encoder_vector})[0]
        mine = policy.encode(torch.from_numpy(encoder_vector)).numpy()
        worst_token = max(worst_token, float(np.abs(token - mine).max()))

        decoder_vector = np.concatenate(
            [token, rng.normal(0, 0.3, (1, contract.DECODER_INPUT_DIM - contract.TOKEN_DIM)).astype(np.float32)], 1
        )
        action = decoder.run(None, {decoder.get_inputs()[0].name: decoder_vector})[0]
        mine = policy.decode(torch.from_numpy(decoder_vector)).numpy()
        worst_action = max(worst_action, float(np.abs(action - mine).max()))

    if worst_token > 0.0:
        raise ValueError(f"torch encoder disagrees with the ONNX by {worst_token:.3e}; FSQ or layout is off")
    if worst_action > 1e-4:
        raise ValueError(f"torch decoder disagrees with the ONNX by {worst_action:.3e}")
    return worst_token, worst_action


if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit("Usage: python sonic_torch.py /path/to/checkpoint_directory")
    token_deviation, action_deviation = check_matches_onnx(sys.argv[1])
    print(f"encoder token max |diff|: {token_deviation:.3e}")
    print(f"decoder action max |diff|: {action_deviation:.3e}")
