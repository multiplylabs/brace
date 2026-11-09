# SPDX-License-Identifier: Apache-2.0
"""RMA Phase-2 adaptation module: proprioceptive-history -> extrinsics latent.

The RMA teacher (``experiments/steering/mlp_dr_terrain_conform_rma.py``) is an
``ExtrinsicsEncoderMLP`` whose actor conditions on a latent ``z_t`` produced by a
small encoder over the PRIVILEGED terrain height scan. That teacher is not
deployable (a blind robot cannot read the terrain scan).

This module is the deployable Phase-2 replacement for the terrain encoder: a
temporal-convolution (TCN) encoder that regresses the SAME latent ``z_t`` from a
window of DEPLOYABLE proprioception (noisy reduced-coords history + previous
processed actions), exactly the signals a real robot measures. During Phase-2
distillation only this module is trained (supervised, on-policy DAgger); the
teacher's trunk, proprioception normalizer, and logstd stay frozen. See
``tasks/common/distillation.py`` for the training loop.

Each proprioception key arrives flattened as ``[B, history_len * per_frame_dim]``
(``historical_reduced_coords_obs_factory`` / ``previous_actions_factory`` with the
env's ``num_state_history_steps == history_len``). We reshape every key back to
``[B, history_len, per_frame_dim]``, concatenate along the feature axis, optionally
running-normalize per frame, then run a 1D conv stack over time followed by global
average pooling and an MLP head to ``extrinsics_latent_dim``. Global pooling keeps
the module agnostic to the exact history length.
"""

from dataclasses import dataclass, field
from typing import List

import torch
from protomotions.agents.common.common import NormObsBase
from protomotions.agents.common.config import NormObsBaseConfig
from protomotions.agents.utils.training import get_activation_func
from tensordict import TensorDict
from tensordict.nn import TensorDictModuleBase
from torch import nn


@dataclass
class AdaptationModuleConfig(NormObsBaseConfig):
    """Configuration for the TCN adaptation (history) encoder."""

    _target_: str = "tasks.common.adaptation_module.AdaptationModule"
    in_keys: List[str] = field(
        default_factory=list,
        metadata={"help": "Flattened proprioceptive-history keys, each [B, T*D]."},
    )
    out_keys: List[str] = field(
        default_factory=lambda: ["student_latent"],
        metadata={"help": "Output latent key (exactly one)."},
    )
    history_len: int = field(
        default=25,
        metadata={"help": "Number of history frames T (== env num_state_history_steps).", "min": 1},
    )
    extrinsics_latent_dim: int = field(
        default=16,
        metadata={"help": "Latent dim; MUST match the teacher's extrinsics_latent_dim.", "min": 1},
    )
    conv_channels: List[int] = field(
        default_factory=lambda: [32, 32, 32],
        metadata={"help": "Output channels of each Conv1d layer over the time axis."},
    )
    conv_kernel_size: int = field(
        default=5, metadata={"help": "Temporal kernel size for every conv layer (padded 'same').", "min": 1}
    )
    head_hidden: List[int] = field(
        default_factory=lambda: [128],
        metadata={"help": "Hidden layer widths of the MLP head after temporal pooling."},
    )
    activation: str = field(
        default="elu",
        metadata={"help": "Activation for conv and head layers.", "options": ["relu", "elu", "tanh", "gelu", "silu"]},
    )

    def __post_init__(self):
        assert self.in_keys, "AdaptationModule requires at least one history in_key."
        assert len(self.out_keys) == 1, "AdaptationModule produces exactly one latent out_key."


class AdaptationModule(TensorDictModuleBase):
    """Temporal-conv encoder mapping proprioceptive history -> extrinsics latent.

    Trainable Phase-2 stand-in for the teacher's privileged terrain encoder. Uses
    lazy layers (LazyConv1d / LazyLinear / lazy RunningMeanStd) so input dims are
    inferred on the first forward pass, matching the rest of the codebase.
    """

    config: AdaptationModuleConfig

    def __init__(self, config: AdaptationModuleConfig):
        super().__init__()
        self.config = config
        self.in_keys = config.in_keys
        self.out_keys = config.out_keys
        self.history_len = config.history_len
        self.out_key = config.out_keys[0]

        # Per-frame running normalization of the concatenated proprioception.
        self.norm = NormObsBase(config)

        conv_layers: List[nn.Module] = []
        for channels in config.conv_channels:
            conv_layers.append(
                nn.LazyConv1d(channels, kernel_size=config.conv_kernel_size, padding=config.conv_kernel_size // 2)
            )
            conv_layers.append(get_activation_func(config.activation))
        self.conv = nn.Sequential(*conv_layers)

        head_layers: List[nn.Module] = []
        for units in config.head_hidden:
            head_layers.append(nn.LazyLinear(units))
            head_layers.append(get_activation_func(config.activation))
        head_layers.append(nn.LazyLinear(config.extrinsics_latent_dim))
        self.head = nn.Sequential(*head_layers)

    def forward(self, tensordict: TensorDict) -> TensorDict:
        # Reshape every flattened [B, T*D_k] history key to [B, T, D_k] and
        # concatenate along the feature axis -> [B, T, D].
        frames = []
        for key in self.config.in_keys:
            x = tensordict[key]
            frames.append(x.reshape(x.shape[0], self.history_len, -1))
        x = torch.cat(frames, dim=-1)  # [B, T, D]
        batch, steps, feat = x.shape

        if self.config.normalize_obs:
            # Share running-norm stats across time: fold T into the batch dim.
            x = self.norm(x.reshape(batch * steps, feat)).reshape(batch, steps, feat)

        x = x.transpose(1, 2)  # [B, D, T] for Conv1d (channels over features)
        x = self.conv(x)  # [B, C, T]
        x = x.mean(dim=-1)  # global average pool over time -> [B, C]
        tensordict[self.out_key] = self.head(x)
        return tensordict
