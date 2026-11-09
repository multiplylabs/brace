# SPDX-FileCopyrightText: Copyright (c) 2025-2026 The ProtoMotions Developers
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
#
"""RMA extrinsics-encoder actor with a SECOND privileged-reconstruction head (from-scratch PPO).

The extrinsics-encoder counterpart of :mod:`tasks.common.two_head_residual_track`. Where that module
adds a decoder head to a FROZEN-flow *residual* actor, this adds one to a plain RMA actor
(``ExtrinsicsEncoderMLP``) trained from scratch -- no frozen base, no residual, no force:

    z_t        = Encoder(terrain)                          # RMA privileged latent
    h          = Trunk( concat[ norm(proprio + x_ref), z_t ] )   # shared trunk
    a_mean     = PolicyHead(h)   -> "actor_trunk_out"      # the action mean (PPO)
    x_priv_hat = DecoderHead(h)  -> "x_priv_hat"           # reconstructs the x_ref->x_priv brace

The decoder head regresses the whole-body terrain-brace delta
(:func:`tasks.terrain_mimic.obs.compute_priv_wb_delta_obs`) under a supervised MSE aux loss whose
gradient shapes the shared trunk so the policy head acts on ``x_priv``-aware features. It is NOT fed
into the policy head (representation-shaping only) -> zero deploy cost. The target is STANDARDIZED
per-element (running mean/std) before the MSE so the recon term stays O(1) and comparable to the PPO
objective. ``recon_coef`` must stay > 0 (else the head is unused and DDP errors on its parameters).

    actor_loss = ppo_loss + bounds_loss + l2c2 + recon_coef * MSE(x_priv_hat, standardize(priv_wb_delta)) - entropy
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Tuple

import torch
from protomotions.agents.common.common import NormObsBase
from protomotions.agents.common.config import ExtrinsicsEncoderMLPConfig, MLPLayerConfig
from protomotions.agents.ppo.agent import PPO
from protomotions.agents.ppo.config import PPOAgentConfig
from protomotions.agents.utils.normalization import RunningMeanStd
from protomotions.agents.utils.training import get_activation_func
from tensordict import TensorDict
from tensordict.nn import TensorDictModuleBase
from torch import Tensor, nn


# ======================================================================
# Two-head extrinsics-encoder MLP (encoder + shared trunk -> policy head + decoder head)
# ======================================================================
@dataclass
class TwoHeadExtrinsicsMLPConfig(ExtrinsicsEncoderMLPConfig):
    """ExtrinsicsEncoderMLP with a policy head and a privileged-reconstruction decoder head.

    Reuses ``layers`` as the SHARED TRUNK (over ``concat[norm(in_keys), encoder(extrinsics_keys)]``)
    and ``num_out`` as the POLICY head width. ``policy_head_layers`` / ``decoder_head_layers`` are the
    per-head hidden layers; ``recon_out_dim`` is the decoder output width (K non-anchor bodies * 6).
    ``out_keys`` MUST be ``[policy_out_key, recon_out_key]`` in that order.
    """

    _target_: str = "tasks.common.two_head_extrinsics_track.TwoHeadExtrinsicsMLP"
    policy_head_layers: List[MLPLayerConfig] = field(default_factory=list)
    decoder_head_layers: List[MLPLayerConfig] = field(default_factory=list)
    recon_out_dim: int = field(default=None, metadata={"help": "Decoder head output width (K*6)."})
    recon_out_key: str = field(default="x_priv_hat", metadata={"help": "TD key for the reconstruction."})

    def __post_init__(self):
        super().__post_init__()
        assert self.recon_out_dim is not None, "recon_out_dim must be provided"
        assert len(self.out_keys) == 2, "TwoHeadExtrinsicsMLP needs out_keys=[policy_out, recon_out]"


def _hidden_modules(layers: List[MLPLayerConfig]) -> List[nn.Module]:
    mods: List[nn.Module] = []
    for i, layer in enumerate(layers):
        mods.append(nn.LazyLinear(layer.units))
        if layer.use_layer_norm and i == 0:
            mods.append(nn.LayerNorm(layer.units))
        mods.append(get_activation_func(layer.activation))
    return mods


def _build_hidden(layers: List[MLPLayerConfig]) -> nn.Sequential:
    """Shared trunk / head body: hidden layers only, NO final projection."""
    return nn.Sequential(*_hidden_modules(layers))


def _build_head(layers: List[MLPLayerConfig], num_out: int) -> nn.Sequential:
    """Hidden layers then a LazyLinear projection to ``num_out``."""
    return nn.Sequential(*_hidden_modules(layers), nn.LazyLinear(num_out))


class TwoHeadExtrinsicsMLP(TensorDictModuleBase):
    """RMA extrinsics encoder + shared trunk feeding a policy head and a decoder head.

    Mirrors :class:`ExtrinsicsEncoderMLP`'s obs handling (encode extrinsics -> z_t; running-norm the
    deployable proprioception; concat and feed the trunk) but exposes TWO output keys, so it cannot
    reuse the single-out ``MLPWithConcat``/``ExtrinsicsEncoderMLP`` forward. Lives inside the PPO
    actor, so it trains under the actor optimizer and is DDP-wrapped with it.
    """

    config: TwoHeadExtrinsicsMLPConfig

    def __init__(self, config: TwoHeadExtrinsicsMLPConfig):
        super().__init__()
        self.config = config
        assert config.in_keys, "TwoHeadExtrinsicsMLP requires in_keys."
        assert config.extrinsics_keys, "TwoHeadExtrinsicsMLP requires extrinsics_keys."

        self.norm = NormObsBase(config)
        enc_layers: List[nn.Module] = []
        for layer in config.encoder_layers:
            enc_layers.append(nn.LazyLinear(layer.units))
            enc_layers.append(get_activation_func(layer.activation))
        enc_layers.append(nn.LazyLinear(config.extrinsics_latent_dim))
        self.encoder = nn.Sequential(*enc_layers)

        self.trunk = _build_hidden(config.layers)
        self.policy_head = _build_head(config.policy_head_layers, config.num_out)
        self.decoder_head = _build_head(config.decoder_head_layers, config.recon_out_dim)
        # Per-element running mean/std for the reconstruction TARGET (eager buffers, checkpointed with
        # the model). Standardizing keeps the recon MSE O(1) so it does not swamp the PPO term in the
        # shared-trunk gradient. See tasks.common.two_head_residual_track for the rationale.
        self.recon_target_norm = RunningMeanStd(
            fabric=None, shape=(config.recon_out_dim,), device="cpu", clamp_value=config.norm_clamp_value
        )
        self.in_keys = config.in_keys
        self.out_keys = config.out_keys

    def forward(self, tensordict: TensorDict) -> TensorDict:
        # Encode privileged extrinsics -> latent z_t (not obs-normalized).
        priv = torch.cat([tensordict[key] for key in self.config.extrinsics_keys], dim=-1)
        z = self.encoder(priv)
        # Normalize deployable proprioception (same running-norm as ExtrinsicsEncoderMLP).
        proprio = torch.cat([tensordict[key] for key in self.config.in_keys], dim=-1)
        proprio = self.norm(proprio)  # records moments in train mode
        h = self.trunk(torch.cat([proprio, z], dim=-1))
        tensordict[self.config.out_keys[0]] = self.policy_head(h)  # actor_trunk_out (policy mu)
        tensordict[self.config.out_keys[1]] = self.decoder_head(h)  # x_priv_hat (aux reconstruction)
        if self.config.normalize_obs:
            tensordict[f"norm_{self.config.in_keys[0]}"] = proprio
        return tensordict

    def standardize_recon_target(self, target: Tensor) -> Tensor:
        """Standardize the reconstruction target with running per-element mean/std (train-mode update)."""
        out = self.recon_target_norm.normalize(target)
        if self.training:
            self.recon_target_norm.record_moments(target)
        return out


# ======================================================================
# Config / Agent (from-scratch PPO + supervised reconstruction aux loss)
# ======================================================================
@dataclass
class TwoHeadExtrinsicsPPOConfig(PPOAgentConfig):
    """PPO + a supervised reconstruction loss on the actor's decoder head."""

    _target_: str = "tasks.common.two_head_extrinsics_track.TwoHeadExtrinsicsPPO"
    recon_coef: float = field(
        default=0.1,
        metadata={
            "help": (
                "Reconstruction-loss coefficient (>0). Applied to the STANDARDIZED-target MSE (O(1)), "
                "so it directly sets the recon term's share of the actor loss; ~0.05-0.1 keeps it "
                "comparable to the PPO/entropy terms rather than dominating."
            )
        },
    )
    recon_pred_key: str = field(default="x_priv_hat", metadata={"help": "Decoder-head output key."})
    recon_target_key: str = field(default="priv_wb_delta", metadata={"help": "Buffered supervised target obs key."})


class TwoHeadExtrinsicsPPO(PPO):
    """PPO whose actor has a decoder head trained to reconstruct the terrain brace ``x_ref -> x_priv``.

    One hook over :class:`PPO`: ``calculate_extra_actor_loss`` adds
    ``recon_coef * MSE(x_priv_hat, standardize(priv_wb_delta))`` on top of the inherited extras
    (L2C2). ``x_priv_hat`` is written fresh by the actor forward at the top of ``actor_step``;
    ``priv_wb_delta`` is a buffered privileged obs (added to the critic in_keys in the experiment).
    """

    config: TwoHeadExtrinsicsPPOConfig

    def calculate_extra_actor_loss(self, batch_td) -> Tuple[Tensor, Dict]:
        extra_loss, log_dict = super().calculate_extra_actor_loss(batch_td)  # keep L2C2 etc.
        if self.config.recon_coef > 0:
            pred = batch_td[self.config.recon_pred_key]  # fresh from the actor forward this step
            target = batch_td[self.config.recon_target_key].detach()  # buffered whole-body x_priv delta
            target = self.actor.mu.standardize_recon_target(target)
            recon = (pred - target).pow(2).mean()
            recon_weighted = self.config.recon_coef * recon
            extra_loss = extra_loss + recon_weighted
            log_dict["actor/recon_loss"] = recon.detach()
            log_dict["actor/recon_weighted"] = recon_weighted.detach()
            log_dict["actor/recon_target_std"] = target.std().detach()
        return extra_loss, log_dict


# ======================================================================
# Experiment helper: wire the buffered reconstruction target through the model
# ======================================================================
def wire_recon_target_buffering(agent_cfg: TwoHeadExtrinsicsPPOConfig, recon_target_key: str = "priv_wb_delta") -> None:
    """Ensure the supervised target is stored in the rollout buffer and the recon head key is declared.

    The reconstruction TARGET must be present in the rollout batch at actor-update time. Adding it to
    the (privileged) critic in_keys stores it in the buffer (and harmlessly feeds the whole-body brace
    to the value function too). ``x_priv_hat`` is regenerated fresh each actor_step, but declaring it
    on the model out_keys keeps the PPOModel key bookkeeping consistent. Idempotent.
    """
    if recon_target_key not in agent_cfg.model.critic.in_keys:
        agent_cfg.model.critic.in_keys.append(recon_target_key)
    if recon_target_key not in agent_cfg.model.in_keys:
        agent_cfg.model.in_keys.append(recon_target_key)
    if "x_priv_hat" not in agent_cfg.model.out_keys:
        agent_cfg.model.out_keys.append("x_priv_hat")


__all__ = [
    "TwoHeadExtrinsicsMLP",
    "TwoHeadExtrinsicsMLPConfig",
    "TwoHeadExtrinsicsPPO",
    "TwoHeadExtrinsicsPPOConfig",
    "wire_recon_target_buffering",
]
