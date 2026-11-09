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
"""Two-head residual actor: a shared trunk feeding a policy head AND a privileged decoder head.

Extends :mod:`tasks.common.force_action_residual_track` (the frozen-flow action residual that chases
``x_priv``). The residual actor there is a single MLP conditioned on ``x_ref`` (mimic goal + F_cmd +
K_v) that outputs the 29-dof residual ``da``; the reward is on the whole-body brace ``x_priv``, which
the actor never observes. That input/reward asymmetry is what this module addresses.

Here the actor trunk is SHARED and grows a second head (SONIC-style: shared trunk -> per-head MLPs,
one action head + one reconstruction head, aux loss summed onto PPO):

    h          = Trunk(norm(x_ref, proprio, F_cmd, F_meas, K_v))   # shared features
    da_mean    = PolicyHead(h)          -> "residual_trunk_out"     # the 29-dof residual (PPO)
    x_priv_hat = DecoderHead(h)         -> "x_priv_hat"             # reconstructs the x_ref->x_priv brace

The decoder head regresses the WHOLE-BODY ``x_priv`` delta (position + orientation, see
``tasks.force_track.obs.compute_priv_wb_delta_obs``) under a supervised MSE aux loss. Its gradient
shapes the shared trunk so the policy head acts on ``x_priv``-aware features. The decoder head is NOT
fed into the policy head (representation-shaping only) -> zero deploy cost: it is train-only dead
weight at inference and the policy needs no new observation.

The target is STANDARDIZED per-element (running mean/std) before the MSE, so the recon term is O(1)
and stays comparable to the PPO objective in the shared-trunk gradient -- without this the raw x_priv
delta scale makes the recon loss dominate the actor loss (~100%) and the policy is never optimized.

    actor_loss = ppo_loss + bounds_loss + recon_coef * MSE(x_priv_hat, standardize(priv_wb_delta)) - entropy

Only the actor changes: the frozen flow, the critic, and PPO's residual ratio machinery are inherited
verbatim from :class:`ForceActionResidualModel` / :class:`ForceActionResidualAgent`. ``recon_coef``
must stay > 0 (else the decoder head is unused -> DDP would error on the unused parameters).
"""

from __future__ import annotations

import dataclasses
from dataclasses import dataclass, field
from typing import Dict, List, Tuple

import torch
from protomotions.agents.common.common import NormObsBase
from protomotions.agents.common.config import MLPLayerConfig, MLPWithConcatConfig
from protomotions.agents.ppo.agent import PPO
from protomotions.agents.utils.normalization import RunningMeanStd
from protomotions.agents.utils.training import get_activation_func
from tensordict import TensorDict
from tensordict.nn import TensorDictModuleBase
from torch import Tensor, nn

from tasks.common.force_action_residual_track import (
    ForceActionResidualAgent,
    ForceActionResidualAgentConfig,
)


# ======================================================================
# Two-head MLP (shared trunk -> policy head + reconstruction/decoder head)
# ======================================================================
@dataclass
class TwoHeadResidualMLPConfig(MLPWithConcatConfig):
    """Shared-trunk MLP with a policy head and a privileged-reconstruction decoder head.

    Reuses the base ``layers`` field as the SHARED TRUNK and ``num_out`` as the POLICY head width
    (the 29-dof residual). ``policy_head_layers`` / ``decoder_head_layers`` are the per-head hidden
    layers; ``recon_out_dim`` is the decoder output width (the whole-body x_priv delta, K bodies * 6).
    ``out_keys`` MUST be ``[policy_out_key, recon_out_key]`` in that order.
    """

    _target_: str = "tasks.common.two_head_residual_track.TwoHeadResidualMLP"
    policy_head_layers: List[MLPLayerConfig] = field(default_factory=list)
    decoder_head_layers: List[MLPLayerConfig] = field(default_factory=list)
    recon_out_dim: int = field(default=None, metadata={"help": "Decoder head output width (K*6)."})
    recon_out_key: str = field(default="x_priv_hat", metadata={"help": "TD key for the reconstruction."})

    def __post_init__(self):
        super().__post_init__()
        assert self.recon_out_dim is not None, "recon_out_dim must be provided"
        assert len(self.out_keys) == 2, "TwoHeadResidualMLP needs out_keys=[policy_out, recon_out]"


def _hidden_modules(layers: List[MLPLayerConfig]) -> List[nn.Module]:
    """LazyLinear + activation per layer (LayerNorm after the first if requested); no projection."""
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


class TwoHeadResidualMLP(TensorDictModuleBase):
    """Shared trunk feeding a policy head (``residual_trunk_out``) and a decoder head (``x_priv_hat``).

    Mirrors :class:`MLPWithConcat`'s obs handling (concat ``in_keys`` -> running-norm -> MLP) but
    exposes TWO output keys, so it cannot reuse ``MLPWithConcat`` (which asserts a single out_key).
    Lives inside the PPO actor, so it trains under the actor optimizer and is DDP-wrapped with it --
    no agent/model plumbing beyond the reconstruction loss.
    """

    config: TwoHeadResidualMLPConfig

    def __init__(self, config: TwoHeadResidualMLPConfig):
        super().__init__()
        self.config = config
        assert config.in_keys, "TwoHeadResidualMLP requires in_keys."
        self.norm = NormObsBase(config)
        self.trunk = _build_hidden(config.layers)
        self.policy_head = _build_head(config.policy_head_layers, config.num_out)
        self.decoder_head = _build_head(config.decoder_head_layers, config.recon_out_dim)
        # Per-element running mean/std for the reconstruction TARGET (the whole-body x_priv delta).
        # The decoder is trained against the STANDARDIZED target so the recon MSE is O(1) and stays
        # comparable to the PPO term, instead of the raw-delta scale that otherwise swamps the actor
        # loss (the shared trunk would be driven almost entirely by reconstruction). Lives in the
        # actor module so it is checkpointed with the model. Buffers are created EAGERLY (explicit
        # shape) rather than lazily: standardize_recon_target only runs in the training loss, so a
        # lazy normalizer would never materialize its buffers at inference -> load_state_dict would
        # then reject the checkpoint's recon_target_norm.* as unexpected keys.
        self.recon_target_norm = RunningMeanStd(
            fabric=None, shape=(config.recon_out_dim,), device="cpu", clamp_value=config.norm_clamp_value
        )
        self.in_keys = config.in_keys
        self.out_keys = config.out_keys

    def forward(self, tensordict: TensorDict) -> TensorDict:
        obs = torch.cat([tensordict[k] for k in self.config.in_keys], dim=-1)
        obs = self.norm(obs)  # running mean/std (+ record moments in train mode), like MLPWithConcat
        h = self.trunk(obs)
        tensordict[self.config.out_keys[0]] = self.policy_head(h)  # residual_trunk_out (policy mu)
        tensordict[self.config.out_keys[1]] = self.decoder_head(h)  # x_priv_hat (aux reconstruction)
        return tensordict

    def standardize_recon_target(self, target: Tensor) -> Tensor:
        """Standardize the reconstruction target with running per-element mean/std.

        Updates the running stats in train mode (same convention as ``NormObsBase``), so the decoder
        head is regressed against a zero-mean/unit-var target and the recon MSE is O(1).
        """
        out = self.recon_target_norm.normalize(target)
        if self.training:
            self.recon_target_norm.record_moments(target)
        return out


def zero_init_two_head_policy(model) -> None:
    """Zero the POLICY head's output layer so the residual starts at ~0 (frozen-base tracking).

    Two-head analogue of ``force_latent_track.zero_init_actor_head``: zeroes only the policy head's
    final Linear, leaving the decoder head normally initialized so it can learn the reconstruction.
    The heads are LazyLinear, materialized by the base agent's setup dummy pass, so this runs
    post-setup.
    """
    mu = model._actor.mu  # noqa: SLF001
    head = getattr(mu, "policy_head", None)
    if head is None:
        raise RuntimeError("expected a TwoHeadResidualMLP actor with a `policy_head` to zero-init")
    linears = [m for m in head.modules() if isinstance(m, nn.Linear)]
    if not linears:
        raise RuntimeError("could not find the policy head output Linear to zero-init")
    nn.init.zeros_(linears[-1].weight)
    nn.init.zeros_(linears[-1].bias)


# ======================================================================
# Config / Agent
# ======================================================================
@dataclass
class ForceTwoHeadResidualAgentConfig(ForceActionResidualAgentConfig):
    """Residual PPO + a supervised reconstruction loss on the actor's decoder head."""

    _target_: str = "tasks.common.two_head_residual_track.ForceTwoHeadResidualAgent"
    recon_coef: float = field(
        default=0.1,
        metadata={
            "help": (
                "Reconstruction-loss coefficient (>0). Applied to the STANDARDIZED-target MSE "
                "(O(1)), so this directly sets the recon term's share of the actor loss; ~0.05-0.1 keeps "
                "it comparable to the PPO/entropy terms rather than dominating."
            )
        },
    )
    recon_pred_key: str = field(default="x_priv_hat", metadata={"help": "Decoder-head output key."})
    recon_target_key: str = field(default="priv_wb_delta", metadata={"help": "Buffered supervised target obs key."})


class ForceTwoHeadResidualAgent(ForceActionResidualAgent):
    """Residual agent whose actor has a decoder head trained to reconstruct the x_priv brace.

    Two hooks over :class:`ForceActionResidualAgent`:
      * ``create_optimizers`` zero-inits the POLICY head (not the decoder head);
      * ``calculate_extra_actor_loss`` adds ``recon_coef * MSE(x_priv_hat, priv_wb_delta)`` on top of
        the inherited extras (L2C2). ``x_priv_hat`` is written fresh by the actor forward at the top
        of ``actor_step``; ``priv_wb_delta`` is a buffered privileged obs (in the critic's in_keys).
    """

    config: ForceTwoHeadResidualAgentConfig

    def create_optimizers(self, model):
        # Zero-init the POLICY head only (the base residual agent would zero a single `mu.mlp` that a
        # two-head actor doesn't have). Then run PPO's optimizer setup, skipping the base residual's
        # single-head zero-init.
        zero_init_two_head_policy(model)
        PPO.create_optimizers(self, model)

    def calculate_extra_actor_loss(self, batch_td) -> Tuple[Tensor, Dict]:
        extra_loss, log_dict = super().calculate_extra_actor_loss(batch_td)  # keep L2C2 etc.
        if self.config.recon_coef > 0:
            pred = batch_td[self.config.recon_pred_key]  # fresh from the actor forward this step
            target = batch_td[self.config.recon_target_key].detach()  # buffered whole-body x_priv delta
            # Standardize the target (per-element running mean/std) so the MSE is O(1) and does not
            # swamp the PPO term in the shared-trunk gradient. self.actor is the raw PPOActor (its
            # .logstd is used directly in actor_step), so .mu is the two-head trunk module.
            target = self.actor.mu.standardize_recon_target(target)
            recon = (pred - target).pow(2).mean()
            recon_weighted = self.config.recon_coef * recon
            extra_loss = extra_loss + recon_weighted
            log_dict["actor/recon_loss"] = recon.detach()
            log_dict["actor/recon_weighted"] = recon_weighted.detach()
            log_dict["actor/recon_target_std"] = target.std().detach()
        return extra_loss, log_dict


# ======================================================================
# Experiment helper: upgrade a built residual agent config to two-head + recon
# ======================================================================
def upgrade_agent_config_to_two_head(
    base_cfg: ForceActionResidualAgentConfig,
    *,
    recon_out_dim: int,
    recon_target_key: str = "priv_wb_delta",
    recon_coef: float = 0.1,
    trunk_layers: int = 4,
    trunk_units: int = 1024,
    head_layers: int = 2,
    head_units: int = 512,
) -> ForceTwoHeadResidualAgentConfig:
    """Convert a single-MLP residual agent config into the two-head reconstruction variant in place.

    Reuses the base actor's in_keys / normalization / residual width verbatim, splits the trunk into
    a shared trunk + policy head, adds the decoder head, retypes the agent to
    :class:`ForceTwoHeadResidualAgent`, and wires the buffered ``recon_target_key`` into the critic's
    in_keys so it is stored in the rollout buffer (available as the supervised label at update time).
    """
    old_mu = base_cfg.model.actor.mu_model
    assert isinstance(old_mu, MLPWithConcatConfig), "expected an MLPWithConcat actor trunk to upgrade"

    two_head_mu = TwoHeadResidualMLPConfig(
        in_keys=list(old_mu.in_keys),
        out_keys=["residual_trunk_out", "x_priv_hat"],
        normalize_obs=old_mu.normalize_obs,
        norm_clamp_value=old_mu.norm_clamp_value,
        num_out=old_mu.num_out,  # policy head width == residual dim (29)
        layers=[MLPLayerConfig(units=trunk_units, activation="relu") for _ in range(trunk_layers)],
        policy_head_layers=[MLPLayerConfig(units=head_units, activation="relu") for _ in range(head_layers)],
        decoder_head_layers=[MLPLayerConfig(units=head_units, activation="relu") for _ in range(head_layers)],
        recon_out_dim=recon_out_dim,
        recon_out_key="x_priv_hat",
    )

    # Copy every field of the built base config, then swap in the two-head-specific pieces. `_target_`
    # is a copied field, so it must be overridden to the two-head agent explicitly.
    fields = {f.name: getattr(base_cfg, f.name) for f in dataclasses.fields(base_cfg)}
    fields["_target_"] = "tasks.common.two_head_residual_track.ForceTwoHeadResidualAgent"
    new_cfg = ForceTwoHeadResidualAgentConfig(
        **fields,
        recon_coef=recon_coef,
        recon_pred_key="x_priv_hat",
        recon_target_key=recon_target_key,
    )
    new_cfg.model.actor.mu_model = two_head_mu

    # Buffer the reconstruction target: the critic is privileged, so adding it there stores it in the
    # rollout buffer (and harmlessly feeds the whole-body brace to the value function too).
    if recon_target_key not in new_cfg.model.critic.in_keys:
        new_cfg.model.critic.in_keys.append(recon_target_key)
    if recon_target_key not in new_cfg.model.in_keys:
        new_cfg.model.in_keys.append(recon_target_key)
    if "x_priv_hat" not in new_cfg.model.out_keys:
        new_cfg.model.out_keys.append("x_priv_hat")
    return new_cfg
