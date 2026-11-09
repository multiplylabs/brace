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
"""RL over a FROZEN flow prior + a freshly-learned goal decoder (PPO).

The counterpart to the DAgger/BC distillation in
:mod:`tasks.common.flow_base_decoder`: there, a proprio-only flow base
``a_p ~ Flow(s_p)`` and a goal decoder were learned jointly by imitating a frozen
mimic teacher. Here we **reuse that distilled flow base as a frozen module** and
learn a **new goal decoder end-to-end with reinforcement learning** (PPO), against
the hand-force + smoothness reward stack of the force experiments. Nothing is
distilled -- the flow prior only supplies its (frozen) proprioceptive
action-marginal ``a_p`` as a feature; the decoder is what RL optimizes.

Shape (mirrors OmniXtreme's "flow base + decoder", but RL not BC):

* **Frozen flow base** ``a_p ~ Flow(s_p)`` -- a :class:`tasks.common.flow_prior.FlowPrior`
  whose weights (net + conditioning normalizer) are loaded from a
  ``flow_base_decoder`` distillation checkpoint and never updated. Conditioned on
  the SAME proprio the distillation used (reduced-coords + a 1-step processed-action
  history), so its input distribution is identical to training. Sampling is under
  ``no_grad`` and the output is detached -- no gradient ever reaches the flow.
* **Learned goal decoder** ``a_t = Decoder(a_p, s_cond)`` -- a plain MLP mapping the
  (frozen, detached) base action ``a_p`` plus the conditioning ``s_cond`` (the force
  experiment's actor inputs: reduced-coords + mimic target poses + a deeper
  processed-action history + hand force cmd/meas) to the 29-DoF BeyondMimic-PD action.
  This is the actor's mean-action head (``mu``); PPO trains it (and the action log-std
  and the critic) with the reward signal. "Direct decode" -- ``a_p`` is a feature, not
  an additive residual.

The decoder is dropped into a stock :class:`protomotions.agents.ppo.model.PPOModel`
as the actor's ``mu`` submodule, so the whole L2C2 / advantage-norm / clipping PPO
machinery is reused unchanged. The agent subclass only:

1. carries an external per-episode flow base noise (``initial_noise``, seeded on reset)
   so ``a_p`` is reproducible between rollout and the PPO minibatch replays, and
2. loads + freezes the flow weights after lazy-materialization but before the
   actor optimizer / DDP wrapping, and excludes the frozen flow from the optimizer.
"""

from __future__ import annotations

import logging
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional

import torch
from protomotions.agents.common.common import NormObsBase
from protomotions.agents.common.config import NormObsBaseConfig
from protomotions.agents.ppo.agent import PPO
from protomotions.agents.ppo.config import PPOAgentConfig
from protomotions.agents.utils.training import get_activation_func
from tensordict import TensorDict
from tensordict.nn import TensorDictModuleBase
from torch import Tensor, nn

from tasks.common.flow_prior import FlowPrior, FlowPriorConfig

log = logging.getLogger(__name__)

# Prefix under which the flow sub-module is stored inside a flow_base_decoder
# distillation checkpoint's ["model"] state dict (FlowBaseDecoderModel.flow).
_FLOW_PREFIX = "flow."


# ======================================================================
# Actor mu-model: frozen flow base + learned goal decoder
# ======================================================================
@dataclass
class FrozenFlowDecoderConfig(NormObsBaseConfig):
    """Config for :class:`FrozenFlowDecoder` (the PPO actor's ``mu`` submodule)."""

    _target_: str = "tasks.common.flow_prior_rl.FrozenFlowDecoder"

    # Full set of observation keys this module reads (proprio + decoder + noise);
    # PPOActor exposes these as the actor's in_keys (used by L2C2 to build the clean pass).
    in_keys: List[str] = field(default_factory=list)
    out_keys: List[str] = field(default_factory=lambda: ["mu_out"])

    # Flow base conditioning -- MUST match the distilled flow's proprio (reduced-coords
    # + 1-step processed-action history) so the checkpoint loads and the input dist matches.
    proprio_keys: List[str] = field(default_factory=list)
    # Decoder conditioning -- the force experiment's actor inputs (goal signals).
    decoder_keys: List[str] = field(default_factory=list)

    num_out: int = 29  # 29-DoF action; also the flow base output ("a_p") width.
    decoder_units: int = 1024
    decoder_layers: int = 4
    activation: str = "relu"

    noise_key: str = "initial_noise"
    flow_prior: FlowPriorConfig = field(default_factory=FlowPriorConfig)


class FrozenFlowDecoder(TensorDictModuleBase):
    """``mu = Decoder(a_p, s_cond)`` with ``a_p ~ Flow(s_p)`` frozen and detached.

    Writes the mean action to ``out_keys[0]``. The flow is kept in eval mode for its
    entire lifetime (via the ``train`` override) so its conditioning normalizer never
    records moments and no gradient/DDP-sync touches the frozen parameters.
    """

    def __init__(self, config: FrozenFlowDecoderConfig):
        super().__init__()
        assert config.proprio_keys, "FrozenFlowDecoder requires proprio_keys"
        assert config.decoder_keys, "FrozenFlowDecoder requires decoder_keys"
        self.config = config
        self.proprio_keys = list(config.proprio_keys)
        self.decoder_keys = list(config.decoder_keys)
        self.noise_key = config.noise_key
        self.base_dim = config.num_out

        self.in_keys = list(config.in_keys)
        self.out_keys = list(config.out_keys)
        self.out_key = self.out_keys[0]

        # Frozen flow base over the 29-DoF action, conditioned on proprio only.
        flow_cfg = config.flow_prior
        flow_cfg.latent_dim = config.num_out
        self.flow = FlowPrior(flow_cfg)

        # Learned decoder: normalize the goal conditioning, concat the (detached) base
        # action a_p, MLP -> 29-DoF mean action. Direct decode (a_p is a feature).
        self.cond_norm = NormObsBase(
            NormObsBaseConfig(normalize_obs=config.normalize_obs, norm_clamp_value=config.norm_clamp_value)
        )
        layers: List[nn.Module] = []
        for _ in range(config.decoder_layers):
            layers.append(nn.LazyLinear(config.decoder_units))
            layers.append(get_activation_func(config.activation))
        self.backbone = nn.Sequential(*layers)
        self.head = nn.Linear(config.decoder_units, config.num_out)

        self._flow_materialized = False

    def train(self, mode: bool = True):
        # The flow prior is frozen: keep it in eval so its cond-normalizer never records
        # running moments (no spurious fabric all-reduce) regardless of the parent's mode.
        super().train(mode)
        self.flow.eval()
        return self

    def _proprio(self, td: TensorDict) -> Tensor:
        return torch.cat([td[k] for k in self.proprio_keys], dim=-1)

    def _cond(self, td: TensorDict) -> Tensor:
        return torch.cat([td[k] for k in self.decoder_keys], dim=-1)

    def _base_noise(self, td: TensorDict, proprio: Tensor) -> Tensor:
        if self.noise_key in td.keys():
            return td[self.noise_key]
        # Fallback (e.g. the base agent's setup dummy pass builds obs without it).
        return torch.randn(proprio.shape[0], self.base_dim, device=proprio.device, dtype=proprio.dtype)

    def load_and_freeze_flow(self, checkpoint_path: Optional[str], device: torch.device) -> None:
        """Load the flow weights from a distillation checkpoint and freeze them.

        Must run AFTER lazy materialization (the base agent's setup dummy pass) and
        BEFORE the actor optimizer / DDP wrapping. Always freezes (so DDP ignores the
        params); only loads weights when the checkpoint file is present -- absent is
        fine for inference/resume, where the trained checkpoint already carries the
        (frozen) flow weights.
        """
        if checkpoint_path and os.path.isfile(checkpoint_path):
            path = Path(checkpoint_path).resolve()
            log.info("Loading frozen flow prior from %s", path)
            state = torch.load(path, map_location=device, weights_only=False)
            model_sd = state["model"] if "model" in state else state
            filtered = {k[len(_FLOW_PREFIX) :]: v for k, v in model_sd.items() if k.startswith(_FLOW_PREFIX)}
            assert filtered, (
                f"No '{_FLOW_PREFIX}' keys in {path}; is this a flow_base_decoder "
                "distillation checkpoint (FlowBaseDecoderModel with a FlowPrior 'flow')?"
            )
            missing, unexpected = self.flow.load_state_dict(filtered, strict=False)
            if unexpected:
                raise RuntimeError(f"Unexpected keys loading flow prior: {unexpected}")
            if missing:
                log.warning("Flow prior load missing keys (kept init): %s", missing)
            log.info("Frozen flow prior loaded (%d tensors).", len(filtered))
        else:
            log.warning(
                "Flow prior checkpoint %r not found; freezing current flow weights "
                "as-is. Fine for inference/resume; FATAL for a fresh training run "
                "(set a valid agent.flow_checkpoint / FLOW_PRIOR_CHECKPOINT).",
                checkpoint_path,
            )
        for p in self.flow.parameters():
            p.requires_grad_(False)
        self.flow.eval()

    def forward(self, tensordict: TensorDict) -> TensorDict:
        proprio = self._proprio(tensordict)
        cond = self._cond(tensordict)

        if not self._flow_materialized:
            self.flow.materialize(proprio.detach())
            self._flow_materialized = True

        # a_p ~ Flow(s_p): frozen, no grad, detached -> the flow is a fixed feature source.
        with torch.no_grad():
            base_action = self.flow.sample(proprio, self._base_noise(tensordict, proprio))
        base_action = base_action.detach()

        cond = self.cond_norm(cond)
        mu = self.head(self.backbone(torch.cat([base_action, cond], dim=-1)))
        tensordict[self.out_key] = mu
        return tensordict


# ======================================================================
# Agent: PPO with the frozen-flow noise lifecycle + optimizer/freeze plumbing
# ======================================================================
@dataclass
class FlowPriorRLAgentConfig(PPOAgentConfig):
    _target_: str = "tasks.common.flow_prior_rl.FlowPriorRLPPO"

    # Distillation checkpoint supplying the frozen flow prior (flow.* under ["model"]).
    flow_checkpoint: Optional[str] = None
    # Width of the external flow base noise (== action dim / flow latent_dim).
    noise_dim: int = 29


class FlowPriorRLPPO(PPO):
    """PPO whose actor mean is a frozen flow base + a learned goal decoder."""

    config: FlowPriorRLAgentConfig

    def setup(self):
        # External per-episode flow base noise (the ODE start; ONNX-input analogue),
        # seeded ~N(0, I) and held fixed within an episode (reseeded on reset) so a_p is
        # temporally coherent AND reproducible when the PPO minibatch replays stored obs.
        self.initial_noise = torch.randn(self.num_envs, self.config.noise_dim, dtype=torch.float, device=self.device)
        super().setup()

    def add_agent_info_to_obs(self, obs):
        obs["initial_noise"] = self.initial_noise.clone()
        return obs

    def post_env_step_modifications(self, dones, terminated, extras):
        dones, terminated, extras = super().post_env_step_modifications(dones, terminated, extras)
        reset_ids = dones.nonzero(as_tuple=False).squeeze(-1)
        if reset_ids.numel() > 0:
            self.initial_noise[reset_ids] = torch.randn(reset_ids.shape[0], self.config.noise_dim, device=self.device)
        return dones, terminated, extras

    def create_optimizers(self, model):
        # Lazy modules are materialized by now (the base setup dummy pass). Load + freeze
        # the flow BEFORE the actor optimizer is built and the actor is DDP-wrapped: its
        # params become requires_grad=False, so DDP's reducer ignores them and the Adam
        # step never touches them (grad stays None). Then delegate to the stock PPO
        # actor/critic optimizer setup unchanged.
        mu = model.get_submodule("_actor.mu")
        assert isinstance(
            mu, FrozenFlowDecoder
        ), f"FlowPriorRLPPO expects a FrozenFlowDecoder actor mu-model, got {type(mu).__name__}"
        mu.load_and_freeze_flow(self.config.flow_checkpoint, self.device)
        super().create_optimizers(model)
