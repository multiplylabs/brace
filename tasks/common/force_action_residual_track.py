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
"""Task finetuning by an ACTION-space residual on a frozen flow+encoder+decoder policy.

Sibling of :mod:`tasks.common.force_latent_track`, but the new RL encoder predicts a
residual in **action space** (added AFTER the frozen decoder) instead of a residual in
latent space (added before it):

    a_p    = Flow(proprio)                     # frozen action base
    z_base = E_frozen(proprio, mimic_goal)     # frozen mimic latent (deterministic)
    a_base = Decoder(a_p, z_base)              # frozen FULL policy action (29-dof)
    da     ~ N(NewEncoder(task_obs), sigma)    # NEW encoder = RL policy (ACTION space, 29-dof)
    action = a_base + da                        # applied via BeyondMimic-PD

Because the whole frozen policy produces ``a_base`` and the actor's mean starts near zero,
``action ~ a_base`` at init -- the finetune begins exactly at the frozen policy and RL only
has to learn a small joint-space correction for the task (here: exerting a commanded hand
force while tracking). Nothing constrains ``da`` to the decoder's latent manifold (there is
no decoder involved in the residual), so the residual can, in principle, push the joints
anywhere -- ``bounds_loss`` on the residual keeps it moderate.

The RL acts in the 29-dof ACTION space: the actor (``_actor``) is a standard PPO actor with
``num_out = action_dim``, so PPO's clipped-ratio machinery operates over ``da``. The env
applies ``a_base + da`` as ``action``; because ``env.step`` and the buffer both read
``action``, the model emits the summed action as ``action`` and the residual as
``residual_action``, and the agent's ``actor_step`` computes the ratio over
``residual_action`` (mirrors :mod:`tasks.common.force_latent_track`, latent -> action).

Frozen: flow + mimic encoder + decoder (``requires_grad=False``, eval). Trainable: the new
actor (residual encoder + logstd) and the critic.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Optional, Tuple

import torch
from protomotions.agents.ppo.agent import PPO
from protomotions.agents.ppo.config import PPOAgentConfig, PPOModelConfig
from protomotions.agents.ppo.model import PPOModel
from protomotions.agents.utils.training import bounds_loss
from tensordict import TensorDict
from torch import Tensor

from tasks.common.force_latent_track import _load_frozen_flow, zero_init_actor_head


# ======================================================================
# Config
# ======================================================================
@dataclass
class ForceActionResidualModelConfig(PPOModelConfig):
    """PPO model config + the frozen flow_base_latent_decoder checkpoint.

    ``actor.num_out`` MUST equal the frozen model's action dim (the actor outputs the
    joint-space residual). ``flow_noise_dim`` is the flow base's action-space noise width
    (== the frozen model's ``num_out``); it seeds the flow ODE and is injected by the agent.
    """

    _target_: str = "tasks.common.force_action_residual_track.ForceActionResidualModel"
    flow_checkpoint: Optional[str] = None  # last.ckpt (its dir also holds resolved_configs_inference.pt)
    flow_noise_dim: int = 29


@dataclass
class ForceActionResidualAgentConfig(PPOAgentConfig):
    _target_: str = "tasks.common.force_action_residual_track.ForceActionResidualAgent"
    model: ForceActionResidualModelConfig = field(default_factory=ForceActionResidualModelConfig)


# ======================================================================
# Model
# ======================================================================
class ForceActionResidualModel(PPOModel):
    """PPO model whose actor outputs a joint-space residual added to a frozen policy's action."""

    config: ForceActionResidualModelConfig

    def __init__(self, config: ForceActionResidualModelConfig):
        super().__init__(config)  # builds self._actor (num_out=action_dim) + self._critic
        assert config.flow_checkpoint is not None, "flow_checkpoint must be set"

        self.frozen, self._proprio_dim, self._enc_in_dim = _load_frozen_flow(config.flow_checkpoint)
        self.proprio_keys: List[str] = list(self.frozen.proprio_keys)
        self.goal_keys: List[str] = list(self.frozen.goal_keys)
        self.action_dim = int(self.frozen.base_dim)
        self.flow_noise_dim = int(self.frozen.base_dim)
        assert config.actor.num_out == self.action_dim, (
            f"actor.num_out ({config.actor.num_out}) must equal the frozen model's action dim "
            f"({self.action_dim}) -- the actor outputs a joint-space residual"
        )
        assert self.frozen.base_dim == config.flow_noise_dim, (
            f"flow_noise_dim ({config.flow_noise_dim}) must equal the frozen model's action dim "
            f"({self.frozen.base_dim})"
        )

    def _proprio(self, td: TensorDict) -> Tensor:
        return torch.cat([td[k] for k in self.proprio_keys], dim=-1)

    def _enc_in(self, td: TensorDict) -> Tensor:
        return torch.cat([td[k] for k in self.proprio_keys + self.goal_keys], dim=-1)

    def forward(self, tensordict: TensorDict) -> TensorDict:
        # Frozen base action a_base FIRST. It depends only on proprio + mimic goal + initial_noise (NOT
        # on the residual), so computing it before the actor lets the residual encoder CONDITION on it
        # (opt-in: an experiment adds "a_base" to the encoder's in_keys, so the residual sees what the
        # frozen base commands instead of re-deriving it). Exposed as "a_base"; when the experiment also
        # lists it in the model out_keys it is buffered, so the update-time actor re-reads the same value.
        proprio = self._proprio(tensordict)
        enc_in = self._enc_in(tensordict)
        # Guard: the env must reproduce the frozen model's proprio/goal exactly (rich-obs
        # recipe), or the frozen normalizers/nets see off-distribution / wrong-width input.
        assert proprio.shape[-1] == self._proprio_dim, (
            f"proprio width {proprio.shape[-1]} != frozen flow cond dim {self._proprio_dim}; "
            "the force env must reuse the frozen model's rich-obs proprio."
        )
        assert enc_in.shape[-1] == self._enc_in_dim, (
            f"encoder-input width {enc_in.shape[-1]} != frozen encoder dim {self._enc_in_dim}; "
            "the force env must reuse the frozen model's proprio + mimic goal."
        )
        with torch.no_grad():
            z_base, _ = self.frozen.encoder(enc_in)  # deterministic mimic latent (mu)
            a_p = self.frozen.flow.sample(proprio, tensordict["initial_noise"])
            a_base = self.frozen.decoder(a_p, z_base)  # full frozen policy action (29-dof)
        tensordict["a_base"] = a_base

        # New encoder (PPO actor) -> joint-space residual: action=da (sample), mean_action=da_mean
        # (mean), neglogp over the residual. Stash da as residual_action (actor_step's ratio). Reads
        # a_base too when the experiment added it to the encoder's in_keys.
        tensordict = self._actor(tensordict)
        da = tensordict["action"]
        da_mean = tensordict["mean_action"]
        tensordict["residual_action"] = da

        # Env-space action = frozen base + learned residual (both "action" for rollout and
        # "mean_action" for eval). Safe for PPO -- actor_step recomputes the residual mean from
        # self.actor and takes the ratio over residual_action, never reading these sums.
        tensordict["action"] = a_base + da
        tensordict["mean_action"] = a_base + da_mean

        tensordict = self._critic(tensordict)
        return tensordict


# ======================================================================
# Agent
# ======================================================================
class ForceActionResidualAgent(PPO):
    """PPO whose ratio is over the joint-space residual; injects the flow base's noise.

    Hooks over stock PPO (identical lifecycle to :class:`ForceLatentTrackAgent`):
      * ``initial_noise`` (the flow base's ODE seed, action-space width) added to the obs each
        step, reseeded per env reset;
      * the residual is stored as ``residual_action`` and the clipped-surrogate ratio is
        computed over it (the env applies the summed ``action``).
    """

    config: ForceActionResidualAgentConfig

    def setup(self):
        self.initial_noise = torch.randn(
            self.num_envs, self.config.model.flow_noise_dim, dtype=torch.float, device=self.device
        )
        super().setup()

    def create_optimizers(self, model):
        # Zero-init the residual head (materialized by setup's dummy pass) BEFORE the optimizer
        # captures the params -> Delta a ~= 0 at init, so action = a_base (the frozen tracker)
        # and RL adds force from a clean start instead of first unlearning a random perturbation.
        zero_init_actor_head(model)
        super().create_optimizers(model)

    def add_agent_info_to_obs(self, obs):
        obs["initial_noise"] = self.initial_noise.clone()
        return obs

    def post_env_step_modifications(self, dones, terminated, extras):
        dones, terminated, extras = super().post_env_step_modifications(dones, terminated, extras)
        reset_ids = dones.nonzero(as_tuple=False).squeeze(-1)
        if reset_ids.numel() > 0:
            self.initial_noise[reset_ids] = torch.randn(
                reset_ids.shape[0], self.config.model.flow_noise_dim, device=self.device
            )
        return dones, terminated, extras

    def actor_step(self, batch_dict) -> Tuple[Tensor, dict]:
        """PPO actor update with the clipped-surrogate ratio taken over ``residual_action``.

        Identical to :meth:`PPOAgent.actor_step` except the current-policy log-prob is
        evaluated on the stored joint-space RESIDUAL, not the summed applied action.
        """
        batch_td = TensorDict(batch_dict, batch_size=batch_dict["action"].shape[0])
        batch_td = self.actor(batch_td)  # current policy: mean_action = residual mean

        mean_action = batch_td["mean_action"]  # residual (action-space) mean
        std = torch.exp(self.actor.logstd)
        dist = torch.distributions.Normal(mean_action, mean_action * 0 + std)
        current_neglogp = -dist.log_prob(batch_dict["residual_action"]).sum(dim=-1)

        ratio = torch.exp(batch_dict["neglogp"] - current_neglogp)
        surr1 = batch_dict["advantages"] * ratio
        surr2 = batch_dict["advantages"] * torch.clamp(ratio, 1.0 - self.e_clip, 1.0 + self.e_clip)
        ppo_loss = torch.max(-surr1, -surr2)
        clipped = (torch.abs(ratio - 1.0) > self.e_clip).detach().float().mean()

        if self.config.bounds_loss_coef > 0:
            b_loss = bounds_loss(mean_action) * self.config.bounds_loss_coef
        else:
            b_loss = torch.zeros(self.num_envs, device=self.device)

        actor_ppo_loss = ppo_loss.mean()
        b_loss = b_loss.mean()
        extra_loss, extra_actor_log_dict = self.calculate_extra_actor_loss(batch_td)
        actor_loss = actor_ppo_loss + b_loss + extra_loss

        if self.config.model.actor.learnable_std:
            entropy_loss = dist.entropy().sum(dim=-1).mean()
            actor_loss = actor_loss - self.config.entropy_coef * entropy_loss
        else:
            entropy_loss = torch.tensor(0.0, device=self.device)

        log_dict = {
            "actor/ppo_loss": actor_ppo_loss.detach(),
            "actor/bounds_loss": b_loss.detach(),
            "actor/extra_loss": extra_loss.detach(),
            "actor/entropy_loss": entropy_loss.detach(),
            "actor/clip_frac": clipped.detach(),
            "losses/actor_loss": actor_loss.detach(),
        }
        if self.config.model.actor.learnable_std:
            log_dict["actor/std_mean"] = std.mean().detach()
        log_dict.update(extra_actor_log_dict)

        if self.config.adaptive_lr.enabled:
            log_dict["actor/kl"] = self._compute_kl(
                batch_dict["mean_action"].detach(), mean_action.detach(), std.detach()
            )
        return actor_loss, log_dict
