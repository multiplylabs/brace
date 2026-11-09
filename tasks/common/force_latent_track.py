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
"""Task finetuning in a frozen flow-base + encoder + decoder latent space (force tracking).

Reuses the frozen motor primitives from a trained ``flow_base_latent_decoder`` checkpoint
(:mod:`tasks.common.flow_base_latent_decoder`, e.g. ``g1_flow_enc``) -- the proprio-only
flow **base** ``a_p ~ Flow(s_p)``, the mimic **encoder** ``E(s_p, s_g)`` and the
**decoder** ``D(a_p, z)`` -- and trains a NEW encoder (an RL task policy) on top of them
for a downstream task. Here the task is BeyondMimic motion tracking **while exerting a
commanded hand force** (see ``experiments/force_cntrl/mlp_bm_force_latent_track.py``).

Design ("latent residual around the frozen mimic encoder"). Unlike
:mod:`tasks.common.latent_track` (whose frozen flow predicts the *latent*, so it residuals
around a flow-prior *sample*), this model's flow predicts the *action* ``a_p``; the base
latent comes from the frozen mimic encoder instead:

    a_p    = Flow(proprio)                         # frozen action base (seeded by initial_noise)
    z_base = E_frozen(proprio, mimic_goal)         # frozen mimic-encoder latent (deterministic, z=mu)
    z_task ~ N(NewEncoder(task_obs), sigma)        # NEW encoder = RL policy (LATENT space)
    z      = z_base + z_task                        # residual
    action = Decoder(a_p, z)                        # frozen -> applied via BeyondMimic-PD

Because the latent is *open* (the flow_base_latent_decoder checkpoint was trained without a
KL prior), the decoder's valid latent region is exactly the manifold the mimic encoder
produced. Residualing around ``z_base`` keeps ``z`` in that region, so a small ``z_task`` is
in-distribution for the frozen decoder from step 0 (a fresh full-latent policy would have no
anchor to that region and would flail).

The RL acts in the 32-d LATENT space: the actor (``_actor``) is a standard PPO actor whose
``num_out`` is the latent dim, so PPO's clipped-ratio machinery operates over ``z_task``. The
environment applies the **decoded** 29-dof ``action`` via the stock BM-PD pipeline; because
``env.step`` and the experience buffer both read ``action``, the model emits the decoded
action as ``action`` and the latent as ``latent_action``, and the agent's ``actor_step``
computes the ratio over ``latent_action`` (mirrors :mod:`tasks.common.latent_track`).

Frozen: flow + mimic encoder + decoder (``requires_grad=False``, eval). Trainable: the new
actor (encoder trunk + latent logstd) and the critic.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional, Tuple

import torch
from protomotions.agents.ppo.agent import PPO
from protomotions.agents.ppo.config import PPOAgentConfig, PPOModelConfig
from protomotions.agents.ppo.model import PPOModel
from protomotions.agents.utils.training import bounds_loss
from protomotions.utils.hydra_replacement import get_class
from tensordict import TensorDict
from torch import Tensor

from tasks.common.flow_base_latent_decoder import FlowBaseLatentDecoderModel, FlowBaseLatentDecoderModelConfig


# ======================================================================
# Config
# ======================================================================
@dataclass
class ForceLatentTrackModelConfig(PPOModelConfig):
    """PPO model config + the frozen flow_base_latent_decoder checkpoint (flow+encoder+decoder).

    ``actor.num_out`` MUST equal ``latent_dim`` (the actor outputs the latent residual, not
    joint actions). ``flow_noise_dim`` is the flow base's action-space noise width (== the
    frozen model's ``num_out``, 29); it seeds the flow ODE and is injected by the agent.
    """

    _target_: str = "tasks.common.force_latent_track.ForceLatentTrackModel"
    flow_checkpoint: Optional[str] = None  # last.ckpt (its dir also holds resolved_configs_inference.pt)
    latent_dim: int = 32
    flow_noise_dim: int = 29


@dataclass
class ForceLatentTrackAgentConfig(PPOAgentConfig):
    _target_: str = "tasks.common.force_latent_track.ForceLatentTrackAgent"
    model: ForceLatentTrackModelConfig = field(default_factory=ForceLatentTrackModelConfig)


# ======================================================================
# Frozen flow-primitive loader
# ======================================================================
def zero_init_actor_head(model) -> None:
    """Zero the residual actor's output layer so it starts at ~0.

    The new encoder outputs a RESIDUAL (latent or joint-space) added to the frozen base;
    a random-init head perturbs the frozen (motion-tracking) base from step 0, which RL must
    first unlearn. Zeroing the final Linear makes the mean residual 0 at init -> the policy
    begins exactly at the frozen base and learns to add force from there. The head is a
    LazyLinear, materialized by the base agent's setup dummy pass, so this runs post-setup.
    """
    from torch import nn

    linears = [m for m in model._actor.mu.mlp if isinstance(m, nn.Linear)]  # noqa: SLF001
    if not linears:
        raise RuntimeError("could not find the actor mu output Linear to zero-init")
    nn.init.zeros_(linears[-1].weight)
    nn.init.zeros_(linears[-1].bias)


def _resolve_flow_ckpt(flow_checkpoint: str) -> Path:
    """Resolve the flow checkpoint path (abs, cwd-relative, or bundle-shipped).

    RESUME-ROBUST: a config baked on a PRIOR previous job session stores an ABSOLUTE path into that
    session's working dir (``/tmp/ray/session_<ts>/.../pkg_<hash>/teacher_checkpoints/<name>/last.ckpt``),
    which is GONE on a later resume (new session hash) -- and ``root / <abs>`` just yields the abs path
    again, so the plain search can't recover it. When the stored path is missing, fall back to its
    bundle-relative suffix (``teacher_checkpoints/<name>/...`` or ``flow_checkpoints/...``) resolved
    against the CURRENT bundle roots: the submit re-ships the flow dir there every session.
    """
    p = Path(flow_checkpoint)
    if p.is_file():
        return p
    roots = [Path(__file__).resolve().parents[2]]  # bundle root (tasks/common/.. -> root)
    pm = os.environ.get("PM_ASSET_ROOT")
    if pm:
        roots.append(Path(pm))
    for root in roots:
        cand = root / flow_checkpoint
        if cand.is_file():
            return cand
    # Stale absolute path from a prior session -> re-resolve by the shipped-dir suffix.
    for anchor in ("teacher_checkpoints", "flow_checkpoints"):
        if anchor in p.parts:
            rel = Path(*p.parts[p.parts.index(anchor) :])
            for root in roots:
                cand = root / rel
                if cand.is_file():
                    return cand
    raise FileNotFoundError(
        f"flow_checkpoint not found: {flow_checkpoint!r} (tried cwd + {[str(r) for r in roots]}). "
        "Ship the flow_base_latent_decoder checkpoint dir (submit sets FLOW_CHECKPOINT_SRC) and point "
        "FLOW_CHECKPOINT at flow_checkpoints/<name>/last.ckpt."
    )


def _load_frozen_flow(flow_checkpoint: str) -> Tuple[FlowBaseLatentDecoderModel, int, int]:
    """Rebuild the flow_base_latent_decoder model, load weights, freeze. Returns
    ``(model, proprio_dim, enc_in_dim)`` for the caller's shape guards."""
    ckpt_path = _resolve_flow_ckpt(flow_checkpoint)
    resolved = torch.load(ckpt_path.parent / "resolved_configs_inference.pt", map_location="cpu", weights_only=False)
    flow_cfg: FlowBaseLatentDecoderModelConfig = resolved["agent"].model

    model: FlowBaseLatentDecoderModel = get_class(flow_cfg._target_)(config=flow_cfg)
    model.eval()

    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)["model"]
    # Exact input widths from the checkpoint's normalizer buffers (fail loudly if absent).
    proprio_dim = ck["flow.cond_norm.mean"].shape[0]
    enc_in_dim = ck["encoder.norm.running_obs_norm.mean"].shape[0]
    num_out = flow_cfg.num_out
    latent_dim = flow_cfg.latent_dim

    with torch.no_grad():
        prop = torch.zeros(1, proprio_dim)
        model.flow.materialize(prop)  # flow net lazy params
        model.flow.sample(prop, torch.zeros(1, num_out))  # flow cond-normalizer buffers
        model.encoder(torch.zeros(1, enc_in_dim))  # encoder norm + lazy params
        model.decoder(torch.zeros(1, num_out), torch.zeros(1, latent_dim))  # decoder lazy params

    missing, _ = model.load_state_dict(ck, strict=False)
    bad = [k for k in missing if k.startswith(("flow.", "encoder.", "decoder."))]
    if bad:
        raise ValueError(f"Frozen flow load missing flow/encoder/decoder params: {bad}")

    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    return model, int(proprio_dim), int(enc_in_dim)


# ======================================================================
# Model
# ======================================================================
class ForceLatentTrackModel(PPOModel):
    """PPO model whose actor outputs a latent residual decoded by a frozen flow+encoder+decoder."""

    config: ForceLatentTrackModelConfig

    def __init__(self, config: ForceLatentTrackModelConfig):
        super().__init__(config)  # builds self._actor (num_out=latent_dim) + self._critic
        assert config.flow_checkpoint is not None, "flow_checkpoint must be set"
        self.latent_dim = int(config.latent_dim)
        assert (
            config.actor.num_out == self.latent_dim
        ), f"actor.num_out ({config.actor.num_out}) must equal latent_dim ({self.latent_dim})"

        self.frozen, self._proprio_dim, self._enc_in_dim = _load_frozen_flow(config.flow_checkpoint)
        self.proprio_keys: List[str] = list(self.frozen.proprio_keys)
        self.goal_keys: List[str] = list(self.frozen.goal_keys)
        self.flow_noise_dim = int(self.frozen.base_dim)
        assert self.frozen.base_dim == config.flow_noise_dim, (
            f"flow_noise_dim ({config.flow_noise_dim}) must equal the frozen model's action dim "
            f"({self.frozen.base_dim})"
        )

    def _proprio(self, td: TensorDict) -> Tensor:
        return torch.cat([td[k] for k in self.proprio_keys], dim=-1)

    def _enc_in(self, td: TensorDict) -> Tensor:
        return torch.cat([td[k] for k in self.proprio_keys + self.goal_keys], dim=-1)

    def forward(self, tensordict: TensorDict) -> TensorDict:
        # New encoder (PPO actor) -> latent residual: action=z_task (sample), mean_action=z_mean
        # (mean), neglogp over the latent. Stash z_task as latent_action (actor_step's ratio).
        tensordict = self._actor(tensordict)
        z_task = tensordict["action"]
        z_mean = tensordict["mean_action"]
        tensordict["latent_action"] = z_task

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
            action_dec = self.frozen.decoder(a_p, z_base + z_task)
            mean_action_dec = self.frozen.decoder(a_p, z_base + z_mean)

        # Both "action" (rollout env.step) and "mean_action" (eval env.step) must be ENV-space
        # (29-dof): emit the DECODED action/mean, not the latent. Safe for PPO -- actor_step
        # recomputes the latent mean from self.actor and takes the ratio over latent_action.
        tensordict["action"] = action_dec
        tensordict["mean_action"] = mean_action_dec

        tensordict = self._critic(tensordict)
        return tensordict


# ======================================================================
# Agent
# ======================================================================
class ForceLatentTrackAgent(PPO):
    """PPO whose ratio is over the latent residual; injects the flow base's action-space noise.

    Hooks over stock PPO:
      * ``initial_noise`` (the flow base's ODE seed, action-space width) added to the obs each
        step, reseeded per env reset (temporally coherent within an episode);
      * the latent residual is stored as ``latent_action`` and the clipped-surrogate ratio is
        computed over it (the env applies the decoded ``action``).
    """

    config: ForceLatentTrackAgentConfig

    def setup(self):
        # Action-space noise (flow_noise_dim == frozen model num_out), NOT latent_dim.
        self.initial_noise = torch.randn(
            self.num_envs, self.config.model.flow_noise_dim, dtype=torch.float, device=self.device
        )
        super().setup()

    def create_optimizers(self, model):
        # Zero-init the residual head (materialized by setup's dummy pass) BEFORE the optimizer
        # captures the params -> z_task ~= 0 at init, so z = z_base and the decode starts at the
        # frozen mimic-tracking action.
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
        """PPO actor update with the clipped-surrogate ratio taken over ``latent_action``.

        Identical to :meth:`PPOAgent.actor_step` except the current-policy log-prob is
        evaluated on the stored LATENT residual, not the decoded joint action.
        """
        batch_td = TensorDict(batch_dict, batch_size=batch_dict["action"].shape[0])
        batch_td = self.actor(batch_td)  # current policy: mean_action = latent mean

        mean_action = batch_td["mean_action"]  # latent-space mean
        std = torch.exp(self.actor.logstd)
        dist = torch.distributions.Normal(mean_action, mean_action * 0 + std)
        current_neglogp = -dist.log_prob(batch_dict["latent_action"]).sum(dim=-1)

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
