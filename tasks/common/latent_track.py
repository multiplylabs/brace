"""PULSE-style task finetuning in a frozen flow-prior latent space (motion tracking).

Reuses the frozen motor primitives from a trained flow-distill checkpoint
(:mod:`tasks.common.flow_distill`) -- the flow **prior** ``p(z|proprio)`` and the
**decoder** ``pi(a|proprio,z)`` -- and trains a NEW encoder (a task policy) on top of
them with RL (PPO), for a downstream task. Here the task is motion tracking with the
same obs/rewards as ``experiments/mimic/mlp_bm_l2c2_global_track.py``.

Design ("residual around a prior sample", mirroring PULSE downstream RL where the task
policy outputs a residual and the frozen decoder maps latent -> action, humanoid_z.py):

    z_prior = flow_prior.sample(proprio, initial_noise)   # frozen, motion-manifold base
    z_task  ~ N(encoder(task_obs), sigma)                 # NEW encoder = RL policy (LATENT space)
    z       = z_prior + z_task                            # residual
    action  = decoder(proprio, z)                         # frozen -> applied via BeyondMimic-PD

The RL acts in the 32-d LATENT space: the actor (``_actor``) is a standard PPO actor
whose ``num_out`` is the latent dim, so PPO's clipped-ratio machinery operates over the
latent residual ``z_task``. The environment applies the **decoded** 29-dof ``action``
via the stock BM-PD pipeline. Because ``env.step`` and the experience buffer both read
``action``, the model emits the decoded action as ``action`` and the latent as
``latent_action``; the agent's ``actor_step`` computes the ratio over ``latent_action``.

Frozen: prior + decoder (loaded from ``flow_checkpoint``, ``requires_grad=False``, eval).
Trainable: the actor (encoder trunk + latent logstd) and the critic.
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

from tasks.common.flow_distill import FlowDistillModel, FlowDistillModelConfig


# ======================================================================
# Config
# ======================================================================
@dataclass
class LatentResidualTrackModelConfig(PPOModelConfig):
    """PPO model config + the frozen flow-distill checkpoint providing prior+decoder.

    ``actor.num_out`` MUST equal ``latent_dim`` (the actor outputs the latent residual,
    not joint actions). ``critic`` is unchanged from the mimic task.
    """

    _target_: str = "tasks.common.latent_track.LatentResidualTrackModel"
    flow_checkpoint: Optional[str] = None  # last.ckpt (its dir also holds resolved_configs_inference.pt)
    latent_dim: int = 32


@dataclass
class LatentResidualTrackAgentConfig(PPOAgentConfig):
    _target_: str = "tasks.common.latent_track.LatentResidualTrackAgent"
    model: LatentResidualTrackModelConfig = field(default_factory=LatentResidualTrackModelConfig)


# ======================================================================
# Frozen flow-primitive loader
# ======================================================================
def _resolve_flow_ckpt(flow_checkpoint: str) -> Path:
    """Resolve the flow checkpoint path (abs, cwd-relative, or bundle-shipped).

    On the job runtime worker the checkpoint is shipped into the bundle at
    ``teacher_checkpoints/<name>/`` and FLOW_CHECKPOINT is a relative path; resolve
    it against the bundle root (parents[2] of this file) then PM_ASSET_ROOT.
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
    raise FileNotFoundError(
        f"flow_checkpoint not found: {flow_checkpoint!r} (tried cwd + {[str(r) for r in roots]}). "
        "Ensure the flow-distill checkpoint dir shipped (submit sets TEACHER_CHECKPOINT_SRC / "
        "FLOW_CKPT_SRC) and FLOW_CHECKPOINT points at teacher_checkpoints/<name>/last.ckpt."
    )


def _load_frozen_flow(flow_checkpoint: str) -> FlowDistillModel:
    """Rebuild the flow-distill model, load weights, freeze (prior + decoder are used)."""
    ckpt_path = _resolve_flow_ckpt(flow_checkpoint)
    resolved = torch.load(ckpt_path.parent / "resolved_configs_inference.pt", map_location="cpu", weights_only=False)
    flow_cfg: FlowDistillModelConfig = resolved["agent"].model

    model: FlowDistillModel = get_class(flow_cfg._target_)(config=flow_cfg)
    model.eval()

    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)["model"]
    proprio_dim = ck["decoder.mlp.0.weight"].shape[1] - flow_cfg.latent_dim
    with torch.no_grad():
        prop = torch.zeros(1, proprio_dim)
        model.flow_prior.materialize(prop)
        model.decoder(prop, model.flow_prior.sample(prop, torch.zeros(1, flow_cfg.latent_dim)))
    missing, _ = model.load_state_dict(ck, strict=False)
    bad = [k for k in missing if k.startswith(("decoder.", "flow_prior."))]
    if bad:
        raise ValueError(f"Frozen flow load missing prior/decoder params: {bad}")

    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    return model


# ======================================================================
# Model
# ======================================================================
class LatentResidualTrackModel(PPOModel):
    """PPO model whose actor outputs a latent residual decoded by a frozen prior+decoder.

    ``_actor`` (standard PPO actor, ``num_out = latent_dim``) is the trainable task
    policy in latent space; ``_critic`` is the trainable value net. The frozen flow
    prior + decoder turn the latent residual into the applied joint action.
    """

    config: LatentResidualTrackModelConfig

    def __init__(self, config: LatentResidualTrackModelConfig):
        super().__init__(config)  # builds self._actor (num_out=latent_dim) + self._critic
        assert config.flow_checkpoint is not None, "flow_checkpoint must be set"
        self.latent_dim = int(config.latent_dim)
        assert (
            config.actor.num_out == self.latent_dim
        ), f"actor.num_out ({config.actor.num_out}) must equal latent_dim ({self.latent_dim})"

        self.frozen = _load_frozen_flow(config.flow_checkpoint)
        self.proprio_keys: List[str] = list(self.frozen.proprio_keys)

    def _proprio(self, td: TensorDict) -> Tensor:
        return torch.cat([td[k] for k in self.proprio_keys], dim=-1)

    def forward(self, tensordict: TensorDict) -> TensorDict:
        # Actor -> latent residual: the PPO actor sets action=z_task (latent sample),
        # mean_action=z_mean (latent mean), neglogp over the latent. Stash the latent
        # sample as latent_action (the agent's actor_step computes the clipped ratio
        # over it).
        tensordict = self._actor(tensordict)
        z_task = tensordict["action"]
        z_mean = tensordict["mean_action"]
        tensordict["latent_action"] = z_task

        proprio = self._proprio(tensordict)
        with torch.no_grad():
            z_prior = self.frozen.flow_prior.sample(proprio, tensordict["initial_noise"])
            action_dec = self.frozen.decoder(proprio, z_prior + z_task)
            mean_action_dec = self.frozen.decoder(proprio, z_prior + z_mean)

        # Both "action" (env.step during rollout) and "mean_action" (env.step during
        # evaluation) must be ENV-space (29-dof) -- so emit the DECODED action/mean, not
        # the latent. Safe for PPO: actor_step recomputes the latent mean from
        # self.actor and takes the ratio over latent_action, so it never reads this
        # decoded mean_action. (adaptive_lr, if ever enabled, would -- it is off here.)
        tensordict["action"] = action_dec
        tensordict["mean_action"] = mean_action_dec

        # Critic value.
        tensordict = self._critic(tensordict)
        return tensordict


# ======================================================================
# Agent
# ======================================================================
class LatentResidualTrackAgent(PPO):
    """PPO whose ratio is over the latent residual; injects the prior's base noise.

    Hooks over stock PPO:
      * ``initial_noise`` (the flow prior's base seed) added to the obs each step,
        reseeded per env reset (temporally coherent within an episode);
      * the latent residual is stored as ``latent_action`` and the clipped-surrogate
        ratio is computed over it (the env applies the decoded ``action``).
    """

    config: LatentResidualTrackAgentConfig

    def setup(self):
        self.initial_noise = torch.randn(
            self.num_envs, self.config.model.latent_dim, dtype=torch.float, device=self.device
        )
        super().setup()

    def add_agent_info_to_obs(self, obs):
        obs["initial_noise"] = self.initial_noise.clone()
        return obs

    def post_env_step_modifications(self, dones, terminated, extras):
        dones, terminated, extras = super().post_env_step_modifications(dones, terminated, extras)
        reset_ids = dones.nonzero(as_tuple=False).squeeze(-1)
        if reset_ids.numel() > 0:
            self.initial_noise[reset_ids] = torch.randn(
                reset_ids.shape[0], self.config.model.latent_dim, device=self.device
            )
        return dones, terminated, extras

    # NB: no register_algorithm_experience_buffer_keys / collect_rollout_step overrides.
    # ``latent_action`` is a model out_key -> auto-registered and stored by the base
    # rollout (it stores every model_output_key); ``initial_noise`` is added by
    # add_agent_info_to_obs and auto-registered as an obs key. Only the ratio (below)
    # needs customizing.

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
