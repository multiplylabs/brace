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
"""PULSE-style online distillation with a flow-matching proprioceptive prior.

Distills a frozen ProtoMotions motion-tracking teacher (a trained BeyondMimic/L2C2
mimic PPO actor, run in-loop via :class:`tasks.common.mimic_teacher.MimicTeacher`)
into a compact latent-variable controller shaped like PULSE, but with the Gaussian
VAE prior replaced by a conditional **flow-matching** prior
(:class:`tasks.common.flow_prior.FlowPrior`).

The teacher shares the student's robot, action space (``make_bm_pd_action_config``
over the same 29 DoFs) and actor observation keys, so its ``mean_action`` is
already the BC target in the student's env-action space -- the BC loss is a plain
action-space MSE (no joint permutation, no ONNX, no BM-PD rad-target inversion).

Three trainable modules + a frozen teacher:

* **goal encoder** ``E(s, g)`` -- deterministic (with a tiny logvar for the KL
  regularizer), privileged (sees the mimic goal), **training-only**.
* **decoder / trunk** ``pi(a | s, z)`` -- deployable, emits the BeyondMimic PD
  residual action.
* **flow prior** ``v_theta(z_tau, tau, s)`` -- deployable, proprio-conditioned;
  trained to match the (detached / EMA) encoder latent.

Objective per minibatch (joint training on the on-policy DAgger buffer):

    L = w_bc * L_BC + w_flow * L_flow + L_reg
    L_BC   = MSE( student_action, teacher_mean_action )           # env-action space
    L_flow = || v_theta(z_tau, tau, s) - (z1 - z0) ||^2,  z1 = sg[E(s,g)] (or EMA)
    L_reg  = beta_kl*KL(q||N(0,I)) + beta_ar*||z_t - rho*z_{t-1}||^2 + beta_n*(||z||-c)^2

Gradient routing: the encoder gets ``L_BC + L_reg``; the decoder gets ``L_BC``;
the flow prior gets ``L_flow`` only (its target is detached, so no gradient leaks
back into the encoder through the prior -- the single most important correctness
item, since the flow loss no longer does the KL's "shape the latent" second job).

This is in-loop DAgger: the student (goal-encoder path) drives the DR'd env and
visits states; the teacher labels every visited state. Rollouts are student-driven
by default (``dagger_teacher_prob_*`` = 0); teacher-driven exploration can be
annealed in by driving the env directly with the teacher's mean action (already an
env action, so no BM-PD inversion is needed).
"""

from __future__ import annotations

import copy
import logging
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import torch
from protomotions.agents.base_agent.agent import BaseAgent
from protomotions.agents.base_agent.config import BaseAgentConfig, BaseModelConfig, OptimizerConfig
from protomotions.agents.base_agent.model import BaseModel
from protomotions.agents.common.common import NormObsBase, weight_init
from protomotions.agents.common.config import MLPWithConcatConfig, NormObsBaseConfig
from protomotions.agents.utils.training import get_activation_func, handle_model_grad_clipping
from protomotions.utils.hydra_replacement import get_class, instantiate
from tensordict import TensorDict
from torch import Tensor, nn

from tasks.common.flow_prior import FlowPrior, FlowPriorConfig

log = logging.getLogger(__name__)


# ======================================================================
# Config
# ======================================================================
@dataclass
class FlowDistillModelConfig(BaseModelConfig):
    _target_: str = "tasks.common.flow_distill.FlowDistillModel"

    # Observation key groups. proprio = deployable (prior + decoder condition);
    # goal = privileged mimic target poses (encoder only).
    proprio_keys: List[str] = field(default_factory=list)
    goal_keys: List[str] = field(default_factory=list)

    latent_dim: int = 32
    num_out: int = 29  # decoder action dim (controlled non-hand DoFs)

    encoder_units: int = 512
    encoder_layers: int = 3
    decoder_units: int = 1024
    decoder_layers: int = 4
    activation: str = "relu"
    normalize_obs: bool = True
    norm_clamp_value: float = 5.0
    encoder_logvar_init: float = -4.0  # tiny encoder logvar (near-deterministic)
    # Deploy/eval ONLY: drive forward() from the flow prior instead of the goal
    # encoder. MUST stay False during training -- the base agent collects rollouts in
    # eval() mode, so enabling this on self.training alone would drive training
    # rollouts with the untrained prior. Flip it for a deploy run via
    # ``--overrides agent.model.eval_use_prior=True``.
    eval_use_prior: bool = False

    # --- PULSE-style flow-prior coupling (2026-07) ---------------------------
    # A flow prior p(z|proprio) can't be coupled to the posterior via closed-form
    # KL (as PULSE's Gaussian prior is), so the original recipe (deterministic
    # decoder latent z_c=mu + KL->N(0,I) + soft-norm->1) left the decoder unable to
    # decode the flow's samples and starved the flow of a well-scaled target (it
    # emitted ~N(0,I) noise, ‖z‖~5, while the decoder had only seen ‖mu‖~0.5). When
    # True: (1) REPARAMETERIZE -- the decoder trains on posterior samples
    # z = mu + sigma*eps (robust to spread), eval/track uses mu, deploy uses the flow
    # sample; (2) the flow matches those reparam samples (see _flow_target); (3) the
    # posterior is bounded by a light mean penalty (prior_mean_reg) with the encoder
    # logvar clamped and initialized to sigma~1, so the aggregate posterior sits near
    # the flow's N(0,I) source and the transport is easy -- KL->N(0,I) and soft-norm
    # are dropped. Default False preserves the original behavior for existing runs.
    use_pulse_flow_coupling: bool = False
    logvar_min: float = -2.0  # clamp posterior logvar (sigma >= ~0.37) -> real spread
    logvar_max: float = 2.0

    flow_prior: FlowPriorConfig = field(default_factory=FlowPriorConfig)
    optimizer: OptimizerConfig = field(default_factory=lambda: OptimizerConfig(lr=2e-5))


@dataclass
class FlowDistillAgentConfig(BaseAgentConfig):
    _target_: str = "tasks.common.flow_distill.FlowDistillAgent"
    model: FlowDistillModelConfig = field(default_factory=FlowDistillModelConfig)

    # Teacher (frozen ProtoMotions mimic PPO actor; see tasks.common.mimic_teacher).
    controlled_dof_names: List[str] = field(default_factory=list)
    # Path to the teacher checkpoint (last.ckpt); its ["model"] state dict must
    # carry the actor mu-model under the "_actor.mu." prefix.
    teacher_checkpoint: Optional[str] = None
    # MLPWithConcat config for the teacher actor's mu-model, reconstructed
    # byte-for-byte from the teacher's training config so the "_actor.mu.*" weights
    # load 1:1 (in_keys order, layer sizes, normalize_obs, num_out). Its in_keys are
    # the deployable actor observations the env must expose.
    teacher_actor: MLPWithConcatConfig = field(default_factory=MLPWithConcatConfig)
    teacher_mu_key: str = "actor_trunk_out"

    # Loss weights.
    w_bc: float = 1.0
    w_flow: float = 1.0
    beta_kl: float = 1e-3
    beta_ar: float = 0.1
    ar_rho: float = 0.99
    beta_norm: float = 0.01
    latent_norm_target: float = 1.0
    # Bounded posterior regularizers used when model.use_pulse_flow_coupling is on
    # (they replace KL->N(0,I)). prior_mean_reg weights 0.5*mean(||mu||^2) (bounds the
    # mean; PULSE prior_mean_regu). prior_logvar_reg weights 0.5*mean(sum(exp(logvar)
    # -1-logvar)) -- the variance half of the KL, minimized at sigma=1 -- so the
    # latent keeps a real, ~N(0,I) spread the flow can transport to (without it, BC
    # drives sigma to the clamp floor and the flow's job gets needlessly hard).
    prior_mean_reg: float = 1e-3
    prior_logvar_reg: float = 1e-2

    # Flow-target stabilizer.
    use_ema_target: bool = False
    ema_decay: float = 0.999

    # DAgger exploration schedule (0 => student-driven rollouts / on-policy distill).
    dagger_teacher_prob_start: float = 0.0
    dagger_teacher_prob_end: float = 0.0
    dagger_anneal_epochs: int = 500

    def __post_init__(self):
        # Distillation is supervised; never normalize rewards.
        self.normalize_rewards = False


# ======================================================================
# Model
# ======================================================================
class _GoalEncoder(nn.Module):
    """Deterministic goal encoder E(s, g) -> (mu, logvar).

    Emits ``mu`` (used as the latent) and a small ``logvar`` used only by the KL
    regularizer to keep the latent near N(0, I).
    """

    def __init__(self, cfg: FlowDistillModelConfig):
        super().__init__()
        self.cfg = cfg
        self.norm = NormObsBase(
            NormObsBaseConfig(normalize_obs=cfg.normalize_obs, norm_clamp_value=cfg.norm_clamp_value)
        )
        layers: List[nn.Module] = []
        for _ in range(cfg.encoder_layers):
            layers.append(nn.LazyLinear(cfg.encoder_units))
            layers.append(get_activation_func(cfg.activation))
        self.backbone = nn.Sequential(*layers)
        self.mu_head = nn.LazyLinear(cfg.latent_dim)
        self.logvar_head = nn.LazyLinear(cfg.latent_dim)
        # With PULSE coupling the latent is reparameterized and must carry a real
        # spread (sigma~1) for the flow to match; the near-deterministic init
        # (logvar~-4) is only for the original deterministic-mean recipe.
        self._logvar_init = 0.0 if cfg.use_pulse_flow_coupling else cfg.encoder_logvar_init

    def forward(self, enc_in: Tensor) -> Tuple[Tensor, Tensor]:
        h = self.backbone(self.norm(enc_in))
        mu = self.mu_head(h)
        logvar = self.logvar_head(h) + self._logvar_init
        if self.cfg.use_pulse_flow_coupling:
            logvar = torch.clamp(logvar, self.cfg.logvar_min, self.cfg.logvar_max)
        return mu, logvar


class _Decoder(nn.Module):
    """Deployable decoder pi(a | s, z): normalize proprio, concat latent, MLP -> action."""

    def __init__(self, cfg: FlowDistillModelConfig):
        super().__init__()
        self.cfg = cfg
        self.norm = NormObsBase(
            NormObsBaseConfig(normalize_obs=cfg.normalize_obs, norm_clamp_value=cfg.norm_clamp_value)
        )
        layers: List[nn.Module] = []
        for _ in range(cfg.decoder_layers):
            layers.append(nn.LazyLinear(cfg.decoder_units))
            layers.append(get_activation_func(cfg.activation))
        layers.append(nn.LazyLinear(cfg.num_out))
        self.mlp = nn.Sequential(*layers)

    def forward(self, proprio: Tensor, z: Tensor) -> Tensor:
        return self.mlp(torch.cat([self.norm(proprio), z], dim=-1))


class FlowDistillModel(BaseModel):
    """Encoder + flow prior + decoder (see module docstring)."""

    config: FlowDistillModelConfig

    def __init__(self, config: FlowDistillModelConfig):
        super().__init__(config)
        assert config.proprio_keys, "FlowDistillModel requires proprio_keys"
        assert config.goal_keys, "FlowDistillModel requires goal_keys"
        self.proprio_keys = list(config.proprio_keys)
        self.goal_keys = list(config.goal_keys)

        self.encoder = _GoalEncoder(config)
        self.decoder = _Decoder(config)
        self.flow_prior = FlowPrior(config.flow_prior)

        self.in_keys = list(set(self.proprio_keys + self.goal_keys + ["initial_noise"]))
        self.out_keys = ["action", "mean_action", "vae_latent", "enc_mu", "enc_logvar"]
        # The flow prior's LazyLinear is only touched by training_loss/sample, not
        # forward(); materialize it on the first forward so the base agent's dummy
        # pass initializes all params before DDP wrapping.
        self._flow_materialized = False

    # -- helpers ----------------------------------------------------------
    def proprio_cond(self, td: TensorDict) -> Tensor:
        return torch.cat([td[k] for k in self.proprio_keys], dim=-1)

    def _encoder_input(self, td: TensorDict) -> Tensor:
        return torch.cat([td[k] for k in self.proprio_keys + self.goal_keys], dim=-1)

    def encode(self, td: TensorDict) -> Tuple[Tensor, Tensor, Tensor]:
        """Return ``(mu, logvar, z_c)``.

        With PULSE coupling and in training mode, ``z_c`` is a reparameterized sample
        ``mu + sigma*eps`` so the decoder learns to decode the posterior spread (and
        the flow, which matches ``z_c``, models that same distribution). Otherwise
        ``z_c = mu`` -- the original deterministic-mean latent, and the value used for
        eval/tracking (the deploy autonomous path samples the flow, not the encoder).
        """
        mu, logvar = self.encoder(self._encoder_input(td))
        if self.config.use_pulse_flow_coupling and self.training:
            std = torch.exp(0.5 * logvar)
            z_c = mu + std * torch.randn_like(std)
        else:
            z_c = mu
        return mu, logvar, z_c

    # -- forward paths ----------------------------------------------------
    def forward(self, tensordict: TensorDict) -> TensorDict:
        """Goal-encoder path (training, DAgger rollout, and goal-conditioned eval).

        The deployable flow-prior path (``forward_inference``) is opt-in via
        ``config.eval_use_prior`` -- NOT keyed off ``self.training``. The base agent
        runs rollout *collection* in eval() mode (to freeze normalizers), so switching
        on ``self.training`` alone would drive training rollouts with the untrained
        prior and collapse learning. ``eval_use_prior`` stays False for all training
        (rollout + periodic eval); a deploy/inference run flips it
        (``--overrides agent.model.eval_use_prior=True``) to sample the prior instead.
        """
        if not self.training and getattr(self.config, "eval_use_prior", False):
            return self.forward_inference(tensordict)
        proprio = self.proprio_cond(tensordict)
        mu, logvar, z_c = self.encode(tensordict)
        action = self.decoder(proprio, z_c)
        if not self._flow_materialized:
            # One-time: initialize the flow-prior net's lazy params during the base
            # agent's dummy pass (before DDP wrapping). Pure net forward on zeros --
            # no RNG / time-embed / normalizer. The cond-normalizer stays lazy and
            # materializes on the first training_loss (it has no DDP parameters).
            self.flow_prior.materialize(proprio.detach())
            self._flow_materialized = True
        tensordict["enc_mu"] = mu
        tensordict["enc_logvar"] = logvar
        tensordict["vae_latent"] = z_c
        tensordict["action"] = action
        tensordict["mean_action"] = action
        return tensordict

    def forward_inference(self, tensordict: TensorDict) -> TensorDict:
        """Deploy / autonomous eval: sample the flow prior from proprio + noise."""
        proprio = self.proprio_cond(tensordict)
        z = self.flow_prior.sample(proprio, tensordict["initial_noise"])
        action = self.decoder(proprio, z)
        tensordict["vae_latent"] = z
        tensordict["action"] = action
        tensordict["mean_action"] = action
        return tensordict


# ======================================================================
# Agent
# ======================================================================
class FlowDistillAgent(BaseAgent):
    """In-loop DAgger distillation of SONIC into the flow-prior controller."""

    model: FlowDistillModel
    config: FlowDistillAgentConfig

    # -- setup ------------------------------------------------------------
    def setup(self):
        # External base noise for the flow prior (its ODE start; ONNX-input analogue).
        # Seed ~N(0, I): that is the distribution the flow field was trained to
        # transport from, and it is held fixed within an episode (reseeded per env
        # reset in post_env_step_modifications) so the sampled latent -- and thus the
        # deployable policy -- is temporally coherent. The eval loop does not call the
        # reset hook, so this initial seed IS the noise used throughout inference;
        # zeros would put the ODE start off-distribution.
        self.initial_noise = torch.randn(
            self.num_envs, self.config.model.latent_dim, dtype=torch.float, device=self.device
        )
        super().setup()
        self._setup_teacher()
        self.ema_encoder = None
        if self.config.use_ema_target:
            self.ema_encoder = self._clone_encoder_for_ema()
            for p in self.ema_encoder.parameters():
                p.requires_grad_(False)

    def _clone_encoder_for_ema(self) -> nn.Module:
        """Deep-copy the goal encoder as a frozen EMA target, DDP-safe.

        ``base_agent.setup`` injects the live ``Fabric`` into every ``RunningMeanStd``
        (``module.fabric``) for distributed stat sync. Under DDP that Fabric wraps a
        process group / TCPStore holding a ``_thread.lock``, which ``deepcopy`` cannot
        pickle. Detach the fabric refs across the copy and leave the EMA clone
        fabric-free: it stays in eval and only runs forward (in ``_flow_target``), so
        it never records/reduces moments.
        """
        src = self.model.encoder
        saved = [(m, m.fabric) for m in src.modules() if hasattr(m, "fabric")]
        for m, _ in saved:
            m.fabric = None
        try:
            ema = copy.deepcopy(src).eval()
        finally:
            for m, fb in saved:
                m.fabric = fb
        return ema

    def create_model(self):
        ModelClass = get_class(self.config.model._target_)
        model: FlowDistillModel = ModelClass(config=self.config.model)
        model.apply(weight_init)
        return model

    def create_optimizers(self, model: FlowDistillModel):
        optimizer = instantiate(self.config.model.optimizer, params=list(model.parameters()))
        self.model, self.flow_optimizer = self.fabric.setup(model, optimizer)

    def _setup_teacher(self) -> None:
        from tasks.common.mimic_teacher import MimicTeacher

        self.mimic_teacher = MimicTeacher(
            teacher_actor=self.config.teacher_actor,
            mu_key=self.config.teacher_mu_key,
            checkpoint_path=self.config.teacher_checkpoint,
            device=self.device,
        )

    # -- noise / teacher-history lifecycle --------------------------------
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
        # The mimic teacher is a stateless feed-forward MLP -- no per-env history to
        # reset (unlike the SONIC ONNX teacher this replaced).
        return dones, terminated, extras

    # -- experience buffer ------------------------------------------------
    def register_algorithm_experience_buffer_keys(self):
        self.experience_buffer.register_key("teacher_action", shape=(self.config.model.num_out,))
        self.experience_buffer.register_key("prev_vae_latent", shape=(self.config.model.latent_dim,))

    # -- rollout ----------------------------------------------------------
    def _teacher_mix_prob(self) -> float:
        c = self.config
        frac = min(self.current_epoch / max(c.dagger_anneal_epochs, 1), 1.0)
        return c.dagger_teacher_prob_start + frac * (c.dagger_teacher_prob_end - c.dagger_teacher_prob_start)

    def collect_rollout_step(self, obs_td: TensorDict, step):
        output_td = self.model(obs_td)

        # Query the frozen teacher for the BC label at this (student-visited) state.
        # The teacher's mean action is already in the student's env-action space.
        teacher_action = self.mimic_teacher.act(obs_td)

        for key in self.model_output_keys:
            if key in output_td:
                assert torch.all(torch.isfinite(output_td[key])), f"NaN/Inf in {key}"
                self.experience_buffer.update_data(key, step, output_td[key])
        self.experience_buffer.update_data("teacher_action", step, teacher_action)
        self.experience_buffer.update_data("prev_vae_latent", step, self._prev_latent)
        self._prev_latent = output_td["vae_latent"].detach()

        # Optional teacher-driven exploration: drive the env with the teacher's
        # (env-space) action directly for a fraction of envs.
        mix = self._teacher_mix_prob()
        if mix > 0.0:
            use_teacher = (torch.rand(self.num_envs, 1, device=self.device) < mix).float()
            output_td["action"] = use_teacher * teacher_action + (1.0 - use_teacher) * output_td["action"]
        return output_td

    def fit(self):
        # prev-latent buffer must exist before the first collect_rollout_step.
        self._prev_latent = torch.zeros(self.num_envs, self.config.model.latent_dim, device=self.device)
        super().fit()

    # -- optimization -----------------------------------------------------
    def _flow_target(self, batch_td: TensorDict, z_c: Tensor) -> Tensor:
        """Detached encoder latent used as the flow-matching data target."""
        if self.ema_encoder is None:
            # z_c is the (reparameterized, under PULSE coupling) live-encoder latent,
            # so the flow matches exactly the distribution the decoder was trained on.
            return z_c.detach()
        keys = self.config.model.proprio_keys + self.config.model.goal_keys
        with torch.no_grad():
            enc_in = torch.cat([batch_td[k] for k in keys], dim=-1)
            mu, logvar = self.ema_encoder(enc_in)
            if self.config.model.use_pulse_flow_coupling:
                mu = mu + torch.exp(0.5 * logvar) * torch.randn_like(mu)
        return mu.detach()

    def _update_ema(self) -> None:
        if self.ema_encoder is None:
            return
        d = self.config.ema_decay
        with torch.no_grad():
            for ema_p, p in zip(self.ema_encoder.parameters(), self.model.encoder.parameters(), strict=True):
                ema_p.mul_(d).add_(p.detach(), alpha=1.0 - d)

    def perform_optimization_step(self, batch_dict, batch_idx) -> Dict:
        batch_td = TensorDict(batch_dict, batch_size=batch_dict["action"].shape[0])
        # Run the DDP-wrapped forward (goal-encoder path) and read its outputs;
        # Fabric only lets `forward` cross the wrapper, so we avoid calling model
        # methods (encode/decoder) directly from here.
        batch_td = self.model(batch_td)
        mu = batch_td["enc_mu"]
        logvar = batch_td["enc_logvar"]
        z_c = batch_td["vae_latent"]
        student_action = batch_td["mean_action"]
        proprio = torch.cat([batch_td[k] for k in self.config.model.proprio_keys], dim=-1)

        # L_BC in env-action space. The mimic teacher emits its mean action in the
        # same BeyondMimic-PD residual space as the student (same robot, same
        # make_bm_pd_action_config), so both sides are O(1) and directly comparable
        # -- no BM-PD inversion / rad-target rescaling needed.
        teacher_action = batch_dict["teacher_action"]
        bc_loss = torch.mean((student_action - teacher_action) ** 2)

        # L_flow (encoder detached -> no gradient into the encoder via the prior).
        flow_loss = self.model.flow_prior.training_loss(self._flow_target(batch_td, z_c), proprio)

        # L_reg. AR(1) temporal smoothness is always on. The posterior regularizer
        # differs by recipe (all terms computed for logging; only some enter the loss).
        kl = 0.5 * torch.mean(torch.sum(torch.exp(logvar) + mu**2 - 1.0 - logvar, dim=-1))
        mean_pen = 0.5 * torch.mean(torch.sum(mu**2, dim=-1))
        var_pen = 0.5 * torch.mean(torch.sum(torch.exp(logvar) - 1.0 - logvar, dim=-1))
        prev_latent = batch_dict["prev_vae_latent"]
        norm_pen = torch.mean((torch.norm(z_c, dim=-1) - self.config.latent_norm_target) ** 2)

        c = self.config
        if c.model.use_pulse_flow_coupling:
            # AR(1) smooths the deterministic mean mu, NOT the reparam sample z_c:
            # penalizing z_c would fight the fresh per-step reparam noise and drive
            # sigma->0, undoing the reparameterization. mean_pen bounds mu (PULSE
            # prior_mean_regu); var_pen keeps sigma~1 so the posterior stays near the
            # flow's N(0,I) source (transport ~ identity). KL->N(0,I) and soft-norm->1
            # are dropped (they collapsed mu / fought the flow's scale).
            ar = torch.mean(torch.sum((mu - c.ar_rho * prev_latent) ** 2, dim=-1))
            loss = (
                c.w_bc * bc_loss
                + c.w_flow * flow_loss
                + c.prior_mean_reg * mean_pen
                + c.prior_logvar_reg * var_pen
                + c.beta_ar * ar
            )
        else:
            ar = torch.mean(torch.sum((z_c - c.ar_rho * prev_latent) ** 2, dim=-1))
            loss = c.w_bc * bc_loss + c.w_flow * flow_loss + c.beta_kl * kl + c.beta_ar * ar + c.beta_norm * norm_pen

        self.flow_optimizer.zero_grad(set_to_none=True)
        self.fabric.backward(loss)
        log_dict = handle_model_grad_clipping(
            config=self.config,
            fabric=self.fabric,
            model=self.model,
            optimizer=self.flow_optimizer,
            model_name="model",
        )
        self.flow_optimizer.step()
        self._update_ema()

        log_dict.update(
            {
                "losses/bc": bc_loss.detach(),
                "losses/flow": flow_loss.detach(),
                "losses/kl": kl.detach(),
                "losses/mean_pen": mean_pen.detach(),
                "losses/var_pen": var_pen.detach(),
                "losses/ar1": ar.detach(),
                "losses/latent_norm": norm_pen.detach(),
                "losses/total": loss.detach(),
                "info/teacher_mix_prob": torch.tensor(self._teacher_mix_prob()),
                "info/latent_norm": torch.norm(z_c, dim=-1).mean().detach(),
            }
        )
        return log_dict

    # -- checkpoint plumbing ---------------------------------------------
    def load_parameters(self, state_dict):
        super().load_parameters(state_dict)
        self.flow_optimizer.load_state_dict(state_dict["flow_optimizer"])

    def get_state_dict(self, state_dict):
        state_dict = super().get_state_dict(state_dict)
        state_dict["flow_optimizer"] = self.flow_optimizer.state_dict()
        return state_dict
