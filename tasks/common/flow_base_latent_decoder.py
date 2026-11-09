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
"""Flow base + latent-bottleneck encoder + decoder, distilled via in-loop DAgger.

A three-stage controller that inserts a **goal/proprio encoder + latent bottleneck**
between the flow base and the decoder. This is the variant of
:mod:`tasks.common.flow_base_decoder` where the goal ``s_g`` and proprio ``s_p`` no
longer enter the decoder directly; instead they are compressed into a latent ``z``,
so the decoder maps only ``(a_p, z) -> a_t``. That makes the decoder *task-agnostic*:
for a new task you freeze the flow base and the decoder and retrain **only** the
encoder (``freeze_flow=True`` + ``freeze_decoder=True``), instead of retraining the
decoder (which is suboptimal when the decoder itself has consumed the goal).

Modules (all trainable during the initial distillation):

* **Flow base** ``a_p ~ Flow(s_p)`` -- a proprio-*only* flow-matching policy over the
  29-DoF action (:class:`tasks.common.flow_prior.FlowPrior` with ``latent_dim = num_out``).
  Its flow-matching target is the (detached) teacher action, so it learns the
  *goal-marginal* action distribution ``p(a | s_p)`` -- the strong, reusable base.
  Conditioned on the FULL proprio group (deep proprio history included).
* **Latent encoder** ``z = E(s_p, s_g)`` -- a bottleneck that compresses proprio +
  the (privileged) mimic goal into a ``latent_dim`` code. Optionally reparameterized
  (VAE-style) with a light KL-to-N(0, I) so the latent space is well-scaled and a
  *replacement* encoder trained later (task finetuning) lands in-distribution for the
  frozen decoder.
* **Decoder** ``a_t = Decoder(a_p, z)`` -- deployable, 29-DoF joint-angle action. It
  predicts the action *directly* from the concatenated base action and latent (random
  -init head), so it must use the latent from step 0. (An optional residual mode
  ``a_t = a_p + Delta(a_p, z)`` exists but is off by default: with the goal reaching the
  decoder only through ``z``, a zero-init residual head starves the encoder of gradient
  early and traps the model in a goal-blind ``a_t ~ a_p`` optimum.)

Objective per minibatch (joint in-loop DAgger on the on-policy buffer):

    L = w_bc * L_BC + w_flow * L_flow + beta_kl * L_KL + beta_res * L_res
    L_BC   = MSE( a_t, teacher_action )                         # env-action space
    L_flow = || v_theta(a_tau, tau, s_p) - (a1 - a0) ||^2,  a1 = sg[teacher_action]
    L_KL   = KL( q(z | s_p, s_g) || N(0, I) )                   # bottleneck regularizer
    L_res  = mean(|| a_t - a_p ||^2)                            # keep the residual small

Gradient routing (the key correctness item, mirroring :mod:`tasks.common.flow_distill`):
``a_p`` is **detached** before the decoder, so ``L_flow`` reaches only the flow, while
``L_BC`` reaches the decoder AND the encoder (through ``z``) -- the flow is never bent
to make the decoder's job easy, and the decoder/encoder train on samples from the
current base distribution.

The teacher is a frozen BeyondMimic/L2C2 mimic PPO actor run in-loop
(:class:`tasks.common.mimic_teacher.MimicTeacher`); it shares the student's robot and
action space, so its mean action is the BC target directly (no ONNX, no joint
permutation, no BM-PD rad-target inversion).
"""

from __future__ import annotations

import logging
import os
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
from tasks.common.multi_teacher import MultiTeacher, TeacherSpec

log = logging.getLogger(__name__)


# ======================================================================
# Config
# ======================================================================
@dataclass
class FlowBaseLatentDecoderModelConfig(BaseModelConfig):
    _target_: str = "tasks.common.flow_base_latent_decoder.FlowBaseLatentDecoderModel"

    # Observation key groups. proprio conditions the flow base AND the encoder;
    # goal (mimic target poses) conditions the encoder only.
    proprio_keys: List[str] = field(default_factory=list)
    goal_keys: List[str] = field(default_factory=list)

    num_out: int = 29  # 29-DoF action; also the flow base output ("a_p") width.
    latent_dim: int = 32  # encoder bottleneck width.

    encoder_units: int = 512
    encoder_layers: int = 3
    decoder_units: int = 1024
    decoder_layers: int = 4
    activation: str = "relu"
    normalize_obs: bool = True
    norm_clamp_value: float = 5.0
    # When False (default): a_t = Decoder(a_p, z) directly (random-init head), with a_p a
    # plain input feature -- the decoder must USE the latent z from step 0. When True:
    # a_t = a_p + Delta(a_p, z) with a zero-init Delta head, so the decoder starts as a
    # pass-through of the goal-marginal base. Residual mode traps this bottleneck model in
    # a goal-blind optimum: with the only goal path being E()->z, the zero-init head gives
    # the encoder ~no gradient early and the model settles on emitting a_p (verified in a
    # controlled test: residual captured ~25% of the goal-dependent action vs ~80% direct).
    decoder_residual: bool = False

    # Latent-bottleneck shaping. reparameterize (VAE-style z = mu + sigma*eps in train,
    # z = mu at eval/deploy) + a light KL-to-N(0, I) keep the latent well-scaled so a
    # replacement encoder trained for a new task lands where the frozen decoder expects
    # it. Set reparameterize=False for a plain deterministic bottleneck (KL then only
    # penalizes ||mu||, still useful to bound the code scale).
    reparameterize: bool = True
    encoder_logvar_init: float = 0.0  # sigma ~ 1 at init.
    logvar_min: float = -4.0
    logvar_max: float = 2.0

    # Auxiliary force head H(z) -> F_hat, TRAINING ONLY (dropped at export; it is not on any path
    # from an observation to the action). 0 disables it and the head is not built at all.
    #
    # It exists for the multi-task force student, where the policy carries NO measured force in its
    # observation and must infer the load from proprioception history -- so the entire implicit load
    # estimate has to survive the latent bottleneck, competing for capacity against the mimic goal.
    # BC gives no direct pressure to keep it: a policy can lower BC loss on the common manifold
    # while quietly going load-blind. Regressing z onto the privileged wrench turns "hope the
    # bottleneck keeps the load" into a supervised guarantee, and doubles as the diagnostic.
    aux_force_dim: int = 0
    aux_force_units: int = 256

    flow_prior: FlowPriorConfig = field(default_factory=FlowPriorConfig)
    optimizer: OptimizerConfig = field(default_factory=lambda: OptimizerConfig(lr=2e-5))


@dataclass
class FlowBaseLatentDecoderAgentConfig(BaseAgentConfig):
    _target_: str = "tasks.common.flow_base_latent_decoder.FlowBaseLatentDecoderAgent"
    model: FlowBaseLatentDecoderModelConfig = field(default_factory=FlowBaseLatentDecoderModelConfig)

    # Teacher (frozen ProtoMotions mimic PPO actor; see tasks.common.mimic_teacher).
    controlled_dof_names: List[str] = field(default_factory=list)
    teacher_checkpoint: Optional[str] = None
    # Optional, and it MUST stay optional: MLPWithConcatConfig() asserts on a missing num_out, so a
    # default_factory here would fire -- and crash -- for any recipe that uses the multi-teacher
    # path below and therefore never sets this field. Single-teacher recipes pass it explicitly.
    teacher_actor: Optional[MLPWithConcatConfig] = None
    teacher_mu_key: str = "actor_trunk_out"

    # MULTI-TEACHER mode (see tasks.common.multi_teacher). When non-empty this REPLACES the single
    # teacher above: each rollout step queries every teacher and the BC label is gathered per env
    # from `mode_key`. Empty (the default) leaves the single-teacher path byte-identical, which the
    # existing richobs-latent recipes depend on.
    teachers: List[TeacherSpec] = field(default_factory=list)
    # Observation key carrying the per-env one-hot mode used to select the teacher. Argmax'd, so a
    # one-hot flag doubles as both the student's input and the label selector -- there is exactly
    # one source of truth for "which task is this env running".
    mode_key: str = "task_mode"

    # Loss weights.
    w_bc: float = 1.0
    w_flow: float = 1.0
    beta_kl: float = 1e-3  # latent-bottleneck KL-to-N(0, I).
    beta_res: float = 0.0  # optional penalty on ||a_t - a_p|| to keep the base strong.

    # --- Force-space BC loss (multi-task force student; 0 disables) ----------------------------
    # Force is a DIFFERENCING quantity, F = K_v * p with p the small gap between a commanded lead
    # and an achieved position, so BC error reaches it multiplied by the endpoint stiffness. On the
    # stock G1 arm the whole 9 N envelope is K_arm * max_lead ~= 57 * 0.15, which makes a 1 cm
    # steady-state hand bias ~0.6 N -- about 7% of full scale, while barely moving MPJPE. A uniform
    # 29-DoF MSE therefore under-weights exactly the joints that carry the force.
    #
    # L_force fixes that by measuring the SAME BC residual in newtons instead of radians:
    #     L_force = sum_h ( g_h . (a_student - a_teacher)_arm(h) / force_norm )^2
    # with g_h = d(n_hat^T F_h)/d(a) supplied by the env (tasks/force_track/control.py). Comparing
    # against the teacher rather than an absolute makes gravity, inertia and posture-holding torque
    # cancel, so no force model beyond the linearization is assumed. It is a Mahalanobis-weighted
    # BC term -- an addition to the plain one, not a replacement: the plain term still has to keep
    # the legs and torso tracking.
    w_force: float = 0.0
    force_row_key: str = "force_row_obs"  # [N, H*Ndof] action -> along-axis force sensitivity
    force_norm: float = 9.0  # N; normalizes the residual so the term is O(1)

    # --- Auxiliary force head (0 disables; needs model.aux_force_dim > 0 as well) ---------------
    w_aux: float = 0.0
    aux_target_key: str = "wrench_priv_obs"  # [N, H*3] privileged load on the hands

    # MULTI-TARGET auxiliary probe (UniFP's concurrent state estimator, CoRL 2025; extras/UniFP
    # b2_gym_learn/ppo_cse_pf). UniFP regresses its proprio-history latent onto a CONCATENATION of
    # privileged targets -- (base_velocity, ee_pos, ee_force, base_force) -- not the load alone, so the
    # latent is forced to carry an accurate POSITION/VELOCITY estimate beside the force, and it
    # force-weights the targets [.2, .2, 1.0, 1.0] (~5x on force). When ``aux_target_keys`` is non-empty
    # it REPLACES the single ``aux_target_key`` above: the head output is sliced in order, each slice
    # regressed onto its target with its own weight, and every slice logged separately (a single
    # averaged aux loss cannot tell "load well-estimated" from "the wrench is mostly zero"). The slice
    # widths MUST sum to ``model.aux_force_dim``. Empty (the default) leaves the single-target path
    # byte-identical, which the existing single-task latent recipes depend on.
    aux_target_keys: List[str] = field(default_factory=list)
    aux_target_dims: List[int] = field(default_factory=list)
    aux_target_weights: List[float] = field(default_factory=list)

    # Per-action-dim weighting on the plain BC loss, mean-normalized so ``w_bc`` keeps its meaning
    # (w <- w * n / sum(w), then mean(err^2 * w)). Empty => uniform, byte-identical to before. A gait
    # dominates the 29-DoF action variance, so a uniform MSE spends most of its gradient on the 12 leg
    # dims while the arm carries the hand-tracking precision the force task needs; up-weighting arm +
    # waist is the loss-side analogue of the teachers' upper-body reward engineering.
    bc_action_weights: List[float] = field(default_factory=list)

    # Task-finetuning knobs. Initial distillation trains everything; for a new task
    # freeze the flow base AND the decoder and retrain only the encoder.
    freeze_flow: bool = False
    freeze_decoder: bool = False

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
class _LatentEncoder(nn.Module):
    """Goal/proprio encoder E(s_p, s_g) -> (mu, logvar).

    Normalizes the (proprio + goal) input, maps through an MLP, and emits ``mu`` and
    ``logvar``. ``logvar`` is used only for the reparameterization / KL regularizer.
    """

    def __init__(self, cfg: FlowBaseLatentDecoderModelConfig):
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

    def forward(self, enc_in: Tensor) -> Tuple[Tensor, Tensor]:
        h = self.backbone(self.norm(enc_in))
        mu = self.mu_head(h)
        logvar = self.logvar_head(h) + self.cfg.encoder_logvar_init
        logvar = torch.clamp(logvar, self.cfg.logvar_min, self.cfg.logvar_max)
        return mu, logvar


class _LatentDecoder(nn.Module):
    """Decoder pi(a_t | a_p, z): concat the base action and the latent, MLP -> action.

    By default the MLP predicts the action directly (random-init head). An optional
    residual mode (``decoder_residual=True``) returns ``a_p + Delta`` with a zero-init
    head. Crucially it takes NO direct proprio/goal -- only ``a_p`` (from the flow) and
    ``z`` (from the encoder) -- so it stays fixed when the encoder is retrained for a new
    task.
    """

    def __init__(self, cfg: FlowBaseLatentDecoderModelConfig):
        super().__init__()
        self.cfg = cfg
        layers: List[nn.Module] = []
        for _ in range(cfg.decoder_layers):
            layers.append(nn.LazyLinear(cfg.decoder_units))
            layers.append(get_activation_func(cfg.activation))
        self.backbone = nn.Sequential(*layers)
        # Non-lazy head (input width is the fixed decoder hidden size) so it can be
        # zero-initialized here -- LazyLinear params don't exist until the first forward.
        self.head = nn.Linear(cfg.decoder_units, cfg.num_out)
        if cfg.decoder_residual:
            nn.init.zeros_(self.head.weight)
            nn.init.zeros_(self.head.bias)

    def forward(self, base_action: Tensor, latent: Tensor) -> Tensor:
        out = self.head(self.backbone(torch.cat([base_action, latent], dim=-1)))
        return base_action + out if self.cfg.decoder_residual else out


class FlowBaseLatentDecoderModel(BaseModel):
    """Flow base ``a_p ~ Flow(s_p)`` + encoder ``z = E(s_p, s_g)`` + decoder ``a_t = D(a_p, z)``."""

    config: FlowBaseLatentDecoderModelConfig

    def __init__(self, config: FlowBaseLatentDecoderModelConfig):
        super().__init__(config)
        assert config.proprio_keys, "FlowBaseLatentDecoderModel requires proprio_keys"
        assert config.goal_keys, "FlowBaseLatentDecoderModel requires goal_keys"
        self.proprio_keys = list(config.proprio_keys)
        self.goal_keys = list(config.goal_keys)
        self.base_dim = config.num_out

        # Flow base over the 29-DoF action, conditioned on proprio only.
        flow_cfg = config.flow_prior
        flow_cfg.latent_dim = config.num_out
        self.flow = FlowPrior(flow_cfg)
        self.encoder = _LatentEncoder(config)
        self.decoder = _LatentDecoder(config)

        # Training-only probe on the latent. Not on any observation -> action path, so the exporter
        # drops it exactly the way it drops a critic.
        self.aux_force: Optional[nn.Module] = None
        if config.aux_force_dim > 0:
            self.aux_force = nn.Sequential(
                nn.Linear(config.latent_dim, config.aux_force_units),
                get_activation_func(config.activation),
                nn.Linear(config.aux_force_units, config.aux_force_dim),
            )

        self.in_keys = list(set(self.proprio_keys + self.goal_keys + ["initial_noise"]))
        self.out_keys = ["action", "mean_action", "base_action", "residual", "latent", "enc_mu", "enc_logvar"]
        self._flow_materialized = False

    # -- helpers ----------------------------------------------------------
    def proprio_cond(self, td: TensorDict) -> Tensor:
        return torch.cat([td[k] for k in self.proprio_keys], dim=-1)

    def _encoder_input(self, td: TensorDict) -> Tensor:
        return torch.cat([td[k] for k in self.proprio_keys + self.goal_keys], dim=-1)

    def encode(self, td: TensorDict) -> Tuple[Tensor, Tensor, Tensor]:
        """Return ``(mu, logvar, z)``. Reparameterized sample in training mode (so the
        decoder learns to decode the posterior spread), deterministic ``mu`` otherwise
        (eval / deploy)."""
        mu, logvar = self.encoder(self._encoder_input(td))
        if self.config.reparameterize and self.training:
            z = mu + torch.exp(0.5 * logvar) * torch.randn_like(mu)
        else:
            z = mu
        return mu, logvar, z

    def _base_noise(self, td: TensorDict, proprio: Tensor) -> Tensor:
        """External flow base noise (ONNX-input analogue). Falls back to a fresh draw
        on the base agent's setup dummy pass, which builds obs without initial_noise."""
        if "initial_noise" in td.keys():
            return td["initial_noise"]
        return torch.randn(proprio.shape[0], self.base_dim, device=proprio.device, dtype=proprio.dtype)

    # -- forward ----------------------------------------------------------
    def forward(self, tensordict: TensorDict) -> TensorDict:
        """Sample the flow base, encode the goal into a latent, then decode. Same path
        for rollout, eval, and deploy (encoder is a deployed component here, not a
        training-only privileged head)."""
        proprio = self.proprio_cond(tensordict)

        if not self._flow_materialized:
            # One-time: initialize the flow's lazy params + cond-normalizer buffers
            # during the base agent's dummy pass (before DDP wrapping).
            self.flow.materialize(proprio.detach())
            self._flow_materialized = True

        # a_p ~ Flow(s_p). Sampled without grad and detached: the flow is supervised
        # only by its flow-matching loss (training_loss), never by the BC gradient.
        with torch.no_grad():
            base_action = self.flow.sample(proprio, self._base_noise(tensordict, proprio))
        base_action = base_action.detach()

        mu, logvar, latent = self.encode(tensordict)
        action = self.decoder(base_action, latent)

        tensordict["base_action"] = base_action
        tensordict["residual"] = action - base_action
        tensordict["latent"] = latent
        tensordict["enc_mu"] = mu
        tensordict["enc_logvar"] = logvar
        tensordict["action"] = action
        tensordict["mean_action"] = action
        if self.aux_force is not None:
            # Predicted from the DETERMINISTIC mu, not the reparam sample: the probe should measure
            # what the deploy latent (z = mu at eval) carries, not what the training-time noise adds.
            tensordict["aux_force_pred"] = self.aux_force(mu)
        return tensordict


# ======================================================================
# Agent
# ======================================================================
class FlowBaseLatentDecoderAgent(BaseAgent):
    """In-loop DAgger distillation into the flow-base + latent-encoder + decoder controller."""

    model: FlowBaseLatentDecoderModel
    config: FlowBaseLatentDecoderAgentConfig

    # -- setup ------------------------------------------------------------
    def setup(self):
        # External base noise for the flow (its ODE start; ONNX-input analogue). Seeded
        # ~N(0, I) -- the distribution the flow field transports from -- and held fixed
        # within an episode (reseeded per env reset) for temporal coherence.
        self.initial_noise = torch.randn(
            self.num_envs, self.config.model.num_out, dtype=torch.float, device=self.device
        )
        super().setup()
        self._setup_teacher()

    def create_model(self):
        ModelClass = get_class(self.config.model._target_)
        model: FlowBaseLatentDecoderModel = ModelClass(config=self.config.model)
        model.apply(weight_init)
        # weight_init overwrites the decoder head; re-zero it for a true residual start.
        if self.config.model.decoder_residual:
            nn.init.zeros_(model.decoder.head.weight)
            nn.init.zeros_(model.decoder.head.bias)
        return model

    def create_optimizers(self, model: FlowBaseLatentDecoderModel):
        if self.config.freeze_flow:
            for p in model.flow.parameters():
                p.requires_grad_(False)
        if self.config.freeze_decoder:
            for p in model.decoder.parameters():
                p.requires_grad_(False)
        if model.aux_force is not None and self.config.w_aux <= 0.0:
            # The head exists (model.aux_force_dim > 0) but nothing in the loss touches it. Under
            # DDP -- the default strategy, with find_unused_parameters left off -- a trainable
            # parameter that receives no gradient is a hard error on the first backward, and it
            # only shows up on a multi-GPU run. Freeze it so DDP never expects a gradient.
            log.warning(
                "aux_force head built but w_aux=0; freezing it (DDP requires every trainable param to be used)."
            )
            for p in model.aux_force.parameters():
                p.requires_grad_(False)
        params = [p for p in model.parameters() if p.requires_grad]
        optimizer = instantiate(self.config.model.optimizer, params=params)
        self.model, self.optimizer = self.fabric.setup(model, optimizer)

    def _setup_teacher(self) -> None:
        from tasks.common.mimic_teacher import MimicTeacher

        # The teacher is a training-only label source; inference/deploy never queries it.
        # Cluster-trained checkpoints bake an unreachable /tmp/ray/.../teacher_checkpoints
        # path into their config, so skip (with a warning) when the file is absent rather
        # than crashing inference_agent's setup(). Training always ships a valid teacher,
        # so this only no-ops off the training path (guarded in collect_rollout_step).
        self.multi_teacher: Optional[MultiTeacher] = None
        if self.config.teachers:
            specs = [s for s in self.config.teachers]
            missing = [s.name for s in specs if not s.checkpoint or not os.path.isfile(str(s.checkpoint))]
            if missing:
                log.warning(
                    "Teacher checkpoints missing for %s; skipping multi-teacher load. Fine for "
                    "inference/deploy; FATAL for training.",
                    missing,
                )
                self.mimic_teacher = None
                return
            self.multi_teacher = MultiTeacher(specs, device=self.device, strict=True)
            self.mimic_teacher = None
            log.info(
                "Multi-teacher distillation over %s (selected by obs %r).",
                [s.name for s in specs],
                self.config.mode_key,
            )
            return

        ckpt = self.config.teacher_checkpoint
        if not ckpt or not os.path.isfile(ckpt):
            log.warning(
                "Teacher checkpoint %r not found; skipping teacher load. Fine for "
                "inference/deploy; FATAL for training (set a valid agent.teacher_checkpoint).",
                ckpt,
            )
            self.mimic_teacher = None
            return
        assert self.config.teacher_actor is not None, (
            "Single-teacher distillation requires agent.teacher_actor (the reconstructed actor "
            "mu-model config). Set it, or use the multi-teacher path via agent.teachers."
        )
        self.mimic_teacher = MimicTeacher(
            teacher_actor=self.config.teacher_actor,
            mu_key=self.config.teacher_mu_key,
            checkpoint_path=ckpt,
            device=self.device,
        )

    def _teacher_label(self, obs_td: TensorDict) -> Tensor:
        """BC label at the student-visited state: one teacher, or per-env selection over several."""
        if self.multi_teacher is not None:
            assert self.config.mode_key in obs_td.keys(), (
                f"Multi-teacher distillation needs the mode observation {self.config.mode_key!r}. "
                f"Available: {sorted(obs_td.keys())}"
            )
            mode = obs_td[self.config.mode_key].argmax(dim=-1)
            return self.multi_teacher.act(obs_td, mode)
        assert self.mimic_teacher is not None, (
            "DAgger training requires a teacher, but none was loaded. Set a valid "
            "agent.teacher_checkpoint (or agent.teachers; see _setup_teacher)."
        )
        return self.mimic_teacher.act(obs_td)

    # -- noise lifecycle --------------------------------------------------
    def add_agent_info_to_obs(self, obs):
        obs["initial_noise"] = self.initial_noise.clone()
        return obs

    def post_env_step_modifications(self, dones, terminated, extras):
        dones, terminated, extras = super().post_env_step_modifications(dones, terminated, extras)
        reset_ids = dones.nonzero(as_tuple=False).squeeze(-1)
        if reset_ids.numel() > 0:
            self.initial_noise[reset_ids] = torch.randn(
                reset_ids.shape[0], self.config.model.num_out, device=self.device
            )
        return dones, terminated, extras

    # -- experience buffer ------------------------------------------------
    def register_algorithm_experience_buffer_keys(self):
        self.experience_buffer.register_key("teacher_action", shape=(self.config.model.num_out,))

    # -- rollout ----------------------------------------------------------
    def _teacher_mix_prob(self) -> float:
        c = self.config
        frac = min(self.current_epoch / max(c.dagger_anneal_epochs, 1), 1.0)
        return c.dagger_teacher_prob_start + frac * (c.dagger_teacher_prob_end - c.dagger_teacher_prob_start)

    def collect_rollout_step(self, obs_td: TensorDict, step):
        output_td = self.model(obs_td)

        # Frozen teacher's mean action is the BC label at this student-visited state,
        # already in the student's env-action space.
        teacher_action = self._teacher_label(obs_td)

        for key in self.model_output_keys:
            if key in output_td:
                assert torch.all(torch.isfinite(output_td[key])), f"NaN/Inf in {key}"
                self.experience_buffer.update_data(key, step, output_td[key])
        self.experience_buffer.update_data("teacher_action", step, teacher_action)

        # Optional teacher-driven exploration.
        mix = self._teacher_mix_prob()
        if mix > 0.0:
            use_teacher = (torch.rand(self.num_envs, 1, device=self.device) < mix).float()
            output_td["action"] = use_teacher * teacher_action + (1.0 - use_teacher) * output_td["action"]
        return output_td

    # -- optimization -----------------------------------------------------
    def perform_optimization_step(self, batch_dict, batch_idx) -> Dict:
        batch_td = TensorDict(batch_dict, batch_size=batch_dict["action"].shape[0])
        # DDP-wrapped forward (samples the base, encodes the goal, runs the decoder).
        # a_p is detached inside forward, so mean_action carries decoder+encoder grads only.
        batch_td = self.model(batch_td)
        student_action = batch_td["mean_action"]
        base_action = batch_td["base_action"]
        mu = batch_td["enc_mu"]
        logvar = batch_td["enc_logvar"]
        proprio = torch.cat([batch_td[k] for k in self.config.model.proprio_keys], dim=-1)
        teacher_action = batch_dict["teacher_action"]
        c = self.config

        # L_BC in env-action space (teacher shares the BeyondMimic-PD residual space).
        # Reaches the decoder and, through z, the encoder. Optional per-DOF weighting (arm emphasis),
        # mean-normalized so w_bc's scale is unchanged.
        sq_err = (student_action - teacher_action) ** 2
        if c.bc_action_weights:
            w_dim = torch.tensor(c.bc_action_weights, device=student_action.device, dtype=student_action.dtype)
            assert w_dim.numel() == student_action.shape[-1], (
                f"bc_action_weights has {w_dim.numel()} entries but the action is " f"{student_action.shape[-1]}-dim."
            )
            w_dim = w_dim * (w_dim.numel() / w_dim.sum().clamp_min(1e-6))  # mean(w) == 1
            bc_loss = torch.mean(sq_err * w_dim)
        else:
            bc_loss = torch.mean(sq_err)

        # L_flow: the proprio-only base learns the goal-marginal p(a | s_p). Target is
        # the detached teacher action -> no gradient into the flow via the target.
        if c.freeze_flow:
            flow_loss = torch.zeros((), device=student_action.device)
        else:
            flow_loss = self.model.flow.training_loss(teacher_action.detach(), proprio)

        # L_KL: keep the latent bottleneck near N(0, I) so a replacement encoder trained
        # for a new task decodes in-distribution under the frozen decoder.
        kl = 0.5 * torch.mean(torch.sum(torch.exp(logvar) + mu**2 - 1.0 - logvar, dim=-1))
        res_pen = torch.mean((student_action - base_action) ** 2)

        loss = c.w_bc * bc_loss + c.w_flow * flow_loss + c.beta_kl * kl + c.beta_res * res_pen

        # L_force: the SAME BC residual, measured in newtons. `g` rows come from the env and are
        # already zero on hands with no command and on envs running the other force branch, so this
        # term self-gates to the exertion shard with no explicit mask.
        force_loss = torch.zeros((), device=student_action.device)
        if c.w_force > 0.0:
            assert c.force_row_key in batch_dict, (
                f"w_force={c.w_force} but observation {c.force_row_key!r} is absent, so the "
                "force-space term would silently be zero. Register it in the env "
                f"(see tasks/force_dual/obs.py). Available: {sorted(batch_dict.keys())}"
            )
            g = batch_dict[c.force_row_key]  # [B, H*Ndof], detached (an observation)
            n_dof = student_action.shape[-1]
            assert g.shape[-1] % n_dof == 0, (
                f"{c.force_row_key!r} width {g.shape[-1]} is not a multiple of the action dim "
                f"{n_dof}; the reshape below would silently mis-align hands and DOFs."
            )
            g = g.view(g.shape[0], -1, n_dof)  # [B, H, Ndof]
            d_action = (student_action - teacher_action).unsqueeze(1)  # [B, 1, Ndof]
            d_force = (g * d_action).sum(dim=-1) / max(c.force_norm, 1e-6)  # [B, H] in F_max units
            # Mean over the WHOLE batch, not over the rows where g is nonzero. The rows of the
            # other force branch contribute exact zeros, so the effective weight scales with the
            # exertion shard fraction -- deliberate, because normalizing by the live count would
            # make w_force's meaning drift whenever the shard ratio is retuned.
            force_loss = torch.mean(d_force**2)
            loss = loss + c.w_force * force_loss

        # L_aux: keep the inferred state inside the latent (see model.aux_force_dim). Single-target by
        # default; multi-target (UniFP concurrent state estimator) when aux_target_keys is set.
        aux_loss = torch.zeros((), device=student_action.device)
        aux_terms: Dict[str, Tensor] = {}
        if c.w_aux > 0.0:
            assert (
                self.model.aux_force is not None
            ), f"w_aux={c.w_aux} but the model has no auxiliary head; set model.aux_force_dim > 0."
            pred = batch_td["aux_force_pred"]
            if c.aux_target_keys:
                assert len(c.aux_target_keys) == len(c.aux_target_dims), (
                    f"aux_target_keys ({len(c.aux_target_keys)}) and aux_target_dims "
                    f"({len(c.aux_target_dims)}) must be the same length."
                )
                weights = c.aux_target_weights or [1.0] * len(c.aux_target_keys)
                assert len(weights) == len(c.aux_target_keys), (
                    f"aux_target_weights ({len(weights)}) must match aux_target_keys " f"({len(c.aux_target_keys)})."
                )
                assert sum(c.aux_target_dims) == pred.shape[-1], (
                    f"aux_target_dims sum {sum(c.aux_target_dims)} != aux head width {pred.shape[-1]}; "
                    "set model.aux_force_dim to the sum of the target dims."
                )
                off = 0
                for key, dim, w in zip(c.aux_target_keys, c.aux_target_dims, weights, strict=True):
                    assert key in batch_dict, (
                        f"aux target {key!r} is absent from the buffer, so its term would silently be "
                        f"zero. Register it in the env. Available: {sorted(batch_dict.keys())}"
                    )
                    tgt = batch_dict[key]
                    assert tgt.shape[-1] == dim, f"aux target {key!r} width {tgt.shape[-1]} != declared dim {dim}."
                    term = torch.mean((pred[:, off : off + dim] - tgt) ** 2)
                    aux_terms[f"losses/aux_{key}"] = term.detach()
                    aux_loss = aux_loss + w * term
                    off += dim
            else:
                assert c.aux_target_key in batch_dict, (
                    f"w_aux={c.w_aux} but observation {c.aux_target_key!r} is absent, so the auxiliary "
                    f"term would silently be zero. Available: {sorted(batch_dict.keys())}"
                )
                aux_loss = torch.mean((pred - batch_dict[c.aux_target_key]) ** 2)
            loss = loss + c.w_aux * aux_loss

        # Per-mode BC, logged separately: a single averaged BC loss hides one branch quietly losing,
        # and the two branches do not converge at the same rate.
        per_mode: Dict[str, Tensor] = {}
        if self.multi_teacher is not None and c.mode_key in batch_dict:
            mode = batch_dict[c.mode_key].argmax(dim=-1)
            sq = torch.mean((student_action - teacher_action) ** 2, dim=-1)  # [B]
            for spec_mode, name in zip(self.multi_teacher.modes, self.multi_teacher.names, strict=True):
                sel = (mode == spec_mode).float()
                count = sel.sum()
                per_mode[f"losses/bc_{name}"] = (sq * sel).sum() / count.clamp_min(1.0)
                per_mode[f"info/frac_{name}"] = count / max(sel.numel(), 1)

        self.optimizer.zero_grad(set_to_none=True)
        self.fabric.backward(loss)
        log_dict = handle_model_grad_clipping(
            config=self.config,
            fabric=self.fabric,
            model=self.model,
            optimizer=self.optimizer,
            model_name="model",
        )
        self.optimizer.step()

        log_dict.update(
            {
                "losses/bc": bc_loss.detach(),
                "losses/flow": flow_loss.detach(),
                "losses/kl": kl.detach(),
                "losses/residual": res_pen.detach(),
                "losses/total": loss.detach(),
                # latent_norm is ||reparam z|| (dominated by the sigma*eps spread ->
                # ~sqrt(latent_dim) even when informative). The REAL collapse detector is
                # mu_norm (the deploy latent, z=mu at eval): mu_norm -> 0 with enc_sigma
                # -> 1 means the posterior collapsed onto the KL prior N(0,I) and the
                # latent carries no goal (goal-blind decoder). Watch mu_norm, not latent_norm.
                "info/latent_norm": torch.norm(batch_td["latent"], dim=-1).mean().detach(),
                "info/mu_norm": torch.norm(mu, dim=-1).mean().detach(),
                "info/enc_sigma": torch.exp(0.5 * logvar).mean().detach(),
                "info/teacher_mix_prob": torch.tensor(self._teacher_mix_prob()),
                "losses/force": force_loss.detach(),
                "losses/aux_force": aux_loss.detach(),
            }
        )
        log_dict.update({k: v.detach() for k, v in per_mode.items()})
        log_dict.update(aux_terms)
        return log_dict

    # -- checkpoint plumbing ---------------------------------------------
    def load_parameters(self, state_dict):
        super().load_parameters(state_dict)
        self.optimizer.load_state_dict(state_dict["optimizer"])

    def get_state_dict(self, state_dict):
        state_dict = super().get_state_dict(state_dict)
        state_dict["optimizer"] = self.optimizer.state_dict()
        return state_dict
