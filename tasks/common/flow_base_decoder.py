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
"""Flow base policy + goal-conditioned decoder, distilled via in-loop DAgger.

A two-stage controller in the OmniXtreme (arXiv:2602.23843) "flow base + residual"
shape, distilled from a frozen ProtoMotions mimic teacher:

* **Flow base** ``a_p ~ Flow(s_p)`` -- a proprio-*only* flow-matching policy over the
  29-DoF action (:class:`tasks.common.flow_prior.FlowPrior` with ``latent_dim = num_out``).
  It never sees the goal, so its flow-matching target -- the (detached) teacher action --
  makes it learn the *goal-marginal* action distribution ``p(a | s_p)``: the strong,
  reusable base. Because a continuous reference trajectory makes ``s_g`` a distribution
  tightly around ``s_p``, this marginal is well-scaled and the goal only has to steer it.
* **Goal decoder** ``a_t = Decoder(a_p, s_g, s_p)`` -- deployable, 29-DoF joint-angle
  action. By default a *residual* head ``a_t = a_p + Delta(a_p, s_g, s_p)`` with a
  zero-init last layer, so at init the decoder is a pass-through of the base and the base
  provably carries the output. Any goal representation can be swapped in here (optionally
  over a frozen base, ``freeze_flow=True``) without retraining the base.

Objective per minibatch (joint in-loop DAgger on the on-policy buffer):

    L = w_bc * L_BC + w_flow * L_flow + beta_res * L_res
    L_BC   = MSE( a_t, teacher_action )                         # env-action space
    L_flow = || v_theta(a_tau, tau, s_p) - (a1 - a0) ||^2,  a1 = sg[teacher_action]
    L_res  = mean(|| a_t - a_p ||^2)                            # keep the residual small

Gradient routing (the key correctness item, mirroring :mod:`tasks.common.flow_distill`):
``a_p`` is **detached** before the decoder, so ``L_flow`` reaches only the flow and
``L_BC`` reaches only the decoder -- the flow is never bent to make the decoder's job
easy, and the decoder trains on samples from the current base distribution.

The teacher is a frozen BeyondMimic/L2C2 mimic PPO actor run in-loop
(:class:`tasks.common.mimic_teacher.MimicTeacher`); it shares the student's robot and
action space, so its mean action is the BC target directly (no ONNX, no joint
permutation, no BM-PD rad-target inversion).
"""

from __future__ import annotations

import logging
import os
from dataclasses import dataclass, field
from typing import Dict, List, Optional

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
class FlowBaseDecoderModelConfig(BaseModelConfig):
    _target_: str = "tasks.common.flow_base_decoder.FlowBaseDecoderModel"

    # Observation key groups. proprio conditions the flow base AND the decoder;
    # goal (mimic target poses) conditions the decoder only.
    proprio_keys: List[str] = field(default_factory=list)
    goal_keys: List[str] = field(default_factory=list)

    num_out: int = 29  # 29-DoF action; also the flow base output ("a_p") width.

    decoder_units: int = 1024
    decoder_layers: int = 4
    activation: str = "relu"
    normalize_obs: bool = True
    norm_clamp_value: float = 5.0
    # When True (default): a_t = a_p + Delta(a_p, s_g, s_p), Delta head zero-init ->
    # the decoder starts as a pass-through of the base and the base carries the output
    # (OmniXtreme residual head). When False: a_t = Decoder(a_p, s_g, s_p) directly,
    # with a_p a plain input feature.
    decoder_residual: bool = True

    flow_prior: FlowPriorConfig = field(default_factory=FlowPriorConfig)
    optimizer: OptimizerConfig = field(default_factory=lambda: OptimizerConfig(lr=2e-5))


@dataclass
class FlowBaseDecoderAgentConfig(BaseAgentConfig):
    _target_: str = "tasks.common.flow_base_decoder.FlowBaseDecoderAgent"
    model: FlowBaseDecoderModelConfig = field(default_factory=FlowBaseDecoderModelConfig)

    # Teacher (frozen ProtoMotions mimic PPO actor; see tasks.common.mimic_teacher).
    controlled_dof_names: List[str] = field(default_factory=list)
    teacher_checkpoint: Optional[str] = None
    teacher_actor: MLPWithConcatConfig = field(default_factory=MLPWithConcatConfig)
    teacher_mu_key: str = "actor_trunk_out"

    # Loss weights.
    w_bc: float = 1.0
    w_flow: float = 1.0
    beta_res: float = 0.0  # optional penalty on ||a_t - a_p|| to keep the base strong.

    # Pretrain-then-plug-in: freeze the flow base and train only the goal decoder.
    freeze_flow: bool = False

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
class _GoalDecoder(nn.Module):
    """Goal-conditioned decoder pi(a_t | a_p, s_g, s_p).

    Normalizes the (proprio + goal) conditioning, concatenates the raw base action
    ``a_p``, and maps through an MLP to a 29-DoF output. In residual mode the final
    head is a zero-init ``nn.Linear`` and the returned action is ``a_p + Delta`` so the
    decoder begins as a pass-through of the base.
    """

    def __init__(self, cfg: FlowBaseDecoderModelConfig):
        super().__init__()
        self.cfg = cfg
        self.cond_norm = NormObsBase(
            NormObsBaseConfig(normalize_obs=cfg.normalize_obs, norm_clamp_value=cfg.norm_clamp_value)
        )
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

    def forward(self, base_action: Tensor, goal: Tensor, proprio: Tensor) -> Tensor:
        cond = self.cond_norm(torch.cat([proprio, goal], dim=-1))
        out = self.head(self.backbone(torch.cat([base_action, cond], dim=-1)))
        return base_action + out if self.cfg.decoder_residual else out


class FlowBaseDecoderModel(BaseModel):
    """Flow base ``a_p ~ Flow(s_p)`` + goal decoder ``a_t = Decoder(a_p, s_g, s_p)``."""

    config: FlowBaseDecoderModelConfig

    def __init__(self, config: FlowBaseDecoderModelConfig):
        super().__init__(config)
        assert config.proprio_keys, "FlowBaseDecoderModel requires proprio_keys"
        assert config.goal_keys, "FlowBaseDecoderModel requires goal_keys"
        self.proprio_keys = list(config.proprio_keys)
        self.goal_keys = list(config.goal_keys)
        self.base_dim = config.num_out

        # Flow base over the 29-DoF action, conditioned on proprio only.
        flow_cfg = config.flow_prior
        flow_cfg.latent_dim = config.num_out
        self.flow = FlowPrior(flow_cfg)
        self.decoder = _GoalDecoder(config)

        self.in_keys = list(set(self.proprio_keys + self.goal_keys + ["initial_noise"]))
        self.out_keys = ["action", "mean_action", "base_action", "residual"]
        self._flow_materialized = False

    # -- helpers ----------------------------------------------------------
    def proprio_cond(self, td: TensorDict) -> Tensor:
        return torch.cat([td[k] for k in self.proprio_keys], dim=-1)

    def goal_cond(self, td: TensorDict) -> Tensor:
        return torch.cat([td[k] for k in self.goal_keys], dim=-1)

    def _base_noise(self, td: TensorDict, proprio: Tensor) -> Tensor:
        """External flow base noise (ONNX-input analogue). Falls back to a fresh draw
        on the base agent's setup dummy pass, which builds obs without initial_noise."""
        if "initial_noise" in td.keys():
            return td["initial_noise"]
        return torch.randn(proprio.shape[0], self.base_dim, device=proprio.device, dtype=proprio.dtype)

    # -- forward ----------------------------------------------------------
    def forward(self, tensordict: TensorDict) -> TensorDict:
        """Sample the flow base, then decode with the goal. Same path for rollout,
        eval, and deploy -- the base is always the flow (no goal-encoder branch)."""
        proprio = self.proprio_cond(tensordict)
        goal = self.goal_cond(tensordict)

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

        action = self.decoder(base_action, goal, proprio)
        tensordict["base_action"] = base_action
        tensordict["residual"] = action - base_action
        tensordict["action"] = action
        tensordict["mean_action"] = action
        return tensordict


# ======================================================================
# Agent
# ======================================================================
class FlowBaseDecoderAgent(BaseAgent):
    """In-loop DAgger distillation into the flow-base + goal-decoder controller."""

    model: FlowBaseDecoderModel
    config: FlowBaseDecoderAgentConfig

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
        model: FlowBaseDecoderModel = ModelClass(config=self.config.model)
        model.apply(weight_init)
        # weight_init overwrites the decoder head; re-zero it for a true residual start.
        if self.config.model.decoder_residual:
            nn.init.zeros_(model.decoder.head.weight)
            nn.init.zeros_(model.decoder.head.bias)
        return model

    def create_optimizers(self, model: FlowBaseDecoderModel):
        if self.config.freeze_flow:
            for p in model.flow.parameters():
                p.requires_grad_(False)
            params = [p for p in model.parameters() if p.requires_grad]
        else:
            params = list(model.parameters())
        optimizer = instantiate(self.config.model.optimizer, params=params)
        self.model, self.optimizer = self.fabric.setup(model, optimizer)

    def _setup_teacher(self) -> None:
        from tasks.common.mimic_teacher import MimicTeacher

        # The teacher is a training-only label source; inference/deploy never queries it.
        # Cluster-trained checkpoints bake an unreachable /tmp/ray/.../teacher_checkpoints
        # path into their config, so skip (with a warning) when the file is absent rather
        # than crashing inference_agent's setup(). Training always ships a valid teacher,
        # so this only no-ops off the training path (guarded in collect_rollout_step).
        ckpt = self.config.teacher_checkpoint
        if not ckpt or not os.path.isfile(ckpt):
            log.warning(
                "Teacher checkpoint %r not found; skipping teacher load. Fine for "
                "inference/deploy; FATAL for training (set a valid agent.teacher_checkpoint).",
                ckpt,
            )
            self.mimic_teacher = None
            return
        self.mimic_teacher = MimicTeacher(
            teacher_actor=self.config.teacher_actor,
            mu_key=self.config.teacher_mu_key,
            checkpoint_path=ckpt,
            device=self.device,
        )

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
        assert self.mimic_teacher is not None, (
            "DAgger training requires a teacher, but none was loaded. Set a valid "
            "agent.teacher_checkpoint (see _setup_teacher)."
        )
        teacher_action = self.mimic_teacher.act(obs_td)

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
        # DDP-wrapped forward (samples the base, runs the decoder). a_p is detached
        # inside forward, so mean_action carries decoder grads only.
        batch_td = self.model(batch_td)
        student_action = batch_td["mean_action"]
        base_action = batch_td["base_action"]
        proprio = torch.cat([batch_td[k] for k in self.config.model.proprio_keys], dim=-1)
        teacher_action = batch_dict["teacher_action"]

        # L_BC in env-action space (teacher shares the BeyondMimic-PD residual space).
        bc_loss = torch.mean((student_action - teacher_action) ** 2)

        # L_flow: the proprio-only base learns the goal-marginal p(a | s_p). Target is
        # the detached teacher action -> no gradient into the flow via the target.
        c = self.config
        if c.freeze_flow:
            flow_loss = torch.zeros((), device=student_action.device)
        else:
            flow_loss = self.model.flow.training_loss(teacher_action.detach(), proprio)

        res_pen = torch.mean((student_action - base_action) ** 2)

        loss = c.w_bc * bc_loss + c.w_flow * flow_loss + c.beta_res * res_pen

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
                "losses/residual": res_pen.detach(),
                "losses/total": loss.detach(),
                "info/teacher_mix_prob": torch.tensor(self._teacher_mix_prob()),
            }
        )
        return log_dict

    # -- checkpoint plumbing ---------------------------------------------
    def load_parameters(self, state_dict):
        super().load_parameters(state_dict)
        self.optimizer.load_state_dict(state_dict["optimizer"])

    def get_state_dict(self, state_dict):
        state_dict = super().get_state_dict(state_dict)
        state_dict["optimizer"] = self.optimizer.state_dict()
        return state_dict
