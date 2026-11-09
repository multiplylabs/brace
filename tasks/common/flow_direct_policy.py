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
"""DIRECT flow policy: every observation conditions one flow model, which emits the action.

    a_t ~ Flow_theta( s_all ),      s_all = proprio + goal + task block

No encoder. No latent. No decoder. The whole policy is the conditional flow-matching field
``v_theta(a_tau, tau, s_all)``, integrated from noise to an action at every control step. This is
the ablation of :mod:`tasks.common.flow_base_latent_decoder`, which splits the same job into a
proprio-only flow BASE, a goal encoder with a latent bottleneck, and a decoder.

WHY YOU MIGHT PREFER IT. The three-stage model exists to make the decoder *task-agnostic* (freeze
flow + decoder, retrain only the encoder for a new task). If you are not going to exploit that, the
split costs you two things. First, a bottleneck: with no measured force in the observation, the
whole implicit load estimate has to squeeze through the latent, competing against the mimic goal --
which is why that recipe needs an auxiliary head just to keep the load alive in ``z``. Here there is
no bottleneck to lose it through, and the auxiliary head is therefore DELIBERATELY ABSENT. Second, a
seam: the deployed action comes out of a decoder that BC supervises directly, while the flow base is
supervised separately, and the two can disagree.

WHAT IT COSTS, STATED HONESTLY. Conditioning the flow on the FULL observation makes the target
distribution ``p(a | s_all)`` essentially a point mass -- both teachers are deterministic, and the
mode flag that selects between them is part of the conditioning. So the flow's generative capacity
buys nothing: it degenerates into a regressor wrapped in an ODE, and you pay ``num_sample_steps``
network evaluations per control step for a sample you could have got in one. That is the opposite of
the three-stage design, where the base is deliberately goal-BLIND and therefore genuinely multimodal
(exerting and resisting are different actions from the same proprioception) and the flow is earning
its keep. Run this to find out whether the bottleneck was helping or hurting -- not because the
generative machinery is doing more work here.

OBJECTIVE. Conditional flow matching IS the imitation objective; there is no separate BC term:

    L_flow  = || v_theta(a_tau, tau, s_all) - (a1 - a0) ||^2,   a1 = sg[teacher_action], a0 ~ N(0,I)
    L_force = || g(q) . ( v_theta - (a1 - a0) ) / F_max ||^2     (optional, exertion shard only)

``L_force`` re-measures the SAME residual in newtons instead of radians, using the env-supplied
linearized action -> along-axis hand-force map. It applies to the velocity residual rather than to an
action residual because :meth:`FlowPrior.sample` runs under ``no_grad`` -- the sampled action is not
differentiable, by design, and this module does not reach into the sampler to change that. Under the
linear probability path the field integrates to ``a1 - a0``, so a velocity error in a given action
direction integrates to an action error in that same direction: weighting the residual by ``g``
still puts capacity where the contact normal can feel it.

DDP CORRECTNESS. The flow-matching residual is computed inside :meth:`forward` (when a teacher
action is present in the tensordict), NOT in the agent's optimization step. That matters: torch DDP
marks its reducer during the wrapped forward, so a parameter whose only grad-producing use happens
outside that forward is treated as unused. Sampling is under ``no_grad``, so if the residual were
computed in the agent the flow's parameters would produce gradients that never get all-reduced --
each rank would silently train its own flow. Keeping it in ``forward`` keeps every trainable
parameter on the DDP-marked path.

Multi-task labelling reuses :class:`tasks.common.multi_teacher.MultiTeacher` unchanged.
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
from protomotions.agents.common.common import weight_init
from protomotions.agents.common.config import MLPWithConcatConfig
from protomotions.agents.utils.training import handle_model_grad_clipping
from protomotions.utils.hydra_replacement import get_class, instantiate
from tensordict import TensorDict
from torch import Tensor

from tasks.common.flow_prior import FlowPrior, FlowPriorConfig
from tasks.common.multi_teacher import MultiTeacher, TeacherSpec

log = logging.getLogger(__name__)

# Key under which the teacher label is threaded into the model's forward so the flow-matching
# residual can be built on the DDP-marked path. Present only during optimization.
TEACHER_ACTION_KEY = "teacher_action"
# Per-sample flow-matching residual (velocity error), written by forward() when a target is present.
CFM_RESIDUAL_KEY = "cfm_residual"


# ======================================================================
# Config
# ======================================================================
@dataclass
class FlowDirectPolicyModelConfig(BaseModelConfig):
    _target_: str = "tasks.common.flow_direct_policy.FlowDirectPolicyModel"

    # EVERY observation the policy sees, concatenated into the flow's conditioning. There is no
    # proprio/goal split here -- that split only exists to make one module goal-blind, and this
    # architecture has no such module.
    cond_keys: List[str] = field(default_factory=list)

    num_out: int = 29  # action dim; the flow's sample dim is forced to match.

    # The flow net IS the policy now, so it must be sized like one. The three-stage recipe's base is
    # 256x3 because a decoder sits downstream to clean up; nothing does here.
    flow: FlowPriorConfig = field(default_factory=FlowPriorConfig)
    optimizer: OptimizerConfig = field(default_factory=lambda: OptimizerConfig(lr=2e-5))


@dataclass
class FlowDirectPolicyAgentConfig(BaseAgentConfig):
    _target_: str = "tasks.common.flow_direct_policy.FlowDirectPolicyAgent"
    model: FlowDirectPolicyModelConfig = field(default_factory=FlowDirectPolicyModelConfig)

    controlled_dof_names: List[str] = field(default_factory=list)

    # Single frozen teacher. Optional for the same reason as everywhere else in this repo:
    # MLPWithConcatConfig() asserts on a missing num_out, so a default_factory would crash at
    # config-build time for any recipe that uses the multi-teacher path and never sets this.
    teacher_checkpoint: Optional[str] = None
    teacher_actor: Optional[MLPWithConcatConfig] = None
    teacher_mu_key: str = "actor_trunk_out"

    # Multi-teacher: when non-empty, every teacher is queried each step and the label is gathered
    # per env from `mode_key` (argmax of a one-hot flag).
    teachers: List[TeacherSpec] = field(default_factory=list)
    mode_key: str = "task_mode"

    w_flow: float = 1.0

    # Force-space weighting of the flow-matching residual (0 disables). See the module docstring for
    # why this rides on the velocity residual rather than an action residual.
    w_force: float = 0.0
    force_row_key: str = "force_row_obs"
    force_norm: float = 9.0

    # DAgger exploration schedule (0 => fully student-driven / on-policy distillation).
    dagger_teacher_prob_start: float = 0.0
    dagger_teacher_prob_end: float = 0.0
    dagger_anneal_epochs: int = 500

    def __post_init__(self):
        # Distillation is supervised; never normalize rewards.
        self.normalize_rewards = False


# ======================================================================
# Model
# ======================================================================
class FlowDirectPolicyModel(BaseModel):
    """``a_t ~ Flow(s_all)``: the flow field is the entire policy. See the module docstring."""

    config: FlowDirectPolicyModelConfig

    def __init__(self, config: FlowDirectPolicyModelConfig):
        super().__init__(config)
        assert config.cond_keys, "FlowDirectPolicyModel requires cond_keys (all policy observations)"
        assert config.flow.mode == "flow", (
            f"FlowDirectPolicyModel assumes linear-path flow matching; got mode={config.flow.mode!r}. "
            "The residual built below is the flow-matching velocity error and has no diffusion analogue."
        )
        self.cond_keys = list(config.cond_keys)

        flow_cfg = config.flow
        flow_cfg.latent_dim = config.num_out  # the flow samples the ACTION, not a latent
        self.flow = FlowPrior(flow_cfg)

        self.in_keys = list(set([*self.cond_keys, "initial_noise"]))
        # cfg_residual is deliberately NOT an out_key: it exists only when a teacher label is
        # threaded in, and the base agent registers buffer keys from a dummy forward over
        # observations alone (where it is absent).
        self.out_keys = ["action", "mean_action"]
        self._flow_materialized = False

    # -- helpers ----------------------------------------------------------
    def cond(self, td: TensorDict) -> Tensor:
        return torch.cat([td[k] for k in self.cond_keys], dim=-1)

    def _noise(self, td: TensorDict, cond: Tensor) -> Tensor:
        """External ODE start (the ONNX-input analogue). Falls back to a fresh draw on the base
        agent's setup dummy pass, which builds observations without ``initial_noise``."""
        if "initial_noise" in td.keys():
            return td["initial_noise"]
        return torch.randn(cond.shape[0], self.config.num_out, device=cond.device, dtype=cond.dtype)

    def _cfm_residual(self, target: Tensor, cond: Tensor) -> Tensor:
        """Per-sample flow-matching residual ``v_theta(a_tau, tau, s) - (a1 - a0)``.

        Mirrors :meth:`FlowPrior._flow_loss` but returns the residual instead of its mean, so the
        agent can additionally measure it through the force metric. Kept here (not in the agent) so
        every trainable parameter is exercised on the DDP-marked forward path.
        """
        flow = self.flow
        cond_n = flow._norm_cond(cond)  # noqa: SLF001  (in-repo module; mirrors _flow_loss exactly)
        a0 = torch.randn_like(target)
        tau = flow._sample_time(target.shape[0], target.device, target.dtype)  # noqa: SLF001
        a_tau = (1.0 - tau)[:, None] * a0 + tau[:, None] * target
        target_v = target - a0
        return flow.field(a_tau, tau, cond_n) - target_v

    # -- forward ----------------------------------------------------------
    def forward(self, tensordict: TensorDict) -> TensorDict:
        cond = self.cond(tensordict)

        if not self._flow_materialized:
            # One-time: give the flow's LazyLinear layers + conditioning-normalizer buffers concrete
            # shapes during the base agent's dummy pass, before DDP wrapping.
            self.flow.materialize(cond.detach())
            self._flow_materialized = True

        # Deployed path: integrate the field from the (per-episode fixed) noise seed to an action.
        # Under no_grad inside FlowPrior -- the sample is not a differentiable function of theta,
        # which is exactly why training supervises the FIELD rather than the sample.
        action = self.flow.sample(cond, self._noise(tensordict, cond))
        tensordict["action"] = action
        tensordict["mean_action"] = action

        # Training path: build the flow-matching residual here so the flow's parameters are used on
        # the DDP-marked forward (see the module docstring).
        if TEACHER_ACTION_KEY in tensordict.keys():
            tensordict[CFM_RESIDUAL_KEY] = self._cfm_residual(tensordict[TEACHER_ACTION_KEY].detach(), cond)
        return tensordict


# ======================================================================
# Agent
# ======================================================================
class FlowDirectPolicyAgent(BaseAgent):
    """In-loop DAgger distillation into a single conditional flow policy."""

    model: FlowDirectPolicyModel
    config: FlowDirectPolicyAgentConfig

    # -- setup ------------------------------------------------------------
    def setup(self):
        # ODE start seed, held fixed within an episode (reseeded per reset) so the sampled action is
        # temporally coherent rather than re-drawn every control step.
        self.initial_noise = torch.randn(
            self.num_envs, self.config.model.num_out, dtype=torch.float, device=self.device
        )
        super().setup()
        self._setup_teacher()

    def create_model(self):
        ModelClass = get_class(self.config.model._target_)
        model: FlowDirectPolicyModel = ModelClass(config=self.config.model)
        model.apply(weight_init)
        return model

    def create_optimizers(self, model: FlowDirectPolicyModel):
        optimizer = instantiate(self.config.model.optimizer, params=list(model.parameters()))
        self.model, self.optimizer = self.fabric.setup(model, optimizer)

    def _setup_teacher(self) -> None:
        from tasks.common.mimic_teacher import MimicTeacher

        # Teachers are a training-only label source; inference/deploy never queries one. Cluster
        # checkpoints bake unreachable /tmp/ray paths, so a missing file warns instead of crashing
        # inference_agent's setup(); training is guarded in collect_rollout_step.
        self.multi_teacher: Optional[MultiTeacher] = None
        self.mimic_teacher: Optional[MimicTeacher] = None

        if self.config.teachers:
            missing = [
                s.name for s in self.config.teachers if not s.checkpoint or not os.path.isfile(str(s.checkpoint))
            ]
            if missing:
                log.warning(
                    "Teacher checkpoints missing for %s; skipping multi-teacher load. Fine for "
                    "inference/deploy; FATAL for training.",
                    missing,
                )
                return
            self.multi_teacher = MultiTeacher(list(self.config.teachers), device=self.device, strict=True)
            log.info(
                "Direct-flow multi-teacher distillation over %s (selected by obs %r).",
                [s.name for s in self.config.teachers],
                self.config.mode_key,
            )
            return

        ckpt = self.config.teacher_checkpoint
        if not ckpt or not os.path.isfile(ckpt):
            log.warning("Teacher checkpoint %r not found; skipping load (fatal for training).", ckpt)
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
        if self.multi_teacher is not None:
            assert self.config.mode_key in obs_td.keys(), (
                f"Multi-teacher distillation needs the mode observation {self.config.mode_key!r}. "
                f"Available: {sorted(obs_td.keys())}"
            )
            return self.multi_teacher.act(obs_td, obs_td[self.config.mode_key].argmax(dim=-1))
        assert self.mimic_teacher is not None, (
            "DAgger training requires a teacher, but none was loaded. Set agent.teacher_checkpoint "
            "or agent.teachers (see _setup_teacher)."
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
        self.experience_buffer.register_key(TEACHER_ACTION_KEY, shape=(self.config.model.num_out,))

    # -- rollout ----------------------------------------------------------
    def _teacher_mix_prob(self) -> float:
        c = self.config
        frac = min(self.current_epoch / max(c.dagger_anneal_epochs, 1), 1.0)
        return c.dagger_teacher_prob_start + frac * (c.dagger_teacher_prob_end - c.dagger_teacher_prob_start)

    def collect_rollout_step(self, obs_td: TensorDict, step):
        output_td = self.model(obs_td)
        teacher_action = self._teacher_label(obs_td)

        for key in self.model_output_keys:
            if key in output_td:
                assert torch.all(torch.isfinite(output_td[key])), f"NaN/Inf in {key}"
                self.experience_buffer.update_data(key, step, output_td[key])
        self.experience_buffer.update_data(TEACHER_ACTION_KEY, step, teacher_action)

        mix = self._teacher_mix_prob()
        if mix > 0.0:
            use_teacher = (torch.rand(self.num_envs, 1, device=self.device) < mix).float()
            output_td["action"] = use_teacher * teacher_action + (1.0 - use_teacher) * output_td["action"]
        return output_td

    # -- optimization -----------------------------------------------------
    def perform_optimization_step(self, batch_dict, batch_idx) -> Dict:
        c = self.config
        batch_td = TensorDict(batch_dict, batch_size=batch_dict["action"].shape[0])
        # The DDP-wrapped forward both re-samples the action and builds the flow-matching residual
        # (teacher_action is in the buffer, hence in batch_td). Every trainable parameter is
        # therefore exercised on the marked path.
        batch_td = self.model(batch_td)
        resid = batch_td[CFM_RESIDUAL_KEY]

        flow_loss = torch.mean(resid**2)
        loss = c.w_flow * flow_loss

        # Re-measure the same residual in newtons. `g` is an env observation (already zero on hands
        # with no command and on envs running the other force branch), so this self-gates to the
        # exertion shard without an explicit mask.
        force_loss = torch.zeros((), device=resid.device)
        if c.w_force > 0.0:
            assert c.force_row_key in batch_dict, (
                f"w_force={c.w_force} but observation {c.force_row_key!r} is absent, so the "
                f"force-space term would silently be zero. Available: {sorted(batch_dict.keys())}"
            )
            g = batch_dict[c.force_row_key]
            n_dof = resid.shape[-1]
            assert (
                g.shape[-1] % n_dof == 0
            ), f"{c.force_row_key!r} width {g.shape[-1]} is not a multiple of the action dim {n_dof}."
            g = g.view(g.shape[0], -1, n_dof)  # [B, H, Ndof]
            d_force = (g * resid.unsqueeze(1)).sum(dim=-1) / max(c.force_norm, 1e-6)  # [B, H]
            force_loss = torch.mean(d_force**2)
            loss = loss + c.w_force * force_loss

        # Per-mode flow loss. A single average hides one branch quietly losing, and the two branches
        # do not converge at the same rate.
        per_mode: Dict[str, Tensor] = {}
        if self.multi_teacher is not None and c.mode_key in batch_dict:
            mode = batch_dict[c.mode_key].argmax(dim=-1)
            sq = torch.mean(resid**2, dim=-1)
            for spec_mode, name in zip(self.multi_teacher.modes, self.multi_teacher.names, strict=True):
                sel = (mode == spec_mode).float()
                count = sel.sum()
                per_mode[f"losses/flow_{name}"] = (sq * sel).sum() / count.clamp_min(1.0)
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
                "losses/flow": flow_loss.detach(),
                "losses/force": force_loss.detach(),
                "losses/total": loss.detach(),
                # The sampled action vs the label. NOT a training signal (the sample is not
                # differentiable) -- it is the number that actually predicts deploy behaviour, and
                # it can diverge from losses/flow if num_sample_steps is too coarse for the field.
                "info/sample_action_mse": (
                    torch.mean((batch_td["mean_action"] - batch_dict[TEACHER_ACTION_KEY]) ** 2).detach()
                ),
                "info/teacher_mix_prob": torch.tensor(self._teacher_mix_prob()),
            }
        )
        log_dict.update({k: v.detach() for k, v in per_mode.items()})
        return log_dict

    # -- checkpoint plumbing ---------------------------------------------
    def load_parameters(self, state_dict):
        super().load_parameters(state_dict)
        self.optimizer.load_state_dict(state_dict["optimizer"])

    def get_state_dict(self, state_dict):
        state_dict = super().get_state_dict(state_dict)
        state_dict["optimizer"] = self.optimizer.state_dict()
        return state_dict
