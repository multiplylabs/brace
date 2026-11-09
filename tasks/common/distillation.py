# SPDX-License-Identifier: Apache-2.0
"""RMA Phase-2 distillation: teacher (privileged) -> blind student, out-of-tree.

Distills the terrain-conforming RMA Phase-1 TEACHER
(``experiments/steering/mlp_dr_terrain_conform_rma.py``) into a DEPLOYABLE student.
The teacher's actor is an ``ExtrinsicsEncoderMLP`` that conditions its trunk on a
latent ``z_t`` produced from the PRIVILEGED terrain height scan. Only that terrain
encoder is non-deployable; the trunk + proprioception normalizer + logstd are
deployable and already encode the (AMP-shaped) gait.

So distillation is NOT RL (no PPO, no AMP, no rewards). It is supervised
regression: an ``AdaptationModule`` learns to predict ``z_t`` from a window of
DEPLOYABLE proprioception, while the teacher trunk stays frozen. Because ``z_t``
is a small bottleneck feeding a frozen trunk, matching the latent reproduces the
teacher's actions and yields a blind, deployable policy.

Training is on-policy DAgger:
  * roll out with a per-env mix of teacher-latent and student-latent actions
    (``teacher_mix_prob`` annealed 1 -> 0), so collected states approach the
    deployment (student-driven) distribution while avoiding a cold-start collapse;
  * the regression TARGET is always the teacher's ``z_t = encoder(terrain)``;
  * loss = MSE(student z, teacher z) + optional MSE on the resulting trunk action
    (weights the latent dims by their action sensitivity).

Everything here lives in the project bundle and is resolved via ``_target_``
(``get_class``), so no ProtoMotions/image change is needed beyond the Phase-1 build
that already ships ``ExtrinsicsEncoderMLP``.
"""

import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Optional

import torch
import torch.nn.functional as F
from lightning.fabric import Fabric
from protomotions.agents.base_agent.agent import BaseAgent
from protomotions.agents.base_agent.config import BaseAgentConfig, BaseModelConfig, OptimizerConfig
from protomotions.agents.base_agent.model import BaseModel
from protomotions.agents.common.common import weight_init
from protomotions.agents.common.config import ExtrinsicsEncoderMLPConfig
from protomotions.agents.utils.training import handle_model_grad_clipping
from protomotions.envs.base_env.env import BaseEnv
from protomotions.utils.hydra_replacement import get_class, instantiate
from tensordict import TensorDict
from torch import Tensor

from tasks.common.adaptation_module import AdaptationModuleConfig

log = logging.getLogger(__name__)

# Prefix under which the teacher actor's mu-model (the ExtrinsicsEncoderMLP) is
# stored inside a Phase-1 checkpoint's ["model"] state dict: PPOModel._actor is a
# PPOActor whose .mu is the ExtrinsicsEncoderMLP.
_TEACHER_MU_PREFIX = "_actor.mu."


# =============================================================================
# Config
# =============================================================================
@dataclass
class DistillationModelConfig(BaseModelConfig):
    """Model = frozen teacher (ExtrinsicsEncoderMLP) + trainable adaptation module."""

    _target_: str = "tasks.common.distillation.DistillationModel"
    # Identical to the Phase-1 actor's mu_model so weights load 1:1. in_keys are the
    # deployable proprioception fed to the trunk; extrinsics_keys is the privileged
    # terrain scan the teacher encoder (and thus the regression target) consumes.
    teacher_actor: ExtrinsicsEncoderMLPConfig = field(default_factory=ExtrinsicsEncoderMLPConfig)
    adaptation: AdaptationModuleConfig = field(default_factory=AdaptationModuleConfig)


@dataclass
class DistillationAgentConfig(BaseAgentConfig):
    """Supervised DAgger distillation agent config."""

    _target_: str = "tasks.common.distillation.DistillationAgent"
    model: DistillationModelConfig = field(default_factory=DistillationModelConfig)
    optimizer: OptimizerConfig = field(default_factory=lambda: OptimizerConfig(_target_="torch.optim.Adam", lr=5e-4))
    # Path to the Phase-1 teacher checkpoint (last.ckpt / score_based.ckpt).
    teacher_checkpoint: Optional[str] = field(
        default=None, metadata={"help": "Phase-1 teacher checkpoint to distill from."}
    )
    # On-policy DAgger schedule: fraction of envs driven by the teacher latent,
    # annealed linearly from _start to _end over _anneal_epochs.
    dagger_teacher_prob_start: float = field(default=1.0, metadata={"help": "Teacher-driven fraction at epoch 0."})
    dagger_teacher_prob_end: float = field(default=0.0, metadata={"help": "Teacher-driven fraction after anneal."})
    dagger_anneal_epochs: int = field(default=500, metadata={"help": "Epochs to anneal teacher fraction to end."})
    # Loss weights.
    latent_loss_coef: float = field(default=1.0, metadata={"help": "Weight on MSE(student z, teacher z)."})
    action_loss_coef: float = field(
        default=1.0, metadata={"help": "Weight on MSE of the trunk action from student vs teacher z. 0 disables."}
    )

    def __post_init__(self):
        # Distillation has no rewards -> keep reward normalization off.
        self.normalize_rewards = False


# =============================================================================
# Model
# =============================================================================
class DistillationModel(BaseModel):
    """Frozen teacher trunk/encoder + trainable proprioceptive adaptation module.

    Forward (per rollout step):
      z_teacher = teacher.encoder(terrain)          # privileged target
      z_student = adaptation(proprio history)        # deployable prediction
      a_* = teacher.mlp(cat(teacher.norm(proprio), z_*))
      action = per-env mix of a_teacher / a_student (DAgger), mean_action = a_student
    """

    config: DistillationModelConfig

    def __init__(self, config: DistillationModelConfig):
        super().__init__(config)

        TeacherClass = get_class(config.teacher_actor._target_)
        self.teacher = TeacherClass(config=config.teacher_actor)

        AdaptationClass = get_class(config.adaptation._target_)
        self.adaptation = AdaptationClass(config=config.adaptation)

        self.proprio_keys = list(config.teacher_actor.in_keys)
        self.extrinsics_keys = list(config.teacher_actor.extrinsics_keys)
        self.latent_key = config.adaptation.out_keys[0]
        self.teacher_latent_key = "teacher_latent"

        # Fraction of envs whose action is driven by the teacher latent this step
        # (set by the agent's DAgger schedule). 0 -> pure student rollout.
        self.teacher_mix_prob: float = 0.0
        # When True, ``mean_action`` is produced from the PRIVILEGED teacher latent
        # (the oracle). Used only by the teacher-vs-student validator to score the
        # teacher policy; training/deployment keep this False (student latent).
        self.eval_use_teacher: bool = False

        self.in_keys = list(set(self.proprio_keys + self.extrinsics_keys + self.adaptation.in_keys))
        self.out_keys = ["action", "mean_action", self.latent_key, self.teacher_latent_key]

    def train(self, mode: bool = True):
        """Keep the teacher permanently in eval mode (frozen norm stats + params)."""
        super().train(mode)
        self.teacher.eval()
        return self

    @torch.no_grad()
    def load_teacher(self, model_state_dict: Dict[str, Tensor]):
        """Load the teacher ExtrinsicsEncoderMLP weights from a Phase-1 checkpoint.

        Extracts the ``_actor.mu.*`` subset (encoder + proprio normalizer + trunk)
        and freezes it. Must be called AFTER lazy layers are materialized.
        """
        filtered = {
            k[len(_TEACHER_MU_PREFIX) :]: v for k, v in model_state_dict.items() if k.startswith(_TEACHER_MU_PREFIX)
        }
        assert filtered, (
            f"No '{_TEACHER_MU_PREFIX}' keys found in teacher checkpoint; "
            "is this a Phase-1 ExtrinsicsEncoderMLP actor checkpoint?"
        )
        missing, unexpected = self.teacher.load_state_dict(filtered, strict=False)
        assert not missing, f"Teacher submodule params not found in checkpoint: {missing}"
        if unexpected:
            log.warning("Ignoring unexpected teacher checkpoint keys: %s", unexpected)
        for param in self.teacher.parameters():
            param.requires_grad_(False)
        self.teacher.eval()

    def trunk_action(self, proprio_norm: Tensor, latent: Tensor) -> Tensor:
        return self.teacher.mlp(torch.cat([proprio_norm, latent], dim=-1))

    def forward(self, tensordict: TensorDict) -> TensorDict:
        # Privileged target latent from the terrain scan.
        priv = torch.cat([tensordict[k] for k in self.extrinsics_keys], dim=-1)
        z_teacher = self.teacher.encoder(priv)

        # Deployable predicted latent from proprioceptive history.
        tensordict = self.adaptation(tensordict)
        z_student = tensordict[self.latent_key]

        proprio = torch.cat([tensordict[k] for k in self.proprio_keys], dim=-1)
        proprio_norm = self.teacher.norm(proprio)

        a_student = self.trunk_action(proprio_norm, z_student)

        # The teacher (oracle) action is needed for DAgger mixing during rollout and
        # for teacher-vs-student validation; compute it only when one is active.
        a_teacher = None
        if self.teacher_mix_prob > 0.0 or self.eval_use_teacher:
            a_teacher = self.trunk_action(proprio_norm, z_teacher)

        if self.teacher_mix_prob <= 0.0:
            action = a_student
        else:
            mix = torch.rand(a_student.shape[0], 1, device=a_student.device) < self.teacher_mix_prob
            action = torch.where(mix, a_teacher, a_student)

        tensordict["action"] = action
        # Deterministic action for eval: teacher latent (oracle) only when the
        # validator asks for it, otherwise the deployable student latent.
        tensordict["mean_action"] = a_teacher if self.eval_use_teacher else a_student
        tensordict[self.teacher_latent_key] = z_teacher.detach()
        return tensordict


# =============================================================================
# Agent
# =============================================================================
class DistillationAgent(BaseAgent):
    """Supervised on-policy DAgger distillation of an RMA teacher into a student.

    Reuses ``BaseAgent.fit`` for the rollout/experience-buffer/eval/checkpoint loop
    but replaces the optimization step with latent regression. Only the adaptation
    module is optimized; the teacher trunk/encoder/normalizer are frozen.
    """

    config: DistillationAgentConfig

    def __init__(self, fabric: Fabric, env: BaseEnv, config: DistillationAgentConfig, root_dir: Optional[Path] = None):
        super().__init__(fabric, env, config, root_dir)

    def create_model(self) -> DistillationModel:
        ModelClass = get_class(self.config.model._target_)
        model: DistillationModel = ModelClass(config=self.config.model)
        model.apply(weight_init)
        return model

    def create_optimizers(self, model: DistillationModel):
        # Freeze the teacher; only the adaptation module trains.
        for param in model.teacher.parameters():
            param.requires_grad_(False)
        optimizer = instantiate(self.config.optimizer, params=list(model.adaptation.parameters()))
        self.adaptation, self.adaptation_optimizer = self.fabric.setup(model.adaptation, optimizer)

    def setup(self):
        super().setup()
        # Load teacher weights AFTER lazy modules are materialized by the dummy
        # forward in BaseAgent.setup(). Fresh runs distill from this checkpoint;
        # on resume, agent.load() later overwrites the whole model (teacher included).
        if self.config.teacher_checkpoint is not None:
            ckpt_path = Path(self.config.teacher_checkpoint)
            if ckpt_path.exists():
                log.info("Loading Phase-1 teacher from %s", ckpt_path.resolve())
                teacher_state = torch.load(ckpt_path.resolve(), map_location=self.device, weights_only=False)
                self.model.load_teacher(teacher_state["model"])
            else:
                # Expected on an job runtime retry/resume: the config's absolute path is
                # from the first run's (now-gone) session dir. agent.load(last.ckpt)
                # runs right after setup() and restores the full model (teacher
                # weights included), so skipping the fresh teacher load is safe.
                log.warning(
                    "Teacher checkpoint %s not found; skipping teacher load "
                    "(expected on resume/retry -- agent.load restores the full model).",
                    ckpt_path,
                )

    # -----------------------------
    # Checkpoint round-trip (adaptation optimizer)
    # -----------------------------
    def get_state_dict(self, state_dict):
        state_dict = super().get_state_dict(state_dict)
        state_dict["adaptation_optimizer"] = self.adaptation_optimizer.state_dict()
        return state_dict

    def load_parameters(self, state_dict):
        super().load_parameters(state_dict)
        if "adaptation_optimizer" in state_dict:
            self.adaptation_optimizer.load_state_dict(state_dict["adaptation_optimizer"])

    # -----------------------------
    # Rollout
    # -----------------------------
    def _teacher_mix_prob(self) -> float:
        cfg = self.config
        if cfg.dagger_anneal_epochs <= 0:
            return cfg.dagger_teacher_prob_end
        frac = min(self.current_epoch / cfg.dagger_anneal_epochs, 1.0)
        return cfg.dagger_teacher_prob_start + frac * (cfg.dagger_teacher_prob_end - cfg.dagger_teacher_prob_start)

    def collect_rollout_step(self, obs_td: TensorDict, step):
        # Drive the DAgger mixing schedule (used inside DistillationModel.forward).
        self.model.teacher_mix_prob = self._teacher_mix_prob()
        return super().collect_rollout_step(obs_td, step)

    def record_rollout_step(self, next_obs_td, actions, rewards, dones, terminated, done_indices, extras, step):
        super().record_rollout_step(next_obs_td, actions, rewards, dones, terminated, done_indices, extras, step)
        # Distance-only terrain curriculum: there is no AMP discriminator here, so
        # the curriculum's style gate never fires on its own (it needs record_amp,
        # and _amp_count stays 0 -> promotion frozen at the initial level). Feed a
        # passing style signal so promotion advances purely on walked distance
        # (the experiment sets amp_bar=0 and style_required_below_level=0). This
        # gives the student the same flat->steep terrain spread the teacher saw.
        if getattr(self.env, "terrain_curriculum", None) is not None:
            self.env.curriculum_record_amp(torch.ones(self.num_envs, device=self.device))

    # -----------------------------
    # Optimization (supervised latent regression)
    # -----------------------------
    def perform_optimization_step(self, batch_dict, batch_idx) -> Dict:
        batch = batch_dict["teacher_latent"].shape[0]
        adapt_in = {k: batch_dict[k] for k in self.model.adaptation.in_keys}
        td = TensorDict(adapt_in, batch_size=[batch])

        # Recompute the student latent WITH gradients from the stored history.
        td = self.adaptation(td)
        pred = td[self.model.latent_key]
        target = batch_dict["teacher_latent"]  # stored detached at rollout time

        latent_loss = F.mse_loss(pred, target)
        loss = self.config.latent_loss_coef * latent_loss

        log_dict = {
            "losses/latent_mse": latent_loss.detach(),
            "info/teacher_mix_prob": torch.tensor(self.model.teacher_mix_prob, device=self.device),
            "info/student_latent_norm": pred.detach().norm(dim=-1).mean(),
            "info/teacher_latent_norm": target.norm(dim=-1).mean(),
        }

        if self.config.action_loss_coef > 0:
            proprio = torch.cat([batch_dict[k] for k in self.model.proprio_keys], dim=-1)
            proprio_norm = self.model.teacher.norm(proprio)  # frozen (teacher in eval)
            # Route through the model's trunk-action hook so a two-head teacher
            # (shared trunk -> policy head) overrides the action computation.
            a_pred = self.model.trunk_action(proprio_norm, pred)
            with torch.no_grad():
                a_tgt = self.model.trunk_action(proprio_norm, target)
            action_loss = F.mse_loss(a_pred, a_tgt)
            loss = loss + self.config.action_loss_coef * action_loss
            log_dict["losses/action_mse"] = action_loss.detach()

        self.adaptation_optimizer.zero_grad(set_to_none=True)
        self.fabric.backward(loss)
        grad_dict = handle_model_grad_clipping(
            config=self.config,
            fabric=self.fabric,
            model=self.adaptation,
            optimizer=self.adaptation_optimizer,
            model_name="adaptation",
        )
        log_dict.update(grad_dict)
        self.adaptation_optimizer.step()

        log_dict["losses/total"] = loss.detach()
        return log_dict
