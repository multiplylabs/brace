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
"""RMA Phase-2 distillation for a teacher that must also EXERT FORCE.

Extends :mod:`tasks.common.two_head_distillation` with the two things a force-exerting teacher needs
that a pure locomotion teacher does not.

WHY THE PLAIN RECIPE LOSES FORCE
--------------------------------
The terrain+force teacher's actor observes NO force channel -- ``hand_force_cmd`` and
``hand_force_meas`` are both critic-only. It exerts force purely by TRACKING ``x_priv`` accurately: the
commanded lead ``F/K_v`` is baked into the goal, and holding that lead against the contact spring IS
the force. So exerted force is not a separate skill the student could lose independently --

    F_meas = K_v * (achieved hand lead)   =>   force error IS arm-tracking error, in newtons.

That single identity drives both features below. A distillation loss that is slack about the arm is
therefore slack about the force, and the usual RMA symptom ("upper-body tracking degrades") is the
same failure as "the student stopped pushing".

(1) MULTI-TARGET AUXILIARY HEAD -- UniFP's concurrent state estimator
--------------------------------------------------------------------
Ported from ``experiments/force_dual/flow_dual_force_richobs_stockgains_unifp.py`` (UniFP, CoRL 2025,
``extras/UniFP``, BSD-3-Clause), which regresses the proprio-history latent onto a CONCATENATION of
privileged targets with the force channels weighted ~5x the kinematic ones
(``adaptation_weights = [.2, .2, 1.0, 1.0]``).

Here the targets are the measured hand wrench (w 1.0), the achieved hand positions (w 0.2) and the
achieved root velocity (w 0.2). These are PRIVILEGED GROUND TRUTH, not teacher labels -- so unlike
behaviour cloning they are not capped by "a student cannot out-observe its teacher".

  THE HEAD HANGS OFF THE POOLED CONV FEATURES, **NOT** OFF ``z``. This is the load-bearing design
  decision. ``z`` is a 16-dim bottleneck whose regression target is the teacher's TERRAIN latent. If
  the auxiliary head read ``z``, minimizing the auxiliary loss would require pushing contact-load
  information INTO those 16 dims -- directly fighting the latent loss, and worse, handing the FROZEN
  trunk a latent off the distribution it was fit on. Reading the shared pre-head features instead
  gives the temporal-convolution stack every reason to extract load and velocity structure while
  leaving ``z`` free to match the teacher exactly. The head is dropped at export: zero deploy cost,
  exactly like the teacher's own decoder head.

  Why it matters on THIS task specifically: the student walks on slopes WHILE pushing, and those two
  states are proprioceptively confounded -- a hand load and an uphill slope both pitch the torso and
  shift the CoM. An encoder trained only against a terrain latent has no signal telling it which is
  which, so it can explain a push as a slope and vice versa. The auxiliary targets separate them.

(2) PER-ACTION-DIM ACTION LOSS WEIGHTING
----------------------------------------
The inherited action loss is an UNWEIGHTED ``mse_loss`` over all 29 action dims. During locomotion the
12 leg dims carry far more magnitude and variance than the arm dims, so an unweighted mean is
overwhelmingly a leg objective and the arm rides along on whatever gradient is left. On a pure mimic
teacher that is merely suboptimal; here it is the failure mode, because by the identity above the arm
dims are the force. Up-weighting arm + waist restores a real gradient where the newtons are.

This mirrors ``DUAL_BC_ARM_EMPHASIS`` / ``bc_action_weights`` in the force_dual recipe. Weights are
normalized to mean 1.0 so the effective action-loss scale -- and hence its balance against the latent
loss -- is unchanged; only the DISTRIBUTION across dims moves. Empty list -> the stock unweighted MSE.

Both additions train ONLY the adaptation module. The teacher stays frozen and the deploy contract is
untouched: the student's inputs remain the teacher's DEPLOY_KEYS plus its own proprio/action history.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional

import torch
import torch.nn.functional as F
from protomotions.agents.utils.training import get_activation_func, handle_model_grad_clipping
from tensordict import TensorDict
from torch import Tensor, nn

from tasks.common.adaptation_module import AdaptationModule, AdaptationModuleConfig
from tasks.common.distillation import DistillationAgent, DistillationAgentConfig
from tasks.common.two_head_distillation import TwoHeadDistillationModel, TwoHeadDistillationModelConfig


# =============================================================================
# Adaptation module + auxiliary state-estimator head
# =============================================================================
@dataclass
class ForceAwareAdaptationModuleConfig(AdaptationModuleConfig):
    """``AdaptationModule`` with a second head regressing privileged force/state targets."""

    _target_: str = "tasks.common.force_aware_distillation.ForceAwareAdaptationModule"
    aux_out_dim: int = field(
        default=0,
        metadata={"help": "Total width of the auxiliary target vector (sum of per-target dims). 0 disables."},
    )
    aux_head_hidden: List[int] = field(
        default_factory=lambda: [128],
        metadata={"help": "Hidden widths of the auxiliary head (reads the POOLED conv features, not z)."},
    )
    aux_out_key: str = field(default="aux_state_hat", metadata={"help": "TensorDict key for the prediction."})


class ForceAwareAdaptationModule(AdaptationModule):
    """Adaptation module that also predicts a privileged force/state vector from the same history.

    Shares the temporal-convolution stack with the latent head and branches AFTER the global average
    pool, so the auxiliary objective shapes the shared temporal features without touching ``z``. See
    the module docstring for why reading ``z`` instead would be actively harmful.
    """

    config: ForceAwareAdaptationModuleConfig

    def __init__(self, config: ForceAwareAdaptationModuleConfig):
        super().__init__(config)
        self.aux_out_key = config.aux_out_key
        self.aux_head: Optional[nn.Module] = None
        if config.aux_out_dim > 0:
            layers: List[nn.Module] = []
            for units in config.aux_head_hidden:
                layers.append(nn.LazyLinear(units))
                layers.append(get_activation_func(config.activation))
            layers.append(nn.LazyLinear(config.aux_out_dim))
            self.aux_head = nn.Sequential(*layers)
            self.out_keys = [*config.out_keys, config.aux_out_key]

    def forward(self, tensordict: TensorDict) -> TensorDict:
        # Duplicates the parent's conv path rather than calling it, because the parent discards the
        # pooled features and only the pooled features are a legal input for the auxiliary head.
        frames = []
        for key in self.config.in_keys:
            x = tensordict[key]
            frames.append(x.reshape(x.shape[0], self.history_len, -1))
        x = torch.cat(frames, dim=-1)  # [B, T, D]
        batch, steps, feat = x.shape

        if self.config.normalize_obs:
            x = self.norm(x.reshape(batch * steps, feat)).reshape(batch, steps, feat)

        x = x.transpose(1, 2)  # [B, D, T]
        x = self.conv(x)  # [B, C, T]
        pooled = x.mean(dim=-1)  # [B, C] -- shared by BOTH heads

        tensordict[self.out_key] = self.head(pooled)
        if self.aux_head is not None:
            tensordict[self.aux_out_key] = self.aux_head(pooled)
        return tensordict


# =============================================================================
# Model
# =============================================================================
@dataclass
class ForceAwareDistillationModelConfig(TwoHeadDistillationModelConfig):
    """Two-head-teacher distillation model whose adaptation module carries the auxiliary head."""

    _target_: str = "tasks.common.force_aware_distillation.ForceAwareDistillationModel"
    adaptation: ForceAwareAdaptationModuleConfig = field(default_factory=ForceAwareAdaptationModuleConfig)


class ForceAwareDistillationModel(TwoHeadDistillationModel):
    """Unchanged rollout behaviour; the auxiliary head only matters inside the optimization step.

    The base ``forward`` calls ``self.adaptation(tensordict)``, which now also writes the auxiliary
    prediction into the TensorDict. Nothing downstream of the rollout reads it (the action still comes
    from ``z`` through the frozen trunk), so the DAgger path is bit-for-bit the two-head recipe's.
    """

    config: ForceAwareDistillationModelConfig


# =============================================================================
# Agent
# =============================================================================
@dataclass
class ForceAwareDistillationAgentConfig(DistillationAgentConfig):
    """Distillation agent config + the auxiliary regression and per-DOF action weighting."""

    _target_: str = "tasks.common.force_aware_distillation.ForceAwareDistillationAgent"
    model: ForceAwareDistillationModelConfig = field(default_factory=ForceAwareDistillationModelConfig)
    aux_loss_coef: float = field(default=0.25, metadata={"help": "Weight on the auxiliary regression. 0 disables."})
    aux_target_keys: List[str] = field(
        default_factory=list, metadata={"help": "Buffered privileged obs keys, concatenated in this order."}
    )
    aux_target_dims: List[int] = field(
        default_factory=list, metadata={"help": "Per-target widths; must sum to model.adaptation.aux_out_dim."}
    )
    aux_target_weights: List[float] = field(
        default_factory=list, metadata={"help": "Per-target loss weights (UniFP: force ~5x kinematics)."}
    )
    action_loss_weights: List[float] = field(
        default_factory=list,
        metadata={"help": "Per-action-dim weights for the action loss; normalized to mean 1. Empty -> unweighted."},
    )


class ForceAwareDistillationAgent(DistillationAgent):
    """DAgger distillation + UniFP auxiliary state estimation + arm-weighted action matching."""

    config: ForceAwareDistillationAgentConfig

    _action_w: Optional[Tensor] = None  # normalized per-DOF action weights, built lazily (see below)

    def _action_weights(self, like: Tensor) -> Optional[Tensor]:
        """Per-DOF action weights on ``like``'s device, normalized to mean 1. Built on first use.

        Deliberately LAZY rather than built in ``create_optimizers``: the agent's device attribute is
        not guaranteed to exist that early, and deriving the device from the actual batch is correct
        under any fabric/DDP placement.
        """
        if self._action_w is not None:
            return self._action_w
        weights = self.config.action_loss_weights
        if not weights:
            return None
        w = torch.tensor(weights, dtype=like.dtype, device=like.device)
        assert torch.all(w >= 0) and w.sum() > 0, "action_loss_weights must be non-negative and not all zero"
        assert (
            w.numel() == like.shape[-1]
        ), f"action_loss_weights has {w.numel()} entries but the action is {like.shape[-1]}-wide"
        # Normalize to mean 1 so only the DISTRIBUTION across dims changes, never the overall
        # action-loss scale (and hence never its balance against the latent loss).
        self._action_w = w / w.mean()
        return self._action_w

    def create_optimizers(self, model: ForceAwareDistillationModel):
        # The auxiliary head lives INSIDE the adaptation module, so the inherited
        # ``model.adaptation.parameters()`` already covers it. This override only validates the
        # auxiliary wiring at setup time, where a mismatch is cheap to diagnose.
        super().create_optimizers(model)
        aux_dims, aux_keys = self.config.aux_target_dims, self.config.aux_target_keys
        if self.config.aux_loss_coef > 0 and aux_keys:
            assert (
                len(aux_dims) == len(aux_keys) == len(self.config.aux_target_weights)
            ), "aux_target_keys / aux_target_dims / aux_target_weights must be the same length"
            declared = int(self.config.model.adaptation.aux_out_dim)
            assert sum(aux_dims) == declared, (
                f"aux_target_dims sum to {sum(aux_dims)} but the head is {declared} wide -- these must match "
                "or the per-target slicing is silently misaligned."
            )

    def _aux_loss(self, td: TensorDict, batch_dict, log_dict: Dict) -> Optional[Tensor]:
        """Weighted per-target MSE between the auxiliary head and the privileged targets."""
        cfg = self.config
        if cfg.aux_loss_coef <= 0 or not cfg.aux_target_keys:
            return None
        pred = td.get(cfg.model.adaptation.aux_out_key, None)
        if pred is None:
            return None
        total = None
        offset = 0
        for key, dim, weight in zip(cfg.aux_target_keys, cfg.aux_target_dims, cfg.aux_target_weights, strict=True):
            target = batch_dict[key].detach()
            assert (
                target.shape[-1] == dim
            ), f"aux target {key!r} is {target.shape[-1]}-wide but aux_target_dims declares {dim}"
            term = F.mse_loss(pred[:, offset : offset + dim], target)
            log_dict[f"losses/aux_{key}"] = term.detach()
            total = term * weight if total is None else total + term * weight
            offset += dim
        return total

    def perform_optimization_step(self, batch_dict, batch_idx) -> Dict:
        batch = batch_dict["teacher_latent"].shape[0]
        adapt_in = {k: batch_dict[k] for k in self.model.adaptation.in_keys}
        td = TensorDict(adapt_in, batch_size=[batch])

        # Recompute the student latent (and the auxiliary prediction) WITH gradients.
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
            a_pred = self.model.trunk_action(proprio_norm, pred)
            with torch.no_grad():
                a_tgt = self.model.trunk_action(proprio_norm, target)
            sq = (a_pred - a_tgt).pow(2)
            weights = self._action_weights(a_pred)
            if weights is not None:
                # Per-DOF weighting: the arm/waist dims ARE the force (see the module docstring).
                action_loss = (sq * weights).mean()
                # Log the arm slice separately -- it is the quantity that predicts exerted force, and
                # the unweighted mean hides it behind the legs.
                arm = weights > 1.0
                if bool(arm.any()):
                    log_dict["losses/action_mse_armwaist"] = sq[:, arm].mean().detach()
                    log_dict["losses/action_mse_other"] = sq[:, ~arm].mean().detach()
            else:
                action_loss = sq.mean()
            loss = loss + self.config.action_loss_coef * action_loss
            log_dict["losses/action_mse"] = action_loss.detach()

        aux_loss = self._aux_loss(td, batch_dict, log_dict)
        if aux_loss is not None:
            loss = loss + self.config.aux_loss_coef * aux_loss
            log_dict["losses/aux_total"] = aux_loss.detach()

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


__all__ = [
    "ForceAwareAdaptationModule",
    "ForceAwareAdaptationModuleConfig",
    "ForceAwareDistillationAgent",
    "ForceAwareDistillationAgentConfig",
    "ForceAwareDistillationModel",
    "ForceAwareDistillationModelConfig",
]
