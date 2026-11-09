# SPDX-License-Identifier: Apache-2.0
"""Concurrent state estimator (position-force) for a force-exertion PPO teacher.

Ports UniFP's ``ppo_cse_pf`` architecture (Unified Force and Position Control, CoRL 2025;
``extras/UniFP/legged_gym/b2_gym_learn/ppo_cse_pf``) onto the BeyondMimic force-exertion teacher.
UniFP is NOT RMA: there is no privileged env-factor encoder and no two-phase distillation. It is a
SINGLE-phase concurrent state estimator --

    encoder  E(proprio history) -> z          a common latent
    decoder  pi(cat(current obs, z)) -> a      the actor (policy) head
    estimator H(z) -> F_hat                    a supervised head regressing MEASURED hand force

-- all trained together in one RL run. The estimator's regression target is the force the hand is
actually producing, MEASURED AT THE HAND bodies (``HandForce.force_meas``, the analytic Kelvin-Voigt
spring reaction == the MCC force the deploy runner reconstructs), in the torso-yaw frame the rest of
the force channels use. So the latent is pushed to explicitly encode the produced force -- the
quantity a blind (no force sensor) deploy policy must infer -- instead of only implicitly carrying it.

The estimator shares the latent with the actor, so the supervised force loss shapes the SAME features
the policy acts on (UniFP's ``[.2, .2, 1.0, 1.0]`` force-dominant weighting is the reason it weights
force above the kinematic targets; here the single force target simply gets its own weight).

Two pieces:
  * :class:`ForceCSEActor` -- an ``ExtrinsicsEncoderMLP`` whose "extrinsics" encoder is fed the
    proprioceptive HISTORY (not privileged factors), and which additionally EXPOSES the latent and a
    force prediction in the tensordict so the agent can supervise them. The encoder lives inside the
    actor module, so it is optimized by the actor optimizer and DDP-wrapped with it -- no agent-model
    surgery, exactly as the RMA ExtrinsicsEncoder does.
  * :class:`ForceCSEPPO` -- PPO with one extra actor-side term added through the existing
    ``calculate_extra_actor_loss`` hook (the same hook L2C2 uses): ``w * MSE(F_hat, F_meas)``. The
    prediction is written by the actor forward that PPO already runs before this hook, and the target
    is a privileged observation the experience buffer already carries, so nothing else changes.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Dict, List, Tuple

import torch
from protomotions.agents.common.config import ExtrinsicsEncoderMLPConfig
from protomotions.agents.common.mlp import ExtrinsicsEncoderMLP
from protomotions.agents.ppo.agent import PPO
from protomotions.agents.utils.training import get_activation_func
from tensordict import TensorDict
from torch import Tensor, nn

log = logging.getLogger(__name__)


@dataclass
class ForceCSEActorConfig(ExtrinsicsEncoderMLPConfig):
    """Actor trunk = history encoder (``extrinsics_keys`` = proprio history) + decoder, plus a force
    estimator head on the shared latent. ``in_keys`` are the CURRENT proprio/goal (decoder input);
    ``extrinsics_keys`` are the HISTORY keys (encoder input); ``extrinsics_latent_dim`` is the common
    latent width."""

    _target_: str = "tasks.common.force_cse.ForceCSEActor"

    # Force estimator head H(z) -> F_hat. Two hands x 3 axes by default. 0 disables it.
    estimator_units: List[int] = field(default_factory=lambda: [256, 128])
    estimator_out_dim: int = 6

    # Keys the estimator writes / the agent reads. force_target_key is a PRIVILEGED observation
    # (measured hand force, current frame) the experience buffer already carries; never an actor input.
    latent_out_key: str = "cse_latent"
    force_pred_key: str = "cse_force_pred"
    force_target_key: str = "hand_force_meas_now"

    # Weight on the estimator regression, added to the actor loss (0 disables the term but still
    # builds the head -- keep > 0 so DDP does not see an unused parameter).
    force_estimator_weight: float = 1.0
    estimator_activation: str = "relu"

    # Diagnostics only (do not change the training loss): the scale the target obs uses -- so the
    # estimator error can be reported in Newtons -- and the |F_meas| (N) above which a hand-step
    # counts as "force-active". The plain force-estimator loss averages the (mostly zero) no-force
    # steps with the on-contact ones, so it floors early and reads flat; the ACTIVE-only error and its
    # Newton RMS are what say whether the estimator actually tracks force during contact.
    force_obs_scale: float = 0.02
    force_active_thresh_n: float = 1.0


class ForceCSEActor(ExtrinsicsEncoderMLP):
    """ExtrinsicsEncoderMLP that exposes the latent and predicts the measured hand force from it.

    Identical encoder+decoder to the base (history -> z, decode ``cat(norm(current obs), z)`` -> action
    trunk), with two additions written into the tensordict for the agent: the latent ``z`` and the
    estimator output ``F_hat = H(z)``.
    """

    config: ForceCSEActorConfig

    def __init__(self, config: ForceCSEActorConfig):
        super().__init__(config)
        self.estimator: nn.Module | None = None
        if config.estimator_out_dim > 0:
            layers: List[nn.Module] = []
            in_dim = config.extrinsics_latent_dim
            for units in config.estimator_units:
                layers.append(nn.Linear(in_dim, units))
                layers.append(get_activation_func(config.estimator_activation))
                in_dim = units
            layers.append(nn.Linear(in_dim, config.estimator_out_dim))
            self.estimator = nn.Sequential(*layers)

    def forward(self, tensordict: TensorDict) -> TensorDict:
        # Encode the proprio HISTORY -> common latent z (not obs-normalized, matching the base encoder).
        hist = torch.cat([tensordict[key] for key in self.config.extrinsics_keys], dim=-1)
        z = self.encoder(hist)

        # Decode: normalized CURRENT proprio/goal concatenated with the latent -> action trunk output.
        proprio = torch.cat([tensordict[key] for key in self.config.in_keys], dim=-1)
        proprio = self.norm(proprio)
        outs = self.mlp(torch.cat([proprio, z], dim=-1))
        if self.output_activation is not None:
            outs = self.output_activation(outs)

        tensordict[self.config.out_keys[0]] = outs
        tensordict[self.config.latent_out_key] = z
        if self.estimator is not None:
            tensordict[self.config.force_pred_key] = self.estimator(z)
        if self.config.normalize_obs:
            tensordict[f"norm_{self.config.in_keys[0]}"] = proprio
        return tensordict


class ForceCSEPPO(PPO):
    """PPO + the concurrent force-estimator regression, added through ``calculate_extra_actor_loss``.

    The base hook already runs the actor forward on the batch (so ``force_pred_key`` is present) and
    returns the L2C2 term; we add ``w * MSE(F_hat, F_meas)`` on top. The estimator settings live on the
    actor's mu-model config, so no custom agent config dataclass is needed -- only the agent
    ``_target_`` is swapped to this class.
    """

    def calculate_extra_actor_loss(self, batch_dict) -> Tuple[Tensor, Dict]:
        extra_loss, log_dict = super().calculate_extra_actor_loss(batch_dict)

        mu_cfg = self.config.model.actor.mu_model
        weight = float(getattr(mu_cfg, "force_estimator_weight", 0.0))
        pred_key = getattr(mu_cfg, "force_pred_key", None)
        target_key = getattr(mu_cfg, "force_target_key", None)
        if weight <= 0.0 or pred_key is None or target_key is None:
            return extra_loss, log_dict

        assert pred_key in batch_dict.keys(), (
            f"force estimator prediction {pred_key!r} is absent -- the actor forward should have "
            f"written it. Is the actor a ForceCSEActor with estimator_out_dim > 0?"
        )
        assert target_key in batch_dict.keys(), (
            f"force_estimator_weight={weight} but the privileged target {target_key!r} is absent from "
            f"the batch, so the term would silently be zero. Register it in the env "
            f"(compute_hand_force_obs over HandForce.force_meas). Available: {sorted(batch_dict.keys())}"
        )
        est_loss = torch.mean((batch_dict[pred_key] - batch_dict[target_key]) ** 2)
        extra_loss = extra_loss + weight * est_loss
        log_dict["losses/force_estimator"] = est_loss.detach()

        # --- Diagnostics (no grad): the plain loss above floors early because it averages the
        #     mostly-zero no-force steps with the on-contact ones. Report the error CONDITIONED on
        #     force actually being applied, and its RMS in Newtons, so the estimator's real accuracy
        #     is legible. Per-hand: reshape [B, H*3] -> [B, H, 3], a hand-step is active when the
        #     TARGET force magnitude exceeds force_active_thresh_n.
        with torch.no_grad():
            scale = float(getattr(mu_cfg, "force_obs_scale", 0.02))
            thresh_n = float(getattr(mu_cfg, "force_active_thresh_n", 1.0))
            b = batch_dict[pred_key].shape[0]
            err = (batch_dict[pred_key] - batch_dict[target_key]).view(b, -1, 3)  # [B,H,3] scaled units
            tgt = batch_dict[target_key].view(b, -1, 3)
            sq_per_hand = err.pow(2).sum(dim=-1)  # [B,H] squared 3-axis error vector, scaled^2
            mag_n = tgt.norm(dim=-1) / max(scale, 1e-9)  # [B,H] target |F_meas| in N
            active = mag_n > thresh_n  # [B,H]
            n_active = active.sum()
            log_dict["info/force_active_frac"] = (n_active / max(active.numel(), 1)).detach()
            if n_active > 0:
                active_mse = (sq_per_hand * active).sum() / n_active  # scaled^2
                log_dict["losses/force_estimator_active"] = active_mse.detach()
                # RMS of the per-hand 3-axis error vector, in Newtons, over force-active hand-steps.
                log_dict["info/force_estimator_rms_active_N"] = (torch.sqrt(active_mse) / max(scale, 1e-9)).detach()
        return extra_loss, log_dict
