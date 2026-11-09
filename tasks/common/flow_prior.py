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
"""Conditional generative prior over a small latent ``z`` for PULSE-style distillation.

This is the proprioceptive prior :math:`p_\\theta(z \\mid s)` that replaces PULSE's
unimodal-Gaussian VAE prior. Two variants share one velocity/noise network:

* **flow matching** (primary): rectified/OT path, velocity-MSE loss, few-step Euler
  ODE sampler. Fewest integration steps, no noise schedule -> real-time friendly.
* **diffusion** (fallback, behind ``mode="diffusion"``): DDPM eps-prediction with a
  cosine schedule and a DDIM sampler.

Design notes
------------
* The network is deliberately small (a few-layer MLP): the latent is low-dim
  (``latent_dim`` ~ 32-64) and the conditioning is deployable proprioception only.
* External noise is an **input** to ``sample`` (never sampled inside), so the
  sampler unrolls into a single feed-forward graph at export time (ONNX-friendly,
  no ``RandomNormalLike``) and can be seeded / warm-started on the robot.
* ``training_loss`` detaches nothing itself -- the caller passes an already
  detached (or EMA) ``z1_target`` so gradients never flow back into the encoder
  through the prior (see :mod:`tasks.common.flow_distill`).

This module is intentionally free of ProtoMotions env coupling so it can be unit
tested and reused by the ONNX exporter.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import List, Optional

import torch
from protomotions.agents.utils.normalization import RunningMeanStd
from protomotions.agents.utils.training import get_activation_func
from torch import Tensor, nn


@dataclass
class FlowPriorConfig:
    """Configuration for :class:`FlowPrior`.

    Attributes:
        latent_dim: Dimensionality ``d`` of the latent ``z`` the prior models.
        mode: ``"flow"`` (rectified flow, primary) or ``"diffusion"`` (DDIM fallback).
        hidden_units: Width of each hidden layer of the velocity/noise MLP.
        num_layers: Number of hidden layers.
        activation: Activation name resolved by ProtoMotions' ``get_activation_func``.
        time_embed_dim: Sinusoidal embedding size for the flow time / diffusion step.
        num_sample_steps: Default Euler (flow) or DDIM (diffusion) steps at sampling.
        normalize_cond: Apply running mean/std normalization to the conditioning.
        norm_clamp_value: Clamp for the conditioning normalizer.
        diffusion_train_steps: ``T`` for the diffusion fallback schedule.
    """

    latent_dim: int = 32
    mode: str = "flow"
    hidden_units: int = 256
    num_layers: int = 3
    # relu (elementwise) rather than silu: matches the encoder/decoder trunks and
    # avoids a fused-kernel path that fails on some GPUs (e.g. Blackwell/sm_120).
    activation: str = "relu"
    time_embed_dim: int = 32
    num_sample_steps: int = 4
    # Flow-matching timestep sampling. Uniform (alpha=beta=1, default -> torch.rand,
    # unchanged) or a Beta(alpha,beta): set e.g. alpha=beta=2 to emphasize the middle
    # of the probability path, or alpha<1<beta to weight the data end, focusing
    # learning where the field is hardest and improving convergence / few-step
    # sampling (OmniXtreme, arXiv:2602.23843, Eq. 1).
    time_beta_alpha: float = 1.0
    time_beta_beta: float = 1.0
    normalize_cond: bool = True
    norm_clamp_value: float = 5.0
    diffusion_train_steps: int = 100
    # in/out keys are informational -- FlowPrior is driven directly by FlowDistillModel,
    # but the exporter reads these to build the ONNX input/output contract.
    cond_key: str = "flow_prior_cond"
    noise_key: str = "initial_noise"
    out_key: str = "vae_latent"
    module_operations: List = field(default_factory=list)


def _sinusoidal_time_embedding(t: Tensor, dim: int) -> Tensor:
    """Standard transformer-style sinusoidal embedding of a scalar time in [0, 1].

    Args:
        t: ``(batch,)`` or ``(batch, 1)`` tensor of times.
        dim: Output embedding dimension (rounded down to even internally).

    Returns:
        ``(batch, dim)`` embedding.
    """
    t = t.reshape(-1).float()
    half = dim // 2
    # frequencies 1e0 .. 1e4, geometric
    freqs = torch.exp(-math.log(10000.0) * torch.arange(half, device=t.device, dtype=t.dtype) / max(half - 1, 1))
    args = t[:, None] * freqs[None, :]
    emb = torch.cat([torch.sin(args), torch.cos(args)], dim=-1)
    if dim % 2 == 1:  # zero-pad odd dims
        emb = torch.cat([emb, torch.zeros_like(emb[:, :1])], dim=-1)
    return emb


class FlowPrior(nn.Module):
    """Conditional flow-matching (or diffusion) prior over the latent ``z``.

    The core network ``field(z_tau, tau, cond)`` predicts either the rectified-flow
    velocity (flow mode) or the noise ``eps`` (diffusion mode). Conditioning is a
    single concatenated proprioception vector; its width is inferred lazily.
    """

    def __init__(self, config: FlowPriorConfig):
        super().__init__()
        self.config = config
        self.latent_dim = config.latent_dim
        self.mode = config.mode
        assert self.mode in ("flow", "diffusion"), f"unknown FlowPrior mode {self.mode!r}"

        # Conditioning normalizer (lazy shape, mirrors NormObsBase behaviour).
        self.cond_norm: Optional[RunningMeanStd] = None
        if config.normalize_cond:
            self.cond_norm = RunningMeanStd(fabric=None, shape=None, device="cpu", clamp_value=config.norm_clamp_value)

        # Velocity / noise MLP. LazyLinear infers (latent + time_embed + cond) width
        # on the first forward, so cond_dim never needs to be threaded through config.
        layers: List[nn.Module] = []
        for _ in range(config.num_layers):
            layers.append(nn.LazyLinear(config.hidden_units))
            layers.append(get_activation_func(config.activation))
        layers.append(nn.LazyLinear(config.latent_dim))
        self.net = nn.Sequential(*layers)

        if self.mode == "diffusion":
            self._build_diffusion_schedule(config.diffusion_train_steps)

    # ------------------------------------------------------------------
    # Conditioning
    # ------------------------------------------------------------------
    def _norm_cond(self, cond: Tensor) -> Tensor:
        if self.cond_norm is None:
            return cond
        normed = self.cond_norm.normalize(cond)
        if self.training:
            self.cond_norm.record_moments(cond)
        return normed

    def materialize(self, cond: Tensor) -> None:
        """Initialize the lazy net params + conditioning-normalizer buffers.

        Feeds a single zero tensor of the exact width ``field`` produces
        (``latent + time_embed + cond``) so the net's ``LazyLinear`` layers acquire
        concrete shapes before DDP wrapping, and lazily creates the ``cond_norm``
        running-stats buffers (mean/var/count).

        The ``cond_norm`` buffers matter for checkpoint round-trips: during training
        they are created on the first ``training_loss`` (via ``_norm_cond``) and saved
        into the checkpoint, but the base agent's setup dummy pass only runs the
        encoder path -- so without materializing them here a fresh inference/resume
        model lacks them and a strict ``load_state_dict`` fails with "Unexpected
        key(s) flow_prior.cond_norm.*". ``normalize`` lazily allocates the buffers and
        (unlike ``record_moments``) does NOT update the running stats.
        """
        width = self.latent_dim + self.config.time_embed_dim + cond.shape[-1]
        self.net(torch.zeros(cond.shape[0], width, device=cond.device, dtype=cond.dtype))
        if self.cond_norm is not None:
            self.cond_norm.normalize(cond)

    def field(self, z_tau: Tensor, tau: Tensor, cond: Tensor) -> Tensor:
        """Network output: velocity (flow) or predicted noise (diffusion).

        Args:
            z_tau: ``(batch, latent_dim)`` interpolated / noised latent.
            tau: ``(batch,)`` or ``(batch, 1)`` time in [0, 1] (flow) or normalized
                step index (diffusion).
            cond: ``(batch, cond_dim)`` proprioception conditioning (already
                normalized by the caller via ``_norm_cond`` where appropriate).

        Returns:
            ``(batch, latent_dim)`` field prediction.
        """
        temb = _sinusoidal_time_embedding(tau, self.config.time_embed_dim)
        return self.net(torch.cat([z_tau, temb, cond], dim=-1))

    # ------------------------------------------------------------------
    # Flow matching
    # ------------------------------------------------------------------
    def _sample_time(self, batch: int, device, dtype) -> Tensor:
        """Sample flow-matching timesteps in [0, 1]: uniform, or Beta(alpha, beta)."""
        a, b = self.config.time_beta_alpha, self.config.time_beta_beta
        if a == 1.0 and b == 1.0:
            return torch.rand(batch, device=device, dtype=dtype)
        dist = torch.distributions.Beta(
            torch.tensor(a, device=device, dtype=dtype),
            torch.tensor(b, device=device, dtype=dtype),
        )
        return dist.sample((batch,))

    def _flow_loss(self, z1_target: Tensor, cond: Tensor) -> Tensor:
        cond = self._norm_cond(cond)
        z0 = torch.randn_like(z1_target)
        tau = self._sample_time(z1_target.shape[0], z1_target.device, z1_target.dtype)
        z_tau = (1.0 - tau)[:, None] * z0 + tau[:, None] * z1_target
        target_v = z1_target - z0
        pred_v = self.field(z_tau, tau, cond)
        return torch.mean((pred_v - target_v) ** 2)

    @torch.no_grad()
    def _flow_sample(self, cond: Tensor, noise: Tensor, n_steps: int, z_init: Optional[Tensor]) -> Tensor:
        cond = self._norm_cond(cond)
        z = noise if z_init is None else z_init
        dt = 1.0 / n_steps
        for k in range(n_steps):
            tau = torch.full((z.shape[0],), k * dt, device=z.device, dtype=z.dtype)
            z = z + dt * self.field(z, tau, cond)
        return z

    # ------------------------------------------------------------------
    # Diffusion fallback (DDPM train / DDIM sample, cosine schedule)
    # ------------------------------------------------------------------
    def _build_diffusion_schedule(self, num_steps: int) -> None:
        # Nichol & Dhariwal cosine schedule.
        steps = torch.arange(num_steps + 1, dtype=torch.float64) / num_steps
        alpha_bar = torch.cos((steps + 0.008) / 1.008 * math.pi / 2) ** 2
        alpha_bar = alpha_bar / alpha_bar[0]
        betas = (1.0 - alpha_bar[1:] / alpha_bar[:-1]).clamp(1e-8, 0.999)
        alphas = 1.0 - betas
        alphas_cumprod = torch.cumprod(alphas, dim=0).float()
        self.register_buffer("alphas_cumprod", alphas_cumprod, persistent=False)
        self.diffusion_train_steps = num_steps

    def _diffusion_loss(self, z1_target: Tensor, cond: Tensor) -> Tensor:
        cond = self._norm_cond(cond)
        b = z1_target.shape[0]
        t = torch.randint(0, self.diffusion_train_steps, (b,), device=z1_target.device)
        abar = self.alphas_cumprod.to(z1_target.device)[t][:, None]
        eps = torch.randn_like(z1_target)
        z_t = torch.sqrt(abar) * z1_target + torch.sqrt(1.0 - abar) * eps
        # normalized step index as the time input
        tau = t.float() / self.diffusion_train_steps
        pred_eps = self.field(z_t, tau, cond)
        return torch.mean((pred_eps - eps) ** 2)

    @torch.no_grad()
    def _diffusion_sample(self, cond: Tensor, noise: Tensor, n_steps: int, z_init: Optional[Tensor]) -> Tensor:
        cond = self._norm_cond(cond)
        z = noise if z_init is None else z_init
        abar_all = self.alphas_cumprod.to(z.device)
        # DDIM sub-sequence of `n_steps` indices over the full train schedule.
        idx = torch.linspace(self.diffusion_train_steps - 1, 0, n_steps, device=z.device).round().long()
        for i in range(n_steps):
            t = idx[i]
            abar = abar_all[t]
            tau = torch.full((z.shape[0],), float(t) / self.diffusion_train_steps, device=z.device)
            eps = self.field(z, tau, cond)
            z0_pred = (z - torch.sqrt(1.0 - abar) * eps) / torch.sqrt(abar)
            if i == n_steps - 1:
                z = z0_pred
            else:
                abar_next = abar_all[idx[i + 1]]
                z = torch.sqrt(abar_next) * z0_pred + torch.sqrt(1.0 - abar_next) * eps
        return z

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------
    def training_loss(self, z1_target: Tensor, cond: Tensor) -> Tensor:
        """Match the (detached) encoder latent ``z1_target`` conditioned on ``cond``.

        ``z1_target`` must already be detached / EMA by the caller so no gradient
        reaches the encoder through the prior.
        """
        if self.mode == "flow":
            return self._flow_loss(z1_target, cond)
        return self._diffusion_loss(z1_target, cond)

    def sample(
        self,
        cond: Tensor,
        noise: Tensor,
        n_steps: Optional[int] = None,
        z_init: Optional[Tensor] = None,
    ) -> Tensor:
        """Draw ``z ~ p_theta(z | cond)`` with externally supplied base ``noise``.

        Args:
            cond: ``(batch, cond_dim)`` conditioning.
            noise: ``(batch, latent_dim)`` base noise (the ODE/SDE start).
            n_steps: Integration steps (defaults to ``config.num_sample_steps``).
            z_init: Optional warm-start latent (previous control step's ``z``); when
                given it replaces ``noise`` as the ODE start for temporal coherence.

        Returns:
            ``(batch, latent_dim)`` sampled latent.
        """
        n_steps = int(n_steps or self.config.num_sample_steps)
        if self.mode == "flow":
            return self._flow_sample(cond, noise, n_steps, z_init)
        return self._diffusion_sample(cond, noise, n_steps, z_init)
