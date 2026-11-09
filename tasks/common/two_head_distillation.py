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
"""RMA Phase-2 distillation for a TWO-HEAD extrinsics teacher.

The plain :class:`tasks.common.distillation.DistillationModel` distills a teacher
whose actor is an ``ExtrinsicsEncoderMLP`` -- a single MLP that maps
``concat[norm(proprio), z]`` straight to the action (``teacher.mlp``). The terrain
BeyondMimic teacher (``experiments/terrain_mimic/mlp_bm_terrain_global_track_rma_2head.py``)
instead uses a :class:`tasks.common.two_head_extrinsics_track.TwoHeadExtrinsicsMLP`:
a SHARED TRUNK feeding a policy head (the action mean) and a decoder head (an aux
``x_priv`` reconstruction). Its action is ``policy_head(trunk(concat[norm(proprio), z]))``.

Only the teacher's action-from-latent computation differs, so this module is a thin
subclass that overrides the single ``trunk_action`` seam. Everything else -- the
frozen-teacher loading (``_actor.mu.*``), the DAgger rollout mixing, the supervised
latent regression, checkpointing -- is inherited from
:class:`tasks.common.distillation.DistillationAgent` / ``DistillationModel`` unchanged.

The teacher's decoder head is loaded from the checkpoint but never evaluated (it is
representation-shaping only, zero deploy cost). Because the distill forward never calls
it, the setup-time dummy forward that materializes lazy modules would leave it an
``UninitializedParameter`` -- and ``DistillationAgent.create_optimizers`` then raises
when it freezes ``teacher.parameters()``. So this model materializes the decoder head
once, inside ``forward``, keeping the frozen teacher free of lazy params (as with the
single-head teacher, whose whole ``mlp`` is materialized by the forward).

Reuse the stock ``DistillationAgent`` with this model by setting
``model=TwoHeadDistillationModelConfig(...)`` on a ``DistillationAgentConfig`` -- the
agent resolves the model class from ``model._target_``.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import torch
from tensordict import TensorDict
from torch import Tensor
from torch.nn.parameter import UninitializedParameter

from tasks.common.distillation import DistillationModel, DistillationModelConfig
from tasks.common.two_head_extrinsics_track import TwoHeadExtrinsicsMLPConfig


@dataclass
class TwoHeadDistillationModelConfig(DistillationModelConfig):
    """Distillation model config whose teacher is a ``TwoHeadExtrinsicsMLP``.

    ``teacher_actor`` MUST be byte-for-byte the Phase-1 two-head actor's mu-model
    config (encoder + shared trunk + policy head + decoder head + norms) so the
    ``_actor.mu.*`` weights load 1:1 into the frozen teacher submodule.
    """

    _target_: str = "tasks.common.two_head_distillation.TwoHeadDistillationModel"
    # Provided explicitly by the experiment; the default is a placeholder (a bare
    # TwoHeadExtrinsicsMLPConfig() would fail its post-init recon_out_dim assert).
    teacher_actor: TwoHeadExtrinsicsMLPConfig = field(default=None)


class TwoHeadDistillationModel(DistillationModel):
    """DistillationModel for a two-head extrinsics teacher (shared trunk + policy head).

    The teacher is instantiated as a ``TwoHeadExtrinsicsMLP`` by the base
    ``__init__`` (via ``get_class(teacher_actor._target_)``); the base
    ``load_teacher`` filters the same ``_actor.mu.*`` prefix, so encoder / norm /
    trunk / policy_head / decoder_head / recon_target_norm all load 1:1.
    """

    config: TwoHeadDistillationModelConfig

    def trunk_action(self, proprio_norm: Tensor, latent: Tensor) -> Tensor:
        # Two-head path: shared trunk -> policy head (the decoder head is unused).
        h = self.teacher.trunk(torch.cat([proprio_norm, latent], dim=-1))
        return self.teacher.policy_head(h)

    def forward(self, tensordict: TensorDict) -> TensorDict:
        tensordict = super().forward(tensordict)
        self._materialize_unused_decoder_head()
        return tensordict

    def _materialize_unused_decoder_head(self) -> None:
        """One-time: initialize the teacher's (unused) decoder head.

        The distill forward never calls the decoder head, so without this it stays a
        lazy ``UninitializedParameter`` through the setup-time dummy forward and
        ``DistillationAgent.create_optimizers``' ``requires_grad_(False)`` freeze
        raises on it. Runs a zero batch of the trunk-output width to trigger the lazy
        init on the same device as the rest of the (already-materialized) trunk. A
        no-op after the first pass; ``load_teacher`` later overwrites these weights
        from the Phase-1 checkpoint.
        """
        decoder = self.teacher.decoder_head
        if not any(isinstance(p, UninitializedParameter) for p in decoder.parameters()):
            return
        trunk_out_dim = self.config.teacher_actor.layers[-1].units
        device = next(self.teacher.trunk.parameters()).device
        decoder(torch.zeros(1, trunk_out_dim, device=device))


__all__ = ["TwoHeadDistillationModel", "TwoHeadDistillationModelConfig"]
