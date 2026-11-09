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
"""In-loop ProtoMotions mimic-policy teacher for DAgger distillation.

Replaces the fragile GEAR-SONIC ONNX bridge (:mod:`tasks.common.sonic_teacher`)
with a frozen, in-tree ProtoMotions motion-tracking policy as the distillation
teacher. The teacher is the actor of a trained BeyondMimic/L2C2 mimic PPO agent
(e.g. the ``g1_wbc`` checkpoint): a :class:`PPOActor` whose ``mu`` is an
``MLPWithConcat`` mapping the deployable actor observations to the mean action.

Because the teacher shares the student's robot, action space
(``make_bm_pd_action_config`` over the same 29 DoFs) and the *exact* actor
observation keys, its ``mean_action`` is already the BC target in the student's
env-action space -- no joint permutation, no ONNX, no BM-PD rad-target inversion.

Only the actor's ``mu`` submodule (``_actor.mu.*`` in the checkpoint: the running
obs normalizer + the MLP trunk) is loaded and frozen; the critic, logstd, and any
AMP discriminator are ignored. Lazy parameters are materialized on the first
:meth:`act` (which supplies a real on-device observation), then the checkpoint
weights are loaded and the module is frozen for the rest of training.

This mirrors the frozen-teacher load in :mod:`tasks.common.distillation` (same
``_actor.mu.`` prefix), and is deliberately stateless (a feed-forward MLP), so
unlike the SONIC teacher it keeps no per-env history and needs no reset hook.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import List, Optional

import torch
from protomotions.agents.common.config import MLPWithConcatConfig
from protomotions.utils.hydra_replacement import get_class
from tensordict import TensorDict
from torch import Tensor

log = logging.getLogger(__name__)

# Prefix under which the actor's mu-model is stored inside a checkpoint's
# ["model"] state dict: (PPO|AMP)Model._actor is a PPOActor whose .mu is the
# MLPWithConcat trunk (obs normalizer + MLP). Same convention as
# tasks.common.distillation._TEACHER_MU_PREFIX.
_TEACHER_MU_PREFIX = "_actor.mu."


class MimicTeacher:
    """Frozen in-loop ProtoMotions mimic actor producing env-space mean actions.

    Args:
        teacher_actor: Config for the teacher actor's mu-model, reconstructed
            byte-for-byte from the teacher's training config so the ``_actor.mu.*``
            weights load 1:1 (in_keys order, layer sizes, ``normalize_obs`` /
            ``norm_clamp_value``, ``num_out``). Any ``MLPWithConcatConfig`` subclass
            works -- including the RMA ``ExtrinsicsEncoderMLPConfig`` /
            ``TwoHeadExtrinsicsMLPConfig``, whose ``extrinsics_keys`` are sliced out
            of the rollout obs alongside ``in_keys``.
        mu_key: The mu-model's mean-action output key. It need not be the only
            out_key -- a two-head actor also emits a reconstruction, which is ignored.
        checkpoint_path: Path to the teacher checkpoint (``last.ckpt``); its
            ``["model"]`` state dict must contain ``_actor.mu.*`` keys.
        device: Torch device for the teacher module and returned tensors.
    """

    def __init__(
        self,
        teacher_actor: MLPWithConcatConfig,
        mu_key: str,
        checkpoint_path: Optional[str],
        device: torch.device,
    ):
        assert teacher_actor.in_keys, "MimicTeacher requires teacher_actor.in_keys"
        # ``mu_key`` must be PRESENT, not necessarily alone: an RMA two-head actor
        # (``TwoHeadExtrinsicsMLP``) declares ``out_keys = [policy_out, recon_out]`` and its own
        # post-init asserts exactly two. Only the policy output is read here; the decoder head is
        # loaded, evaluated and discarded (its forward runs unconditionally, which is what keeps
        # the frozen module free of un-materialized lazy parameters).
        assert (
            mu_key in teacher_actor.out_keys
        ), f"teacher mu_key {mu_key!r} is not among the mu-model's out_keys {teacher_actor.out_keys}"

        MuClass = get_class(teacher_actor._target_)
        self.mu = MuClass(config=teacher_actor).to(device)
        self.in_keys: List[str] = list(teacher_actor.in_keys)
        # An extrinsics-encoder teacher reads a SECOND, privileged key set straight off the
        # tensordict (``extrinsics_keys`` -> encoder -> z_t), which is deliberately NOT part of
        # ``in_keys`` because those two sets are treated differently: ``in_keys`` are run through
        # the running obs-normalizer, extrinsics bypass it. The teacher forward indexes both, so
        # both must be sliced out of the rollout obs -- privileged inputs are available in sim,
        # which is the whole reason a privileged teacher can label a blind student's states.
        # Empty for a plain ``MLPWithConcat`` teacher, leaving that path byte-identical.
        extrinsics = list(getattr(teacher_actor, "extrinsics_keys", None) or [])
        self.obs_keys: List[str] = self.in_keys + [k for k in extrinsics if k not in self.in_keys]
        self.mu_key = mu_key
        self.device = device
        self._checkpoint_path = checkpoint_path
        self._loaded = False

    def _resolve_checkpoint(self) -> Path:
        if not self._checkpoint_path:
            raise FileNotFoundError(
                "MimicTeacher requires a teacher checkpoint. Set TEACHER_CHECKPOINT "
                "(or pass teacher_checkpoint) to a trained mimic actor 'last.ckpt'."
            )
        path = Path(self._checkpoint_path)
        if not path.is_file():
            raise FileNotFoundError(f"Teacher checkpoint not found: {path}")
        return path

    @torch.no_grad()
    def _materialize_and_load(self, sample_td: TensorDict) -> None:
        """Materialize the mu-model's lazy params on real obs, then load + freeze.

        Runs in eval so the normalizer does NOT record moments (its running stats
        come entirely from the loaded checkpoint). The lazy ``RunningMeanStd`` and
        ``LazyLinear`` allocate on the sample's device, so the whole teacher lands
        on ``self.device``.
        """
        self.mu.eval()
        self.mu(sample_td.clone())  # materialize lazy layers / normalizer buffers

        path = self._resolve_checkpoint()
        log.info("Loading mimic teacher actor from %s", path.resolve())
        state = torch.load(path.resolve(), map_location=self.device, weights_only=False)
        model_sd = state["model"]
        filtered = {k[len(_TEACHER_MU_PREFIX) :]: v for k, v in model_sd.items() if k.startswith(_TEACHER_MU_PREFIX)}
        assert filtered, (
            f"No '{_TEACHER_MU_PREFIX}' keys in {path}; is this a mimic PPO/AMP actor "
            "checkpoint (PPOActor with an MLPWithConcat mu-model)?"
        )
        # strict=True: the reconstructed mu-model must match the checkpoint exactly
        # (obs dim, layer sizes) or the distillation target would be silently wrong.
        self.mu.load_state_dict(filtered, strict=True)
        for p in self.mu.parameters():
            p.requires_grad_(False)
        self.mu.eval()
        self._loaded = True
        log.info("Mimic teacher loaded and frozen (%d tensors).", len(filtered))

    @torch.no_grad()
    def act(self, obs_td: TensorDict) -> Tensor:
        """Return the teacher's deterministic mean action (env-action space).

        Args:
            obs_td: Rollout observation TensorDict; must expose the teacher's
                ``in_keys`` (the deployable actor observations).

        Returns:
            ``(num_envs, num_out)`` mean action in the student's env-action space
            (BeyondMimic-PD residual), directly usable as the BC target.
        """
        missing = [k for k in self.obs_keys if k not in obs_td.keys()]
        assert not missing, f"MimicTeacher needs actor obs {missing} from the env. Available: {sorted(obs_td.keys())}"
        td = TensorDict({k: obs_td[k] for k in self.obs_keys}, batch_size=obs_td.batch_size)
        if not self._loaded:
            self._materialize_and_load(td)
        out = self.mu(td)
        return out[self.mu_key]
