# SPDX-License-Identifier: Apache-2.0
"""Mode-selected ensemble of frozen mimic teachers for multi-task DAgger distillation.

Wraps N :class:`tasks.common.mimic_teacher.MimicTeacher` instances and returns, per env, the label
from the teacher that owns that env this step. Every teacher is queried on the SAME observation
tensordict; only the selection differs.

WHY THIS WORKS FOR THE DUAL-FORCE STUDENT. The force-exertion teacher
(``experiments/force_cntrl/mlp_bm_force_xprivgoal_direct_stockgains.py``) and the force-compensation
teacher (``experiments/force_comp/mlp_bm_forcecomp_richobs_stockgains.py``) have BYTE-FOR-BYTE
identical actor ``in_keys``, the same 6x1024 trunk and the same 29-DoF BeyondMimic PD action space --
they are both built on the same stock-gain rich-obs mimic recipe. The only difference is what the
goal key MEANS: ``x_priv`` on exertion envs, ``x_ref`` on compensation envs. Because the env's
force branches are per-env gated, that single goal tensor already carries the right content for
whichever teacher owns the env, so no key renaming and no second observation are needed.

Cost is two frozen forward passes per rollout step -- negligible against the simulator.

The teachers do NOT have to share ``in_keys``; each carries its own. Sharing them is simply what
happens to be true for this pair.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import List, Optional

import torch
from protomotions.agents.common.config import MLPWithConcatConfig
from tensordict import TensorDict
from torch import Tensor

from tasks.common.mimic_teacher import MimicTeacher

log = logging.getLogger(__name__)


@dataclass
class TeacherSpec:
    """One frozen teacher: its checkpoint, its reconstructed actor mu-model, and its mode id.

    ``mode`` is the integer this teacher's envs carry in the mode tensor (see
    ``tasks.force_dual.control``: 0 = exertion, 1 = compensation). ``name`` is used only for logs
    and for the per-mode loss keys, so the training curves say ``bc/exert`` rather than ``bc/0``.
    """

    mode: int = 0
    name: str = "teacher"
    checkpoint: Optional[str] = None
    # Optional for the same reason as FlowBaseLatentDecoderAgentConfig.teacher_actor: a
    # default_factory would call MLPWithConcatConfig(), which asserts on a missing num_out and would
    # crash at CONFIG-BUILD time -- before any GPU work -- for anyone who forgets it. Required in
    # practice; MultiTeacher asserts on it with a message that says what to do.
    actor: Optional[MLPWithConcatConfig] = None
    mu_key: str = "actor_trunk_out"


class MultiTeacher:
    """Per-env selection over several frozen teachers.

    Args:
        specs: One :class:`TeacherSpec` per teacher. Modes must be unique.
        device: Torch device for the modules and returned tensors.
        strict: When True a missing checkpoint raises. Training must be strict -- a silently
            missing teacher would train the student against a partially-labelled buffer. Inference
            passes False, since cluster-trained checkpoints bake unreachable teacher paths into
            their configs and never query a teacher anyway.
    """

    def __init__(self, specs: List[TeacherSpec], device: torch.device, strict: bool = True):
        assert specs, "MultiTeacher requires at least one TeacherSpec"
        modes = [int(s.mode) for s in specs]
        assert len(set(modes)) == len(modes), f"TeacherSpec modes must be unique; got {modes}"

        self.device = device
        self.specs = list(specs)
        self.modes = modes
        self.names = [s.name for s in specs]
        self.teachers: List[Optional[MimicTeacher]] = []
        for spec in specs:
            assert spec.actor is not None, (
                f"TeacherSpec {spec.name!r} (mode {spec.mode}) has no `actor`. It must be the "
                "teacher's actor mu-model config, reconstructed byte-for-byte from its training "
                "recipe, or the checkpoint's '_actor.mu.*' weights will not load."
            )
            if not spec.checkpoint:
                if strict:
                    raise FileNotFoundError(
                        f"Teacher {spec.name!r} (mode {spec.mode}) has no checkpoint. DAgger training "
                        "requires every teacher; set the corresponding *_TEACHER_CHECKPOINT env var."
                    )
                log.warning("Teacher %r has no checkpoint; skipping load (inference/deploy only).", spec.name)
                self.teachers.append(None)
                continue
            self.teachers.append(
                MimicTeacher(
                    teacher_actor=spec.actor,
                    mu_key=spec.mu_key,
                    checkpoint_path=spec.checkpoint,
                    device=device,
                )
            )

    @property
    def loaded(self) -> bool:
        """True when every teacher is present -- the precondition for training."""
        return all(t is not None for t in self.teachers)

    @torch.no_grad()
    def act(self, obs_td: TensorDict, mode: Tensor) -> Tensor:
        """Return the per-env teacher label.

        Args:
            obs_td: Rollout observations; must expose every teacher's ``in_keys``.
            mode: [N] integer mode per env, matching ``TeacherSpec.mode``.

        Returns:
            [N, num_out] mean action in the student's env-action space.
        """
        assert self.loaded, "MultiTeacher.act called with a missing teacher; see the constructor warning."
        mode = mode.reshape(-1)
        out: Optional[Tensor] = None
        for spec_mode, teacher in zip(self.modes, self.teachers, strict=True):
            action = teacher.act(obs_td)
            if out is None:
                out = torch.zeros_like(action)
            sel = (mode == spec_mode).unsqueeze(-1).to(action.dtype)
            out = out + sel * action
        assert out is not None
        return out

    @torch.no_grad()
    def act_all(self, obs_td: TensorDict) -> List[Tensor]:
        """Every teacher's label, unselected -- for the zero-force teacher-agreement diagnostic.

        Running both teachers on identical observations with all forces off measures whether they
        agree on the manifold they share. If they do not, the mode flag is being asked to absorb a
        STYLE difference as well as a task difference, and one teacher should be fine-tuned from the
        other before any distillation time is spent.
        """
        assert self.loaded, "MultiTeacher.act_all called with a missing teacher."
        return [t.act(obs_td) for t in self.teachers]
