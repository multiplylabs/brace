# SPDX-License-Identifier: Apache-2.0
"""Teacher-vs-student validation for RMA Phase-2 distillation.

Runs the standard steering evaluation TWICE each eval cadence -- once driving the
env from the PRIVILEGED teacher latent (the oracle, ``z_t = encoder(terrain)``) and
once from the DEPLOYABLE student latent (``adaptation(proprio history)``) -- and
logs both plus the gap. The teacher run is the upper bound the blind student is
being distilled toward; the gap is the distillation quality signal.

Which latent produces ``mean_action`` is toggled via ``DistillationModel.eval_use_teacher``.
Checkpoint selection still uses the STUDENT score (the deployable policy).

Referenced via ``EvaluatorConfig._target_`` from the student experiment, so it
lives entirely in the project bundle (no ProtoMotions change).
"""

import logging
from typing import Dict, Optional, Tuple

from protomotions.agents.evaluators.base_evaluator import BaseEvaluator
from protomotions.agents.evaluators.mimic_evaluator import MimicEvaluator

log = logging.getLogger(__name__)


class _TeacherStudentEvalMixin:
    """Run the wrapped evaluation TWICE (student latent, then teacher oracle latent).

    Toggles ``DistillationModel.eval_use_teacher`` around two ``super().evaluate()``
    calls, relabels each stream (``eval_student/*`` / ``eval_teacher/*``), logs the
    teacher-minus-student gap, and returns the STUDENT score so best-checkpoint
    selection tracks the deployable policy. ``super().evaluate()`` resolves via the
    MRO to whichever concrete evaluator this mixin is composed with (BaseEvaluator
    for steering-style metrics, MimicEvaluator for motion-subset mimic scoring)."""

    def _relabel(self, log_dict: Dict, who: str) -> Dict:
        # "eval/..." -> "eval_<who>/..."; anything else gets an "eval_<who>/" prefix.
        out = {}
        for key, value in log_dict.items():
            if key.startswith("eval/"):
                out[f"eval_{who}/" + key[len("eval/") :]] = value
            else:
                out[f"eval_{who}/{key}"] = value
        return out

    def evaluate(self) -> Tuple[Dict, Optional[float]]:
        model = self.agent.model
        prev = getattr(model, "eval_use_teacher", False)

        # Deployable student (this score drives checkpoint selection).
        model.eval_use_teacher = False
        student_log, student_score = super().evaluate()

        # Privileged teacher oracle (upper bound).
        model.eval_use_teacher = True
        teacher_log, teacher_score = super().evaluate()

        model.eval_use_teacher = prev

        merged: Dict = {}
        merged.update(self._relabel(student_log, "student"))
        merged.update(self._relabel(teacher_log, "teacher"))

        # Gaps (teacher - student): higher success gap / lower error gap == more to distill.
        for skey, sval in student_log.items():
            tval = teacher_log.get(skey)
            if tval is not None and isinstance(sval, (int, float)) and isinstance(tval, (int, float)):
                gkey = "eval_gap/" + (skey[len("eval/") :] if skey.startswith("eval/") else skey)
                merged[gkey] = tval - sval

        if student_score is not None and teacher_score is not None:
            merged["eval_gap/score"] = teacher_score - student_score

        # Return the STUDENT score so best-checkpoint selection tracks the deployable policy.
        return merged, student_score


class TeacherStudentEvaluator(_TeacherStudentEvalMixin, BaseEvaluator):
    """Teacher-vs-student validation over the base per-step metric components.

    Used by command-driven students (e.g. steering): the base evaluator rolls the
    env for ``max_eval_steps`` and aggregates the configured evaluation_components."""


class MimicTeacherStudentEvaluator(_TeacherStudentEvalMixin, MimicEvaluator):
    """Teacher-vs-student validation with the full MIMIC motion-subset evaluation.

    Used by BeyondMimic students: inherits ``MimicEvaluator``'s per-motion tracking
    (``num_eval_motions`` subset, success/error metrics, motion-weight rules) and
    scores both the blind student and the privileged teacher oracle each cadence."""
