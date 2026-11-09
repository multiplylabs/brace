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
"""A mimic evaluator whose success metric does not depend on how long the clips are.

``eval/success_rate`` latches: one frame over threshold condemns a clip for good. So a
longer clip has more chances to fail, and the metric partly measures clip duration. Two
sets of the same policy measured 0.789 (mean clip 5.6 s) and 0.673 (mean clip 23.0 s)
-- the *lower* number came from the better-tracked set.

The fix is to treat failure as a rate rather than a coin flip: score the whole run by how
much reference time the policy survives per failure. Fitting a constant hazard with
right-censoring (the exponential MLE -- failures divided by total time at risk, where a
surviving clip contributes its full evaluated duration and a failed clip contributes the
time up to its first violation) gives

    eval/success_rate_at_<H>s      MEASURED success over the first H seconds of each clip:
                                   did it violate before H? Assumption-free, and the
                                   reported Overall Score by default.
    eval/motions_at_<H>s           clips that number is computed over (see censoring below)
    eval/hazard_per_s              failures per second of tracked motion
    eval/survival_at_<H>s          exp(-hazard * H), the same quantity fitted from the
                                   hazard instead of measured -- uses every clip
    eval/mean_time_to_failure_s    empirical, over failed clips only
    eval/exposure_s                total time at risk, the estimate's sample size

Censoring: a clip that failed before H counts as a failure whatever its length, but a clip
that survived yet is SHORTER than H tells us nothing about surviving H seconds, so it is
excluded from ``success_rate_at_<H>s``. ``motions_at_<H>s`` reports how many remain.

``eval/success_rate`` is still reported unchanged, so existing comparisons keep working.

A constant hazard is an approximation: real failures cluster (a stumble makes the next
second far more dangerous), and the reference material is not homogeneous over a clip. It
is still a far better basis for cross-set comparison than a raw latched rate, and
``exposure_s`` is printed so a small-sample estimate is visible as one.
"""
import json
import math
from dataclasses import dataclass, field
from typing import Dict, Optional, Tuple

import torch

from protomotions.agents.evaluators.config import MimicEvaluatorConfig
from protomotions.agents.evaluators.mimic_evaluator import MimicEvaluator


@dataclass
class LengthNormalizedEvaluatorConfig(MimicEvaluatorConfig):
    """Config for :class:`LengthNormalizedMimicEvaluator`."""

    _target_: str = (
        "protomotions.agents.evaluators.length_normalized_evaluator.LengthNormalizedMimicEvaluator"
    )
    hazard_horizon_s: float = field(
        default=10.0,
        metadata={"help": "Horizon H for the clip-length-independent success metrics, seconds.", "min": 0.0},
    )
    score_metric: str = field(
        default="horizon",
        metadata={
            "help": (
                "Which metric becomes the returned Overall Score: 'horizon' (measured "
                "success over the first H seconds), 'hazard' (exp(-hazard*H)), or "
                "'latched' (the base whole-clip success_rate)."
            ),
            "options": ["horizon", "hazard", "latched"],
        },
    )


class LengthNormalizedMimicEvaluator(MimicEvaluator):
    """MimicEvaluator plus duration-independent success metrics."""

    config: LengthNormalizedEvaluatorConfig

    def _init_eval_component_buffers(self, num_eval_ids: int) -> None:
        """Allocate the base buffers plus a per-motion first-violation step."""
        super()._init_eval_component_buffers(num_eval_ids)
        if self._motion_failed is None:
            return
        # -1 marks "never violated"; the step index is what turns a latched bool into a time.
        self._first_fail_step = torch.full(
            (num_eval_ids,), -1, dtype=torch.long, device=self.device
        )

    def _check_eval_components(self, env_ids: torch.Tensor, step_idx: int) -> None:
        """Record the step at which each motion first violates any thresholded component."""
        if self._motion_failed is None:
            super()._check_eval_components(env_ids, step_idx)
            return

        already_failed = self._motion_failed.clone()
        super()._check_eval_components(env_ids, step_idx)
        newly_failed = self._motion_failed & ~already_failed
        self._first_fail_step[newly_failed] = step_idx

    def _exposure_steps(self) -> Optional[torch.Tensor]:
        """Steps each motion survived: up to its first violation, else everything evaluated."""
        if not self._component_step_count:
            return None
        # Every component is checked on the same frames, so any one gives the evaluated count.
        evaluated_steps = next(iter(self._component_step_count.values()))
        failed_steps = (self._first_fail_step + 1).clamp(min=0)
        return torch.where(self._motion_failed, failed_steps, evaluated_steps)

    def process_eval_results(self) -> Tuple[Dict, Optional[float]]:
        """Add hazard-based metrics to the base results."""
        to_log, score = super().process_eval_results()

        if self._motion_failed is None or self._evaluated is None or not self._evaluated.any():
            return to_log, score
        exposure_steps = self._exposure_steps()
        if exposure_steps is None:
            return to_log, score

        evaluated = self._evaluated
        dt = float(self.env.dt)
        exposure_s = float(exposure_steps[evaluated].sum()) * dt
        num_failed = int(self._motion_failed[evaluated].sum())

        to_log["eval/exposure_s"] = exposure_s
        if exposure_s <= 0.0:
            return to_log, score

        hazard = num_failed / exposure_s
        horizon = self.config.hazard_horizon_s
        fitted_survival = math.exp(-hazard * horizon)
        to_log["eval/hazard_per_s"] = hazard
        to_log[f"eval/survival_at_{horizon:g}s"] = fitted_survival

        if num_failed > 0:
            failed_mask = evaluated & self._motion_failed
            to_log["eval/mean_time_to_failure_s"] = (
                float(exposure_steps[failed_mask].float().mean()) * dt
            )
            if self.fabric.global_rank == 0:
                self._save_failure_report()

        # Measured success over the first `horizon` seconds. A clip that failed early counts
        # as a failure however short it is; a clip that survived but ended before the horizon
        # is censored -- it never had the chance to fail there.
        horizon_steps = int(round(horizon / dt))
        evaluated_steps = next(iter(self._component_step_count.values()))
        failed_within = self._motion_failed & (self._first_fail_step < horizon_steps) & (
            self._first_fail_step >= 0
        )
        in_sample = evaluated & (failed_within | (evaluated_steps >= horizon_steps))
        num_in_sample = int(in_sample.sum())
        to_log[f"eval/motions_at_{horizon:g}s"] = float(num_in_sample)
        measured_survival = None
        if num_in_sample > 0:
            measured_survival = 1.0 - float(failed_within[in_sample].float().mean())
            to_log[f"eval/success_rate_at_{horizon:g}s"] = measured_survival

        if self.config.score_metric == "horizon":
            # Fall back to the fitted value when no clip ran long enough to measure.
            score = measured_survival if measured_survival is not None else fitted_survival
        elif self.config.score_metric == "hazard":
            score = fitted_survival
        elif self.config.score_metric != "latched":
            raise ValueError(
                f"score_metric must be horizon|hazard|latched, got {self.config.score_metric!r}"
            )
        return to_log, score

    def _save_failure_report(self) -> None:
        """Write per-clip failure attribution: which component fired, when, and how far over.

        The aggregate ``failure_rate`` per component cannot say whether one clip tripped
        every term (a fall) or several clips each tripped one (mistracking while upright),
        which are very different diagnoses.
        """
        evaluated = self._evaluated
        dt = float(self.env.dt)
        report = []
        for local_idx in torch.nonzero(evaluated & self._motion_failed).flatten().tolist():
            fired = {
                name: {
                    "threshold": component.static_params.get("threshold"),
                    "worst_value": float(self._component_value_max[name][local_idx]),
                }
                for name, component in self.config.evaluation_components.items()
                if name in self._per_component_failures
                and bool(self._per_component_failures[name][local_idx])
            }
            step = int(self._first_fail_step[local_idx])
            report.append({
                "motion_id": int(self._eval_motion_ids[local_idx]),
                "first_failure_s": step * dt if step >= 0 else None,
                "components": fired,
            })
        report.sort(key=lambda entry: entry["motion_id"])
        filename = (
            f"failure_report_epoch_{self.agent.current_epoch}_rank_{self.fabric.global_rank}.json"
        )
        output_dir = self.root_dir / "failed_motions"
        output_dir.mkdir(parents=True, exist_ok=True)
        (output_dir / filename).write_text(json.dumps(report, indent=2))
        print(f"Saving to: {output_dir / filename}")

        counts = {}
        for entry in report:
            key = " + ".join(sorted(entry["components"])) or "(none)"
            counts[key] = counts.get(key, 0) + 1
        print("Failure attribution (clips per firing-component set):")
        for key, count in sorted(counts.items(), key=lambda kv: -kv[1]):
            print(f"  {count:>3}  {key}")

    def cleanup_after_evaluation(self) -> None:
        """Drop the first-violation buffer along with the base evaluation state."""
        self._first_fail_step = None
        super().cleanup_after_evaluation()
