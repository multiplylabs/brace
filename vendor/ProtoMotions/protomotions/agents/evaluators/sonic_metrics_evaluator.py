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
"""SONIC's tracking-error metrics: MPJPE-G, MPJPE-L, velocity and acceleration distance.

SONIC reports these from ``smpl_sim.smpllib.smpl_eval.compute_metrics_lite``. That package
is not a ProtoMotions dependency, so the four quantities are reimplemented here against the
same definitions, in the same units:

    mpjpe_g     mean over bodies of ||pred - ref||                       mm
    mpjpe_l     the same after subtracting each frame's root position    mm
    vel_dist    mean over bodies of ||d(pred) - d(ref)||                 mm / frame
    accel_dist  mean over bodies of ||dd(pred) - dd(ref)||               mm / frame^2

``vel_dist`` and ``accel_dist`` are first and second differences between *consecutive
frames*, deliberately not divided by dt -- that is what makes the units per-frame and
per-frame-squared, and it is how SONIC reports them. Comparing them across runs is only
meaningful at equal control rates.

Two aggregations are emitted, matching SONIC's "All" and "Succ" rows. Both are
micro-averages: summed over every frame, divided by the total frame count, so longer clips
carry proportionally more weight. Frames are accumulated only up to a clip's first
threshold violation, because SONIC terminates the episode there -- without that cut, a
fallen robot's post-failure divergence would dominate the average and the numbers would not
be comparable.
"""
from dataclasses import dataclass, field
from typing import Dict, Optional, Tuple

import torch

from protomotions.agents.evaluators.length_normalized_evaluator import (
    LengthNormalizedEvaluatorConfig,
    LengthNormalizedMimicEvaluator,
)
from protomotions.envs.context_paths import resolve_path

# Order matters only for reporting.
_METRIC_UNITS = {
    "mpjpe_g": "mm",
    "mpjpe_l": "mm",
    "vel_dist": "mm_per_frame",
    "accel_dist": "mm_per_frame2",
}

# The fixed-window copies. Position only: the window exists to make the POSITION error
# comparable across policies, and the velocity/acceleration terms are frame differences whose
# history bookkeeping buys nothing here.
_WINDOW_UNITS = {"mpjpe_g_win": "mm", "mpjpe_l_win": "mm"}

_PRED_PATH = "current.rigid_body_pos"
_REF_PATH = "mimic.ref_state.rigid_body_pos"

MM_PER_M = 1000.0


@dataclass
class SonicMetricsEvaluatorConfig(LengthNormalizedEvaluatorConfig):
    """Config for :class:`SonicMetricsEvaluator`."""

    _target_: str = (
        "protomotions.agents.evaluators.sonic_metrics_evaluator.SonicMetricsEvaluator"
    )
    ref_path: str = field(
        default=_REF_PATH,
        metadata={
            "help": (
                "Context path of the reference body positions the four metrics are scored "
                "against. The default is the mimic reference. On non-flat ground the "
                "trajectory the robot is actually asked to hold is a terrain-adapted one "
                "(feet on the surface, soles conformed, legs reconfigured), which lives "
                "elsewhere in the context -- point this at it and every metric is measured "
                "against the target rather than against the flat clip it came from."
            )
        },
    )
    aux_ref_path: Optional[str] = field(
        default=None,
        metadata={
            "help": (
                "Optional SECOND reference, reported as a suffixed copy of all four "
                "metrics. Set it to the reference `ref_path` was moved away from so a run "
                "quotes both numbers: the two are different trajectories, and reporting "
                "only the flattering one is the mistake this field exists to prevent."
            )
        },
    )
    aux_metric_suffix: str = field(
        default="_xref",
        metadata={"help": "Metric-name suffix for the `aux_ref_path` copy."},
    )
    window_steps: Optional[int] = field(
        default=None,
        metadata={
            "help": (
                "When set, ALSO accumulate the position metrics over the first N control "
                "steps of every clip, whether or not it has failed, reported with a `_win` "
                "suffix. The default metrics stop at a clip's first threshold violation "
                "(SONIC's convention), which conditions them on survival: a policy that "
                "fails early is scored over a short, well-tracked prefix and a policy that "
                "survives eats the whole divergence. That makes the default figures "
                "comparable to SONIC's published ones and NOT comparable between policies "
                "with different failure rates. This one fixes the exposure instead."
            ),
            "min": 1,
        },
    )


class SonicMetricsEvaluator(LengthNormalizedMimicEvaluator):
    """Adds SONIC's four tracking-error metrics to the length-normalized evaluator."""

    config: SonicMetricsEvaluatorConfig

    def _ref_specs(self) -> Tuple[Tuple[str, str], ...]:
        """References to score against, as (metric-name suffix, context path) pairs.

        One entry normally. A second appears when ``aux_ref_path`` is set, which is how a
        terrain run reports all four metrics against BOTH the terrain-adapted target the
        robot is asked to hold and the flat clip that target was derived from. On a slope
        those are different trajectories, so a single unlabelled number would be ambiguous.

        Read with ``getattr``: configs pickled before these fields existed restore without
        them, and an old checkpoint must keep scoring exactly as it used to.
        """
        specs = [("", getattr(self.config, "ref_path", None) or _REF_PATH)]
        aux = getattr(self.config, "aux_ref_path", None)
        if aux:
            specs.append((getattr(self.config, "aux_metric_suffix", None) or "_xref", aux))
        return tuple(specs)

    def _init_eval_component_buffers(self, num_eval_ids: int) -> None:
        """Allocate per-motion error sums alongside the inherited buffers."""
        super()._init_eval_component_buffers(num_eval_ids)
        if self._motion_failed is None:
            return
        units = dict(_METRIC_UNITS)
        if getattr(self.config, "window_steps", None):
            units.update(_WINDOW_UNITS)
        self._metric_units = {
            f"{name}{suffix}": unit for suffix, _ in self._ref_specs() for name, unit in units.items()
        }
        # float64: these are running sums over tens of thousands of frames.
        self._error_sum = {
            name: torch.zeros(num_eval_ids, dtype=torch.float64, device=self.device)
            for name in self._metric_units
        }
        # Separate counts: a clip of N frames yields N mpjpe terms, N-1 velocity
        # terms and N-2 acceleration terms.
        self._error_count = {
            name: torch.zeros(num_eval_ids, dtype=torch.long, device=self.device)
            for name in self._metric_units
        }

    def _on_episode_start(self, env_ids: torch.Tensor) -> None:
        """Clear the frame history so differences never span an episode boundary."""
        super()._on_episode_start(env_ids)
        self._history = {suffix: [] for suffix, _ in self._ref_specs()}

    def _accumulate_error_metrics(self, local_ids: torch.Tensor, active_env_ids: torch.Tensor) -> None:
        """Add this frame's error terms for the given motions, against every reference."""
        if getattr(self, "_error_sum", None) is None or local_ids.numel() == 0:
            return
        for suffix, ref_path in self._ref_specs():
            self._accumulate_against(suffix, ref_path, local_ids, active_env_ids)

    def _accumulate_against(
        self,
        suffix: str,
        ref_path: str,
        local_ids: torch.Tensor,
        active_env_ids: torch.Tensor,
    ) -> None:
        """Add this frame's four error terms measured against one reference tensor."""
        context = self.env.context
        pred = resolve_path(context, _PRED_PATH)[active_env_ids].double()
        ref = resolve_path(context, ref_path)
        if ref is None:
            raise ValueError(
                f"the evaluator's reference path {ref_path!r} is not populated on the "
                "environment context. A metric silently scored against a stale or absent "
                "reference is worse than one that is missing, so this is fatal."
            )
        ref = ref[active_env_ids].double()

        # Global: straight per-body distance, averaged over bodies.
        per_body = (pred - ref).norm(dim=-1)
        self._error_sum["mpjpe_g" + suffix].index_add_(0, local_ids, per_body.mean(dim=-1) * MM_PER_M)

        # Local: the same after removing each frame's root translation, so global drift
        # and root height drop out and only the body's pose relative to itself remains.
        pred_local = pred - pred[:, 0:1, :]
        ref_local = ref - ref[:, 0:1, :]
        per_body_local = (pred_local - ref_local).norm(dim=-1)
        self._error_sum["mpjpe_l" + suffix].index_add_(0, local_ids, per_body_local.mean(dim=-1) * MM_PER_M)

        ones = torch.ones_like(local_ids)
        self._error_count["mpjpe_g" + suffix].index_add_(0, local_ids, ones)
        self._error_count["mpjpe_l" + suffix].index_add_(0, local_ids, ones)

        history = self._history[suffix]
        # Differences are only valid for envs present in the previous frames too, so the
        # history stores (env_ids, local_ids, pred, ref) and is intersected on env id.
        if history:
            prev_envs, prev_local, prev_pred, prev_ref = history[-1]
            shared, cur_idx, prev_idx = _intersect(active_env_ids, prev_envs)
            if shared.numel() > 0:
                d_pred = pred[cur_idx] - prev_pred[prev_idx]
                d_ref = ref[cur_idx] - prev_ref[prev_idx]
                value = (d_pred - d_ref).norm(dim=-1).mean(dim=-1) * MM_PER_M
                ids = local_ids[cur_idx]
                self._error_sum["vel_dist" + suffix].index_add_(0, ids, value)
                self._error_count["vel_dist" + suffix].index_add_(0, ids, torch.ones_like(ids))

                if len(history) > 1:
                    prev2_envs, _, prev2_pred, prev2_ref = history[-2]
                    shared2, cur2_idx, prev2_idx = _intersect(shared, prev2_envs)
                    if shared2.numel() > 0:
                        # Second difference: pred[t] - 2*pred[t-1] + pred[t-2].
                        a_pred = (
                            pred[cur_idx][cur2_idx]
                            - 2 * prev_pred[prev_idx][cur2_idx]
                            + prev2_pred[prev2_idx]
                        )
                        a_ref = (
                            ref[cur_idx][cur2_idx]
                            - 2 * prev_ref[prev_idx][cur2_idx]
                            + prev2_ref[prev2_idx]
                        )
                        value = (a_pred - a_ref).norm(dim=-1).mean(dim=-1) * MM_PER_M
                        ids2 = local_ids[cur_idx][cur2_idx]
                        self._error_sum["accel_dist" + suffix].index_add_(0, ids2, value)
                        self._error_count["accel_dist" + suffix].index_add_(0, ids2, torch.ones_like(ids2))

        history.append((active_env_ids.clone(), local_ids.clone(), pred, ref))
        del history[:-2]  # only the last two frames are ever needed

    def _check_eval_components(self, env_ids: torch.Tensor, step_idx: int) -> None:
        """Accumulate error metrics for clips that have not yet failed, then check components."""
        if self._motion_failed is None or getattr(self, "_episode_ctx", None) is None:
            super()._check_eval_components(env_ids, step_idx)
            return

        still_active = self._episode_ctx.frame_limits > step_idx
        if still_active.any():
            active_env_ids = env_ids[still_active]
            local_ids = self._global_to_local[self._episode_ctx.motion_ids[still_active]]
            # Sampled BEFORE super() latches this frame's failures, so the failing frame
            # itself is included and everything after it is not.
            not_yet_failed = ~self._motion_failed[local_ids]
            if not_yet_failed.any():
                self._accumulate_error_metrics(
                    local_ids[not_yet_failed], active_env_ids[not_yet_failed]
                )
            # The fixed window takes EVERY active clip, failed or not, so each policy is
            # scored over the same number of frames per clip and the position error stops
            # rewarding an early failure.
            window = getattr(self.config, "window_steps", None)
            if window and step_idx < window:
                self._accumulate_window_metrics(local_ids, active_env_ids)

        super()._check_eval_components(env_ids, step_idx)

    def _accumulate_window_metrics(self, local_ids: torch.Tensor, active_env_ids: torch.Tensor) -> None:
        """Add this frame's position error for every clip still inside the fixed window."""
        if getattr(self, "_error_sum", None) is None or local_ids.numel() == 0:
            return
        context = self.env.context
        pred = resolve_path(context, _PRED_PATH)[active_env_ids].double()
        for suffix, ref_path in self._ref_specs():
            ref = resolve_path(context, ref_path)
            if ref is None:
                continue
            ref = ref[active_env_ids].double()
            per_body = (pred - ref).norm(dim=-1)
            self._error_sum["mpjpe_g_win" + suffix].index_add_(
                0, local_ids, per_body.mean(dim=-1) * MM_PER_M
            )
            local = (pred - pred[:, 0:1, :]) - (ref - ref[:, 0:1, :])
            self._error_sum["mpjpe_l_win" + suffix].index_add_(
                0, local_ids, local.norm(dim=-1).mean(dim=-1) * MM_PER_M
            )
            ones = torch.ones_like(local_ids)
            self._error_count["mpjpe_g_win" + suffix].index_add_(0, local_ids, ones)
            self._error_count["mpjpe_l_win" + suffix].index_add_(0, local_ids, ones)

    def process_eval_results(self) -> Tuple[Dict, Optional[float]]:
        """Add micro-averaged error metrics, over all clips and over successful clips."""
        to_log, score = super().process_eval_results()

        if getattr(self, "_error_sum", None) is None or self._evaluated is None:
            return to_log, score

        succeeded = self._evaluated & ~self._motion_failed
        for name, unit in getattr(self, "_metric_units", _METRIC_UNITS).items():
            for suffix, mask in (("", self._evaluated), ("_succ", succeeded)):
                frames = int(self._error_count[name][mask].sum())
                if frames == 0:
                    continue
                total = float(self._error_sum[name][mask].sum())
                to_log[f"eval/{name}_{unit}{suffix}"] = total / frames
        # Frames per clip behind the DEFAULT metrics. Without it a reader cannot tell a policy
        # that tracks well from one that failed early and was scored over a short prefix.
        scored = int(self._evaluated.sum())
        if scored and "mpjpe_g" in self._error_count:
            to_log["eval/frames_per_clip"] = float(self._error_count["mpjpe_g"][self._evaluated].sum()) / scored
        return to_log, score

    def cleanup_after_evaluation(self) -> None:
        """Release the error buffers and the frame history."""
        self._error_sum = None
        self._error_count = None
        self._history = {suffix: [] for suffix, _ in self._ref_specs()}
        super().cleanup_after_evaluation()


def _intersect(current: torch.Tensor, previous: torch.Tensor):
    """Env ids present in both frames, with the index into each.

    Returns:
        (shared_env_ids, index_into_current, index_into_previous)
    """
    lookup = torch.full(
        (int(max(current.max(), previous.max())) + 1,), -1, dtype=torch.long, device=current.device
    )
    lookup[previous] = torch.arange(previous.numel(), device=current.device)
    prev_idx = lookup[current]
    keep = prev_idx >= 0
    cur_idx = torch.nonzero(keep).flatten()
    return current[keep], cur_idx, prev_idx[keep]
