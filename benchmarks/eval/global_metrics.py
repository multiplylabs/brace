"""World-frame drift statistics, collected by wrapping ``env.step``.

WHY THIS EXISTS. The benchmark's success criterion contains no horizontal position term. Its
three components are ``sonic_anchor_height``, ``sonic_anchor_ori`` and ``sonic_ee_height`` --
a root height, a tilt, and per-body heights. SONIC's own criterion is the same shape and goes
further: ``commands.py`` re-plants the reference at the robot's own xy AND yaw before every
body check (``delta_pos_w = robot_anchor_pos_w`` with only z taken from the reference), so
even its 0.2 m foot check cannot see global drift. A policy can be carried two metres
downrange by a sustained push, or slowly spin, and score a clean pass.

That is a reasonable criterion for a teleoperated tracker, where an operator closes the
position loop continuously. It is the wrong one for an autonomous force- and terrain-aware
policy, which has to still be where it was sent. This collector measures the axes that
criterion discards.

CONTINUOUS, NOT PASS/FAIL. Every quantity is recorded per clip as a running MAX and a
sum/count, never thresholded here. A criterion "clip fails if this ever exceeded tau" is then
a comparison against the stored max, evaluated offline for any tau, over any clip subset,
with no GPU -- the same trick that makes the single-leg views free. Choosing a threshold is a
reporting decision and belongs downstream of the measurement, not baked into it.

WHAT IT CANNOT SEE. Frames stop at the episode's first termination, which is decided by the
EXISTING criterion. So a drift-aware criterion built on these numbers is necessarily a
conjunction -- ``passes_today AND never drifted past tau`` -- and can only lower a success
rate, never raise one. It cannot answer "would it have come back", because the episode ended.
Recovery needs a run with terminations disabled; that is a separate experiment.

THE HAND IS THE INSTRUMENT. In force compensation the disturbance enters at the hand, so hand
displacement per newton is the endpoint impedance of the arm-plus-body system -- the physically
correct measure of "can you resist a push", with units and no threshold. It is split two ways
because the failure modes are different and the criterion above sees neither: ``hand_err_l``
(root-relative) is the arm folding under the load, ``hand_err_g`` (world) is the whole robot
being carried. Their difference says which one happened.
"""
from __future__ import annotations

from typing import Dict

import torch
from protomotions.utils.rotations import calc_heading
from torch import Tensor


class GlobalDriftMetrics:
    """Accumulates per-clip world-frame drift statistics over an evaluation run."""

    # The two halves of SONIC's ee_body_pos set, kept apart because they fail for unrelated
    # reasons: an ankle over the limit is an abandoned foot lift, a wrist over it is arm
    # tracking. Recording each half's worst HEIGHT error per clip is what turns "what if the
    # foot limit were looser" into an offline question instead of another five-hour sweep.
    EE_FEET = ("left_ankle_roll_link", "right_ankle_roll_link")
    EE_HANDS = ("left_wrist_yaw_link", "right_wrist_yaw_link")

    def __init__(self, env, hand_body_names=("left_rubber_hand", "right_rubber_hand")):
        self._env = env
        self._device = env.device
        body_names = list(env.robot_config.kinematic_info.body_names)
        self._hand_ids = torch.tensor(
            [body_names.index(n) for n in hand_body_names], device=self._device, dtype=torch.long
        )
        self._ee_ids = {
            "feet": torch.tensor([body_names.index(n) for n in self.EE_FEET],
                                 device=self._device, dtype=torch.long),
            "hands": torch.tensor([body_names.index(n) for n in self.EE_HANDS],
                                  device=self._device, dtype=torch.long),
        }
        # Liveness is NOT read off the env's termination signal. The evaluator does not
        # terminate an episode when a criterion term fires -- it records the failure and lets
        # the rollout continue -- so a termination-driven mask never fires, and every env
        # contributes every step of the whole batch including frames past its clip's end and
        # frames long after it fell. That inflates a mean in proportion to how OFTEN a tracker
        # fails, which inverts the comparison: the worst tracker looks the most drifted for a
        # reason that has nothing to do with drift. The mask is therefore taken from the two
        # conditions the evaluator itself uses -- clip still running, and not yet failed.
        self._evaluator = None
        self._num_motions = int(env.motion_lib.num_motions())
        self._sums: Dict[str, Tensor] = {}
        self._counts: Dict[str, Tensor] = {}
        self._maxes: Dict[str, Tensor] = {}
        self._attached = False

    def bind_evaluator(self, evaluator) -> None:
        """Take the failure state from the evaluator, so both cut frames at the same instant."""
        self._evaluator = evaluator

    def _live(self) -> Tensor:
        """Envs whose clip is still running and which have not yet failed a criterion term."""
        manager = self._env.motion_manager
        motion_ids = manager.motion_ids
        live = manager.motion_times < self._env.motion_lib.get_motion_length(motion_ids)
        failed = getattr(self._evaluator, "_motion_failed", None)
        if failed is not None:
            live = live & ~failed[self._evaluator._global_to_local[motion_ids]]
        return live

    # ------------------------------------------------------------------ accumulation
    def _new(self, key: str) -> None:
        zero = torch.zeros(self._num_motions, dtype=torch.float64, device=self._device)
        self._sums[key], self._counts[key] = zero.clone(), zero.clone()
        self._maxes[key] = zero.clone()

    def _add(self, key: str, values: Tensor, mask: Tensor) -> None:
        """Accumulate the mean AND the per-clip running max of ``values`` where ``mask``.

        The max is what a threshold criterion reads: a clip violates a tolerance if any single
        live frame exceeded it, so the maximum over frames is a sufficient statistic and the
        whole per-frame trace need not be stored.
        """
        if key not in self._sums:
            self._new(key)
        selected = values[mask]
        if not selected.numel():
            return
        ids = self._env.motion_manager.motion_ids
        if values.dim() > 1:
            ids = ids.unsqueeze(-1).expand_as(values)
        ids = ids[mask].long()
        self._sums[key].index_add_(0, ids, selected.double())
        self._counts[key].index_add_(0, ids, torch.ones_like(selected, dtype=torch.float64))
        self._maxes[key].index_reduce_(0, ids, selected.double(), "amax", include_self=True)

    # ------------------------------------------------------------------ the measurement
    def _observe(self) -> None:
        context = self._env.context
        reference = getattr(context, "mimic", None)
        if reference is None or getattr(reference, "ref_state", None) is None:
            return
        current, ref = context.current, reference.ref_state
        body_pos, ref_pos = current.rigid_body_pos, ref.rigid_body_pos
        live = self._live()
        if not live.any():
            return

        # Anchor (root) drift in the world, the term the criterion has no equivalent of.
        delta_root = body_pos[:, 0] - ref_pos[:, 0]
        self._add("anchor_err_g_m", delta_root.norm(dim=-1), live)
        self._add("anchor_err_xy_m", delta_root[:, :2].norm(dim=-1), live)

        # Heading error, which SONIC's criterion cancels outright before every body check.
        yaw = calc_heading(current.rigid_body_rot[:, 0], w_last=True) - calc_heading(
            ref.rigid_body_rot[:, 0], w_last=True
        )
        self._add("anchor_yaw_err_rad", torch.atan2(yaw.sin(), yaw.cos()).abs(), live)

        # Whole-body world error, as a max over bodies: the honest-geometry analogue of the
        # per-body HEIGHT check, at the same threshold but without discarding x and y.
        per_body = (body_pos - ref_pos).norm(dim=-1)
        self._add("body_err_g_max_m", per_body.max(dim=-1)[0], live)

        # The hand: where the compensation wrench is applied, so where impedance is defined.
        hands_g = per_body[:, self._hand_ids]
        hands_live = live.unsqueeze(-1).expand_as(hands_g)
        self._add("hand_err_g_m", hands_g, hands_live)

        # Worst HEIGHT error over each half of the criterion's end-effector set. This is the
        # exact quantity sonic_ee_height thresholds, split by which end produced it, so a
        # criterion at any foot or hand limit is a comparison against these stored maxima.
        # Caveat that must travel with any offline re-threshold: the episode was terminated by
        # the SHIPPED criterion, so frames after that point were never simulated and a relaxed
        # limit evaluated this way is an UPPER BOUND on what a real relaxed run would score.
        height_err = (body_pos[..., 2] - ref_pos[..., 2]).abs()
        for half, ids in self._ee_ids.items():
            self._add(f"ee_height_{half}_m", height_err[:, ids].max(dim=-1)[0], live)

        # Root-relative hand error separates "the arm folded" from "the robot was carried".
        local_robot = body_pos - body_pos[:, 0:1]
        local_ref = ref_pos - ref_pos[:, 0:1]
        hands_l = (local_robot - local_ref).norm(dim=-1)[:, self._hand_ids]
        self._add("hand_err_l_m", hands_l, hands_live)

    # ------------------------------------------------------------------ wiring
    def attach(self) -> None:
        """Wrap the env INSTANCE's step, never the ProtoMotions class."""
        if self._attached:
            return
        self._attached = True
        original_step = self._env.step

        def step_with_metrics(action, *pos, **kw):
            self._observe()  # the state the policy just acted on, before physics
            return original_step(action, *pos, **kw)

        self._env.step = step_with_metrics

    # ------------------------------------------------------------------ reporting
    def per_clip(self) -> Dict[str, Tensor]:
        """Per-clip sums, counts and maxima, for the offline threshold sweep."""
        out = {}
        for key in self._sums:
            out[f"sum/{key}"] = self._sums[key].cpu()
            out[f"count/{key}"] = self._counts[key].cpu()
            out[f"max/{key}"] = self._maxes[key].cpu()
        return out

    def results(self) -> Dict[str, float]:
        """Run-level means, and the mean over clips of each clip's worst frame."""
        out = {}
        for key in self._sums:
            total, count = float(self._sums[key].sum()), float(self._counts[key].sum())
            if count > 0:
                out[f"drift/{key}_mean"] = total / count
            seen = self._counts[key] > 0
            if bool(seen.any()):
                out[f"drift/{key}_p100"] = float(self._maxes[key][seen].mean())
        return out
