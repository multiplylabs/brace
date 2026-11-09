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
"""HAND DISTURBANCE control -- external forces at the hands that the policy must COMPENSATE for.

This is the mirror image of ``tasks/force_track/control.py``. There the force is a COMMAND: the
mimic goal is displaced to ``x_priv`` and the policy is rewarded for producing ``F_cmd``. Here the
force is an ADVERSARY: an external wrench is pushed onto the hands, the goal stays ``x_ref``, and
the reward set is the UNMODIFIED mimic one. The policy is only ever rewarded for tracking the
reference despite the load, which is the FALCON loco-manipulation setting
(``humanoidverse/envs/decoupled_locomotion/decoupled_locomotion_stand_height_waist_wbc_ma_diff_force.py``).

Because the force is an environment property and never a command, NOTHING here reaches the actor:
the whole context view is privileged and intended for the CRITIC. The actor's observation space is
therefore BYTE-FOR-BYTE the base mimic recipe's, so the ONNX input contract is unchanged and a
trained checkpoint drops into the existing mimic deploy runner with no changes at all.

FALCON mechanisms ported here (see the class docstrings for the per-mechanism rationale):

  1. POSE-FEASIBLE FORCE CEILING (FALCON ``_calculate_max_ee_forces``). The magnitude is bounded by
     what the arm's own actuators could hold at the current configuration -- the torque cone
     ``F_max(q, n_hat) = min_i tau_i,avail / |(J_arm^T n_hat)_i|`` -- so training never samples a
     push the arm provably cannot resist. Without this the policy receives reward noise it cannot
     act on and degenerates into a uniformly braced posture.
     IMPROVEMENT OVER FALCON: ``subtract_pd_torque`` uses the RESIDUAL capacity
     ``tau_i,avail = tau_i,max - |tau_i,now|`` (the torque not already spent holding gravity and
     tracking the motion) instead of the raw limit. FALCON computes this and then zeroes it
     (``joint_effort_est *= 0.0``, their L158-162), so their bound is the raw limit and they can
     sample forces the arm can only hold by ABANDONING the motion.

  2. TRIANGLE-WAVE SWEEP (FALCON ``_update_apply_force_phase``). The magnitude continuously sweeps
     0 -> ceiling -> 0 over a randomized period rather than stepping between levels. Every episode
     traverses the whole magnitude range at every rate of change, with no discontinuities, and
     because the ceiling is recomputed each step the sweep rides the pose-dependent envelope
     automatically. A per-cycle ``gap_frac`` flattens the trough to EXACTLY zero for part of each
     cycle, which trains the contact make/break transition and the free-space case (the one thing
     FALCON's pure triangle does not cover).

  3. PER-ENV ADAPTIVE CURRICULUM (FALCON ``_update_force_scale_curriculum``). Each env owns its own
     scale in [0,1], raised when it completes an episode and lowered when it terminates early. This
     is per-ENVIRONMENT, not global, so every env auto-tunes to the difficulty of its own motion and
     the batch spreads across force levels -- there are always envs at the frontier and always envs
     succeeding, so the gradient never dies. FALCON gates on raw ``episode_length``; that does not
     transfer to mimic training, where episodes also end at MOTION END, so length conflates
     "survived a push" with "drew a long motion". We gate on TERMINATION CAUSE instead
     (``terminate_buf`` == early failure), which is the signal FALCON's length threshold is proxying
     for. Note FALCON also has a reward-gated variant, commented out at their L597/L600 -- they
     tried it and abandoned it, so we do not use tracking reward here either.

  4. HEAVILY FILTERED BOUNDS (FALCON ``use_lpf`` / ``force_filter_alpha`` = 0.05). The EMA is on the
     CEILING, not on the force: the raw Jacobian-derived bound is jumpy, and an unfiltered ceiling
     turns the smooth triangle sweep into a noisy one. Reset on episode reset (FALCON resets it on
     motion resample for the same reason -- the Jacobian jumps discontinuously there).

  5. RANDOMIZED APPLICATION POINT (FALCON ``apply_force_pos_ratio_range``). The force acts at a
     random offset from the hand body origin, applied as the equivalent wrench ``(F, r x F)`` so no
     positional-force API is needed. Adds the wrist/forearm moment a real contact would produce.

  6. RESISTANCE-ONLY PROJECTION (FALCON ``only_apply_resistance_when_walking``). Optionally project
     the horizontal force onto the direction OPPOSING travel so a push can never help the robot.

DELIBERATELY NOT PORTED. (a) FALCON's Dirichlet ``force_xyz_scale`` allocates the force budget over
x/y/z on the simplex; its purpose is to exclude the "all three axes at max" corner, which is an
artifact of their per-axis BOX bound. Our cone ``F_max(q, n_hat)`` is direction-dependent and
already bounds every direction correctly, so sampling ``n_hat`` on the sphere gets the same effect
for free. (b) Their additive ``+ torch.rand(...)`` (their L234-235) is a sub-newton symmetry
breaker. (c) A support-polygon balance cap: FALCON has none (their waist-torque post-process is
commented out at L245-255) because the adaptive scale in (3) subsumes it -- if a force tips the
robot, that env terminates and its scale drops. ``total_force_max`` is kept as a cheap absolute
backstop.

WRENCH EXTENSION (``enable_torque``, off by default). An independent external MOMENT channel at the
hands, so a policy can be trained to tolerate an external TWIST as well as a push. Mechanism-for-
mechanism the angular twin of the force channel -- pose-feasible ANGULAR cone
``T_max(q, m_hat) = min_i tau_i,avail / |(J_r^T m_hat)_i|`` on the rotation Jacobian the provider
already computes, its own triangle sweep with a flattened zero trough, its own per-hand engagement
gate, the SAME per-env adaptive curriculum scale (one difficulty knob per env) -- with three
deliberate differences:

  * NO REACH CAP. The exertion twin bounds a commanded moment by ``min(K_w*max_ang_lead, cone)``
    because exerting one requires a precise compliance twist ``tau/K_w``. RESISTING one needs only
    joint torque, so the effort cone is the whole bound. This is the same asymmetry that gives the
    force channel its ~3x compensation envelope -- but a much smaller one in practice, because
    ``J_r`` rows are unit joint axes (no lever arm divides in) and both channels are then bound by
    the same wrist effort limits. Realized band on the stock G1 arm: roughly 1-4 N.m, with the cone
    binding on twist axes aligned to the weak wrist joints and ``abs_max_torque`` binding elsewhere.
  * COUPLED FEASIBILITY. Force and moment share the arm actuators
    (``tau_joint = J_p^T F + J_r^T M``), so ONE combined min-ratio scale caps the whole wrench
    rather than two independent cones, which would double-spend the same joints. The randomized
    application point's lever moment ``r x F`` is folded into that total, so it is now INSIDE the
    cone -- on the force-only path it sits outside it.
  * PER-HAND CLOCK COUPLING. With probability ``torque_couple_prob`` a hand's moment rides its
    force's triangle (a coherent contact wrench: a push that also twists), else its own independent
    clock (which decorrelates ``|tau|`` from ``|F|``, so neither channel can be inferred from the
    other). Both regimes are wanted.

Every torque code path is gated on ``enable_torque``, including the RNG draws, so a force-only
recipe's trajectory distribution is bit-for-bit unchanged by this extension.

This module is deliberately SELF-CONTAINED rather than sharing a base class with
``tasks/force_track/control.py``: that file backs ~17 live force_cntrl experiments and the physical
model here is different (an imposed wrench, not a moving-anchor spring). The two small helpers it
duplicates (``_body_masses``, the wrench writer) are noted at their definitions.
"""

from __future__ import annotations

import math
import os
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, List, Optional, Tuple

import torch
from protomotions.components.pose_lib import quaternion_to_matrix
from protomotions.envs.control.base import ControlComponent, ControlComponentConfig
from protomotions.utils.rotations import calc_heading_quat, calc_heading_quat_inv, quat_rotate
from torch import Tensor

from tasks.force_comp.context import HandDisturbanceContext
from tasks.force_track.whole_body_ik_pm import WholeBodyForceIKPM

if TYPE_CHECKING:
    from protomotions.envs.base_env.env import BaseEnv
    from protomotions.envs.context_views import EnvContext


@dataclass
class HandDisturbanceControlConfig(ControlComponentConfig):
    _target_: str = "tasks.force_comp.control.HandDisturbanceControl"

    hand_body_names: List[str] = field(default_factory=lambda: ["left_rubber_hand", "right_rubber_hand"])

    # ---------------------------------------------------------------- feasibility ceiling
    # gamma: fraction of the pose-feasible torque cone allowed as a disturbance. 1.0 would sample
    # right at the arm's saturation point, where holding the reference costs the ENTIRE torque
    # budget and nothing is left for the motion; 0.6 leaves real headroom.
    force_cone_frac: float = 0.6
    # Hard ceiling (N) per hand regardless of what the cone permits. Near-singular arm configurations
    # (elbow straight, force along the forearm) make the cone blow up -- the arm really can resist a
    # huge axial load there, but only in that one direction and only until the pose changes, so an
    # unbounded draw produces a force that becomes infeasible one step later. Stock-gain G1: 25 N.
    abs_max_force: float = 25.0
    # Absolute backstop on the SUMMED force over both hands (N). Cheap stand-in for a balance check
    # (see the module docstring: the adaptive scale is the real mechanism). 0 disables.
    total_force_max: float = 40.0
    # Floor on the ceiling (N). Keeps a minimum disturbance alive through poses where the cone
    # collapses (arm folded, force perpendicular to everything), so the sweep does not silently
    # flatline for seconds at a time.
    min_ceiling: float = 2.0
    # RESIDUAL torque capacity instead of the raw effort limit: tau_avail = tau_max - |tau_now|,
    # with tau_now the torque the arm is ALREADY spending on gravity + motion tracking. This is the
    # bound FALCON intended and then disabled (their `joint_effort_est *= 0.0`). With it the sampled
    # force is one the arm can hold WHILE still tracking, rather than one it can only hold by
    # abandoning the motion. Falls back to the raw limit if the simulator exposes no DOF forces.
    subtract_pd_torque: bool = True
    # Floor on the residual capacity as a FRACTION of tau_max, so a joint that is momentarily
    # saturated by the motion itself does not drive the whole cone to zero.
    residual_torque_floor_frac: float = 0.15
    # EMA on the CEILING (not the force). FALCON uses 0.05 -- a ~20-step / 0.4 s time constant --
    # because the raw Jacobian-derived bound is jumpy. Reset on episode reset.
    bound_filter_alpha: float = 0.05

    # ---------------------------------------------------------------- triangle sweep
    # Steps for a FULL 0 -> ceiling -> 0 cycle. FALCON's randomize_force_duration is [150,250] as a
    # HALF period, so their full cycle is 300-500 steps; at 50 Hz that is 6-10 s. Matched here.
    sweep_period_steps: Tuple[int, int] = (300, 500)
    # Fraction of each cycle held at EXACTLY zero force (flattens the trough). Sampled per cycle in
    # [gap_frac_min, gap_frac_max]. Trains the contact make/break transition and the free-space case;
    # FALCON's pure triangle never reaches a sustained zero.
    # gap_frac_min must stay ABOVE 2/min(sweep_period_steps) for the direction redraw to work: the
    # redraw is gated on the force being exactly zero at the cycle boundary, and one step past the
    # boundary the raw triangle has already risen to 2/period. A positive floor guarantees the trough
    # is genuinely flat there so the redraw always lands in it. Setting it to 0 gives the pure FALCON
    # triangle and simply disables the mid-episode redraw (direction then holds for the episode),
    # which is the safe degradation rather than a force discontinuity.
    gap_frac_min: float = 0.10
    gap_frac_max: float = 0.35
    # Per-hand probability that a hand is disturbed AT ALL this episode. Both hands quiet is a valid
    # (and necessary) draw -- it is the zero-force regression case.
    force_prob: float = 0.7
    # Per-AXIS probability of zeroing that axis of the push direction before renormalizing (FALCON's
    # zero_force_prob = [0.25]*3). Concentrates a useful share of the draws on axis-aligned pushes
    # (pure lateral, pure vertical) instead of only generic diagonals.
    zero_axis_prob: float = 0.25
    # Redraw the push direction at each sweep-cycle boundary, where the magnitude is zero, so the
    # direction changes without a force discontinuity. False -> one direction per episode.
    resample_dir_each_cycle: bool = True

    # ---------------------------------------------------------------- adaptive curriculum
    # FALCON's per-env apply_force_scale. Every env owns a scale in [scale_min, scale_max], stepped
    # at ITS OWN reset: up by scale_up when the episode ended cleanly, down by scale_down when it
    # terminated early. Additive and two-way (it can retreat), unlike a step-clocked ramp.
    adaptive_scale: bool = True
    scale_init: float = 0.1  # FALCON's force_scale_initial_scale
    scale_up: float = 0.02  # FALCON's force_scale_up
    scale_down: float = 0.02  # FALCON's force_scale_down
    scale_min: float = 0.0
    scale_max: float = 1.0
    # An episode must have run at least this many steps to count as a SUCCESS (guards against a
    # reset that happens for an unrelated reason immediately being read as "survived").
    scale_min_progress_steps: int = 50

    # ---------------------------------------------------------------- application point
    # Radius (m) of the random offset from the hand body origin at which the force acts, applied as
    # the equivalent wrench (F, r x F). FALCON randomizes the point along the forearm; 0.0 disables
    # (force acts at the body origin, no added moment).
    apply_point_radius: float = 0.06

    # ---------------------------------------------------------------- direction shaping
    # Project the HORIZONTAL force onto the direction opposing the root's travel, so a push can
    # never help the robot along. Vertical component untouched. FALCON applies this only to walking
    # envs; here it engages above move_speed_threshold.
    resistance_only_when_moving: bool = False
    move_speed_threshold: float = 0.3  # m/s of root planar speed above which the projection engages

    # ---------------------------------------------------------------- observation
    # Length of the newest-first privileged force history published for the critic. 1 == FALCON
    # (single frame). >1 lets the critic see the sweep RATE as well as its level.
    obs_history_steps: int = 3

    # ---------------------------------------------------------------- inference
    # Inference/eval: hold a FIXED world-frame force per hand instead of sampling (set via
    # FORCE_COMP_XYZ). Disables the sweep, the curriculum and all randomization -- everything
    # becomes the constant wrench, which is what the sim2sim disturbance-rejection sweep wants.
    constant_force: bool = False
    constant_force_xyz: Tuple[float, float, float] = (0.0, 0.0, 0.0)
    # Benchmark variant: hold the MAGNITUDE fixed at ``constant_force_mag`` but redraw the
    # DIRECTION per (env, hand) at episode reset, so a single run scores "a push of this size from
    # a random direction" rather than one canonical axis. Still no sweep and no curriculum -- the
    # magnitude is constant for the whole episode, as with ``constant_force_xyz``.
    constant_force_random_dir: bool = False
    constant_force_mag: float = 0.0
    # Keeps the draw MOSTLY PLANAR: the vertical component is capped at this fraction of the
    # magnitude. A push on a walking robot is a shove, not a lift, and the vertical directions are
    # qualitatively different (a sustained lift *helps* -- see the baselines README), so letting
    # them in unbiased would average two different effects into one number.
    constant_force_planar_z: float = 0.25

    # ---------------------------------------------------------------- WRENCH: external MOMENT
    # Independent external MOMENT channel at the hands -- the angular twin of the force
    # disturbance, for policies that must tolerate an external TWIST (a grasped object being
    # levered, a tool reacting, a hand caught on a fixture). OFF by default, and every code path it
    # touches is gated on this flag, so existing force-only recipes are numerically untouched
    # (including their RNG draw order).
    #
    # ASYMMETRY WITH THE EXERTION TWIN (tasks/force_track/control.py). EXERTING a moment requires a
    # precise compliance twist tau/K_w, so that envelope is min(K_w*max_ang_lead, effort cone) and
    # tops out ~2.5 N.m on the stock arm. RESISTING one needs only joint torque -- the policy's
    # action IS the joint target, so it can command an offset that cancels the twist -- so there is
    # NO reach cap here, only the effort cone. Same argument the force channel uses for its ~3x
    # compensation envelope. Unlike the force case the gain is modest: J_r rows are unit joint axes
    # (no lever arm divides in) and the G1 wrist pitch/yaw carry effort_limit 5 N.m, so both
    # channels are effort-bound and the reachable band is ~1-3 N.m.
    enable_torque: bool = False
    # Hard per-hand ceiling (N.m) regardless of what the angular cone permits. Unlike the force
    # channel's abs_max_force this is NOT only a singularity backstop -- it is an ACTIVE envelope
    # limit in the well-conditioned directions, and which of the two bounds binds depends on the
    # twist axis. Aligned with a WEAK wrist axis (pitch/yaw, effort_limit 5 N.m) the cone binds and
    # cuts hard, because resisting that twist spends one 5 N.m actuator's whole budget. Aligned away
    # from those axes the arm gets structural help, the cone opens up and this clamp binds instead.
    # So the cone protects exactly the directions that need protecting and this number sets the
    # ceiling on the safe ones. Realized band on the stock G1 arm: roughly 1-4 N.m; read `tceil` in
    # the FORCE_COMP_DEBUG line for the actual distribution rather than trusting either bound.
    abs_max_torque: float = 4.0
    # Absolute backstop on the SUMMED external moment over both hands (N.m). 0 disables.
    total_torque_max: float = 6.4
    # Floor on the moment ceiling (N.m). Keeps a minimum twist alive through poses where the angular
    # cone collapses, so the sweep does not silently flatline (twin of min_ceiling).
    min_torque_ceiling: float = 0.3
    # Per-hand probability that a hand carries a MOMENT at all this episode (twin of force_prob).
    # Both channels quiet is a valid draw -- it is the zero-wrench regression case.
    torque_prob: float = 0.7
    # Per-hand probability that the moment rides the SAME triangle clock as that hand's force (a
    # coherent contact wrench: a push that also twists -- the physically realistic grasp case)
    # instead of an independent clock with its own period, phase and gap. Independent draws
    # decorrelate |tau| from |F| so the policy cannot infer one channel from the other; coupled
    # draws are what a single physical contact actually looks like. Both are wanted.
    torque_couple_prob: float = 0.7
    # Inference/eval: fixed world-frame MOMENT per hand, applied when ``constant_force`` is set.
    # (0,0,0) -> force-only sweep, byte-identical to a force_comp eval.
    constant_torque_xyz: Tuple[float, float, float] = (0.0, 0.0, 0.0)


class HandDisturbanceControl(ControlComponent):
    """Applies FALCON-style external disturbance forces at the hands. See the module docstring."""

    config: HandDisturbanceControlConfig

    def __init__(self, config: HandDisturbanceControlConfig, env: "BaseEnv"):
        super().__init__(config, env)
        n, device = self.env.num_envs, self.env.device
        body_names = self.env.robot_config.kinematic_info.body_names
        self._hand_ids = torch.tensor(
            [body_names.index(x) for x in config.hand_body_names], device=device, dtype=torch.long
        )
        self._anchor_idx = int(
            getattr(self.env.robot_config, "anchor_body_index", None)
            or body_names.index(self.env.robot_config.anchor_body_name)
        )
        self._H = len(config.hand_body_names)
        self._T = max(int(config.obs_history_steps), 1)
        self._device = device

        # Jacobian provider. WholeBodyForceIKPM is constructed ONLY for its analytic body Jacobian
        # (`_body_jacobians`); `solve()` is never called, so none of its IK weights matter here.
        masses = self._body_masses(body_names)
        self._wb_ik = WholeBodyForceIKPM(
            self.env.robot_config,
            masses,
            hand_body_names=config.hand_body_names,
            device=device,
        )
        self._build_arm_maps(device)

        # External per-env gate in [0,1], set by tasks.force_dual.control.TaskModeControl when this
        # component shares an env with the force-EXERTION branch (the two cannot coherently act on
        # the same hand at once). None -> always live, which is every normal FALCON run. Held as a
        # REFERENCE to the owner's tensor, so control-component step order is irrelevant.
        self.external_gate: Optional[Tensor] = None

        # ---- per-hand disturbance state
        self._dir_local = torch.zeros(n, self._H, 3, device=device)  # push axis, anchor-yaw frame
        self._active = torch.zeros(n, self._H, device=device)  # 1 = this hand is disturbed
        self._phase_ts = torch.zeros(n, self._H, device=device)  # triangle clock (2.0 == one cycle)
        self._period = torch.full((n, self._H), float(config.sweep_period_steps[0]), device=device)
        self._gap_frac = torch.zeros(n, self._H, device=device)
        self._r_offset = torch.zeros(n, self._H, 3, device=device)  # application point, hand frame
        # Ceiling EMA + a "seen yet" flag so the first step initializes rather than blending from 0.
        self._ceil_ema = torch.zeros(n, self._H, device=device)
        self._have_ceil = torch.zeros(n, self._H, device=device)
        # Per-env adaptive curriculum scale (FALCON's apply_force_scale).
        init = float(config.scale_init) if config.adaptive_scale else 1.0
        self._scale = torch.full((n, 1), init, device=device)

        # ---- published state
        self._F_ext_local = torch.zeros(n, self._H, 3, device=device)
        self._F_ext_w = torch.zeros(n, self._H, 3, device=device)
        self._F_ext_hist = torch.zeros(n, self._T, self._H, 3, device=device)
        self._n_hat_w = torch.zeros(n, self._H, 3, device=device)

        # ---- WRENCH: per-hand external MOMENT state (inert unless enable_torque)
        self._tq_dir_local = torch.zeros(n, self._H, 3, device=device)  # twist axis, anchor-yaw frame
        self._tq_active = torch.zeros(n, self._H, device=device)  # 1 = this hand carries a moment
        self._tq_couple = torch.zeros(n, self._H, device=device)  # 1 = share the force's sweep clock
        self._tq_phase = torch.zeros(n, self._H, device=device)  # own triangle clock (2.0 == one cycle)
        self._tq_period = torch.full((n, self._H), float(config.sweep_period_steps[0]), device=device)
        self._tq_gap = torch.zeros(n, self._H, device=device)
        self._tq_ceil_ema = torch.zeros(n, self._H, device=device)
        self._tq_ext_local = torch.zeros(n, self._H, 3, device=device)
        self._tq_ext_w = torch.zeros(n, self._H, 3, device=device)
        self._tq_ext_hist = torch.zeros(n, self._T, self._H, 3, device=device)
        self._tq_m_hat_w = torch.zeros(n, self._H, 3, device=device)
        # Per-hand arm Jacobians + residual torque capacity, stashed by ``_force_ceiling`` and
        # consumed by ``_combined_effort_cap`` within the SAME step -- one Jacobian evaluation per
        # step serves both the per-channel cones and the combined cap. Empty when torque is off.
        self._jp_h: List[Tensor] = []
        self._jr_h: List[Tensor] = []
        self._tau_avail_h: List[Tensor] = []

        self._il_body_ids: Optional[List[int]] = None
        self._il_is_global: Optional[bool] = None  # does the IsaacLab rig accept is_global? (probed once)
        self._mj_body_ids: Optional[List[int]] = None
        self._step_count = 0
        self._debug = int(os.environ.get("FORCE_COMP_DEBUG", "0"))

        if config.constant_force and config.constant_force_random_dir:
            self._const_F = torch.zeros(n, self._H, 3, device=device)
            self._draw_const_dirs(torch.ones(n, self._H, dtype=torch.bool, device=device))
        elif config.constant_force:
            f = torch.tensor(config.constant_force_xyz, device=device, dtype=torch.float32)
            self._const_F = f.view(1, 1, 3).expand(n, self._H, 3).contiguous()
        else:
            self._const_F = None

        # Constant eval MOMENT. None unless the torque channel is on AND a nonzero moment is set, so
        # a force-only eval keeps the legacy publish path exactly.
        if config.constant_force and config.enable_torque and any(abs(v) > 0.0 for v in config.constant_torque_xyz):
            m = torch.tensor(config.constant_torque_xyz, device=device, dtype=torch.float32)
            self._const_M = m.view(1, 1, 3).expand(n, self._H, 3).contiguous()
        else:
            self._const_M = None

    # ------------------------------------------------------------------ setup helpers
    def _body_masses(self, body_names) -> "list[float]":
        """Per-body inertial mass in kinematic body order, parsed from the robot MJCF with
        ElementTree -- no mujoco compile, no file writing, so it works in a read-only image.
        (Duplicated from ``tasks.force_track.control.HandForceControl._body_masses``; kept local so
        this module has no import dependency on that component.)"""
        import xml.etree.ElementTree as ET

        asset = self.env.robot_config.asset
        path = os.path.join(asset.asset_root, asset.asset_file_name)
        root = ET.parse(path).getroot()
        mass_by_name = {}
        for b in root.iter("body"):
            nm = b.get("name")
            if nm is None:
                continue
            inertial = b.find("inertial")
            m = inertial.get("mass") if inertial is not None else None
            mass_by_name[nm] = float(m) if m is not None else 0.0
        return [mass_by_name.get(n, 0.0) for n in body_names]

    def _build_arm_maps(self, device) -> None:
        """Per hand, resolve the arm DOFs to (Jacobian column, DOF index, tau_max). The whole-body
        IK stacks generalized DOFs as ``[base_trans(3), base_rot(3), hinge_0..]`` with hinge ``h`` ==
        DOF ``h``, so DOF ``i`` occupies Jacobian column ``6 + i``. Effort limits come from the
        resolved ``control_info``, so any gain override / DR is picked up automatically."""
        kin = self.env.robot_config.kinematic_info
        dof_names = list(kin.dof_names)
        control_info = getattr(self.env.robot_config.control, "control_info", {}) or {}
        arm_keys = ("shoulder", "elbow", "wrist")
        self._arm_cols, self._arm_dofs, self._arm_tau = [], [], []
        for hb in self.config.hand_body_names:
            side = "left" if hb.startswith("left") else "right"
            cols, dofs, tau = [], [], []
            for i, dn in enumerate(dof_names):
                if not dn.startswith(side) or not any(k in dn for k in arm_keys):
                    continue
                ci = control_info.get(dn)
                if ci is None:
                    continue
                cols.append(6 + i)
                dofs.append(i)
                tau.append(float(ci.effort_limit))
            self._arm_cols.append(torch.tensor(cols, dtype=torch.long, device=device))
            self._arm_dofs.append(torch.tensor(dofs, dtype=torch.long, device=device))
            self._arm_tau.append(torch.tensor(tau, device=device))

    # ------------------------------------------------------------------ feasibility ceiling
    def _force_ceiling(self, rs, n_w: Tensor, m_w: Optional[Tensor] = None) -> Tuple[Tensor, Optional[Tensor]]:
        """Per-hand feasible disturbance ceilings at the CURRENT robot configuration (not the
        reference -- what matters is whether the arm can resist the load from where it actually is).

            F_cone = min_i  tau_i,avail / |(J_p^T n_hat)_i|      along the push axis ``n_w`` [N,H,3]
            T_cone = min_i  tau_i,avail / |(J_r^T m_hat)_i|      about the twist axis ``m_w`` [N,H,3]

        FALCON's ``_calculate_max_ee_forces`` computes the per-AXIS box version of the first; the
        cone form is the correct generalization to an arbitrary push direction, and the second is its
        angular twin on the rotation Jacobian (already computed by the shared provider and, before
        the wrench channel existed, discarded). ``tau_avail`` is the residual capacity when
        ``subtract_pd_torque`` is on (see the config), else the raw limit.

        Returns ``(F_cone, T_cone)``; ``T_cone`` is None when ``m_w`` is None (force-only path). When
        ``m_w`` is given, the per-hand arm Jacobians and ``tau_avail`` are stashed for
        ``_combined_effort_cap``, which needs the SAME quantities one step later in ``step``."""
        with torch.no_grad():
            pos = rs.rigid_body_pos  # [N,Nb,3]
            # xyzw -> wxyz for quaternion_to_matrix, then [N,Nb,3,3]
            rot = quaternion_to_matrix(rs.rigid_body_rot[..., [3, 0, 1, 2]].reshape(-1, 4), w_last=False).reshape(
                pos.shape[0], pos.shape[1], 3, 3
            )
            jp, jr = self._wb_ik._body_jacobians(pos, rot)  # noqa: SLF001 (Jacobian provider only)

            tau_now = getattr(rs, "dof_forces", None) if self.config.subtract_pd_torque else None
            out = torch.empty(pos.shape[0], self._H, device=pos.device)
            out_t = torch.empty_like(out) if m_w is not None else None
            self._jp_h, self._jr_h, self._tau_avail_h = [], [], []
            for h in range(self._H):
                jh = jp[:, int(self._hand_ids[h])][:, :, self._arm_cols[h]]  # [N,3,n_arm]
                jtn = torch.einsum("bij,bi->bj", jh, n_w[:, h])  # J_p^T n_hat [N,n_arm]
                tau_max = self._arm_tau[h].view(1, -1)  # [1,n_arm]
                if tau_now is not None:
                    used = tau_now[:, self._arm_dofs[h]].abs()  # [N,n_arm]
                    floor = tau_max * self.config.residual_torque_floor_frac
                    tau_avail = (tau_max - used).clamp_min(0.0).maximum(floor)
                else:
                    tau_avail = tau_max.expand(pos.shape[0], -1)
                out[:, h] = (tau_avail / jtn.abs().clamp_min(1e-4)).min(dim=-1).values
                if m_w is not None:
                    jrh = jr[:, int(self._hand_ids[h])][:, :, self._arm_cols[h]]  # [N,3,n_arm] rotation
                    jtm = torch.einsum("bij,bi->bj", jrh, m_w[:, h])  # J_r^T m_hat [N,n_arm]
                    out_t[:, h] = (tau_avail / jtm.abs().clamp_min(1e-4)).min(dim=-1).values
                    self._jp_h.append(jh)
                    self._jr_h.append(jrh)
                    self._tau_avail_h.append(tau_avail)
            return out, out_t

    def _combined_effort_cap(self, F_w: Tensor, M_w: Tensor) -> Tensor:
        """ONE min-ratio scale per hand [N,H] in [0,1] over the COMBINED joint torque the wrench
        induces, ``tau_joint = J_p^T F + J_r^T M``.

        Force and moment SHARE the arm actuators, so two independent cones would double-spend them
        and admit a wrench the arm provably cannot hold -- the same argument the exertion twin makes
        (``tasks/force_track/control.py``, ``_apply_endpoint_kv``). Note the two per-channel cones
        each already carry ``force_cone_frac``, so with only ONE channel live this cap is >= 1 and
        clamps to a no-op wherever the EMA-filtered ceiling still matches the instantaneous cone. It
        bites when both channels are loaded at once, and mildly on a single channel wherever the EMA
        has lagged above the current pose's cone (which is the conservative direction).

        The caller scales BOTH channels by the result, which also keeps the applied force and the
        lever moment ``r x F`` it produces mutually consistent (the moment passed in INCLUDES that
        lever term, so unlike the force-only path the lever moment is now inside the cone rather
        than outside it)."""
        if not self._tau_avail_h:
            return torch.ones(F_w.shape[0], self._H, device=F_w.device)
        s = torch.ones(F_w.shape[0], self._H, device=F_w.device)
        for h in range(self._H):
            tj = torch.einsum("bij,bi->bj", self._jp_h[h], F_w[:, h]) + torch.einsum(
                "bij,bi->bj", self._jr_h[h], M_w[:, h]
            )  # combined per-joint torque [N,n_arm]
            s_cone = (self._tau_avail_h[h] / tj.abs().clamp_min(1e-9)).min(dim=-1).values  # [N]
            s[:, h] = (self.config.force_cone_frac * s_cone).clamp(max=1.0)
        return s

    # ------------------------------------------------------------------ sampling
    def _draw_const_dirs(self, mask: Tensor) -> None:
        """Redraw the constant-magnitude push direction for the [N,H] boolean ``mask`` of
        (env, hand) slots. Azimuth is uniform on the circle; the vertical component is uniform in
        +/- ``constant_force_planar_z`` of the magnitude, which is what keeps the draw a shove."""
        if not bool(mask.any()):
            return
        device = self._device
        shape = mask.shape
        theta = torch.rand(*shape, device=device) * (2.0 * math.pi)
        z = (torch.rand(*shape, device=device) * 2.0 - 1.0) * self.config.constant_force_planar_z
        # Horizontal part carries whatever the vertical one leaves, so |d| == 1 for every draw.
        r = (1.0 - z * z).clamp_min(0.0).sqrt()
        d = torch.stack([r * theta.cos(), r * theta.sin(), z], dim=-1)
        F = d * self.config.constant_force_mag
        self._const_F = torch.where(mask.unsqueeze(-1), F, self._const_F)

    def _resample_dirs(self, mask: Tensor) -> None:
        """Redraw push direction / sweep period / gap fraction / application point for the [N,H]
        boolean ``mask`` of (env, hand) slots. Called at episode reset (all hands) and, when
        ``resample_dir_each_cycle``, at each sweep-cycle boundary, where the magnitude is exactly
        zero so the direction can change without a force discontinuity."""
        if not bool(mask.any()):
            return
        device = self._device
        shape = mask.shape

        # Uniform on the sphere, then FALCON-style per-axis zeroing, then renormalize. A draw that
        # zeroes all three axes leaves a null direction -> that hand is simply quiet this cycle.
        raw = torch.randn(*shape, 3, device=device)
        keep = (torch.rand(*shape, 3, device=device) >= self.config.zero_axis_prob).float()
        raw = raw * keep
        d = raw / raw.norm(dim=-1, keepdim=True).clamp_min(1e-6)
        self._dir_local = torch.where(mask.unsqueeze(-1), d, self._dir_local)

        lo, hi = self.config.sweep_period_steps
        per = torch.randint(int(lo), int(hi) + 1, shape, device=device).float()
        self._period = torch.where(mask, per, self._period)

        g_lo, g_hi = self.config.gap_frac_min, self.config.gap_frac_max
        gap = g_lo + torch.rand(*shape, device=device) * max(g_hi - g_lo, 0.0)
        self._gap_frac = torch.where(mask, gap, self._gap_frac)

        r = torch.randn(*shape, 3, device=device)
        r = r / r.norm(dim=-1, keepdim=True).clamp_min(1e-6)
        r = r * torch.rand(*shape, 1, device=device) * self.config.apply_point_radius
        self._r_offset = torch.where(mask.unsqueeze(-1), r, self._r_offset)

    def _resample_torque(self, mask: Tensor) -> None:
        """Redraw twist axis / sweep period / gap fraction for the [N,H] boolean ``mask`` of
        (env, hand) slots. Angular twin of ``_resample_dirs``, called at episode reset (all hands)
        and at each moment-sweep cycle boundary, where that hand's moment is exactly zero.

        Two deliberate differences from the force draw. There is no application-point offset (a pure
        moment has no lever arm to randomize -- the lever term rides the FORCE channel). And there is
        no per-axis zeroing: an axis-aligned PUSH is a distinguished case because gravity and the
        support polygon pick out world axes, but no direction is distinguished for a TWIST, so the
        uniform sphere draw already covers the space."""
        if not bool(mask.any()):
            return
        device, shape = self._device, mask.shape

        raw = torch.randn(*shape, 3, device=device)
        d = raw / raw.norm(dim=-1, keepdim=True).clamp_min(1e-6)
        self._tq_dir_local = torch.where(mask.unsqueeze(-1), d, self._tq_dir_local)

        lo, hi = self.config.sweep_period_steps
        per = torch.randint(int(lo), int(hi) + 1, shape, device=device).float()
        self._tq_period = torch.where(mask, per, self._tq_period)

        g_lo, g_hi = self.config.gap_frac_min, self.config.gap_frac_max
        gap = g_lo + torch.rand(*shape, device=device) * max(g_hi - g_lo, 0.0)
        self._tq_gap = torch.where(mask, gap, self._tq_gap)

    def _update_adaptive_scale(self, env_ids: Tensor) -> None:
        """FALCON's per-env force-scale curriculum, gated on TERMINATION CAUSE rather than raw
        episode length (see the module docstring for why length does not transfer to mimic
        training). Must run BEFORE ``BaseEnv.reset_envs`` clears ``terminate_buf``/``progress_buf``
        -- it does: ``control_manager.reset(env_ids)`` is called immediately above those lines."""
        if not self.config.adaptive_scale or env_ids.numel() == 0:
            return
        # `progress_buf > 0` skips the INITIAL reset, where terminate_buf is still its all-ones
        # initializer and progress is 0 -- without this every env would be docked one scale_down
        # before it has run a single step.
        ran = self.env.progress_buf[env_ids] > 0
        failed = self.env.terminate_buf[env_ids] & ran
        long_enough = self.env.progress_buf[env_ids] >= self.config.scale_min_progress_steps
        up = ran & (~failed) & long_enough
        delta = torch.where(
            up,
            torch.full_like(self._scale[env_ids, 0], self.config.scale_up),
            torch.where(
                failed,
                torch.full_like(self._scale[env_ids, 0], -self.config.scale_down),
                torch.zeros_like(self._scale[env_ids, 0]),
            ),
        )
        self._scale[env_ids, 0] = (self._scale[env_ids, 0] + delta).clamp(self.config.scale_min, self.config.scale_max)

    # ------------------------------------------------------------------ wrench application
    def _apply_wrench(self, F_w: Tensor, tau_w: Tensor) -> bool:
        """Apply the external wrench to the hand bodies. Returns True iff a real wrench was applied
        (IsaacLab or MuJoCo); False on backends without external-force support.

        (Same backend dispatch as ``tasks.force_track.control.HandForceControl._apply_force``, plus
        the torque channel that carries the randomized application point.)

        FRAME (resolved -- this used to be an unverified NOTE). Everything in this module is WORLD
        frame: the push axis ``n_w``, the cone's ``J^T n_hat``, and the ``(F, r x F)`` wrench. But
        IsaacLab's ``set_external_force_and_torque`` documents its arguments as "External forces in
        bodies' LOCAL frame" and defaults ``is_global=False`` (isaaclab 2.3.0,
        ``assets/articulation/articulation.py``), so omitting the flag hands a world-frame vector to
        a link-frame API: the hand link rotates with the wrist and the torso yaws while walking, so
        the applied push swings away from the direction the feasibility cone certified as
        resistible. Magnitude survives (a rotation is norm-preserving), which is why training still
        converges and the bug is invisible from the reward curves -- but the FALCON cone, the single
        mechanism guaranteeing the sampled push is one the arm can actually hold, is decoupled from
        the physics, and the critic's ``hand_force_ext`` obs describes a force that was never
        applied. It also silently disagrees with the MuJoCo branch below, whose ``xfrc_applied`` IS
        world frame. Hence ``is_global=True``, probed once so an isaaclab without the kwarg still
        runs (there the wrench is link-frame and this caveat stands)."""
        sim = self.env.simulator
        robot = getattr(sim, "_robot", None)
        if robot is not None and hasattr(robot, "set_external_force_and_torque"):
            if self._il_body_ids is None:
                # resolve per name to preserve [left, right] order (find_bodies sorts by index)
                self._il_body_ids = [robot.find_bodies(nm)[0][0] for nm in self.config.hand_body_names]
            if self._il_is_global is None:
                import inspect

                sig = inspect.signature(robot.set_external_force_and_torque)
                self._il_is_global = "is_global" in sig.parameters
            kw = {"is_global": True} if self._il_is_global else {}
            robot.set_external_force_and_torque(F_w, tau_w, body_ids=self._il_body_ids, **kw)
            return True
        data = getattr(sim, "data", None)
        model = getattr(sim, "model", None)
        if data is not None and model is not None:
            import mujoco

            if self._mj_body_ids is None:
                self._mj_body_ids = [
                    mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, nm) for nm in self.config.hand_body_names
                ]
            f = F_w[0].detach().cpu().numpy()  # [H,3], env 0
            t = tau_w[0].detach().cpu().numpy()
            for h, bid in enumerate(self._mj_body_ids):
                if bid >= 0:
                    data.xfrc_applied[bid, 0:3] = f[h]
                    data.xfrc_applied[bid, 3:6] = t[h]
            return True
        return False

    # ------------------------------------------------------------------ lifecycle
    def reset(self, env_ids: Tensor):
        if env_ids.numel() == 0:
            return
        # Curriculum first -- it reads the episode outcome that is about to be cleared.
        self._update_adaptive_scale(env_ids)

        n = env_ids.numel()
        device = self._device
        mask = torch.zeros(self.env.num_envs, self._H, dtype=torch.bool, device=device)
        mask[env_ids] = True
        self._resample_dirs(mask)
        if self.config.constant_force and self.config.constant_force_random_dir:
            self._draw_const_dirs(mask)

        # Per-hand engagement for the new episode, and a random phase so envs are not synchronized.
        self._active[env_ids] = (torch.rand(n, self._H, device=device) < self.config.force_prob).float()
        self._phase_ts[env_ids] = torch.rand(n, self._H, device=device) * 2.0
        # The ceiling EMA is pose-derived and the pose just jumped -- restart it rather than blend
        # across the discontinuity (FALCON zeroes the same filter on motion resample).
        self._ceil_ema[env_ids] = 0.0
        self._have_ceil[env_ids] = 0.0
        self._F_ext_local[env_ids] = 0.0
        self._F_ext_w[env_ids] = 0.0
        self._F_ext_hist[env_ids] = 0.0
        self._n_hat_w[env_ids] = 0.0

        # WRENCH: per-hand moment engagement, clock coupling and phase for the new episode. Gated on
        # enable_torque so a force-only run's RNG stream (and therefore its whole trajectory
        # distribution) is bit-for-bit what it was before the channel existed.
        if self.config.enable_torque:
            self._resample_torque(mask)
            self._tq_active[env_ids] = (torch.rand(n, self._H, device=device) < self.config.torque_prob).float()
            self._tq_couple[env_ids] = (torch.rand(n, self._H, device=device) < self.config.torque_couple_prob).float()
            self._tq_phase[env_ids] = torch.rand(n, self._H, device=device) * 2.0
            self._tq_ceil_ema[env_ids] = 0.0
            self._tq_ext_local[env_ids] = 0.0
            self._tq_ext_w[env_ids] = 0.0
            self._tq_ext_hist[env_ids] = 0.0
            self._tq_m_hat_w[env_ids] = 0.0

    def step(self):
        self._step_count += 1
        rs = self.env.simulator.get_robot_state()
        anchor_rot = rs.rigid_body_rot[:, self._anchor_idx]  # [N,4] xyzw
        R = calc_heading_quat(anchor_rot, w_last=True)
        R_inv = calc_heading_quat_inv(anchor_rot, w_last=True)

        if self._const_F is not None:
            # Inference / eval sweep: a fixed world-frame wrench, no sampling, no curriculum.
            F_w = self._const_F
            mag = F_w.norm(dim=-1, keepdim=True)
            self._n_hat_w = F_w / mag.clamp_min(1e-6)
            if self._const_M is not None:
                # WRENCH eval: hold a fixed moment alongside the fixed force. NOT capped by the cone
                # -- the point of the sweep is to ask what the policy tolerates, including wrenches
                # past the training envelope.
                self._tq_m_hat_w = self._const_M / self._const_M.norm(dim=-1, keepdim=True).clamp_min(1e-6)
                self._publish(rs, F_w, R_inv, self._lever_moment(rs, F_w) + self._const_M)
            else:
                self._publish(rs, F_w, R_inv)
            return

        # --- push axis (world), zero on quiet hands
        active = self._active.unsqueeze(-1)  # [N,H,1]
        n_w = self._rot(R, self._dir_local) * active  # [N,H,3]

        # WRENCH: twist axis (world), zero on hands carrying no moment.
        tq_on = self.config.enable_torque
        m_w = self._rot(R, self._tq_dir_local) * self._tq_active.unsqueeze(-1) if tq_on else None

        # --- pose-feasible ceiling, EMA-filtered (FALCON trick 1 + 4)
        f_cone, t_cone = self._force_ceiling(rs, n_w, m_w)
        ceil_raw = f_cone * self.config.force_cone_frac
        ceil_raw = ceil_raw.clamp(self.config.min_ceiling, self.config.abs_max_force)
        a = float(self.config.bound_filter_alpha)
        blended = a * ceil_raw + (1.0 - a) * self._ceil_ema
        # First step after a reset: seed the EMA with the raw value instead of blending from zero.
        self._ceil_ema = torch.where(self._have_ceil > 0.5, blended, ceil_raw)
        if tq_on:
            # Same filter on the ANGULAR cone (the raw Jacobian bound is just as jumpy). Must run
            # before _have_ceil is set, since both channels share that seed flag.
            tq_ceil_raw = (t_cone * self.config.force_cone_frac).clamp(
                self.config.min_torque_ceiling, self.config.abs_max_torque
            )
            tq_blended = a * tq_ceil_raw + (1.0 - a) * self._tq_ceil_ema
            self._tq_ceil_ema = torch.where(self._have_ceil > 0.5, tq_blended, tq_ceil_raw)
        self._have_ceil = torch.ones_like(self._have_ceil)

        # --- triangle sweep with a flattened zero trough (FALCON trick 2)
        # phase_ts advances 2.0 per full cycle; tri = 1 - |mod(ts,2) - 1| starts at 0, peaks at 1
        # mid-cycle and returns to 0 -- so cycle boundaries sit at ZERO force, which is where the
        # direction may be redrawn without a discontinuity.
        cycle_before = torch.floor(self._phase_ts * 0.5)
        self._phase_ts = self._phase_ts + 2.0 / self._period.clamp_min(1.0)
        cycle_after = torch.floor(self._phase_ts * 0.5)
        tri = 1.0 - (torch.remainder(self._phase_ts, 2.0) - 1.0).abs()
        gap = self._gap_frac
        frac = ((tri - gap) / (1.0 - gap).clamp_min(1e-3)).clamp(0.0, 1.0)

        # --- magnitude = ceiling * sweep * per-env curriculum scale (FALCON trick 3)
        mag = self._ceil_ema * frac * self._active * self._scale  # [N,H]

        F_w = mag.unsqueeze(-1) * n_w  # [N,H,3] world

        # --- WRENCH: moment sweep. A COUPLED hand rides the FORCE's triangle, so its wrench ramps
        # and releases as one coherent contact event; an INDEPENDENT hand runs its own clock (own
        # period, phase and zero-trough), which decorrelates |tau| from |F| so the policy cannot
        # infer one channel from the other. Same per-env curriculum scale as the force: one
        # difficulty knob per env, so the whole wrench ramps together.
        M_w = None
        frac_tq = None
        cyc_tq_before = cyc_tq_after = None
        if tq_on:
            cyc_tq_before = torch.floor(self._tq_phase * 0.5)
            self._tq_phase = self._tq_phase + 2.0 / self._tq_period.clamp_min(1.0)
            cyc_tq_after = torch.floor(self._tq_phase * 0.5)
            tri_tq = 1.0 - (torch.remainder(self._tq_phase, 2.0) - 1.0).abs()
            frac_tq = ((tri_tq - self._tq_gap) / (1.0 - self._tq_gap).clamp_min(1e-3)).clamp(0.0, 1.0)
            frac_eff = self._tq_couple * frac + (1.0 - self._tq_couple) * frac_tq
            mag_tq = self._tq_ceil_ema * frac_eff * self._tq_active * self._scale  # [N,H]
            M_w = mag_tq.unsqueeze(-1) * m_w  # [N,H,3] world

        if self.config.resistance_only_when_moving:
            F_w = self._project_resistance(F_w, rs)

        # --- absolute backstop on the summed force over both hands
        if self.config.total_force_max > 0.0:
            tot = F_w.sum(dim=1).norm(dim=-1, keepdim=True)  # [N,1]
            s = (self.config.total_force_max / tot.clamp_min(1e-6)).clamp(max=1.0)
            F_w = F_w * s.unsqueeze(-1)

        M_tot = None
        if tq_on:
            # Absolute backstop on the summed external moment (twin of total_force_max).
            if self.config.total_torque_max > 0.0:
                tot_m = M_w.sum(dim=1).norm(dim=-1, keepdim=True)  # [N,1]
                sm = (self.config.total_torque_max / tot_m.clamp_min(1e-6)).clamp(max=1.0)
                M_w = M_w * sm.unsqueeze(-1)
            # Total moment at the hand origin = commanded external moment + the lever term r x F
            # from the randomized application point, so the COMBINED cone sees the true wrench.
            M_tot = self._lever_moment(rs, F_w) + M_w
            # SHARED effort budget: one min-ratio scale caps force and moment together (see
            # _combined_effort_cap). Near-inert when only one channel is loaded; it bites when both
            # are, and mildly on the force alone wherever the EMA-lagged ceiling has drifted above
            # the instantaneous cone (the cap is computed on the CURRENT pose).
            s_wrench = self._combined_effort_cap(F_w, M_tot).unsqueeze(-1)
            F_w = F_w * s_wrench
            M_tot = M_tot * s_wrench

        # EXTERNAL GATE (dual-mode sharding). Scale the wrench to zero on envs where the exertion
        # branch owns the hands. Applied at the LAST point before publication so the sweep clock,
        # the ceiling EMA and the adaptive curriculum all keep running underneath -- a gated env
        # resumes mid-sweep rather than restarting, and its curriculum scale is not corrupted by
        # episodes it spent in the other mode. See tasks/force_dual/control.py.
        if self.external_gate is not None:
            g = self.external_gate.view(-1, 1, 1)
            F_w = F_w * g
            n_w = n_w * g
            if tq_on:
                M_tot = M_tot * g
                m_w = m_w * g

        self._n_hat_w = n_w
        if tq_on:
            self._tq_m_hat_w = m_w
            self._publish(rs, F_w, R_inv, M_tot)
        else:
            self._publish(rs, F_w, R_inv)

        # --- redraw direction at cycle boundaries. Gated on frac == 0 as well as the boundary: one
        # step past the boundary the raw triangle has already risen to 2/period, so redrawing on the
        # boundary ALONE would flip the push axis at ~2% of the ceiling -- a small but real force
        # discontinuity. The zero-trough (gap_frac_min) is what makes this gate pass every cycle.
        if self.config.resample_dir_each_cycle:
            self._resample_dirs((cycle_after != cycle_before) & (frac <= 1e-6))
            if tq_on:
                # A COUPLED hand's moment is zero exactly when the FORCE's triangle is, so it must
                # redraw on the force's boundary; an independent hand redraws in its own trough.
                b_force = (cycle_after != cycle_before) & (frac <= 1e-6)
                b_tq = (cyc_tq_after != cyc_tq_before) & (frac_tq <= 1e-6)
                self._resample_torque(torch.where(self._tq_couple > 0.5, b_force, b_tq))

        if self._debug and self._step_count % 200 == 0:
            # Average over ACTIVE hands only. A quiet hand has n_w == 0, so its cone divides by the
            # 1e-4 clamp, blows up, and pins its ceiling at abs_max_force -- averaging those in
            # biases `ceil` toward abs_max_force and makes the ceiling look saturated when it is
            # not. This print is the read used to size abs_max_force, so it must exclude them.
            act = self._active > 0.5
            n_act = act.sum().clamp_min(1)
            ceil_act = (self._ceil_ema * act).sum() / n_act
            f_act = (F_w.norm(dim=-1) * act).sum() / n_act
            msg = (
                f"[FORCE_COMP] step={self._step_count} scale={self._scale.mean():.3f} "
                f"ceil={ceil_act:.2f}N |F|={f_act:.2f}N "
                f"active={self._active.mean():.2f} (means over ACTIVE hands)"
            )
            if tq_on:
                act_tq = self._tq_active > 0.5
                n_tq = act_tq.sum().clamp_min(1)
                tceil_act = (self._tq_ceil_ema * act_tq).sum() / n_tq
                m_act = (M_tot.norm(dim=-1) * act_tq).sum() / n_tq
                msg += (
                    f" | tceil={tceil_act:.2f}Nm |M|={m_act:.2f}Nm "
                    f"activeT={self._tq_active.mean():.2f} coupled={self._tq_couple.mean():.2f}"
                )
            print(msg)

    def _project_resistance(self, F_w: Tensor, rs) -> Tensor:
        """Project the HORIZONTAL force onto the direction opposing the root's travel, above
        ``move_speed_threshold``, so a disturbance can never push the robot along its own path
        (FALCON's ``only_apply_resistance_when_walking``). Vertical component untouched."""
        v = rs.rigid_body_vel[:, 0, :2]  # [N,2] root planar velocity
        speed = v.norm(dim=-1, keepdim=True)  # [N,1]
        moving = (speed > self.config.move_speed_threshold).float()
        opp = -v / speed.clamp_min(1e-6)  # [N,2] unit, opposing travel
        fxy = F_w[..., :2]  # [N,H,2]
        # magnitude of the component already along `opp`, re-emitted purely along `opp`
        proj = (fxy * opp.unsqueeze(1)).sum(dim=-1, keepdim=True).abs() * opp.unsqueeze(1)
        m = moving.unsqueeze(1)  # [N,1,1]
        return torch.cat([m * proj + (1.0 - m) * fxy, F_w[..., 2:3]], dim=-1)

    def _lever_moment(self, rs, F_w: Tensor) -> Tensor:
        """Moment produced by applying ``F_w`` at the randomized offset instead of the body origin:
        the equivalent wrench at the origin is ``(F, r_w x F)``, so no positional-force API is
        needed. Zero when ``apply_point_radius`` is 0."""
        if self.config.apply_point_radius <= 0.0:
            return torch.zeros_like(F_w)
        hand_rot = rs.rigid_body_rot[:, self._hand_ids]  # [N,H,4]
        r_w = self._rot(hand_rot, self._r_offset)  # offset in world frame
        return torch.cross(r_w, F_w, dim=-1)

    def _publish(self, rs, F_w: Tensor, R_inv: Tensor, M_tot: Optional[Tensor] = None) -> None:
        """Write the wrench into the simulator and roll the privileged observation histories.

        ``M_tot`` is the TOTAL moment applied at the hand body origin -- the commanded external
        moment PLUS the lever term ``r x F`` -- and is None on the force-only path, where only the
        lever term is applied and no moment is published (so that path stays exactly as it was)."""
        tau_w = self._lever_moment(rs, F_w) if M_tot is None else M_tot
        self._apply_wrench(F_w, tau_w)

        self._F_ext_w = F_w
        self._F_ext_local = self._rot(R_inv, F_w)
        self._F_ext_hist = torch.roll(self._F_ext_hist, 1, dims=1)
        self._F_ext_hist[:, 0] = self._F_ext_local

        if M_tot is not None:
            self._tq_ext_w = M_tot
            self._tq_ext_local = self._rot(R_inv, M_tot)
            self._tq_ext_hist = torch.roll(self._tq_ext_hist, 1, dims=1)
            self._tq_ext_hist[:, 0] = self._tq_ext_local

    @staticmethod
    def _rot(q: Tensor, v: Tensor) -> Tensor:
        """Rotate [N,H,3] vectors by a [N,4] (or [N,H,4]) quaternion, w-last."""
        if q.dim() == 2:
            q = q.unsqueeze(1).expand(-1, v.shape[1], -1)
        flat = quat_rotate(q.reshape(-1, 4), v.reshape(-1, 3), w_last=True)
        return flat.view_as(v)

    # ------------------------------------------------------------------ context
    def populate_context(self, ctx: "EnvContext") -> None:
        ctx.hand_disturbance = HandDisturbanceContext(
            force_ext=self._F_ext_local,
            force_ext_w=self._F_ext_w,
            force_ext_hist=self._F_ext_hist,
            ceiling=self._ceil_ema,
            force_scale=self._scale,
            n_hat_w=self._n_hat_w,
            torque_ext=self._tq_ext_local,
            torque_ext_w=self._tq_ext_w,
            torque_ext_hist=self._tq_ext_hist,
            torque_ceiling=self._tq_ceil_ema,
            m_hat_w=self._tq_m_hat_w,
        )
        # The adaptive scale is the whole difficulty curriculum and it lives ONLY here -- it is not in
        # the checkpoint, so a resume silently restarts it at scale_init. Publishing it as an env extra
        # (auto-reduced to env/disturbance_scale_mean) is the only way to see where the curriculum
        # actually sits, and to notice a resume that dropped it.
        #
        # ``extras`` is created at the top of BaseEnv.step, but populate_context also runs once during
        # __init__ (_initialize_observations primes the obs before any step), so the attribute does not
        # exist yet on that first call. Skip it there rather than seeding one: a dict created here would
        # be discarded by the next step anyway.
        extras = getattr(self.env, "extras", None)
        if extras is not None and self.config.adaptive_scale:
            extras["disturbance_scale"] = self._scale[:, 0]
