# SPDX-License-Identifier: Apache-2.0
"""Hand-force control (Idea 1: hybrid force/position, MOVING anchor for carts/boxes).

Per force window, per hand, a push axis ``n_hat`` is sampled (from the commanded force).
The anchor is the *current* reference hand position ``x_ref_hand(t)`` -- it MOVES with the
tracked motion -- so the virtual contact slides with a cart/box/surface instead of being
pinned in space. A one-sided directional spring resists the hand leading the moving
reference along ``n_hat``:

    p        = clamp( (x_hand - x_ref_hand) . n_hat, 0 )      # lead along the push axis
    F_meas   = K_v * p * n_hat                                # force the hand exerts (world)
    F_ext    = -F_meas                                        # reaction applied to the hand

Because position is masked along ``n_hat`` in the reward and ``x_ref_hand`` advances with
the motion, the force term drives the hand to *follow the moving contact while leading it by
F_cmd/K_v* -> it pushes the cart forward with the commanded force. Perpendicular to n_hat the
hand position-tracks the reference (stays on the handle / surface).

Force is realized as an applied external wrench (IsaacLab ``set_external_force_and_torque``),
so it genuinely loads the whole body; ``F_meas`` is the analytic spring reaction (== the MCC
Jacobian-transpose estimate at equilibrium). No object meshes, no force sensor.

Inference: ``constant_force=True`` holds a fixed ``F_cmd`` and applies NO spring (the real
object supplies the reaction; the deploy runner fills ``F_meas`` from the MCC estimate).
"""

from __future__ import annotations

import math
import os
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, List, Optional, Tuple

import torch
from protomotions.components.pose_lib import quaternion_to_matrix
from protomotions.envs.control.base import ControlComponent, ControlComponentConfig
from protomotions.simulator.base_simulator.config import (
    MarkerConfig,
    MarkerState,
    VisualizationMarkerConfig,
)
from protomotions.utils.rotations import (
    calc_heading_quat,
    calc_heading_quat_inv,
    exp_map_to_quat,
    quat_conjugate,
    quat_from_two_vectors,
    quat_mul,
    quat_rotate,
    quat_to_exp_map,
)
from torch import Tensor

from tasks.force_track.arm_ik import ArmIK
from tasks.force_track.context import HandForceContext
from tasks.force_track.whole_body_ik_pm import WholeBodyForceIKPM

if TYPE_CHECKING:
    from protomotions.envs.base_env.env import BaseEnv
    from protomotions.envs.context_views import EnvContext


@dataclass
class HandForceControlConfig(ControlComponentConfig):
    _target_: str = "tasks.force_track.control.HandForceControl"

    hand_body_names: List[str] = field(default_factory=lambda: ["left_rubber_hand", "right_rubber_hand"])
    # Stance bodies held to the reference (planted) by the whole-body x_priv IK.
    foot_body_names: List[str] = field(default_factory=lambda: ["left_ankle_roll_link", "right_ankle_roll_link"])
    K_v: float = 400.0  # virtual contact stiffness (N/m); fallback + used when randomize_K_v is False
    # Domain-randomize the contact stiffness. The force-per-lead ratio (F = K_v * p) is set
    # by the SERIES stiffness of robot + object, which changes per object -- there is no one
    # right K_v. Sampling it log-uniformly per hand per force window (a) exposes the policy to
    # the full spectrum of objects it will meet, and (b) breaks the fixed lead<->force map so
    # the policy MUST use the measured-force feedback (hand_force_meas history) to hit F_cmd,
    # rather than reading force off its own hand position. Bounds follow SoftMimic's
    # accuracy-feasibility argument: K_min ~ force_accuracy / position_budget, K_max ~
    # force_budget / position_noise (arXiv:2510.17792). Log-uniform (uniform biases high/stiff).
    randomize_K_v: bool = True
    K_v_range: Tuple[float, float] = (40.0, 1000.0)  # log-uniform bounds (N/m)
    # ---- ENDPOINT-STIFFNESS mode (force exertion, endpoint-stiffness-from-joint-gains note). When True,
    # K_v (and C_v when contact_damping) are NO LONGER sampled as an object property: they are ESTIMATED
    # each step from the ARM's own Cartesian impedance at the REFERENCE configuration, projected on the
    # push axis n_hat,
    #     K_v(q) = 1 / (n_hat^T  J Kq^-1 J^T  n_hat)      (from joint stiffness kp)
    #     C_v(q) = 1 / (n_hat^T  J Kd^-1 J^T  n_hat)      (from joint damping  kd; tau = C_v/K_v ~ kd/kp)
    # so the x_priv lead F_cmd/K_v(q) becomes the pose-correct setpoint deflection C_x(q) F_cmd instead of
    # a guessed object compression. The COMMANDED force is additionally capped by the gain-INDEPENDENT
    # torque cone F_max(q,n_hat) = min_i tau_i,max / |(J^T n_hat)_i| (times force_cone_frac) so training
    # never asks for a force the actuators cannot produce (capability check first). The cap is applied to
    # the EFFECTIVE command only (_F_cmd_eff, the x_priv + reward target); the OBSERVED dial (_F_cmd_local)
    # is untouched, so an infeasible dial targets the feasible force rather than an unreachable one.
    # Requires whole_body_x_priv (needs the IK's Jacobian) -- a no-op otherwise. Set randomize_K_v=False
    # with this. Joint kp/kd/effort are read from the robot's control_info at build time, so gain
    # overrides / DR are picked up automatically. Deploy is unaffected (constant_force does not use K_v).
    kv_from_endpoint_stiffness: bool = False
    kv_endpoint_clamp: Tuple[float, float] = (40.0, 400.0)  # N/m; floor+cap on the estimated K_v (singularity guard)
    force_cone_frac: float = 0.7  # gamma: fraction of the torque-cone ceiling F_max(q,n_hat) allowed as F_cmd
    # "x_priv INPUT" mode: publish the joint-space x_priv lead delta_theta = K_q^-1 J^T F_cmd (the
    # endpoint-compliance deflection that produces F_cmd against the servo, eq. 2 of the endpoint-
    # stiffness note) on HandForce.dof_priv_delta, scattered onto the IK-governed arm DOFs. An
    # experiment then ADDS it to the reference DOF target so the mimic goal BECOMES x_priv -- the
    # policy tracks the already-displaced joint target instead of reconstructing the lead internally,
    # while the moving-anchor spring (still relative to x_ref) reads F_meas = F_cmd at the operating
    # point. Uses the SAME Jacobian/gains as the endpoint K_v estimate, so it costs almost nothing and
    # is exactly consistent with the sampled contact stiffness. Requires kv_from_endpoint_stiffness
    # (needs the arm Jacobian); zeros otherwise. Deploy: the runner computes the same delta_theta from
    # the reference pose + dialed F_cmd + joint gains and adds it to the target-pose obs.
    publish_dof_priv_delta: bool = False
    # FULL x_priv GOAL. Off, publish_dof_priv_delta publishes only the ARM joint-space lead, so the
    # reduced-coords mimic goal is x_ref for the legs/torso/anchor and x_priv for the arm only -- a HYBRID
    # goal. On, the WHOLE-BODY IK's full braced configuration is published instead: the joint-space delta
    # ``theta_xpriv - theta_ref`` (ALL DOFs -- waist bend, leg reconfiguration, arm lead) AND the anchor
    # (torso) orientation + height deltas, so the reduced-coords goal BECOMES the full x_priv pose (the
    # yellow-dot config -- CoM/CoP brace and all), not a mix. The current-step brace delta is broadcast
    # over the lookahead horizon (quasi-static); velocities stay at the reference (the brace is slow).
    # Requires whole_body_x_priv + publish_dof_priv_delta. NOTE: makes the goal non-deployable without the
    # IK -- the deploy runner must run the whole-body IK to reproduce the goal. Retrain to take effect.
    publish_full_xpriv_goal: bool = False
    # SERIES-COMPLIANCE compensation for the published delta_theta (the "half-force" fix). The x_priv
    # GOAL is a SETPOINT the arm servo chases; the achieved hand lead is the setpoint lead attenuated by
    # the servo/contact SERIES: lead_achieved = L_setpoint * k_a/(k_a + K_v), with k_a the arm's own
    # endpoint stiffness and K_v the contact stiffness. In ENDPOINT mode the contact stiffness IS set to
    # the arm endpoint stiffness (k_a == K_v), so a naive setpoint lead F_cmd/K_v yields only
    # F_cmd/(2 K_v) of actual lead -> F_meas = F_cmd/2. Scaling the GOAL setpoint by (1 + K_v/k_a) = 2.0
    # makes the hand SETTLE at the equilibrium lead F_cmd/K_v (== the reward's x_priv) so F_meas = F_cmd.
    # Only scales the GOAL (dof_priv_delta); the reward-side x_priv (x_priv_bodies) stays at the true
    # equilibrium lead. 1.0 disables (equilibrium-lead goal; under-shoots by the series factor). The
    # scaled setpoint's Cartesian lead is CAPPED at max_lead (see _apply_endpoint_kv) so the displaced
    # goal stays within the arm's reach / the frozen flow's distribution instead of demanding up to
    # 2*max_lead; past the cap the feedforward saturates and the force reward + residual close the rest.
    dof_priv_delta_scale: float = 2.0
    # Apply the SAME series-compliance factor on the publish_full_xpriv_goal path. Off, the full-goal
    # solve OVERWRITES the (2x-scaled) dof_priv_delta with the raw IK lead ``theta_xpriv - theta_ref``, so
    # the goal collapses to the EQUILIBRIUM lead and the servo/contact series halves the exerted force
    # (F_meas ~= F_cmd/2). On, the ARM-DOF columns of that published delta are scaled by
    # dof_priv_delta_scale -- the goal the actor observes becomes the SETPOINT lead (as on the arm-only
    # dof_priv_delta path) while the reward-side x_priv (x_priv_bodies) and the force-driven torso/leg
    # brace stay at the equilibrium lead: no pos<->force reward conflict, no second IK, brace unchanged.
    # Requires publish_full_xpriv_goal. Retrain to take effect.
    series_comp_full_xpriv_goal: bool = False
    # Length of the per-hand force observation history (newest-first). >1 lets the policy use
    # F_meas as genuine feedback / identify the contact stiffness across steps (SoftMimic uses
    # a short feedforward history rather than an RNN). Matches the feetacc action-history depth.
    obs_history_steps: int = 5
    max_force: float = 30.0  # per-hand force magnitude ceiling (N), curriculum-scalable
    # Magnitude curriculum: ramp the effective max_force from force_curriculum_start*max_force
    # up to max_force over force_curriculum_steps control-steps (0 disables -> full range from
    # step 0). Learning to push at ALL is easier at small forces; growing the ceiling lets the
    # policy master exertion before facing the hard large-force / large-lead regime. The clock
    # is an internal control-step counter (rollout steps accumulate monotonically; eval is off
    # in these experiments); it resets on resume, which only briefly re-eases the curriculum.
    force_curriculum_steps: int = 0
    force_curriculum_start: float = 0.25
    # Stiffness curriculum: linearly grow the UPPER K_v bound from K_v_curriculum_start_hi up to
    # K_v_range[1] over K_v_curriculum_steps control-steps (0 disables -> full K_v_range from step
    # 0). Stiff objects need a tiny, precise lead (p* = F_cmd/K_v) that is buried in tracking noise
    # and impossible to DISCOVER cold; soft objects need a large, easily-explored lead. Starting
    # soft lets the policy learn to push AT ALL (big leads), then progressively face stiffer objects
    # (smaller leads) once it can exploit the measured-force feedback / z_priv. The lower bound stays
    # fixed so soft objects remain in-distribution throughout. Clock is the same control-step counter
    # as the magnitude curriculum (resets on resume -> only briefly re-eases).
    K_v_curriculum_steps: int = 0
    K_v_curriculum_start_hi: float = 150.0
    # Force-reward sigma curriculum (force-centric teacher). The along-axis force reward is
    # exp(-(force_err/sigma_F)^2) with sigma_F = min(K_v*sigma_x, sigma_F_max). Both are ramped
    # LINEARLY over force_sigma_curriculum_steps control-steps (0 -> constant at the *_end targets):
    #   * sigma_x (lead tolerance, m): loose->tight. Start MUST span the largest lead (~max_lead=0.15)
    #     or soft/large-lead force has no gradient at the untrained hand (exp(-(0.15/0.05)^2)~=0);
    #     end ~ the achievable hand precision (~3cm). Don't floor below ~0.02 (starves the reward).
    #   * sigma_F_max (absolute force tolerance, N): starts effectively-off (>= K_v_hi*sigma_x_start,
    #     so it never clamps) and tightens to a real cap so STIFF K_v force is accurate -- without it
    #     sigma_F=K_v*sigma_x grows with K_v (~18N tolerance at K_v=600, big commands "free"). Ramping
    #     the cap in LATE (not a hard cap from step 0) keeps stiff force learnable: a tight cap while
    #     the hand is still far gives a flat zero-gradient force reward. Align steps with the K_v
    #     curriculum so soft+loose coincide early and stiff+tight coincide late.
    force_sigma_curriculum_steps: int = 0
    force_sigma_x_start: float = 0.10
    force_sigma_x_end: float = 0.03
    force_sigma_F_max_start: float = 60.0
    force_sigma_F_max_end: float = 8.0
    force_prob: float = 0.8  # per-hand prob of a nonzero force in a window (or per episode)
    # BIMANUAL two-handed force sampling. By default each hand's magnitude is gated INDEPENDENTLY by
    # force_prob, so a coherent SIMULTANEOUS two-handed event (both hands exerting at once -- a box
    # grasp, a bimanual push, any two-handed manipulation) is only ever sampled by chance, never
    # guaranteed. With probability bimanual_prob (per force window / per episode) the RIGHT hand is
    # coupled to the LEFT so BOTH engage together with a matched magnitude + contact. Each hand KEEPS
    # its OWN independently drawn random push direction -- deliberately NOT constrained to be opposite,
    # so arbitrary relative directions are trained (robustness to any two-handed force combination; an
    # equal-and-opposite box grasp is just one such draw, not enforced). Mixed with the independent draw
    # by 1 - bimanual_prob (so single-hand + uncorrelated forces stay in-distribution). 0.0 disables
    # (fully independent, legacy). Requires exactly two hands; a no-op otherwise. The two hands own
    # DISJOINT arm DOFs, so the endpoint x_priv delta / K_v estimate are computed per hand unchanged --
    # the coupling only correlates the sampled command.
    bimanual_prob: float = 0.0
    # Per-EPISODE force (force-centric teacher). True: sample ONE force (magnitude + direction + K_v)
    # per hand at reset and hold it CONSTANT for the whole episode -- no ramp/hold/gap windowing, no
    # mid-episode resample. Because the force is constant and x_ref is known, x_priv is then a single
    # coherent trajectory (the reference with a fixed anchor-relative lead F_cmd/K_v, following the
    # motion) rather than an intermittently-jumping target -- far more trackable and stable. The
    # design guarantee holds by construction: tracking x_priv (with local_frame_lead=True + the
    # ref-heading offset) makes the spring read F_meas = K_v*(F_cmd/K_v) = F_cmd, so the force reward
    # is automatic reinforcement, not an independent objective. False -> legacy windowed forces.
    per_episode_force: bool = False
    # In per_episode_force mode, if > 0 use this FIXED per-hand magnitude (N) for every active
    # episode instead of sampling (K_v DR still varies the lead F_cmd/K_v); 0 -> sample as usual.
    episode_force_mag: float = 0.0
    # Per-episode force MAGNITUDE range (N): if hi > 0, sample the constant per-episode magnitude
    # uniformly in [lo, hi] (takes precedence over episode_force_mag). This is the user-dialable
    # force range for the WBC/teleop task. Feasibility still caps each draw at K_v * max_lead.
    episode_force_mag_range: Tuple[float, float] = (0.0, 0.0)
    # NO-CONTACT domain randomization (force-centric teacher). Fraction of hands whose commanded
    # force F_cmd is shown in the OBS but which are NOT in contact this episode: the spring is OFF
    # (F_meas = 0), x_priv = x_ref (no lead), and the force reward is gated OFF (don't penalize
    # not-exerting when there is nothing to push). This covers the deployment case where the user
    # dials a force while the robot is in FREE SPACE (walking / approaching) and F_meas stays 0
    # until real contact -- without it the policy would lunge trying to build force against nothing.
    # 0.0 -> every commanded hand is in contact (legacy). Only used when per_episode_force.
    no_contact_prob: float = 0.0
    force_clamp_scale: float = 2.0  # clamp exerted force to force_clamp_scale * max_force
    # Feasibility gate on the sampled command: the required hand lead is p* = F_cmd / K_v, so a
    # soft K_v needs a large lead. Cap the magnitude at K_v * max_lead so p* never exceeds a
    # reachable hand excursion (proxy for SoftMimic's IK-feasibility rejection), and drop
    # sub-noise-floor commands to zero (below min_force there is nothing to sense/control).
    max_lead: float = 0.15  # m, reachable hand lead budget
    min_force: float = 1.0  # N, commands below this are zeroed (sensing/noise floor)
    # Frame in which the hand LEAD (and thus the spring force) is measured. False (default):
    # world frame -- the raw world displacement x_hand - x_ref, which conflates the hand's
    # body-relative lead with the robot's GLOBAL root translation/yaw tracking drift (so a
    # drifting/falling robot spuriously reads large force). True: measure each hand relative
    # to its OWN anchor (robot hand in the robot heading frame, reference hand in the
    # reference heading frame), decoupling the force from global tracking error. Changing
    # this changes the trained dynamics -> a policy must be RETRAINED to match (an existing
    # world-frame checkpoint tested with local_frame_lead=True is off-distribution).
    local_frame_lead: bool = False
    # Two-sided (bilateral) virtual spring. False (default): one-sided contact -- the lead is
    # clamp(lead, 0), so F_meas=0 whenever the hand TRAILS the reference (a real object can only be
    # pushed, not pulled). That leaves a zero-gradient half-space: while the hand trails, F_meas and
    # the force reward are flat, so the policy gets no signal to move toward leading -- force is hard
    # to discover, especially for the small leads at high K_v. True: F_meas = K_v * signed_lead, so
    # when the hand trails the reaction PULLS it toward the lead and force_err = K_v*p - |F_cmd| is
    # continuous/monotonic in the lead -> a gradient toward the equilibrium (p* = F_cmd/K_v > 0) from
    # anywhere. The operating point is identical (leading), so it stays consistent with a one-sided
    # real contact AT the solution; the bilateral part only shapes the trailing transient. Intended
    # for the privileged TEACHER (sim-only). Leaves the one-sided force experiments unchanged.
    two_sided_spring: bool = False
    # ---- CONTACT DAMPING (Kelvin-Voigt: F = K_v*p + C_v*p_dot). Off by default -> the pure spring
    # above (quasi-static), so every existing experiment is unchanged. When on, the moving-anchor
    # contact gains a dashpot IN PARALLEL with the spring: the exerted force also depends on the
    # relative velocity p_dot = d/dt[(x_hand - x_ref).n_hat] (how fast the hand squishes the
    # contact), not just the lead. This makes the force correct while the object/reference is
    # MOVING, not only quasi-statically. Two coupled effects are enabled together (see
    # docs/hand_force_velocity_intuition.html):
    #   * F_meas gains the C_v*p_dot term (step());
    #   * x_priv becomes a force-consistent STATE target: the lead is integrated by a first-order
    #     VIRTUAL REFERENCE MODEL -- a FACET-style command-shaping filter (cf. active-adaptation
    #     Impedance._integrate / reference_dynamics), NOT robot compliance -- driven by the force
    #     command: C_v*e_dot = F_cmd - K_v*e, so e relaxes to F_cmd/K_v with time constant
    #     tau = C_v/K_v. Its rate e_dot gives a DESIRED HAND VELOCITY that the whole-body differential
    #     IK turns into x_priv_vel (a body-velocity tracking target). Tracking (x_priv, x_priv_vel)
    #     makes F_meas = K_v*e + C_v*e_dot = F_cmd throughout the motion (self-consistent by design).
    contact_damping: bool = False
    # C_v is set per hand from a RELAXATION TIME tau = C_v / K_v (s), sampled log-uniformly per force
    # window like K_v. tau (the lead's first-order settling time) scales C_v with the randomized K_v
    # automatically (a stiff contact gets proportionally more damping) and keeps the induced dynamics
    # well-behaved across the whole K_v range. Typical 40-150 ms. Only used when contact_damping.
    contact_tau_range: Tuple[float, float] = (0.04, 0.15)
    # Fixed override for the contact damping C_v (N.s/m). Normally C_v is sampled as tau*K_v per force
    # window; this is only consulted where that sampling never runs -- the constant_force sim test
    # (reset early-returns). 0 there means "derive a representative tau_mid * K_v so a
    # constant_force_via_spring test still exercises the FULL spring+damper" (see __init__); set >0 to
    # pin an exact C_v in that test. No effect during training (per-episode sampling overwrites it).
    C_v: float = 0.0
    # SMOOTH (softplus) one-sided contact for a C1-continuous force (hence reward) landscape. The
    # default one-sided contact clamps the lead at 0 -> a kink at p=0 and a flat zero-gradient
    # half-space while the hand trails; the p_max cap adds a second kink. With the damper those kinks
    # sit inside F_meas (and the force reward). softplus replaces the hard min/max with smooth knees
    # so F_meas is differentiable in the lead everywhere and the value/advantage landscape has no
    # cliff. beta sets the knee sharpness (1/m); larger -> closer to the hard clamp.
    smooth_contact: bool = False
    smooth_contact_beta: float = 120.0  # 1/m; softplus lead-knee width ~ 1/beta ~ 8 mm
    # EMA on the finite-difference relative velocity p_dot (matches the F_meas obs lag). p_dot is
    # measured step-to-step from the lead, which is frame-robust (works in world or local_frame_lead,
    # moving+rotating anchor); the EMA tames the finite-difference noise. 1.0 disables the smoothing.
    damper_vel_ema_alpha: float = 0.3
    # MCC-calibrated corruption of the MEASURED-force OBSERVATION during training (the reward
    # still sees the clean force via force_err). On hardware F_meas is MCC's Jacobian-transpose
    # estimate, which carries a per-episode systematic BIAS (unmodeled joint friction, gravity/
    # mass mismatch), zero-mean NOISE (tau_est + near-singular-Jacobian), and LAG (MCC's torque
    # EMA). Injecting all three forces the policy to treat F_meas as a real (imperfect) sensor
    # rather than a clean oracle. Numbers are placeholders -- measure them from MCC (free-space
    # run for bias/noise; load-cell for lag) and overwrite. lag_alpha=1.0 disables the lag.
    randomize_meas_obs: bool = True
    meas_obs_noise_std: float = 2.0  # N, per-axis per-step Gaussian noise
    meas_obs_bias_std: float = 3.0  # N, per-axis per-episode held bias
    meas_obs_lag_alpha: float = 0.1  # EMA smoothing of the observed force (matches MCC's 0.1)

    ramp_steps: Tuple[int, int] = (10, 30)
    hold_steps: Tuple[int, int] = (30, 90)
    gap_steps: Tuple[int, int] = (20, 60)

    # Force-centric TEACHER only: solve arm IK each step for the privileged whole-body target
    # x_priv (reference with the hands displaced by the required lead F_cmd/K_v along the push
    # axis), exposed as HandForce.x_priv_bodies for the privileged obs + the retargeted tracking
    # reward. Off by default so the latent/action-residual force experiments pay no IK cost.
    compute_x_priv: bool = False
    ik_num_iters: int = 3  # DLS Gauss-Newton iterations (2-3 suffices for lead <= max_lead)
    ik_damping: float = 0.03  # DLS damping lambda (m)
    # WHOLE-BODY x_priv (tasks/force_track/whole_body_ik_pm.py) instead of the arm-only ArmIK:
    # solves the full config (arm + legs + base) so x_priv carries the SoftMimic-style brace --
    # the pushed hand leads by F/K, the CoM leans to balance the reaction (CoP-aware), and the
    # feet stay planted (tracking the reference footfalls). Same DLS optimizer, batched per-env,
    # no QP. Warm-started from the previous step so a few iters suffice. Off -> arm-only (legacy).
    # NOTE: to benefit, the experiment must retarget the leg/torso/base rows (priv_body_ids) too,
    # not just the arm rows -- the control only PRODUCES the whole-body x_priv here.
    whole_body_x_priv: bool = False
    wb_ik_iters: int = 5  # warm-started DLS iters/step (5 matches a full 40-iter solve to ~0.1mm)
    wb_ik_damping: float = 0.05
    # Whole-body-IK HAND ORIENTATION task weight (0.0 = off, legacy position-only hand). On, the hand
    # is pinned to its REFERENCE rotation while its POSITION is displaced by the force lead, so the
    # arm's redundant DOFs (the wrist) stop drifting to whatever the posture term happens to allow --
    # drift that publish_full_xpriv_goal ships as the goal and the retargeted ori reward rewards. See
    # WholeBodyForceIKPM.__init__ for the full rationale; ~0.75 (near w_foot_ori) is the natural scale.
    wb_ik_hand_ori_weight: float = 0.0
    com_shift_max: float = 0.12  # cap the CoM lean target (m) to a sane support region
    # Contact-weighted CoP for the CoM-balance target: weight each foot by whether it is on the
    # ground (from the reference foot height), so in single-support the CoP sits under the STANCE
    # foot (correct) instead of mid-feet. False -> unconditional mid-feet (SoftMimic-identical).
    com_cop_contact_weighted: bool = True
    com_cop_height_thresh: float = 0.05  # foot within this of the lower foot counts as in support
    com_cop_height_scale: float = 0.02
    # SUPPORT-POLYGON BALANCE feasibility cap (only with whole_body_x_priv). The CoM brace and the
    # exerted force are two sides of ONE moment-balance equation: the lean that balances the reaction is
    # ``Delta = moment(F)/(M g)``, and a statically-consistent reference needs that shifted CoM to lie
    # inside the planted feet's support polygon. The legacy radius clamp (``com_shift_max``) bounds only
    # the lean, at a fixed isotropic radius blind to the actual feet, and leaves the force at full
    # magnitude -> when it saturates, x_priv holds the full hand lead F/K_v while the CoM under-leans:
    # an unbalanceable reference the policy is rewarded for tracking. When True, a per-step cap scales the
    # EFFECTIVE command (both hands, since balance couples them) by a single factor ``s`` so ``s*Delta``
    # lands inside the support polygon (contact-weighted convex hull of the in-contact foot soles, eroded
    # by ``com_stability_margin``), reconciling force and lean. The bound is measured from the REFERENCE
    # CoM (locomotion refs are not statically stable), so ``s<1`` only where the force pushes balance past
    # the available margin; a stable double-support brace passes through (``s=1``). Runs AFTER the endpoint
    # torque-cone/reach cap and rescales ``dof_priv_delta`` by the same ``s`` (goal stays consistent).
    # Requires whole_body_x_priv (needs feet + masses); a no-op otherwise. 0.0-cost when off.
    balance_feasibility_cap: bool = False
    com_stability_margin: float = 0.02  # m; uniform erosion of the support polygon (safety inset)
    foot_half_length: float = 0.10  # m; foot sole half-length (fore-aft), oriented by the ref foot yaw
    foot_half_width: float = 0.04  # m; foot sole half-width (lateral)
    # Fore-aft offset of the sole centroid AHEAD of the ankle_roll_link origin (toe-heel asymmetry). The
    # G1 sole contacts run from ~+0.12 m (toe) to ~-0.05 m (heel) about the ankle frame, so the centroid
    # is ~+0.035 m forward and the true half-length ~0.085 m -- NOT symmetric about the ankle. The polygon
    # rectangle is built at ``foot_center + foot_center_offset*fwd`` so the forward/backward support match
    # the real toe/heel reach (0 = centered on the ankle origin, the legacy symmetric model).
    foot_center_offset: float = 0.0
    balance_n_dirs: int = 16  # support-function sample directions K (higher -> tighter polygon approx)
    # Temporal smoothing of the balance scale ``s`` (SYMMETRIC EMA). ``s`` is recomputed each step from the
    # reference pose and swings as the CoM crosses the (moving) support polygon through a stride, so the
    # raw scale is jumpy. A symmetric EMA ``s = alpha*s_raw + (1-alpha)*s_prev`` ramps it in BOTH
    # directions -> F_eff / x_priv / the goal ease instead of stepping. The floor (balance_min_scale)
    # bounds the downside, so smoothing the downward direction too is safe (no risk of collapsing to 0).
    # Time constant ~1/alpha steps; SMALLER alpha = HEAVIER smoothing. 1.0 disables (``s = s_raw``).
    balance_ema_alpha: float = 0.15  # EMA rate; 1.0 = off, smaller = smoother (both directions)
    # COP COUNTERBALANCE (ZMP / minimal-lean CoM target). Off, the balance shift Delta = moment/(Mg) is
    # applied ENTIRELY as a CoM/torso lean (CoP frozen at the foot centroid) -- the torso does 100% of the
    # work, leaning forward even for small forces. On, the reference recognizes that the CoP (ankle/weight
    # shift, the LOWER body) can supply the balancing moment up to its backward support travel: the torso
    # leans only the RESIDUAL shift beyond what the CoP counterbalances (``lean = max(0, |Delta| -
    # cop_rear)``), so small forces need NO lean (upright torso, balanced purely by the CoP) and the lower
    # body counterbalances the upper. The feasibility cap correspondingly uses the ZMP-in-support limit
    # (CoP back + CoM forward = d_rear + d_front) instead of CoM-in-support, so the CoP range is usable.
    # Requires balance_feasibility_cap (shares its polygon); a no-op (full lean) otherwise.
    cop_counterbalance: bool = False
    # Floor on the balance scale s. A walking reference is DYNAMICALLY balanced (the CoM leads the stance
    # during a stride), so a purely quasi-static polygon test drops s (hence F_eff) to 0 through swing --
    # a jumpy, over-aggressive collapse for a modest force the moving gait easily absorbs. This keeps a
    # minimum fraction of the (cone/reach-capped) force through those phases so F_eff degrades smoothly
    # instead of zeroing. Trades a little static conservatism for continuity. 0.0 = legacy (can zero).
    balance_min_scale: float = 0.0
    # UPPER-BODY BRACE (loco-manipulation decoupling) for the whole-body x_priv IK. Off, the CoM-balance
    # shift is free to translate the whole floating base forward, so the LOWER body tilts off the
    # reference gait (a synthetic, less stable lean). On, the LEG hinges and the pelvis are anchored to
    # the reference (red), so the CoM shift is paid for by the UPPER body -- the waist bends toward the
    # push and the arms reach -- while the lower body keeps tracking the reference locomotion. A SOFT
    # bias (weights, not hard locks): a force too large for the upper body alone still lets the lower body
    # yield (graceful whole-body lean), so it degrades rather than breaking. Requires whole_body_x_priv.
    upper_body_brace: bool = False
    brace_leg_posture_weight: float = 0.4  # leg-hinge posture weight (vs w_posture 0.01) -- anchor legs
    brace_base_pos_weight: float = 0.4  # pelvis position anchor (vs w_base_pos 0.004) -- pin the base
    # BRACE-CREDIT (only with whole_body_x_priv + local_frame_lead). The whole-body IK leans the torso
    # (CoM shift ``lean``, capped at com_shift_max) to balance the reaction -- a global-pose shift that
    # rides the hand with it (``hand_target += lean``) so the TORSO-RELATIVE lead (and thus F_meas) does
    # NOT count the lean: the brace only balances, it does not contribute to the exerted force, and the
    # arm must source the whole F_cmd/K_v lead. brace_credit_frac in (0,1] CREDITS a fraction of the
    # brace toward the force instead: the hand rides only ``(1 - frac)*lean`` (so the arm's torso-
    # relative lead is short by ``frac*lean`` along the push axis) and ``frac * (n_hat . lean)`` is
    # added back to the STATIC spring term ``K_v * p`` (one-sided; the feed-forward lean is drift-free
    # and capped at com_shift_max). It is deliberately kept OUT of the damping term ``C_v * p_dot`` --
    # the brace is a quasi-static balance posture, and (a) its rate is not the fast arm-squish the
    # dashpot models, (b) the force-consistent velocity target x_priv_vel does not model the brace rate,
    # and (c) the cached lean lags one control step, so differentiating it would inject a lagged rate
    # error in MOVING scenes (see _brace_credit_along). Net at the operating point: measured lead ==
    # F_cmd/K_v (F_meas = F_cmd), but the ARM does less and the leaned body supplies ``frac*lean`` -- the
    # middle ground between torso-relative (frac=0: brace never counted, drift fully rejected) and
    # world-frame (brace + drift both counted). Because the credit uses the INTENDED (x_priv) lean, not
    # the robot's absolute pose, global root DRIFT is still rejected. 0.0 -> legacy (byte-identical).
    brace_credit_frac: float = 0.0
    # SoftMimic velocity-bounded force ONSET ramp (per_episode_force only). Ramp F_cmd from 0 to
    # F_peak over ramp_duration = F_peak/(K_v * force_v_target), starting at reset (progress_buf=0),
    # so the required hand-lead velocity stays <= force_v_target -- prevents the arm snapping to the
    # full lead in one step. The ramp drives x_priv AND the force-reward target; the OBSERVED F_cmd
    # stays the FINAL command (deploy sees a step command, the policy learns to ramp its own reach).
    force_onset_ramp: bool = False
    force_v_target: float = 0.3  # target hand-lead speed for the onset ramp (m/s)

    # ---- WRENCH exertion (force + TORQUE). Off by default -> pure force, every existing experiment and
    # checkpoint byte-identical. When on, each hand ALSO exerts a commanded MOMENT: the angular twin of
    # the force channel, built on the SAME endpoint-stiffness / x_priv / whole-body-IK machinery.
    #   * K_w(q) = 1/(m_hat^T J_r K_q^-1 J_r^T m_hat)  -- endpoint ANGULAR stiffness from the IK's
    #     rotation Jacobian J_r (already computed and currently discarded). Angular twin of K_v(q).
    #   * The hand-orientation IK task (wb_ik_hand_ori_weight) switches ROLE from pinning the wrist to
    #     the reference (drift suppression) to TRACKING a displaced twist q_ref (x) exp(theta*) --
    #     theta* = tau_cmd/K_w about m_hat, capped at max_ang_lead. So requires wb_ik_hand_ori_weight>0.
    #   * FEASIBILITY IS COUPLED: force and torque share the joint effort budget (tau_joint = J_p^T F +
    #     J_r^T tau), so a SINGLE combined min-ratio scale caps the whole wrench (not two independent
    #     cones -- those double-spend the actuators). Reach caps stay per-channel (excursion is not
    #     shared): ||F||<=K_v*max_lead, ||tau||<=K_w*max_ang_lead. See _apply_endpoint_kv.
    #   * GRASP regime: the angular contact is BILATERAL (a grasped object resists twist both ways),
    #     unlike the one-sided push spring -- no zero-gradient half-space, so no torque-discovery
    #     problem. Non-prehensile (friction-gated) torque is NOT modelled here.
    #   * ANGULAR KELVIN-VOIGT (under contact_damping): tau_meas = K_w * theta + C_w * theta_dot, with
    #     C_w = 1/(m_hat^T J_r Kd^-1 J_r^T m_hat) the endpoint angular damping (twin of C_v). The twist
    #     lead solves the angular ODE C_w theta_dot = tau_cmd - K_w theta online, yielding a twist POSE
    #     and RATE (the rate a differential-IK angular-velocity target). theta is measured in the
    #     TORSO-FULL frame (the brace pitch must divide out -- heading frame would read it as phantom
    #     twist). Reduces to quasi-static tau_cmd/K_w when contact_damping is off.
    # Requires kv_from_endpoint_stiffness + whole_body_x_priv (needs J_r + the hand-ori IK task).
    enable_torque: bool = False
    max_torque: float = 3.0  # per-hand moment ceiling (N.m); windowed samples [0, max_torque]
    # Per-EPISODE moment magnitude range (N.m): sampled like episode_force_mag_range. Feasibility (the
    # combined effort cone + K_w*max_ang_lead reach) caps each draw down per pose.
    episode_torque_mag_range: Tuple[float, float] = (0.0, 0.0)
    max_torque_windowed: float = 3.0  # per-window ceiling in windowed mode (mirrors max_force)
    min_torque: float = 0.3  # N.m; commands below this are zeroed (sensing/noise floor)
    K_w: float = 15.0  # N.m/rad; fallback endpoint angular stiffness (used off the active/endpoint path)
    C_w: float = 1.5  # N.m.s/rad; fallback endpoint angular DAMPING (angular Kelvin-Voigt; when off-path)
    kw_endpoint_clamp: Tuple[float, float] = (3.0, 60.0)  # N.m/rad; floor+cap on the estimated K_w
    max_ang_lead: float = 0.30  # rad; reachable hand TWIST budget (angular analogue of max_lead)
    torque_clamp_scale: float = 2.0  # clamp exerted moment to torque_clamp_scale * max_torque
    # Per-hand prob a torque command is coupled to the SAME hand's force command (both engage together).
    # 1.0 -> whenever a hand has a force it also gets a moment; 0.0 -> torque sampled independently.
    torque_couple_prob: float = 1.0

    constant_force: bool = False
    constant_force_xyz: Tuple[float, float, float] = (0.0, 0.0, 0.0)
    # WRENCH: fixed per-hand MOMENT dial (N.m, torso frame) for the constant_force inference test, the
    # angular twin of constant_force_xyz. Held for every hand; realized through the same virtual contact
    # as the force dial under constant_force_via_spring (the robot must TWIST to build it). 0 -> force-only
    # test (byte-identical to a force checkpoint). Only consulted when enable_torque is on.
    constant_torque_xyz: Tuple[float, float, float] = (0.0, 0.0, 0.0)
    # Sim test only: when constant_force is on, apply the fixed command as a REAL external
    # wrench on the hands (IsaacLab set_external_force_and_torque / MuJoCo data.xfrc_applied)
    # so the body is genuinely loaded and F_meas == F_cmd. Leave False for real deploy, where
    # the physical object supplies the reaction and the deploy runner fills F_meas (MCC).
    constant_force_apply_wrench: bool = False
    # Sim test only: when constant_force is on, realize the FIXED command through the SAME
    # moving-anchor virtual spring used in training (instead of an imposed wrench), with NO
    # ramp/hold/gap windowing. The robot must position its hands to lead the reference by
    # p* = F_cmd / K_v to build the force, and F_meas is the true spring reaction (closed
    # loop) -- the faithful "can it exert F_cmd" test. Uses the configured K_v (set
    # randomize_K_v=False; K_v high enough that F_cmd is feasible, i.e. K_v * max_lead >=
    # |F_cmd|). Mutually exclusive with constant_force_apply_wrench (via_spring wins).
    constant_force_via_spring: bool = False


class HandForceControl(ControlComponent):
    config: HandForceControlConfig

    def __init__(self, config: HandForceControlConfig, env: "BaseEnv"):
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
        self._K_v = float(config.K_v)
        self._T = int(config.obs_history_steps)
        # Per-hand contact stiffness (N/m). Fixed at K_v unless randomize_K_v, in which case
        # it is resampled log-uniformly per hand per force window in _resample; p_max scales
        # with 1/K_v so the exerted force still saturates at force_clamp_scale * max_force.
        self._K_v_env = torch.full((n, self._H), self._K_v, device=device)
        # WRENCH: per-hand endpoint angular stiffness (N.m/rad). Fixed at K_w unless enable_torque, in
        # which case _apply_endpoint_kv overwrites it from the arm rotation Jacobian each step.
        self._K_w_env = torch.full((n, self._H), float(config.K_w), device=device)
        # WRENCH: per-hand endpoint angular DAMPING (N.m.s/rad). Angular twin of C_v; from the arm
        # rotation Jacobian each step under contact_damping, else the fallback. Angular Kelvin-Voigt.
        self._C_w_env = torch.full((n, self._H), float(config.C_w), device=device)
        lo, hi = config.K_v_range
        self._logK_lo = math.log(max(float(lo), 1e-6))
        self._logK_hi = math.log(max(float(hi), float(lo) + 1e-6))
        # Curriculum start for the UPPER log-K bound (clamped into [lo, hi]); ramps up to _logK_hi.
        _start_hi = min(max(float(config.K_v_curriculum_start_hi), float(lo) + 1e-6), float(hi))
        self._logK_start_hi = math.log(_start_hi)

        # ---- CONTACT DAMPING state (Kelvin-Voigt). All no-ops when contact_damping is False.
        # Per-hand damping C_v = tau * K_v: during TRAINING _resample samples it per episode. For paths
        # where _resample never runs (the constant_force sim test -- reset early-returns), fall back to a
        # fixed C_v: the explicit config.C_v if set (>0), else a representative tau_mid * K_v from the
        # sampled band -- so a constant_force_via_spring test exercises the FULL spring+damper instead of
        # a pure spring. getattr guards a checkpoint whose baked config predates the C_v field. Training
        # overwrites this per episode, so the fallback is inert there.
        _cfg_cv = float(getattr(config, "C_v", 0.0))
        if config.contact_damping and _cfg_cv <= 0.0:
            _tau_lo = max(float(config.contact_tau_range[0]), 1e-4)
            _tau_hi = max(float(config.contact_tau_range[1]), _tau_lo + 1e-4)
            _cfg_cv = math.sqrt(_tau_lo * _tau_hi) * self._K_v  # tau_mid * K_v (K_v = fixed fallback)
        self._C_v_env = torch.full((n, self._H), _cfg_cv, device=device)
        self._logtau_lo = math.log(max(float(config.contact_tau_range[0]), 1e-4))
        self._logtau_hi = math.log(max(float(config.contact_tau_range[1]), float(config.contact_tau_range[0]) + 1e-4))
        # Finite-difference relative-velocity (p_dot) state: previous signed lead + EMA of its rate.
        self._p_prev = torch.zeros(n, self._H, device=device)
        self._pdot_ema = torch.zeros(n, self._H, device=device)
        self._have_p_prev = torch.zeros(n, self._H, device=device)  # 0 until the first lead is seen
        # Virtual-reference-model lead vector e (world/ref-heading frame): x_priv hand = x_ref hand + e.
        # A FACET-style command filter integrates e toward the equilibrium F_cmd/K_v with time constant
        # tau (not robot compliance); equals F_cmd/K_v exactly when damping is off. Its rate e_dot is
        # the DESIRED lead velocity fed to the differential IK.
        self._e_lead = torch.zeros(n, self._H, 3, device=device)
        # Last whole-body-IK CoM brace lean [N,3] (raw frame), cached by _solve_whole_body for the
        # brace-credit measurement (which runs one step earlier than _update_x_priv). Zero -> no credit.
        self._brace_com_w = torch.zeros(n, 3, device=device)

        # Per-hand command / measurement buffers (torso-yaw frame unless _w suffix).
        self._F_dir_local = torch.zeros(n, self._H, 3, device=device)  # unit push dir
        self._F_mag = torch.zeros(n, self._H, device=device)  # target magnitude
        self._F_cmd_local = torch.zeros(n, self._H, 3, device=device)  # OBSERVED command (final)
        # EFFECTIVE command driving x_priv + the force-reward target. Equals _F_cmd_local except
        # under the per-episode onset ramp, where it ramps 0 -> _F_cmd_local (obs stays final).
        self._F_cmd_eff = torch.zeros(n, self._H, 3, device=device)
        self._F_meas_local = torch.zeros(n, self._H, 3, device=device)  # exerted (obs)
        self._n_hat_w = torch.zeros(n, self._H, 3, device=device)  # push axis (world, reward)
        # External per-env gate in [0,1], set by tasks.force_dual.control.TaskModeControl when this
        # component shares an env with the compensation branch. None -> always live (normal RL runs).
        # Held as a REFERENCE to the owner's tensor, so step order between components is irrelevant.
        self.external_gate: Optional[Tensor] = None
        self._force_err = torch.zeros(n, self._H, device=device)  # signed err along n_hat
        # WRENCH torque buffers (all zero unless enable_torque), torso-FULL frame unless _w suffix.
        self._T_dir_local = torch.zeros(n, self._H, 3, device=device)  # unit moment axis m_hat (torso)
        self._T_mag = torch.zeros(n, self._H, device=device)  # target moment magnitude
        self._T_cmd_local = torch.zeros(n, self._H, 3, device=device)  # OBSERVED moment command (final)
        self._T_cmd_eff = torch.zeros(n, self._H, 3, device=device)  # EFFECTIVE (capped) moment -> x_priv/reward
        self._T_meas_local = torch.zeros(n, self._H, 3, device=device)  # exerted moment (obs, torso)
        self._m_hat_w = torch.zeros(n, self._H, 3, device=device)  # moment axis (world)
        self._torque_err = torch.zeros(n, self._H, device=device)  # signed err along m_hat
        # Angular virtual-reference-model twist lead e_ang (world rotation vector): x_priv hand rot =
        # q_ref_hand (x) exp(e_ang). Angular twin of _e_lead. Finite-difference state for the MEASURED
        # angular rate (Kelvin-Voigt damping term in the exerted moment). All zero unless enable_torque.
        self._e_ang = torch.zeros(n, self._H, 3, device=device)
        self._theta_prev = torch.zeros(n, self._H, device=device)  # previous measured signed twist
        self._thetadot_ema = torch.zeros(n, self._H, device=device)  # EMA of the finite-diff twist rate
        self._have_theta_prev = torch.zeros(n, self._H, device=device)  # 0 until the first twist is seen
        # Per-hand contact flag (1 = in contact -> spring on, force rewarded; 0 = free space ->
        # spring off, F_meas=0, x_priv=x_ref, force reward gated). Sampled per episode when
        # no_contact_prob > 0; otherwise always 1. Never resampled under constant_force (inference).
        self._contact = torch.ones(n, self._H, device=device)

        # Rolling per-hand force obs history (newest at index 0), torso-yaw frame. Fed to the
        # actor+critic as hand_force_cmd / hand_force_meas so the policy can use the measured
        # force as feedback across steps rather than inferring it from its own hand position.
        self._F_cmd_hist = torch.zeros(n, self._T, self._H, 3, device=device)
        self._F_meas_hist = torch.zeros(n, self._T, self._H, 3, device=device)

        # MCC-corruption state for the measured-force OBSERVATION (training only): a per-episode
        # held bias and the running EMA-lag state. Reward force_err stays clean (see step()).
        self._F_meas_bias = torch.zeros(n, self._H, 3, device=device)
        self._F_meas_lag = torch.zeros(n, self._H, 3, device=device)

        # Window schedule (env steps).
        self._win_start = torch.zeros(n, device=device)
        self._ramp = torch.ones(n, device=device)
        self._hold = torch.ones(n, device=device)
        self._gap = torch.ones(n, device=device)

        self._il_body_ids = None  # IsaacLab body ids (resolved lazily)
        self._il_is_global = None  # does the IsaacLab rig accept is_global? (probed once; see _apply_force)
        self._mj_body_ids = None  # MuJoCo body ids (resolved lazily)
        self._global_step = 0  # control-step counter for the magnitude curriculum

        # Privileged whole-body target (world), filled by _update_x_priv when compute_x_priv is on.
        self._x_priv_bodies = None  # positions [N,Nb,3]
        self._x_priv_rot = None  # orientations [N,Nb,4] (w-last), for the retargeted ori reward
        self._x_priv_vel = None  # linear velocities [N,Nb,3] (whole-body differential IK; damped teacher)
        self._x_priv_ang_vel = None  # angular velocities [N,Nb,3] (wrench + angular damping teacher)
        self._x_ref_hand = None  # debug: last reference hand pos
        self._x_ref_bodies_aligned = None  # all reference body positions in the aligned (sim) frame (viz)
        self._x_priv_target = None  # debug: last IK target (ref hand + lead offset)
        self._dbg_lead = None  # debug: robot's achieved anchor-relative spring lead p [N,H]
        self._arm_ik = None
        self._wb_ik = None
        self._wb_seed_theta = None  # per-env warm-start hinge angles [N,H_hinge]; NaN rows re-seed
        self._foot_ids = None
        # env control timestep (for the onset ramp: ramp_frames = ramp_duration / dt).
        self._dt = float(getattr(self.env, "dt", 0.0) or getattr(self.env, "control_dt", 0.02))
        if config.compute_x_priv and config.whole_body_x_priv:
            masses = self._body_masses(body_names)  # [Nb] in kinematic body order
            self._wb_ik = WholeBodyForceIKPM(
                self.env.robot_config,
                masses,
                hand_body_names=config.hand_body_names,
                foot_body_names=config.foot_body_names,
                device=device,
                num_iters=config.wb_ik_iters,
                damping=config.wb_ik_damping,
                com_shift_max=config.com_shift_max,
                w_hand_ori=config.wb_ik_hand_ori_weight,
                # Upper-body brace: anchor legs + pelvis to the reference so the CoM shift routes through
                # the waist/arms, not a base translation that tilts the lower body off the reference gait.
                w_base_pos=(config.brace_base_pos_weight if config.upper_body_brace else 0.004),
                leg_posture_weight=(config.brace_leg_posture_weight if config.upper_body_brace else None),
            )
            self._foot_ids = torch.tensor(self._wb_ik.foot_ids, device=device, dtype=torch.long)
            self._wb_seed_theta = torch.full((n, self._wb_ik.H), float("nan"), device=device)
        elif config.compute_x_priv:
            self._arm_ik = ArmIK(
                self.env.robot_config,
                config.hand_body_names,
                anchor_body_name=self.env.robot_config.anchor_body_name,
                device=device,
                num_iters=config.ik_num_iters,
                damping=config.ik_damping,
            )

        # ENDPOINT-STIFFNESS mode: precompute per-hand arm-DOF columns (into the whole-body IK's body
        # Jacobian) and the joint kp/kd/effort read from control_info, so K_v(q)/C_v(q)/F_max(q,n_hat)
        # can be evaluated each step. Only available when the whole-body IK (hence its Jacobian) is on.
        self._arm_cols = None  # list[LongTensor] per hand: Jacobian columns of that hand's arm DOFs
        self._arm_invkp = None  # list[Tensor] per hand: 1/kp for those DOFs
        self._arm_invkd = None  # list[Tensor] per hand: 1/kd for those DOFs
        self._arm_tau = None  # list[Tensor] per hand: effort limits for those DOFs
        self._F_max_cone = None  # last per-hand torque-cone ceiling [N,H] (debug)
        # Joint-space x_priv lead delta_theta [N,Ndof] (endpoint "x_priv input" mode). Populated per
        # step by _apply_endpoint_kv when publish_dof_priv_delta is on; zeros otherwise (published
        # unconditionally on the context so a consumer sees a well-formed key -- no-op when unused).
        self._n_dof = len(self.env.robot_config.kinematic_info.dof_names)
        self._dof_priv_delta = torch.zeros(n, self._n_dof, device=device)
        # d(n_hat^T F_h)/d(action) at the current pose, scattered onto the full DOF axis: the
        # LINEARIZED action -> along-axis hand-force map. Filled by _apply_endpoint_kv (zeros
        # otherwise). Nothing in this task's own RL reads it; it is the metric of the dual-force
        # student's force-space BC loss (tasks/force_dual), which measures the action residual in
        # newtons instead of radians. Published unconditionally so the key is always well-formed.
        self._g_force_row = torch.zeros(n, self._H, self._n_dof, device=device)
        # SUPPORT-POLYGON balance cap state (no-ops when balance_feasibility_cap is off).
        self._balance_dirs = None  # [K,2] fixed support-function sample directions (lazy)
        self._balance_s = None  # [N] last applied (EMA-smoothed) shared force scale (debug)
        self._balance_dbound = None  # [N] last ray distance to the support boundary (debug)
        # Symmetric-EMA state for the balance scale. Init to 1.0 (full force) so the cap ramps in softly
        # from a reset rather than stepping to the instantaneous feasible fraction.
        self._balance_s_ema = torch.ones(n, device=device)
        self._cop_rear = None  # [N] backward CoP support travel along the balance dir (cop_counterbalance)
        # FULL x_priv GOAL: current-step anchor (torso) deltas from x_ref -> x_priv, broadcast over the
        # obs horizon so the reduced-coords goal is the full braced pose. None until _solve_whole_body.
        self._xpriv_anchor_rot_delta = None  # [N,4] xyzw torso-local bend R (x_priv = ref * R)
        self._xpriv_anchor_pos_delta = None  # [N,3] torso position shift (raw frame; height uses z)
        self._hf_debug = bool(os.environ.get("HAND_FORCE_DEBUG"))  # gate the env-0 goal-check GPU sync
        self._dbg_goal_dof = self._dbg_goal_bend_deg = self._dbg_goal_err_deg = None  # [goal] telemetry
        self._dbg_d_front = self._dbg_d_rear = self._dbg_com_foot = None  # [balance] polygon diagnostics
        if config.kv_from_endpoint_stiffness and self._wb_ik is not None:
            self._build_endpoint_maps(device)

        if config.constant_force:
            const = torch.tensor(config.constant_force_xyz, device=device, dtype=torch.float)
            self._F_cmd_local[:] = const.view(1, 1, 3)
            self._F_cmd_eff[:] = const.view(1, 1, 3)  # x_priv/reward target == obs at inference
            self._F_cmd_hist[:] = const.view(1, 1, 1, 3)
            # WRENCH: constant MOMENT dial (angular twin). Seeds the torso-frame command so the via-spring
            # test twists to build tau_cmd. Zero unless enable_torque + a nonzero constant_torque_xyz.
            if config.enable_torque:
                ct = torch.tensor(config.constant_torque_xyz, device=device, dtype=torch.float)
                self._T_cmd_local[:] = ct.view(1, 1, 3)
                self._T_cmd_eff[:] = ct.view(1, 1, 3)

    # ------------------------------------------------------------------ helpers
    def _body_masses(self, body_names) -> "list[float]":
        """Per-body inertial mass in kinematic body order, parsed straight from the robot MJCF
        ``<body><inertial mass=...>`` with ElementTree -- NO mujoco compile and NO file writing, so
        it is robust in a read-only image (unlike loading the model, which needs the meshes and a
        writable dir). Bodies with no ``<inertial>`` (massless frames) get 0. Only runs when
        whole_body_x_priv is on."""
        import os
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

    def _build_endpoint_maps(self, device) -> None:
        """Per hand, resolve the arm DOFs to (Jacobian column, 1/kp, 1/kd, tau_max) for the endpoint
        impedance / force-cone estimate. The whole-body IK stacks its generalized DOFs as
        ``[base_trans(3), base_rot(3), hinge_0..hinge_{H-1}]`` and hinge ``h`` == DOF ``h`` (single-hinge
        joints), so the Jacobian column of DOF ``i`` is ``6 + i``. Arm DOFs = this hand's side
        {shoulder, elbow, wrist}. Gains/effort come from the robot's resolved ``control_info`` (so any
        gain override / DR is reflected). Only the ARM joints enter -- the floating base has no servo."""
        kin = self.env.robot_config.kinematic_info
        dof_names = list(kin.dof_names)
        control_info = getattr(self.env.robot_config.control, "control_info", {}) or {}
        arm_keys = ("shoulder", "elbow", "wrist")
        self._arm_cols, self._arm_invkp, self._arm_invkd, self._arm_tau = [], [], [], []
        for hb in self.config.hand_body_names:
            side = "left" if hb.startswith("left") else "right"
            cols, kp, kd, tau = [], [], [], []
            for i, dn in enumerate(dof_names):
                if not dn.startswith(side) or not any(k in dn for k in arm_keys):
                    continue
                ci = control_info.get(dn)
                if ci is None:
                    continue
                cols.append(6 + i)  # IK hinge index == DOF index -> body-Jacobian column 6 + i
                kp.append(float(ci.stiffness))
                kd.append(float(ci.damping))
                tau.append(float(ci.effort_limit))
            self._arm_cols.append(torch.tensor(cols, dtype=torch.long, device=device))
            self._arm_invkp.append(1.0 / torch.tensor(kp, device=device).clamp_min(1e-6))
            self._arm_invkd.append(1.0 / torch.tensor(kd, device=device).clamp_min(1e-6))
            self._arm_tau.append(torch.tensor(tau, device=device))

    def _endpoint_impedance(self, ref, n_w: Tensor, m_w: Optional[Tensor] = None):
        """Per-hand endpoint impedance + torque-cone force ceiling at the REFERENCE config, projected on
        the push axis ``n_w`` [N,H,3]. Returns (K_v, C_v, F_max, gdir[, K_w, gdir_rot]):

            K_v   = 1 / (n_hat^T  J Kq^-1 J^T  n_hat)      endpoint stiffness from kp (clamped)      [N,H]
            C_v   = 1 / (n_hat^T  J Kd^-1 J^T  n_hat)      endpoint damping   from kd (tau = C_v/K_v ~ kd/kp) [N,H]
            F_max = min_i tau_i,max / |(J^T n_hat)_i|      gain-independent torque cone along n_hat   [N,H]
            gdir  = list_H of  Kq^-1 (J^T n_hat)           per-UNIT-force arm-joint deflection along n_hat
                                                            [N,n_arm]; scaled by |F_cmd| gives delta_theta.

        The Jacobian is the whole-body IK's analytic body Jacobian evaluated at the reference body poses
        (translation-invariant; only the reference rotations matter), sliced to this hand's arm columns.
        Inactive hands (n_hat ~ 0) fall back to the config K_v / previous C_v / an unbinding ceiling and
        a zero ``gdir`` (no lead).

        WRENCH (``m_w`` given): ALSO return per-hand endpoint ANGULAR stiffness
        ``K_w = 1/(m_hat^T J_r K_q^-1 J_r^T m_hat)`` (clamped), angular DAMPING
        ``C_w = 1/(m_hat^T J_r K_d^-1 J_r^T m_hat)`` (the rotational twins of K_v / C_v), and the
        per-UNIT-moment arm-joint deflection ``gdir_rot = K_q^-1 (J_r^T m_hat)`` [N,n_arm]. ``J_r`` is the
        IK's ROTATION Jacobian, already computed here and previously discarded. Returns a 7-tuple then;
        a 4-tuple when ``m_w`` is None (force-only, byte-identical)."""
        with torch.no_grad():
            pos = ref.rigid_body_pos  # [N,Nb,3]
            rot = quaternion_to_matrix(ref.rigid_body_rot[..., [3, 0, 1, 2]].reshape(-1, 4), w_last=False).reshape(
                pos.shape[0], pos.shape[1], 3, 3
            )  # xyzw -> wxyz -> [N,Nb,3,3]
            # Reuse the IK's analytic body Jacobians. J_r (rotation) was dropped before; keep it for the
            # angular impedance / torque cone when the wrench channel is on.
            jp, jr = self._wb_ik._body_jacobians(pos, rot)  # noqa: SLF001
            n_env = pos.shape[0]
            kv = torch.empty(n_env, self._H, device=pos.device)
            cv = torch.empty(n_env, self._H, device=pos.device)
            fcone = torch.empty(n_env, self._H, device=pos.device)
            gdir: "list[Tensor]" = []
            want_ang = m_w is not None
            kw = torch.empty(n_env, self._H, device=pos.device) if want_ang else None
            cw = torch.empty(n_env, self._H, device=pos.device) if want_ang else None
            gdir_rot: "list[Tensor]" = [] if want_ang else None
            for h in range(self._H):
                cols = self._arm_cols[h]
                jh = jp[:, int(self._hand_ids[h])][:, :, cols]  # [N,3,n_arm] position Jacobian
                n = n_w[:, h]  # [N,3]
                cx = torch.einsum("bij,j,bkj->bik", jh, self._arm_invkp[h], jh)  # [N,3,3]
                cd = torch.einsum("bij,j,bkj->bik", jh, self._arm_invkd[h], jh)
                qx = torch.einsum("bi,bij,bj->b", n, cx, n).clamp_min(1e-9)
                qd = torch.einsum("bi,bij,bj->b", n, cd, n).clamp_min(1e-9)
                k = (1.0 / qx).clamp(self.config.kv_endpoint_clamp[0], self.config.kv_endpoint_clamp[1])
                c = 1.0 / qd
                jtn = torch.einsum("bij,bi->bj", jh, n)  # SIGNED J_p^T n_hat [N,n_arm]
                fc = (self._arm_tau[h] / jtn.abs().clamp_min(1e-9)).min(dim=-1).values  # [N]
                act = n.norm(dim=-1) > 1e-6
                kv[:, h] = torch.where(act, k, torch.full_like(k, self._K_v))
                cv[:, h] = torch.where(act, c, self._C_v_env[:, h])
                fcone[:, h] = torch.where(act, fc, torch.full_like(fc, 1e6))
                # per-unit-force arm-joint deflection Kq^-1 J_p^T n_hat (n_hat already active-masked -> 0
                # on inactive hands, so delta_theta vanishes there).
                gdir.append(self._arm_invkp[h] * jtn)  # [N,n_arm]
                if want_ang:
                    jrh = jr[:, int(self._hand_ids[h])][:, :, cols]  # [N,3,n_arm] rotation Jacobian
                    m = m_w[:, h]  # [N,3]
                    # Angular endpoint STIFFNESS from joint stiffness (kp) and DAMPING from joint damping
                    # (kd): the exact rotational twins of K_v / C_v -- K_w = 1/(m^T J_r Kq^-1 J_r^T m),
                    # C_w = 1/(m^T J_r Kd^-1 J_r^T m).
                    crr = torch.einsum("bij,j,bkj->bik", jrh, self._arm_invkp[h], jrh)  # [N,3,3] ang compliance (kp)
                    crd = torch.einsum("bij,j,bkj->bik", jrh, self._arm_invkd[h], jrh)  # [N,3,3] ang compliance (kd)
                    qr = torch.einsum("bi,bij,bj->b", m, crr, m).clamp_min(1e-9)
                    qrd = torch.einsum("bi,bij,bj->b", m, crd, m).clamp_min(1e-9)
                    kwv = (1.0 / qr).clamp(self.config.kw_endpoint_clamp[0], self.config.kw_endpoint_clamp[1])
                    cwv = 1.0 / qrd
                    jtm = torch.einsum("bij,bi->bj", jrh, m)  # SIGNED J_r^T m_hat [N,n_arm]
                    act_m = m.norm(dim=-1) > 1e-6
                    kw[:, h] = torch.where(act_m, kwv, torch.full_like(kwv, float(self.config.K_w)))
                    cw[:, h] = torch.where(act_m, cwv, self._C_w_env[:, h])
                    gdir_rot.append(self._arm_invkp[h] * jtm)  # Kq^-1 J_r^T m_hat [N,n_arm]
            if want_ang:
                return kv, cv, fcone, gdir, kw, gdir_rot, cw
            return kv, cv, fcone, gdir

    def _apply_endpoint_kv(self, ref, active: Tensor) -> None:
        """ENDPOINT-STIFFNESS mode: set K_v(q)/C_v(q) from the arm Jacobian at the reference config and
        cap the EFFECTIVE command by the torque cone + command range (pose-aware feasibility). The push
        axis is the REFERENCE heading (the frame x_priv is built in). No-op when off / no whole-body IK.
        ``active`` is the per-hand [N,H,1] mask (nonzero command)."""
        if not self.config.kv_from_endpoint_stiffness or self._wb_ik is None:
            return
        ref_anchor_rot = ref.rigid_body_rot[:, self._anchor_idx]  # [N,4]
        n_ref_w = self._rot(calc_heading_quat(ref_anchor_rot, w_last=True), self._F_dir_local) * active
        gdir_rot = None
        if self.config.enable_torque:
            # Moment axis in WORLD via the FULL reference anchor rotation (not heading): the brace pitch
            # must be carried consistently between the twist target and the measurement (see step()).
            active_m = (self._T_cmd_eff.norm(dim=-1, keepdim=True) > 1e-4).float()  # [N,H,1]
            m_ref_w = self._rot(ref_anchor_rot, self._T_dir_local) * active_m
            kv_q, cv_q, fcone, gdir, kw_q, gdir_rot, cw_q = self._endpoint_impedance(ref, n_ref_w, m_ref_w)
            self._K_w_env = kw_q
            if self.config.contact_damping:
                self._C_w_env = cw_q  # angular Kelvin-Voigt damping from the endpoint estimate
        else:
            kv_q, cv_q, fcone, gdir = self._endpoint_impedance(ref, n_ref_w)
        self._K_v_env = kv_q
        if self.config.contact_damping:
            self._C_v_env = cv_q
        self._F_max_cone = fcone
        if not self.config.enable_torque:
            # FORCE-ONLY (legacy, byte-identical): torque cone (gamma * F_max) AND command range
            # (K_v * max_lead). Scale the effective command per hand so it never exceeds either; the
            # observed dial (_F_cmd_local) is untouched.
            cap = torch.minimum(fcone * self.config.force_cone_frac, kv_q * self.config.max_lead)  # [N,H]
            cur = self._F_cmd_eff.norm(dim=-1, keepdim=True)  # [N,H,1]
            self._F_cmd_eff = self._F_cmd_eff * (cap.unsqueeze(-1) / cur.clamp_min(1e-6)).clamp(max=1.0)
        else:
            # WRENCH feasibility. (1) Per-channel REACH caps -- excursion is NOT shared, so force and
            # torque get independent reach bounds (||F||<=K_v*max_lead, ||tau||<=K_w*max_ang_lead).
            f_reach = kv_q * self.config.max_lead  # [N,H]
            t_reach = self._K_w_env * self.config.max_ang_lead  # [N,H]
            fcur = self._F_cmd_eff.norm(dim=-1, keepdim=True)  # [N,H,1]
            tcur = self._T_cmd_eff.norm(dim=-1, keepdim=True)
            self._F_cmd_eff = self._F_cmd_eff * (f_reach.unsqueeze(-1) / fcur.clamp_min(1e-6)).clamp(max=1.0)
            self._T_cmd_eff = self._T_cmd_eff * (t_reach.unsqueeze(-1) / tcur.clamp_min(1e-6)).clamp(max=1.0)
            # (2) COMBINED EFFORT cap -- force and torque SHARE the joint actuators, so ONE scale per hand
            # bounds BOTH. The joint torque produced by the (reach-capped) wrench is
            # tau_joint = J_p^T F + J_r^T tau = |F|*(J_p^T n_hat) + |tau|*(J_r^T m_hat); a single min-ratio
            # over it keeps every joint inside its effort limit. Two independent cones would double-spend
            # the same actuators and admit infeasible wrenches (see wrench_exertion_formulation.html).
            fmag = self._F_cmd_eff.norm(dim=-1)  # [N,H]
            tmag = self._T_cmd_eff.norm(dim=-1)  # [N,H]
            s = torch.ones_like(fmag)
            for h in range(self._H):
                kp_h = 1.0 / self._arm_invkp[h]  # [n_arm]
                jtn = gdir[h] * kp_h  # J_p^T n_hat (recovered from gdir = Kq^-1 J_p^T n_hat) [N,n_arm]
                jtm = gdir_rot[h] * kp_h  # J_r^T m_hat [N,n_arm]
                tj = jtn * fmag[:, h : h + 1] + jtm * tmag[:, h : h + 1]  # combined per-joint torque [N,n_arm]
                s_cone = (self._arm_tau[h] / tj.abs().clamp_min(1e-9)).min(dim=-1).values  # [N]
                s[:, h] = (self.config.force_cone_frac * s_cone).clamp(max=1.0)
            self._F_cmd_eff = self._F_cmd_eff * s.unsqueeze(-1)
            self._T_cmd_eff = self._T_cmd_eff * s.unsqueeze(-1)

        # "x_priv INPUT" mode: joint-space lead delta_theta = Kq^-1 J^T F_cmd, scattered onto the arm
        # DOFs, from the FINAL (capped) per-hand command magnitude along n_hat. gdir[h] = Kq^-1 J^T n_hat
        # (per unit force); |F_cmd_eff| scales it. Hands own DISJOINT arm DOFs (left/right), so the
        # scatter never collides. Zero on inactive/free-space hands (n_hat -> 0 -> gdir -> 0). Published
        # for an experiment to add onto the reference DOF target (turning the mimic goal into x_priv).
        if self.config.publish_dof_priv_delta:
            self._dof_priv_delta = torch.zeros_like(self._dof_priv_delta)
            # SETPOINT lead (not the equilibrium lead): scale by the series factor (1 + K_v/k_a) so the
            # hand SETTLES at the equilibrium lead F_cmd/K_v under the servo/contact series -> F_meas =
            # F_cmd at da=0 (see dof_priv_delta_scale, the "half-force" fix; k_a == K_v in endpoint mode
            # -> the factor is 2.0). REACHABILITY CAP: the setpoint's Cartesian lead is |F_setpoint|/K_v
            # -- the flow-goal SHOWS it and the servo CHASES it -- so cap |F_setpoint| at K_v*max_lead so
            # the setpoint lead never exceeds max_lead, the arm's excursion budget (the SAME budget the
            # equilibrium feasibility cap above and x_priv use). This keeps the displaced goal in the
            # frozen flow's in-distribution / joint-reachable set instead of demanding up to 2*max_lead
            # (which at the soft-K_v / high-force corner is a physically unreachable ~0.5 m hand target).
            # Below the cap the full 2x factor applies (small/mid forces settle at F_cmd purely open-
            # loop); above it the feedforward setpoint saturates at max_lead and the force reward +
            # residual close the remaining force (the feedforward+feedback hybrid). Contact-gated: a
            # free-space (no-contact) hand gets NO lead (F_meas would be 0 anyway; a lead there is a
            # spurious reach).
            fmag = self._F_cmd_eff.norm(dim=-1) * self.config.dof_priv_delta_scale  # [N,H] setpoint force
            fmag = torch.minimum(fmag, self._K_v_env * self.config.max_lead) * self._contact
            for h in range(self._H):
                dof_idx = self._arm_cols[h] - 6  # Jacobian col (6 + dof) -> DOF index
                self._dof_priv_delta[:, dof_idx] = gdir[h] * fmag[:, h].unsqueeze(-1)
            # WRENCH: ADD the angular joint-space lead Kq^-1 J_r^T tau (superposes onto the same arm DOFs,
            # eq 5). Same series scale + its own reach cap (|tau_setpoint| <= K_w*max_ang_lead). NOTE: with
            # publish_full_xpriv_goal this delta is OVERWRITTEN by (theta - theta_ref) from the IK, which
            # already solved for the twist via hand_target_quat_w -- so this scatter matters only on the
            # arm-only / non-full-goal path. Harmless (and correct) either way.
            if self.config.enable_torque and gdir_rot is not None:
                tset = self._T_cmd_eff.norm(dim=-1) * self.config.dof_priv_delta_scale  # [N,H] setpoint moment
                tset = torch.minimum(tset, self._K_w_env * self.config.max_ang_lead) * self._contact
                for h in range(self._H):
                    dof_idx = self._arm_cols[h] - 6
                    self._dof_priv_delta[:, dof_idx] = self._dof_priv_delta[:, dof_idx] + gdir_rot[h] * tset[
                        :, h
                    ].unsqueeze(-1)

        # LINEARIZED action -> along-axis force map, for the dual-force student's force-space BC
        # loss (no effect on this task's RL). BeyondMimic PD commands a joint target
        # theta_cmd = offset + action_scale * a with action_scale = effort/kp, so K_q * action_scale
        # = effort and an action delta IS a commanded-torque delta: d(tau) = diag(effort) * d(a).
        # At the contact operating point J^T F = tau_arm, so a torque perturbation along J^T n_hat
        # produces a force perturbation along n_hat:
        #     d(n_hat^T F_h) / d(a_i) = 1/2 * (J^T n_hat)_i * effort_i / ||J^T n_hat||^2
        # The 1/2 is the arm/contact series factor (k_a == K_v under kv_from_endpoint_stiffness --
        # the same factor dof_priv_delta_scale = 2.0 compensates for). J^T n_hat is recovered from
        # the already-computed gdir = K_q^-1 J^T n_hat, so no extra Jacobian work is done here.
        # Contact-gated: a free-space hand exerts nothing, so its row is zero and the loss ignores it.
        self._g_force_row = torch.zeros_like(self._g_force_row)
        for h in range(self._H):
            dof_idx = self._arm_cols[h] - 6
            jtn = gdir[h] / self._arm_invkp[h]  # K_q * gdir = J^T n_hat   [N,n_arm]
            denom = (jtn * jtn).sum(dim=-1, keepdim=True).clamp_min(1e-9)
            row = 0.5 * jtn * self._arm_tau[h] / denom  # [N,n_arm], N per unit action
            self._g_force_row[:, h, dof_idx] = row * self._contact[:, h].unsqueeze(-1)

    def _apply_balance_cap(self, ref) -> None:
        """SUPPORT-POLYGON balance feasibility cap. Scale the EFFECTIVE command (and the published
        joint-space lead) by a SINGLE shared factor ``s`` so the CoM shift that balances the summed hand
        reaction, ``Delta = moment(F)/(M g)``, lands inside the planted feet's support polygon (contact-
        weighted, eroded by ``com_stability_margin``). No-op when off / no whole-body IK.

        Balance couples BOTH hands (the moment sums over hands, unlike the per-hand torque cone), so one
        ``s`` multiplies both. The bound is a RAY from the REFERENCE CoM (locomotion refs are not
        statically stable): ``s<1`` only where the force would push balance past the available margin, so
        a stable double-support brace passes through unchanged. Runs AFTER :meth:`_apply_endpoint_kv`, so
        it caps the cone/reach-capped command and rescales ``dof_priv_delta`` by the same ``s`` (the goal
        stays consistent with the reduced force). The support polygon is the convex hull of the in-contact
        foot soles as a support-function OUTER approximation over ``balance_n_dirs`` fixed directions -- no
        hull construction, fully batched."""
        if not self.config.balance_feasibility_cap or self._wb_ik is None:
            return
        with torch.no_grad():
            device, dtype = self._F_cmd_eff.device, self._F_cmd_eff.dtype
            if self._balance_dirs is None:
                k = max(int(self.config.balance_n_dirs), 3)
                ang = torch.arange(k, device=device, dtype=dtype) * (2.0 * math.pi / k)
                self._balance_dirs = torch.stack([torch.cos(ang), torch.sin(ang)], dim=-1)  # [K,2]
            u = self._balance_dirs  # [K,2]
            masses, M = self._wb_ik.masses, self._wb_ik.total_mass
            ref_pos = ref.rigid_body_pos  # [N,Nb,3]
            n_env = ref_pos.shape[0]
            # Reaction from the (cone/reach-capped) effective command in the world (raw) frame.
            ref_anchor_rot = ref.rigid_body_rot[:, self._anchor_idx]  # [N,4]
            f_cmd_w = self._rot(calc_heading_quat(ref_anchor_rot, w_last=True), self._F_cmd_eff)  # [N,H,3]
            feet = ref_pos[:, self._foot_ids]  # [N,F,3]
            # Contact-weighted CoP (identical to _solve_whole_body) -> the moment's lever origin.
            if self.config.com_cop_contact_weighted:
                wfoot = torch.sigmoid(
                    (self.config.com_cop_height_thresh - self._foot_clearance(feet))
                    / max(self.config.com_cop_height_scale, 1e-6)
                )  # [N,F]
                cop = (wfoot.unsqueeze(-1) * feet).sum(1) / wfoot.sum(1, keepdim=True).clamp_min(1e-6)
            else:
                wfoot = torch.ones(feet.shape[:2], device=device, dtype=dtype)
                cop = feet.mean(dim=1)
            # Required CoM shift (xy) that balances the summed reaction == _solve_whole_body's `shift`.
            ref_com = (masses.view(1, -1, 1) * ref_pos).sum(1) / M  # [N,3]
            reaction = -(f_cmd_w * self._contact.unsqueeze(-1))  # [N,H,3] (free-space hands exert none)
            lever = ref_pos[:, self._hand_ids] - cop.unsqueeze(1)  # [N,H,3]
            moment = torch.cross(lever, reaction, dim=-1).sum(1)  # [N,3]
            if self.config.enable_torque:
                # WRENCH: the commanded COUPLE adds DIRECTLY (no lever) to the balance moment, exactly as
                # in _solve_whole_body -- so s is computed against the SAME shift the IK will brace for.
                tau_cmd_w = self._rot(ref_anchor_rot, self._T_cmd_eff)  # [N,H,3] (full anchor, matches solve)
                moment = moment - (tau_cmd_w * self._contact.unsqueeze(-1)).sum(1)  # [N,3]
            mg = M * 9.81
            delta = torch.stack([-moment[:, 1] / mg, moment[:, 0] / mg], dim=-1)  # [N,2]
            dmag = delta.norm(dim=-1)  # [N]

            # Support polygon: hull of the in-contact foot sole rectangles. Foot axes from the reference
            # foot heading; corners = center +/- half_length*fwd +/- half_width*lat.
            rot = quaternion_to_matrix(
                ref.rigid_body_rot[:, self._foot_ids][..., [3, 0, 1, 2]].reshape(-1, 4), w_last=False
            ).reshape(
                n_env, len(self._foot_ids), 3, 3
            )  # [N,F,3,3] (xyzw -> wxyz)
            fx = rot[..., :2, 0]  # foot forward in xy [N,F,2]
            fy = rot[..., :2, 1]  # foot lateral in xy [N,F,2]
            fx = fx / fx.norm(dim=-1, keepdim=True).clamp_min(1e-6)
            fy = fy / fy.norm(dim=-1, keepdim=True).clamp_min(1e-6)
            hl, hw, fc = (
                self.config.foot_half_length,
                self.config.foot_half_width,
                self.config.foot_center_offset,
            )
            signs = torch.tensor(
                [[1.0, 1.0], [1.0, -1.0], [-1.0, 1.0], [-1.0, -1.0]], device=device, dtype=dtype
            )  # [4,2]
            # Sole centroid shifted forward by foot_center_offset (toe-heel asymmetry) before laying the
            # half_length/half_width rectangle, so forward/backward support match the real toe/heel reach.
            center_xy = feet[..., :2] + fc * fx  # [N,F,2]
            # SOFT contact weighting: shrink each foot's sole rectangle toward its center by the contact
            # weight wfoot (CONTINUOUS), instead of a hard wfoot>0.5 drop-out. A lifting foot collapses
            # smoothly to its center POINT (still contributing its position -- where it is about to plant),
            # so the support polygon (and thus s) changes continuously across stance<->swing with no jump.
            # In double support (wfoot~1) it is the full hull; nothing collapses to an empty set.
            corner_off = signs[:, 0].view(1, 1, 4, 1) * hl * fx.unsqueeze(2) + signs[:, 1].view(
                1, 1, 4, 1
            ) * hw * fy.unsqueeze(
                2
            )  # [N,F,4,2]
            corners = center_xy.unsqueeze(2) + wfoot.view(n_env, -1, 1, 1) * corner_off  # [N,F,4,2]
            proj = torch.einsum("kc,nfmc->nfmk", u, corners)  # [N,F,4,K]
            h = proj.reshape(n_env, -1, u.shape[0]).max(dim=1).values  # [N,K] support offsets
            h = h - self.config.com_stability_margin  # erode the polygon by the safety margin
            uc0 = torch.einsum("kc,nc->nk", u, ref_com[:, :2])  # [N,K]
            dir_unit = delta / dmag.clamp_min(1e-9).unsqueeze(-1)  # [N,2]
            denom = torch.einsum("kc,nc->nk", u, dir_unit)  # [N,K]  u_j . dir
            t_num = h - uc0  # [N,K] signed slack of ref_com against each polygon face
            # Forward boundary: how far the CoM may LEAD along +dir before leaving the polygon.
            inf = torch.full_like(h, float("inf"))
            d_front = torch.where(denom > 1e-6, t_num / denom.clamp_min(1e-9), inf).min(dim=1).values  # [N]
            if self.config.cop_counterbalance:
                # Rear boundary: how far the CoP (ZMP) may travel BACKWARD along -dir and stay in the
                # polygon -- the ankle/weight-shift counterbalance range. Feasible shift is then the ZMP
                # limit d_front + d_rear (CoP back d_rear AND CoM forward d_front), less conservative than
                # CoM-in-support. Cached for _solve_whole_body's minimal-lean CoM target.
                d_rear = torch.where(denom < -1e-6, t_num / (-denom).clamp_min(1e-9), inf).min(dim=1).values
                self._cop_rear = d_rear.clamp_min(0.0)
                d_boundary = (d_front + d_rear).clamp_min(0.0)
            else:
                d_rear = torch.zeros_like(d_front)
                d_boundary = d_front
            if self._hf_debug:
                # env-0 polygon diagnostics: the d_front/d_rear split of d_boundary, and how far the
                # reference CoM projects from the foot centroid (a sanity check on the polygon size --
                # d_front + d_rear should be ~ the foot fore-aft extent, not >> it).
                self._dbg_d_front = float(d_front[0])
                self._dbg_d_rear = float(d_rear[0])
                self._dbg_com_foot = float((ref_com[0, :2] - feet[0, :, :2].mean(0)).norm())
            s = (d_boundary / dmag.clamp_min(1e-6)).clamp(0.0, 1.0)  # [N] feasible fraction of the shift
            # FLOOR: never fully zero the force. A walking reference is DYNAMICALLY balanced (its CoM
            # legitimately leads the stance during a stride), so a quasi-static d_boundary<0 mid-swing
            # would otherwise collapse s (and F_eff) to 0 -> a jump. balance_min_scale keeps a minimum
            # fraction of the (cone/reach-capped) force through those phases; 0.0 = legacy (can zero).
            s = s.clamp_min(self.config.balance_min_scale)
            s = torch.where(dmag < 1e-6, torch.ones_like(s), s)  # no force -> no scaling
            # SYMMETRIC temporal EMA: ramp s in BOTH directions so F_eff eases rather than STEPS as the
            # pose crosses the polygon boundary through a stride. The floor above already bounds the
            # downside (F_eff never collapses), so the earlier fast-attack (instant downward cut, itself a
            # jump) is dropped in favour of a smooth ramp both ways. Smaller alpha -> heavier smoothing.
            a = float(self.config.balance_ema_alpha)
            s = a * s + (1.0 - a) * self._balance_s_ema
            self._balance_s_ema = s
            self._balance_s, self._balance_dbound = s, d_boundary
            self._F_cmd_eff = self._F_cmd_eff * s.view(n_env, 1, 1)
            if self.config.enable_torque:
                # Balance couples force AND torque, so the shared scale s multiplies the moment too (the
                # dof_priv_delta below already carries both leads, so scaling it once covers both).
                self._T_cmd_eff = self._T_cmd_eff * s.view(n_env, 1, 1)
            if self.config.publish_dof_priv_delta:
                self._dof_priv_delta = self._dof_priv_delta * s.view(n_env, 1)

    def _clamp_lead(self, lead: Tensor, p_max: Tensor) -> Tensor:
        """Bound the raw signed lead into the spring's usable range.

        two_sided_spring: symmetric [-p_max, p_max] -> F_meas = K_v*lead is bidirectional (pulls
        when trailing), giving a gradient toward the equilibrium everywhere. Default (one-sided
        contact): clamp(lead, 0, p_max) -> F_meas = 0 while trailing (a real object only pushes).
        """
        if self.config.two_sided_spring:
            return torch.maximum(torch.minimum(lead, p_max), -p_max)
        return torch.minimum(lead.clamp_min(0.0), p_max)

    def _smooth_clamp_lead(self, lead: Tensor, p_max: Tensor) -> Tensor:
        """C1-continuous (softplus/tanh) version of :meth:`_clamp_lead` -- no kink at 0 or p_max.

        two_sided_spring: smooth symmetric saturation to [-p_max, p_max] via ``p_max*tanh(lead/p_max)``.
        Default (one-sided): a softplus lower knee at 0 then a softplus upper knee at p_max, so the
        lead lands in ~[0, p_max] with smooth knees. ``smooth_contact_beta`` (1/m) sets the sharpness.
        """
        b = self.config.smooth_contact_beta
        if self.config.two_sided_spring:
            return p_max * torch.tanh(lead / p_max.clamp_min(1e-6))
        sp = torch.nn.functional.softplus(lead, beta=b)  # smooth max(lead, 0)
        return p_max - torch.nn.functional.softplus(p_max - sp, beta=b)  # smooth min(sp, p_max)

    def _pdot_from_lead(self, raw_lead: Tensor) -> Tensor:
        """EMA-filtered finite-difference relative velocity ``p_dot = d(raw_lead)/dt`` [N,H].

        Differentiates whatever lead convention is active (world or local_frame_lead), so it is
        frame-robust for a moving+rotating anchor. Seeded from the first observed lead (p_dot=0 that
        step, via ``_have_p_prev``) so a reset never injects a spurious rate.
        """
        dt = max(self._dt, 1e-6)
        pdot_raw = (raw_lead - self._p_prev) / dt * self._have_p_prev
        a = float(self.config.damper_vel_ema_alpha)
        self._pdot_ema = a * pdot_raw + (1.0 - a) * self._pdot_ema
        self._p_prev = raw_lead.detach()
        self._have_p_prev = torch.ones_like(self._have_p_prev)
        return self._pdot_ema

    def _thetadot_from_meas(self, theta_meas: Tensor) -> Tensor:
        """EMA-filtered finite-difference twist rate ``theta_dot = d(theta_meas)/dt`` [N,H] (WRENCH).

        The angular twin of :meth:`_pdot_from_lead`: differentiates the measured signed twist about
        ``m_hat`` for the angular damping term ``C_w * theta_dot``. Seeded from the first observed twist
        (``_have_theta_prev``) so a reset injects no spurious rate; EMA (``damper_vel_ema_alpha``) tames
        the finite-difference noise, matching the force channel."""
        dt = max(self._dt, 1e-6)
        raw = (theta_meas - self._theta_prev) / dt * self._have_theta_prev
        a = float(self.config.damper_vel_ema_alpha)
        self._thetadot_ema = a * raw + (1.0 - a) * self._thetadot_ema
        self._theta_prev = theta_meas.detach()
        self._have_theta_prev = torch.ones_like(self._have_theta_prev)
        return self._thetadot_ema

    def _contact_force_along(
        self, raw_lead: Tensor, p_max: Tensor, spring_bonus: Optional[Tensor] = None
    ) -> Tuple[Tensor, Tensor]:
        """Along-axis contact force magnitude and the clamped lead, per hand [N,H].

        Kelvin-Voigt: ``F_along = K_v * (p + spring_bonus) + C_v * p_dot`` (the damper term only when
        contact_damping). ``p`` is the (smoothly, if smooth_contact) clamped ARM lead; ``p_dot`` the EMA
        finite-difference rate of that arm lead. ``spring_bonus`` (the brace credit, see
        :meth:`_brace_credit_along`) adds to the STATIC spring term ONLY -- it never enters ``p_dot`` /
        the damping term. Reduces to the pure spring ``F = K_v * p`` when contact_damping is off and no
        bonus -- so the caller path is identical to the legacy one there. Returns ``(F_along, p)``.
        """
        clamp = self._smooth_clamp_lead if self.config.smooth_contact else self._clamp_lead
        p = clamp(raw_lead, p_max)
        spring_lead = p if spring_bonus is None else p + spring_bonus
        f_along = self._K_v_env * spring_lead
        if self.config.contact_damping:
            f_along = f_along + self._C_v_env * self._pdot_from_lead(raw_lead)
        return f_along, p

    def _lead_along_axis(self, x_hand, x_ref, n_w, F_dir_local, rs, ref) -> Tensor:
        """Signed hand lead along the push axis, [N,H] (before clamping).

        World frame (default): raw world displacement (x_hand - x_ref) . n_hat_world.
        Local frame (``local_frame_lead``): measure each hand relative to its OWN anchor --
        the robot hand in the robot heading frame, the reference hand in the reference
        heading frame -- so the lead (and thus the force) is decoupled from global root
        translation / yaw tracking drift:
            n_hat_robot . (x_hand - anchor)  -  n_hat_ref . (x_ref - ref_anchor).
        (n_w already carries the active mask; F_dir_local is 0 on inactive hands, so
        n_ref_w and both terms vanish there too.)
        """
        if not self.config.local_frame_lead:
            return ((x_hand - x_ref) * n_w).sum(dim=-1)
        anchor_pos = rs.rigid_body_pos[:, self._anchor_idx].unsqueeze(1)  # [N,1,3]
        ref_anchor_pos = ref.rigid_body_pos[:, self._anchor_idx].unsqueeze(1)  # [N,1,3]
        ref_anchor_rot = ref.rigid_body_rot[:, self._anchor_idx]  # [N,4]
        n_ref_w = self._rot(calc_heading_quat(ref_anchor_rot, w_last=True), F_dir_local)
        robot_lead = (n_w * (x_hand - anchor_pos)).sum(dim=-1)
        ref_lead = (n_ref_w * (x_ref - ref_anchor_pos)).sum(dim=-1)
        # NOTE: the pure ARM lead only -- the brace credit is added to the SPRING term in
        # _contact_force_along (via _brace_credit_along), NOT here, so it never enters the finite-
        # difference p_dot / the C_v damping term (see _brace_credit_along).
        return robot_lead - ref_lead

    def _brace_credit_along(self, F_dir_local: Tensor, ref) -> Tensor:
        """Credited brace lead along each hand's REFERENCE-heading push axis [N,H] (>= 0).

        ``brace_credit_frac * (n_hat . lean)``, where ``lean`` is the feed-forward x_priv CoM brace
        cached by :meth:`_solve_whole_body` (drift-free, capped at ``com_shift_max``), one-sided (only a
        lean INTO the push counts). This is added to the STATIC spring lead (``K_v * p``) ONLY -- it is
        deliberately kept OUT of the damping term ``C_v * p_dot``: the brace is a quasi-static balance
        posture (its rate is not the fast arm-squish the dashpot models, and the force-consistent
        velocity target ``x_priv_vel`` does not model the brace rate), and because the cached lean lags
        one control step, feeding it through the finite-difference ``p_dot`` would inject a lagged,
        amplified rate error in MOVING scenes (where the brace is dynamic). Crediting only the spring
        term makes the one-step lag harmless. Zero when brace_credit_frac == 0 or no whole-body brace.
        """
        if self.config.brace_credit_frac <= 0.0:
            return torch.zeros(self._brace_com_w.shape[0], self._H, device=self._brace_com_w.device)
        ref_anchor_rot = ref.rigid_body_rot[:, self._anchor_idx]  # [N,4]
        n_ref_w = self._rot(calc_heading_quat(ref_anchor_rot, w_last=True), F_dir_local)
        brace_along = (n_ref_w * self._brace_com_w.unsqueeze(1)).sum(dim=-1).clamp_min(0.0)  # [N,H]
        return self.config.brace_credit_frac * brace_along

    def _solve_whole_body(
        self, ref, hand_target, f_cmd_w, hand_vel_target=None, hand_quat_target_w=None, hand_angvel_target_w=None
    ):
        """Whole-body x_priv: displaced hand + CoP-aware CoM lean + planted feet, via the batched
        DLS solver (warm-started from the previous step). All in the RAW motion frame; the caller
        adds the spawn/terrain alignment. Returns (xp [N,Nb,3], xr_xyzw [N,Nb,4], xv [N,Nb,3] or None,
        xva [N,Nb,3] or None) -- xva the per-body ANGULAR velocities when a hand angular-velocity target
        is given (WRENCH + angular damping), else None.

        ``hand_vel_target`` (the reference-model desired hand velocity, world): when given, ALSO run one
        differential-IK solve at the converged pose for the body linear velocities ``xv`` -- the
        hands move at ``hand_vel_target``, the feet at the reference foot velocity, the CoM at the
        reference CoM velocity. ``xv`` is None (no cost) when velocity targets aren't requested."""
        ik = self._wb_ik
        masses, M = ik.masses, ik.total_mass
        ref_pos = ref.rigid_body_pos  # [N,Nb,3]
        ref_quat_wxyz = ref.rigid_body_rot[..., [3, 0, 1, 2]]  # xyzw -> wxyz
        # CoP: contact-weighted from the reference foot height (stance foot in single-support), or
        # unconditional mid-feet (SoftMimic-identical) if disabled.
        feet = ref_pos[:, self._foot_ids]  # [N,F,3]
        if self.config.com_cop_contact_weighted:
            wfoot = torch.sigmoid(
                (self.config.com_cop_height_thresh - self._foot_clearance(feet))
                / max(self.config.com_cop_height_scale, 1e-6)
            )
            cop = (wfoot.unsqueeze(-1) * feet).sum(1) / wfoot.sum(1, keepdim=True).clamp_min(1e-6)
        else:
            cop = feet.mean(dim=1)
        # CoP-aware CoM target vs the reaction (-F_cmd) summed over contacting hands (raw frame).
        ref_com = (masses.view(1, -1, 1) * ref_pos).sum(1) / M  # [N,3]
        reaction = -(f_cmd_w * self._contact.unsqueeze(-1))  # [N,H,3]
        lever = ref_pos[:, self._hand_ids] - cop.unsqueeze(1)  # [N,H,3]
        moment = torch.cross(lever, reaction, dim=-1).sum(1)  # [N,3]
        if self.config.enable_torque:
            # WRENCH: a commanded COUPLE contributes DIRECTLY to the balance moment -- no lever arm (eq 9).
            # tau_cmd in world via the FULL ref anchor (same frame as the twist/measurement); the reaction
            # couple on the body is -tau_cmd, contact-gated.
            ref_anchor_rot_w = ref.rigid_body_rot[:, self._anchor_idx]  # [N,4] xyzw
            tau_cmd_w = self._rot(ref_anchor_rot_w, self._T_cmd_eff)  # [N,H,3]
            moment = moment - (tau_cmd_w * self._contact.unsqueeze(-1)).sum(1)  # [N,3]
        mg = M * 9.81
        shift = torch.stack([-moment[:, 1] / mg, moment[:, 0] / mg, torch.zeros_like(moment[:, 0])], dim=-1)
        nrm = shift[:, :2].norm(dim=-1, keepdim=True)  # [N,1]
        if self.config.cop_counterbalance and self._cop_rear is not None:
            # MINIMAL-LEAN / ZMP: the CoP (ankles/weight shift -- the lower body) counterbalances the push
            # up to its backward support travel _cop_rear; the torso leans only the RESIDUAL shift beyond
            # that. Small forces -> lean 0 (upright torso, balanced purely by the CoP). Capped at
            # com_shift_max; the feasibility cap already kept |shift| within d_front + d_rear.
            lean_mag = (nrm.squeeze(-1) - self._cop_rear).clamp(min=0.0).clamp(max=self.config.com_shift_max)  # [N]
            dir_xy = shift[:, :2] / nrm.clamp_min(1e-9)  # [N,2]
            lean = torch.cat([dir_xy * lean_mag.unsqueeze(-1), shift[:, 2:]], dim=-1)  # [N,3]
        else:
            scale = (self.config.com_shift_max / nrm.clamp_min(1e-9)).clamp(max=1.0)
            lean = torch.cat([shift[:, :2] * scale, shift[:, 2:]], dim=-1)  # [N,3] CoM/torso lean
        com_target = ref_com + lean
        # Cache the brace lean for the brace-credit term in _lead_along_axis (which runs one step
        # earlier than this; quasi-static lean -> using the prior step's value is fine).
        self._brace_com_w = lean.detach()
        # SELF-CONSISTENCY with local_frame_lead: the spring measures the hand lead RELATIVE TO THE
        # TORSO (anchor). If the torso leans by ~lean, the torso-relative lead of a hand fixed at
        # x_ref+offset shrinks by lean -> F_meas < F_cmd. Ride the hand target with the torso by
        # (1 - brace_credit_frac)*lean: at frac=0 the hand rides the FULL lean (torso-relative lead
        # stays F_cmd/K_v -> the brace does NOT contribute to the force, legacy); at frac>0 the hand
        # rides less, so the arm's torso-relative lead is short by frac*lean along the push axis, and
        # _brace_credit_along adds that same frac*(n_hat.lean) back into the SPRING (K_v) term -> the
        # leaned body supplies frac of the lead (brace contributes to the force) while global drift is
        # still rejected. In world-frame mode (local_frame_lead False) the absolute lead already counts
        # the brace -> no shift.
        if self.config.local_frame_lead:
            hand_target = hand_target + (1.0 - self.config.brace_credit_frac) * lean.unsqueeze(1)
        xp, xr_wxyz, theta, theta_ref = ik.solve(
            ref_quat_wxyz,
            ref_pos[:, 0],
            hand_target,
            com_target,
            foot_target_pos=feet,
            foot_target_quat=ref_quat_wxyz[:, self._foot_ids],
            seed_theta=self._wb_seed_theta,
            num_iters=self.config.wb_ik_iters,
            hand_target_quat_w=hand_quat_target_w,  # WRENCH: displaced hand twist (None -> pin to reference)
        )
        self._wb_seed_theta = theta  # warm-start next step
        # FULL x_priv GOAL: publish the WHOLE-BODY x_priv pose (the yellow-dot config) as the goal instead
        # of x_ref-legs/torso + x_priv-arm. All three POSTURE channels of the reduced-coords goal are
        # displaced by the current-step x_priv delta (broadcast over the horizon; the IK already solved
        # with the balance-capped F_cmd_eff + minimal-lean CoM, so s / cop_counterbalance / upper_body_brace
        # are baked in -- no extra scaling):
        #   * DOF angles:  theta_xpriv - theta_ref (ALL DOFs -- waist bend, leg reconfig, arm lead).
        #   * anchor rot:  torso-local bend R = conj(ref_anchor) * xpriv_anchor  (wxyz here -> store xyzw).
        #   * anchor pos:  torso shift xp_anchor - ref_anchor (raw frame; the height channel uses z).
        # Velocities stay at the reference (the brace is quasi-static). Guards the hinge==DOF assumption.
        if self.config.publish_full_xpriv_goal and theta.shape[-1] == self._n_dof:
            a = self._anchor_idx
            dof_delta = (theta - theta_ref).detach()
            if self.config.series_comp_full_xpriv_goal and self.config.dof_priv_delta_scale != 1.0:
                # SERIES-COMPLIANCE on the full-goal path: the GOAL is a setpoint the arm servo chases,
                # so scale ONLY the ARM joint lead by the series factor -> the halved-servo hand settles
                # at the reward's equilibrium lead (F_meas = F_cmd), same intent as the arm-only
                # dof_priv_delta scatter. Legs/torso/anchor (force-driven brace) and the reward-side
                # x_priv (xp below) stay at 1x, so there is no pos<->force reward conflict.
                for h in range(self._H):
                    dof_idx = self._arm_cols[h] - 6  # Jacobian col (6 + dof) -> DOF index
                    dof_delta[:, dof_idx] = dof_delta[:, dof_idx] * self.config.dof_priv_delta_scale
            self._dof_priv_delta = dof_delta
            r_wxyz = quat_mul(quat_conjugate(ref_quat_wxyz[:, a], False), xr_wxyz[:, a], False)  # [N,4] wxyz
            self._xpriv_anchor_rot_delta = r_wxyz[:, [1, 2, 3, 0]].detach()  # -> xyzw for the obs builder
            self._xpriv_anchor_pos_delta = (xp[:, a] - ref_pos[:, a]).detach()  # [N,3] raw frame
            if self._hf_debug:
                # env-0 goal check: reproduce the obs builder's composition quat_mul(ref_anchor, R) and
                # confirm it equals the IK's x_priv anchor rot (err ~ 0 => the quaternion convention is
                # right). Gated on HAND_FORCE_DEBUG so training pays no per-step GPU sync.
                ref_a = ref_quat_wxyz[:, a][:, [1, 2, 3, 0]]  # xyzw
                xpriv_a = xr_wxyz[:, a][:, [1, 2, 3, 0]]  # xyzw
                goal_a = quat_mul(ref_a, self._xpriv_anchor_rot_delta, True)  # what the builder makes
                e = quat_mul(quat_conjugate(goal_a, True), xpriv_a, True)  # xyzw residual
                self._dbg_goal_err_deg = float(2.0 * torch.arccos(e[0, 3].abs().clamp(max=1.0)) * 180.0 / math.pi)
                self._dbg_goal_bend_deg = float(
                    2.0 * torch.arccos(self._xpriv_anchor_rot_delta[0, 3].abs().clamp(max=1.0)) * 180.0 / math.pi
                )
                self._dbg_goal_dof = float(self._dof_priv_delta[0].norm())
        xv = None
        xva = None
        if hand_vel_target is not None:
            rbv = getattr(ref, "rigid_body_vel", None)
            if rbv is not None:
                foot_vel = rbv[:, self._foot_ids]
                com_vel = (masses.view(1, -1, 1) * rbv).sum(1) / M  # [N,3]
                base_lin_vel = rbv[:, 0]
            else:
                foot_vel = torch.zeros_like(feet)
                com_vel = torch.zeros(ref_pos.shape[0], 3, device=ref_pos.device, dtype=ref_pos.dtype)
                base_lin_vel = com_vel
            rbav = getattr(ref, "rigid_body_ang_vel", None)
            base_ang_vel = rbav[:, 0] if rbav is not None else torch.zeros_like(base_lin_vel)
            # Differential IK at the SOLVED config (xp, xr_wxyz): per-body world velocities of the
            # x_priv trajectory when the hand is driven at hand_vel_target while the brace holds. WRENCH:
            # when a hand ANGULAR-velocity target is given, the differential IK also matches the hand
            # angular velocity (twist rate) and returns per-body angular velocities x_priv_ang_vel.
            out = ik.solve_velocity(
                xp,
                xr_wxyz,
                hand_vel_target,
                foot_vel,
                com_vel,
                base_lin_vel,
                base_ang_vel,
                hand_angvel_w=hand_angvel_target_w,
            )
            if isinstance(out, tuple):
                xv, xva = out
            else:
                xv = out
        return xp, xr_wxyz[..., [1, 2, 3, 0]], xv, xva  # wxyz -> xyzw (match arm-path convention)

    def _measure_torque(self, rs, ref) -> "Optional[Tensor]":
        """WRENCH: exerted per-hand MOMENT (grasp = BILATERAL), measured in the TORSO-FULL frame.

        The hand's rotation relative to its reference is taken with the FULL anchor divided out on BOTH
        sides (robot hand vs robot torso, reference hand vs reference torso) -- so the deliberate brace
        PITCH cancels and is not read as a phantom twist (the heading frame would not cancel it). The
        signed twist about the commanded axis ``m_hat`` gives ``tau_meas = K_w * theta_meas`` (bilateral,
        no one-sided clamp: a grasped object resists twist both ways). Sets ``torque_err`` /
        ``T_meas_local`` / ``m_hat_w`` and returns the WORLD reaction moment [N,H,3] (reaction is the
        negative). None when the wrench channel is off. Angular twin of the force block in ``step``."""
        if not self.config.enable_torque:
            return None
        H = self._H
        q_hand = rs.rigid_body_rot[:, self._hand_ids]  # [N,H,4] xyzw
        q_ref_hand = ref.rigid_body_rot[:, self._hand_ids]
        a_rob = rs.rigid_body_rot[:, self._anchor_idx]  # [N,4] robot torso
        a_ref = ref.rigid_body_rot[:, self._anchor_idx]  # [N,4] reference torso
        n_env = q_hand.shape[0]

        def _local(anchor: Tensor, q: Tensor) -> Tensor:
            ac = quat_conjugate(anchor, True).unsqueeze(1).expand(-1, H, -1).reshape(-1, 4)
            return quat_mul(ac, q.reshape(-1, 4), True)  # [N*H,4] hand rotation relative to its own torso

        qh_loc = _local(a_rob, q_hand)
        qr_loc = _local(a_ref, q_ref_hand)
        q_rel = quat_mul(qh_loc, quat_conjugate(qr_loc, True), True)  # [N*H,4] robot-local vs reference-local
        theta_vec = quat_to_exp_map(q_rel, w_last=True).reshape(n_env, H, 3)  # torso-frame rotation vector
        m_local = self._T_dir_local  # [N,H,3] commanded moment axis (torso frame)
        theta_meas = (theta_vec * m_local).sum(dim=-1)  # [N,H] signed twist about m_hat
        # Angular Kelvin-Voigt: tau_meas = K_w * theta + C_w * theta_dot (the damper term only under
        # contact_damping -- then the twist rate is the EMA finite difference of the measured twist,
        # the angular twin of the force channel's p_dot). Bilateral (grasp), contact-gated.
        tau_meas = self._K_w_env * theta_meas
        if self.config.contact_damping:
            tau_meas = tau_meas + self._C_w_env * self._thetadot_from_meas(theta_meas)
        tau_meas = tau_meas * self._contact  # [N,H]
        tmag = self._T_cmd_eff.norm(dim=-1)  # [N,H] commanded moment magnitude (along +m by construction)
        active_m = (tmag > 1e-4).float()  # [N,H] -> 0 torque_err / no reaction where no moment commanded
        self._torque_err = (tau_meas - tmag) * active_m  # signed along-axis moment error
        m_w = self._rot(a_ref, m_local) * active_m.unsqueeze(-1)  # world axis (full reference anchor)
        self._m_hat_w = m_w
        tau_g = tau_meas * active_m  # [N,H]
        self._T_meas_local = tau_g.unsqueeze(-1) * m_local  # torso-frame obs
        return tau_g.unsqueeze(-1) * m_w  # world moment; the reaction on the hand is the negative

    def _reference_state(self):
        """The reference used by endpoint impedance, contact, balance and privileged IK.

        Base: the raw ``motion_lib`` pose (origin frame), which ``_align_offset`` then lifts to
        the spawn. ``TerrainForceControl`` overrides this to the slope-conformed WORLD-frame pose
        (already at the spawn) and pairs it with a zero ``_align_offset``. The two must be used
        together: a raw ref with a zero offset leaves x_priv at the origin (~100 m from the
        robot), a conformed ref with the spawn offset double-counts it -- either way every terrain
        clip fails on frame 1.
        """
        return self.env.motion_lib.get_motion_state(
            self.env.motion_manager.motion_ids, self.env.motion_manager.motion_times
        )

    def _align_offset(self, ref) -> Tensor:
        """Spawn/terrain offset added to the RAW-frame x_priv so it lives in the reward's frame.

        The base reference is the raw motion pose (origin-framed), so it needs the same
        spawn + terrain-height offset ``mimic_control`` adds to ``mimic.ref_state``.
        ``TerrainForceControl`` overrides this to zero, because its reference is already
        world-framed by the terrain conform -- adding the offset again double-counts it.
        """
        return self.env.get_spawn_to_ref_pose_offset_with_terrain_height_correction(ref.rigid_body_pos)

    def _foot_clearance(self, feet: Tensor) -> Tensor:
        """Flat-ground clearance proxy; terrain subclasses subtract each foot's local ground."""
        fz = feet[..., 2]
        return fz - fz.min(dim=1, keepdim=True).values

    def _update_x_priv(self, ref) -> None:
        """Solve arm IK for the privileged whole-body target and cache it (world frame).

        ``x_priv`` = the reference pose with each hand displaced by the required lead
        ``|F_cmd| / K_v`` along the push axis, in the REFERENCE heading frame. The offset MUST use
        the reference heading (``n_ref_w``), not the robot heading: ``x_priv`` is a displaced
        *reference* target and the tracking reward evaluates it in the reference's yaw frame, so a
        robot-heading offset would only yield the commanded lead when yaw tracking is perfect
        (spring lead scales by ``cos(yaw_robot - yaw_ref)``). With ``n_ref_w`` the lead is exactly
        ``|F_cmd|/K_v`` regardless of tracking error. ``mag = 0`` on inactive hands -> offset 0.
        Only the arm chains move; the returned body positions overwrite ``x_ref`` on the arm rows.
        """
        if self._arm_ik is None and self._wb_ik is None:
            return
        with torch.no_grad():
            x_ref_hand = ref.rigid_body_pos[:, self._hand_ids]  # [N,H,3]
            # Required lead = F_cmd / K_v, in the REFERENCE heading frame (x_priv is a displaced
            # *reference*). Uses _F_cmd_eff (the RAMPED effective command), so during the onset ramp
            # the lead target grows at bounded velocity. mag=0 (inactive/free-space) -> offset 0.
            ref_anchor_rot = ref.rigid_body_rot[:, self._anchor_idx]  # [N,4]
            f_cmd_w = self._rot(calc_heading_quat(ref_anchor_rot, w_last=True), self._F_cmd_eff)  # [N,H,3]
            kv = self._K_v_env.clamp_min(1e-6).unsqueeze(-1)  # [N,H,1]
            contact = self._contact.unsqueeze(-1)  # [N,H,1]
            hand_vel_target = None
            if self.config.contact_damping:
                # FORCE-CONSISTENT lead via a first-order VIRTUAL REFERENCE MODEL (a FACET-style
                # command-shaping filter, NOT robot compliance): e_dot = (F_cmd - K_v e) / C_v, so e
                # relaxes to the equilibrium F_cmd/K_v with time constant tau = C_v/K_v, and its rate
                # e_dot is exactly the inversion velocity (v* - v_ref) that makes the damped contact
                # read F_cmd during motion. Reduces to the instantaneous F_cmd/K_v as C_v->0.
                cv = self._C_v_env.clamp_min(1e-6).unsqueeze(-1)  # [N,H,1]
                e_dot = (f_cmd_w - kv * self._e_lead) / cv  # [N,H,3] desired lead RATE
                e = (self._e_lead + e_dot * self._dt) * contact
                lead_norm = e.norm(dim=-1, keepdim=True)  # feasibility: cap the lead at max_lead
                e = e * (self.config.max_lead / lead_norm.clamp_min(1e-6)).clamp(max=1.0)
                self._e_lead = e
                offset = e
                # desired hand velocity (world) = reference hand velocity (ride-along) + lead rate
                rbv = getattr(ref, "rigid_body_vel", None)
                ref_hand_vel = rbv[:, self._hand_ids] if rbv is not None else torch.zeros_like(offset)
                hand_vel_target = ref_hand_vel + e_dot * contact
            else:
                offset = f_cmd_w / kv * contact
                self._e_lead = offset
            target = x_ref_hand + offset
            # WRENCH: displaced hand TWIST target q_ref_hand (x) exp(theta*), theta* = tau_cmd/K_w about
            # m_hat (world, via the FULL ref anchor -- matches _apply_endpoint_kv and the measurement),
            # capped at max_ang_lead, contact-gated. None -> the IK pins the hand to its reference
            # rotation (force-only). Built here so the same whole-body solve produces the twisted x_priv.
            hand_quat_target_w = None
            hand_angvel_target = None
            if self.config.enable_torque:
                m_w = self._rot(ref_anchor_rot, self._T_dir_local)  # [N,H,3] moment axis (world, full anchor)
                kw = self._K_w_env.clamp_min(1e-6).unsqueeze(-1)  # [N,H,1]
                tau_w = self._T_cmd_eff.norm(dim=-1, keepdim=True) * m_w  # [N,H,3] world moment along m_hat
                if self.config.contact_damping:
                    # ANGULAR Kelvin-Voigt lead via the SAME first-order virtual-reference filter as the
                    # force channel: C_w e_ang_dot = tau_cmd - K_w e_ang, so the twist relaxes to
                    # tau_cmd/K_w with time constant C_w/K_w and its rate is the hand angular velocity that
                    # makes the damped contact read tau_cmd DURING motion (not only at rest). Rotations
                    # about the (within-window fixed) axis m_hat commute, so integrating the world rotation
                    # vector is exact; reduces to the instantaneous tau_cmd/K_w as C_w -> 0.
                    cw = self._C_w_env.clamp_min(1e-6).unsqueeze(-1)  # [N,H,1]
                    theta_dot = (tau_w - kw * self._e_ang) / cw  # [N,H,3] desired twist RATE (world)
                    e_ang = (self._e_ang + theta_dot * self._dt) * contact
                    ang_norm = e_ang.norm(dim=-1, keepdim=True)  # feasibility: cap the twist at max_ang_lead
                    e_ang = e_ang * (self.config.max_ang_lead / ang_norm.clamp_min(1e-6)).clamp(max=1.0)
                    self._e_ang = e_ang
                    theta_vec_w = e_ang
                    rbav = getattr(ref, "rigid_body_ang_vel", None)
                    ref_hand_angvel = rbav[:, self._hand_ids] if rbav is not None else torch.zeros_like(e_ang)
                    hand_angvel_target = ref_hand_angvel + theta_dot * contact  # ride-along + twist rate
                else:
                    # QUASI-STATIC (no angular damping): algebraic twist tau_cmd/K_w, no velocity target.
                    theta_star = (self._T_cmd_eff.norm(dim=-1, keepdim=True) / kw).clamp(max=self.config.max_ang_lead)
                    theta_vec_w = (theta_star * m_w) * contact
                    self._e_ang = theta_vec_w
                nH = theta_vec_w.shape[0]
                dq = exp_map_to_quat(theta_vec_w.reshape(-1, 3), w_last=True).reshape(nH, self._H, 4)  # xyzw
                q_ref_hand_w = ref.rigid_body_rot[:, self._hand_ids]  # [N,H,4] xyzw
                q_tgt_xyzw = quat_mul(dq.reshape(-1, 4), q_ref_hand_w.reshape(-1, 4), True).reshape(nH, self._H, 4)
                hand_quat_target_w = q_tgt_xyzw[..., [3, 0, 1, 2]]  # -> wxyz for the IK
            # WHOLE-BODY x_priv (legs reconfigure to lean the CoM, feet planted) or arm-only. Both
            # return FK positions + orientations of the privileged pose so x_priv is a consistent
            # position+orientation trajectory (the ori reward can retarget the moved rows too). The
            # whole-body path also returns body VELOCITIES xv (differential IK) when a hand velocity
            # target is given (Kelvin-Voigt); the arm-only path has no velocity target.
            xv = None
            xva = None
            if self._wb_ik is not None:
                xp, xr, xv, xva = self._solve_whole_body(
                    ref, target, f_cmd_w, hand_vel_target, hand_quat_target_w, hand_angvel_target
                )
            else:
                xp, xr = self._arm_ik.solve_from_ref(
                    ref.rigid_body_rot, ref.rigid_body_pos[:, 0], target, return_rot=True
                )
            # Defense-in-depth: never let a non-finite x_priv reach the reward -> fall back to the
            # reference body pose (no lead for that body/env) wherever the IK output isn't finite.
            bad = ~torch.isfinite(xp).all(dim=-1, keepdim=True)  # [N,Nb,1]
            if bad.any():
                xp = torch.where(bad, ref.rigid_body_pos, xp)
            bad_rot = ~torch.isfinite(xr).all(dim=-1, keepdim=True)  # [N,Nb,1]
            if bad_rot.any():
                xr = torch.where(bad_rot, ref.rigid_body_rot, xr)
            # Bound x_priv to a SMALL displacement of the reference. By construction x_priv is the
            # reference with a lead <= max_lead at the hand (less proximally), so no body should sit
            # more than ~max_lead from its reference position. Clamping the per-body delta keeps a
            # runtime IK blow-up (huge-but-finite) from zeroing the tracking reward / destabilizing
            # training. Legit arm reconfiguration (<~0.2 m) is well within the bound.
            r = self.config.max_lead + 0.1
            xp = ref.rigid_body_pos + (xp - ref.rigid_body_pos).clamp(-r, r)
            # FRAME ALIGN: x_priv was built from the RAW motion_lib pose, but the tracking reward's
            # reference (EnvContext.mimic.ref_state) is that pose PLUS the spawn/terrain alignment
            # offset (mimic_control.py). Add the same offset so x_priv lives in the reward's frame;
            # otherwise the retargeted arm rows sit a spawn-distance (~100m+) away -> reward = 0.
            # Via the hook, not the env call directly, so TerrainForceControl (whose reference is
            # ALREADY world-framed) can override it to zero -- otherwise the spawn offset lands twice
            # and x_priv sits at 2x the spawn (~100-270 m off, every terrain clip fails on frame 1).
            align = self._align_offset(ref)
            # RAW reference body positions in the SAME aligned (sim-world) frame as x_priv -> the red
            # reference-trajectory viz markers sit next to the robot (and next to the yellow x_priv).
            self._x_ref_bodies_aligned = ref.rigid_body_pos + align  # [N,Nb,3]
            xp = xp + align  # [N,Nb,3]
            self._x_priv_bodies = xp
            # Orientations need NO alignment: the spawn/terrain offset is a pure TRANSLATION (XY
            # respawn + Z terrain height), and the ori reward is anchor-heading-relative, so x_priv_rot
            # (raw motion frame, same as the reward's ref_rigid_body_rot) is already directly comparable.
            self._x_priv_rot = xr
            # Body velocities (damped teacher) also need NO alignment: the align is a pure translation
            # so its time-derivative is ~0, and x_priv_vel (raw motion frame) is directly comparable to
            # the reward's ref_rigid_body_vel. Guard non-finite rows to 0 (no velocity lead there).
            if xv is not None:
                bad_v = ~torch.isfinite(xv).all(dim=-1, keepdim=True)  # [N,Nb,1]
                if bad_v.any():
                    xv = torch.where(bad_v, torch.zeros_like(xv), xv)
                self._x_priv_vel = xv
            # Body ANGULAR velocities (wrench + angular damping). Like x_priv_vel: no frame alignment
            # (the spawn/terrain offset is a pure translation, ~zero time-derivative). Guard non-finite.
            if xva is not None:
                bad_a = ~torch.isfinite(xva).all(dim=-1, keepdim=True)  # [N,Nb,1]
                if bad_a.any():
                    xva = torch.where(bad_a, torch.zeros_like(xva), xva)
                self._x_priv_ang_vel = xva
            hoff = align[:, self._hand_ids]  # debug fields in the same aligned frame
            self._x_ref_hand = x_ref_hand + hoff  # debug: reference hand pos (IK target base)
            self._x_priv_target = target + hoff  # debug: intended IK target (ref + lead offset)

    def _rot(self, q: Tensor, v: Tensor) -> Tensor:
        """Rotate per-hand vectors v[N,H,3] by a per-env quaternion q[N,4] (w-last)."""
        qe = q.unsqueeze(1).expand(-1, self._H, -1).reshape(-1, 4)
        return quat_rotate(qe, v.reshape(-1, 3), w_last=True).reshape(v.shape)

    def _rand_int(self, rng: Tuple[int, int], num: int) -> Tensor:
        lo, hi = int(rng[0]), max(int(rng[1]), int(rng[0]) + 1)
        return torch.randint(lo, hi, (num,), device=self.env.device).float()

    def _resample(self, env_ids: Tensor) -> None:
        num = env_ids.numel()
        if num == 0:
            return
        device = self.env.device
        self._win_start[env_ids] = self.env.progress_buf[env_ids].float()
        self._ramp[env_ids] = self._rand_int(self.config.ramp_steps, num)
        self._hold[env_ids] = self._rand_int(self.config.hold_steps, num)
        self._gap[env_ids] = self._rand_int(self.config.gap_steps, num)

        # Log-uniform contact stiffness per hand for this window (DR over the object stiffness).
        # Sampled first so the feasibility cap below can reference it. The upper bound follows the
        # stiffness curriculum (soft-first, then progressively stiffer).
        if self.config.randomize_K_v:
            u = torch.rand(num, self._H, device=device)
            self._K_v_env[env_ids] = torch.exp(self._logK_lo + u * (self._curriculum_logK_hi() - self._logK_lo))

        # Contact damping C_v = tau * K_v, tau log-uniform per hand (Kelvin-Voigt). Sampled AFTER K_v
        # so it scales with the (curriculum) stiffness just drawn; a stiff contact gets proportionally
        # more damping and the induced lead-relaxation time tau stays in-band. No-op (C_v=0) when off.
        if self.config.contact_damping:
            ut = torch.rand(num, self._H, device=device)
            tau = torch.exp(self._logtau_lo + ut * (self._logtau_hi - self._logtau_lo))
            self._C_v_env[env_ids] = tau * self._K_v_env[env_ids]

        raw = torch.randn(num, self._H, 3, device=device)
        self._F_dir_local[env_ids] = raw / raw.norm(dim=-1, keepdim=True).clamp_min(1e-6)
        _lo, _hi = self.config.episode_force_mag_range
        if self.config.per_episode_force and _hi > 0.0:
            # Sample the constant per-episode magnitude uniformly in [lo, hi] (user-dialable range).
            mag = _lo + torch.rand(num, self._H, device=device) * (_hi - _lo)
        elif self.config.per_episode_force and self.config.episode_force_mag > 0.0:
            mag = torch.full((num, self._H), float(self.config.episode_force_mag), device=device)
        else:
            mag = torch.rand(num, self._H, device=device) * self._curriculum_max_force()
        # Feasibility: required lead p* = mag / K_v must stay within a reachable hand excursion,
        # so cap mag at K_v * max_lead (SoftMimic scales the event down until feasible).
        mag = torch.minimum(mag, self._K_v_env[env_ids] * self.config.max_lead)
        on = (torch.rand(num, self._H, device=device) < self.config.force_prob).float()
        mag = mag * on
        # Drop sub-noise-floor commands to zero (nothing to sense/control below min_force).
        mag = torch.where(mag < self.config.min_force, torch.zeros_like(mag), mag)
        self._F_mag[env_ids] = mag

        # Per-episode CONTACT flag: with prob no_contact_prob a commanded hand is in FREE SPACE this
        # episode (spring off, F_meas=0, x_priv=x_ref, force reward gated). The command still shows
        # in the obs, so the policy learns "F_cmd>0 but F_meas=0 -> not in contact -> track, don't
        # lead." 0 prob -> always in contact.
        self._contact[env_ids] = (torch.rand(num, self._H, device=device) >= self.config.no_contact_prob).float()

        # WRENCH: sample the per-hand MOMENT (angular twin of the force draw). Random axis, magnitude in
        # the episode range (or [0, max_torque] windowed). Gated ON coupled to the SAME hand's force with
        # prob torque_couple_prob (a hand that pushes also twists), else independently. The per-step
        # combined effort cone (_apply_endpoint_kv) does the real feasibility; a coarse K_w*max_ang_lead
        # sample-time cap keeps the draw sane. No-op (zeros) when enable_torque is off.
        if self.config.enable_torque:
            rawT = torch.randn(num, self._H, 3, device=device)
            self._T_dir_local[env_ids] = rawT / rawT.norm(dim=-1, keepdim=True).clamp_min(1e-6)
            _loT, _hiT = self.config.episode_torque_mag_range
            if self.config.per_episode_force and _hiT > 0.0:
                magT = _loT + torch.rand(num, self._H, device=device) * (_hiT - _loT)
            elif self.config.per_episode_force:
                magT = torch.rand(num, self._H, device=device) * self.config.max_torque
            else:
                magT = torch.rand(num, self._H, device=device) * self.config.max_torque_windowed
            magT = torch.minimum(magT, self._K_w_env[env_ids] * self.config.max_ang_lead)
            on_force = (self._F_mag[env_ids] > 0.0).float()  # [num,H] hands already carrying a force
            onT_indep = (torch.rand(num, self._H, device=device) < self.config.force_prob).float()
            coupled = (torch.rand(num, 1, device=device) < self.config.torque_couple_prob).float()  # per env
            onT = coupled * on_force + (1.0 - coupled) * onT_indep
            magT = magT * onT
            magT = torch.where(magT < self.config.min_torque, torch.zeros_like(magT), magT)
            self._T_mag[env_ids] = magT

        # BIMANUAL coupling: for a fraction bimanual_prob of the (re)sampled envs, tie the RIGHT hand to
        # the LEFT so BOTH engage together with a matched magnitude + contact (a coherent simultaneous
        # two-handed event -- box grasp, bimanual push, etc.), which the independent force_prob gating
        # above only produces by chance. Each hand KEEPS its own independently drawn random push
        # direction (sampled above) -- NOT constrained to be opposite -- so arbitrary relative
        # directions are trained (robustness); an equal-and-opposite grasp is just one such draw.
        # Applied LAST so the coupled hand inherits the left hand's final (feasibility-capped, force-
        # gated) magnitude; in endpoint mode the per-step cap (_apply_endpoint_kv) re-checks each hand's
        # own torque cone, so the realized commands are only approximately matched -- fine, the force
        # reward tracks each hand's own F_cmd. Two hands only.
        if self.config.bimanual_prob > 0.0 and self._H == 2:
            b = env_ids[torch.rand(num, device=device) < self.config.bimanual_prob]  # bimanual env ids
            self._F_mag[b, 1] = self._F_mag[b, 0]  # matched magnitude -> both hands active together
            self._contact[b, 1] = self._contact[b, 0]  # both hands engage (or free) together
            if self.config.enable_torque:
                self._T_mag[b, 1] = self._T_mag[b, 0]  # matched moment on the coupled hand

        # Fresh per-episode measurement bias for the corrupted F_meas observation (training only).
        if self.config.randomize_meas_obs:
            self._F_meas_bias[env_ids] = torch.randn(num, self._H, 3, device=device) * self.config.meas_obs_bias_std
            self._F_meas_lag[env_ids] = 0.0

    def _obs_meas(self) -> Tensor:
        """Corrupt the clean measured force into the deployed sensor's statistics for the OBS
        (bias + noise + EMA lag), matching MCC. Reward force_err stays on the clean value.
        No-op under constant_force (inference) or when randomize_meas_obs is off."""
        if not self.config.randomize_meas_obs or self.config.constant_force:
            return self._F_meas_local
        a = float(self.config.meas_obs_lag_alpha)
        self._F_meas_lag = a * self._F_meas_local + (1.0 - a) * self._F_meas_lag
        noise = torch.randn_like(self._F_meas_local) * self.config.meas_obs_noise_std
        return self._F_meas_lag + self._F_meas_bias + noise

    def _push_force_history(self) -> None:
        """Roll the per-hand force obs history one step and write the current frame at index 0
        (newest-first, matching the processed-action history convention). The measured channel
        is the MCC-corrupted observation (_obs_meas); the commanded channel is exact."""
        self._F_cmd_hist = torch.roll(self._F_cmd_hist, 1, dims=1)
        self._F_cmd_hist[:, 0] = self._F_cmd_local
        self._F_meas_hist = torch.roll(self._F_meas_hist, 1, dims=1)
        self._F_meas_hist[:, 0] = self._obs_meas()

    def _envelope(self) -> Tensor:
        """Trapezoidal ramp/hold/ramp envelope in [0,1] per env."""
        t = self.env.progress_buf.float() - self._win_start
        ramp, hold = self._ramp, self._hold
        up = t / ramp
        down = 1.0 - (t - ramp - hold) / ramp
        e = torch.where(t < ramp, up, torch.where(t < ramp + hold, torch.ones_like(t), down))
        return e.clamp(0.0, 1.0)

    def _apply_force(self, F_ext_w: Tensor, tau_ext_w: "Optional[Tensor]" = None) -> bool:
        """Apply the reaction force (and, for the WRENCH channel, the reaction TORQUE) to the hand
        bodies. Returns True iff a real wrench was applied (IsaacLab or MuJoCo); False on backends
        without external-force support (e.g. IsaacGym at inference -> real object supplies the reaction).

        ``tau_ext_w`` [N,H,3] WORLD reaction moment (None -> zero, force-only, byte-identical). IsaacLab's
        ``set_external_force_and_torque`` already takes the torque argument (previously always zero); the
        MuJoCo branch writes it into ``xfrc_applied[bid, 3:6]``. Kept in lockstep with
        ``tasks/force_comp/control.py``, which applies a torque channel the same way.

        FRAME (resolved -- this used to be an unverified NOTE that omitted the flag). ``F_ext_w`` is
        WORLD frame, as is the x_priv lead it is the reaction to (``Kq^-1 J^T F_cmd`` is built in
        world). But IsaacLab documents this API's arguments as "External forces in bodies' LOCAL
        frame" and defaults ``is_global=False`` (isaaclab 2.3.0,
        ``assets/articulation/articulation.py``), so omitting the flag handed a world-frame vector
        to a link-frame API: the reaction rotated with the wrist instead of opposing the commanded
        lead. A rotation preserves magnitude, so the reward stayed self-consistent and the bug is
        invisible in training curves -- but the sim reaction did not oppose the lead the reference
        assumes, which is a sim-side error the policy then calibrates against. It also disagreed
        with the MuJoCo branch below, whose ``xfrc_applied`` IS world frame.

        BEHAVIOUR CHANGE: force_cntrl runs started after this commit are NOT curve-comparable to
        runs before it (including the shipped ``g1_force_x_priv_force_stock_gain`` baseline). Already
        trained/deployed checkpoints are unaffected -- the bug was sim-only, and hardware has no
        such flag. Kept in lockstep with ``tasks/force_comp/control.py``: IsaacLab applies the frame
        of the LAST call to ALL external wrenches, so the two components must agree or a
        ``tasks/force_dual`` run (which steps both) gets whichever frame ran last. Probed once so an
        isaaclab without the kwarg still runs (there the wrench is link-frame and this caveat
        stands). Applied on the next ``write_data_to_sim()`` the simulator issues."""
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
            tau_w = torch.zeros_like(F_ext_w) if tau_ext_w is None else tau_ext_w
            robot.set_external_force_and_torque(F_ext_w, tau_w, body_ids=self._il_body_ids, **kw)
            return True
        # MuJoCo: write world-frame forces into data.xfrc_applied (single env at inference).
        data = getattr(sim, "data", None)
        model = getattr(sim, "model", None)
        if data is not None and model is not None:
            import mujoco

            if self._mj_body_ids is None:
                self._mj_body_ids = [
                    mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, nm) for nm in self.config.hand_body_names
                ]
            f = F_ext_w[0].detach().cpu().numpy()  # [H,3], env 0
            t = None if tau_ext_w is None else tau_ext_w[0].detach().cpu().numpy()  # [H,3]
            for h, bid in enumerate(self._mj_body_ids):
                if bid >= 0:
                    data.xfrc_applied[bid, 0:3] = f[h]
                    if t is not None:
                        data.xfrc_applied[bid, 3:6] = t[h]
            return True
        return False

    # ------------------------------------------------------------------ lifecycle
    def reset(self, env_ids: Tensor):
        if self.config.constant_force:
            return
        self._F_meas_local[env_ids] = 0.0
        self._n_hat_w[env_ids] = 0.0
        self._force_err[env_ids] = 0.0
        self._F_cmd_hist[env_ids] = 0.0
        self._F_meas_hist[env_ids] = 0.0
        # WRENCH torque buffers (no-op values when enable_torque is off, since they stay zero).
        self._T_cmd_local[env_ids] = 0.0
        self._T_cmd_eff[env_ids] = 0.0
        self._T_meas_local[env_ids] = 0.0
        self._m_hat_w[env_ids] = 0.0
        self._torque_err[env_ids] = 0.0
        # Angular Kelvin-Voigt state: twist lead + finite-difference twist-rate history (angular twin of
        # the _e_lead / _p_prev reset). No new episode inherits a stale twist or angular velocity.
        self._e_ang[env_ids] = 0.0
        self._theta_prev[env_ids] = 0.0
        self._thetadot_ema[env_ids] = 0.0
        self._have_theta_prev[env_ids] = 0.0
        # Invalidate the whole-body IK warm-start for reset envs (new motion -> stale seed); NaN
        # rows make the solver re-seed those envs from the reference this step.
        if self._wb_seed_theta is not None:
            self._wb_seed_theta[env_ids] = float("nan")
        # Reset the contact-damping state (finite-difference lead history + reference-model lead) so a new
        # episode never inherits a stale relative velocity or lead. No-op when contact_damping is off.
        self._p_prev[env_ids] = 0.0
        self._pdot_ema[env_ids] = 0.0
        self._have_p_prev[env_ids] = 0.0
        self._e_lead[env_ids] = 0.0
        # Clear the cached brace lean so a reset env never credits one step with the PRIOR episode's
        # brace (the brace-credit measurement reads this a step before _update_x_priv refreshes it).
        self._brace_com_w[env_ids] = 0.0
        # Re-seed the balance-cap EMA to 1.0 so a new episode's first step returns s_raw (no carryover
        # of the prior episode's release state). No-op when the balance cap is off.
        self._balance_s_ema[env_ids] = 1.0
        self._resample(env_ids)

    def _curriculum_max_force(self) -> float:
        """Effective per-hand force ceiling under the magnitude curriculum (grows with steps)."""
        c = self.config
        if c.force_curriculum_steps <= 0:
            return c.max_force
        frac = min(self._global_step / c.force_curriculum_steps, 1.0)
        scale = c.force_curriculum_start + (1.0 - c.force_curriculum_start) * frac
        return c.max_force * scale

    def _curriculum_logK_hi(self) -> float:
        """Effective UPPER log-K bound under the stiffness curriculum (grows soft -> stiff)."""
        c = self.config
        if c.K_v_curriculum_steps <= 0:
            return self._logK_hi
        frac = min(self._global_step / c.K_v_curriculum_steps, 1.0)
        return self._logK_start_hi + (self._logK_hi - self._logK_start_hi) * frac

    def _curriculum_force_sigmas(self) -> Tuple[float, float]:
        """Current (sigma_x, sigma_F_max) for the force reward under the sigma curriculum."""
        c = self.config
        if c.force_sigma_curriculum_steps <= 0:
            return c.force_sigma_x_end, c.force_sigma_F_max_end
        frac = min(self._global_step / c.force_sigma_curriculum_steps, 1.0)
        sigma_x = c.force_sigma_x_start + (c.force_sigma_x_end - c.force_sigma_x_start) * frac
        sigma_F_max = c.force_sigma_F_max_start + (c.force_sigma_F_max_end - c.force_sigma_F_max_start) * frac
        return sigma_x, sigma_F_max

    def step(self):
        self._global_step += 1
        if self.config.constant_force and self.external_gate is not None:
            # Rebuild from the dial each step: multiplying last step's gated command would
            # compound a fade and permanently erase it after a zero gate. Gate BOTH wrench
            # channels before the constant-force branches return.
            g = self.external_gate.view(-1, 1, 1)
            self._F_cmd_local.copy_(self._F_cmd_local.new_tensor(self.config.constant_force_xyz).view(1, 1, 3) * g)
            self._F_cmd_eff.copy_(self._F_cmd_local)
            if self.config.enable_torque:
                self._T_cmd_local.copy_(self._T_cmd_local.new_tensor(self.config.constant_torque_xyz).view(1, 1, 3) * g)
                self._T_cmd_eff.copy_(self._T_cmd_local)
        if self.config.constant_force:
            if self.config.constant_force_via_spring:
                # Faithful closed-loop test: drive the FIXED command through the moving-anchor
                # spring (no windowing). The policy must lead the reference hand to build the
                # force; F_meas is the true spring reaction. Same spring math as the training
                # path below, but with e=1 (constant) and no resample.
                rs = self.env.simulator.get_robot_state()
                x_hand = rs.rigid_body_pos[:, self._hand_ids]  # [N,H,3] world
                anchor_rot = rs.rigid_body_rot[:, self._anchor_idx]  # [N,4]
                ref = self._reference_state()
                x_ref = ref.rigid_body_pos[:, self._hand_ids]  # [N,H,3] world (MOVING anchor)

                mag = self._F_cmd_local.norm(dim=-1, keepdim=True)  # [N,H,1]
                active = (mag > 1e-4).float()
                F_dir_local = self._F_cmd_local / mag.clamp_min(1e-6)
                R = calc_heading_quat(anchor_rot, w_last=True)
                R_inv = calc_heading_quat_inv(anchor_rot, w_last=True)
                n_w = self._rot(R, F_dir_local) * active  # push axis (world), 0 if inactive
                F_cmd_w = self._rot(R, self._F_cmd_local)

                # ENDPOINT-STIFFNESS mode: set K_v(q)/C_v(q) from the arm Jacobian (same pose-derived
                # impedance as training) AND -- for the x_priv-INPUT policy -- PUBLISH the joint-space lead
                # delta_theta so the redirected mimic goal is displaced to x_priv at INFERENCE exactly as
                # in training. Without this the goal collapses to x_ref (dof_priv_delta stays 0) and the
                # policy neither reaches the lead nor exerts the force. constant_force never sampled
                # _F_dir_local, so set it from the fixed command; RESET _F_cmd_eff from the dial each step
                # so the per-step feasibility cap inside _apply_endpoint_kv never compounds across steps.
                # _apply_endpoint_kv is a no-op unless endpoint stiffness + the whole-body IK are on, so
                # this preserves the plain (non-endpoint) via-spring test. The spring below still realizes
                # the force from the robot's ACTUAL lead (force_err compares to the dial _F_cmd_local).
                self._F_dir_local = F_dir_local
                self._F_cmd_eff = self._F_cmd_local.clone()
                # WRENCH: seed the moment direction / effective command from the constant_torque dial so
                # _apply_endpoint_kv (K_w + combined cone), _update_x_priv (twist target) and _measure_torque
                # all run exactly as in training. RESET _T_cmd_eff from the dial each step so the per-step
                # cap never compounds. No-op when enable_torque is off (_T_* stay zero).
                if self.config.enable_torque:
                    tmag = self._T_cmd_local.norm(dim=-1, keepdim=True)  # [N,H,1]
                    self._T_dir_local = self._T_cmd_local / tmag.clamp_min(1e-6)
                    self._T_cmd_eff = self._T_cmd_local.clone()
                self._apply_endpoint_kv(ref, active)
                self._apply_balance_cap(ref)  # mirror training: reconcile force <-> brace at inference

                p_max = self.config.force_clamp_scale * self.config.max_force / self._K_v_env.clamp_min(1e-6)
                raw_lead = self._lead_along_axis(x_hand, x_ref, n_w, F_dir_local, rs, ref)
                spring_bonus = self._brace_credit_along(F_dir_local, ref)  # brace credit -> spring term only
                f_along, p = self._contact_force_along(raw_lead, p_max, spring_bonus)  # Kelvin-Voigt (or pure spring)
                self._dbg_lead = p  # achieved anchor-relative lead (debug)
                F_meas_w = f_along.unsqueeze(-1) * n_w  # exerted force (world)
                # WRENCH: measure the exerted MOMENT (same closed-loop reaction as training) and apply BOTH
                # channels in one wrench call. None (force-only) when enable_torque is off.
                T_meas_w = self._measure_torque(rs, ref)
                self._apply_force(-F_meas_w, None if T_meas_w is None else -T_meas_w)  # reaction on the hand

                self._force_err = ((F_meas_w - F_cmd_w) * n_w).sum(dim=-1)
                self._n_hat_w = n_w
                self._F_meas_local = self._rot(R_inv, F_meas_w)
                # Reuse the same reference for contact, feasibility and IK (one terrain solve).
                self._update_x_priv(ref)
                self._push_force_history()
                return
            if not self.config.constant_force_apply_wrench:
                # deploy: fixed command, no virtual spring; F_meas filled by the deploy runner (MCC)
                self._F_meas_local[:] = 0.0
                self._n_hat_w[:] = 0.0
                self._force_err[:] = 0.0
                self._push_force_history()
                return
            # sim test: realize the fixed command as a real external wrench so the body is
            # genuinely loaded. The hand exerts F_cmd on a virtual object; the object's reaction
            # (-F_cmd) is applied to the hand. F_meas == F_cmd by construction (ideal force
            # source, no independent sensor); force_err is therefore ~0.
            rs = self.env.simulator.get_robot_state()
            anchor_rot = rs.rigid_body_rot[:, self._anchor_idx]  # [N,4]
            R = calc_heading_quat(anchor_rot, w_last=True)
            F_cmd_w = self._rot(R, self._F_cmd_local)  # world command
            mag = self._F_cmd_local.norm(dim=-1, keepdim=True)  # [N,H,1]
            active = (mag > 1e-4).float()
            n_w = F_cmd_w / mag.clamp_min(1e-6) * active  # world push axis, 0 if inactive
            applied = self._apply_force(-F_cmd_w * active)  # object reaction on the hand
            self._F_meas_local[:] = self._F_cmd_local if applied else 0.0
            self._n_hat_w[:] = n_w if applied else 0.0
            self._force_err[:] = 0.0
            self._push_force_history()
            return

        if self.config.per_episode_force:
            # Constant force for the whole episode (sampled once at reset). _F_cmd_local is the
            # OBSERVED command (final magnitude); _F_cmd_eff is what drives x_priv + the force
            # reward -- equal to it unless the onset ramp is on.
            self._F_cmd_local[:] = self._F_mag.unsqueeze(-1) * self._F_dir_local  # [N,H,3] obs (final)
            if self.config.force_onset_ramp:
                # SoftMimic velocity-bounded onset: ramp 0->F_peak over ramp_frames =
                # (F_peak/(K_v*v_target))/dt per hand, clocked by progress_buf (0 at reset = the
                # sampled start timestep). Bounds the required hand-lead speed to <= v_target.
                ramp_frames = (
                    self._F_mag / (self._K_v_env.clamp_min(1e-6) * self.config.force_v_target) / max(self._dt, 1e-6)
                ).clamp_min(
                    1.0
                )  # [N,H]
                frac = (self.env.progress_buf.float().unsqueeze(-1) / ramp_frames).clamp(0.0, 1.0)  # [N,H]
                self._F_cmd_eff[:] = frac.unsqueeze(-1) * (self._F_mag.unsqueeze(-1) * self._F_dir_local)
            else:
                self._F_cmd_eff[:] = self._F_cmd_local
        else:
            e = self._envelope()  # [N]
            self._F_cmd_local[:] = e.view(-1, 1, 1) * (self._F_mag.unsqueeze(-1) * self._F_dir_local)
            self._F_cmd_eff[:] = self._F_cmd_local  # windowed: envelope already ramps; obs==target
        # WRENCH: set the MOMENT command (per-episode constant, or windowed by the same envelope). No
        # onset ramp / no damping in this quasi-static grasp version -> obs == target.
        if self.config.enable_torque:
            if self.config.per_episode_force:
                self._T_cmd_local[:] = self._T_mag.unsqueeze(-1) * self._T_dir_local
            else:
                eT = self._envelope()
                self._T_cmd_local[:] = eT.view(-1, 1, 1) * (self._T_mag.unsqueeze(-1) * self._T_dir_local)
            self._T_cmd_eff[:] = self._T_cmd_local
        # EXTERNAL GATE (dual-mode sharding). Zero the command on envs where another force branch
        # owns the hands this step. Applied HERE, before `active`, so it propagates all the way
        # through: active=0 -> n_hat=0 -> gdir=0 -> dof_priv_delta=0 -> the goal collapses to x_ref,
        # and F_meas=0 -> no reaction wrench. That collapse is exactly what makes one goal tensor
        # serve both the exertion and the compensation teacher. See tasks/force_dual/control.py.
        if self.external_gate is not None:
            g = self.external_gate.view(-1, 1, 1)
            self._F_cmd_local.mul_(g)
            self._F_cmd_eff.mul_(g)
            if self.config.enable_torque:
                self._T_cmd_local.mul_(g)
                self._T_cmd_eff.mul_(g)
        active = (self._F_cmd_local.norm(dim=-1, keepdim=True) > 1e-4).float()  # [N,H,1]

        rs = self.env.simulator.get_robot_state()
        x_hand = rs.rigid_body_pos[:, self._hand_ids]  # [N,H,3] world
        anchor_rot = rs.rigid_body_rot[:, self._anchor_idx]  # [N,4]
        # TerrainForceControl supplies the conformed world pose before any wrench calculations.
        ref = self._reference_state()
        x_ref = ref.rigid_body_pos[:, self._hand_ids]  # [N,H,3] world (MOVING anchor)

        # ENDPOINT-STIFFNESS mode: derive K_v(q)/C_v(q) from the arm Jacobian at the reference config and
        # cap the effective command by the torque cone + command range. Must run BEFORE p_max / the spring
        # (which read _K_v_env) and BEFORE F_cmd_w / _update_x_priv (which read the capped _F_cmd_eff).
        self._apply_endpoint_kv(ref, active)
        # SUPPORT-POLYGON balance cap: reconcile the CoM brace <-> force so x_priv stays statically
        # consistent. Runs AFTER the endpoint cap (scales its cone/reach-capped command + dof_priv_delta).
        self._apply_balance_cap(ref)

        R = calc_heading_quat(anchor_rot, w_last=True)
        R_inv = calc_heading_quat_inv(anchor_rot, w_last=True)
        n_w = self._rot(R, self._F_dir_local) * active  # push axis (world), 0 if inactive
        F_cmd_w = self._rot(R, self._F_cmd_eff)  # reward target uses the (ramped) effective command

        # one-sided directional contact against the moving reference hand (per-hand stiffness, and
        # per-hand damping when contact_damping: F_along = K_v*p + C_v*p_dot -- Kelvin-Voigt).
        p_max = self.config.force_clamp_scale * self.config.max_force / self._K_v_env.clamp_min(1e-6)  # [N,H]
        raw_lead = self._lead_along_axis(x_hand, x_ref, n_w, self._F_dir_local, rs, ref)
        spring_bonus = self._brace_credit_along(self._F_dir_local, ref)  # brace credit -> spring term only
        f_along, p = self._contact_force_along(raw_lead, p_max, spring_bonus)  # [N,H]
        self._dbg_lead = p  # achieved anchor-relative lead (debug)
        # Gate the force by the contact flag: a FREE-SPACE (no-contact) hand exerts/feels no force
        # no matter how far/fast it leads (there is nothing to push), so F_meas = 0 there.
        F_meas_w = (f_along * self._contact).unsqueeze(-1) * n_w  # exerted force (world)
        # WRENCH: measure the exerted MOMENT (before applying, so ONE wrench call carries both channels).
        T_meas_w = self._measure_torque(rs, ref)  # [N,H,3] world moment, or None when off
        self._apply_force(-F_meas_w, None if T_meas_w is None else -T_meas_w)  # reaction on the hand

        self._force_err = ((F_meas_w - F_cmd_w) * n_w).sum(dim=-1)  # n_w=0 -> 0 when inactive
        self._n_hat_w = n_w
        self._F_meas_local = self._rot(R_inv, F_meas_w)
        self._update_x_priv(ref)

        if not self.config.per_episode_force:
            # Windowed mode only: re-sample on window completion. Per-episode force holds until reset.
            t = self.env.progress_buf.float() - self._win_start
            done = (t >= 2.0 * self._ramp + self._hold + self._gap).nonzero(as_tuple=False).flatten()
            self._resample(done)
        self._push_force_history()

    def populate_context(self, ctx: "EnvContext") -> None:
        # Publish the curriculum sigmas as 0-dim DEVICE TENSORS, not Python floats: the reward
        # compute_func is torch.compiled, and a scalar arg whose VALUE changes every step (the
        # curriculum ramps continuously) would guard-fail and recompile every step (or bake the
        # first value and freeze the curriculum). A tensor is guarded on shape/dtype/device only,
        # so the value flows through and updates each step without recompilation.
        _sx, _sF = self._curriculum_force_sigmas()
        sigma_x = torch.tensor(_sx, device=self.env.device, dtype=torch.float32)
        sigma_F_max = torch.tensor(_sF, device=self.env.device, dtype=torch.float32)
        ctx.hand_force = HandForceContext(
            force_cmd=self._F_cmd_local,
            force_meas=self._F_meas_local,
            n_hat_w=self._n_hat_w,
            force_err=self._force_err,
            force_cmd_hist=self._F_cmd_hist,
            force_meas_hist=self._F_meas_hist,
            k_v=self._K_v_env,
            x_priv_bodies=self._x_priv_bodies,
            x_priv_rot=self._x_priv_rot,
            x_priv_vel=self._x_priv_vel,
            c_v=self._C_v_env,
            sigma_x=sigma_x,
            sigma_F_max=sigma_F_max,
            contact=self._contact,
            dof_priv_delta=self._dof_priv_delta,
            xpriv_anchor_rot_delta=self._xpriv_anchor_rot_delta,
            xpriv_anchor_pos_delta=self._xpriv_anchor_pos_delta,
            torque_cmd=self._T_cmd_local,
            torque_meas=self._T_meas_local,
            m_hat_w=self._m_hat_w,
            torque_err=self._torque_err,
            k_w=self._K_w_env,
            x_priv_ang_vel=self._x_priv_ang_vel,
        )
        # Per-step force diagnostics for env 0: commanded vs measured per-hand force
        # (torso-yaw frame, N), plus the signed push-axis error. Enable with
        # HAND_FORCE_DEBUG=1 (or =N to print every N steps).
        dbg = os.environ.get("HAND_FORCE_DEBUG")
        if dbg:
            every = int(dbg) if dbg.isdigit() and int(dbg) > 0 else 1
            if int(self.env.progress_buf[0].item()) % every == 0:
                cmd = self._F_cmd_local[0].detach().cpu().numpy().round(2)
                meas = self._F_meas_local[0].detach().cpu().numpy().round(2)
                err = self._force_err[0].detach().cpu().numpy().round(2)
                print(f"[hand_force] cmd(N)={cmd.tolist()} meas(N)={meas.tolist()} err(N)={err.tolist()}", flush=True)
                if self.config.enable_torque:
                    tcmd = self._T_cmd_local[0].detach().cpu().numpy().round(2)
                    tmeas = self._T_meas_local[0].detach().cpu().numpy().round(2)
                    terr = self._torque_err[0].detach().cpu().numpy().round(2)
                    kw = self._K_w_env[0].detach().cpu().numpy().round(1)
                    print(
                        f"[hand_torque] cmd(N.m)={tcmd.tolist()} meas(N.m)={tmeas.tolist()} "
                        f"err(N.m)={terr.tolist()} K_w(N.m/rad)={kw.tolist()}",
                        flush=True,
                    )
                # ACTIVE FORCE MODE (so a zero cmd is unambiguous): constant_force holds a fixed dial
                # (windowed/per-episode disabled); per_episode_force = one constant force per episode;
                # else WINDOWED (ramp/hold/gap). If cmd is 0 with constant_force=True the dial is just 0.
                print(
                    f"[mode] constant_force={self.config.constant_force} "
                    f"per_episode_force={self.config.per_episode_force} "
                    f"max_force={self.config.max_force} force_prob={self.config.force_prob}",
                    flush=True,
                )
                # x_priv sanity: intended lead offset vs the IK'd x_priv lead, the IK residual, and
                # the robot's ACHIEVED anchor-relative lead (the spring p). If x_priv is correct:
                # x_priv_lead ~= offset and ik_resid ~= 0; achieved_lead should climb toward offset
                # as the policy learns to push (0 while untrained).
                if self._x_priv_bodies is not None and self._x_priv_target is not None:
                    xp = self._x_priv_bodies[0, self._hand_ids]  # [H,3] IK'd hand pos
                    tgt = self._x_priv_target[0]  # [H,3] intended target
                    xref = self._x_ref_hand[0]  # [H,3] reference hand
                    off = (tgt - xref).norm(dim=-1).detach().cpu().numpy().round(3).tolist()
                    xpl = (xp - xref).norm(dim=-1).detach().cpu().numpy().round(3).tolist()
                    ikr = (xp - tgt).norm(dim=-1).detach().cpu().numpy().round(4).tolist()
                    ach = (
                        self._dbg_lead[0].detach().cpu().numpy().round(3).tolist()
                        if self._dbg_lead is not None
                        else "n/a"
                    )
                    print(
                        f"[x_priv] offset(m)={off} x_priv_lead(m)={xpl} ik_resid(m)={ikr} achieved_lead(m)={ach}",
                        flush=True,
                    )
                # Balance cap: the shared force scale s (1 = feasible, <1 = force reduced to fit the
                # support polygon), the ray distance to the boundary, and effective vs dialed force norm.
                if self._balance_s is not None:
                    # inf when there is no force (Delta ~ 0 -> no polygon face to ray-cast); s is still 1
                    # via the dmag<1e-6 guard, so it's cosmetic -- show "n/a(no force)" instead of inf.
                    def _fmt(x):
                        if x is None:
                            return "n/a"
                        return round(x, 3) if math.isfinite(x) else "n/a(F=0)"

                    s_b = round(float(self._balance_s[0].item()), 3)
                    db = _fmt(float(self._balance_dbound[0].item())) if self._balance_dbound is not None else "n/a"
                    feff = self._F_cmd_eff[0].norm(dim=-1).detach().cpu().numpy().round(2).tolist()
                    fdial = self._F_cmd_local[0].norm(dim=-1).detach().cpu().numpy().round(2).tolist()
                    df = _fmt(self._dbg_d_front)
                    dr = _fmt(self._dbg_d_rear)
                    cf = _fmt(self._dbg_com_foot)
                    print(
                        f"[balance] s={s_b} d_boundary(m)={db} (front={df} rear={dr}) com_foot(m)={cf} "
                        f"F_eff(N)={feff} F_dial(N)={fdial}",
                        flush=True,
                    )
                # FULL x_priv GOAL check: the goal carries a torso bend (bend_deg) + joint delta (dof_rad),
                # and the obs-builder composition reproduces the IK's x_priv torso rot (err_deg ~ 0). A
                # LARGE err_deg means the quaternion convention in the builder is wrong -> DO NOT train.
                if self._dbg_goal_err_deg is not None:
                    print(
                        f"[goal] dof_delta(rad)={round(self._dbg_goal_dof, 3)} "
                        f"torso_bend(deg)={round(self._dbg_goal_bend_deg, 2)} "
                        f"anchor_compose_err(deg)={round(self._dbg_goal_err_deg, 3)}",
                        flush=True,
                    )

    # ------------------------------------------------------------------ visualization
    def create_visualization_markers(self, headless: bool) -> "dict[str, VisualizationMarkerConfig]":
        """Green arrow per hand along the exerted-force push axis n_hat, plus (when compute_x_priv)
        two whole-body dot trajectories: RED = the raw reference ``x_ref`` (straight from the motion
        ``.pt``), YELLOW = the force-adjusted privileged target ``x_priv`` (hand led by F/K_v + the
        CoP-aware CoM brace) -- i.e. the goal the policy is driven to track. Where no force is active
        the two coincide; under load the yellow hand/arm/torso dots separate from the red by the lead.

        Rendered by whichever backend supports the shared marker abstraction (IsaacLab's arrow_x.usd /
        spheres; MuJoCo's user_scn mjGEOM_ARROW / mjGEOM_SPHERE).
        """
        if headless:
            return {}
        markers = {
            "hand_force_arrows": VisualizationMarkerConfig(
                type="arrow",
                color=(0.1, 0.9, 0.1),
                markers=[MarkerConfig(size="regular") for _ in range(self._H)],
            )
        }
        if self.config.compute_x_priv:
            nb = len(self.env.robot_config.kinematic_info.body_names)
            markers["ref_bodies"] = VisualizationMarkerConfig(
                type="sphere",
                color=(1.0, 0.0, 0.0),  # RED: reference trajectory (x_ref from the .pt)
                markers=[MarkerConfig(size="tiny") for _ in range(nb)],
            )
            markers["x_priv_bodies"] = VisualizationMarkerConfig(
                type="sphere",
                color=(1.0, 1.0, 0.0),  # YELLOW: force-adjusted privileged target x_priv (policy goal)
                markers=[MarkerConfig(size="tiny") for _ in range(nb)],
            )
        return markers

    def get_markers_state(self) -> "dict[str, MarkerState]":
        """Place each arrow at its hand, oriented from the marker's canonical +X axis
        onto the world push axis n_hat (the direction the hand pushes the object)."""
        if self.env.simulator.headless:
            return {}

        rs = self.env.simulator.get_robot_state()
        x_hand = rs.rigid_body_pos[:, self._hand_ids]  # [N,H,3] world
        n_w = self._n_hat_w  # [N,H,3] world push axis, 0 when no force is active
        norm = torch.linalg.vector_norm(n_w, dim=-1)  # [N,H]
        active = norm > 1e-4

        x_axis = torch.zeros_like(n_w)
        x_axis[..., 0] = 1.0
        # Unit direction; fall back to +X where inactive so the quaternion is well-defined
        # (those arrows are hidden below anyway).
        n_unit = torch.where(active.unsqueeze(-1), n_w / norm.clamp_min(1e-6).unsqueeze(-1), x_axis)
        orient = quat_from_two_vectors(x_axis, n_unit, w_last=True)  # [N,H,4] xyzw

        # Hide inactive-hand arrows by throwing them far below the ground.
        pos = x_hand.clone()
        pos[~active] = -1e6

        states = {
            "hand_force_arrows": MarkerState(
                translation=pos.view(self.env.num_envs, -1, 3),
                orientation=orient.view(self.env.num_envs, -1, 4),
            )
        }
        # RED reference-trajectory dots and YELLOW force-adjusted x_priv dots (both in the aligned
        # sim-world frame). Only present once _update_x_priv has run (compute_x_priv); skip otherwise.
        # Spheres carry an IDENTITY orientation (xyzw) -- the renderer's _update_markers converts every
        # marker set's orientation (xyzw_to_wxyz), so a None would crash there.
        ne = self.env.num_envs

        def _dots(bodies: Tensor) -> MarkerState:
            t = bodies.view(ne, -1, 3)
            q = torch.zeros(t.shape[0], t.shape[1], 4, device=t.device, dtype=t.dtype)
            q[..., 3] = 1.0  # identity quaternion (xyzw)
            return MarkerState(translation=t, orientation=q)

        if self.config.compute_x_priv and self._x_ref_bodies_aligned is not None:
            states["ref_bodies"] = _dots(self._x_ref_bodies_aligned)
        if self.config.compute_x_priv and self._x_priv_bodies is not None:
            states["x_priv_bodies"] = _dots(self._x_priv_bodies)
        return states
