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
"""Stock-gain force exertion through an adapted whole-body reference.

Builds endpoint compliance, balance-aware bracing, Cartesian keypoint goals,
upper-body tracking, and the PPO actor. Builders return fresh configs; wrench
variants apply their orientation settings to those configs explicitly."""

import argparse
import os

import torch
from protomotions.robot_configs.base import RobotConfig
from protomotions.simulator.base_simulator.config import SimulatorConfig

from experiments.force_cntrl import mlp_bm_force_priv_teacher as _base

# Inherit the STOCK-gain direct-RL force teacher (x_priv tracking, force reward, rich obs, from-scratch
# exploration, NO arm-gain override) VERBATIM; swap sampled-K_v -> endpoint K_v, add the x_priv goal +
# damping/brace/bimanual, re-match the force envelope to the soft arm, and revert to a plain MLP.


# --- STOCK-arm force envelope (re-matched DOWN from the base's 10-50 N; ~K_arm*max_lead ceiling) ---
FORCE_MAG_RANGE = (3.0, 9.0)  # N; K_arm(~57) * max_lead(0.15) ~= 8.5 N reachable ceiling under the brace
FORCE_MSE_SCALE = 9.0  # N; MSE force-reward scale ~ F_max (matched to the reachable soft-arm envelope)
# WINDOWED-force schedule (trains on/off + contact make/break transitions). max_force is the windowed
# per-window ceiling (windowed samples [0, max_force]); ramp/hold/gap define the trapezoid (ramp up,
# hold, ramp down, then a zero gap). ~50 Hz control: ramp 0.2-0.6 s, hold 0.6-1.8 s, gap 0.4-1.2 s.
MAX_FORCE = 9.0  # N; = reachable ceiling (K_arm*max_lead)
RAMP_STEPS = (10, 30)  # steps to ramp force UP (and, symmetric, DOWN)
HOLD_STEPS = (30, 90)  # steps to hold peak force
GAP_STEPS = (20, 60)  # zero-force steps between windows (x_ref tracking)
# Reachability: upper_body_brace locks the legs+pelvis, so the arm+waist must source the whole hand
# lead -> the 0.25 m lead is beyond the arm-alone reach (ik_resid ~0.11 m). 0.15 m is reachable
# (ik_resid ~0.02). With the soft K_v this caps the reachable force to ~K_v*0.15 (see the force range).
MAX_LEAD = 0.15  # m; arm-alone reachable hand lead under the upper-body brace (was 0.25, unreachable)
COM_SHIFT_MAX = 0.12  # m; smaller reaction than the stiff arm -> less brace lean
HAND_PRIV_TRACK_SIGMA = 0.13  # m; coarse hand->x_priv guide spans the 0.15 m lead (~0.9*max_lead)
WB_IK_ITERS = 10  # warm-started DLS iters for the leg-locked constrained solve (was 7)
# B1. HAND-ORIENTATION IK TASK (identical to the kp=40 twin). Without it the hand is a POSITION-ONLY
# 3-DOF task on a 7-DOF arm, so the four redundant DOFs -- overwhelmingly the WRIST -- are pinned only
# by the IK's w_posture (0.01, the weakest weight in the solver). Whatever wrist rotation the DLS lands
# on is then taught to the policy TWICE: as the goal (publish_full_xpriv_goal ships theta - theta_ref
# for every DOF) and as the reward target (compute_relative_body_ori_priv_rew overwrites the reference
# wrist rows with x_priv_rot). Pinning the hand to its REFERENCE rotation while its POSITION is
# displaced by the lead fixes both, and is the right physics: a hand pushing along n_hat has no reason
# to twist. Measured on the G1 at a 0.15 m lead: hand-orientation drift 2.91 deg -> 0.04 deg, for
# +0.3 mm of hand-position residual.
WB_IK_HAND_ORI_WEIGHT = 0.75  # 0.0 reverts to the legacy position-only hand

# --- endpoint-stiffness / x_priv-goal knobs (identical to the kp=40 recipe) ---
ENDPOINT_KV_CLAMP = (40.0, 400.0)  # N/m; floor+cap on the estimated K_v (singularity guard)
ENDPOINT_FORCE_CONE_FRAC = 0.7  # gamma: fraction of the torque-cone ceiling allowed as F_cmd
DOF_PRIV_DELTA_SCALE = 2.0  # series-compliance compensation (the "half-force" fix; k_a == K_v -> 2.0)
BRACE_CREDIT_FRAC = 0.5  # credit half the CoM brace to the static force (eases the arm's reach)
# --- support-polygon balance cap (identical to the kp=40 recipe): reconcile the CoM brace <-> sampled
# force so the shifted CoM lands inside the planted feet's support polygon (statically-consistent x_priv;
# infeasible forces scaled down per-pose). ---
BALANCE_FEASIBILITY_CAP = True
COM_STABILITY_MARGIN = 0.02  # m; support-polygon safety erosion
# G1 sole geometry measured from the ankle_roll_link contact spheres (toe +0.12 / heel -0.05 / y +/-0.03):
FOOT_HALF_LENGTH = 0.085  # m; (0.12 - (-0.05))/2 fore-aft half-length
FOOT_HALF_WIDTH = 0.03  # m; lateral half-width
FOOT_CENTER_OFFSET = 0.035  # m; sole centroid ahead of the ankle origin (toe-heel asymmetry)
BALANCE_EMA_ALPHA = 0.15  # symmetric EMA smoothing of s over stance<->swing (smaller=smoother; 1.0=off)
BALANCE_MIN_SCALE = 0.25  # floor on s so F_eff never collapses to 0 mid-swing (dynamic gait absorbs it)
COP_COUNTERBALANCE = True  # CoP/ankles counterbalance first; torso leans only the residual (ZMP target)
# --- upper-body brace (loco-manipulation decoupling): lower body tracks the reference gait, the upper
# body (waist bend + arm reach) supplies the force + CoM shift instead of tilting the whole base. ---
UPPER_BODY_BRACE = True
BRACE_LEG_POSTURE_WEIGHT = 0.4  # anchor leg hinges to the reference (vs w_posture 0.01)
BRACE_BASE_POS_WEIGHT = 0.4  # pin the pelvis to the reference (vs w_base_pos 0.004)
# --- exploration: full x_priv goal => TRACKING task, so use the mimic's tight arm logstd base (-2.9)
# instead of the -1.3 force-discovery inflation (see agent_config). Stock gains -> no kp shift. ---
_MIMIC_ARM_LOGSTD_BASE = -2.9  # mimic's tight arm-exploration init
# --- deploy smoothness (HARDWARE JITTER FIX) -- the same "it's a tracking task now" argument that
# reverted the arm logstd above, carried through to the two knobs it was never applied to. Both revert
# to the mimic recipe's values; see agent_config for the measurement that motivated them. ---
L2C2_LAMBDA = 1.0  # was 0.2; the mimic's full strength
ACTOR_LR = 2e-5  # was 6e-5 (inherited force-DISCOVERY lr); the mimic/fine-tune lr
# --- Kelvin-Voigt contact damping ---
CONTACT_TAU_RANGE = (0.04, 0.15)  # s; lead-relaxation time band
SMOOTH_CONTACT_BETA = 120.0  # 1/m; softplus one-sided-contact knee
DAMPER_VEL_EMA_ALPHA = 0.3  # EMA on the finite-difference p_dot
BODY_LIN_VEL_SIGMA = 1.0  # m/s; body-velocity tracking width
# --- bimanual two-handed sampling ---
BIMANUAL_PROB = 0.3
# --- anti-shake: SONIC's deadzone angular-velocity penalty. The DEADZONE leaves slow/basic motion
# (< deadzone rad/s) free and only damps faster shake.
#
# CUT TO TRUE SONIC PARITY, matching the kp=40 twin. It was ("wrist", "rubber_hand", "head") at -8e-3,
# and the kernel SUMS over bodies, so on the G1 that substring set matched NINE bodies --
# wrist_roll/pitch/yaw x2, both hands, head -- versus SONIC's three (both wrist_yaw links + head) at
# -5e-3, i.e. ~4.8x SONIC's damping pressure. On the kp=40 run (ha1k5hwm) that term was the largest
# single gainer (+0.22) while wrist_ori_track sat at 0.017: the policy had found that damping the wrist
# pays ~47x better than rotating it to the reference. "wrist" also matched wrist_PITCH and wrist_ROLL,
# so it taxed exactly the joints that set hand pitch/yaw -- the correction B3 exists to reward.
# rubber_hand is a rigid child of wrist_yaw and duplicated its angular velocity.
ANTI_SHAKE_WEIGHT = -5e-3  # SONIC's release weight (was -8e-3)
ANTI_SHAKE_DEADZONE = 1.5  # rad/s; angular speed below this is unpenalized (basic motion), above is damped
ANTI_SHAKE_BODY_KEYS = ("wrist_yaw", "head")  # SONIC's exact set: both wrist_yaw links + head (3 bodies)
# B3. TIGHT WRIST-ORIENTATION TRACKING. The only orientation reward is the full-body relative_body_ori:
# a mean over all 33 bodies at sigma 0.4, in which a 20 deg wrist error moves the reward well under 1%.
# upper_body_track (the SONIC tracking_vr_5point_local port) is POSITION-only. This is its orientation
# twin over the wrist + hand bodies, retargeted onto x_priv like every other tracking term.
#
# SIGMA 0.4, NOT 0.2 -- carried over from the kp=40 twin's first two runs. At 0.2 the measured error
# (23 deg on ha1k5hwm) sat on the Gaussian's flat floor: the term was worth 0.3% of total reward no
# matter what the arm did. 0.4 (the full-body width) gives ~5x the gradient at that operating point.
# NOTE the follow-up run (b3ucmnno) showed the sigma widen + anti-shake cut did NOT reduce the physical
# error (23 deg -> 31 deg), which is what motivates running this STOCK-GAINS twin as the control: see
# the module docstring.
#
# FRAME SWITCHED TO SONIC'S (tracking_local_vr_2wrists_ori_error), matching the kp=40 twin. It
# divides out the FULL anchor quaternion on both sides -- wrist relative to the TORSO -- instead of
# only the heading. The x_priv brace deliberately pitches the torso, so under the yaw-only
# convention a correctly-posed wrist scored an error equal to the brace lean.
WRIST_ORI_TRACK_WEIGHT = 1.0
WRIST_ORI_TRACK_SIGMA = 0.4  # rad; matches the full-body relative_body_ori width
WRIST_ORI_BODY_KEYS = ("wrist_yaw", "rubber_hand")  # the hand pose itself, not the whole arm chain
# --- SONIC upper-body ports (tasks/common/sonic_upper_body_rewards.py); identical to the kp=40 twin
# so this stays a pure GAINS control. See that file's constants block for the full rationale. ---
# (2) PER-BODY WEIGHTED relative_body_ori (SONIC tracking_relative_body_ori_weighted_error).
# HELD UNIFORM (inert) ON PURPOSE. Up-weighting the wrist rows here amplifies a CONTAMINATED
# measurement: this kernel is heading-relative, so torso-pitch mismatch is charged to every body,
# and a 20 deg mismatch alone reads as ~26 deg of wrist "error". Weighting that 3x would have
# tripled the torso-tracking error's contribution at the wrist rows, not sharpened the wrist. Wrist
# emphasis belongs in wrist_ori_track, which measures in the torso frame where the confound is
# absent. Set e.g. {"wrist_yaw": 3.0} only if you also move this kernel to the torso frame.
RELATIVE_BODY_ORI_WEIGHTS: dict[str, float] = {}
# (3a) HEAD orientation in the anchor frame. SONIC hardcodes ["torso_link"] and calls it the head,
# but torso_link IS this robot's anchor, so a literal port measures the anchor against itself and is
# identically zero -- ported onto the real head link instead.
HEAD_ORI_TRACK_WEIGHT = 0.3
HEAD_ORI_TRACK_SIGMA = 0.4  # rad
HEAD_ORI_BODY_KEYS = ("head",)
# (3b) UPRIGHT penalty, HEAD ONLY -- on the torso it would fight the CoP-aware CoM lean that x_priv
# exists to produce.
UPRIGHT_PENALTY_WEIGHT = -0.05
UPRIGHT_PENALTY_BODY_KEYS = ("head",)
# C2. CARTESIAN KEYPOINT GOAL (SONIC vr_3point_local_target + _orn_target). The goal is reduced-coords
# only -- joint angles + anchor rot/height -- so the actor must run FK through a 7-link chain to know
# where its hand is supposed to BE. SONIC feeds the Cartesian target directly alongside the joint-space
# command. See tasks/common/keypoint_goal_obs.py for the frame and the x_priv displacement.
#
# BREAKS THE SHARED ONNX INPUT CONTRACT (adds an actor input), exactly as on the kp=40 twin. Set False
# to keep this policy swap-compatible with the rich-obs mimic.
KEYPOINT_GOAL = True
KEYPOINT_BODY_KEYS = ("rubber_hand", "head")
# Indices INTO the mimic control's future window (FUTURE_STEPS = [1,2,3,4,8,12,16,20]), not raw step
# counts: near / near-mid / mid / far = reference steps 1, 3, 8, 20.
KEYPOINT_FUTURE_IDX = [0, 2, 4, 7]
_KEYPOINT_GOAL_KEY = "local_keypoint_target_poses"
# --- L2C2 LOWER-BODY EXCLUSION (output-side split, orthogonal to J3's input-side one). A gait is a
# LIMIT CYCLE -- a sharp action change across a contact transition -- which is exactly the sensitivity
# L2C2 penalizes, so a single scalar bound over all 29 action dims lands on the legs as damping.
# ProtoMotions takes per-action-dim weights now (L2C2Config.action_weights); the 12 leg DOFs are zeroed.
# Lambda is rescaled by n_kept/n_total in agent_config so the per-dim pressure on the remaining 17
# (waist + arm) dims is UNCHANGED -- without it the weighted mean would concentrate the full lambda on
# the arms. Keep L2C2_EXCLUDE_GOAL_PAIR OFF alongside this: the goal pair is the input path of the
# IMU -> anchor-ori -> action -> IMU loop the legs close, and stacking both exclusions removes both
# halves of the only thing bounding it.
L2C2_EXCLUDE_LOWER_BODY = True
_LEG_DOF_PATTERNS = ("hip", "knee", "ankle")  # the 12 leg DOFs exempted from the Lipschitz bound

# --- ARM JITTER on the SOFT arm (deploy fix). Root cause: BeyondMimic action_scale = effort/kp, so the
# STOCK arm converts actor output into joint TARGET by 25/14.25 = 1.75 rad (vs 25/40 = 0.625 at the
# hw-tuned kp) -- a 2.8x LARGER lever. Identical network noise-sensitivity therefore produces 2.8x more
# joint-target jitter here than on the kp=40 sibling, which is why that recipe can run L2C2 OFF and this
# one cannot. Raising L2C2 to fix it costs arm RESPONSIVENESS (it is a global gain bound and cannot tell
# a real goal change from sensor noise), which is the trade that made high-lambda unusable. The three
# knobs below attack the noise gain WITHOUT that trade; L2C2 stays as the coarse backstop.
#
# J1. dof_vel OBSERVATION NOISE 0.5 -> 0.7 rad/s. dof_vel is the highest-gain jitter channel (on hardware
#     it is finite-differenced encoder data, far noisier than dof_pos) and 0.5 understates it. Training
#     against a noisier dof_vel makes the policy DOWN-WEIGHT that input -- it learns to filter instead of
#     being forbidden to react, so it costs nothing in GOAL responsiveness.
#     DELIBERATELY MODEST (0.7, a 1.4x bump -- not the 1.2 first drafted here). This knob is NOT
#     monotonic: dof_vel is also the policy's DAMPING signal, so pushing the noise high enough that the
#     policy discounts velocity altogether removes the very feedback that damps oscillation -- past that
#     point more noise makes jitter WORSE, and it coarsens fast-motion tracking on the way. 0.7 shifts
#     the weighting without blinding the channel. If jitter persists, prefer raising L2C2_LAMBDA (now
#     cheap, since J3 keeps it off the goal) over pushing this past ~1.0.
DOF_VEL_OBS_NOISE = 0.7  # rad/s (base recipe: 0.5)
# J2. ARM JOINT-ACCELERATION penalty -- STAGED, OFF BY DEFAULT (0.0 -> the component is not registered).
#     Jitter is OSCILLATION (a large SECOND difference), so a joint-acc penalty is oscillation-selective
#     in a way neither L2C2 (gain bound) nor action_rate (first difference) is; it mirrors the gait
#     recipe's `feet_acc` (ankle DOFs, -1e-6) on the arm DOFs. Left OFF for two reasons: (a) it is the
#     weakest of the three against the measured mechanism -- it penalizes the ACHIEVED oscillation, not
#     the network's noise gain, so when the jitter is obs-noise driven the policy often CANNOT avoid it
#     and it degenerates into a flat tax on the return rather than a corrective gradient; (b) running
#     J1+J3 alone keeps the next run attributable. Set to -2e-6 to enable once J1/J3 are characterized.
ARM_ACC_WEIGHT = 0.0  # per-DOF joint-acc penalty on shoulder/elbow/wrist; 0.0 = disabled (-2e-6 to try)
# J3. SELECTIVE L2C2 -- drop the GOAL pair, keep the PROPRIO pairs. In the L2C2 loss a key that is NOT in
#     obs_pairs is passed through IDENTICALLY in both the noisy and clean forward passes, so it
#     contributes nothing to the perturbation and its gain is left completely unconstrained
#     (protomotions/agents/ppo/agent.py, the `for key in self.actor.in_keys` loop). Excluding the goal
#     therefore buys exactly the decomposition the single lambda cannot express: bound the policy's
#     sensitivity to noisy PROPRIOCEPTION (the jitter path) at full strength, while leaving its gain on
#     the x_priv GOAL unbounded (the arm-responsiveness path).
#
#     MEASURED ON HARDWARE (settles this; supersedes the stale claim in the agent_config lambda comment
#     that "the confirmed jitter channel is inside" the goal pair). Deployed on the looped idle clip
#     BEFORE pressing A (start VR stream) or B (force) -- i.e. an essentially CONSTANT goal, no VR
#     motion, no x_priv brace: L2C2 OFF -> arm jitters; L2C2 ON -> no jitter. A constant goal cannot
#     inject noise, so the jitter is PROPRIO-driven and L2C2's benefit arrives through the PROPRIO pairs.
#     That maps the two complaints onto two separate channels: jitter lives on proprio (constant goal),
#     poor arm tracking lives on the goal (moving goal). One lambda must serve both, which is why
#     neither 1.0 nor 0.2 was acceptable -- and why splitting the pairs is the fix rather than a guess.
#
#     NOTE lambda RESCALES when this is on: L2C2 divides by input_dist, the MEAN squared perturbation
#     over all PAIRED elements. Dropping the 520-wide goal key changes that denominator, so the effective
#     strength of a given lambda changes. Re-sweep L2C2_LAMBDA rather than assuming 1.0 still means what
#     it meant with three pairs.
#
#     CURRENTLY OFF -> ALL THREE PAIRS (proprio + history + goal) are constrained at lambda 1.0, which is
#     what the shipped g1_force_x_priv_force_stock_gain checkpoint trained with. Keeping the split OFF
#     holds the lambda scale fixed (see the rescaling note above), so lambda 1.0 keeps meaning what it
#     meant there. Flip back to True only together with a lambda re-sweep.
L2C2_EXCLUDE_GOAL_PAIR = False
_L2C2_GOAL_PAIR_KEY = "noisy_mimic_reduced_coords_target_poses"
# Reduced-coords mimic-goal obs substring to redirect onto x_priv (noisy actor copy + clean L2C2 partner).
_MIMIC_GOAL_SUBSTR = "mimic_reduced_coords_target_poses"
# Force obs dropped from the ACTOR. BOTH force channels are removed:
#   * hand_force_meas -- proprio-force (infer the exerted force from proprioception).
#   * hand_force_cmd  -- REDUNDANT under publish_full_xpriv_goal. The goal the actor observes IS
#     x_priv = x_ref + K_q^-1 J^T F_cmd_eff (+ the anchor brace deltas), so the commanded force is
#     already encoded in the goal displacement it is asked to track -- and encoded as the EFFECTIVE
#     command (post balance-cap, post force-cone, post windowed ramp), which is the quantity the
#     reference is actually consistent with, whereas the raw hand_force_cmd channel is the pre-cap dial.
#     Dropping it makes the actor's obs space BYTE-FOR-BYTE the pure rich-obs mimic's
#     (experiments/mimic/mlp_bm_global_track_gait_richobs_stockgains.py), i.e. one ONNX input contract
#     for both policies. The critic still gets both channels (asymmetric value function).
_ACTOR_DROP_KEYS = ("hand_force_meas", "hand_force_cmd")

# ---------------------------------------------------------------------------
# Pass-throughs -- terrain / scene / motion / robot+sim (STOCK gains, NO arm-gain override) from the base.
# ---------------------------------------------------------------------------
terrain_config = _base.terrain_config
scene_lib_config = _base.scene_lib_config
motion_lib_config = _base.motion_lib_config


def configure_robot_and_simulator(robot_cfg: RobotConfig, simulator_cfg, args: argparse.Namespace):
    """Base stock-gain robot/sim setup (NO arm-gain override), then J1: raise the dof_vel observation
    noise. Applied here rather than in the base so the kp=40 sibling -- which does not have the 2.8x
    action_scale lever and does not jitter -- keeps its own value."""
    _base.configure_robot_and_simulator(robot_cfg, simulator_cfg, args)
    dr = getattr(simulator_cfg, "domain_randomization", None)
    obs_noise = getattr(dr, "observation_noise", None) if dr is not None else None
    if obs_noise is not None:
        obs_noise.dof_vel_noise = DOF_VEL_OBS_NOISE


def _nonanchor_body_ids(robot_cfg: RobotConfig) -> torch.Tensor:
    names = robot_cfg.kinematic_info.body_names
    anchor_idx = names.index(robot_cfg.anchor_body_name)
    return torch.tensor([i for i in range(len(names)) if i != anchor_idx], dtype=torch.long)


def _rematch_soft_arm_envelope(cfg) -> None:
    """Re-point the hand-force control + reward params DOWN to the stock (softer) arm's envelope, and
    switch to WINDOWED forces (ramp up / hold / ramp down / gap) so the on-off + contact make/break
    TRANSITIONS are trained (the per-episode-constant force never showed them -> deploy jitter at onset).
    CONSISTENCY: x_priv, the force-reward target (F_cmd_w = rot(F_cmd_eff)), the Kelvin-Voigt velocity
    target and the balance cap all recompute from the CURRENT enveloped F_cmd_eff each step, so the
    reference + reward follow the ramp exactly; gaps -> F_cmd=0 -> x_priv=x_ref and the force reward is
    gated off (force_cmd) ; no-contact hands are gated off (active_mask=contact). So the trapezoid stays
    self-consistent throughout."""
    hf = cfg.control_components.get("hand_force")
    if hf is not None:
        hf.max_lead = MAX_LEAD
        hf.com_shift_max = COM_SHIFT_MAX
        hf.wb_ik_iters = WB_IK_ITERS
        # B1: pin the IK's hand ROTATION to the reference while its POSITION is displaced by the lead,
        # so x_priv's wrist stops being redundancy drift (see WB_IK_HAND_ORI_WEIGHT). Fixes the goal
        # (dof_priv_delta) and the retargeted ori reward (x_priv_rot) at the same time.
        hf.wb_ik_hand_ori_weight = WB_IK_HAND_ORI_WEIGHT
        # WINDOWED forces (transitions). episode_force_mag_range is per-episode-only -> inert now; the
        # windowed path samples the per-window magnitude in [0, max_force], so set max_force to the
        # reachable ceiling. The envelope itself is the ramp (up over ramp_steps, hold, symmetric ramp
        # DOWN, then a zero gap), so the per-episode onset ramp is turned off.
        hf.per_episode_force = False
        hf.force_onset_ramp = False
        hf.max_force = MAX_FORCE
        hf.ramp_steps = RAMP_STEPS
        hf.hold_steps = HOLD_STEPS
        hf.gap_steps = GAP_STEPS
    hforce = cfg.reward_components.get("hand_force")
    if hforce is not None and "force_scale" in hforce.static_params:
        hforce.static_params["force_scale"] = FORCE_MSE_SCALE
    hpt = cfg.reward_components.get("hand_priv_track")
    if hpt is not None and "sigma" in hpt.static_params:
        hpt.static_params["sigma"] = HAND_PRIV_TRACK_SIGMA


def _set_endpoint_xpriv_damping_knobs(cfg) -> None:
    """Endpoint-estimated K_v + x_priv-goal publishing + Kelvin-Voigt damping + brace-credit + bimanual
    on a built env cfg's hand-force control. In place, idempotent (identical to the kp=40 recipe)."""
    hf = cfg.control_components.get("hand_force")
    if hf is None:
        return
    hf.kv_from_endpoint_stiffness = True
    hf.kv_endpoint_clamp = ENDPOINT_KV_CLAMP
    hf.force_cone_frac = ENDPOINT_FORCE_CONE_FRAC
    hf.randomize_K_v = False
    hf.K_v_curriculum_steps = 0
    hf.publish_dof_priv_delta = True
    hf.publish_full_xpriv_goal = True  # goal = FULL x_priv pose (braced torso + legs + arm), not a mix
    hf.dof_priv_delta_scale = DOF_PRIV_DELTA_SCALE
    # Series-compliance on the FULL x_priv goal: without this the full-goal solve overwrites the
    # 2x-scaled dof_priv_delta with the raw equilibrium-lead IK, so the servo/contact series halves the
    # exerted force (measured F_meas ~= F_cmd/2 on a static stance). Scaling the goal's ARM-DOF lead by
    # DOF_PRIV_DELTA_SCALE makes the hand settle at the equilibrium lead -> F_meas = F_cmd; the reward
    # x_priv and the torso/leg brace stay at 1x (no pos<->force conflict).
    hf.series_comp_full_xpriv_goal = True
    hf.brace_credit_frac = BRACE_CREDIT_FRAC
    # SUPPORT-POLYGON balance cap: scale the effective force (both hands) + dof_priv_delta so the CoM
    # brace stays inside the planted feet's support polygon -> statically-consistent x_priv.
    hf.balance_feasibility_cap = BALANCE_FEASIBILITY_CAP
    hf.com_stability_margin = COM_STABILITY_MARGIN
    hf.foot_half_length = FOOT_HALF_LENGTH
    hf.foot_half_width = FOOT_HALF_WIDTH
    hf.foot_center_offset = FOOT_CENTER_OFFSET
    hf.balance_ema_alpha = BALANCE_EMA_ALPHA
    hf.balance_min_scale = BALANCE_MIN_SCALE
    hf.cop_counterbalance = COP_COUNTERBALANCE
    # UPPER-BODY BRACE: anchor legs + pelvis to the reference; the waist/arms supply the CoM shift.
    hf.upper_body_brace = UPPER_BODY_BRACE
    hf.brace_leg_posture_weight = BRACE_LEG_POSTURE_WEIGHT
    hf.brace_base_pos_weight = BRACE_BASE_POS_WEIGHT
    hf.contact_damping = True
    hf.contact_tau_range = CONTACT_TAU_RANGE
    hf.smooth_contact = True
    hf.smooth_contact_beta = SMOOTH_CONTACT_BETA
    hf.damper_vel_ema_alpha = DAMPER_VEL_EMA_ALPHA
    hf.bimanual_prob = BIMANUAL_PROB


def _redirect_mimic_goal_to_x_priv(cfg) -> None:
    """Redirect every reduced-coords mimic-goal obs component onto x_priv (reference DOF target +
    dof_priv_delta). Preserves width/frame; swaps only the compute_func + injects dof_priv_delta."""
    from protomotions.envs.mdp_component import MdpComponent
    from tasks.force_track.context import HandForce
    from tasks.force_track.obs import build_x_priv_reduced_coords_target_poses

    comps = getattr(cfg, "observation_components", None)
    if not comps:
        return
    for key, comp in list(comps.items()):
        if _MIMIC_GOAL_SUBSTR not in key:
            continue
        comps[key] = MdpComponent(
            compute_func=build_x_priv_reduced_coords_target_poses,
            dynamic_vars={
                **comp.dynamic_vars,
                "dof_priv_delta": HandForce.dof_priv_delta,
                "xpriv_anchor_rot_delta": HandForce.xpriv_anchor_rot_delta,
                "xpriv_anchor_pos_delta": HandForce.xpriv_anchor_pos_delta,
            },
            static_params=dict(comp.static_params),
        )


def _retarget_body_lin_vel_and_c_v(cfg, robot_cfg: RobotConfig) -> None:
    """Retarget the body LINEAR-VELOCITY reward onto x_priv_vel (orthogonal analogue of the inherited
    x_priv pos/ori retarget -> no conflict) and register the c_v (log tau) privileged obs for the critic."""
    from protomotions.envs.mdp_component import MdpComponent
    from tasks.force_track.context import HandForce
    from tasks.force_track.obs import compute_c_v_obs
    from tasks.force_track.rewards import compute_global_body_lin_vel_priv_rew

    nonanchor_ids = _nonanchor_body_ids(robot_cfg)
    bl = cfg.reward_components.get("body_lin_vel")
    if bl is not None:
        sp = dict(bl.static_params)
        sp["priv_body_ids"] = nonanchor_ids
        sp["sigma"] = BODY_LIN_VEL_SIGMA
        cfg.reward_components["body_lin_vel"] = MdpComponent(
            compute_func=compute_global_body_lin_vel_priv_rew,
            dynamic_vars={**bl.dynamic_vars, "x_priv_vel": HandForce.x_priv_vel},
            static_params=sp,
        )
    cfg.observation_components["c_v_obs"] = MdpComponent(
        compute_func=compute_c_v_obs,
        dynamic_vars={"c_v": HandForce.c_v, "k_v": HandForce.k_v},
        static_params={},
    )


# ---------------------------------------------------------------------------
# Environment: stock-gain force teacher env, then re-match the soft-arm envelope + endpoint K_v +
# x_priv goal + damping/velocity + brace + bimanual.
# ---------------------------------------------------------------------------
def _retune_anti_shake(cfg, robot_cfg: RobotConfig) -> None:
    """Re-register 'anti_shake_ang_vel' at TRUE SONIC parity: wrist_yaw links + head, weight -5e-3.

    Overrides the inherited component, whose body set is built from the 'wrist' SUBSTRING and so also
    matches wrist_roll/wrist_pitch. Because the kernel SUMS over bodies, narrowing the set is a real
    reduction in damping pressure, not a cosmetic one -- see the ANTI_SHAKE_* block. Below
    ANTI_SHAKE_DEADZONE rad/s the penalty is 0 (basic/slow motion free); above it the squared angular
    speed is penalized. No-op if no matching bodies."""
    from tasks.common.smoothness_rewards import anti_shake_ang_vel_rew_factory

    names = robot_cfg.kinematic_info.body_names
    ids = [i for i, n in enumerate(names) if any(k in n for k in ANTI_SHAKE_BODY_KEYS)]
    if not ids:
        return
    cfg.reward_components["anti_shake_ang_vel"] = anti_shake_ang_vel_rew_factory(
        torch.tensor(ids, dtype=torch.long), weight=ANTI_SHAKE_WEIGHT, deadzone=ANTI_SHAKE_DEADZONE
    )


def _add_arm_acc_penalty(cfg, robot_cfg: RobotConfig) -> None:
    """J2: penalize the ARM DOFs' joint ACCELERATION (second finite difference) to damp oscillation.
    Registered as its own 'arm_acc' component so it composes with the gait recipe's 'feet_acc' (ankle
    DOFs) instead of overwriting it. No-op if no arm DOFs match."""
    from tasks.common.smoothness_rewards import joint_acc_rew_factory

    if not ARM_ACC_WEIGHT:  # staged OFF by default -- see the J2 block
        return
    dof_names = robot_cfg.kinematic_info.dof_names
    ids = [i for i, n in enumerate(dof_names) if any(k in n for k in ("shoulder", "elbow", "wrist"))]
    if not ids:
        return
    cfg.reward_components["arm_acc"] = joint_acc_rew_factory(torch.tensor(ids, dtype=torch.long), weight=ARM_ACC_WEIGHT)


def _body_ids(robot_cfg: RobotConfig, keys) -> list[int]:
    """Body indices whose name contains any of ``keys`` (the repo-wide body-selection convention)."""
    names = robot_cfg.kinematic_info.body_names
    return [i for i, n in enumerate(names) if any(k in n for k in keys)]


def _add_sonic_upper_body_rewards(cfg, robot_cfg: RobotConfig) -> None:
    """SONIC upper-body orientation ports (1) wrist, (2) weighted full-body, (3) head + upright.

    Byte-identical to the kp=40 twin's version so this recipe stays a pure GAINS control. All are
    x_priv-aware; at zero force x_priv == x_ref and each reduces to reference tracking."""
    from protomotions.envs.mdp_component import MdpComponent
    from tasks.common.sonic_upper_body_rewards import (
        anchor_local_body_ori_rew_factory,
        anchor_local_body_pos_rew_factory,
        build_body_weights,
        compute_weighted_relative_body_ori_rew,
        upright_penalty_rew_factory,
        weighted_relative_body_ori_rew_factory,
    )
    from tasks.force_track.context import HandForce

    names = robot_cfg.kinematic_info.body_names

    def _anchor_local(key: str, keys, weight: float, sigma: float) -> None:
        ids = _body_ids(robot_cfg, keys)
        if not ids:
            return
        base = anchor_local_body_ori_rew_factory(torch.tensor(ids, dtype=torch.long), weight=weight, sigma=sigma)
        cfg.reward_components[key] = MdpComponent(
            compute_func=base.compute_func,
            # x_priv_rot replaces the reference WHOLESALE (anchor row included): the measured
            # quantity is body-relative-to-torso, so an x_priv wrist against an x_ref torso would
            # put the brace lean straight back into the error.
            dynamic_vars={**base.dynamic_vars, "x_priv_rot": HandForce.x_priv_rot},
            static_params=dict(base.static_params),
        )

    # (1) wrist orientation, anchor-local frame -- replaces the heading-relative subset term.
    _anchor_local("wrist_ori_track", WRIST_ORI_BODY_KEYS, WRIST_ORI_TRACK_WEIGHT, WRIST_ORI_TRACK_SIGMA)
    # (3a) head orientation, same kernel, real head link (see HEAD_ORI_* for why not torso_link).
    _anchor_local("head_ori_track", HEAD_ORI_BODY_KEYS, HEAD_ORI_TRACK_WEIGHT, HEAD_ORI_TRACK_SIGMA)

    # (2) swap the flat relative_body_ori mean for the per-body weighted one, PRESERVING the x_priv
    # retarget the base recipe installed (partial overwrite via priv_body_ids -- heading-relative
    # kernel, so the anchor row stays on x_ref exactly as before).
    existing = cfg.reward_components.get("relative_body_ori")
    if existing is not None:
        base = weighted_relative_body_ori_rew_factory(
            build_body_weights(names, RELATIVE_BODY_ORI_WEIGHTS),
            weight=existing.static_params.get("weight", 1.0),
            sigma=existing.static_params.get("sigma", 0.4),
        )
        static_params = dict(base.static_params)
        static_params["priv_body_ids"] = _nonanchor_body_ids(robot_cfg)
        cfg.reward_components["relative_body_ori"] = MdpComponent(
            compute_func=compute_weighted_relative_body_ori_rew,
            dynamic_vars={**base.dynamic_vars, "x_priv_rot": HandForce.x_priv_rot},
            static_params=static_params,
        )

    # POSITION terms re-based to the TORSO frame. compute_relative_body_pos_priv_rew removes only
    # the heading, so torso pitch is charged to every limb: a rigid 5 deg pitch (limbs exactly right
    # relative to the torso) already drops that kernel to 0.218 -- a phantom 12 cm -- and by 20 deg
    # it is 0.000. At upper_body_track's sigma=0.1 the term is SATURATED, i.e. it has no wrist
    # gradient left, whenever the torso is >~10 deg off. The force spring also measures the hand
    # lead torso-relative (local_frame_lead), so this is the frame the force objective already uses.
    # Torso pose stays graded once, by global_anchor_pos/_ori, instead of re-charged to every limb.
    def _anchor_local_pos(key: str, weight: float, sigma: float, ids: list) -> None:
        if not ids:
            return
        base = anchor_local_body_pos_rew_factory(torch.tensor(ids, dtype=torch.long), weight=weight, sigma=sigma)
        cfg.reward_components[key] = MdpComponent(
            compute_func=base.compute_func,
            dynamic_vars={
                **base.dynamic_vars,
                "x_priv_bodies": HandForce.x_priv_bodies,
                "x_priv_rot": HandForce.x_priv_rot,
            },
            static_params=dict(base.static_params),
        )

    # upper_body_track: DROP the torso_link row while re-basing. Anchor-relative position of the
    # ANCHOR is identically zero, so that row contributed a constant 0 and diluted the mean by 1/3 --
    # the term was a 2-wrist reward wearing a 3-body weight.
    _ub = cfg.reward_components.get("upper_body_track")
    if _ub is not None:
        _anchor_local_pos(
            "upper_body_track",
            _ub.static_params.get("weight", 2.0),
            _ub.static_params.get("sigma", 0.1),
            [i for i in _ub.static_params["body_indices"].tolist() if i != names.index(robot_cfg.anchor_body_name)],
        )
    _hp = cfg.reward_components.get("hand_priv_track")
    if _hp is not None:
        _anchor_local_pos(
            "hand_priv_track",
            _hp.static_params.get("weight", 1.5),
            _hp.static_params.get("sigma", 0.13),
            _hp.static_params["body_indices"].tolist(),
        )

    # (3b) upright penalty, HEAD ONLY (torso tilt is the force brace -- see UPRIGHT_PENALTY_*).
    up_ids = _body_ids(robot_cfg, UPRIGHT_PENALTY_BODY_KEYS)
    if up_ids and UPRIGHT_PENALTY_WEIGHT:
        cfg.reward_components["upright"] = upright_penalty_rew_factory(
            torch.tensor(up_ids, dtype=torch.long), weight=UPRIGHT_PENALTY_WEIGHT
        )


def _add_keypoint_goal_obs(cfg, robot_cfg: RobotConfig) -> None:
    """C2: SONIC-style Cartesian keypoint goal (hand + head pose in the reference-anchor frame).

    Registered with the x_priv displacement bound, so the Cartesian block tracks the same braced
    target as the reduced-coords goal (identity at zero force, where x_priv == x_ref). Idempotent."""
    from protomotions.envs.mdp_component import MdpComponent
    from tasks.common.keypoint_goal_obs import local_keypoint_target_poses_factory
    from tasks.force_track.context import HandForce

    if not KEYPOINT_GOAL:
        return
    names = robot_cfg.kinematic_info.body_names
    ids = [i for i, n in enumerate(names) if any(k in n for k in KEYPOINT_BODY_KEYS)]
    if not ids:
        return
    # KEYPOINT_FUTURE_IDX indexes INTO the mimic control's future window, so a shortened window would
    # otherwise IndexError deep in the first rollout (i.e. minutes into a cloud job).
    mimic_ctl = cfg.control_components.get("mimic")
    horizon = getattr(mimic_ctl, "future_steps", None) if mimic_ctl is not None else None
    if horizon is not None:
        n_slots = horizon if isinstance(horizon, int) else len(horizon)
        assert max(KEYPOINT_FUTURE_IDX) < n_slots, (
            f"KEYPOINT_FUTURE_IDX {KEYPOINT_FUTURE_IDX} indexes past the mimic future window "
            f"({n_slots} slots, future_steps={horizon})"
        )
    base = local_keypoint_target_poses_factory(
        torch.tensor(ids, dtype=torch.long), future_steps=list(KEYPOINT_FUTURE_IDX), include_ori=True
    )
    static_params = dict(base.static_params)
    static_params["priv_anchor_idx"] = names.index(robot_cfg.anchor_body_name)
    cfg.observation_components[_KEYPOINT_GOAL_KEY] = MdpComponent(
        compute_func=base.compute_func,
        dynamic_vars={
            **base.dynamic_vars,
            "priv_body_pos": HandForce.x_priv_bodies,
            "priv_body_rot": HandForce.x_priv_rot,
        },
        static_params=static_params,
    )


def env_config(robot_cfg: RobotConfig, args: argparse.Namespace):
    cfg = _base.env_config(robot_cfg, args)
    _rematch_soft_arm_envelope(cfg)
    _set_endpoint_xpriv_damping_knobs(cfg)
    _redirect_mimic_goal_to_x_priv(cfg)
    _retarget_body_lin_vel_and_c_v(cfg, robot_cfg)
    _retune_anti_shake(cfg, robot_cfg)  # SONIC-parity anti-shake (wrist_yaw + head, -5e-3)
    _add_arm_acc_penalty(cfg, robot_cfg)  # J2: oscillation-selective arm joint-acc penalty
    _add_sonic_upper_body_rewards(cfg, robot_cfg)  # SONIC upper-body ori ports (wrist/weighted/head)
    _add_keypoint_goal_obs(cfg, robot_cfg)  # C2: Cartesian hand/head goal (SONIC VR-point parity)
    return cfg


# ---------------------------------------------------------------------------
# Agent: stock-gain teacher agent (from-scratch exploration, NO kp-shift + eval), then REVERT the RMA
# ExtrinsicsEncoder trunk to a PLAIN concat-MLP (no flow, no encoder, no k_v_obs on the actor; drop BOTH
# force channels -- the x_priv goal carries the command). The critic keeps its privileged inputs
# (priv_arm_pos + k_v_obs + both force channels) and gains c_v_obs.
# ---------------------------------------------------------------------------
def agent_config(robot_config: RobotConfig, env_config, args: argparse.Namespace):
    from protomotions.agents.common.config import MLPWithConcatConfig

    cfg = _base.agent_config(robot_config, env_config, args)

    # HARD-DISABLE ALL EVALUATION (periodic AND the forced on-checkpoint-load eval). eval_metrics_every
    # only gates the PERIODIC eval; the image ALSO fires one eval on every checkpoint load (resume) by
    # setting just_loaded_checkpoint_should_evaluate=True and OR-ing it past the cadence in fit(). That
    # forced eval runs the FULL motion library (irrelevant to this force specialist) and crashes on non-
    # finite rewards from out-of-distribution blow-ups. There is no config flag for it -- BUT
    # BaseEvaluator.evaluate() early-returns ({}, None) when evaluation_components is empty (before any
    # motion stepping), so emptying it disables BOTH paths, from scratch AND on every restart. The
    # motion-weight curriculum (fed off eval) is inert as a result -> uniform motion sampling.
    cfg.evaluator.eval_metrics_every = 100_000_000  # belt-and-suspenders on the periodic path
    cfg.evaluator.evaluation_components = {}  # <- the real disable (covers the forced on-load eval too)

    # FULL-STRENGTH L2C2 for deploy smoothness. L2C2's loss is literally
    # ||mu(noisy_obs) - mu(clean_obs)||^2 / ||noisy - clean||^2 -- the empirical Lipschitz constant from
    # observation to mean action, i.e. the policy's sensitivity to sensor noise.
    #
    # WHY FULL STRENGTH NOW (was 0.2). On the real G1 this teacher limit-cycled at a STANDING HOLD, with
    # no force commanded and no VR streaming. It was isolated to the anchor-ORIENTATION goal block of
    # mimic_reduced_coords_target_poses (6 dims x 8 future steps): that block is
    # quat_to_tan_norm(conj(current_anchor_rot) . ref_anchor_rot), so with a static reference the only
    # live term is the robot's OWN measured torso orientation -- closing an IMU -> obs -> action -> IMU
    # feedback loop. Feeding a null quaternion for xpriv_anchor_rot_delta (which annihilates that block,
    # since the obs builder right-MULTIPLIES it in) cut the loop and the jitter vanished; restoring it
    # brought the jitter back. So the oscillation is LOOP GAIN, and L2C2 is exactly the term that bounds
    # it -- not a proxy for it.
    #
    # The old rationale for keeping it small ("full strength over-constrains the fast/large arm excursion
    # the force lead needs") is stale: with publish_full_xpriv_goal the arm excursion is SUPPLIED by the
    # goal as a tracking target, not discovered. That is the same argument used just below to revert the
    # arm logstd to the mimic's -2.9; it simply was never carried over to lambda. The mimic recipes run
    # 1.0 with the same obs-noise model and do NOT oscillate. Drop to ~0.5 only if reach measurably
    # degrades. The goal redirect swaps BOTH noisy+clean onto x_priv, so the pair stays (noisy x_priv
    # goal, clean x_priv goal).
    #   CORRECTION: this comment used to end "...and the confirmed jitter channel is inside it" (the
    #   GOAL pair). Hardware says otherwise -- the arm jitters on a CONSTANT goal (idle clip, before the
    #   VR stream or force is engaged) with L2C2 off, and is clean with it on, so the jitter channel is
    #   PROPRIO and L2C2's benefit arrives through the proprio pairs. See L2C2_EXCLUDE_GOAL_PAIR.
    cfg.l2c2.enabled = True
    cfg.l2c2.lambda_l2c2 = L2C2_LAMBDA

    # LOWER-BODY EXCLUSION (see the L2C2_EXCLUDE_LOWER_BODY block). Zero the 12 leg action dims in the
    # output distance so the gait limit cycle is not Lipschitz-bounded, and rescale lambda by
    # n_kept/n_total so the per-dim pressure on the 17 remaining (waist + arm) dims is UNCHANGED.
    if L2C2_EXCLUDE_LOWER_BODY:
        # IMAGE GUARD. L2C2Config is a plain dataclass, so on a ProtoMotions build that predates
        # action_weights the assignment below would SILENTLY create an unknown attribute the agent
        # never reads -- leaving L2C2 unmasked at the rescaled (weaker) lambda, worse than either
        # intended state. Fail the job at config time instead.
        import dataclasses

        assert "action_weights" in {f.name for f in dataclasses.fields(cfg.l2c2)}, (
            "cfg.l2c2 has no 'action_weights' field: this ProtoMotions image predates the "
            "per-action-dim L2C2 mask. Rebuild the image (bump PROTOMOTIONS_REF in "
            "docker/Dockerfile_protomotions) or set L2C2_EXCLUDE_LOWER_BODY = False."
        )
        dof_names = robot_config.kinematic_info.dof_names
        weights = [0.0 if any(p in n for p in _LEG_DOF_PATTERNS) else 1.0 for n in dof_names]
        n_kept = int(sum(weights))
        assert n_kept, "L2C2 lower-body mask zeroed every action dim"
        cfg.l2c2.action_weights = weights
        cfg.l2c2.lambda_l2c2 = L2C2_LAMBDA * n_kept / len(weights)

    # J3: SELECTIVE L2C2 -- keep the PROPRIO pairs (reduced_coords_obs + its history, the noise path that
    # drives arm jitter), drop the GOAL pair so the policy's gain on the x_priv goal is unconstrained and
    # arm responsiveness survives a high lambda. Silent no-op if the key is already absent. See the
    # L2C2_EXCLUDE_GOAL_PAIR block above for the CONTESTED-ness of this and the idle-hold test that
    # settles it, and for why lambda must be re-swept when this is on.
    if L2C2_EXCLUDE_GOAL_PAIR:
        cfg.l2c2.obs_pairs.pop(_L2C2_GOAL_PAIR_KEY, None)

    # ACTOR LR back to the fine-tune value. The base force teacher bumps it 2e-5 -> 6e-5 with the
    # rationale "discovering a new behavior needs the mean to move" -- which does not apply here, for the
    # same reason the arm logstd was reverted: the full x_priv goal makes this a TRACKING task, so there
    # is no force behavior to discover. A 3x lr against the (previously 5x weaker) smoothness prior is
    # what trained a sharp, noise-sensitive mean. Overridden HERE rather than in the shared base so the
    # kp=40 (hwtuned) sibling recipe keeps its own value.
    cfg.model.actor_optimizer.lr = ACTOR_LR

    actor = cfg.model.actor
    enc = actor.mu_model  # ExtrinsicsEncoderMLPConfig from the base teacher

    deploy_keys = [k for k in enc.in_keys if k not in _ACTOR_DROP_KEYS]
    # C2: the Cartesian hand/head goal joins the deployable actor obs. It is a pure REFERENCE-side
    # block (no measured robot state), so it deliberately gets NO L2C2 obs_pair: unpaired keys are fed
    # identically to both forward passes, which is the correct treatment for a channel carrying no
    # sensor noise. The critic already sees the privileged pose (priv_arm_pos), so it is not added there.
    if KEYPOINT_GOAL and _KEYPOINT_GOAL_KEY not in deploy_keys:
        deploy_keys.append(_KEYPOINT_GOAL_KEY)
    if KEYPOINT_GOAL and _KEYPOINT_GOAL_KEY not in cfg.model.in_keys:
        cfg.model.in_keys.append(_KEYPOINT_GOAL_KEY)
    actor.mu_model = MLPWithConcatConfig(
        in_keys=deploy_keys,
        out_keys=list(enc.out_keys),
        num_out=enc.num_out,
        layers=list(enc.layers),
        normalize_obs=getattr(enc, "normalize_obs", True),
        norm_clamp_value=getattr(enc, "norm_clamp_value", 5.0),
        # module_operations: use the MLPWithConcatConfig default ([ModuleOperationForwardConfig()]) --
        # the same the ExtrinsicsEncoder used (it never set it), so the plain-MLP forward matches.
    )
    actor.in_keys = list(deploy_keys)  # plain MLP: no extrinsics/k_v_obs, no F_meas, no F_cmd

    # X_PRIV GOAL => TRACKING TASK: the policy observes the full x_priv posture as its goal, so it just
    # TRACKS a given target (like the pure mimic) rather than DISCOVERING force from x_ref. Drop the
    # inherited -1.3 arm-DoF logstd (force-discovery inflation -> arm std ~0.27, loose) and use the
    # mimic's tight -2.9 base. Stock gains -> no kp action-scale shift. With the x_priv goal the tracking
    # gradient is strong, so the arm std converges tight (~0.055) instead of running loose.
    _arm_dofs = [
        i
        for i, n in enumerate(robot_config.kinematic_info.dof_names)
        if any(k in n for k in ("shoulder", "elbow", "wrist"))
    ]
    cfg.model.actor.actor_logstd_overrides = {i: _MIMIC_ARM_LOGSTD_BASE for i in _arm_dofs}

    if "c_v_obs" not in cfg.model.critic.in_keys:
        cfg.model.critic.in_keys.append("c_v_obs")
    if "c_v_obs" not in cfg.model.in_keys:
        cfg.model.in_keys.append("c_v_obs")
    return cfg


# ---------------------------------------------------------------------------
# Inference: stock-gain base overrides, then re-assert the soft-arm envelope + endpoint K_v + x_priv
# goal + damping/brace/bimanual and re-point the mimic goal (env_config is not re-run at inference).
# HAND_FORCE_VIA_SPRING=1 realizes the dialed force through the moving-anchor spring for the sim demo.
# ---------------------------------------------------------------------------
def apply_inference_overrides(
    robot_cfg: RobotConfig,
    simulator_cfg: SimulatorConfig,
    env_cfg,
    agent_cfg,
    terrain_cfg,
    motion_lib_cfg,
    scene_lib_cfg,
    args: argparse.Namespace,
):
    result = _base.apply_inference_overrides(
        robot_cfg, simulator_cfg, env_cfg, agent_cfg, terrain_cfg, motion_lib_cfg, scene_lib_cfg, args
    )
    _rematch_soft_arm_envelope(env_cfg)
    _set_endpoint_xpriv_damping_knobs(env_cfg)
    _redirect_mimic_goal_to_x_priv(env_cfg)
    _retarget_body_lin_vel_and_c_v(env_cfg, robot_cfg)
    # C2 is an ACTOR INPUT, so unlike the reward-side overrides it must exist at inference/export too
    # or the obs assembly is short a key. (B3 is reward-only and therefore inert here, but re-applying
    # it costs nothing and keeps the two paths symmetric.)
    _add_sonic_upper_body_rewards(env_cfg, robot_cfg)
    _add_keypoint_goal_obs(env_cfg, robot_cfg)
    if os.environ.get("HAND_FORCE_VIA_SPRING", "0").lower() in ("1", "true", "yes"):
        hf = getattr(env_cfg, "control_components", {}).get("hand_force")
        if hf is not None and hasattr(hf, "constant_force_via_spring"):
            hf.constant_force_via_spring = True
    return result
