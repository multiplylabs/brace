"""HEFT's observation layout, transcribed from the code that produced the checkpoint.

HEFT (``extras/motion_tracking``, ``compliance`` branch) is a G1 whole-body tracker with an
explicit *compliance* channel: three observation values that tell the policy how hard an
external agent may push its hands, and whether such a push is happening at all. It is the
only tracker we have that was trained with hand forces in the loop, so it is the one
baseline where "force compensation" is a setting rather than an accident of robustness.

Two sources define the 1590-dim vector and they agree term for term:

* ``cfg/task/G1/G1_tracking.yaml`` ``observation.policy`` -- the training env that produced
  the weights, and the authority on term semantics.
* ``sim2real/src/observation.py`` + ``sim2real/config/tracking.yaml`` -- the shipped deploy
  runtime, and the authority on term ORDER, since it concatenates the modules in a list.

The two disagree in exactly three places, each documented at its term below
(``TargetRootZObs``'s +0.035 m, ``BootIndicator``'s constant zero, and history priming).
Every disagreement is a deploy-side accommodation for the real robot, so this adapter
follows the *training* convention and exposes the deploy one as a flag.

Layout, in concatenation order:

===  ====================================  =====  ==============================================
idx  term                                   dim   content
===  ====================================  =====  ==============================================
  0  boot_indicator                            1  steps-since-reinit ramp, 1 -> 0 over 25 steps
  1  command_obs                              96  10x3 future ref root-pos deltas, 11x6 ref-vs-
                                                  robot orientation as 6D
 97  compliance_flag                           3  [flag, flag*F_max, flag*F_max/0.05]
100  target_joint_pos                        638  11x29 ref joint pos, then 11x29 ref-minus-robot
738  target_root_z                            11  ref root height at each of the 11 steps
749  target_projected_gravity_b               33  11x3 gravity in each ref root frame
782  root_angvel_b_history                    27  9x3 body-frame base angular velocity
809  projected_gravity_history                27  9x3 body-frame gravity direction
836  joint_pos_history                       261  9x29 absolute joint position
1097 joint_vel_history                       261  9x29 joint velocity
1358 prev_actions                            232  8x29 raw (pre-scale) actions, newest first
===  ====================================  =====  ==============================================

The 11 reference steps are ``FUTURE_STEPS`` and include the past: the policy sees where the
clip was 16 steps ago as well as where it goes next. The 9 history steps are strided, so a
21-frame ring buffer is kept and 9 of its slots are read.
"""
from typing import Sequence

# ---------------------------------------------------------------------------- joint order

# ``active_adaptation/assets/humanoid.py`` G1_JOINT_ORDER, which mjlab uses as the canonical
# order for both observations and actions. It interleaves left/right and threads the waist
# through the legs, so it is NOT our robot config's leg-major order -- every joint-indexed
# term has to be permuted. The adapter builds that permutation by NAME rather than hardcoding
# it, because a wrong permutation still produces plausible-looking motion.
DOF_NAMES: Sequence[str] = (
    "left_hip_pitch_joint", "right_hip_pitch_joint", "waist_yaw_joint",
    "left_hip_roll_joint", "right_hip_roll_joint", "waist_roll_joint",
    "left_hip_yaw_joint", "right_hip_yaw_joint", "waist_pitch_joint",
    "left_knee_joint", "right_knee_joint",
    "left_shoulder_pitch_joint", "right_shoulder_pitch_joint",
    "left_ankle_pitch_joint", "right_ankle_pitch_joint",
    "left_shoulder_roll_joint", "right_shoulder_roll_joint",
    "left_ankle_roll_joint", "right_ankle_roll_joint",
    "left_shoulder_yaw_joint", "right_shoulder_yaw_joint",
    "left_elbow_joint", "right_elbow_joint",
    "left_wrist_roll_joint", "right_wrist_roll_joint",
    "left_wrist_pitch_joint", "right_wrist_pitch_joint",
    "left_wrist_yaw_joint", "right_wrist_yaw_joint",
)
NUM_DOFS = len(DOF_NAMES)

# ------------------------------------------------------------------------------- timing

CONTROL_DT = 0.02  # sim2real/config/controller.yaml control_freq: 50

# ``command.student_future_steps`` in the training config, equal to ``future_steps`` in the
# deploy config. Negative entries are PAST reference frames. Index 0 must be 0: several terms
# take step 0 as their origin.
FUTURE_STEPS: Sequence[int] = (0, 1, 2, 3, 4, -1, -2, -4, -8, -12, -16)
NUM_FUTURE = len(FUTURE_STEPS)

# Shared by all four history terms in the training config.
HISTORY_STEPS: Sequence[int] = (0, 1, 2, 3, 4, 8, 12, 16, 20)
HISTORY_BUFFER = max(HISTORY_STEPS) + 1
NUM_HISTORY = len(HISTORY_STEPS)

PREV_ACTION_STEPS = 8

# ``boot_indicator_max``. The command manager sets the counter to this on every
# re-initialisation and decrements it once per control step, so the observation decays from
# 1.0 to 0.0 over the first 25 steps of an episode and stays there. The deploy runtime
# instead hardcodes 0.0, which is correct for it -- it fades a policy in from a standing
# pose rather than teleporting the robot onto a clip -- but wrong for an evaluator that
# starts every episode with exactly the re-initialisation this counter announces.
BOOT_INDICATOR_MAX = 25

# ---------------------------------------------------------------------------- compliance

# ``MotionTrackingComplianceCommand.force_threshold_range``. During training an env with the
# compliance flag set has its arm reference perturbed and is then pulled toward the perturbed
# pose by a spring of stiffness ``force_threshold / 0.05`` N/m, saturating at
# ``force_threshold`` newtons. The three observation values are that contract, told to the
# policy: whether a push is coming, how strong it may get, and how stiff the spring behind it
# is. ``force_kp`` is not independent -- 0.05 m is the displacement at which the spring
# reaches saturation.
FORCE_THRESHOLD_RANGE = (10.0, 20.0)
FORCE_KP_SATURATION_DISPLACEMENT = 0.05

# ``net_force_limit_max`` / ``net_torque_limit_max``: the net wrench about the torso that
# training ever allowed. A push beyond this is outside anything HEFT saw, whatever the flag
# says, and is worth stating when reporting a result at 18 N per hand (36 N net).
NET_FORCE_LIMIT = 20.0
NET_TORQUE_LIMIT = 10.0

# --------------------------------------------------------------------------- term widths

BOOT_DIM = 1
COMMAND_DIM = (NUM_FUTURE - 1) * 3 + NUM_FUTURE * 6
COMPLIANCE_DIM = 3
TARGET_JOINT_DIM = NUM_FUTURE * NUM_DOFS * 2
TARGET_ROOT_Z_DIM = NUM_FUTURE
TARGET_GRAVITY_DIM = NUM_FUTURE * 3
ANGVEL_HISTORY_DIM = NUM_HISTORY * 3
GRAVITY_HISTORY_DIM = NUM_HISTORY * 3
JOINT_POS_HISTORY_DIM = NUM_HISTORY * NUM_DOFS
JOINT_VEL_HISTORY_DIM = NUM_HISTORY * NUM_DOFS
PREV_ACTION_DIM = PREV_ACTION_STEPS * NUM_DOFS

OBS_DIM = (
    BOOT_DIM
    + COMMAND_DIM
    + COMPLIANCE_DIM
    + TARGET_JOINT_DIM
    + TARGET_ROOT_Z_DIM
    + TARGET_GRAVITY_DIM
    + ANGVEL_HISTORY_DIM
    + GRAVITY_HISTORY_DIM
    + JOINT_POS_HISTORY_DIM
    + JOINT_VEL_HISTORY_DIM
    + PREV_ACTION_DIM
)
assert OBS_DIM == 1590, f"layout sums to {OBS_DIM}, but the released graph takes 1590"

ACTION_DIM = NUM_DOFS
# ``JointPosition.__call__`` clamps the raw action to +-10 before decoding it, and the deploy
# runtime repeats the clamp with ``action_clip: 10.0``.
ACTION_CLIP = 10.0

# The +0.035 m the deploy runtime adds to every reference root height. It is a real-robot
# pelvis-height calibration -- the training env observes the raw reference height -- so it is
# off by default here and available as a flag.
DEPLOY_ROOT_Z_OFFSET = 0.035

# ---------------------------------------------------------------------------------- notes

# WHAT HEFT DOES NOT OBSERVE, and why it matters for the force tables: nothing in the 1590
# values is the robot's own root POSITION, nor the reference's, nor any difference between
# them. ``command_obs`` gives the SHAPE of the upcoming root path (deltas between reference
# frames, expressed in the reference's own frame) and the orientation error against the real
# robot, but a robot displaced a metre downrange sees exactly what an on-track robot sees.
# Root height is the one positional channel, via ``target_root_z``. Expect the same signature
# TWIST2 shows under load: success holds up while global position error grows.
