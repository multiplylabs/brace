"""TWIST2's ONNX observation layout, transcribed and dimension-checked.

The released policy is a single ONNX graph taking one flat 1432-dim vector, so every term's
meaning is carried entirely by its offset. A wrong offset yields a policy that still moves
but tracks badly -- indistinguishable, from the outside, from TWIST2 simply being worse than
advertised. Hence this module: the layout is written down once, and ``check_layout``
asserts it sums to the width the ONNX graph declares.

Sources, in order of authority:

* ``legged_gym/legged_gym/envs/g1/g1_mimic_future.py`` and ``g1_mimic_distill.py`` -- the
  training env that produced the weights. ``_get_mimic_obs`` and ``compute_observations``
  are the ground truth for term order, scaling and history handling.
* ``legged_gym/legged_gym/envs/g1/g1_mimic_future_config.py`` -- dimensions, control rate,
  action scale and the default pose the action is an offset from.
* ``deploy_real/server_low_level_g1_sim.py`` -- the shipped MuJoCo runner. Useful as a
  cross-check, but it is NOT authoritative: it differs from training in three ways noted
  below, and where they disagree this transcription follows training.

Unlike SONIC's release, the graph's batch dimension is dynamic (``save_onnx.py`` exports
with ``dynamic_axes``), so TWIST2 can be evaluated at full env count rather than one clip at
a time.

Observation normalization is INSIDE the graph. ``HardwareStudentFutureNN.forward`` calls
``self.normalizer.normalize(obs)`` before the actor and the normalizer's buffers are frozen
into the export, so this adapter feeds raw, unnormalized terms.
"""

from typing import Dict, List, Tuple

# ONNX-declared input/output widths, read back from the graph itself.
OBS_DIM = 1432
ACTION_DIM = 29

MIMIC_DIM = 6 + ACTION_DIM  # 35
PROPRIO_DIM = 3 + 2 + 3 * ACTION_DIM  # 92
SINGLE_DIM = MIMIC_DIM + PROPRIO_DIM  # 127 -- the frame that enters the history
HISTORY_FRAMES = 10
FUTURE_DIM = MIMIC_DIM

# (name, dimension), in the order the vector concatenates them.
TERMS: List[Tuple[str, int]] = [
    ("current", SINGLE_DIM),
    ("history_10frame_oldest_first", HISTORY_FRAMES * SINGLE_DIM),
    ("future", FUTURE_DIM),
]

# Within one 127-dim frame: the reference block, then proprioception.
MIMIC_TERMS: List[Tuple[str, int]] = [
    ("ref_root_lin_vel_local_xy", 2),
    ("ref_root_height", 1),
    ("ref_root_roll", 1),
    ("ref_root_pitch", 1),
    ("ref_root_ang_vel_local_yaw", 1),
    ("ref_dof_pos", ACTION_DIM),
]

PROPRIO_TERMS: List[Tuple[str, int]] = [
    ("base_ang_vel_local", 3),
    ("root_roll_pitch", 2),
    ("dof_pos_rel_default", ACTION_DIM),
    ("dof_vel", ACTION_DIM),
    ("last_action", ACTION_DIM),
]

# ---------------------------------------------------------------------------------------
# Term semantics. Dimensions alone do not determine these, and every one is a way to be
# silently wrong.
#
# ref_* terms (g1_mimic_future.py:_get_mimic_obs, student branch)
#     Sampled from the reference motion, NOT from the robot. Velocities are expressed in
#     the REFERENCE root's own frame (quat_rotate_inverse by the full reference quaternion,
#     not a yaw-only heading quaternion). ``ref_root_height`` is world z. ``ref_dof_pos`` is
#     the absolute reference joint angle -- NOT default-relative, unlike the proprioceptive
#     joint term two blocks down. No scaling is applied to any reference term.
#
#     The policy is therefore told the reference's root VELOCITY and HEIGHT but never its
#     world xy position: TWIST2 tracks a velocity command, so global position drift is
#     outside its control loop by construction. Expect MPJPE-G to be large and MPJPE-L to
#     carry the real signal.
#
# current vs future block -- these are one control step APART
#     ``tar_motion_steps=[0]`` but ``tar_motion_steps_priv=[1, 5, 10, ...]``, and
#     ``humanoid_mimic.py:33-39`` resolves the student's step against the privileged list,
#     falling back to index 0 when it does not appear. Step 0 does not appear, so the
#     "current" mimic block is the reference at t + 1*dt. ``tar_motion_steps_future=[0]``
#     is sampled directly, so the future block is the reference at t. The leading block
#     leads the trailing one by 20 ms.
#
#     The shipped deploy runner ignores this and writes the same vector into both slots
#     (``future_obs = action_mimic.copy()``), because its Redis motion server publishes a
#     single target. Training is authoritative here; DEPLOY_FUTURE_CONVENTION switches to
#     the deploy behaviour for comparison.
#
# base_ang_vel_local
#     Robot root angular velocity in the root frame, scaled by 0.25.
#
# root_roll_pitch
#     Robot roll and pitch only. Yaw is deliberately excluded -- with no yaw and no world
#     xy, the observation is heading-invariant, which is why global yaw drift never enters
#     the policy.
#
# dof_pos_rel_default
#     (measured angle - TWIST2's default pose), scale 1.0. The default pose is TWIST2's own
#     (see twist2_actuators.DEFAULT_DOF_POS), not our robot config's -- the two differ by up
#     to 0.27 rad at the knee, so using ours would bias every joint reading.
#
# dof_vel
#     Scaled by 0.05, with the four ankle joints FORCED TO ZERO
#     (g1_mimic_distill.py:compute_observations, ankle_idx = [4, 5, 10, 11]). Ankle velocity
#     is the noisiest channel on the real robot and the policy was trained never to see it.
#
# last_action
#     The RAW network output of the previous step, before clipping and before the 0.5 action
#     scale, un-permuted. Zero on the first step after a reset
#     (``action_history_buf[env_ids] = 0``), which is why the reset primer below fills the
#     history with a frame whose action slot is zero rather than with a held action.
#
# history_10frame_oldest_first
#     The previous 10 frames of the 127-dim vector, OLDEST FIRST, and NOT including the
#     current frame -- training reads ``obs_history_buf`` before appending this step's
#     observation to it. On reset the buffer is filled with 10 copies of the current frame
#     rather than zeroed (g1_mimic_distill.py, ``reset_mask = episode_length_buf <= 1``);
#     an all-zero history claims the robot has no orientation and no reference.
# ---------------------------------------------------------------------------------------

ANG_VEL_SCALE = 0.25
DOF_POS_SCALE = 1.0
DOF_VEL_SCALE = 0.05
ANKLE_DOF_INDICES = (4, 5, 10, 11)  # ankle pitch/roll, left then right, in TWIST2's order

# normalization.clip_observations, applied to the whole vector before the network.
OBS_CLIP = 100.0
# normalization.clip_actions / control.action_scale = 100.0 / 0.5 (humanoid_char.py:132).
# Effectively never binds; the deploy runner uses a much tighter 10.0 instead.
ACTION_CLIP = 200.0

# sim.dt 0.002 x control.decimation 10. The shipped sim2sim script runs the policy at 100 Hz
# instead, which is a deploy choice, not what the weights were trained at.
CONTROL_DT = 0.02

# Reference sample offsets in control steps, for the leading and trailing mimic blocks.
MIMIC_LOOKAHEAD_STEPS = 1
FUTURE_LOOKAHEAD_STEPS = 0
DEPLOY_FUTURE_CONVENTION = False  # True -> both blocks sample the reference at t

# TWIST2's joint order is its URDF order (g1_custom_collision_29dof.urdf): whole left leg,
# whole right leg, waist yaw/roll/pitch, whole left arm, whole right arm. That is the same
# order our robot config uses, so no permutation is needed -- but the adapter asserts the
# names match rather than trusting this comment.
DOF_NAMES: List[str] = [
    "left_hip_pitch_joint",
    "left_hip_roll_joint",
    "left_hip_yaw_joint",
    "left_knee_joint",
    "left_ankle_pitch_joint",
    "left_ankle_roll_joint",
    "right_hip_pitch_joint",
    "right_hip_roll_joint",
    "right_hip_yaw_joint",
    "right_knee_joint",
    "right_ankle_pitch_joint",
    "right_ankle_roll_joint",
    "waist_yaw_joint",
    "waist_roll_joint",
    "waist_pitch_joint",
    "left_shoulder_pitch_joint",
    "left_shoulder_roll_joint",
    "left_shoulder_yaw_joint",
    "left_elbow_joint",
    "left_wrist_roll_joint",
    "left_wrist_pitch_joint",
    "left_wrist_yaw_joint",
    "right_shoulder_pitch_joint",
    "right_shoulder_roll_joint",
    "right_shoulder_yaw_joint",
    "right_elbow_joint",
    "right_wrist_roll_joint",
    "right_wrist_pitch_joint",
    "right_wrist_yaw_joint",
]


def offsets(terms: List[Tuple[str, int]]) -> Dict[str, slice]:
    """Map each term name to its slice of the flat vector."""
    out, start = {}, 0
    for name, dim in terms:
        out[name] = slice(start, start + dim)
        start += dim
    return out


OFFSETS = offsets(TERMS)
MIMIC_OFFSETS = offsets(MIMIC_TERMS)
PROPRIO_OFFSETS = offsets(PROPRIO_TERMS)


def check_layout() -> None:
    """Fail loudly if a transcribed layout no longer sums to the ONNX input width."""
    for label, terms, expected in (
        ("observation", TERMS, OBS_DIM),
        ("mimic block", MIMIC_TERMS, MIMIC_DIM),
        ("proprio block", PROPRIO_TERMS, PROPRIO_DIM),
    ):
        total = sum(dim for _, dim in terms)
        if total != expected:
            raise ValueError(
                f"TWIST2 {label} layout sums to {total}, but {expected} is declared "
                f"(difference {expected - total:+d}). The transcription is stale."
            )
    if len(DOF_NAMES) != ACTION_DIM:
        raise ValueError(f"expected {ACTION_DIM} joint names, got {len(DOF_NAMES)}")


check_layout()
