"""Any2Track / OpenTrack's ONNX observation layout, transcribed and dimension-checked.

The released generalist student is a single MLP taking one flat vector, so every term's
meaning is carried entirely by its offset -- and unlike TWIST2 the layout is not fixed by
the export: ``obs_keys`` is a list in the ``config.json`` that ships beside ``model.onnx``,
and the same code base trains policies with different lists. So this module does not
hardcode one vector. It declares the width and the semantics of every term the release
knows how to build, and the adapter assembles them in the order that checkpoint's own
config asks for, then checks the total against the width the ONNX graph declares.

For ``general_tracker_lafan1_v2`` that list is::

    dif_joint_pos, dif_joint_vel, gvec_pelvis, gyro_pelvis, joint_pos,
    joint_vel, last_motor_targets, ref_feet_height, ref_root_height

which sums to 5*29 + 3 + 3 + 4 + 1 = 156, the graph's declared input width.

Sources, in order of authority:

* ``track_mj/envs/g1_tracking_dagger/train/g1_env_tracking_general.py`` ``_get_obs`` and
  ``_get_motor_targets`` -- the env that produced the weights. Ground truth for term
  construction, scaling, and the action's residual base.
* ``track_mj/envs/g1_tracking_dagger/g1_tracking_constants.py`` -- joint order, default
  pose, gains, and the foot-site list.
* ``storage/assets/unitree_g1/g1_mjx.xml`` -- where the sites and the IMU actually sit.
* ``deploy/state_machine/fsm_tracker_controller.cpp`` -- the shipped real-robot runner.
  A cross-check, not authoritative: where it differs from training, training wins. It
  agrees with training on every term used by the generalist, and it is the only place the
  ``ref_root_*`` terms are spelled out for a single reference frame, which is why the
  three of them below follow it.

What the generalist does NOT observe is the interesting part. There is no world position,
no root velocity, no root orientation beyond the gravity direction, and no future
reference -- the policy sees the reference only as a joint-space difference plus two
heights. Global tracking is outside its loop even more completely than TWIST2's, so its
MPJPE-G is not comparable to a globally-tracking policy's and MPJPE-L carries the signal.

Observation normalization: there is none. The MLP consumes raw terms and ends in a
``tanh``, so its action is bounded to +-1 rad by construction.
"""

from pathlib import Path
from typing import Dict, List, Sequence, Tuple

ACTION_DIM = 29
NUM_DOF = 29

# The action is a tanh output, so it is a bounded residual in radians. Recorded for the
# record -- nothing needs to clip it.
ACTION_BOUND = 1.0

# ctrl_dt 0.02 (sim_dt 0.002 x 10 substeps). Asserted against the checkpoint's config and
# against our environment's control period.
CONTROL_DT = 0.02

# obs_scales_config. Applied to gyro and joint velocity, and separately to the reference
# velocity difference -- both 0.05 in every released config, but read from the config
# rather than assumed.
JOINT_VEL_SCALE = 0.05
DIF_JOINT_VEL_SCALE = 0.05

# The reference the observation describes LEADS the robot state by one control step.
# ``reset`` initializes the robot on reference frame k, then advances the trajectory handler
# once before building the observation; ``step`` builds the motor target from that same
# advanced frame and only then advances again. So at every policy call the reference in the
# observation and the reference the action is a residual from are the same frame, and that
# frame is one control step ahead of the state the robot is in.
REFERENCE_LOOKAHEAD_STEPS = 1

# ---------------------------------------------------------------------------------------
# Term semantics. Dimensions alone do not determine these, and every one is a way to be
# silently wrong.
#
# gyro_pelvis (3)
#     The ``gyro_pelvis`` sensor: root angular velocity in the PELVIS frame, scaled by
#     obs_scales.joint_vel (0.05). ``imu_in_pelvis`` carries no quat in the MJCF, so the
#     site frame is the pelvis body frame and this is plain root-local angular velocity.
#
# gvec_pelvis (3)
#     ``site_xmat[imu_in_pelvis].T @ [0, 0, -1]`` -- the gravity direction expressed in the
#     pelvis frame, unscaled. Same site, so this is projected gravity in the root frame.
#     Note the sign: gravity DOWN, so a level robot reads (0, 0, -1).
#
# joint_pos (29)
#     Measured joint angle minus Any2Track's default pose, unscaled. The default pose is
#     Any2Track's own (see any2track_actuators.DEFAULT_JOINT_POS), which differs from our
#     robot config's by up to 0.37 rad at the knee -- using ours would bias every reading.
#
# joint_vel (29)
#     Measured joint velocity, scaled by 0.05.
#
# last_motor_targets (29)
#     The previous step's ABSOLUTE joint position target, in radians, unscaled and
#     un-offset. Not the network output, and not a residual: the env stores
#     ``info["last_motor_targets"] = motor_targets`` after decoding. On reset it is
#     initialized to the robot's own joint angles at spawn (``data.qpos[7:]``), not zero --
#     an all-zero slot would claim the previous target was the straight-legged pose.
#
# dif_joint_pos (29)
#     Reference joint angle minus measured, unscaled. Note the order: reference first.
#
# dif_joint_vel (29)
#     (reference joint velocity - measured), scaled by obs_scales.dif_joint_vel (0.05).
#
# ref_root_height (1)
#     Reference pelvis world z, in metres. Absolute, not relative to the robot's own height
#     -- the policy is told where the reference pelvis is but never where its own is, so
#     this term only becomes informative in combination with the joint difference.
#
# ref_feet_height (4)
#     Reference world z of four foot sites, in FEET_ALL_SITES order: left_foot, right_foot,
#     left_foot_top, right_foot_top. The ``*_foot`` sites sit at the ankle-roll body origin
#     and the ``*_foot_top`` sites 0.13 m forward and 0.029 m below it, both in the
#     ankle-roll frame (g1_mjx.xml). So this is a heel/toe height pair per foot, which is
#     what tells the policy the reference's step timing.
#
# ref_root_linvel / ref_root_angvel / ref_root_quat (3 / 3 / 4)
#     Not used by the generalist, used by some specialists. From the deploy runner:
#     linear velocity rotated into the REFERENCE root frame and scaled by 0.05, angular
#     velocity taken as-is in the reference root frame and scaled by 0.05, and the
#     reference root quaternion WXYZ-first, unscaled.
# ---------------------------------------------------------------------------------------

TERM_DIMS: Dict[str, int] = {
    "gyro_pelvis": 3,
    "gvec_pelvis": 3,
    "joint_pos": NUM_DOF,
    "joint_vel": NUM_DOF,
    "last_motor_targets": NUM_DOF,
    "dif_joint_pos": NUM_DOF,
    "dif_joint_vel": NUM_DOF,
    "ref_root_height": 1,
    "ref_feet_height": 4,
    "ref_root_linvel": 3,
    "ref_root_angvel": 3,
    "ref_root_quat": 4,
}

# What ``general_tracker_lafan1_v2/config.json`` asks for. Not used to build the vector --
# the checkpoint's own list is -- but a mismatch is worth printing, because it means the
# checkpoint in hand is not the one these numbers were measured on.
GENERALIST_V2_OBS_KEYS: Tuple[str, ...] = (
    "dif_joint_pos",
    "dif_joint_vel",
    "gvec_pelvis",
    "gyro_pelvis",
    "joint_pos",
    "joint_vel",
    "last_motor_targets",
    "ref_feet_height",
    "ref_root_height",
)
GENERALIST_V2_OBS_DIM = 156

# The four foot sites, as (body, offset in that body's frame), in FEET_ALL_SITES order.
# Our robot has no sites, so the adapter reconstructs these from the reference body pose.
FOOT_SITES: Tuple[Tuple[str, Tuple[float, float, float]], ...] = (
    ("left_ankle_roll_link", (0.0, 0.0, 0.0)),
    ("right_ankle_roll_link", (0.0, 0.0, 0.0)),
    ("left_ankle_roll_link", (0.13, 0.0, -0.029)),
    ("right_ankle_roll_link", (0.13, 0.0, -0.029)),
)

# Any2Track's joint order is its MJCF's actuator order: whole left leg, whole right leg,
# waist yaw/roll/pitch, whole left arm, whole right arm -- the same order our robot config
# uses, so no permutation is needed. The adapter asserts the names match rather than
# trusting this comment.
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


def observation_dim(obs_keys: Sequence[str]) -> int:
    """Width of the flat vector produced by this key list."""
    unknown = [key for key in obs_keys if key not in TERM_DIMS]
    if unknown:
        raise ValueError(
            f"this checkpoint's config.json asks for observation terms this adapter does "
            f"not build: {unknown}. Known terms: {sorted(TERM_DIMS)}."
        )
    return sum(TERM_DIMS[key] for key in obs_keys)


def offsets(obs_keys: Sequence[str]) -> Dict[str, slice]:
    """Map each term name to its slice of the flat vector, for debugging."""
    out, start = {}, 0
    for key in obs_keys:
        out[key] = slice(start, start + TERM_DIMS[key])
        start += TERM_DIMS[key]
    return out


def resolve_checkpoint(path: Path) -> Tuple[Path, Path]:
    """Find ``model.onnx`` and the ``config.json`` that defines its observation.

    Accepts either the ONNX file or the directory holding it. The config must sit beside
    the graph: it is what says which terms the graph's input width is made of, and running
    without it would mean guessing a layout that the release does not fix.
    """
    path = Path(path)
    onnx = path if path.suffix == ".onnx" else path / "model.onnx"
    if not onnx.exists():
        raise FileNotFoundError(f"no Any2Track ONNX at {onnx}")
    config = onnx.parent / "config.json"
    if not config.exists():
        raise FileNotFoundError(
            f"no config.json beside {onnx}. The observation layout is defined by that "
            "file's env_config.obs_keys, not by the graph, so it is required."
        )
    return onnx, config


def check_layout(obs_keys: Sequence[str], graph_width: int) -> None:
    """Fail now, loudly, rather than on a shape error deep in a 7000-clip run."""
    total = observation_dim(obs_keys)
    if total != graph_width:
        raise ValueError(
            f"Any2Track observation layout sums to {total} for keys {list(obs_keys)}, but "
            f"the ONNX graph declares {graph_width} (difference {graph_width - total:+d}). "
            "Either the transcription is stale or the config and the graph are not a pair."
        )
    if len(DOF_NAMES) != ACTION_DIM:
        raise ValueError(f"expected {ACTION_DIM} joint names, got {len(DOF_NAMES)}")
