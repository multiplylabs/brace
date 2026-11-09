"""SONIC v1.1's ONNX observation layout, transcribed and dimension-checked.

Both of SONIC's ONNX graphs take a single flat float vector, so every term's meaning is
carried entirely by its offset. Getting one offset wrong produces a policy that still walks
but tracks badly -- indistinguishable, from the outside, from SONIC simply being worse than
advertised. Hence this module: the layout is written down once, and ``check_layouts``
asserts each block sums to the dimension the ONNX graph actually declares.

Sources, in order of authority:

* ``gear_sonic_deploy/src/g1/g1_deploy_onnx_ref/src/g1_deploy_onnx_ref.cpp`` -- a
  ``{name, dimension, gatherer}`` table used to drive the real robot. This is the ground
  truth for per-term dimensions.
* ``sonic_v1_1/observation_config.yaml`` -- the term ORDER within each vector, and which
  terms each encoder mode actually requires.

Do not use the release pair vendored at ``gear_sonic_deploy/policy/release/`` or published
at the HF repo root: its ``model_encoder.onnx`` takes 1762 inputs while the
``observation_config.yaml`` beside it documents 436, and no shipped config states 1762. The
``sonic_v1_1`` pair is the only one whose weights and config agree (verified: encoder
1751 -> 64, decoder 994 -> 29).

G1 mode (``mode_id`` 0) requires only ``ENCODER_G1_MODE_TERMS``; the teleop and SMPL slots
stay zero. That is 4 encoder terms and 5 proprioceptive histories to fill, not 12.
"""

from typing import Dict, List, Tuple

# ONNX-declared input widths, read back from the graphs themselves.
ENCODER_INPUT_DIM = 1751
DECODER_INPUT_DIM = 994
TOKEN_DIM = 64
ACTION_DIM = 29

# (name, dimension), in the order the vector concatenates them.
#
# THE (10, 58) RESHAPE IS NOT A FRAME-MAJOR LAYOUT -- measured the hard way, so it is
# written down here. The encoder graph slices ``obs_dict[:, 4:584]`` and reshapes it to
# ``(10, 58)``, which reads as 10 frames of ``[29 positions, 29 velocities]``. It is not.
# ``TrackingCommand.command_multi_future`` (gear_sonic ``envs/manager_env/mdp/commands.py``)
# is ``cat([joint_pos_multi_future, joint_vel_multi_future], dim=1)`` -- all ten frames of
# position, THEN all ten of velocity -- and ``command_multi_future_nonflat`` reshapes THAT
# to ``(10, 58)``. So the leading axis is not frames; it is an artifact of reshaping a
# term-major vector, and the two 290-blocks below are the correct way to fill it.
# Rearranging them into a genuine per-frame interleave scores 16.1% against 27.7% on the
# 504-clip gate set, which is the measurement behind this paragraph.
ENCODER_TERMS: List[Tuple[str, int]] = [
    # obs_dict[0] is the encoder mode as a SCALAR (the graph opens with a Gather at index 0,
    # not a one-hot); [1:4] is read by nothing. G1 mode is 0, so all four staying zero is
    # correct, and the 4-wide block keeps the offsets below aligned with the deploy table.
    ("encoder_mode_4", 4),
    ("motion_joint_positions_10frame_step5", 290),  # 29 joints x 10 frames
    ("motion_joint_velocities_10frame_step5", 290),
    ("motion_anchor_orientation_heading_10frame_step5", 60),  # 6D rotation x 10 frames
    ("motion_anchor_orientation_heading", 6),
    ("motion_joint_positions_lowerbody_10frame_step5", 120),  # 12 lower-body joints x 10
    ("motion_joint_velocities_lowerbody_10frame_step5", 120),
    ("vr_3point_local_target", 9),
    ("vr_3point_local_orn_target", 12),
    ("smpl_joints_10frame_step1", 720),  # 24 joints x 3 x 10 frames
    ("smpl_anchor_orientation_heading_10frame_step1", 60),
    ("motion_joint_positions_wrists_10frame_step1", 60),
]

DECODER_TERMS: List[Tuple[str, int]] = [
    ("token_state", TOKEN_DIM),  # the encoder's output
    ("his_base_angular_velocity_10frame_step1", 30),  # 3 x 10 frames
    ("his_body_joint_positions_10frame_step1", 290),  # 29 x 10
    ("his_body_joint_velocities_10frame_step1", 290),
    ("his_last_actions_10frame_step1", 290),
    ("his_gravity_dir_10frame_step1", 30),
]

# Everything else in the encoder vector is zero when tracking a G1 reference.
ENCODER_G1_MODE_TERMS = (
    "encoder_mode_4",
    "motion_joint_positions_10frame_step5",
    "motion_joint_velocities_10frame_step5",
    "motion_anchor_orientation_heading_10frame_step5",
)
G1_MODE_ID = 0

# Reference lookahead: 10 samples every 5th frame for G1 targets, every frame for history.
MOTION_FRAMES, MOTION_STRIDE = 10, 5
HISTORY_FRAMES, HISTORY_STRIDE = 10, 1

CONTROL_DT = 0.02  # sim_dt 0.005 x decimation 4, from sonic_v1_1/config.yaml

# ---------------------------------------------------------------------------------------
# Term semantics, transcribed from the deploy reference (g1_deploy_onnx_ref.cpp and
# include/policy_parameters.hpp). Dimensions alone do not determine these, and every one is
# a way to be silently wrong.
#
# motion_joint_positions_10frame_step5 / _velocities
#     Frame-major WITHIN each block: 10 groups of 29, sampled at current_frame + i*5 and
#     CLAMPED to the last frame of the clip (the reference holds its final pose rather than
#     wrapping). The two blocks are separate and consecutive -- see the reshape note above.
#     ABSOLUTE reference joint angles: ``joint_pos_multi_future`` is a bare
#     ``motion_lib.get_dof_pos``, with no default subtracted. The proprioceptive history
#     next to it IS default-relative (``joint_pos_rel``), so the two streams deliberately
#     have different origins. Making them agree costs 8.5 pp of success on the gate set.
#
# motion_anchor_orientation_heading_10frame_step5   (orientation_mode 1)
#     Per frame: left-multiply the reference root quaternion by the inverse of the ROBOT's
#     current HEADING quaternion (yaw only), convert to a rotation matrix, and emit its
#     first two columns read row-major -- [R00, R01, R10, R11, R20, R21]. Global yaw drift
#     therefore never enters this term.
#
# encoder_mode_4
#     The mode id followed by three zeros. G1 tracking is mode 0.
#
# his_* terms
#     Frame-major, 29 (or 3) per frame, OLDEST FIRST -- the gatherers call
#     GetLatest(n, dt, newest_first=false). Sampled every control step.
# ---------------------------------------------------------------------------------------

# SONIC's observation vectors are in IsaacLab articulation order, which interleaves the
# kinematic tree breadth-first (left_hip_pitch, right_hip_pitch, waist_yaw, left_hip_roll,
# ...). Ours is the MJCF depth-first order (whole left leg, whole right leg, waist, arms).
# Derived from the lower/upper/wrist index tables in policy_parameters.hpp and checked to be
# a bijection. OURS_TO_SONIC[i] is the IsaacLab slot for our joint i.
OURS_TO_SONIC = [
    0,
    3,
    6,
    9,
    13,
    17,
    1,
    4,
    7,
    10,
    14,
    18,
    2,
    5,
    8,
    11,
    15,
    19,
    21,
    23,
    25,
    27,
    12,
    16,
    20,
    22,
    24,
    26,
    28,
]
SONIC_TO_OURS = [
    0,
    6,
    12,
    1,
    7,
    13,
    2,
    8,
    14,
    3,
    9,
    15,
    22,
    4,
    10,
    16,
    23,
    5,
    11,
    17,
    24,
    18,
    25,
    19,
    26,
    20,
    27,
    21,
    28,
]

# The decoder emits a residual, not a joint target:
#     target = action * action_scale + default_angle,  action_scale = 0.25 * effort / stiffness
# g1_action_scale in policy_parameters.hpp is listed in OUR joint order, not IsaacLab's.
ACTION_SCALE_FORMULA = "0.25 * effort_limit / stiffness"

# RESOLVED: everything joint-valued is default-relative. state_logger.cpp:296 recovers a
# measured angle as `body_q[...] + default_angles[i]`, so the logged history is stored as
# (angle - default). The motion reference is stored the same way -- the network compares the
# two streams directly, and making the reference default-relative measurably reduced the
# step-0 command error (0.50 -> 0.31 rad) and halved the peak target.
#
# RESOLVED: no per-term observation scaling. SONIC's training config applies noise to the
# proprioceptive terms but no scale, so every term is fed raw.
#
# ADAPTER STATUS -- gate PASSED. Unloaded PHUMA unseen_video scores 98.6% success
# (MPJPE-L 27.4 mm, MPJPE-G 258 mm), against the paper's published 97.2%, so SONIC's rows
# are recorded.
#
# WHAT THE GATE FAILURE ACTUALLY WAS. It sat at 26.6% for a long time and was diagnosed as a
# closed-loop sim2sim plant mismatch. It was not. The driver had no `apply_sonic_action_map`:
# twist2, heft and any2track each patch `env_config.action_config`, sonic was never added.
# SONIC's adapter finishes its own decode and returns a joint TARGET, so `bm_pd_action` then
# computed `our_offset + our_scale * that_target` -- re-scaling a joint angle by a residual
# gain and adding our default pose on top of a pose. The robot still moved, which is exactly
# why this survived so long: it reads as a policy that shakes and falls rather than as a
# driver bug. Signature to recognise it by: 96.6% of frames flagged high-jerk, mean time to
# failure 1.5 s, MPJPE-L 112 mm. With the map applied those become 12.8%, 2.6 s and 27.4 mm.
#
# WHY THE OBSERVATION EVIDENCE POINTED THE WRONG WAY. The teacher-forced ground-truth test
# (drive the real ONNX with SONIC's own reference motions, robot state == the reference every
# frame) produces smooth in-distribution actions, and did so all along -- it exercises the
# observation path and never the action path, so it could not see this. It did establish
# something real and still true: the observation construction and our proto-g1 retargeting
# are sound.
#
# ALSO CORRECTED WHILE HUNTING IT, each independently checked against the GR00T-WholeBodyControl
# release and each worth roughly nothing on its own -- the action map was the whole gap:
#   * Actuator limits came from motor part numbers, which capped the ankles and waist
#     roll/pitch at the 5020's nominal 25 N.m. SONIC's own ArticulationCfg puts those joints
#     in groups with `effort_limit_sim=50`, and gives the hip pitch the 7520_22 rotor inertia
#     (0.0251, not 0.0102) and a 20 rad/s velocity limit. See sonic_actuators, now transcribed
#     from the actuator GROUPS rather than the parts.
#   * The reference was being made default-relative to match the proprioceptive history.
#     SONIC's `joint_pos_multi_future` is a bare `motion_lib.get_dof_pos` while its
#     proprioception is `joint_pos_rel`; the two streams have different origins on purpose.
#   * `--braced-goal` was unimplemented for sonic, so the exertion cells would have asked it
#     to push without being told to brace, unlike every other tracker.
#
# Earlier fixes, still standing: onnxruntime must be imported before IsaacLab (else the
# process core-dumps with no traceback); the current frame must enter the history BEFORE the
# decoder runs; history is primed with the current state on reset rather than zeroed; and the
# joint permutation was applied inverted (OURS_TO_SONIC/SONIC_TO_OURS are SCATTER maps but the
# adapter GATHERS with them). The permutation is now checked against `G1_ISAACLAB_TO_MUJOCO_DOF`
# and `G1_MUJOCO_TO_ISAACLAB_DOF` in gear_sonic's `robots/g1.py` and matches exactly.


def offsets(terms: List[Tuple[str, int]]) -> Dict[str, slice]:
    """Map each term name to its slice of the flat vector."""
    out, start = {}, 0
    for name, dim in terms:
        out[name] = slice(start, start + dim)
        start += dim
    return out


ENCODER_OFFSETS = offsets(ENCODER_TERMS)
DECODER_OFFSETS = offsets(DECODER_TERMS)


def check_layouts() -> None:
    """Fail loudly if a transcribed layout no longer sums to the ONNX input width."""
    for label, terms, expected in (
        ("encoder", ENCODER_TERMS, ENCODER_INPUT_DIM),
        ("decoder", DECODER_TERMS, DECODER_INPUT_DIM),
    ):
        total = sum(dim for _, dim in terms)
        if total != expected:
            raise ValueError(
                f"SONIC {label} layout sums to {total}, but the ONNX graph declares "
                f"{expected} (difference {expected - total:+d}). The transcription is stale."
            )


check_layouts()
