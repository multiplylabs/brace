"""SONIC's G1 actuator model, from its own IsaacLab robot config.

A policy is trained against a particular closed loop. SONIC's decoder emits a residual that
becomes a joint target via ``target = action * 0.25 * effort_limit / stiffness + default``,
and that target is then chased by a PD controller with SONIC's own gains. Running its policy
under different gains changes the plant it is driving, so the resulting score measures
"SONIC on someone else's robot" rather than SONIC.

The difference is not academic here: our G1 config gives the hip pitch the 7520_14 motor
(stiffness 40.2, armature 0.0102) while SONIC uses 7520_22 (stiffness 99.1, armature
0.0251) -- a 2.5x stiffer leg.

SOURCE. Every number below is transcribed from ``G1_CYLINDER_MODEL_12_DEX_CFG`` in
``gear_sonic/envs/manager_env/robots/g1.py`` of the GR00T-WholeBodyControl release, which is
the ArticulationCfg the checkpoint was trained under. That config groups joints into
actuator groups (legs / feet / waist / waist_yaw / arms) and states ``effort_limit_sim``,
``velocity_limit_sim``, stiffness, damping and armature per group -- so the group is the
unit of transcription here, not the motor part number.

The distinction matters because the group limits are NOT the motor's nominal limits. The
feet and waist-roll/pitch groups carry a 2x boost on stiffness, damping AND armature, and
run at ``effort_limit_sim=50`` rather than the 5020's nominal 25 N.m. Deriving the effort
limit from the motor part instead halves the torque available to the ankles -- the joints
that keep the robot upright, and the same ones carrying the 2x gain -- which reads from the
outside as SONIC being unable to balance.

Gains follow a second-order model, ``stiffness = armature * omega^2`` and
``damping = 2 * zeta * armature * omega`` with omega = 10 Hz and zeta = 2. The group's 2x
boost is applied to the armature term, so all three scale together.
"""

import math
import re
from typing import List, Tuple

NATURAL_FREQ = 10.0 * 2.0 * math.pi
DAMPING_RATIO = 2.0

# Rotor inertia per motor part, from the ARMATURE_* constants in g1.py.
ARMATURE = {
    "5020": 0.003609725,
    "7520_14": 0.010177520,
    "7520_22": 0.025101925,
    "4010": 0.004250000,
}


def _gains(motor: str, boost: float = 1.0) -> Tuple[float, float, float]:
    """(stiffness, damping, armature) for a motor part, with the group's gain boost."""
    armature = ARMATURE[motor] * boost
    return armature * NATURAL_FREQ**2, 2.0 * DAMPING_RATIO * armature * NATURAL_FREQ, armature


# (joint-name regex, motor, gain boost, effort_limit_sim, velocity_limit_sim), one entry per
# actuator group in g1.py -- split where that group states per-joint limits. Matched in order.
ACTUATOR_GROUPS = [
    # "legs"
    (r".*_hip_yaw_joint$", "7520_14", 1.0, 88.0, 32.0),
    (r".*_hip_roll_joint$", "7520_22", 1.0, 139.0, 20.0),
    (r".*_hip_pitch_joint$", "7520_22", 1.0, 139.0, 20.0),
    (r".*_knee_joint$", "7520_22", 1.0, 139.0, 20.0),
    # "feet" -- 2x stiffness/damping/armature, and 50 N.m rather than the 5020's nominal 25
    (r".*_ankle_(pitch|roll)_joint$", "5020", 2.0, 50.0, 37.0),
    # "waist" -- same 2x boost and 50 N.m
    (r"waist_(roll|pitch)_joint$", "5020", 2.0, 50.0, 37.0),
    # "waist_yaw"
    (r"waist_yaw_joint$", "7520_14", 1.0, 88.0, 32.0),
    # "arms"
    (r".*_wrist_(pitch|yaw)_joint$", "4010", 1.0, 5.0, 22.0),
    (
        r".*_(shoulder_pitch|shoulder_roll|shoulder_yaw|elbow|wrist_roll)_joint$",
        "5020",
        1.0,
        25.0,
        37.0,
    ),
]


def _group(joint: str):
    for pattern, motor, boost, effort, velocity in ACTUATOR_GROUPS:
        if re.match(pattern, joint):
            return motor, boost, effort, velocity
    raise KeyError(f"no SONIC actuator group matches joint {joint!r}")


def joint_gains(dof_names) -> List[Tuple[float, float, float, float, float]]:
    """(stiffness, damping, armature, effort_limit, velocity_limit) per joint, in the given order."""
    out = []
    for joint in dof_names:
        motor, boost, effort, velocity = _group(joint)
        stiffness, damping, armature = _gains(motor, boost)
        out.append((stiffness, damping, armature, effort, velocity))
    return out


def action_scales(dof_names) -> List[float]:
    """Per-joint ``0.25 * effort_limit_sim / stiffness``, in the given order.

    This is ``G1_MODEL_12_ACTION_SCALE`` in g1.py, built from the same group values. The 2x
    boost cancels here -- it multiplies both the group's stiffness and (for feet and waist)
    the group's effort limit -- so the boosted joints scale as their unboosted motor would.
    """
    out = []
    for joint in dof_names:
        motor, boost, effort, _ = _group(joint)
        stiffness, _, _ = _gains(motor, boost)
        out.append(0.25 * effort / stiffness)
    return out
