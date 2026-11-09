"""HEFT's G1 actuator model and action decoding, from the config that trained it.

Source: ``active_adaptation/assets/humanoid.py`` -- six ``BuiltinPositionActuatorCfg``
groups, matched against joint names by regex, plus ``G1_INIT_STATE``. The deploy runtime's
``kps_real`` / ``kds_real`` in ``sim2real/config/controller.yaml`` are the same numbers in a
different joint order, so sim and real agree and there is no gain choice to make.

HEFT drives a much SOFTER robot than either TWIST2 or our own config: 99 N.m/rad at the hip
pitch against TWIST2's 100 but only 14.3 at the shoulder against TWIST2's 40, and 8.6 at the
wrist pitch/yaw. Compliance is partly a plant property here, not only a policy one -- an arm
that yields under 18 N is an arm whose position loop is weak enough to be pushed. Scoring
HEFT under our gains would replace exactly the property being measured, which is why
``--native-gains`` matters more for this tracker than for the others.

The effort limits also differ from ours and are patched rather than asserted: HEFT's hip
pitch/roll and knee carry 139 N.m against 88 elsewhere in the leg, and its wrist pitch/yaw
are limited to 13.4 N.m.
"""

from typing import List, Sequence, Tuple

# (regex-ish name fragment tuple, stiffness, damping, armature, effort limit), one row per
# BuiltinPositionActuatorCfg group. Matching is by substring in the order given, which
# reproduces mjlab's regex resolution for these particular patterns.
ACTUATOR_GROUPS: List[Tuple[Tuple[str, ...], float, float, float, float]] = [
    (("elbow", "shoulder_pitch", "shoulder_roll", "shoulder_yaw", "wrist_roll"),
     14.25062309787429, 0.907222843292423, 0.003609725, 25.0),
    (("hip_pitch", "hip_roll", "knee"),
     99.09842777666113, 6.3088018534966395, 0.025101925, 139.0),
    (("hip_yaw", "waist_yaw"),
     40.17923847137318, 2.5578897650279457, 0.010177520, 88.0),
    (("wrist_pitch", "wrist_yaw"),
     8.611032447370201, 0.548195351665136, 0.0021812, 13.4),
    (("waist_pitch", "waist_roll"),
     28.50124619574858, 1.814445686584846, 0.00721945, 35.0),
    (("ankle_pitch", "ankle_roll"),
     28.50124619574858, 1.814445686584846, 0.00721945, 35.0),
]

# ``G1_INIT_STATE.joint_pos``, keyed the same way it is written there. The action is an
# offset from this pose, so it is the ``pd_action_offset`` the environment must use.
DEFAULT_JOINT_POS: List[Tuple[str, float]] = [
    ("hip_pitch", -0.28),
    ("knee", 0.5),
    ("ankle_pitch", -0.23),
    ("elbow", 0.87),
    ("left_shoulder_roll", 0.16),
    ("right_shoulder_roll", -0.16),
    ("left_shoulder_pitch", 0.35),
    ("right_shoulder_pitch", 0.35),
]

# ``action.action_scaling`` in cfg/task/G1/G1_tracking.yaml: the arms get twice the authority
# the legs do, so a single uniform scale would either halve the arm range or double the leg
# range. Both would change what the policy does under a hand push.
ACTION_SCALING: List[Tuple[str, float]] = [
    ("elbow", 1.0),
    ("shoulder", 1.0),
    ("wrist", 1.0),
    ("hip_roll", 0.5),
    ("hip_yaw", 0.5),
    ("hip_pitch", 0.5),
    ("knee", 0.5),
    ("waist", 0.5),
    ("ankle", 0.5),
]


def _match(table, joint_name: str, what: str) -> float:
    for key, value in table:
        if key in joint_name:
            return value
    raise KeyError(f"no HEFT {what} entry matches joint {joint_name!r}")


def joint_gains(dof_names: Sequence[str]) -> List[Tuple[float, float, float, float]]:
    """(stiffness, damping, armature, effort_limit) per joint, in the given joint order."""
    rows = []
    for name in dof_names:
        for fragments, stiffness, damping, armature, effort in ACTUATOR_GROUPS:
            if any(fragment in name for fragment in fragments):
                rows.append((stiffness, damping, armature, effort))
                break
        else:
            raise KeyError(f"no HEFT actuator group matches joint {name!r}")
    return rows


def default_dof_pos(dof_names: Sequence[str]) -> List[float]:
    """HEFT's default pose in the given joint order; unlisted joints are zero."""
    out = []
    for name in dof_names:
        for key, value in DEFAULT_JOINT_POS:
            if key in name:
                out.append(value)
                break
        else:
            out.append(0.0)
    return out


def action_scaling(dof_names: Sequence[str]) -> List[float]:
    """HEFT's per-joint action scale in the given joint order."""
    return [_match(ACTION_SCALING, name, "action scale") for name in dof_names]
