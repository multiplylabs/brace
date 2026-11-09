"""TWIST2's G1 actuator model and action decoding, from its training config.

A policy is trained against a particular closed loop. TWIST2's network emits a residual that
becomes a joint target via ``target = 0.5 * action + default_pose``, and that target is then
chased by a PD controller with TWIST2's own gains. Running the policy under different gains
changes the plant it is driving, so the score would measure "TWIST2 on someone else's robot"
rather than TWIST2.

The difference is large. TWIST2 runs a much stiffer robot than our config does -- 100 vs 40
N.m/rad at the hip pitch, 150 vs 99 at the knee, 40 vs 14 at the shoulder -- with damping
that is lower in the legs and higher in the arms. Effort limits are identical between the
two (verified against ``g1_custom_collision_29dof.urdf``), so only the gains, the armature
and the action decoding need replacing.

Source: ``legged_gym/legged_gym/envs/g1/g1_mimic_distill_config.py`` (``class control``,
``class init_state``, ``class asset``). legged_gym matches gains by substring against the
joint name, which is why the tables below are keyed the same way.

The shipped MuJoCo runner disagrees with training on the wrists -- it uses stiffness 4.0 /
damping 0.2 there against training's 40 / 5, a 10x softer wrist. That is a deploy-time
choice made after the weights were frozen; training is what the policy was optimized
against, and is what these tables reproduce.
"""

from typing import List, Tuple

# Joint-name substring -> stiffness [N.m/rad], matched in order.
STIFFNESS: List[Tuple[str, float]] = [
    ("hip_yaw", 100.0),
    ("hip_roll", 100.0),
    ("hip_pitch", 100.0),
    ("knee", 150.0),
    ("ankle", 40.0),
    ("waist", 150.0),
    ("shoulder", 40.0),
    ("elbow", 40.0),
    ("wrist", 40.0),
]

# Joint-name substring -> damping [N.m.s/rad].
DAMPING: List[Tuple[str, float]] = [
    ("hip_yaw", 2.0),
    ("hip_roll", 2.0),
    ("hip_pitch", 2.0),
    ("knee", 4.0),
    ("ankle", 2.0),
    ("waist", 4.0),
    ("shoulder", 5.0),
    ("elbow", 5.0),
    ("wrist", 5.0),
]

# Rotor inertia reflected through the gearbox, in TWIST2's joint order (asset.dof_armature).
# Differs from ours mainly at the ankles (0.0036 against our 0.0072) and the waist roll/pitch
# (0.0103 against our 0.0072).
ARMATURE: List[float] = (
    [0.0103, 0.0251, 0.0103, 0.0251, 0.003597, 0.003597] * 2
    + [0.0103] * 3
    + [0.003597, 0.003597, 0.003597, 0.003597, 0.003597, 0.00425, 0.00425] * 2
)

# init_state.default_joint_angles, in TWIST2's joint order. The action is an offset from
# THIS pose, and the proprioceptive joint term is measured relative to it. Note the shipped
# MuJoCo runner spawns the robot with shoulder_roll +-0.2 while still using +-0.4 here; the
# spawn pose is irrelevant to us because episodes are initialized on the reference.
DEFAULT_DOF_POS: List[float] = [
    -0.2,
    0.0,
    0.0,
    0.4,
    -0.2,
    0.0,  # left leg
    -0.2,
    0.0,
    0.0,
    0.4,
    -0.2,
    0.0,  # right leg
    0.0,
    0.0,
    0.0,  # waist yaw, roll, pitch
    0.0,
    0.4,
    0.0,
    1.2,
    0.0,
    0.0,
    0.0,  # left arm
    0.0,
    -0.4,
    0.0,
    1.2,
    0.0,
    0.0,
    0.0,  # right arm
]

# control.action_scale -- one uniform value for every joint, unlike the per-joint
# effort/stiffness scaling our own policy uses.
ACTION_SCALE = 0.5

# Effort limits are identical to ours; asserted rather than patched. From the URDF.
EFFORT_LIMITS: List[float] = (
    [88.0, 139.0, 88.0, 139.0, 50.0, 50.0] * 2 + [88.0, 50.0, 50.0] + [25.0, 25.0, 25.0, 25.0, 25.0, 5.0, 5.0] * 2
)


def _match(table: List[Tuple[str, float]], joint_name: str) -> float:
    """legged_gym's gain lookup: first substring that appears in the joint name wins."""
    for key, value in table:
        if key in joint_name:
            return value
    raise KeyError(f"no TWIST2 gain entry matches joint {joint_name!r}")


def joint_gains(dof_names) -> List[Tuple[float, float, float]]:
    """(stiffness, damping, armature) per joint, for the given joint order."""
    return [
        (_match(STIFFNESS, name), _match(DAMPING, name), armature)
        for name, armature in zip(dof_names, ARMATURE, strict=True)
    ]


if not len(ARMATURE) == len(DEFAULT_DOF_POS) == len(EFFORT_LIMITS) == 29:
    raise ValueError("TWIST2 actuator tables must all have 29 entries")
