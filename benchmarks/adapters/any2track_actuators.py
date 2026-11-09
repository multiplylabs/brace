"""Any2Track's G1 actuator model and action decoding, from its training constants.

A policy is trained against a particular closed loop. Any2Track's network emits a bounded
residual that becomes a joint target via ``target = reference_joint_pos + action``, and
that target is chased by a PD controller with Any2Track's own gains. Running the policy
under different gains changes the plant it is driving, so the score would measure
"Any2Track on someone else's robot" rather than Any2Track.

The difference is large, and in the opposite direction from TWIST2's in the upper body.
Any2Track runs a stiffer hip and a far stiffer waist than our config (100 vs 40 N.m/rad at
the hip pitch, 300 vs 88 at the waist) but a much softer arm at the wrists (20 vs 40 for
TWIST2), with leg damping of 2 against our own.

Source: ``track_mj/envs/g1_tracking_dagger/g1_tracking_constants.py`` (``KPs``, ``KDs``,
``TORQUE_LIMIT``, ``DEFAULT_QPOS``) -- the ``# v2`` gain block, which is the one the
released generalist v2 was trained with. The real-robot deploy config
(``deploy/storage/g1_tracking_constant.yaml``) ships the same numbers, so training and
deploy agree here and there is nothing to choose between.

Armature comes from the MJCF joint classes in ``storage/assets/unitree_g1/g1_mjx.xml``
(mujoco_menagerie values). Two plant terms in that file have no counterpart we set --
``damping="0.05"`` and ``frictionloss="0.2"`` on every joint -- so the reproduction of
Any2Track's plant is gains + armature + effort limits, the same depth as the TWIST2 one.
"""

from typing import List, Tuple

# KPs, in Any2Track's (and our) joint order [N.m/rad].
STIFFNESS: List[float] = [
    100.0, 100.0, 100.0, 200.0, 80.0, 20.0,  # left leg
    100.0, 100.0, 100.0, 200.0, 80.0, 20.0,  # right leg
    300.0, 300.0, 300.0,                      # waist yaw, roll, pitch
    90.0, 60.0, 20.0, 60.0, 20.0, 20.0, 20.0,  # left arm
    90.0, 60.0, 20.0, 60.0, 20.0, 20.0, 20.0,  # right arm
]

# KDs [N.m.s/rad].
DAMPING: List[float] = [
    2.0, 2.0, 2.0, 4.0, 2.0, 1.0,
    2.0, 2.0, 2.0, 4.0, 2.0, 1.0,
    10.0, 10.0, 10.0,
    2.0, 2.0, 1.0, 1.0, 1.0, 1.0, 1.0,
    2.0, 2.0, 1.0, 1.0, 1.0, 1.0, 1.0,
]

# Rotor inertia reflected through the gearbox, from the MJCF joint classes.
ARMATURE: List[float] = (
    [0.01017752004, 0.025101925, 0.01017752004, 0.025101925, 0.00721945, 0.00721945] * 2
    + [0.01017752004, 0.00721945, 0.00721945]
    + ([0.003609725] * 5 + [0.00425, 0.00425]) * 2
)

# TORQUE_LIMIT, the clip applied to the PD output each substep. Identical to our effort
# limits, so the driver asserts rather than patches.
EFFORT_LIMITS: List[float] = (
    [88.0, 139.0, 88.0, 139.0, 50.0, 50.0] * 2
    + [88.0, 50.0, 50.0]
    + [25.0, 25.0, 25.0, 25.0, 25.0, 5.0, 5.0] * 2
)

# DEFAULT_QPOS minus its 7 free-joint entries. The proprioceptive joint term is measured
# relative to THIS pose. It is not the pose the action offsets from -- that is the
# reference -- and it is not ours: the knee differs by 0.37 rad.
DEFAULT_JOINT_POS: List[float] = [
    -0.1, 0.0, 0.0, 0.3, -0.2, 0.0,
    -0.1, 0.0, 0.0, 0.3, -0.2, 0.0,
    0.0, 0.0, 0.0,
    0.2, 0.3, 0.0, 1.28, 0.0, 0.0, 0.0,
    0.2, -0.3, 0.0, 1.28, 0.0, 0.0, 0.0,
]

# env_config.action_scale. One uniform value, and it is 1.0: the tanh output IS the
# residual in radians.
ACTION_SCALE = 1.0


def joint_gains() -> List[Tuple[float, float, float]]:
    """(stiffness, damping, armature) per joint, in Any2Track's joint order."""
    return list(zip(STIFFNESS, DAMPING, ARMATURE))


if not len(STIFFNESS) == len(DAMPING) == len(ARMATURE) == len(EFFORT_LIMITS) == len(DEFAULT_JOINT_POS) == 29:
    raise ValueError("Any2Track actuator tables must all have 29 entries")
