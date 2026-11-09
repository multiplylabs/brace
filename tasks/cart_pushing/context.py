# SPDX-License-Identifier: Apache-2.0
"""Cart-pushing context view, declared out-of-tree.

This lives in BRACE (not the ProtoMotions fork). The control attaches an
instance at runtime via ``ctx.cart_pushing = CartPushingContext(...)``; the
experiment/control reference the class-level ``CartPushing`` path object for
dynamic-var bindings, replacing the in-fork ``EnvContext.cart_pushing``
NestedField with the generic ``external_namespace`` helper.
"""

from protomotions.envs.context_paths import FieldPath, external_namespace
from torch import Tensor


class CartPushingContext:
    """View for cart-pushing control context.

    Steering targets are defined in the trolley frame; world-frame directions are
    also exposed for policy observations. Trolley pose history supports velocity rewards.
    """

    tar_dir: Tensor = FieldPath()
    tar_dir_trolley: Tensor = FieldPath()
    tar_dir_theta: Tensor = FieldPath()
    tar_speed: Tensor = FieldPath()
    tar_face_dir: Tensor = FieldPath()
    tar_face_dir_trolley: Tensor = FieldPath()
    prev_trolley_pos: Tensor = FieldPath()
    trolley_pos: Tensor = FieldPath()
    trolley_rot: Tensor = FieldPath()
    trolley_lin_vel: Tensor = FieldPath()
    trolley_ang_vel: Tensor = FieldPath()
    # Wrist orientation captured at reset (palms-down as spawned) -> maintain target.
    init_wrist_rot: Tensor = FieldPath()

    def __init__(
        self,
        tar_dir: Tensor,
        tar_dir_trolley: Tensor,
        tar_dir_theta: Tensor,
        tar_speed: Tensor,
        tar_face_dir: Tensor,
        tar_face_dir_trolley: Tensor,
        prev_trolley_pos: Tensor,
        trolley_pos: Tensor,
        trolley_rot: Tensor,
        trolley_lin_vel: Tensor,
        trolley_ang_vel: Tensor,
        init_wrist_rot: Tensor,
    ):
        self.tar_dir = tar_dir
        self.tar_dir_trolley = tar_dir_trolley
        self.tar_dir_theta = tar_dir_theta
        self.tar_speed = tar_speed
        self.tar_face_dir = tar_face_dir
        self.tar_face_dir_trolley = tar_face_dir_trolley
        self.prev_trolley_pos = prev_trolley_pos
        self.trolley_pos = trolley_pos
        self.trolley_rot = trolley_rot
        self.trolley_lin_vel = trolley_lin_vel
        self.trolley_ang_vel = trolley_ang_vel
        self.init_wrist_rot = init_wrist_rot


_FIELDS = [
    "tar_dir",
    "tar_dir_trolley",
    "tar_dir_theta",
    "tar_speed",
    "tar_face_dir",
    "tar_face_dir_trolley",
    "prev_trolley_pos",
    "trolley_pos",
    "trolley_rot",
    "trolley_lin_vel",
    "trolley_ang_vel",
    "init_wrist_rot",
]

# Class-level path object referenced by the experiment + control for dynamic-var
# bindings (e.g. CartPushing.tar_dir_trolley -> FieldPath "cart_pushing.tar_dir_trolley").
CartPushing = external_namespace("cart_pushing", _FIELDS)
