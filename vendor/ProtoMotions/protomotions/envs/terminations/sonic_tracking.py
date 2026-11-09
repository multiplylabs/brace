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
"""SONIC's motion-tracking success criterion, as evaluation components.

SONIC (GR00T-WholeBodyControl) scores a clip as successful when its episode never
terminates, and its eval termination set deliberately contains no global body-position
test -- the tracker follows a motion locally rather than a world trajectory, so world
position error is not evidence of bad tracking. Three terms, all height or orientation
(``gear_sonic/config/manager_env/terminations/tracking/eval.yaml``):

    anchor_height  |z_ref_root - z_robot_root|                     > 0.25 m
    anchor_ori     angle between reference and robot root quats    > 1.0 rad
    ee_height      max |z error| over ankle_roll + wrist_yaw links > 0.25 m

SONIC measures the last one against a reference re-anchored to the robot each step, but
that re-anchoring translates in XY and rotates about yaw only -- neither changes a body's
height -- so comparing raw world heights is equivalent and needs no realignment here.

Its own metrics are reported both over all clips and over successful clips only; the
latter has no equivalent in this evaluator, so read ``eval/<name>/mean`` as SONIC's "All".
"""
from typing import Dict

import torch
from torch import Tensor

from protomotions.envs.mdp_component import MdpComponent
from protomotions.envs.context_views import EnvContext
from protomotions.envs.terminations.tracking import anchor_height_error_value
from protomotions.utils.rotations import quat_diff_rad

# SONIC's ee_body_pos body set (gear_sonic .../terms/ee_body_pos.yaml).
SONIC_EE_BODY_NAMES = (
    "left_ankle_roll_link",
    "right_ankle_roll_link",
    "left_wrist_yaw_link",
    "right_wrist_yaw_link",
)


def anchor_ori_error_angle(
    current_anchor_rot: Tensor,
    ref_rigid_body_rot: Tensor,
    anchor_idx: int,
) -> Tensor:
    """Angle between the reference and current anchor orientations.

    The full quaternion difference, matching IsaacLab's ``quat_error_magnitude`` that
    SONIC uses -- heading included, unlike the heading-stripped local metrics. Note that
    ProtoMotions' own ``anchor_ori_error_value`` is a projected-gravity difference (tilt
    only) and is NOT interchangeable with this.

    Args:
        current_anchor_rot: Current anchor rotation [num_envs, 4] (w-last).
        ref_rigid_body_rot: Reference body rotations [num_envs, num_bodies, 4] (w-last).
        anchor_idx: Index of the anchor body.

    Returns:
        Orientation error per env [num_envs] in radians.
    """
    return quat_diff_rad(current_anchor_rot, ref_rigid_body_rot[:, anchor_idx, :], w_last=True)


def body_height_max_error(
    current_rigid_body_pos: Tensor,
    ref_rigid_body_pos: Tensor,
    body_indices: Tensor,
) -> Tensor:
    """Largest absolute height error across a subset of bodies.

    Args:
        current_rigid_body_pos: Current body positions [num_envs, num_bodies, 3].
        ref_rigid_body_pos: Reference body positions [num_envs, num_bodies, 3].
        body_indices: Bodies to check [num_selected].

    Returns:
        Max height error per env [num_envs] in meters.
    """
    height_err = (
        current_rigid_body_pos[:, body_indices, 2] - ref_rigid_body_pos[:, body_indices, 2]
    ).abs()
    return height_err.max(dim=-1).values


def resolve_body_indices(body_names, wanted=SONIC_EE_BODY_NAMES) -> Tensor:
    """Map body names to indices in the robot's body ordering.

    Args:
        body_names: The robot's body names, in kinematic order.
        wanted: Names to look up.

    Returns:
        Long tensor of indices [len(wanted)].

    Raises:
        ValueError: If any wanted name is absent, rather than silently scoring fewer bodies.
    """
    body_names = list(body_names)
    missing = [n for n in wanted if n not in body_names]
    if missing:
        raise ValueError(f"bodies not found in the robot: {missing}")
    return torch.tensor([body_names.index(n) for n in wanted], dtype=torch.long)


def sonic_anchor_height_component(threshold: float = 0.25) -> MdpComponent:
    """Root height error (SONIC's ``anchor_pos`` term -> ``exceeded_anchor_height``)."""
    return MdpComponent(
        compute_func=anchor_height_error_value,
        dynamic_vars={
            "current_anchor_pos": EnvContext.current.anchor_pos,
            "ref_rigid_body_pos": EnvContext.mimic.ref_state.rigid_body_pos,
            "anchor_idx": EnvContext.mimic.anchor_idx,
        },
        static_params={"threshold": threshold},
    )


def sonic_anchor_ori_component(threshold: float = 1.0) -> MdpComponent:
    """Root orientation error in radians (SONIC's ``anchor_ori_full`` term).

    SONIC squares the angle and compares against 1.0, which is the same test as
    ``angle > 1.0 rad`` (57 degrees); the threshold here is the angle itself.
    """
    return MdpComponent(
        compute_func=anchor_ori_error_angle,
        dynamic_vars={
            "current_anchor_rot": EnvContext.current.anchor_rot,
            "ref_rigid_body_rot": EnvContext.mimic.ref_state.rigid_body_rot,
            "anchor_idx": EnvContext.mimic.anchor_idx,
        },
        static_params={"threshold": threshold},
    )


def sonic_ee_height_component(body_indices: Tensor, threshold: float = 0.25) -> MdpComponent:
    """End-effector height error (SONIC's ``ee_body_pos`` term -> ``exceeded_body_height``)."""
    return MdpComponent(
        compute_func=body_height_max_error,
        dynamic_vars={
            "current_rigid_body_pos": EnvContext.current.rigid_body_pos,
            "ref_rigid_body_pos": EnvContext.mimic.ref_state.rigid_body_pos,
        },
        static_params={"body_indices": body_indices, "threshold": threshold},
    )


def sonic_evaluation_components(
    body_names,
    anchor_height_threshold: float = 0.25,
    anchor_ori_threshold: float = 1.0,
    ee_height_threshold: float = 0.25,
) -> Dict[str, MdpComponent]:
    """SONIC's three eval terms, ready to drop into ``EvaluatorConfig.evaluation_components``.

    Because ``success_rate`` is ``1 - (any thresholded component failed)``, registering
    exactly these three -- and leaving every other component's threshold unset -- makes
    the reported success rate SONIC's criterion.

    Args:
        body_names: The robot's body names, in kinematic order.
        anchor_height_threshold: Root height error limit, metres.
        anchor_ori_threshold: Root orientation error limit, radians.
        ee_height_threshold: End-effector height error limit, metres.

    Returns:
        Dict of named MdpComponents.
    """
    return {
        "sonic_anchor_height": sonic_anchor_height_component(anchor_height_threshold),
        "sonic_anchor_ori": sonic_anchor_ori_component(anchor_ori_threshold),
        "sonic_ee_height": sonic_ee_height_component(
            resolve_body_indices(body_names), ee_height_threshold
        ),
    }
