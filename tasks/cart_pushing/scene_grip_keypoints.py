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
"""Scene-object grip keypoints for visualization and rewards."""

from __future__ import annotations

from typing import TYPE_CHECKING, Dict, List, Optional, Tuple

import torch
from protomotions.utils.rotations import quat_rotate
from torch import Tensor

if TYPE_CHECKING:
    from protomotions.components.scene_lib import SceneLib

# Offsets in the object articulation root frame (from iom_trolley_articulated.usda).
IOM_TROLLEY_GRIP_KEYPOINTS: Dict[str, Tuple[float, float, float]] = {
    "grip_left": (0.16, 0.25, 0.80),
    "grip_right": (-0.16, 0.25, 0.80),
    "grip_center": (0.0, 0.25, 0.80),
}

GRIP_KEYPOINTS_BY_ASSET_SUBSTRING: Dict[str, Dict[str, Tuple[float, float, float]]] = {
    "iom_trolley": IOM_TROLLEY_GRIP_KEYPOINTS,
}


def lookup_grip_keypoints(object_path: str) -> Optional[Dict[str, Tuple[float, float, float]]]:
    """Return grip keypoints for a scene object asset path, if known."""
    for asset_key, grips in GRIP_KEYPOINTS_BY_ASSET_SUBSTRING.items():
        if asset_key in object_path:
            return grips
    return None


def resolve_scene_grip_keypoints(
    scene_lib: "SceneLib",
    object_index: int = 0,
) -> Optional[Dict[str, Tuple[float, float, float]]]:
    """Resolve grip keypoints from the first scene object in SceneLib."""
    if scene_lib.num_scenes() == 0:
        return None

    scene = scene_lib.scenes[0]
    if object_index >= len(scene.objects):
        return None

    scene_object = scene.objects[object_index]
    object_path = getattr(scene_object, "object_path", None)
    if object_path is None:
        return None

    return lookup_grip_keypoints(object_path)


def grip_keypoints_to_world(
    root_pos: Tensor,
    root_rot: Tensor,
    grip_keypoints: Dict[str, Tuple[float, float, float]],
    w_last: bool = True,
) -> Dict[str, Tensor]:
    """Transform grip keypoints from object root frame to world frame."""
    world_points: Dict[str, Tensor] = {}
    for name, local_offset in grip_keypoints.items():
        local = torch.tensor(local_offset, device=root_pos.device, dtype=root_pos.dtype)
        local = local.view(1, 3).expand(root_pos.shape[0], -1)
        world_points[name] = root_pos + quat_rotate(root_rot, local, w_last=w_last)
    return world_points


def stack_marker_positions(points: List[Tensor]) -> Tensor:
    """Stack per-env positions into [num_envs, num_markers, 3]."""
    return torch.stack(points, dim=1)
