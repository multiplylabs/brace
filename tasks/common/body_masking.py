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
"""Body masking helpers for partial-body AMP observations."""

from typing import List, Sequence

from torch import Tensor


def build_lower_body_include_mask(
    body_names: Sequence[str],
    excluded_name_substrings: Sequence[str] = (
        "shoulder",
        "elbow",
        "wrist",
        # Covers both the 29-dof rubber hand (``*_rubber_hand``) and the Dex3
        # finger links (``*_hand_thumb/middle/index_*_link``). The bare "hand"
        # token is what actually excludes the Dex3 fingers; without it the 14
        # finger bodies leak into the AMP discriminator obs (their motion-lib
        # reference is a frozen wrist-state placeholder, so the disc separates
        # policy from expert on the fingers alone and the style reward dies).
        "hand",
    ),
) -> List[bool]:
    """Return per-body mask: True = include in AMP, False = zero out (arms + hands)."""
    mask = []
    for name in body_names:
        is_arm = any(token in name for token in excluded_name_substrings)
        mask.append(not is_arm)
    mask[0] = True  # always keep root
    return mask


def apply_body_include_mask(
    body_pos: Tensor,
    body_rot: Tensor,
    body_vel: Tensor,
    body_ang_vel: Tensor,
    body_include_mask: Tensor,
) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    """Zero excluded bodies before max-coords observation construction."""
    mask = body_include_mask.to(body_pos.device).view(1, -1, 1).float()
    return (
        body_pos * mask,
        body_rot * mask,
        body_vel * mask,
        body_ang_vel * mask,
    )
