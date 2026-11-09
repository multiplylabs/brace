# SPDX-License-Identifier: Apache-2.0
"""Masked historical max-coords observations, computed out-of-tree.

Wraps the upstream historical-obs functions using their generic ``body_transform``
hook to zero arm bodies (partial-body AMP) without editing protomotions. The
state path could pre-mask its inputs, but the motion-lib path builds its inputs
internally, so both go through the same generic hook for uniformity.
"""

from typing import List

import torch
from protomotions.envs.obs.humanoid_historical import (
    compute_historical_max_coords_from_motion_lib as _from_motion_lib,
)
from protomotions.envs.obs.humanoid_historical import (
    compute_historical_max_coords_from_state as _from_state,
)
from torch import Tensor

from tasks.common.body_masking import apply_body_include_mask


def _make_body_transform(body_include_mask: List[bool]):
    mask = torch.tensor(body_include_mask)

    def _transform(pos: Tensor, rot: Tensor, vel: Tensor, ang_vel: Tensor):
        return apply_body_include_mask(pos, rot, vel, ang_vel, mask)

    return _transform


def compute_masked_historical_max_coords_from_state(*, body_include_mask: List[bool], **kwargs) -> Tensor:
    """Masked variant of compute_historical_max_coords_from_state."""
    return _from_state(body_transform=_make_body_transform(body_include_mask), **kwargs)


def compute_masked_historical_max_coords_from_motion_lib(*, body_include_mask: List[bool], **kwargs) -> Tensor:
    """Masked variant of compute_historical_max_coords_from_motion_lib."""
    return _from_motion_lib(body_transform=_make_body_transform(body_include_mask), **kwargs)
