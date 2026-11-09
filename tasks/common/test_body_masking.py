# SPDX-License-Identifier: Apache-2.0
"""Unit tests for body masking helpers (pure torch, no Isaac Sim)."""

import torch

from tasks.common.body_masking import (
    apply_body_include_mask,
    build_lower_body_include_mask,
)


def test_apply_mask_zeros_excluded_bodies():
    pos = torch.ones(2, 3, 3)
    rot = torch.ones(2, 3, 4)
    vel = torch.ones(2, 3, 3)
    ang_vel = torch.ones(2, 3, 3)
    mask = torch.tensor([True, False, True])

    p, r, v, a = apply_body_include_mask(pos, rot, vel, ang_vel, mask)

    # Excluded body (index 1) is zeroed across all four tensors.
    assert p[:, 1].abs().sum().item() == 0.0
    assert r[:, 1].abs().sum().item() == 0.0
    assert v[:, 1].abs().sum().item() == 0.0
    assert a[:, 1].abs().sum().item() == 0.0
    # Included bodies retain their values.
    assert p[:, 0].abs().sum().item() > 0.0
    assert p[:, 2].abs().sum().item() > 0.0


def test_build_lower_body_mask_excludes_arms_keeps_root():
    names = [
        "pelvis",
        "left_shoulder_link",
        "left_knee_link",
        "right_wrist_link",
        "left_rubber_hand",
    ]
    mask = build_lower_body_include_mask(names)
    assert mask == [True, False, True, False, False]


def test_build_lower_body_mask_excludes_dex3_fingers():
    # The Dex3 finger links are named ``*_hand_{thumb,middle,index}_*_link`` and
    # must be excluded from the AMP discriminator obs, just like the arms. Their
    # motion-lib reference is a frozen wrist-state placeholder, so leaking them in
    # lets the discriminator separate policy from expert on the fingers alone.
    names = [
        "pelvis",
        "left_knee_link",
        "left_wrist_yaw_link",
        "left_hand_thumb_0_link",
        "left_hand_middle_1_link",
        "right_hand_index_0_link",
    ]
    mask = build_lower_body_include_mask(names)
    assert mask == [True, True, False, False, False, False]
