# SPDX-License-Identifier: Apache-2.0
"""Tests for the external cart-pushing context namespace."""

import torch

from tasks.cart_pushing.context import CartPushing, CartPushingContext


def test_field_paths_match_namespace():
    assert CartPushing.tar_dir_trolley.path == "cart_pushing.tar_dir_trolley"
    assert CartPushing.trolley_pos.path == "cart_pushing.trolley_pos"
    assert CartPushing.tar_speed.path == "cart_pushing.tar_speed"


def test_view_roundtrips_tensors():
    t = torch.arange(3).float()
    ctx = CartPushingContext(
        tar_dir=t,
        tar_dir_trolley=t,
        tar_dir_theta=t,
        tar_speed=t,
        tar_face_dir=t,
        tar_face_dir_trolley=t,
        prev_trolley_pos=t,
        trolley_pos=t,
        trolley_rot=t,
        trolley_lin_vel=t,
        trolley_ang_vel=t,
    )
    assert torch.equal(ctx.trolley_pos, t)
    assert torch.equal(ctx.tar_dir_trolley, t)
