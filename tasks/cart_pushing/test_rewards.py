# SPDX-License-Identifier: Apache-2.0
"""Behavioral tests for cart-pushing rewards (needs protomotions.utils.rotations)."""

import torch

from tasks.cart_pushing.rewards import compute_trolley_heading_velocity_rew


def test_heading_velocity_reward_rewards_forward_motion():
    identity = torch.tensor([[0.0, 0.0, 0.0, 1.0]])  # w-last identity quaternion
    tar_dir = torch.tensor([[1.0, 0.0]])  # forward in trolley frame
    tar_speed = torch.tensor([1.0])
    dt = 0.1
    prev = torch.zeros(1, 3)
    fwd_pos = torch.tensor([[0.1, 0.0, 0.0]])  # +x at speed 1.0 (matches target)
    back_pos = torch.tensor([[-0.1, 0.0, 0.0]])  # moving away from target dir

    r_fwd = compute_trolley_heading_velocity_rew(fwd_pos, prev, identity, tar_dir, tar_speed, dt)
    r_back = compute_trolley_heading_velocity_rew(back_pos, prev, identity, tar_dir, tar_speed, dt)

    # Matching the target direction+speed yields near-maximal reward;
    # moving opposite the target direction is zeroed.
    assert r_fwd.item() > 0.9, r_fwd.item()
    assert r_back.item() == 0.0, r_back.item()
    assert r_fwd.item() > r_back.item()
