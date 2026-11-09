# SPDX-License-Identifier: Apache-2.0
"""Terrain target geometry and wrench-reference routing; CPU only, no simulator."""

from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
from protomotions.utils.rotations import quat_rotate

from tasks.force_track.control import HandForceControl, HandForceControlConfig
from tasks.terrain_force.control import TerrainForceControl
from tasks.terrain_mimic.control import _TerrainConformer


@pytest.mark.parametrize("constant", [False, True], ids=["teacher", "constant_spring"])
def test_wrench_step_uses_one_conformed_reference_for_every_stage(constant):
    control = HandForceControl.__new__(HandForceControl)
    control.config = HandForceControlConfig(
        constant_force=constant,
        constant_force_via_spring=constant,
        per_episode_force=True,
        enable_torque=True,
        force_onset_ramp=False,
    )
    quat = torch.tensor([[[0.0, 0.0, 0.0, 1.0]]]).expand(1, 3, 4).clone()
    raw = SimpleNamespace(rigid_body_pos=torch.zeros(1, 3, 3), rigid_body_rot=quat)
    conformed = SimpleNamespace(rigid_body_pos=torch.full((1, 3, 3), 100.0), rigid_body_rot=quat)
    control.env = SimpleNamespace(
        simulator=SimpleNamespace(get_robot_state=lambda: conformed),
        motion_lib=SimpleNamespace(get_motion_state=Mock(return_value=raw)),
        motion_manager=SimpleNamespace(motion_ids=torch.tensor([0]), motion_times=torch.tensor([0.0])),
    )
    control._global_step = 0
    control.external_gate = None
    control._hand_ids = torch.tensor([1, 2])
    control._anchor_idx = 0
    control._H = 2
    control._F_mag = torch.full((1, 2), 3.0)
    control._F_dir_local = torch.tensor([[[1.0, 0.0, 0.0]]]).expand(1, 2, 3).clone()
    control._T_mag = torch.ones(1, 2)
    control._T_dir_local = torch.tensor([[[0.0, 1.0, 0.0]]]).expand(1, 2, 3).clone()
    control._F_cmd_local = control._F_mag[..., None] * control._F_dir_local
    control._F_cmd_eff = control._F_cmd_local.clone()
    control._T_cmd_local = control._T_mag[..., None] * control._T_dir_local
    control._T_cmd_eff = control._T_cmd_local.clone()
    control._K_v_env = torch.full((1, 2), 100.0)
    control._contact = torch.ones(1, 2)
    control._reference_state = Mock(return_value=conformed)
    control._apply_endpoint_kv = Mock()
    control._apply_balance_cap = Mock()
    control._lead_along_axis = Mock(return_value=torch.zeros(1, 2))
    control._brace_credit_along = Mock(return_value=torch.zeros(1, 2))
    control._contact_force_along = Mock(return_value=(torch.zeros(1, 2), torch.zeros(1, 2)))
    control._measure_torque = Mock(return_value=torch.ones(1, 2, 3))
    control._apply_force = Mock()
    control._update_x_priv = Mock()
    control._push_force_history = Mock()

    control.step()

    control._reference_state.assert_called_once_with()
    control.env.motion_lib.get_motion_state.assert_not_called()
    assert control._apply_endpoint_kv.call_args.args[0] is conformed
    control._apply_balance_cap.assert_called_once_with(conformed)
    assert control._lead_along_axis.call_args.args[-1] is conformed
    assert control._brace_credit_along.call_args.args[-1] is conformed
    assert control._measure_torque.call_args.args[-1] is conformed
    control._update_x_priv.assert_called_once_with(conformed)
    torch.testing.assert_close(control._apply_force.call_args.args[1], -torch.ones(1, 2, 3))


def test_planted_feet_at_different_elevations_have_equal_terrain_clearance():
    control = TerrainForceControl.__new__(TerrainForceControl)
    feet = torch.tensor([[[0.0, 0.0, 0.03], [0.4, 0.0, 0.13]]])
    control._foot_ground = torch.tensor([[0.0, 0.1]])
    torch.testing.assert_close(control._foot_clearance(feet), torch.full((1, 2), 0.03))
    # The base implementation retains its flat-ground behavior.
    torch.testing.assert_close(HandForceControl._foot_clearance(control, feet), torch.tensor([[0.0, 0.1]]))
    control._foot_ground = None
    torch.testing.assert_close(control._foot_clearance(feet), torch.tensor([[0.0, 0.1]]))


@pytest.mark.parametrize("stage", ["balance_cap", "wrench_ik"])
def test_both_cop_calculations_consult_the_terrain_clearance(stage):
    control = HandForceControl.__new__(HandForceControl)
    control.config = HandForceControlConfig(balance_feasibility_cap=True, com_cop_contact_weighted=True)
    control._wb_ik = SimpleNamespace(masses=torch.ones(3), total_mass=3.0)
    control._F_cmd_eff = torch.ones(1, 2, 3)
    control._balance_dirs = None
    control._anchor_idx = 0
    control._foot_ids = torch.tensor([1, 2])
    control._H = 2
    ref = SimpleNamespace(
        rigid_body_pos=torch.tensor([[[0.0, 0.0, 1.0], [0.0, 0.0, 0.03], [0.4, 0.0, 0.13]]]),
        rigid_body_rot=torch.tensor([[[0.0, 0.0, 0.0, 1.0]]]).expand(1, 3, 4).clone(),
    )

    class ClearanceReached(Exception):
        pass

    control._foot_clearance = Mock(side_effect=ClearanceReached)
    with pytest.raises(ClearanceReached):
        if stage == "balance_cap":
            control._apply_balance_cap(ref)
        else:
            control._solve_whole_body(ref, None, None)
    torch.testing.assert_close(control._foot_clearance.call_args.args[0], ref.rigid_body_pos[:, 1:])


@pytest.mark.parametrize("gradient", [(0.0, 0.0), (0.2, -0.1)])
def test_conformer_preserves_foot_clearance_and_uses_root_slope(gradient):
    conformer = _TerrainConformer.__new__(_TerrainConformer)
    conformer.device = torch.device("cpu")
    conformer.anchor_slope_conform = 0.0
    conformer.slope_probe_dist = 0.3
    conformer.ik_num_iters = 12
    conformer.max_priv_delta = 0.75
    conformer.foot_ids = torch.tensor([1, 2])
    conformer._seed_theta = torch.full((1, 2), float("nan"))
    origin = torch.tensor([[10.0, 20.0, 0.0]])
    gx, gy = gradient

    def height(loc):
        return gx * (loc[..., 0] - 10.0) + gy * (loc[..., 1] - 20.0) + 0.4

    conformer.env = SimpleNamespace(
        respawn_root_offset=origin,
        terrain=SimpleNamespace(get_ground_heights=height),
    )
    raw = SimpleNamespace(
        rigid_body_pos=torch.tensor([[[0.0, 0.0, 0.8], [-0.2, 0.1, 0.03], [0.2, -0.1, 0.2]]]),
        rigid_body_rot=torch.tensor([[[0.0, 0.0, 0.0, 1.0]]]).expand(1, 3, 4).clone(),
    )
    observed = {}

    def solve(rot, root_pos, foot_pos, foot_rot, root_rot, **kwargs):
        observed.update(root_pos=root_pos, foot_pos=foot_pos, foot_rot=foot_rot, root_rot=root_rot)
        positions = torch.cat([root_pos[:, None], foot_pos], dim=1)
        rotations = torch.cat([root_rot[:, None], foot_rot], dim=1)[..., [1, 2, 3, 0]]
        return positions, rotations, torch.zeros(1, 2)

    conformer._ik = SimpleNamespace(solve=solve)
    positions, _, _, normal = conformer.solve(raw)
    expected_xy = raw.rigid_body_pos[..., :2] + origin[:, None, :2]
    torch.testing.assert_close(positions[..., :2], expected_xy)
    torch.testing.assert_close(
        observed["foot_pos"][..., 2] - height(observed["foot_pos"]), raw.rigid_body_pos[:, 1:, 2]
    )
    torch.testing.assert_close(observed["root_pos"][:, 2], torch.tensor([1.2]))
    expected_normal = torch.tensor([[-gx, -gy, 1.0]])
    expected_normal /= expected_normal.norm(dim=-1, keepdim=True)
    torch.testing.assert_close(normal, expected_normal)
    up = torch.tensor([[0.0, 0.0, 1.0]]).expand(2, 3)
    rotated_up = quat_rotate(observed["foot_rot"].reshape(2, 4), up, w_last=False)
    torch.testing.assert_close(rotated_up, expected_normal.expand(2, 3))
    torch.testing.assert_close(observed["root_rot"], torch.tensor([[1.0, 0.0, 0.0, 0.0]]))
