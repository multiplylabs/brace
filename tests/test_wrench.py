"""Wrench commands must survive mode changes and preserve training frames."""
from types import SimpleNamespace

import pytest


def training_modules():
    torch = pytest.importorskip('torch')
    pytest.importorskip('mujoco')
    from brace_deploy.runtime import configure
    configure()
    return torch


def test_constant_wrench_recovers_after_mode_gate_and_does_not_compound_fades():
    torch = training_modules()
    from tasks.force_track.control import HandForceControl
    control = object.__new__(HandForceControl)
    control.config = SimpleNamespace(constant_force=True, constant_force_via_spring=False,
        constant_force_apply_wrench=False, enable_torque=True,
        constant_force_xyz=(3., -2., 1.), constant_torque_xyz=(.1, .2, -.3))
    control._global_step = 0
    for name in ('_F_cmd_local', '_F_cmd_eff', '_T_cmd_local', '_T_cmd_eff',
                 '_F_meas_local', '_n_hat_w'):
        setattr(control, name, torch.zeros(2, 2, 3))
    control._force_err = torch.zeros(2, 2)
    control._push_force_history = lambda: None
    control.external_gate = torch.ones(2, 1)
    # Per-environment gates exercise opposite modes and repeated half-amplitude fades.
    for values in ((1., 0.), (.5, .5), (.5, .5), (0., 1.), (1., 0.)):
        control.external_gate[:, 0] = torch.tensor(values)
        control.step()
        gate = control.external_gate.view(2, 1, 1)
        for name, dial in (('_F_cmd_local', control.config.constant_force_xyz),
                           ('_F_cmd_eff', control.config.constant_force_xyz),
                           ('_T_cmd_local', control.config.constant_torque_xyz),
                           ('_T_cmd_eff', control.config.constant_torque_xyz)):
            expected = (torch.tensor(dial).view(1, 1, 3) * gate).expand(2, 2, 3)
            torch.testing.assert_close(getattr(control, name), expected)


@pytest.mark.parametrize('angles', [(0., 0., 0.), (.4, -.6, 1.2), (-.5, .3, -2.)])
def test_deployment_torque_uses_training_actual_torso_to_heading_frame(angles):
    torch = training_modules()
    import numpy as np
    from scipy.spatial.transform import Rotation
    from tasks.force_dual.control import TaskModeControl
    from protomotions.utils.rotations import calc_heading_quat_inv
    from brace_deploy.wrench import student_wrench_commands
    anchor = torch.tensor(Rotation.from_euler('xyz', angles).as_quat(), dtype=torch.float32)[None]
    torque = torch.tensor([[[.1, .2, -.3], [-.4, .5, .6]]])
    frames = anchor, calc_heading_quat_inv(anchor, w_last=True)
    expected = TaskModeControl._torso_to_heading(object.__new__(TaskModeControl), torque, frames)[0].numpy()
    force = np.array([[3., 1., 0.], [-2., 0., 1.]], dtype=np.float32)
    actual_force, actual_torque = student_wrench_commands(force, torque[0].numpy(), anchor[0].numpy(), True)
    np.testing.assert_allclose(actual_force, force)
    np.testing.assert_allclose(actual_torque, expected, atol=1e-6)
    np.testing.assert_allclose(np.linalg.norm(actual_torque, axis=-1), np.linalg.norm(torque[0], axis=-1), atol=1e-6)


def test_compensation_has_no_exertion_commands_even_with_nonzero_operator_dials():
    np = pytest.importorskip('numpy')
    from brace_deploy.wrench import student_wrench_commands
    force, torque = student_wrench_commands(np.ones((2, 3)), np.ones((2, 3)), [0, 0, 0, 1], False)
    assert not force.any() and not torque.any()
