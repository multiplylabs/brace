"""Deployment regressions that can change commands sent to the G1."""
import ast
import importlib.util
import json
from pathlib import Path
import subprocess
import sys
import time

import pytest

ROOT = Path(__file__).resolve().parents[1]


def test_deployment_entrypoints_parse_and_help():
    for directory in ('brace_deploy', 'deployment/pico', 'vendor/RoboJuDo/robojudo'):
        for file in (ROOT/directory).rglob('*.py'):
            ast.parse(file.read_text(), filename=str(file))
    result = subprocess.run([sys.executable, '-m', 'brace_deploy', '--help'], cwd=ROOT, capture_output=True, text=True)
    assert result.returncode == 0
    assert '--check' in result.stdout and '--net-if' in result.stdout
    for script in ('deploy_g1.sh','record_pico.sh','teleop_pico.sh'):
        subprocess.run(['bash','-n', str(ROOT/'scripts'/script)],check=True)


def deployment_modules():
    for module in ('numpy','torch','mujoco','onnxruntime','zmq','box','pydantic','colorlog'):
        if importlib.util.find_spec(module) is None:
            pytest.skip('Install .[sim,export,deploy] for deployment integration tests')
    from brace_deploy.runtime import configure
    configure()
    from brace_deploy.motion_sources import VRStreamPlayer
    import numpy as np
    import zmq
    return VRStreamPlayer,np,zmq


class Inbox:
    def __init__(self, zmq, messages):
        self.zmq = zmq
        self.messages = list(messages)
    def recv_string(self, flags=0):
        if not self.messages:
            raise self.zmq.Again()
        return json.dumps(self.messages.pop(0))


def source_with_control(messages):
    cls,np,zmq = deployment_modules()
    source = object.__new__(cls)
    source._ctrl = Inbox(zmq,messages)
    source._active = True
    source._force_active = True
    source._left_hand_close = source._right_hand_close = True
    source._estop = False
    return source


def test_estop_is_not_lost_when_newer_button_messages_are_queued():
    all_buttons = dict.fromkeys(('right_key_one','right_key_two','left_key_one','left_key_two'), True)
    source = source_with_control([{'controller_buttons':all_buttons}, {'controller_buttons':{}}])
    source._drain_control()
    assert source.estop and not source.force_active
    assert not source.left_hand_close and not source.right_hand_close


def test_stale_headset_disables_force_even_when_bridge_heartbeat_continues():
    source = source_with_control([{'controller_buttons':{'right_key_two':True},'tracking_valid':False}])
    source._drain_control()
    assert source.estop and not source.force_active


def test_missing_control_watchdog_cannot_keep_b_force_latched():
    source = source_with_control([])
    source._drain_replies = lambda: None
    source._paused = False
    source._watchdog_s = 0.5
    source._last_control_time = time.monotonic()-1
    source._last_pose_time = time.monotonic()
    source.post_step()
    assert source.estop and not source.force_active


def test_invalid_vr_numeric_data_is_rejected():
    cls,np,_ = deployment_modules()
    source = object.__new__(cls)
    source._dataset_joint_names = source._onnx_joint_names = ['j']
    frame = {'root_quat':[1,0,0,0], 'dof_pos':[float('nan')], 'root_pos':[0,0,1]}
    assert source._parse_frame(frame) is None
    frame.update(dof_pos=[0],root_pos=[float('inf'),0,1])
    assert source._parse_frame(frame) is None


def test_zero_wrench_clears_cached_cartesian_brace_goals():
    deployment_modules()
    from brace_deploy.xpriv_goal_estimator import XPrivGoalEstimator
    import torch
    import numpy as np
    from types import SimpleNamespace
    estimator = object.__new__(XPrivGoalEstimator)
    estimator.cfg = SimpleNamespace(enable_torque=True)
    estimator._dtype=torch.float32
    estimator.device=torch.device('cpu')
    estimator._H=2
    estimator._n_dof=29
    estimator._e_lead=torch.ones(1,2,3)
    estimator._e_ang=torch.ones(1,2,3)
    estimator.last_x_priv_bodies=np.ones((33,3))
    estimator.last_x_priv_rot=np.ones((33,4))
    estimator.estimate(np.zeros((33,3)), np.tile([0,0,0,1],(33,1)), np.zeros((2,3)), np.zeros(2),0.02,np.zeros((2,3)))
    assert estimator.last_x_priv_bodies is None and estimator.last_x_priv_rot is None
    assert not estimator.last_force_cmd_eff.any() and not estimator.last_torque_cmd_eff.any()


def test_checkpoint_goal_configuration_is_required(tmp_path):
    deployment_modules()
    from brace_deploy.force_track_policy import ProtoMotionsForceTrackPolicy
    from types import SimpleNamespace
    policy=object.__new__(ProtoMotionsForceTrackPolicy)
    policy._meta={'control':{}}
    policy._num_dofs=29
    policy._resolve_asset_path=lambda path:path
    cfg=SimpleNamespace(mjcf_path='missing.xml',onnx_path=str(tmp_path/'compiled_models/policy.onnx'),resolved_config=None)
    with pytest.raises(RuntimeError,match='required BRACE goal estimator'):
        policy._build_xpriv(cfg)


def test_vr_preflight_runs_inference_with_default_assets_without_a_headset():
    deployment_modules()
    onnx = ROOT/'artifacts/student/compiled_models/unified_pipeline.onnx'
    if not onnx.is_file():
        pytest.skip('Install testing artifacts for checkpoint preflight')
    result = subprocess.run([sys.executable,'-m','brace_deploy','--check','--pose-source','vr',
                             '--onnx-path',str(onnx)],cwd=ROOT,capture_output=True,text=True,timeout=30)
    assert result.returncode == 0, result.stdout+result.stderr
    assert 'checked with one inference; no robot driver opened' in result.stdout


@pytest.mark.parametrize('depth', [8, 25])
def test_deployment_histories_match_native_training_buffer_timestamps(depth):
    _, np, _ = deployment_modules()
    import torch
    from brace_deploy.force_track_policy import ProtoMotionsForceTrackPolicy
    from protomotions.envs.obs.state_history_buffer import StateHistoryBuffer
    native = StateHistoryBuffer(num_envs=1, num_history_steps=depth, num_bodies=1,
        num_dofs=2, action_dim=2, num_contact_bodies=1, anchor_body_index=0, device='cpu')
    policy = object.__new__(ProtoMotionsForceTrackPolicy)
    policy._action_hist = np.zeros((depth, 2), np.float32)
    policy._last_processed_action = np.zeros(2, np.float32)
    # The initial pose is held until historical samples arrive; native reset actions are zero.
    state = {'dof_pos': np.array([.2, -.3], np.float32)}
    policy._proprio_hist = {'dof_pos': np.tile(state['dof_pos'], (depth, 1))}
    native.dof_pos[:] = torch.tensor(state['dof_pos'])
    for step in range(depth + 3):
        np.testing.assert_array_equal(policy._action_hist, native.historical_processed_actions[0].numpy())
        np.testing.assert_array_equal(policy._proprio_hist['dof_pos'], native.historical_dof_pos[0].numpy())
        command = np.array([step + .5, -step - .25], np.float32)
        policy._advance_histories(state, command)
        state = {'dof_pos': np.array([step + 1., step + 2.], np.float32)}
        native.rotate_and_update(rigid_body_pos=torch.zeros(1,1,3),
            rigid_body_rot=torch.tensor([[[0.,0.,0.,1.]]]), rigid_body_vel=torch.zeros(1,1,3),
            rigid_body_ang_vel=torch.zeros(1,1,3), dof_pos=torch.tensor(state['dof_pos'])[None],
            dof_vel=torch.zeros(1,2), ground_heights=torch.zeros(1), body_contacts=torch.zeros(1,1,dtype=torch.bool),
            actions=torch.tensor(command)[None], processed_actions=torch.tensor(command)[None])
