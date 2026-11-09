"""Finite G1 deployment integration checks; opens MuJoCo and loopback ZMQ only."""
import argparse
import json
from pathlib import Path
import socket
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from brace_deploy.runtime import configure
configure()
import numpy as np
from brace_deploy.assets import standalone_model
from brace_deploy.force_track_policy import ProtoMotionsForceTrackPolicy, ProtoMotionsForceTrackPolicyCfg
from robojudo.config.g1.env.g1_mujuco_env_cfg import G1MujocoEnvCfg
from robojudo.environment.mujoco_env import MujocoEnv


class ObservedSession:
    """Inspect the actual ONNX feeds while executing the real inference session."""
    def __init__(self, session):
        self.session = session
        self.feeds = {}

    def run(self, outputs, feeds):
        self.feeds = feeds
        return self.session.run(outputs, feeds)


def free_ports():
    for _ in range(100):
        held = []
        try:
            first = socket.socket()
            first.bind(('127.0.0.1', 0))
            held.append(first)
            base = first.getsockname()[1]
            for port in (base + 1, base + 2):
                other = socket.socket()
                held.append(other)
                other.bind(('127.0.0.1', port))
            return base
        except OSError:
            continue
        finally:
            for other in held:
                other.close()
    raise RuntimeError('Cannot allocate loopback ports')


def run_case(onnx, motion, mode, force, steps, vr=False, torque=(0.0, 0.0, 0.0)):
    model = str(standalone_model())
    cfg = G1MujocoEnvCfg(headless=True, born_place_align=False, random_heading=False)
    cfg.xml = model
    cfg.forward_kinematic.xml_path = model
    env = MujocoEnv(cfg)
    policy_cfg = ProtoMotionsForceTrackPolicyCfg(onnx_path=str(onnx), motion_file=str(motion),
            task_mode=mode, hand_force_xyz=force, hand_torque_xyz=torque, mjcf_path=model)
    bridge = None
    if vr:
        base = free_ports()
        policy_cfg.pose_source = 'vr'
        policy_cfg.vr_req_addr = f'tcp://127.0.0.1:{base}'
        policy_cfg.vr_rep_addr = f'tcp://127.0.0.1:{base+1}'
        policy_cfg.vr_ctrl_addr = f'tcp://127.0.0.1:{base+2}'
        bridge = subprocess.Popen([sys.executable, '-m', 'brace_deploy.replay', '--motion', str(motion),
                    '--base-port', str(base), '--force'], cwd=ROOT, stdout=subprocess.DEVNULL)
    policy = None
    timings = []
    streamed = False
    force_seen = False
    brace_seen = False
    command_torque_max = 0.0
    try:
        policy = ProtoMotionsForceTrackPolicy(policy_cfg)
        session = ObservedSession(policy._session)
        policy._session = session
        env.update_dof_cfg(policy.cfg_action_dof)
        for _ in range(steps):
            start = time.monotonic()
            observation, _ = policy.get_observation(env.get_data(), {})
            for name, value in session.feeds.items():
                semantic = policy._onnx_name_to_key.get(name, '')
                if semantic in (policy._task_force_key, policy._task_torque_key):
                    if mode == 'comp':
                        assert not np.any(value), 'Compensation received an exertion command'
                    if semantic == policy._task_torque_key:
                        command_torque_max = max(command_torque_max, float(np.linalg.norm(value)))
            action = policy.get_action(observation)
            assert action.shape == (29,) and np.isfinite(action).all()
            env.step(action)
            policy.post_step_callback([])
            assert np.isfinite(env.data.qpos).all()
            streamed |= bool(getattr(policy._src, 'is_streaming', False))
            force_seen |= policy._force_gate() > 0
            brace_seen |= policy._xpriv.last_x_priv_bodies is not None
            timings.append(time.monotonic() - start)
            if vr:
                time.sleep(max(0, 0.02 - timings[-1]))
        if vr:
            assert streamed and force_seen and brace_seen, 'VR did not exercise live force and BRACE goals'
        if mode == 'exert' and any(torque):
            assert brace_seen and command_torque_max > 0, 'Moment command did not reach brace and student'
        return {'mode': mode, 'force_xyz': list(force), 'torque_xyz': list(torque), 'reference': 'loopback_vr' if vr else 'clip', 'steps': steps,
                'finite_targets_and_state': True, 'streamed': streamed, 'force_gate_seen': force_seen,
                'brace_goal_seen': brace_seen, 'mean_step_ms': 1000*float(np.mean(timings)),
                'student_torque_command_max_norm': command_torque_max,
                'root_height_end_m': float(env.data.qpos[2])}
    finally:
        env.shutdown()
        if policy is not None:
            policy._src.close()
        if bridge is not None:
            bridge.terminate()
            bridge.wait(timeout=10)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--onnx', type=Path, default=ROOT/'artifacts/student/compiled_models/unified_pipeline.onnx')
    parser.add_argument('--motion', type=Path, default=ROOT/'data/motions/smoke.pt')
    parser.add_argument('--output', type=Path, default=ROOT/'runs/deployment-validation.json')
    args = parser.parse_args()
    results = [run_case(args.onnx.resolve(), args.motion.resolve(), mode, force, 100, torque=torque)
               for mode, force, torque in [('exert',(0.,0.,0.),(0.,0.,0.)),
                    ('exert',(3.,0.,0.),(.1,.2,-.1)), ('exert',(0.,0.,0.),(.1,.2,-.1)),
                    ('comp',(0.,0.,0.),(0.,0.,0.)), ('comp',(3.,0.,0.),(.1,.2,-.1))]]
    results.append(run_case(args.onnx.resolve(), args.motion.resolve(), 'exert', (3.,0.,0.), 150, vr=True, torque=(.1,.2,-.1)))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps({'hardware_opened': False, 'cases': results}, indent=2)+'\n')
    print(args.output.read_text())


if __name__ == '__main__':
    main()
