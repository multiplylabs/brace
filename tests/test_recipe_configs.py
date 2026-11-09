"""Recipe composition must preserve values and remain independent of build order."""
import subprocess
import sys

import pytest

from brace_repro.runtime import ROOT, child_environment


def test_recipe_configs_are_stable_across_build_order_and_mutation():
    pytest.importorskip("torch", reason="Recipe checks require the simulation dependencies")
    pytest.importorskip("mujoco", reason="Recipe checks require the simulation dependencies")
    code = """
from brace_repro.verify import build_recipe, check_recipe_fingerprints, recipe_fingerprints
from brace_repro.contracts import full_wrench_contract

for stage in ('exert', 'comp', 'student', 'student', 'comp', 'exert'):
    for inference in (False, True):
        cfg = build_recipe(stage, inference=inference)
        check_recipe_fingerprints(stage, cfg, 'inference' if inference else 'training')

first = build_recipe('exert')
original = recipe_fingerprints(first)
first['env'].reward_components['hand_force'].static_params['weight'] += 1
assert recipe_fingerprints(first)['env'] != original['env']
first['agent'].model.actor.mu_model.in_keys.append('unrelated_input')
first['agent'].model.actor.mu_model.extrinsics_keys.append('unrelated_extrinsic')
check_recipe_fingerprints('exert', build_recipe('exert'))

student = build_recipe('student')
full_wrench_contract('student', student['env'], student['agent'])
for mutation in ('torque_disabled', 'wrong_torque_binding', 'lost_torque_auxiliary'):
    cfg = build_recipe('student')
    if mutation == 'torque_disabled':
        cfg['env'].control_components['hand_force'].enable_torque = False
    elif mutation == 'wrong_torque_binding':
        cfg['env'].observation_components['hand_torque_cmd_obs'].dynamic_vars['force_cmd_eff'] = 'task_mode.force_cmd_eff'
    else:
        cfg['agent'].aux_target_keys.remove('torque_priv_obs')
    try:
        full_wrench_contract('student', cfg['env'], cfg['agent'])
    except ValueError:
        pass
    else:
        raise AssertionError(f'Invalid full wrench contract accepted: {mutation}')
"""
    env = child_environment("student")
    # Keep teacher paths identical to the official recipe contract.
    from brace_repro.runtime import checkpoint_dir
    env["EXERT_TEACHER_CHECKPOINT"] = str(checkpoint_dir("exert") / "last.ckpt")
    env["COMP_TEACHER_CHECKPOINT"] = str(checkpoint_dir("comp") / "last.ckpt")
    env["TORCHDYNAMO_DISABLE"] = "1"
    result = subprocess.run([sys.executable, "-c", code], cwd=ROOT, env=env, capture_output=True, text=True)
    assert result.returncode == 0, result.stdout[-4000:] + result.stderr[-4000:]
