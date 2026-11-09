"""Guard the failure modes that can silently change a reproduction run."""
import ast
import os
from pathlib import Path

import pytest
from brace_repro.cli import parser, plan
from brace_repro.runtime import ROOT, child_environment, profile


def command(*tokens):
    return plan(parser().parse_args(list(tokens)), validate=False)


def test_student_training_requires_the_two_separate_teachers():
    cmd, env, _ = command('train','--run','test-fresh','--max-steps','65536','--dry-run')
    assert env['EXERT_TEACHER_CHECKPOINT'].endswith('teachers/exert/last.ckpt')
    assert env['COMP_TEACHER_CHECKPOINT'].endswith('teachers/comp/last.ckpt')
    assert '--use-wandb' not in cmd


def test_student_resume_uses_frozen_teacher_paths_without_pretrained_bundles(tmp_path, monkeypatch):
    import brace_repro.cli as cli
    run = tmp_path/'runs'/'student'
    run.mkdir(parents=True)
    (run/'last.ckpt').touch()
    monkeypatch.setattr(cli,'ROOT',tmp_path)
    def unexpected_checkpoint_check(path):
        raise AssertionError(f'Resume should load frozen checkpoint paths: {path}')
    monkeypatch.setattr(cli,'check_checkpoint',unexpected_checkpoint_check)
    monkeypatch.setattr(cli,'required_file',unexpected_checkpoint_check)
    args=parser().parse_args(['train','--run','student','--resume','--max-steps','64'])
    _,env,_=cli.plan(args)
    assert 'EXERT_TEACHER_CHECKPOINT' not in env
    assert 'COMP_TEACHER_CHECKPOINT' not in env
    args.teacher_exert='another-teacher.ckpt'
    with pytest.raises(ValueError,match='frozen configs'):
        cli.plan(args)


def test_force_exertion_loads_the_simulated_spring():
    cmd, _, _ = command('sim2sim','--force','3','0','0','--output','runs/test-exert','--dry-run')
    assert 'env.control_components.hand_force.constant_force_via_spring=True' in cmd
    assert 'env.control_components.task_mode.fixed_mode=exert' in cmd


def test_compensation_has_a_physical_disturbance_and_no_curriculum():
    cmd, _, _ = command('sim2sim','--mode','comp','--force','6','0','0','--output','runs/test-comp','--dry-run')
    assert 'env.control_components.hand_disturbance.constant_force_xyz=(6.0, 0.0, 0.0)' in cmd
    assert 'env.control_components.hand_disturbance.adaptive_scale=False' in cmd


@pytest.mark.parametrize('tokens',[
    ['sim2sim','--num-envs','2','--output','runs/test-invalid'],
    ['evaluate','--simulator','mujoco','--terrain','--output','runs/test-invalid'],
    ['sim2sim','--stage','comp','--mode','exert','--output','runs/test-invalid'],
    ['train','--run','../escape','--max-steps','65536'],
    ['export','--stage','exert','--output','runs/test-invalid'],
])
def test_invalid_reproduction_conditions_are_rejected(tokens):
    with pytest.raises(ValueError): command(*tokens)


def test_user_experiment_environment_does_not_bleed_into_profile(monkeypatch):
    monkeypatch.setenv('DUAL_HISTORY_LEN','2')
    monkeypatch.setenv('WRENCHCOMP_LATENT_DIM','999')
    env=child_environment('student')
    assert env['DUAL_HISTORY_LEN']=='25'
    assert 'WRENCHCOMP_LATENT_DIM' not in env
    assert all(Path(p).is_relative_to(ROOT) for p in env['PYTHONPATH'].split(os.pathsep))


def test_every_recipe_dependency_file_is_included():
    experiments=ROOT/'experiments'
    for path in experiments.rglob('*.py'):
        for node in ast.walk(ast.parse(path.read_text())):
            if isinstance(node,ast.ImportFrom) and node.module and node.module.startswith('experiments.'):
                parent=ROOT.joinpath(*node.module.split('.'))
                if parent.with_suffix('.py').is_file():
                    continue  # Importing named builders from a module.
                for alias in node.names:
                    target=parent/alias.name
                    assert target.with_suffix('.py').is_file() or target.is_dir(), (path,node.module,alias.name)


def test_release_sources_parse():
    for top in ('brace_repro','tasks','experiments','tools','vendor/ProtoMotions/protomotions','benchmarks'):
        for path in (ROOT/top).rglob('*.py'):
            ast.parse(path.read_text(),filename=str(path))


def test_inference_avoids_singleton_triton_compilation():
    _,env,_=command('infer','--output','runs/test-inference','--dry-run')
    assert env['TORCHDYNAMO_DISABLE']=='1'


def test_compensation_evaluation_uses_the_reference_clip():
    cmd,_,_=command('evaluate','--mode','comp','--force','6','0','0','--output','runs/test-comp-eval','--dry-run')
    assert cmd[cmd.index('--force-eval-ref')+1]=='clip'
    assert '--force-metrics' not in cmd
