from copy import deepcopy
from types import SimpleNamespace

import pytest
from brace_repro.contracts import RICH_OBSERVATION_KEYS, teacher_observation_contract
from brace_repro.runtime import profile


def configs(stage):
    expected = profile()['stages'][stage]['observation_contract']
    actor = SimpleNamespace(in_keys=list(expected['actor_keys']),extrinsics_keys=list(expected['extrinsics_keys']))
    components = {key:SimpleNamespace(static_params={}) for key in actor.in_keys}
    env = SimpleNamespace(num_state_history_steps=8,observation_components=components,control_components={'mimic':SimpleNamespace(future_steps=list(expected['future_steps']))})
    return actor,env


@pytest.mark.parametrize('stage',['exert','comp'])
def test_release_teacher_uses_rich_observations(stage):
    actor,env=configs(stage)
    actual=teacher_observation_contract(stage,actor,env)
    assert actual['profile']=='rich_obs'
    assert set(RICH_OBSERVATION_KEYS).issubset(actual['actor_keys'])


def test_exert_teacher_cannot_drop_proprio_history():
    actor,env=configs('exert')
    actor.in_keys.remove('noisy_historical_reduced_coords_obs')
    with pytest.raises(ValueError,match='must use the rich_obs'):
        teacher_observation_contract('exert',actor,env)


def test_teacher_history_cannot_shrink_to_one_frame():
    actor,env=configs('exert'); env.num_state_history_steps=1
    with pytest.raises(ValueError,match='requires 8 history frames'):
        teacher_observation_contract('exert',actor,env)


def test_student_deep_history_must_slice_teacher_inputs_to_eight():
    actor,env=configs('exert'); env.num_state_history_steps=25
    for key in ('historical_previous_processed_actions','noisy_historical_reduced_coords_obs'):
        env.observation_components[key].static_params['history_steps']=8
    assert teacher_observation_contract('exert',actor,env)['profile']=='rich_obs'


def test_teacher_future_targets_cannot_drop_dense_horizons():
    actor,env=configs('exert'); env.control_components['mimic'].future_steps=[1]
    with pytest.raises(ValueError,match='future target horizons differ'):
        teacher_observation_contract('exert',actor,env)


def test_teacher_key_order_is_part_of_the_checkpoint_contract():
    actor,env=configs('exert'); actor.in_keys.reverse()
    with pytest.raises(ValueError,match='input order differs'):
        teacher_observation_contract('exert',actor,env)
