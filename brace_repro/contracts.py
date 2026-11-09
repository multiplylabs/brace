"""Release contracts shared by teacher training, distillation, and checkpoint checks."""
from __future__ import annotations

from .runtime import profile

RICH_OBSERVATION_KEYS = (
    'noisy_reduced_coords_obs',
    'noisy_mimic_reduced_coords_target_poses',
    'historical_previous_processed_actions',
    'noisy_historical_reduced_coords_obs',
)


def full_wrench_contract(stage, env_config, agent_config, *, inference=False):
    """Check that rich observations are backed by force AND moment supervision."""
    controls = env_config.control_components
    observations = env_config.observation_components
    branches = ('exert', 'comp') if stage == 'student' else (stage,)
    report = {}
    for branch in branches:
        name = 'hand_force' if branch == 'exert' else 'hand_disturbance'
        component = controls.get(name)
        if component is None or not component.enable_torque:
            raise ValueError(f'{stage}: {name} must enable the full wrench torque channel')
        if list(component.hand_body_names) != ['left_rubber_hand', 'right_rubber_hand']:
            raise ValueError(f'{stage}: full wrench requires both released hand bodies in order')
        ceiling = component.max_torque if branch == 'exert' else component.abs_max_torque
        if ceiling <= 0:
            raise ValueError(f'{stage}: {name} requires a positive torque envelope')
        required = {'hand_torque_cmd', 'hand_torque_meas'} if branch == 'exert' else {'hand_torque_ext'}
        if stage != 'student':
            if not required.issubset(agent_config.model.critic.in_keys):
                raise ValueError(f'{stage}: critic is missing moment observations')
        if branch == 'comp' and not (stage == 'student' and inference):
            obs = observations.get('hand_torque_ext')
            if obs is None or obs.dynamic_vars != {'force': 'hand_disturbance.torque_ext_hist'}:
                raise ValueError(f'{stage}: compensation moment history binding is missing')
        if branch == 'exert' and 'hand_torque' not in env_config.reward_components:
            raise ValueError(f'{stage}: exertion moment reward is missing')
        report[branch] = {'enable_torque': True, 'hands': list(component.hand_body_names),
                          'torque_ceiling_nm': ceiling}
    if stage == 'student':
        expected = {
            'hand_force_cmd_obs': ('force_cmd_eff', 'task_mode.force_cmd_eff'),
            'hand_torque_cmd_obs': ('force_cmd_eff', 'task_mode.torque_cmd_eff'),
            'wrench_priv_obs': ('wrench_priv', 'task_mode.wrench_priv'),
            'torque_priv_obs': ('wrench_priv', 'task_mode.torque_priv'),
        }
        for key, (argument, binding) in expected.items():
            if inference and key in ('wrench_priv_obs', 'torque_priv_obs'):
                continue  # Training-only labels are deliberately removed for deployment.
            obs = observations.get(key)
            if obs is None or obs.dynamic_vars != {argument: binding}:
                raise ValueError(f'student: full wrench binding is missing: {key}')
        if not {'hand_force_cmd_obs', 'hand_torque_cmd_obs', 'task_mode'}.issubset(agent_config.model.goal_keys):
            raise ValueError('student: goals must include mode and both wrench command channels')
        auxiliary_keys = ['hand_pos_local_obs', 'root_lin_vel_obs', 'wrench_priv_obs',
                          'torque_priv_obs', 'priv_root_height', 'priv_slope_normal']
        if (list(agent_config.aux_target_keys) != auxiliary_keys
                or list(agent_config.aux_target_dims) != [6, 3, 6, 6, 1, 3]
                or agent_config.model.aux_force_dim != 25):
            raise ValueError('student: full wrench auxiliary targets must retain all 25 channels')
        report['student_auxiliary_dim'] = 25
    return report


def teacher_observation_contract(stage, actor_mu, env_config, state=None, prefix='_actor.mu.'):
    expected = profile()['stages'][stage]['observation_contract']
    actual_keys = list(actor_mu.in_keys)
    if expected['profile'] != 'rich_obs' or not set(RICH_OBSERVATION_KEYS).issubset(actual_keys):
        raise ValueError(f'{stage}: teacher must use the rich_obs proprioception, future-target, and history inputs')
    if actual_keys != expected['actor_keys']:
        raise ValueError(f'{stage}: rich_obs actor input order differs from the released contract')
    if list(actor_mu.extrinsics_keys) != expected['extrinsics_keys']:
        raise ValueError(f'{stage}: privileged encoder input order differs from the released contract')
    components = env_config.observation_components
    for key in actual_keys:
        if key not in components:
            raise ValueError(f'{stage}: rich_obs input is missing from the environment: {key}')
    history_steps = {}
    for key in ('historical_previous_processed_actions', 'noisy_historical_reduced_coords_obs'):
        depth = components[key].static_params.get('history_steps')
        depth = env_config.num_state_history_steps if depth is None else depth
        if depth != expected['history_steps']:
            raise ValueError(f'{stage}: {key} requires {expected["history_steps"]} history frames; got {depth}')
        history_steps[key] = depth
    horizons = list(env_config.control_components['mimic'].future_steps)
    if horizons != expected['future_steps']:
        raise ValueError(f'{stage}: rich_obs future target horizons differ from the released contract')
    if state is not None:
        mean = state[prefix + 'norm.running_obs_norm.mean']
        if list(mean.shape) != [expected['normalized_trunk_dim']]:
            raise ValueError(f'{stage}: normalized rich_obs trunk width mismatch: {list(mean.shape)}')
    return {
        'profile': 'rich_obs',
        'actor_keys': actual_keys,
        'extrinsics_keys': list(actor_mu.extrinsics_keys),
        'history_steps': history_steps,
        'future_steps': horizons,
        'normalized_trunk_dim': expected['normalized_trunk_dim'],
    }
