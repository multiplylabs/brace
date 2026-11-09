"""Distill both rich_obs teachers directly into the BRACE dual-mode flow student."""
from brace_repro.contracts import teacher_observation_contract, full_wrench_contract

from experiments.force_dual import flow_dual_wrench_terrain_rma_richobs_stockgains_unifp as recipe

terrain_config = recipe.terrain_config
scene_lib_config = recipe.scene_lib_config
motion_lib_config = recipe.motion_lib_config
configure_robot_and_simulator = recipe.configure_robot_and_simulator
env_config = recipe.env_config
apply_inference_overrides = recipe.apply_inference_overrides
additional_experiment_arguments = getattr(recipe, 'additional_experiment_arguments', None)


def agent_config(robot_config, env_config, args):
    cfg = recipe.agent_config(robot_config, env_config, args)
    for teacher in cfg.teachers:
        teacher_observation_contract(teacher.name, teacher.actor, env_config)
    full_wrench_contract('student', env_config, cfg)
    return cfg
