"""Distillation checkpoints omit per-motion evaluation; restore its required evaluator class."""
from dataclasses import fields


def ensure_mimic_evaluator(agent_config):
    from protomotions.agents.evaluators.config import MimicEvaluatorConfig
    current = agent_config.evaluator
    target = 'protomotions.agents.evaluators.mimic_evaluator.MimicEvaluator'
    if current._target_ == target:
        return
    upgraded = MimicEvaluatorConfig()
    for item in fields(upgraded):
        if item.name != '_target_' and hasattr(current, item.name):
            setattr(upgraded,item.name,getattr(current,item.name))
    agent_config.evaluator = upgraded
