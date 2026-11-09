"""Finite functional check. Does not turn a short smoke run into a benchmark claim."""
from __future__ import annotations

from .runtime import atomic_json


def finite_rollout(agent, env, steps, metrics_file, seed, onnx_path=None):
    import torch

    agent.eval()
    done_indices = None
    totals = {}
    terminations = 0
    resets = 0
    deployed = OnnxPolicy(onnx_path) if onnx_path else None
    max_difference = 0.0
    with torch.inference_mode():
        for step in range(steps):
            obs, _ = env.reset(done_indices)
            obs = agent.add_agent_info_to_obs(obs)
            td = agent.obs_dict_to_tensordict(obs)
            prediction = agent.model(td)
            action = prediction.get("mean_action")
            if action is None:
                action = prediction["action"]
            if deployed:
                exported_action = deployed(env.context, obs, action.device)
                difference = (action - exported_action).abs().max().item()
                max_difference = max(max_difference, difference)
                if difference > 5e-4:
                    raise RuntimeError(f"Live ONNX action parity failed at step {step}: {difference}")
                action = exported_action
            if not torch.isfinite(action).all():
                raise RuntimeError(f"Non-finite action at step {step}")
            _, rewards, dones, terminated, extras = env.step(action)
            if not torch.isfinite(rewards).all():
                raise RuntimeError(f"Non-finite reward at step {step}")
            terminations += int(terminated.sum().item())
            resets += int(dones.sum().item())
            totals["reward"] = totals.get("reward", 0.0) + rewards.mean().item()
            context = env.context
            for namespace, fields in (("hand_force", ("force_cmd", "force_meas", "torque_cmd", "torque_meas")), ("hand_disturbance", ("force_ext_w", "torque_ext_w")), ("task_mode", ("force_cmd_eff", "torque_cmd_eff", "wrench_priv", "torque_priv"))):
                view = getattr(context, namespace, None)
                for name in fields:
                    value = getattr(view, name, None) if view is not None else None
                    if value is not None:
                        if not torch.isfinite(value).all():
                            raise RuntimeError(f"Non-finite wrench: {namespace}.{name}")
                        key = f"{namespace}/{name}_norm"
                        totals[key] = totals.get(key, 0.0) + value.norm(dim=-1).mean().item()
            for key, value in extras.get("eval_values", {}).items():
                scalar = value.float().mean().item()
                if not torch.isfinite(torch.tensor(scalar)):
                    raise RuntimeError(f"Non-finite metric {key} at step {step}")
                totals[key] = totals.get(key, 0.0) + scalar
            done_indices = dones.nonzero(as_tuple=False).squeeze(-1)
    result = {"kind": "functional_smoke", "steps": steps, "num_envs": env.num_envs, "seed": seed, "finite_actions_and_rewards": True, "termination_count": terminations, "reset_count": resets, "mean_metrics": {key: value / steps for key, value in totals.items()}}
    if deployed:
        result["policy_runtime"] = "onnxruntime"
        result["live_action_max_abs_difference"] = max_difference
    if metrics_file:
        atomic_json(metrics_file, result)
    print(result, flush=True)
    return result


class OnnxPolicy:
    def __init__(self, path):
        from pathlib import Path
        import onnxruntime
        import yaml
        options = onnxruntime.SessionOptions()
        options.intra_op_num_threads = 1
        options.inter_op_num_threads = 1
        self.session = onnxruntime.InferenceSession(str(path), sess_options=options, providers=["CPUExecutionProvider"])
        contract = yaml.safe_load(Path(path).with_suffix(".yaml").read_text())
        self.mapping = contract["_runtime"]["onnx_name_to_in_key"]

    def __call__(self, context, obs, device):
        import torch
        feeds = {}
        for input_spec in self.session.get_inputs():
            key = self.mapping[input_spec.name]
            if key == "initial_noise":
                value = obs[key]
            else:
                value = context
                for part in key.split("."):
                    value = getattr(value, part)
            if value is None:
                # Observation kernels treat an absent initial brace as zero delta.
                # Use the equivalent neutral tensors required by the traced graph.
                if key == "hand_force.x_priv_bodies":
                    value = context.mimic.ref_state.rigid_body_pos
                elif key == "hand_force.x_priv_rot":
                    value = context.mimic.ref_state.rigid_body_rot
                elif key == "hand_force.dof_priv_delta":
                    value = torch.zeros_like(context.current.dof_pos)
                elif key == "hand_force.xpriv_anchor_rot_delta":
                    value = torch.zeros_like(context.current.anchor_rot)
                    value[..., -1] = 1.0
                else:
                    raise ValueError(f"Required ONNX context tensor is absent: {key}")
            feeds[input_spec.name] = value.detach().cpu().numpy()
        action = self.session.run(["actions"], feeds)[0]
        return torch.from_numpy(action).to(device)
