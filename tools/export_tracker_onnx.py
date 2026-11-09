# SPDX-FileCopyrightText: Copyright (c) 2025-2026 The ProtoMotions Developers
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
#
"""ONNX export for BeyondMimic tracker policies (sim2sim deploy bridge).

Vendored into BRACE from ProtoMotions' ``deployment/export_bm_tracker_onnx.py``
(the export script lives at the ProtoMotions repo root, which is NOT shipped in
the pip-installed package, so it cannot be launched by path like
``run_sim2sim.py``/``run_robojudo.py`` do). It only imports the installed
``protomotions`` package, so it runs standalone in BRACE's ``sim2sim`` env.

Exports a ProtoMotions BeyondMimic tracker policy to a unified ONNX model
**without** running a simulator. Actor observation keys are auto-detected from
the checkpoint's agent config. The resulting ``unified_pipeline.onnx`` is the
input to the RoboJuDo deploy step (``pixi run -e sim2sim robojudo --onnx-path``).

Typical actor obs for BM configs::

    noisy_reduced_coords_obs
    noisy_mimic_reduced_coords_target_poses
    historical_previous_processed_actions

The obs function ``build_reduced_coords_target_poses`` uses anchor-body
references (``future_anchor_rot/pos/vel/ang_vel``) rather than full-body
``future_rot``, and an action-history input is included.

Supports tracker (``mimic`` control component), command-driven policies (e.g.
steering, whose control component is ``steering``), and flow-prior distillation
students (``tasks.common.flow_distill.FlowDistillModel``). Command-driven policies
export with no mimic future steps; the actor's control-context obs are traced from
the matching ``MockContext`` sub-context (e.g. ``mock.steering``). Flow-prior
students export their DEPLOYABLE path only (proprioception -> flow-prior sample ->
decoder); the goal encoder + privileged mimic targets are dropped, and an extra
``initial_noise`` input (the flow prior's fixed per-episode base-noise seed) is
threaded through as a pipeline passthrough. The exported YAML sets
``policy_kind: flow_prior`` with a ``_runtime.flow`` block (``latent_dim`` etc.).

Also supports ``flow_prior_rl`` residual trackers
(``tasks.common.force_action_residual_track.ForceActionResidualModel``): a FROZEN
flow+encoder+decoder tracker produces the base action ``a_base`` and a trained PPO
actor adds a joint-space residual ``da``, so the deploy action is ``a_base + da``.
Unlike the plain-actor path (which would export ``da`` alone and drop the frozen
base), this branch reconstructs the frozen module from its checkpoint and emits the
full ``a_base + da``. The frozen module is rebuilt from a flow_base_latent_decoder
checkpoint whose path is baked into the RL checkpoint (usually a stale training-time
path) -- pass ``--flow-checkpoint`` to point at a valid one (e.g. ``g1_flow_enc``).
Like the flow-prior students it threads ``initial_noise`` as a passthrough; its obs
are the tracker's (mimic targets + hand-force), so ``policy_kind`` stays ``actor``.

Usage
-----
::

    pixi run -e sim2sim export-tracker-onnx \\
        --checkpoint /path/to/last.ckpt \\
        --output     /path/to/compiled_models/

Outputs
-------
``<output>/unified_pipeline.onnx``
    The exported ONNX model.

``<output>/unified_pipeline.yaml``
    Rich metadata / deployment contract.
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

log = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO, format="%(levelname)s  %(message)s")


# ---------------------------------------------------------------------------
# MockContext
# ---------------------------------------------------------------------------


class _MockState:
    """Mock for CurrentStateView."""

    def __init__(self, num_envs: int, num_dofs: int, num_bodies: int, anchor_idx: int):
        import torch
        import torch.nn.functional as F

        # Actor obs fields
        self.dof_pos = torch.randn(num_envs, num_dofs)
        self.dof_vel = torch.randn(num_envs, num_dofs)
        self.anchor_rot = F.normalize(torch.randn(num_envs, 4), dim=-1)
        self.anchor_pos = torch.randn(num_envs, 3)
        self.root_local_ang_vel = torch.randn(num_envs, 3)
        # Root orientation (used by e.g. the steering obs to rotate the command
        # into the robot frame).
        self.root_rot = F.normalize(torch.randn(num_envs, 4), dim=-1)
        # Critic obs fields
        self.rigid_body_pos = torch.randn(num_envs, num_bodies, 3)
        self.rigid_body_rot = F.normalize(torch.randn(num_envs, num_bodies, 4), dim=-1)
        self.rigid_body_vel = torch.randn(num_envs, num_bodies, 3)
        self.rigid_body_ang_vel = torch.randn(num_envs, num_bodies, 3)


class _MockRefState:
    """Mock for MimicContext.ref_state (the current-step reference RobotState).

    Only the body pose is mocked: that is all any exported obs reads off ref_state today.
    """

    def __init__(self, num_envs: int, num_bodies: int):
        import torch
        import torch.nn.functional as F

        self.rigid_body_pos = torch.randn(num_envs, num_bodies, 3)
        self.rigid_body_rot = F.normalize(torch.randn(num_envs, num_bodies, 4), dim=-1)


class _MockMimic:
    """Mock for MimicContext."""

    def __init__(
        self,
        num_envs: int,
        num_future_steps: int,
        num_dofs: int,
        num_bodies: int,
    ):
        import torch
        import torch.nn.functional as F

        # Full-body arrays (used by max_coords obs or older configs)
        self.future_rot = F.normalize(torch.randn(num_envs, num_future_steps, num_bodies, 4), dim=-1)
        self.future_pos = torch.randn(num_envs, num_future_steps, num_bodies, 3)
        self.future_vel = torch.randn(num_envs, num_future_steps, num_bodies, 3)
        self.future_ang_vel = torch.randn(num_envs, num_future_steps, num_bodies, 3)
        self.future_dof_pos = torch.randn(num_envs, num_future_steps, num_dofs)
        self.future_dof_vel = torch.randn(num_envs, num_future_steps, num_dofs)

        # Anchor-body arrays (used by reduced_coords_target_poses)
        self.future_anchor_rot = F.normalize(torch.randn(num_envs, num_future_steps, 4), dim=-1)
        self.future_anchor_pos = torch.randn(num_envs, num_future_steps, 3)
        self.future_anchor_vel = torch.randn(num_envs, num_future_steps, 3)
        self.future_anchor_ang_vel = torch.randn(num_envs, num_future_steps, 3)

        # Current reference anchor position
        self.ref_anchor_pos = torch.randn(num_envs, 3)

        # CURRENT-step reference body pose (MimicContext.ref_state, a RobotState). Consumed by the
        # Cartesian keypoint goal (tasks/common/keypoint_goal_obs.py) as the baseline its x_priv
        # delta is measured against -- it must be the current step, NOT future_pos[:, 0], which the
        # mimic control builds one step ahead. Exposing it makes mimic_ref_state_rigid_body_{pos,rot}
        # ONNX inputs; the deploy runner already has the reference pose it feeds the whole-body IK.
        self.ref_state = _MockRefState(num_envs, num_bodies)


class _MockHistorical:
    """Mock for HistoricalContext (action + reduced-coords state history).

    ``processed_actions`` feeds the 1-step ``historical_previous_processed_actions``
    and the T-step ``action_history`` (distillation student). The reduced-coords
    state fields (``dof_pos`` ... ``anchor_rot``) feed the student's ``proprio_history``
    (``historical_reduced_coords_obs_factory``); trackers never reference them.
    """

    def __init__(self, num_envs: int, history_steps: int, num_dofs: int):
        import torch
        import torch.nn.functional as F

        self.processed_actions = torch.randn(num_envs, history_steps, num_dofs)
        # Reduced-coords state history (distillation student proprio_history).
        self.dof_pos = torch.randn(num_envs, history_steps, num_dofs)
        self.dof_vel = torch.randn(num_envs, history_steps, num_dofs)
        self.root_rot = F.normalize(torch.randn(num_envs, history_steps, 4), dim=-1)
        self.root_local_ang_vel = torch.randn(num_envs, history_steps, 3)
        self.anchor_rot = F.normalize(torch.randn(num_envs, history_steps, 4), dim=-1)


class _MockSteering:
    """Mock for SteeringContext (command-driven, non-tracker policies)."""

    def __init__(self, num_envs: int):
        import torch

        # World-frame 2D direction/facing-direction commands + scalar target speed.
        self.tar_dir = torch.randn(num_envs, 2)
        self.tar_speed = torch.randn(num_envs)
        self.tar_face_dir = torch.randn(num_envs, 2)


class _MockTaskMode:
    """Mock for the force_dual TaskModeContext (tasks.force_dual.context). ``mode_onehot`` [N,2]
    one-hot [exert, comp]; ``force_cmd_eff`` / ``torque_cmd_eff`` [N,H,3] effective per-hand force
    (N) and moment (N.m) commands, both anchor-yaw frame. All are tensors, so the exporter makes
    their obs (task_mode / hand_force_cmd_obs / hand_torque_cmd_obs) named ONNX inputs the deploy
    runner fills (fixed mode one-hot + the force dial + the moment dial).

    ``torque_cmd_eff`` is present for the DUAL-WRENCH student and stays zero for the force-only
    dual student, whose actor never reads it -- the obs module traces a field only when an actor
    obs component references it, so an unused mock field costs nothing.

    The TRAINING-ONLY channels of that context (``wrench_priv`` / ``torque_priv`` / ``force_row`` /
    ``hand_pos_local`` / ``root_lin_vel``) are deliberately absent: they are privileged auxiliary
    targets that never enter proprio/goal keys, so tracing one would mean an actor is reading a
    privileged signal and the export SHOULD fail loudly rather than bake it into the contract."""

    def __init__(self, num_envs: int, num_hands: int):
        import torch

        self.mode_onehot = torch.zeros(num_envs, 2)
        self.mode_onehot[:, 0] = 1.0  # default EXERT for tracing
        self.force_cmd_eff = torch.zeros(num_envs, num_hands, 3)
        self.torque_cmd_eff = torch.zeros(num_envs, num_hands, 3)


class _ActionClampedPolicy:
    """Wrap an actor so its mean action is bounded before the PD transform.

    ``bm_pd_action`` -- the action function every BeyondMimic recipe here uses -- is deliberately
    unbounded ("No tanh or clamp is applied; the policy learns its own output magnitude") and maps
    ``target = pd_action_offset + action_scale * a`` with ``action_scale = effort_limit / stiffness``.
    So ``|a| = 1`` commands exactly the joint's effort limit and ``|a| = 3`` commands three times it,
    which the actuator can only answer by saturating. Nothing in training pushes back: the one loss
    that penalizes ``|a| > 1`` (``bounds_loss``) has ``bounds_loss_coef = 0.0`` in every run, and
    ``limits_dof_pos`` grades the MEASURED joint position, which the mechanical stop pins regardless
    of what was asked for.

    Clamping here rather than downstream of the pipeline keeps the two ONNX outputs consistent --
    ``joint_pos_targets`` is derived from the clamped action, not from the raw one.

    Built lazily as a real ``torch.nn.Module`` so the wrapped actor registers as a SUBMODULE. A plain
    object holding the actor keeps it out of the traced hierarchy, and the tracer then tries to bake
    the actor's weights in as constants and dies on "Cannot insert a Tensor that requires grad as a
    constant". The class is defined inside the factory because this module imports torch lazily.
    """

    def __new__(cls, actor, action_key: str, limit: float):
        import torch

        class _Impl(torch.nn.Module):
            def __init__(self, actor, action_key, limit):
                super().__init__()
                self.actor = actor
                self.action_key = action_key
                self.limit = float(limit)
                self.in_keys = actor.in_keys

            def forward(self, tensordict):
                out = self.actor(tensordict)
                out[self.action_key] = torch.clamp(out[self.action_key], -self.limit, self.limit)
                return out

        return _Impl(actor, action_key, limit)


class _MockHandForce:
    """Mock for HandForceContext (hand-force-conditioned tracker; tasks.force_track).

    ``force_cmd`` / ``force_meas`` are per-hand ``[N, H, 3]`` force vectors (torso-yaw
    frame, Newtons); the deployed obs consume their newest-first histories
    ``force_cmd_hist`` / ``force_meas_hist`` ``[N, T, H, 3]`` (T = obs_history_steps).
    Only referenced by force-conditioned checkpoints; harmless for other policies (the
    obs module traces it only when those obs components are present).
    """

    def __init__(self, num_envs: int, num_hands: int, history_steps: int = 1, num_dofs: int = 29, num_bodies: int = 33):
        import torch

        self.force_cmd = torch.randn(num_envs, num_hands, 3)
        self.force_meas = torch.randn(num_envs, num_hands, 3)
        self.force_cmd_hist = torch.randn(num_envs, history_steps, num_hands, 3)
        self.force_meas_hist = torch.randn(num_envs, history_steps, num_hands, 3)
        # Per-hand contact stiffness [N, H] (N/m) -- consumed by the k_v_obs privileged obs of the
        # RMA force TEACHER (pi_phi encoder input). Only traced when k_v_obs is in the actor's
        # in_keys; a positive mid-range value is enough for shape/dtype tracing. The exported ONNX
        # then takes a k_v_obs input the deploy runner must supply (dialed/estimated object stiffness).
        self.k_v = torch.full((num_envs, num_hands), 600.0)
        # x_priv GOAL deltas -- consumed by build_x_priv_reduced_coords_target_poses when the actor
        # tracks the force-braced x_priv pose (publish_full_xpriv_goal teachers). Single-frame (the
        # obs func broadcasts them over the future horizon internally). Because the exporter makes any
        # context path resolving to a tensor an ONNX INPUT, declaring these as tensors here exposes
        # hand_force_{dof_priv_delta,xpriv_anchor_pos_delta,xpriv_anchor_rot_delta} as model inputs,
        # which the deploy runner fills from its online whole-body IK. dof_priv_delta = theta_xpriv -
        # theta_ref [N,Ndof]; xpriv_anchor_pos_delta = torso shift [N,3]; xpriv_anchor_rot_delta =
        # torso-local bend quaternion [N,4] xyzw (identity here -- it feeds a quaternion multiply, so
        # it must be a valid unit quat, not zeros).
        self.dof_priv_delta = torch.zeros(num_envs, num_dofs)
        self.xpriv_anchor_pos_delta = torch.zeros(num_envs, 3)
        self.xpriv_anchor_rot_delta = torch.tensor([0.0, 0.0, 0.0, 1.0]).repeat(num_envs, 1)
        # FULL-BODY x_priv pose, consumed by the Cartesian keypoint goal (C2) as the displaced
        # target it differences against the current reference. The same whole-body IK the deploy
        # runner already runs for the deltas above returns these directly (xp / xr in
        # robojudo/xpriv_goal_estimator._solve_whole_body), so no new deploy-side computation --
        # but it does add hand_force_x_priv_{bodies,rot} as ONNX inputs the runner must fill.
        # Rotations must be valid unit quats (they feed quaternion multiplies), not zeros.
        self.x_priv_bodies = torch.randn(num_envs, num_bodies, 3)
        self.x_priv_rot = torch.tensor([0.0, 0.0, 0.0, 1.0]).repeat(num_envs, num_bodies, 1)


class MockContext:
    """Minimal stand-in for EnvContext used only during ONNX export tracing."""

    def __init__(
        self,
        num_envs: int,
        num_dofs: int,
        num_bodies: int,
        num_future_steps: int,
        anchor_idx: int,
        history_steps: int = 1,
        num_hand_force_bodies: int = 2,
        num_hand_force_hist: int = 1,
    ):
        import torch

        self.current = _MockState(num_envs, num_dofs, num_bodies, anchor_idx)
        self.mimic = _MockMimic(num_envs, num_future_steps, num_dofs, num_bodies)
        self.historical = _MockHistorical(num_envs, history_steps, num_dofs)
        # Command-driven control context (steering etc.). Harmless for trackers,
        # which never reference it.
        self.steering = _MockSteering(num_envs)
        # Hand-force control context (force-conditioned trackers, tasks.force_track).
        # Harmless for other policies; only traced when the hand_force obs are present.
        self.hand_force = _MockHandForce(num_envs, num_hand_force_bodies, num_hand_force_hist, num_dofs, num_bodies)
        # Force-dual task mode (tasks.force_dual). Harmless for other policies (only traced when the
        # task_mode / hand_force_cmd_obs components are present in the actor's obs).
        self.task_mode = _MockTaskMode(num_envs, num_hand_force_bodies)
        # body_contacts: used by max_coords_obs observe_contacts
        self.body_contacts = torch.zeros(num_envs, num_bodies, dtype=torch.bool)
        # ground_heights: used by max_coords_obs root_height_obs
        self.ground_heights = torch.zeros(num_envs)


# ---------------------------------------------------------------------------
# Frozen flow checkpoint resolution (flow_prior_rl residual trackers)
# ---------------------------------------------------------------------------


def _resolve_flow_checkpoint(baked: str | None, override: str | None) -> Path:
    """Resolve the frozen flow_base_latent_decoder checkpoint for a ForceActionResidual
    (``flow_prior_rl``) export.

    The RL checkpoint bakes an absolute training-time ``model.flow_checkpoint`` path
    (e.g. a Ray ``/tmp/...`` working dir) that is almost never valid at export time, so
    ``--flow-checkpoint`` overrides it. A directory is accepted (``<dir>/last.ckpt``); the
    resolved file's directory must also hold ``resolved_configs_inference.pt`` (the frozen
    model's architecture, needed to rebuild it).
    """
    candidates = [Path(p) for p in (override, baked) if p]
    for c in candidates:
        p = c / "last.ckpt" if c.is_dir() else c
        if p.is_file() and (p.parent / "resolved_configs_inference.pt").is_file():
            return p
    tried = [str(c) for c in candidates] or ["<none baked into the checkpoint>"]
    raise SystemExit(
        "flow_prior_rl (ForceActionResidualModel) export needs the frozen "
        "flow_base_latent_decoder checkpoint (last.ckpt + its resolved_configs_inference.pt). "
        f"None was resolvable (tried: {tried}). Pass --flow-checkpoint <flow last.ckpt>, "
        "e.g. /path/to/checkpoints/g1_flow_enc/last.ckpt."
    )


# ---------------------------------------------------------------------------
# Main export logic
# ---------------------------------------------------------------------------


def export_tracker(
    checkpoint: str,
    output_dir: str,
    validate: bool = True,
    flow_checkpoint: str | None = None,
    action_clamp: float | None = None,
) -> Path:
    """Export the tracker policy to a unified ONNX model.

    Parameters
    ----------
    checkpoint:
        Path to ``last.ckpt`` (or any ``*.ckpt``).
    output_dir:
        Directory where ONNX + YAML files will be written.
    validate:
        If True, run onnxruntime validation after export.
    flow_checkpoint:
        Frozen flow_base_latent_decoder ``last.ckpt`` for ``flow_prior_rl``
        (``ForceActionResidualModel``) exports; overrides the baked (usually stale)
        ``model.flow_checkpoint`` path. Ignored for all other policy types.

    Returns
    -------
    Path to the exported ``.onnx`` file.
    """
    import torch
    from protomotions.utils.export_utils import (
        ActionExportModule,
        ObservationExportModule,
        UnifiedPipelineModule,
    )
    from protomotions.utils.hydra_replacement import get_class
    from tensordict import TensorDict

    checkpoint_path = Path(checkpoint)
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    # ------------------------------------------------------------------
    # 1. Load resolved configs (no simulator import required)
    # ------------------------------------------------------------------
    resolved_path = checkpoint_path.parent / "resolved_configs_inference.pt"
    if not resolved_path.exists():
        log.warning(
            "resolved_configs_inference.pt not found, falling back to "
            "resolved_configs.pt.  Domain randomization may still be active!"
        )
        resolved_path = checkpoint_path.parent / "resolved_configs.pt"
    if not resolved_path.exists():
        raise FileNotFoundError(f"Could not find resolved_configs*.pt in {checkpoint_path.parent}")

    log.info(f"Loading configs from {resolved_path}")
    resolved = torch.load(resolved_path, map_location="cpu", weights_only=False)

    robot_config = resolved["robot"]
    env_config = resolved["env"]
    agent_config = resolved["agent"]
    simulator_config = resolved.get("simulator")

    # ------------------------------------------------------------------
    # 2. Auto-detect actor obs keys from agent config
    # ------------------------------------------------------------------
    # RMA Phase-2 students are a DistillationModel (frozen teacher trunk + a
    # trainable adaptation module over a proprioceptive history) instead of a plain
    # actor. The deployable (blind) student consumes the teacher trunk's proprio
    # inputs PLUS the adaptation module's history inputs; the privileged terrain
    # ``extrinsics_keys`` are NOT deployed (the adaptation latent replaces them).
    model_config = agent_config.model
    # Flow-prior distillation student (tasks.common.flow_distill.FlowDistillModel):
    # the DEPLOYABLE path samples the flow prior from proprioception + an external
    # base-noise seed, then runs the decoder. The goal encoder + privileged mimic
    # target poses (goal_keys) are training-only. Detect it first so it doesn't get
    # mistaken for a plain-actor / RMA policy below.
    # Flow BASE + latent-decoder tracker (tasks.common.flow_base_latent_decoder.FlowBaseLatentDecoderModel,
    # e.g. force_dual): a flow base a_p ~ Flow(proprio, noise) + a DEPLOYED goal encoder z = E(proprio,
    # goal) + decoder a = D(a_p, z). Unlike a flow-prior STUDENT, its goal encoder is a deploy component
    # (keep goal_keys). Detect it FIRST -- its config also has a `flow_prior` block, which would otherwise
    # trip the flow-distill heuristic (drop the goal + crash on model.flow_prior; the attr here is model.flow).
    is_flow_base_latent = str(getattr(model_config, "_target_", "")).endswith("FlowBaseLatentDecoderModel")
    is_flow_distill = (not is_flow_base_latent) and (
        str(getattr(model_config, "_target_", "")).endswith("FlowDistillModel") or hasattr(model_config, "flow_prior")
    )
    is_distillation = (not is_flow_distill) and (
        str(getattr(model_config, "_target_", "")).endswith("DistillationModel") or hasattr(model_config, "adaptation")
    )
    # flow_prior_rl residual tracker: a FROZEN flow+encoder+decoder base (a_base) plus a
    # trained joint-space residual actor (da); the deploy action is a_base + da. The plain
    # actor path below would export da alone (dropping a_base), so it needs its own branch.
    is_force_action_residual = (
        (not is_flow_distill)
        and (not is_distillation)
        and str(getattr(model_config, "_target_", "")).endswith("ForceActionResidualModel")
    )
    far_model = None  # reused across sections 2 + 6 for the force_action_residual branch
    if is_flow_base_latent:
        # Keep the GOAL: the encoder is a deployed component. Deploy obs = proprio + goal (mimic
        # targets + task_mode + hand_force_cmd_obs); the flow base-noise seed is an extra input.
        actor_in_keys = list(dict.fromkeys(list(model_config.proprio_keys) + list(model_config.goal_keys)))
        log.info(
            "Detected FlowBaseLatentDecoderModel (flow base + deployed goal encoder + decoder). "
            f"Deploy obs = proprio + goal {actor_in_keys}. Extra ONNX input: initial_noise "
            f"[dim={int(model_config.num_out)}]."
        )
    elif is_flow_distill:
        # Deploy obs = proprio_keys ONLY; goal_keys are encoder-only and dropped. The
        # flow prior's base-noise vector is an EXTRA (non-obs) ONNX input threaded in
        # as a passthrough (see initial_noise below).
        actor_in_keys = list(model_config.proprio_keys)
        log.info(
            "Detected FlowDistillModel (flow-prior student). Deploy obs = proprio "
            f"{actor_in_keys}; goal keys {list(model_config.goal_keys)} dropped "
            f"(encoder-only). Extra ONNX input: initial_noise [latent_dim={model_config.latent_dim}]."
        )
    elif is_distillation:
        proprio_keys = list(model_config.teacher_actor.in_keys)
        history_keys = list(model_config.adaptation.in_keys)
        actor_in_keys = proprio_keys + history_keys
        log.info(
            "Detected DistillationModel (RMA student). Blind deploy obs = "
            f"proprio {proprio_keys} + history {history_keys}"
        )
    elif is_force_action_residual:
        # Rebuild the model now (cheap: only the frozen module loads real weights) so we can
        # read the frozen encoder's proprio/goal keys. The residual actor already consumes
        # them, but union them in defensively so the obs module always produces the encoder's
        # inputs. flow_checkpoint (CLI override) points at a valid flow_base_latent_decoder.
        flow_ckpt = _resolve_flow_checkpoint(getattr(model_config, "flow_checkpoint", None), flow_checkpoint)
        model_config.flow_checkpoint = str(flow_ckpt)
        far_model = get_class(model_config._target_)(config=model_config)
        far_model.eval()
        actor_in_keys = list(
            dict.fromkeys(list(model_config.actor.in_keys) + list(far_model.proprio_keys) + list(far_model.goal_keys))
        )
        log.info(
            "Detected ForceActionResidualModel (flow_prior_rl residual tracker). Deploy "
            f"action = frozen base + residual; obs = {actor_in_keys}; frozen flow = {flow_ckpt}. "
            f"Extra ONNX input: initial_noise [dim={int(far_model.flow_noise_dim)}]."
        )
    else:
        actor_in_keys = list(model_config.actor.in_keys)
    actor_obs_keys = set(actor_in_keys)
    log.info(f"Auto-detected actor obs keys: {actor_in_keys}")

    # ------------------------------------------------------------------
    # 3. Extract dimensions from configs
    # ------------------------------------------------------------------
    num_dofs = robot_config.kinematic_info.num_dofs
    num_bodies = len(robot_config.kinematic_info.body_names)
    body_names = list(robot_config.kinematic_info.body_names)
    joint_names = list(robot_config.kinematic_info.dof_names)
    anchor_body_name = robot_config.anchor_body_name
    anchor_body_index = robot_config.anchor_body_index
    root_body_index = 0  # pelvis is always first body

    # Mimic future-pose horizons only apply to tracker policies. Command-driven
    # policies (e.g. steering) have no 'mimic' control component; export those
    # with no future steps (the actor's obs come from its own control context,
    # which the MockContext supplies — e.g. mock.steering).
    mimic_ctrl_cfg = env_config.control_components.get("mimic")
    if mimic_ctrl_cfg is None:
        log.info(
            "No 'mimic' control component found "
            f"(control: {list(env_config.control_components.keys())}); "
            "exporting a command-driven (non-tracker) policy with no future steps."
        )
        num_future_steps = 0
        future_step_indices = []
    else:
        raw_future_steps = mimic_ctrl_cfg.future_steps
        if isinstance(raw_future_steps, int):
            num_future_steps = raw_future_steps
            future_step_indices = list(range(1, raw_future_steps + 1))
        else:
            num_future_steps = len(raw_future_steps)
            future_step_indices = list(raw_future_steps)

    # Detect action history steps from obs component config. Multiple components may
    # read from the same historical buffer with different depths (e.g.
    # historical_previous_processed_actions=5 and flow_prev_processed_action=1); the
    # mock buffer must hold the DEEPEST request (each component narrows to its own count
    # from the front), so take the max -- actor_obs_keys is an unordered set, so "last
    # wins" would non-deterministically undersize the buffer.
    history_steps = 1
    for k in actor_obs_keys:
        comp = env_config.observation_components.get(k)
        if comp is not None and hasattr(comp, "static_params"):
            sp = comp.static_params if isinstance(comp.static_params, dict) else {}
            # history_steps=None means "use the full stored state history" (the distillation
            # student's proprio_history); it is resolved to num_state_history_steps below, so
            # skip it here rather than choke on int(None).
            if sp.get("history_steps") is not None:
                history_steps = max(history_steps, int(sp["history_steps"]))

    # The distillation student's ``proprio_history`` (historical_reduced_coords) uses
    # the FULL stored state history (num_state_history_steps), and the adaptation
    # module reshapes each flattened key to exactly [B, history_len, D]. So the mock
    # historical buffer must hold exactly ``num_state_history_steps`` frames.
    if is_distillation:
        num_state_history_steps = int(getattr(env_config, "num_state_history_steps", 0) or 0)
        if num_state_history_steps <= 0:
            num_state_history_steps = int(model_config.adaptation.history_len)
        history_steps = num_state_history_steps
        log.info(f"Distillation student history length (frames): {history_steps}")
    else:
        num_state_history_steps = history_steps

    # Resolve MuJoCo-specific timing.
    control_dt = 0.02
    physics_dt = 0.001
    decimation = 20
    pd_target_max_accel = None
    if simulator_config is not None:
        try:
            from protomotions.simulator.factory import update_simulator_config_for_test

            mj_sim_cfg = update_simulator_config_for_test(
                current_simulator_config=simulator_config,
                new_simulator="mujoco",
                robot_config=robot_config,
            )
            physics_dt = 1.0 / mj_sim_cfg.sim.fps
            decimation = mj_sim_cfg.sim.decimation
            control_dt = physics_dt * decimation
        except Exception as e:
            log.warning(f"Could not apply sim2sim conversion: {e}")
            sim_cfg = getattr(simulator_config, "sim", None)
            if sim_cfg is not None:
                _fps = getattr(sim_cfg, "fps", None)
                _dec = getattr(sim_cfg, "decimation", None)
                if _fps and _dec:
                    physics_dt = 1.0 / _fps
                    decimation = _dec
                    control_dt = physics_dt * decimation
        _accel = getattr(simulator_config, "pd_target_max_accel", None)
        if _accel is not None:
            pd_target_max_accel = float(_accel)

    log.info(f"Robot: {num_dofs} DOFs, {num_bodies} bodies, " f"anchor={anchor_body_name}(idx={anchor_body_index})")
    log.info(f"Timing: control_dt={control_dt}s  physics_dt={physics_dt}s  " f"decimation={decimation}")
    log.info(f"Future steps: {future_step_indices} ({num_future_steps} total)")

    # Hand count for the hand_force obs (force-conditioned trackers). Read it from the
    # hand_force control component if present; default to 2 (left/right).
    num_hand_force_bodies = 2
    num_hand_force_hist = 1
    hand_force_ctrl_cfg = env_config.control_components.get("hand_force")
    if hand_force_ctrl_cfg is not None:
        _hand_names = getattr(hand_force_ctrl_cfg, "hand_body_names", None)
        if _hand_names:
            num_hand_force_bodies = len(_hand_names)
        num_hand_force_hist = int(getattr(hand_force_ctrl_cfg, "obs_history_steps", 1) or 1)
        log.info(
            f"Hand-force conditioning detected: {num_hand_force_bodies} hand(s) {_hand_names}, "
            f"obs history {num_hand_force_hist} step(s)"
        )

    # ------------------------------------------------------------------
    # 4. Build MockContext for ONNX tracing shape inference
    # ------------------------------------------------------------------
    mock = MockContext(
        num_envs=1,
        num_dofs=num_dofs,
        num_bodies=num_bodies,
        num_future_steps=num_future_steps,
        anchor_idx=anchor_body_index,
        history_steps=history_steps,
        num_hand_force_bodies=num_hand_force_bodies,
        num_hand_force_hist=num_hand_force_hist,
    )

    # ------------------------------------------------------------------
    # 5. Build ObservationExportModule (actor obs only, for export)
    # ------------------------------------------------------------------
    # initial_noise (the flow_prior / flow_prior_rl base-noise seed) is an agent-injected
    # input, NOT an env observation -- the runtime supplies it as a passthrough. Exclude
    # such non-observation inputs from the coverage check and the obs module; they are
    # threaded in as ONNX passthrough inputs below (matches the FlowDistill branch).
    _NON_OBS_INPUTS = {"initial_noise"}
    passthrough_present = actor_obs_keys & _NON_OBS_INPUTS
    obs_only_keys = actor_obs_keys - _NON_OBS_INPUTS
    actor_obs_configs = {k: v for k, v in env_config.observation_components.items() if k in obs_only_keys}
    missing = obs_only_keys - set(env_config.observation_components.keys())
    if missing:
        raise ValueError(
            f"Actor requires obs keys {obs_only_keys} but these are missing "
            f"from env_config.observation_components: {missing}"
        )

    log.info(f"Observation components for export: {list(actor_obs_configs.keys())}")
    obs_module = ObservationExportModule(actor_obs_configs, mock, device="cpu")
    obs_module.eval()

    obs_input_keys = obs_module.get_input_keys()
    obs_output_keys = obs_module.get_output_keys()
    log.info(f"  Context input keys:  {obs_input_keys}")
    log.info(f"  Observation outputs: {obs_output_keys}")

    # ------------------------------------------------------------------
    # 6. Reconstruct the policy module and load weights
    # ------------------------------------------------------------------
    log.info(f"Loading checkpoint: {checkpoint_path}")
    ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=False)

    mock_obs_inputs = [_resolve_attr_path(k, mock) for k in obs_input_keys]
    with torch.no_grad():
        mock_obs_out = obs_module(*mock_obs_inputs)
        mock_obs_td = TensorDict(
            {k: v for k, v in zip(obs_output_keys, mock_obs_out, strict=False)},
            batch_size=[1],
        )

    class _StudentPolicyModule(torch.nn.Module):
        """Blind RMA-student policy: adaptation(history) -> latent -> teacher trunk.

        Runs ONLY the deployable path of :class:`DistillationModel` (no privileged
        terrain encoder): the adaptation module maps the proprioceptive history to
        the extrinsics latent, which conditions the frozen teacher trunk to produce
        ``mean_action`` (the raw pre-PD action, same key the export pipeline reads).
        """

        def __init__(self, model):
            super().__init__()
            self.model = model
            self.in_keys = list(model.proprio_keys) + list(model.adaptation.in_keys)
            self.out_keys = ["mean_action"]

        def forward(self, tensordict):
            tensordict = self.model.adaptation(tensordict)
            z_student = tensordict[self.model.latent_key]
            proprio = torch.cat([tensordict[k] for k in self.model.proprio_keys], dim=-1)
            proprio_norm = self.model.teacher.norm(proprio)
            # Route through the model's trunk-action hook so a two-head teacher
            # (shared trunk -> policy head) exports the correct action path.
            tensordict["mean_action"] = self.model.trunk_action(proprio_norm, z_student)
            return tensordict

    class _FlowBaseLatentPolicyModule(torch.nn.Module):
        """Deployable flow-base + latent-decoder tracker (keeps the mimic GOAL).

        Runs :class:`FlowBaseLatentDecoderModel`'s deterministic deploy path: sample the flow base
        ``a_p = flow.sample(proprio, initial_noise)``, encode the goal to the latent ``z = mu`` (eval
        => no reparam), then decode ``mean_action = decoder(a_p, z)``. The goal encoder is a deployed
        component here (not privileged), so proprio + goal are both obs; ``initial_noise`` is threaded
        as a passthrough. Force behaviour is driven by the goal (task_mode + hand_force_cmd_obs) and,
        for EXERT, by the runner displacing the mimic reference (online x_priv IK) before the obs.
        """

        def __init__(self, model):
            super().__init__()
            self.model = model
            self.proprio_keys = list(model.proprio_keys)
            self.goal_keys = list(model.goal_keys)
            self.in_keys = list(dict.fromkeys(self.proprio_keys + self.goal_keys + ["initial_noise"]))
            self.out_keys = ["mean_action"]

        def forward(self, tensordict):
            proprio = torch.cat([tensordict[k] for k in self.proprio_keys], dim=-1)
            a_p = self.model.flow.sample(proprio, tensordict["initial_noise"])
            _mu, _logvar, z = self.model.encode(tensordict)  # z = mu in eval (reparameterize gated on training)
            tensordict["mean_action"] = self.model.decoder(a_p, z)
            return tensordict

    class _FlowPolicyModule(torch.nn.Module):
        """Deployable flow-prior student: proprio + base noise -> latent -> action.

        Runs ONLY :class:`FlowDistillModel.forward_inference`: sample the flow prior
        from the proprioception conditioning and an external ``initial_noise`` seed
        (a fixed per-episode N(0, I) vector the runtime supplies), then decode to the
        BeyondMimic-PD raw action (``mean_action``). The goal encoder + privileged
        mimic targets are never touched. ``initial_noise`` is a policy input but NOT an
        observation, so it is threaded through the pipeline as a passthrough.
        """

        def __init__(self, model):
            super().__init__()
            self.model = model
            self.in_keys = [*model.proprio_keys, "initial_noise"]
            self.out_keys = ["mean_action"]

        def forward(self, tensordict):
            proprio = torch.cat([tensordict[k] for k in self.model.proprio_keys], dim=-1)
            z = self.model.flow_prior.sample(proprio, tensordict["initial_noise"])
            action = self.model.decoder(proprio, z)
            tensordict["mean_action"] = action
            return tensordict

    class _ForceActionResidualPolicyModule(torch.nn.Module):
        """Deployable flow_prior_rl residual tracker: ``mean_action = a_base + da``.

        Runs the DETERMINISTIC inference path of :class:`ForceActionResidualModel`:
        the frozen encoder maps proprio + mimic goal to the mimic latent ``z_base``, the
        frozen flow samples the action base ``a_p`` from proprio + the external
        ``initial_noise`` seed, the frozen decoder produces the full tracker action
        ``a_base = Decoder(a_p, z_base)``, and the trained PPO actor's MEAN output ``da``
        is added on top. The frozen module's weights come from the RL checkpoint's
        ``frozen.*`` submodule (identical to the flow_checkpoint it was built on).
        ``initial_noise`` is a policy input but NOT an observation -- it is threaded through
        the pipeline as a passthrough (like the FlowDistill branch).
        """

        def __init__(self, model):
            super().__init__()
            self.model = model
            self.proprio_keys = list(model.proprio_keys)
            self.goal_keys = list(model.goal_keys)
            # Union so the pipeline feeds the residual actor's obs AND the frozen encoder's
            # inputs; initial_noise is the extra passthrough (supplied by the runtime).
            self.in_keys = list(
                dict.fromkeys(
                    list(model._actor.in_keys) + self.proprio_keys + self.goal_keys + ["initial_noise"]  # noqa: SLF001
                )
            )
            self.out_keys = ["mean_action"]

        def forward(self, tensordict):
            proprio = torch.cat([tensordict[k] for k in self.proprio_keys], dim=-1)
            enc_in = torch.cat([tensordict[k] for k in self.proprio_keys + self.goal_keys], dim=-1)
            z_base, _ = self.model.frozen.encoder(enc_in)  # deterministic mimic latent (mu)
            a_p = self.model.frozen.flow.sample(proprio, tensordict["initial_noise"])
            a_base = self.model.frozen.decoder(a_p, z_base)  # full frozen tracker action (29-dof)
            tensordict = self.model._actor(tensordict)  # sets mean_action = residual mean (da)  # noqa: SLF001
            tensordict["mean_action"] = a_base + tensordict["mean_action"]
            return tensordict

    # Extra (non-observation) ONNX inputs threaded in as pipeline passthroughs.
    extra_input_keys: list[str] = []
    extra_input_tensors = []

    if is_flow_base_latent:
        # Build the FlowBaseLatentDecoderModel, materialise the deploy path (flow base + encoder +
        # decoder + their normalizers) with one dummy forward, then load weights. Unlike flow-distill,
        # the encoder IS deployed (goal kept), so encoder.* must be restored too.
        noise_dim = int(model_config.num_out)  # flow base noise dim == action dim
        ModelClass = get_class(model_config._target_)
        model = ModelClass(config=model_config)
        model.eval()
        with torch.no_grad():
            _td = mock_obs_td.clone()
            _proprio = torch.cat([_td[k] for k in model.proprio_keys], dim=-1)
            model.flow.materialize(_proprio)  # flow net + cond-normalizer buffers
            _ap = model.flow.sample(_proprio, torch.zeros(1, noise_dim))
            _mu, _lv, _z = model.encode(_td)  # encoder LazyLinear (mu/logvar heads)
            model.decoder(_ap, _z)  # decoder LazyLinear + norm
        missing, unexpected = model.load_state_dict(ckpt["model"], strict=False)
        deploy_missing = [k for k in missing if k.startswith(("flow.", "encoder.", "decoder."))]
        if deploy_missing:
            raise ValueError(f"FlowBaseLatentDecoder deploy path missing checkpoint params: {deploy_missing}")
        if missing:
            log.info(f"Ignored non-deployed params (e.g. aux_force probe): {missing}")
        if unexpected:
            log.info(f"Ignored unexpected checkpoint params: {unexpected}")
        model.eval()

        actor = _FlowBaseLatentPolicyModule(model)
        extra_input_keys = ["initial_noise"]
        extra_input_tensors = [torch.randn(1, noise_dim)]
        log.info(f"FlowBaseLatentDecoder in_keys:  {list(actor.in_keys)}")
        log.info(f"FlowBaseLatentDecoder out_keys: {list(actor.out_keys)}")
    elif is_flow_distill:
        # Build the FlowDistillModel, materialise ONLY the deployable path (decoder +
        # flow prior + their normalizers) with one dummy forward, then load weights.
        # The goal encoder is never materialised; load_state_dict(strict=False) still
        # restores its (unused) params via the LazyModuleMixin load hook.
        latent_dim = int(model_config.latent_dim)
        ModelClass = get_class(model_config._target_)
        model = ModelClass(config=model_config)
        model.eval()
        with torch.no_grad():
            _proprio = torch.cat([mock_obs_td[k] for k in model.proprio_keys], dim=-1)
            model.flow_prior.materialize(_proprio)  # net + cond_norm buffers
            _z = model.flow_prior.sample(_proprio, torch.zeros(1, latent_dim))
            model.decoder(_proprio, _z)  # decoder norm + mlp LazyLinear
        missing, unexpected = model.load_state_dict(ckpt["model"], strict=False)
        # Every deployable param (decoder.*, flow_prior.*) MUST be present; only the
        # privileged encoder.* (unused) may be reported missing (deferred lazy load).
        deploy_missing = [k for k in missing if k.startswith(("decoder.", "flow_prior."))]
        if deploy_missing:
            raise ValueError(f"Flow-prior deploy path missing checkpoint params: {deploy_missing}")
        if missing:
            log.info(f"Ignored non-deployed (encoder / privileged) params: {missing}")
        if unexpected:
            log.info(f"Ignored unexpected checkpoint params: {unexpected}")
        model.eval()

        actor = _FlowPolicyModule(model)
        extra_input_keys = ["initial_noise"]
        extra_input_tensors = [torch.randn(1, latent_dim)]
        log.info(f"Flow-prior student in_keys:  {list(actor.in_keys)}")
        log.info(f"Flow-prior student out_keys: {list(actor.out_keys)}")
    elif is_distillation:
        # Build the full DistillationModel, materialise the BLIND path (adaptation
        # module + teacher proprio-normalizer + teacher trunk) with one dummy
        # forward, then load the checkpoint. The privileged terrain encoder is never
        # materialised by the blind path; load_state_dict(strict=False) still
        # restores its weights via the LazyModuleMixin load hook (harmless -- the
        # deployed student never runs the encoder).
        ModelClass = get_class(model_config._target_)
        model = ModelClass(config=model_config)
        model.eval()
        with torch.no_grad():
            _td = mock_obs_td.clone()
            model.adaptation(_td)
            _z = _td[model.latent_key]
            _proprio = torch.cat([_td[k] for k in model.proprio_keys], dim=-1)
            _proprio_norm = model.teacher.norm(_proprio)
            # trunk_action routes to teacher.mlp (single-head) or teacher.trunk ->
            # policy_head (two-head), materializing the blind trunk either way.
            model.trunk_action(_proprio_norm, _z)
        missing, unexpected = model.load_state_dict(ckpt["model"], strict=False)
        # The blind deploy path (adaptation.* + teacher proprio-normalizer + trunk +
        # policy head) MUST be fully restored; only the non-deployed privileged
        # submodules (terrain encoder, and the two-head decoder head / recon-target
        # norm) may legitimately be absent from the blind path.
        _non_deployed = ("teacher.encoder", "teacher.decoder_head", "teacher.recon_target_norm")
        blind_missing = [k for k in missing if not k.startswith(_non_deployed)]
        if blind_missing:
            raise ValueError(f"Blind student path missing checkpoint params: {blind_missing}")
        if missing:
            log.info(f"Ignored non-deployed (privileged) params: {missing}")
        if unexpected:
            log.info(f"Ignored unexpected checkpoint params: {unexpected}")
        model.eval()

        actor = _StudentPolicyModule(model)
        log.info(f"Distillation student in_keys:  {list(actor.in_keys)}")
        log.info(f"Distillation student out_keys: {list(actor.out_keys)}")
    elif is_force_action_residual:
        # Reuse the model built at detection (its frozen module is already materialised +
        # loaded from the flow checkpoint). Materialise the residual actor's LazyLinear with
        # one dummy forward, then load the RL checkpoint over the whole model: _actor.* is the
        # trained residual, frozen.* are restored to the (identical) trained-time weights.
        model = far_model
        with torch.no_grad():
            model._actor(mock_obs_td.clone())  # materialise the residual actor's LazyLinear  # noqa: SLF001
        missing, unexpected = model.load_state_dict(ckpt["model"], strict=False)
        deploy_missing = [k for k in missing if k.startswith(("_actor.", "frozen."))]
        if deploy_missing:
            raise ValueError(f"flow_prior_rl deploy path missing checkpoint params: {deploy_missing}")
        if missing:
            log.info(f"Ignored non-deployed params: {missing}")
        if unexpected:
            log.info(f"Ignored unexpected checkpoint params: {unexpected}")
        model.eval()

        actor = _ForceActionResidualPolicyModule(model)
        extra_input_keys = ["initial_noise"]
        extra_input_tensors = [torch.randn(1, int(model.flow_noise_dim))]
        log.info(f"flow_prior_rl residual-tracker in_keys:  {list(actor.in_keys)}")
        log.info(f"flow_prior_rl residual-tracker out_keys: {list(actor.out_keys)}")
    else:
        ActorClass = get_class(model_config.actor._target_)
        actor = ActorClass(model_config.actor)
        # nn.LazyLinear needs one forward pass to materialise concrete layer shapes.
        actor.eval()
        # A plain actor (e.g. flow_prior_rl's PPO actor) may also consume a
        # non-observation passthrough input -- the flow base-noise seed initial_noise.
        # Supply a mock so the actor's LazyLinear sees the full concatenated width, and
        # thread it through as an ONNX passthrough (like the FlowDistill branch). Its
        # width is the agent's noise_dim (flow_prior_rl sets noise_dim == action dim).
        mock_actor_td = mock_obs_td.clone()
        if "initial_noise" in passthrough_present:
            noise_dim = int(getattr(agent_config, "noise_dim", num_dofs))
            noise_tensor = torch.randn(1, noise_dim)
            mock_actor_td["initial_noise"] = noise_tensor
            extra_input_keys = ["initial_noise"]
            extra_input_tensors = [noise_tensor]
            log.info(f"Non-obs passthrough input: initial_noise [noise_dim={noise_dim}]")
        with torch.no_grad():
            actor(mock_actor_td.clone())  # materialises LazyLinear layers

        log.info(
            "LazyLinear materialised with actor obs: "
            + ", ".join(f"{k}={v.shape[-1]}" for k, v in mock_actor_td.items())
        )

        # Strip "_actor." prefix from checkpoint keys and load into actor.
        actor_state = {k[len("_actor.") :]: v for k, v in ckpt["model"].items() if k.startswith("_actor.")}
        actor.load_state_dict(actor_state)
        actor.eval()

        log.info(f"Actor in_keys:  {list(actor.in_keys)}")
        log.info(f"Actor out_keys: {list(actor.out_keys)}")

    # Verify policy obs keys are covered by our obs module. Extra (non-obs) inputs
    # such as the flow prior's ``initial_noise`` are supplied as passthroughs, not by
    # the observation module, so exclude them from the coverage check.
    uncovered = set(actor.in_keys) - set(obs_output_keys) - set(extra_input_keys)
    if uncovered:
        raise ValueError(
            f"Policy requires obs keys not produced by ObservationExportModule: "
            f"{uncovered}.  Check observation_components."
        )

    # ------------------------------------------------------------------
    # 7. Build ActionExportModule
    # ------------------------------------------------------------------
    action_module = ActionExportModule(env_config.action_config, device="cpu")
    action_module.eval()

    # ------------------------------------------------------------------
    # 8. Compose UnifiedPipelineModule
    # ------------------------------------------------------------------
    policy_module = actor
    if action_clamp is not None:
        policy_module = _ActionClampedPolicy(actor, "mean_action", action_clamp)
        log.info(
            f"Action clamp ENABLED at |a| <= {action_clamp}: under bm_pd_action, "
            f"|a| = 1.0 is exactly the per-joint effort limit (action_scale * stiffness), so this "
            f"bounds the commanded torque. Applied BEFORE the PD transform, so `actions` and "
            f"`joint_pos_targets` stay consistent."
        )
    unified = UnifiedPipelineModule(
        observation_module=obs_module,
        policy_module=policy_module,
        action_module=action_module,
        policy_in_keys=list(actor.in_keys),
        policy_action_key="mean_action",
        passthrough_keys=extra_input_keys,
    )
    unified.cpu().eval()

    # ------------------------------------------------------------------
    # 9. Collect sample inputs and verify forward pass
    # ------------------------------------------------------------------
    # UnifiedPipelineModule.forward consumes the observation-context tensors first,
    # then any passthrough tensors (here: initial_noise). Keep that ordering.
    all_input_keys = list(obs_input_keys) + list(extra_input_keys)
    sample_inputs = [_resolve_attr_path(k, mock) for k in obs_input_keys] + list(extra_input_tensors)
    input_shapes = {k: list(v.shape) for k, v in zip(all_input_keys, sample_inputs, strict=False)}

    with torch.no_grad():
        actions, pd_targets, stiffness_t, damping_t = unified(*sample_inputs)

    log.info(f"Forward pass OK: actions={list(actions.shape)}, " f"pd_targets={list(pd_targets.shape)}")

    # ------------------------------------------------------------------
    # 10. Export to ONNX
    # ------------------------------------------------------------------
    def _sanitize(name: str) -> str:
        return name.replace(".", "_").replace("[", "_").replace("]", "_")

    onnx_input_names = [_sanitize(k) for k in all_input_keys]
    onnx_output_names = ["actions", "joint_pos_targets", "stiffness_targets", "damping_targets"]

    onnx_path = output_path / "unified_pipeline.onnx"
    log.info(f"Exporting ONNX to {onnx_path} ...")
    torch.onnx.export(
        unified,
        tuple(sample_inputs),
        str(onnx_path),
        input_names=onnx_input_names,
        output_names=onnx_output_names,
        opset_version=17,
        do_constant_folding=True,
        dynamic_axes={
            **{name: {0: "batch_size"} for name in onnx_input_names},
            **{name: {0: "batch_size"} for name in onnx_output_names},
        },
        dynamo=False,
    )
    log.info(f"ONNX exported -> {onnx_path}")

    # ------------------------------------------------------------------
    # 11. Read back actual ONNX names (ONNX may rename inputs)
    # ------------------------------------------------------------------
    # Use the `onnx` package (not onnxruntime) so the YAML deployment contract can
    # be built even in envs where onnxruntime has no Python bindings (e.g. the
    # C++-only BRACE-channel build used for RoboJuDo deploy). Exclude graph
    # initializers so this matches onnxruntime's runtime input list.
    import onnx as _onnx

    _onnx_model = _onnx.load(str(onnx_path))
    _init_names = {init.name for init in _onnx_model.graph.initializer}
    actual_in_names = [i.name for i in _onnx_model.graph.input if i.name not in _init_names]
    actual_out_names = [o.name for o in _onnx_model.graph.output]

    # Build onnx_name -> semantic_key mapping
    sanitized_to_key = {_sanitize(k): k for k in all_input_keys}
    onnx_name_to_key: dict[str, str] = {}
    for onnx_name in actual_in_names:
        base = onnx_name
        for suffix in (".1", ".2", ".3", "_1", "_2", "_3"):
            if base.endswith(suffix):
                base = base[: -len(suffix)]
                break
        if base in sanitized_to_key:
            onnx_name_to_key[onnx_name] = sanitized_to_key[base]
        elif onnx_name in sanitized_to_key:
            onnx_name_to_key[onnx_name] = sanitized_to_key[onnx_name]
        else:
            log.warning(f"Cannot map ONNX input '{onnx_name}' to a semantic key")

    # ------------------------------------------------------------------
    # 12. Validate with onnxruntime (best-effort)
    # ------------------------------------------------------------------
    # Optional numerical check. Skipped gracefully when onnxruntime has no Python
    # bindings; the ONNX model + YAML contract are already written either way.
    if validate:
        try:
            import onnxruntime as ort
        except ImportError as error:
            raise RuntimeError("onnxruntime is required for validated export; install the export extra") from error
        else:
            import numpy as np

            log.info("Validating with onnxruntime ...")
            session = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
            key_to_tensor = {k: t for k, t in zip(all_input_keys, sample_inputs, strict=False)}
            ort_inputs = {
                name: key_to_tensor[onnx_name_to_key[name]].detach().numpy()
                for name in actual_in_names
                if name in onnx_name_to_key
            }
            ort_outputs = session.run(actual_out_names, ort_inputs)

            pytorch_outputs = [
                actions.detach().numpy(),
                pd_targets.detach().numpy(),
                stiffness_t.detach().numpy(),
                damping_t.detach().numpy(),
            ]
            for i, (name, pt_out) in enumerate(zip(onnx_output_names, pytorch_outputs, strict=False)):
                diff = np.abs(ort_outputs[i] - pt_out).max()
                status = "OK" if diff < 1e-4 else "WARN"
                log.info(f"  {status}  {name}: max_diff = {diff:.2e}")
                if not np.isfinite(diff) or diff >= 1e-4:
                    raise RuntimeError(f"ONNX parity failed for {name}: {diff}")
            log.info("Validation complete")

    # ------------------------------------------------------------------
    # 13. Build and write rich YAML metadata
    # ------------------------------------------------------------------
    stiffness_vals = [float(robot_config.control.control_info[j].stiffness) for j in joint_names]
    damping_vals = [float(robot_config.control.control_info[j].damping) for j in joint_names]

    # Effort (torque) limits (if available). The ControlInfo field is ``effort_limit`` -- reading
    # ``.effort`` here silently fell to None (AttributeError), so the deploy contract carried no
    # torque limits and the runner applied none (Unitree driver defaults). This drops the trained
    # per-joint torque clamp -- including hw-tuned bumps (e.g. wrist 4010 effort 5 -> 8 N.m) -- so
    # read the correct field. (float(None) would raise TypeError, not caught below, so guard it.)
    effort_limits = None
    try:
        effort_limits = [float(robot_config.control.control_info[j].effort_limit) for j in joint_names]
    except (AttributeError, KeyError, TypeError):
        effort_limits = None

    mjcf_path = robot_config.asset.asset_file_name

    # Control type detection
    control_type = "BUILT_IN_PD"
    action_cfg = env_config.action_config
    if hasattr(action_cfg, "_target_"):
        control_type = action_cfg._target_.rsplit(".", 1)[-1]

    flow_meta = None
    if is_flow_distill:
        fp = model_config.flow_prior
        flow_meta = {
            "latent_dim": int(model_config.latent_dim),
            "num_sample_steps": int(getattr(fp, "num_sample_steps", 4)),
            "mode": str(getattr(fp, "mode", "flow")),
        }

    yaml_content = _build_yaml(
        onnx_in_names=actual_in_names,
        onnx_out_names=actual_out_names,
        onnx_name_to_key=onnx_name_to_key,
        input_shapes=input_shapes,
        obs_input_keys=obs_input_keys,
        actor_obs_configs=actor_obs_configs,
        joint_names=joint_names,
        body_names=body_names,
        stiffness=stiffness_vals,
        damping=damping_vals,
        effort_limits=effort_limits,
        pd_target_max_accel=pd_target_max_accel,
        anchor_body_name=anchor_body_name,
        anchor_body_index=anchor_body_index,
        root_body_index=root_body_index,
        num_bodies=num_bodies,
        num_dofs=num_dofs,
        mjcf_path=mjcf_path,
        control_dt=control_dt,
        physics_dt=physics_dt,
        decimation=decimation,
        future_step_indices=future_step_indices,
        checkpoint=str(checkpoint_path),
        control_type=control_type,
        is_distillation=is_distillation,
        # The depth of the state/action history the RUNTIME must buffer, which is the deepest
        # history any actor obs declares -- NOT a property of the distillation branch. Reporting 1
        # for everything else was only ever harmless because the non-distillation exports of the day
        # had single-step histories; a flow-base-latent student on the dedicated 25-frame
        # proprio_history/action_history pair declares 25, and a consumer that sizes its ring buffer
        # from this field (robojudo steering_policy / flow_prior_policy) would build a 1-frame buffer
        # against a 25-frame ONNX input. `history_steps` is already resolved to
        # num_state_history_steps on the distillation branch, so that value is unchanged.
        history_len=history_steps,
        is_flow_distill=is_flow_distill,
        flow_meta=flow_meta,
    )

    if action_clamp is not None:
        # Publish the bound so a consumer can tell a clamped export from an unclamped one, and so a
        # deploy runner that applies its own limiter does not stack a second, tighter one on top.
        yaml_content.setdefault("_runtime", {})["action_clamp"] = float(action_clamp)

    yaml_path = output_path / "unified_pipeline.yaml"
    import yaml

    with open(yaml_path, "w") as f:
        yaml.dump(yaml_content, f, default_flow_style=None, sort_keys=False)
    log.info(f"YAML metadata -> {yaml_path}")

    return onnx_path


# ---------------------------------------------------------------------------
# YAML builder
# ---------------------------------------------------------------------------


def _build_yaml(
    *,
    onnx_in_names,
    onnx_out_names,
    onnx_name_to_key,
    input_shapes,
    obs_input_keys,
    actor_obs_configs,
    joint_names,
    body_names,
    stiffness,
    damping,
    effort_limits,
    pd_target_max_accel,
    anchor_body_name,
    anchor_body_index,
    root_body_index,
    num_bodies,
    num_dofs,
    mjcf_path,
    control_dt,
    physics_dt,
    decimation,
    future_step_indices,
    checkpoint,
    control_type,
    is_distillation=False,
    history_len=1,
    is_flow_distill=False,
    flow_meta=None,
) -> dict:
    """Build the rich YAML metadata dict."""

    # Build per-input descriptors with element names
    policy_inputs = []
    for onnx_name in onnx_in_names:
        key = onnx_name_to_key.get(onnx_name, onnx_name)
        shape = input_shapes.get(key, "unknown")
        entry: dict = {
            "name": onnx_name,
            "key": key,
            "shape": shape,
        }

        # Determine kind and element names
        if key == "initial_noise":
            # Flow-prior base-noise seed: NOT an observation. The runtime samples one
            # N(0, I) vector per episode (at reset) and holds it fixed across the
            # episode's control steps (see run_robojudo flow runner).
            entry["kind"] = "latent_noise"
            entry["note"] = "per-episode N(0,I) seed held fixed within an episode; reseeded on reset"
        elif "hand_force" in key and "cmd" in key:
            # Commanded per-hand force (the deploy-time force dial). Raw Newtons in the
            # torso-yaw frame; the ONNX applies the obs scale internally (feed pre-scale).
            # Shape [batch, T, H, 3] when history is on (T=obs_history_steps, newest-first);
            # F_cmd is constant so the runtime tiles the dial across the T frames.
            entry["kind"] = "hand_force_cmd"
            entry["note"] = (
                "commanded per-hand force history [newest..oldest]x[left,right]x[fx,fy,fz], "
                "torso-yaw frame, Newtons (pre-scale); F_cmd constant -> tile the dial across frames"
            )
        elif "hand_force" in key and "meas" in key:
            # Measured per-hand force. On hardware this is the MCC Jacobian-transpose
            # wrench estimate (rotated into the torso-yaw frame); 0 when unavailable.
            # Shape [batch, T, H, 3] when history is on (newest-first rolling buffer).
            entry["kind"] = "hand_force_meas"
            entry["note"] = (
                "measured per-hand force history [newest..oldest] from MCC wrench estimate, "
                "torso-yaw frame, Newtons (pre-scale); roll a newest-first buffer of the MCC estimate"
            )
        elif "dof_pos" in key and "future" not in key:
            entry["kind"] = "joint_pos"
            entry["element_names"] = [joint_names]
        elif "dof_vel" in key and "future" not in key:
            entry["kind"] = "joint_vel"
            entry["element_names"] = [joint_names]
        elif "anchor_rot" in key and "future" not in key and "mimic" not in key:
            entry["kind"] = "anchor_rot"
            entry["element_names"] = [["x", "y", "z", "w"]]
        elif "root_local_ang_vel" in key:
            entry["kind"] = "local_root_ang_vel"
        elif "processed_actions" in key or "historical" in key:
            entry["kind"] = "last_actions"
            # The ONNX output key this feeds back from
            entry["output_key"] = "robot_action"
        elif "mimic" in key and "anchor_rot" in key:
            entry["kind"] = "reference_motion_body_rot"
            entry["future_steps"] = len(future_step_indices)
            entry["element_names"] = [[anchor_body_name], ["x", "y", "z", "w"]]
        elif "mimic" in key and "dof_pos" in key:
            entry["kind"] = "reference_motion_joint_pos"
            entry["future_steps"] = len(future_step_indices)
            entry["element_names"] = [joint_names]
        elif "mimic" in key and "dof_vel" in key:
            entry["kind"] = "reference_motion_joint_vel"
            entry["future_steps"] = len(future_step_indices)
            entry["element_names"] = [joint_names]

        policy_inputs.append(entry)

    # Build output descriptors
    policy_outputs = [
        {"name": "actions", "kind": "actions", "key": "actions", "shape": [1, num_dofs]},
        {
            "name": "joint_pos_targets",
            "kind": "joint_pos_targets",
            "key": "joint_pos_targets",
            "shape": [1, num_dofs],
            "joint_names": joint_names,
        },
        {
            "name": "stiffness_targets",
            "kind": "stiffness_targets",
            "key": "stiffness_targets",
            "shape": [1, num_dofs],
            "joint_names": joint_names,
        },
        {
            "name": "damping_targets",
            "kind": "damping_targets",
            "key": "damping_targets",
            "shape": [1, num_dofs],
            "joint_names": joint_names,
        },
    ]

    # Passthrough keys: obs_input_keys that aren't ONNX inputs
    # (resolved to constants during tracing)
    passthrough_keys = [k for k in obs_input_keys if k not in onnx_name_to_key.values()]

    content = {
        "type": "unified_pipeline",
        "dt": control_dt,
        "joint_names": joint_names,
        "body_names": body_names,
        "default_joint_stiffness": stiffness,
        "default_joint_damping": damping,
        "policy_inputs": policy_inputs,
        "policy_outputs": policy_outputs,
        "_runtime": {
            "onnx_in_names": onnx_in_names,
            "onnx_out_names": onnx_out_names,
            "onnx_name_to_in_key": onnx_name_to_key,
            "passthrough_keys": passthrough_keys,
            "obs_context_keys": obs_input_keys,
            # RMA-student deploy: the runtime must feed T-frame raw state/action
            # histories (newest-first, current frame excluded) for the ``historical.*``
            # ONNX inputs. history_len == 1 for plain (non-distillation) policies.
            "is_distillation": bool(is_distillation),
            "history_len": int(history_len),
            # Flow-prior deploy: the runtime must feed an ``initial_noise`` input
            # (latent_dim), sampled ~N(0,I) once per episode and held fixed across the
            # episode's control steps (reseeded on reset). No motion clip / command is
            # consumed -- the policy is driven by proprioception + this latent seed.
            "is_flow_distill": bool(is_flow_distill),
            "flow": flow_meta,
        },
        "policy_kind": "flow_prior" if is_flow_distill else ("distillation" if is_distillation else "actor"),
        "metadata": {
            "checkpoint": checkpoint,
            "control_type": control_type,
        },
        # Full deployment contract fields (for robojudo integration)
        "robot": {
            "mjcf_path": mjcf_path,
            "num_bodies": num_bodies,
            "num_dofs": num_dofs,
            "anchor_body_name": anchor_body_name,
            "anchor_body_index": anchor_body_index,
            "root_body_name": body_names[root_body_index],
            "root_body_index": root_body_index,
            "body_names": body_names,
            "joint_names": joint_names,
        },
        "control": {
            "stiffness": stiffness,
            "damping": damping,
            "effort_limits": effort_limits,
            "pd_target_max_accel": pd_target_max_accel,
            "action_ema_alpha": 1.0,
        },
        "timing": {
            "control_dt": control_dt,
            "physics_dt": physics_dt,
            "decimation": decimation,
        },
        "motion": {
            "future_step_indices": future_step_indices,
            "future_dt_seconds": [round(s * control_dt, 6) for s in future_step_indices],
        },
    }
    return content


# ---------------------------------------------------------------------------
# Attribute path resolver
# ---------------------------------------------------------------------------


def _resolve_attr_path(path: str, obj):
    """Resolve a dotted attribute path on *obj*, e.g. ``"current.dof_pos"``."""
    for attr in path.split("."):
        obj = getattr(obj, attr)
    return obj


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def _parse_args():
    p = argparse.ArgumentParser(
        description="Export a BeyondMimic tracker policy to ONNX",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument(
        "--checkpoint",
        required=True,
        help="Path to checkpoint file (e.g. exps/my_exp/last.ckpt)",
    )
    p.add_argument(
        "--output",
        default=None,
        help="Output directory (default: <checkpoint_dir>/compiled_models/)",
    )
    p.add_argument(
        "--no-validate",
        action="store_true",
        default=False,
        help="Skip onnxruntime validation after export",
    )
    p.add_argument(
        "--action-clamp",
        type=float,
        default=None,
        help=(
            "Bound |action| to this value inside the exported graph (e.g. 1.0). Under bm_pd_action "
            "the scale is effort_limit/stiffness, so 1.0 is exactly the per-joint effort limit and "
            "anything above it commands a torque the actuator can only answer by saturating. Off by "
            "default so existing exports are unchanged."
        ),
    )
    p.add_argument(
        "--flow-checkpoint",
        default=None,
        help="Frozen flow_base_latent_decoder last.ckpt for flow_prior_rl "
        "(ForceActionResidualModel) exports. Overrides the usually-stale baked "
        "model.flow_checkpoint; its dir must also hold resolved_configs_inference.pt. "
        "e.g. /path/to/checkpoints/g1_flow_enc/last.ckpt. Ignored for other policies.",
    )
    return p.parse_args()


if __name__ == "__main__":
    args = _parse_args()

    out = args.output
    if out is None:
        out = str(Path(args.checkpoint).parent / "compiled_models")

    onnx_file = export_tracker(
        checkpoint=args.checkpoint,
        output_dir=out,
        validate=not args.no_validate,
        flow_checkpoint=args.flow_checkpoint,
        action_clamp=args.action_clamp,
    )
    log.info(f"\nDone!  Model exported to: {onnx_file}")
    log.info(f"YAML sidecar: {onnx_file.with_suffix('.yaml')}")
