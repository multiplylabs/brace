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
"""Distill terrain exertion and compensation teachers into one flow student.

The student shares the exertion reference adaptation, switches task mode, and
queries both frozen rich_obs actors directly during DAgger. Its 25-frame history
provides eight-frame slices to each teacher. Configuration and environment
variables are described in docs/training.md and configs/brace.json."""

import argparse
import os
from pathlib import Path
from typing import List, Optional

from protomotions.components.motion_lib import MotionLibConfig
from protomotions.components.scene_lib import SceneLibConfig
from protomotions.components.terrains.config import TerrainConfig
from protomotions.envs.base_env.config import EnvConfig
from protomotions.robot_configs.base import RobotConfig
from protomotions.simulator.base_simulator.config import SimulatorConfig

from experiments.terrain_mimic import mlp_bm_wrench_terrain_xprivgoal_2head_stockgains as _texert
from experiments.terrain_mimic import mlp_bm_wrenchcomp_terrain_rma_2head_richobs_stockgains as _tcomp
from experiments.terrain_mimic import mlp_bm_force_terrain_xprivgoal_2head_stockgains as _terrain_force
from experiments.force_cntrl import mlp_bm_force_xprivgoal_direct_stockgains as _flat
from experiments.force_cntrl import mlp_bm_wrench_xprivgoal_direct_stockgains as _wexert
from experiments.force_comp import mlp_bm_forcecomp_richobs_stockgains as _flatcomp
from experiments.force_comp import mlp_bm_wrenchcomp_richobs_stockgains as _wcomp


# The two TERRAIN wrench teacher recipes. The exertion one supplies the env this student trains in
# (conformed reference + x_priv_FT goal + both exertion channels + the terrain extrinsics); the
# compensation one supplies the adversary branch and its two privileged wrench observations. Loading
# them is also what keeps every envelope, scale and IK retune single-sourced in the teachers' own files.


# --- observation keys -------------------------------------------------------------------------
# Terrain extrinsics. ``terrain`` (the heightmap scan) is auto-exposed by the env when a terrain config
# is present -- it is not a registered observation component, so it needs no wiring here, only naming.
_TERRAIN_SCAN = "terrain"
_PRIV_ROOT_HEIGHT = _terrain_force._PRIV_ROOT_HEIGHT
_PRIV_SLOPE_NORMAL = _terrain_force._PRIV_SLOPE_NORMAL
_RECON_TARGET = _terrain_force._RECON_TARGET
# Privileged adversarial wrench -- the COMPENSATION teacher's encoder inputs, not the student's.
_FORCE_EXT = _tcomp._FORCE_OBS
_TORQUE_EXT = _tcomp._TORQUE_OBS
# Deployable Cartesian goal the exertion teacher's trunk carries and the compensation teacher's does not.
_KEYPOINT_GOAL_KEY = _flat._KEYPOINT_GOAL_KEY

# Trunk (normalized, deployable) input set, in the teachers' order. Both frozen trunks were fit on this
# concat; the exertion teacher appends the keypoint goal to it.
_DEPLOY_KEYS = (
    "noisy_reduced_coords_obs",
    "noisy_mimic_reduced_coords_target_poses",
    "historical_previous_processed_actions",
    "noisy_historical_reduced_coords_obs",
)
# Extrinsics (unnormalized, encoder) input sets, in the teachers' order. ORDER IS THE TRAINED CONTRACT.
_EXERT_EXTRINSICS = (_TERRAIN_SCAN, _PRIV_ROOT_HEIGHT, _PRIV_SLOPE_NORMAL)
_COMP_EXTRINSICS = (_TERRAIN_SCAN, _PRIV_ROOT_HEIGHT, _FORCE_EXT, _TORQUE_EXT)

# Frozen two-head architecture. The TRUNK and HEADS are shared by both checkpoints; the ENCODER is NOT
# -- the compensation teacher widens it under load (WRENCHCOMP_LATENT_DIM / WRENCHCOMP_ENCODER_UNITS in
# its own recipe), so the two sides can disagree and a single shared constant silently pins the wrong
# geometry for one of them. ``MimicTeacher`` loads strict=True, so that surfaces as a shape mismatch on
# ``_actor.mu.encoder.*`` at teacher-load time. Read each side off its own
# ``resolved_configs_inference.yaml`` and set the two env vars below when a teacher is re-trained wider.
# ``recon_out_dim`` is derived from the robot instead, since it is K non-anchor bodies x 6 and would
# silently drift if pinned.
_TRUNK_UNITS, _TRUNK_LAYERS = 1024, 4
_HEAD_UNITS, _HEAD_LAYERS = 512, 2
_EXERT_ENCODER_UNITS = (256, 128)
_EXERT_LATENT_DIM = 16
# Compensation teacher defaults to the WIDENED encoder its recipe now ships (latent 24, hidden 384/192).
_COMP_ENCODER_UNITS = tuple(int(u) for u in os.environ.get("COMP_TEACHER_ENCODER_UNITS", "384,192").split(","))
_COMP_LATENT_DIM = int(os.environ.get("COMP_TEACHER_LATENT_DIM", "24"))
_MU_KEY = "actor_trunk_out"
_RECON_OUT_KEY = "x_priv_hat"

# Block C (deployable) -- the operator's runtime switch plus the two EFFECTIVE wrench commands.
_OBS_TASK_MODE = "task_mode"
_OBS_FORCE_CMD = "hand_force_cmd_obs"
_OBS_TORQUE_CMD = "hand_torque_cmd_obs"
# Training-only channels: the force-space BC metric and the six estimator targets that need registering.
_OBS_FORCE_ROW = "force_row_obs"
_OBS_WRENCH_PRIV = "wrench_priv_obs"
_OBS_TORQUE_PRIV = "torque_priv_obs"
_OBS_HAND_POS = "hand_pos_local_obs"
_OBS_ROOT_VEL = "root_lin_vel_obs"
_TRAINING_ONLY_OBS = (
    _OBS_FORCE_ROW,
    _OBS_WRENCH_PRIV,
    _OBS_TORQUE_PRIV,
    _OBS_HAND_POS,
    _OBS_ROOT_VEL,
)

# Obs the teachers' recipes register that NOTHING here reads: L2C2 clean partners (no L2C2), critic
# inputs (no critic), and the teachers' decoder-head LABEL (the head is evaluated and its output
# discarded; the label is only consumed by the PPO loss). Note what is deliberately ABSENT from this
# list: hand_force_ext / hand_torque_ext, which the flat dual strips as "critic-only" and which are
# ENCODER inputs here -- stripping them would feed the compensation teacher zeros on every env.
_STRIP_OBS_KEYS = (
    "clean_reduced_coords_obs",
    "clean_mimic_reduced_coords_target_poses",
    "clean_historical_reduced_coords_obs",
    "max_coords_obs",
    "mimic_max_coords_target_poses",
    _RECON_TARGET,
    "priv_arm_pos",
    "k_v_obs",
    "c_v_obs",
    "hand_force_cmd",
    "hand_force_meas",
    "hand_torque_cmd",
    "hand_torque_meas",
)

# --- scales -----------------------------------------------------------------------------------
# Single-sourced from the COMPENSATION teacher, whose ENCODER consumes these channels at exactly these
# scales -- so a newton means the same number in the student's estimator target and in the teacher's
# privileged input. Deliberately not the exertion teacher's 0.2 N.m scale, which was sized to its own
# 2.5 N.m ceiling rather than to the 4 N.m adversarial one.
FORCE_OBS_SCALE = _flatcomp.FORCE_OBS_SCALE  # 0.02: 25 N -> 0.5
TORQUE_OBS_SCALE = _wcomp.TORQUE_OBS_SCALE  # 0.1:  4 N.m -> 0.4
HAND_POS_SCALE = 1.0  # m; already O(0.1-0.6)
ROOT_VEL_SCALE = 1.0  # m/s; already O(1)
FORCE_NORM = _flat.MAX_FORCE  # N; the exertion envelope, so the force-space BC residual is O(1)

NUM_HANDS = 2
MODE_EXERT = 0
MODE_COMP = 1

# --- estimator targets: (context key, dimension, loss weight) ----------------------------------
_AUX_KEYS = (_OBS_HAND_POS, _OBS_ROOT_VEL, _OBS_WRENCH_PRIV, _OBS_TORQUE_PRIV, _PRIV_ROOT_HEIGHT, _PRIV_SLOPE_NORMAL)
_AUX_DIMS = (NUM_HANDS * 3, 3, NUM_HANDS * 3, NUM_HANDS * 3, 1, 3)  # 6 + 3 + 6 + 6 + 1 + 3 = 25
_AUX_WEIGHTS = (0.2, 0.2, 1.0, 1.0, 0.2, 0.5)

# --- history --------------------------------------------------------------------------------------
# TRUNK_HISTORY_STEPS is the FROZEN contract baked into both teacher trunks and must not move. HISTORY_LEN
# is the student's window and the state-buffer depth; at 8 the two coincide and the dedicated history
# components are not registered at all.
TRUNK_HISTORY_STEPS = 8
HISTORY_LEN = int(os.environ.get("DUAL_HISTORY_LEN", "25"))
assert HISTORY_LEN >= TRUNK_HISTORY_STEPS, (
    f"DUAL_HISTORY_LEN={HISTORY_LEN} is shorter than the teachers' trunk history ({TRUNK_HISTORY_STEPS}); "
    "the frozen trunks would shape-mismatch their checkpoints."
)
DEEP_HISTORY = HISTORY_LEN > TRUNK_HISTORY_STEPS
_OBS_PROPRIO_HISTORY = "proprio_history"
_OBS_ACTION_HISTORY = "action_history"

# --- knobs ------------------------------------------------------------------------------------
EXERT_PROB = float(os.environ.get("DUAL_EXERT_PROB", "0.5"))
TOGGLE_PROB = float(os.environ.get("DUAL_TOGGLE_PROB", "0.25"))
W_FORCE = float(os.environ.get("DUAL_W_FORCE", "0.5"))
# Raised over the wrench dual's 0.3: the head now carries 25 dims across SIX targets, two of which are
# the terrain supervision that replaces the deleted RMA stage.
W_AUX = float(os.environ.get("DUAL_W_AUX", "0.35"))
# Raised over the wrench dual's 112: the bottleneck now has to carry terrain as well as goal, mode,
# wrench command and inferred load. Training-only compute -- the encoder is not exported.
LATENT_DIM = int(os.environ.get("DUAL_LATENT_DIM", "128"))
BC_ARM_EMPHASIS = os.environ.get("DUAL_BC_ARM_EMPHASIS", "0").strip().lower() in ("1", "true", "yes")
ARM_WAIST_BC_WEIGHT = float(os.environ.get("DUAL_BC_ARM_WEIGHT", "3.0"))
_ARM_WAIST_KEYS = ("shoulder", "elbow", "wrist", "waist", "torso")


def _resolve_checkpoint(var: str) -> Optional[str]:
    """Resolve a teacher checkpoint env var (absolute, or relative to bundle root / PM_ASSET_ROOT)."""
    raw = os.environ.get(var)
    if not raw or os.path.isabs(raw):
        return raw
    bundle_root = Path(__file__).resolve().parents[2]
    candidate = bundle_root / raw
    if candidate.is_file():
        return str(candidate)
    pm_asset_root = os.environ.get("PM_ASSET_ROOT")
    if pm_asset_root:
        pm_candidate = Path(pm_asset_root) / raw
        if pm_candidate.is_file():
            return str(pm_candidate)
    return raw


def _controlled_non_hand_dof_names(robot_cfg: RobotConfig) -> List[str]:
    return [name for name in robot_cfg.kinematic_info.dof_names if "_hand_" not in name]


def _recon_out_dim(robot_cfg: RobotConfig) -> int:
    """Teacher decoder-head width: K non-anchor bodies x 6 (3 pos + 3 exp-map orientation)."""
    body_names = robot_cfg.kinematic_info.body_names
    return (len(body_names) - 1) * 6


# ---------------------------------------------------------------------------
# Pass-throughs -- terrain distribution (flat + smooth slopes), scene, motion and robot+sim straight
# from the terrain wrench EXERTION chain. The robot+sim pass-through is load-bearing: it runs before
# env_config, so make_bm_pd_action_config bakes the STOCK action_scale = effort/kp that BOTH frozen
# teachers' action labels are calibrated for.
# ---------------------------------------------------------------------------
terrain_config = _texert.terrain_config
scene_lib_config = _texert.scene_lib_config
motion_lib_config = _texert.motion_lib_config


def configure_robot_and_simulator(robot_cfg: RobotConfig, simulator_cfg: SimulatorConfig, args: argparse.Namespace):
    _texert.configure_robot_and_simulator(robot_cfg, simulator_cfg, args)


# ---------------------------------------------------------------------------
# Environment
# ---------------------------------------------------------------------------
def _reduced_coords_history(use_noisy: bool, history_steps):
    """``historical_reduced_coords_obs_factory`` with an explicit ``history_steps`` slice.

    The stock factory always emits the FULL ``num_state_history_steps`` buffer, so once the buffer is
    deepened to 25 the trunks' own O1 has to be re-pinned to the most-recent 8 or both frozen 1320-dim
    trunks shape-mismatch their checkpoints. ``history_steps=None`` feeds the student the full window.
    Same helper as the RMA student's, for the same reason.
    """
    from protomotions.envs.context_views import EnvContext
    from protomotions.envs.mdp_component import MdpComponent
    from protomotions.envs.obs import compute_historical_reduced_coords_from_state

    hist = EnvContext.noisy_historical if use_noisy else EnvContext.historical
    return MdpComponent(
        compute_func=compute_historical_reduced_coords_from_state,
        dynamic_vars={
            "historical_dof_pos": hist.dof_pos,
            "historical_dof_vel": hist.dof_vel,
            "historical_root_rot": hist.root_rot,
            "historical_root_local_ang_vel": hist.root_local_ang_vel,
            "historical_anchor_rot": hist.anchor_rot,
        },
        static_params={"w_last": True, "history_steps": history_steps},
    )


def _install_deep_history(cfg: EnvConfig, use_noisy: bool) -> None:
    """Deepen the state buffer to ``HISTORY_LEN`` and add the student's dedicated histories.

    Idempotent, and applied on BOTH the training and the inference path -- these keys are in the
    student's ``proprio_keys``, so they are part of the exported contract. No-op at ``HISTORY_LEN == 8``,
    where the student simply shares the trunks' own O1/O5.
    """
    from protomotions.envs.component_factories import previous_actions_factory

    if not DEEP_HISTORY:
        return
    cfg.num_state_history_steps = HISTORY_LEN
    # Re-pin the TEACHERS' O1 to the most-recent 8 frames. O5
    # (historical_previous_processed_actions) already carries an explicit history_steps=8 from the
    # terrain chain, so it survives the deeper buffer untouched.
    cfg.observation_components["noisy_historical_reduced_coords_obs"] = _reduced_coords_history(
        use_noisy=use_noisy, history_steps=TRUNK_HISTORY_STEPS
    )
    cfg.observation_components[_OBS_PROPRIO_HISTORY] = _reduced_coords_history(use_noisy=use_noisy, history_steps=None)
    cfg.observation_components[_OBS_ACTION_HISTORY] = previous_actions_factory(
        history_steps=HISTORY_LEN, processed=True
    )


def _add_task_block(cfg: EnvConfig, fixed_mode: Optional[str]) -> None:
    """Add the compensation branch, its privileged wrench obs, the mode sharder, and block C.

    ``_install_disturbance`` / ``_add_wrench_obs`` come from the COMPENSATION teacher's own recipe, so
    the FALCON envelope, the moment channel, the application-point lever term and both encoder scales
    stay single-sourced there. The mode sharder is added LAST so its ``step()`` gathers channels the two
    force components have already written this step -- gating correctness does not depend on the
    ordering (the gates are shared tensors mutated in place), only the freshness of the gathered values.
    """
    from protomotions.envs.mdp_component import MdpComponent
    from tasks.force_dual.context import TaskMode
    from tasks.force_dual.control import TaskModeControlConfig
    from tasks.force_dual.obs import (
        compute_force_cmd_obs,
        compute_force_row_obs,
        compute_hand_pos_local_obs,
        compute_root_lin_vel_obs,
        compute_task_mode_obs,
        compute_wrench_priv_obs,
    )

    _tcomp._install_disturbance(cfg)
    _tcomp._add_wrench_obs(cfg)

    cfg.control_components[_OBS_TASK_MODE] = TaskModeControlConfig(
        exert_prob=EXERT_PROB,
        toggle_prob=TOGGLE_PROB if fixed_mode is None else 0.0,
        fixed_mode=fixed_mode,
    )

    # --- Block C: deployable, 14 dims, encoder-only. Both commands are EFFECTIVE (post the COMBINED
    #     min-ratio effort cap), which matters more for the wrench than for force alone: the two
    #     channels share ONE joint-effort budget, so a hand carrying both is cut below either cone.
    cfg.observation_components[_OBS_TASK_MODE] = MdpComponent(
        compute_func=compute_task_mode_obs,
        dynamic_vars={"mode_onehot": TaskMode.mode_onehot},
    )
    cfg.observation_components[_OBS_FORCE_CMD] = MdpComponent(
        compute_func=compute_force_cmd_obs,
        dynamic_vars={"force_cmd_eff": TaskMode.force_cmd_eff},
        static_params={"scale": FORCE_OBS_SCALE},
    )
    cfg.observation_components[_OBS_TORQUE_CMD] = MdpComponent(
        compute_func=compute_force_cmd_obs,
        dynamic_vars={"force_cmd_eff": TaskMode.torque_cmd_eff},
        static_params={"scale": TORQUE_OBS_SCALE},
    )

    # --- Training-only: the force-space BC metric and the four estimator targets that are not already
    #     registered by the terrain chain (priv_root_height / priv_slope_normal are). None of these ever
    #     enters proprio_keys/goal_keys, so the exporter drops them.
    cfg.observation_components[_OBS_FORCE_ROW] = MdpComponent(
        compute_func=compute_force_row_obs,
        dynamic_vars={"force_row": TaskMode.force_row},
    )
    cfg.observation_components[_OBS_WRENCH_PRIV] = MdpComponent(
        compute_func=compute_wrench_priv_obs,
        dynamic_vars={"wrench_priv": TaskMode.wrench_priv},
        static_params={"scale": FORCE_OBS_SCALE},
    )
    cfg.observation_components[_OBS_TORQUE_PRIV] = MdpComponent(
        compute_func=compute_wrench_priv_obs,
        dynamic_vars={"wrench_priv": TaskMode.torque_priv},
        static_params={"scale": TORQUE_OBS_SCALE},
    )
    cfg.observation_components[_OBS_HAND_POS] = MdpComponent(
        compute_func=compute_hand_pos_local_obs,
        dynamic_vars={"hand_pos_local": TaskMode.hand_pos_local},
        static_params={"scale": HAND_POS_SCALE},
    )
    cfg.observation_components[_OBS_ROOT_VEL] = MdpComponent(
        compute_func=compute_root_lin_vel_obs,
        dynamic_vars={"root_lin_vel": TaskMode.root_lin_vel},
        static_params={"scale": ROOT_VEL_SCALE},
    )


def _assert_teacher_inputs(cfg: EnvConfig) -> None:
    """Every key either teacher's trunk or encoder reads must survive the strip.

    ``terrain`` is excluded: it is auto-exposed rather than registered, so its absence here means
    nothing. A missing privileged key would not raise inside the teacher -- it would raise minutes into
    a cluster run, in ``MimicTeacher.act``, after the simulator has already started.
    """
    required = {
        *_DEPLOY_KEYS,
        _KEYPOINT_GOAL_KEY,
        _PRIV_ROOT_HEIGHT,
        _PRIV_SLOPE_NORMAL,
        _FORCE_EXT,
        _TORQUE_EXT,
    }
    missing = sorted(k for k in required if k not in cfg.observation_components)
    assert not missing, (
        f"teacher inputs {missing} are not registered in the student env. Both frozen teachers are "
        "queried on the SAME observation tensordict every step, so a key either of them reads -- "
        "trunk input or privileged extrinsic -- must be present even when the other teacher ignores it."
    )


def env_config(robot_cfg: RobotConfig, args: argparse.Namespace) -> EnvConfig:
    """Terrain wrench-exertion env (conformed reference, x_priv_FT goal, both exertion channels, the
    terrain extrinsics, rich obs) + the adversary branch + the mode sharder + block C + the estimator
    targets + the deep student history.

    Reward components are deliberately left alone: they are inert (a distillation agent has no reward
    term) and leaving them keeps this env byte-comparable to the exertion teacher's for debugging.
    Terminations DO matter -- they drive the compensation branch's survival-gated adaptive curriculum --
    and come through the same pass-through.
    """
    from protomotions.envs.action import make_bm_pd_action_config

    cfg = _texert.env_config(robot_cfg, args)
    for key in _STRIP_OBS_KEYS:
        cfg.observation_components.pop(key, None)
    _add_task_block(cfg, fixed_mode=None)
    _install_deep_history(cfg, use_noisy=True)
    _assert_teacher_inputs(cfg)

    # Rebuild the PD action config against the (stock-gain) robot config, matching every other
    # distillation recipe in this repo.
    cfg.action_config = make_bm_pd_action_config(robot_cfg)
    return cfg


# ---------------------------------------------------------------------------
# Agent -- flow base + latent encoder + decoder, DAgger-distilled from BOTH RMA teachers.
# ---------------------------------------------------------------------------
def _reconstruct_teacher_actor(
    robot_config: RobotConfig,
    extrinsics_keys,
    with_keypoint: bool,
    encoder_units=_EXERT_ENCODER_UNITS,
    latent_dim: int = _EXERT_LATENT_DIM,
):
    """Rebuild a frozen two-head RMA actor's mu-model byte-for-byte.

    ``MimicTeacher`` loads ``_actor.mu.*`` with ``strict=True``, so the encoder / trunk / policy head /
    decoder head / obs-normalizer / recon-target-normalizer must all match the checkpoint. Two things
    are easy to get wrong and both are silent until the load: the ORDER of ``in_keys`` (the trunk was
    fit on that concat) and the ORDER of ``extrinsics_keys`` (so was the encoder's first layer).
    """
    from protomotions.agents.common.config import MLPLayerConfig
    from tasks.common.two_head_extrinsics_track import TwoHeadExtrinsicsMLPConfig

    in_keys = list(_DEPLOY_KEYS)
    if with_keypoint:
        in_keys.append(_KEYPOINT_GOAL_KEY)
    return TwoHeadExtrinsicsMLPConfig(
        in_keys=in_keys,
        extrinsics_keys=list(extrinsics_keys),
        encoder_layers=[MLPLayerConfig(units=u, activation="elu") for u in encoder_units],
        extrinsics_latent_dim=latent_dim,
        normalize_obs=True,
        norm_clamp_value=5,
        out_keys=[_MU_KEY, _RECON_OUT_KEY],
        num_out=robot_config.number_of_actions,
        layers=[MLPLayerConfig(units=_TRUNK_UNITS, activation="relu") for _ in range(_TRUNK_LAYERS)],
        policy_head_layers=[MLPLayerConfig(units=_HEAD_UNITS, activation="relu") for _ in range(_HEAD_LAYERS)],
        decoder_head_layers=[MLPLayerConfig(units=_HEAD_UNITS, activation="relu") for _ in range(_HEAD_LAYERS)],
        recon_out_dim=_recon_out_dim(robot_config),
        recon_out_key=_RECON_OUT_KEY,
    )


def _bc_action_weights(robot_config: RobotConfig) -> List[float]:
    """Per-action-dim BC weights over the controlled (non-hand) DOFs: arm + waist up, legs at 1.0."""
    names = _controlled_non_hand_dof_names(robot_config)
    return [ARM_WAIST_BC_WEIGHT if any(k in n for k in _ARM_WAIST_KEYS) else 1.0 for n in names]


def agent_config(robot_config: RobotConfig, env_config: EnvConfig, args: argparse.Namespace):
    """Flow base + latent encoder + decoder, distilled from the two frozen two-head RMA teachers.

    The flow BASE stays mode-agnostic on purpose: exerting a wrench and resisting one are different
    actions from the same proprioception, which is exactly the bimodality a flow-matching base handles
    and a Gaussian one averages away. The mode flag, the two wrench commands and the goal all enter
    through the ENCODER instead.
    """
    from protomotions.agents.base_agent.config import OptimizerConfig
    from tasks.common.flow_base_latent_decoder import (
        FlowBaseLatentDecoderAgentConfig,
        FlowBaseLatentDecoderModelConfig,
    )
    from tasks.common.flow_prior import FlowPriorConfig
    from tasks.common.multi_teacher import TeacherSpec

    controlled_names = _controlled_non_hand_dof_names(robot_config)
    action_dim = len(controlled_names)

    # Deployable proprio -- conditions the flow base AND the encoder. The deep history IS the implicit
    # observer: it is the only channel through which terrain and load reach the student at all.
    if DEEP_HISTORY:
        proprio_keys = ["noisy_reduced_coords_obs", _OBS_ACTION_HISTORY, _OBS_PROPRIO_HISTORY]
    else:
        proprio_keys = [
            "noisy_reduced_coords_obs",
            "historical_previous_processed_actions",
            "noisy_historical_reduced_coords_obs",
        ]
    # Goal + task, encoder-only. The keypoint goal is included because the EXERTION teacher's trunk uses
    # it -- leaving it out would make the student blind to an input its own teacher reads, which is the
    # single biggest hand-tracking lever in this family.
    goal_keys = [
        "noisy_mimic_reduced_coords_target_poses",
        _KEYPOINT_GOAL_KEY,
        _OBS_TASK_MODE,
        _OBS_FORCE_CMD,
        _OBS_TORQUE_CMD,
    ]
    for key in goal_keys + proprio_keys:
        assert (
            key in env_config.observation_components
        ), f"student input {key!r} is not registered in the env -- did env_config drop it?"

    assert bool(getattr(_flat, "KEYPOINT_GOAL", False)), (
        "the exertion teacher's actor carries local_keypoint_target_poses (5 trunk in_keys), but the "
        "flat force recipe's KEYPOINT_GOAL is off, so this recipe would rebuild a 4-key trunk. "
        "MimicTeacher loads strict=True -- that is a shape mismatch against the checkpoint."
    )

    teachers = [
        TeacherSpec(
            mode=MODE_EXERT,
            name="exert",
            checkpoint=_resolve_checkpoint("EXERT_TEACHER_CHECKPOINT"),
            actor=_reconstruct_teacher_actor(robot_config, _EXERT_EXTRINSICS, with_keypoint=True),
            mu_key=_MU_KEY,
        ),
        TeacherSpec(
            mode=MODE_COMP,
            name="comp",
            checkpoint=_resolve_checkpoint("COMP_TEACHER_CHECKPOINT"),
            actor=_reconstruct_teacher_actor(
                robot_config,
                _COMP_EXTRINSICS,
                with_keypoint=False,
                encoder_units=_COMP_ENCODER_UNITS,
                latent_dim=_COMP_LATENT_DIM,
            ),
            mu_key=_MU_KEY,
        ),
    ]
    # Report resolution at CONFIG-BUILD time. A missing teacher is only detected inside the agent's
    # setup(), minutes later on a cluster, and is deliberately non-fatal there (inference rebuilds this
    # config from a checkpoint whose baked teacher paths are unreachable). So say it loudly here.
    for spec in teachers:
        found = bool(spec.checkpoint) and os.path.isfile(str(spec.checkpoint))
        print(f"[wrench_terrain_dual] teacher {spec.name}: {spec.checkpoint} ({'found' if found else 'MISSING'})")

    model = FlowBaseLatentDecoderModelConfig(
        proprio_keys=proprio_keys,
        goal_keys=goal_keys,
        num_out=action_dim,
        latent_dim=LATENT_DIM,
        encoder_units=768,
        encoder_layers=3,
        decoder_units=1024,
        decoder_layers=4,
        activation="relu",
        normalize_obs=True,
        # Direct prediction: residual mode starves the encoder of gradient early and traps the model in
        # a goal-blind a_t ~ a_p optimum (the module's own documented finding).
        decoder_residual=False,
        reparameterize=False,  # open deterministic latent; train and deploy see the same z
        # Concurrent state estimator. Width is the sum of the slice dims and the agent asserts that.
        aux_force_dim=sum(_AUX_DIMS),
        aux_force_units=256,
        flow_prior=FlowPriorConfig(
            latent_dim=action_dim,
            mode="flow",
            hidden_units=256,
            num_layers=3,
            num_sample_steps=4,
        ),
        optimizer=OptimizerConfig(_target_="torch.optim.Adam", lr=2e-5, betas=(0.95, 0.99)),
    )

    return FlowBaseLatentDecoderAgentConfig(
        batch_size=args.batch_size,
        training_max_steps=args.training_max_steps,
        num_mini_epochs=4,
        gradient_clip_val=50.0,
        model=model,
        controlled_dof_names=controlled_names,
        teachers=teachers,
        mode_key=_OBS_TASK_MODE,
        w_bc=1.0,
        w_flow=1.0,
        beta_kl=0.0,
        beta_res=0.0,
        w_force=W_FORCE,
        force_row_key=_OBS_FORCE_ROW,
        force_norm=FORCE_NORM,
        w_aux=W_AUX,
        aux_target_keys=list(_AUX_KEYS),
        aux_target_dims=list(_AUX_DIMS),
        aux_target_weights=list(_AUX_WEIGHTS),
        # Staged OFF so the first run is attributable to the terrain move and the two new estimator
        # slices; one env-var flip turns on arm/waist BC emphasis.
        bc_action_weights=_bc_action_weights(robot_config) if BC_ARM_EMPHASIS else [],
        # A small nonzero teacher mix. Two reasons, both sharper on slopes than on flat ground: the
        # early student falls often enough that pure student rollouts drift off both teachers'
        # manifolds, and a student that cannot yet build force visits only F_meas ~= 0 states, so the
        # exertion shard degenerates into plain mimic and never generates the loaded states it must
        # learn from. Teacher-driven envs do climb and do build force, which is what populates that
        # region of the buffer early.
        dagger_teacher_prob_start=0.25,
        dagger_teacher_prob_end=0.0,
        dagger_anneal_epochs=200,
        freeze_flow=False,
        freeze_decoder=False,
    )


# ---------------------------------------------------------------------------
# Inference
# ---------------------------------------------------------------------------
def apply_inference_overrides(
    robot_cfg: RobotConfig,
    simulator_cfg: SimulatorConfig,
    env_cfg,
    agent_cfg,
    terrain_cfg: TerrainConfig,
    motion_lib_cfg: MotionLibConfig,
    scene_lib_cfg: SceneLibConfig,
    args: argparse.Namespace,
):
    """Terrain-exertion inference overrides, then re-apply everything env_config added.

    ``env_config`` is NOT re-run at inference, so the adversary branch, block C and the deep history all
    have to be rebuilt here. THREE ordering traps, all of which have bitten this family before:

      * The terrain chain re-registers O1 with the STOCK factory, which emits the FULL state buffer. With
        the buffer at 25 that silently widens the exported proprio block, so the deep-history install --
        which re-pins O1 back to 8 -- must run AFTER the chain, not before.
      * ``DUAL_FIXED_MODE=comp`` must zero the exertion FORCE and MOMENT together, and the dials with
        them: the constant path seeds the command straight from the dial, so a nonzero dial would twist
        x_priv regardless of the ceiling. Only with both at zero does the goal collapse to the conformed
        reference and match the compensation teacher exactly.
      * The two privileged adversarial channels are dropped here even though the training env keeps
        them. Nothing at inference reads them (there is no teacher and no critic), and keeping them
        would crash exert-mode evals, where ``hand_disturbance`` is popped and their context vars stop
        being published.

    The adversary is switched to a CONSTANT source driven by ``FORCE_COMP_XYZ`` /
    ``WRENCH_COMP_TORQUE_XYZ`` and defaulting to zero, which is the compensation teacher's own eval
    contract: the training FALCON triangle sweep plus per-env adaptive curriculum would make every
    rejection sweep a different, unrepeatable experiment.

    The exertion dials are TORSO-frame for the moment (``constant_torque_xyz``, force_track's own
    convention) and anchor-yaw for the force. The observation is anchor-yaw for both --
    ``tasks/force_dual/control.py`` converts -- so the asymmetry is confined to how an eval is spelled.
    """
    result = _texert.apply_inference_overrides(
        robot_cfg, simulator_cfg, env_cfg, agent_cfg, terrain_cfg, motion_lib_cfg, scene_lib_cfg, args
    )

    fixed = os.environ.get("DUAL_FIXED_MODE", "").strip().lower() or None
    if fixed is not None and fixed not in ("exert", "comp"):
        raise ValueError(f"DUAL_FIXED_MODE must be 'exert' or 'comp'; got {fixed!r}")

    for key in _STRIP_OBS_KEYS:
        env_cfg.observation_components.pop(key, None)
    _add_task_block(env_cfg, fixed_mode=fixed)
    # Clean histories at inference, matching what the terrain chain does to O1 and the target poses.
    _install_deep_history(env_cfg, use_noisy=False)
    for key in _TRAINING_ONLY_OBS:
        env_cfg.observation_components.pop(key, None)

    # The ADVERSARY becomes a CONSTANT source, defaulting to zero on both channels -- the compensation
    # teacher's own inference contract, adopted here for the same reason: one config shape for every
    # eval, where zero IS the zero-wrench regression and the configuration a real deployment runs in,
    # and nonzero is the rejection sweep. The training config's FALCON triangle sweep plus per-env
    # adaptive curriculum would make every eval a different, unrepeatable experiment.
    hd = getattr(env_cfg, "control_components", {}).get("hand_disturbance")
    if hd is not None:
        hd.constant_force = True
        hd.adaptive_scale = False
        raw_f = os.environ.get("FORCE_COMP_XYZ", "").strip()
        raw_m = os.environ.get("WRENCH_COMP_TORQUE_XYZ", "").strip()
        hd.constant_force_xyz = _flatcomp._parse_xyz(raw_f) if raw_f else (0.0, 0.0, 0.0)
        hd.constant_torque_xyz = _flatcomp._parse_xyz(raw_m) if raw_m else (0.0, 0.0, 0.0)

    hf = getattr(env_cfg, "control_components", {}).get("hand_force")
    raw = os.environ.get("HAND_TORQUE_XYZ", "").strip()
    if hf is not None and raw:
        parts = tuple(float(v) for v in raw.split(","))
        if len(parts) != 3:
            raise ValueError(f"HAND_TORQUE_XYZ must be 'mx,my,mz' in N.m; got {raw!r}")
        hf.constant_torque_xyz = parts
        print(f"[wrench_terrain_dual] inference: constant moment dial {parts} N.m/hand (torso frame)")

    if fixed == "exert":
        env_cfg.control_components.pop("hand_disturbance", None)
        print(
            f"[wrench_terrain_dual] inference: EXERT mode, adversary removed; envelope "
            f"{_flat.MAX_FORCE} N / {_wexert.MAX_TORQUE} N.m per hand"
        )
        hd = None  # popped above; suppresses the adversarial-dial report below
    elif fixed == "comp":
        if hf is not None:
            hf.max_force = 0.0
            hf.max_torque = 0.0
            hf.max_torque_windowed = 0.0
            hf.min_torque = 0.0
            hf.constant_force_xyz = (0.0, 0.0, 0.0)
            hf.constant_torque_xyz = (0.0, 0.0, 0.0)
        print("[wrench_terrain_dual] inference: COMP mode, exertion zeroed on both channels")
    else:
        print("[wrench_terrain_dual] inference: mixed 50/50 shard (mode-switch / cross-talk testing)")
    if hd is not None:
        print(
            f"[wrench_terrain_dual] inference: constant adversarial wrench per hand -- force "
            f"{hd.constant_force_xyz} N, moment {hd.constant_torque_xyz} N.m (world frame)"
        )

    # Privileged adversarial channels: teacher-encoder inputs during training, dead weight here. Popped
    # LAST so _add_task_block's registration cannot resurrect them.
    for key in (_FORCE_EXT, _TORQUE_EXT):
        env_cfg.observation_components.pop(key, None)

    return result
