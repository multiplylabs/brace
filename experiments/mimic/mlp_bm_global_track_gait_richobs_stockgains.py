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
"""Rich-observation motion tracking with stock robot gains.

Retains the gait/feet tracking stack, reduces the L2C2 weight, and sets checkpoint
and evaluation cadences for the force-compensation foundation."""

import argparse

from protomotions.envs.base_env.config import EnvConfig
from protomotions.robot_configs.base import RobotConfig
from protomotions.simulator.base_simulator.config import SimulatorConfig

from experiments.mimic import mlp_bm_l2c2_global_track_gait_richobs as _richobs


# SMALL L2C2 -- 5x under the mimic's full 1.0, the same setting the force teachers landed on. Keeps a
# mild observation-space Lipschitz bound for the compliant stock arm without the full-strength recipe's
# responsiveness cap. Lower toward 0.0 (== the hw-tuned recipe's L2C2-off) if VR tracking feels sluggish.
L2C2_LAMBDA = 0.2


# Rich-obs mimic recipe (base + gait + rich obs O1/O3/O4/O5 + R1 + T1/T2). Reused verbatim; only the
# L2C2 flag and the two cadences are re-pointed below.


# ---------------------------------------------------------------------------
# Pass-throughs -- terrain / scene / motion / robot+sim from the rich-obs recipe. The robot+sim
# pass-through is the load-bearing difference vs the hw-tuned variant: no arm-gain mutation, so the
# stock control_info (kp 14.25, wrist effort 5) reaches the PD controller, the action scaling
# (make_bm_pd_action_config reads control_info), and the effort clamp.
# ---------------------------------------------------------------------------
terrain_config = _richobs.terrain_config
scene_lib_config = _richobs.scene_lib_config
motion_lib_config = _richobs.motion_lib_config


def configure_robot_and_simulator(robot_cfg: RobotConfig, simulator_cfg: SimulatorConfig, args: argparse.Namespace):
    _richobs.configure_robot_and_simulator(robot_cfg, simulator_cfg, args)


# ---------------------------------------------------------------------------
# Environment: rich-obs recipe env verbatim (pure mimic env, no force params).
# ---------------------------------------------------------------------------
env_config = _richobs.env_config


# ---------------------------------------------------------------------------
# Agent: rich-obs PPO (proprio-history actor + L2C2 wiring), then soften L2C2. No arm-logstd shift --
# the stock action_scale is the recipe's native scale.
# ---------------------------------------------------------------------------
def agent_config(robot_config: RobotConfig, env_config: EnvConfig, args):
    cfg = _richobs.agent_config(robot_config, env_config, args)

    # SMALL L2C2: keep the loss ENABLED (the rich-obs recipe's obs_pairs wiring stays live) but at 0.2
    # instead of the mimic's 1.0 -- a mild observation-space Lipschitz bound for the compliant stock arm,
    # 5x weaker than full strength so it does not cap how fast the arm follows a VR reference. Time-domain
    # smoothing (action_rate + deploy EMA) still does the bulk of the jitter suppression.
    cfg.l2c2.enabled = True
    cfg.l2c2.lambda_l2c2 = L2C2_LAMBDA

    # Checkpoint cadence: upload last.ckpt as a W&B artifact every 50 epochs (ProtoMotions default 10).
    # Each upload caches a checkpoint-sized blob under WANDB_CACHE_DIR + a staging copy that nothing
    # evicts, so the default 10-epoch cadence fills the worker disk on long runs (an ~8 h run OOM'd the
    # disk). 50 cuts that churn 5x; a crash then loses at most 50 epochs of progress. Relocating the W&B
    # dirs to a local scratch directory (in the job yaml) handles the disk HEADROOM; this bounds the growth RATE.
    cfg.save_last_checkpoint_every = 50

    # Periodic-eval cadence: RE-ENABLE (base default 200) instead of the rich-obs recipe's None. Why not
    # None: ANY checkpoint load (a max_retries RESUME/retry -- e.g. after a spot preemption) sets
    # agent.just_loaded_checkpoint_should_evaluate=True UNCONDITIONALLY (baked in the image), which fires
    # ONE on-load eval that eval_metrics_every=None CANNOT gate. That eval then does
    # math.pow(motion_weights_update_success_discount, eval_metrics_every) in the mimic evaluator's
    # sampling-weight update -> math.pow(0.999, None) -> TypeError, killing every rank on the retry (seen
    # at epoch 5781). A real cadence makes the on-load eval (and the now-live periodic eval) COMPLETE. The
    # eval fits at NUM_ENVS<=4096/GPU (the ~7 GB/field full-library buffers only OOM at 8192 -- keep the
    # yaml at 4096). This also restores adaptive motion sampling.
    cfg.evaluator.eval_metrics_every = 200
    return cfg


# ---------------------------------------------------------------------------
# Inference: rich-obs recipe overrides (clean obs swap + O1/O3 handling). Nothing gain-related to
# re-apply here -- unlike the hw-tuned variant, this run never mutated robot_cfg.
# ---------------------------------------------------------------------------
apply_inference_overrides = _richobs.apply_inference_overrides
