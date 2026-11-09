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
"""Body PD action + per-hand binary grasp for the Dex3 cart-pushing robot.

The g1_holo_compat_dex3 robot has 43 dofs (29 body + 14 Dex3 fingers), but we do
NOT want the policy to control all 14 fingers directly. Instead the actor emits a
**31-dim** action::

    action[:29]  -> 29 body dofs (BeyondMimic PD, identical to the 29-dof robot)
    action[29]   -> left-hand grasp  (binary: >threshold => close, else open)
    action[30]   -> right-hand grasp (binary: >threshold => close, else open)

The two grasp signals are expanded into the 14 finger position targets via fixed
open/close presets (DreamControl-style: curl the proximal finger joints, oppose
the thumb). The resulting 43-dim position-target vector is handed to the built-in
PD controller exactly like any other action.

This mirrors IsaacLab's ``BinaryJointPositionActionCfg`` but inside ProtoMotions'
single-``action_config`` dict mechanism (the ``"fn"`` is called by
``BaseEnv._process_action``). The body half reuses ProtoMotions'
``make_bm_pd_action_config`` (BeyondMimic PD: ``target = default_dof_pos +
(effort_limit/stiffness) * action``, NO tanh/clamp), so the 29 body dofs are the
EXACT same action format as the steering experiments (``steering/mlp_dr_sim2real``,
``steering/mlp_dr_terrain_conform``). Only the 2 binary grasp dims are extra.

Finger dof order (parsed from the MJCF, both hands): ``thumb_0, thumb_1, thumb_2,
middle_0, middle_1, index_0, index_1``.
"""

from __future__ import annotations

import math
import re
from typing import Any, Dict, Optional

import torch

# --- Default grasp presets (radians), matched to DreamControl's validated G1 Dex3
# pick grasp (``close_command_expr`` in motion_tracking_pick_env.py). Open = all
# zeros (flat hand). Close = a FULL envelope: curl BOTH index joints and BOTH
# middle joints (``index_.*``/``middle_.*``, i.e. proximal_0 AND distal_1) to
# +-pi/2, and oppose the thumb via thumb_1 (+-pi/3) AND thumb_2 (+-pi/2). thumb_0
# (abduction) stays at 0. Left/right signs flip per the joint ranges.
#
# Earlier we only curled the proximal index_0/middle_0 (a shallow hook); closing
# the distal joints + thumb_2 opposition is what actually cages the trolley handle.
# Every value here is within the real POSITION range from the MJCF (index/middle_0
# +-1.5708, distal _1 +-1.7453, thumb_2 +-1.7453). NB: the ``actuatorfrcrange``
# +-1.4 in the XML is a TORQUE limit, NOT a position limit -- do not confuse them.
#
# Keys are regex matched (re.fullmatch) against finger dof names, first match wins;
# unmatched finger joints default to 0.0. ---
LEFT_OPEN_EXPR: Dict[str, float] = {}
LEFT_CLOSE_EXPR: Dict[str, float] = {
    "left_hand_index_.*": -math.pi / 2.0,
    "left_hand_middle_.*": -math.pi / 2.0,
    "left_hand_thumb_1_joint": math.pi / 3.0,
    "left_hand_thumb_2_joint": math.pi / 2.0,
}
RIGHT_OPEN_EXPR: Dict[str, float] = {}
RIGHT_CLOSE_EXPR: Dict[str, float] = {
    "right_hand_index_.*": math.pi / 2.0,
    "right_hand_middle_.*": math.pi / 2.0,
    "right_hand_thumb_1_joint": -math.pi / 3.0,
    "right_hand_thumb_2_joint": -math.pi / 2.0,
}


def _resolve_expr(names: list[str], expr: Dict[str, float]) -> torch.Tensor:
    """Map an ordered list of joint names to target values via regex expr (default 0)."""
    vals = []
    for n in names:
        v = 0.0
        for pat, val in expr.items():
            if re.fullmatch(pat, n):
                v = val
                break
        vals.append(v)
    return torch.tensor(vals, dtype=torch.float32)


def grasp_pd_action(
    action: torch.Tensor,
    pd_action_offset: torch.Tensor,
    action_scale: torch.Tensor,
    stiffness: torch.Tensor,
    damping: torch.Tensor,
    body_idx: torch.Tensor,
    left_finger_idx: torch.Tensor,
    right_finger_idx: torch.Tensor,
    left_open: torch.Tensor,
    left_close: torch.Tensor,
    right_open: torch.Tensor,
    right_close: torch.Tensor,
    grasp_threshold: float = 0.0,
) -> Dict[str, torch.Tensor]:
    """Expand a 31-dim policy action into 43 PD position targets.

    Body dofs use BeyondMimic PD (``offset + action_scale * action``, no tanh/clamp,
    where ``offset = default_dof_pos`` and ``action_scale = effort_limit/stiffness``)
    -- the EXACT format of ``make_bm_pd_action_config`` used by the steering
    experiments. Finger dofs are set to the open or close preset per hand based on
    the binary grasp signal.
    """
    batch = action.shape[0]
    n_body = body_idx.numel()

    # Full 43-dof target buffer seeded with the default pose (every index is then
    # overwritten: n_body + 2*7 == num_dofs, so this is just a safety default).
    processed = pd_action_offset.unsqueeze(0).expand(batch, -1).clone()

    # Body: BeyondMimic PD -- raw residual around default_dof_pos, no tanh/clamp.
    # Identical to bm_pd_action so the 29 body dofs match the steering experiments.
    body_a = action[:, :n_body]
    processed[:, body_idx] = pd_action_offset[body_idx] + action_scale[body_idx] * body_a

    # Hands: binary open/close (one scalar per hand, thresholded).
    left_gate = (action[:, n_body : n_body + 1] > grasp_threshold).to(action.dtype)
    right_gate = (action[:, n_body + 1 : n_body + 2] > grasp_threshold).to(action.dtype)
    processed[:, left_finger_idx] = left_open.unsqueeze(0) * (1.0 - left_gate) + left_close.unsqueeze(0) * left_gate
    processed[:, right_finger_idx] = (
        right_open.unsqueeze(0) * (1.0 - right_gate) + right_close.unsqueeze(0) * right_gate
    )

    return {
        "processed_action": processed,
        "stiffness_targets": stiffness.unsqueeze(0).expand(batch, -1).clone(),
        "damping_targets": damping.unsqueeze(0).expand(batch, -1).clone(),
    }


def grasp_action_num_out(robot_config) -> int:
    """Actor output size: number of body dofs + 2 binary hand signals."""
    dof_names = robot_config.kinematic_info.dof_names
    n_body = sum(1 for n in dof_names if "_hand_" not in n)
    return n_body + 2


def body_action_num_out(robot_config) -> int:
    """Actor output size when the hands are NOT policy-controlled: body dofs only (29)."""
    dof_names = robot_config.kinematic_info.dof_names
    return sum(1 for n in dof_names if "_hand_" not in n)


def body_pd_open_hand_action(
    action: torch.Tensor,
    pd_action_offset: torch.Tensor,
    action_scale: torch.Tensor,
    stiffness: torch.Tensor,
    damping: torch.Tensor,
    body_idx: torch.Tensor,
) -> Dict[str, torch.Tensor]:
    """Expand a body-only (29-dim) policy action into 43 PD targets, hands held OPEN.

    Identical BeyondMimic body PD to ``grasp_pd_action`` (``offset + action_scale*action``,
    no tanh/clamp) for the 29 body dofs. The 14 Dex3 finger dofs are NOT in the action
    space: they are left at their default (open/flat) pose ``pd_action_offset[finger]`` --
    ``processed`` is seeded with the full default pose and only the body dofs are
    overwritten -- so the cart is pushed with an open hand. No binary grasp.
    """
    batch = action.shape[0]
    # Seeded with the default pose; fingers are simply never overwritten -> held open.
    processed = pd_action_offset.unsqueeze(0).expand(batch, -1).clone()
    processed[:, body_idx] = pd_action_offset[body_idx] + action_scale[body_idx] * action
    return {
        "processed_action": processed,
        "stiffness_targets": stiffness.unsqueeze(0).expand(batch, -1).clone(),
        "damping_targets": damping.unsqueeze(0).expand(batch, -1).clone(),
    }


def make_body_pd_open_hand_action_config(robot_config) -> Dict[str, Any]:
    """BeyondMimic body PD with the Dex3 hands held OPEN (grasp removed from the action).

    Same body PD as ``make_grasp_pd_action_config`` (reuses ``make_bm_pd_action_config``
    offsets/scales/gains), but the actor outputs only the ``body_action_num_out`` (29)
    body dofs; the fingers are held at their default open pose. Use for open-hand pushing
    when the grasp is not being learned (removes the 2 high-variance binary-grasp dims).
    """
    from protomotions.envs.action import make_bm_pd_action_config

    base = make_bm_pd_action_config(robot_config)
    dof_names = robot_config.kinematic_info.dof_names
    body_idx = [i for i, n in enumerate(dof_names) if "_hand_" not in n]
    return {
        "fn": body_pd_open_hand_action,
        "pd_action_offset": base["pd_action_offset"],
        "action_scale": base["action_scale"],
        "stiffness": base["stiffness"],
        "damping": base["damping"],
        "body_idx": torch.tensor(body_idx, dtype=torch.long),
    }


def make_grasp_pd_action_config(
    robot_config,
    grasp_threshold: float = 0.0,
    left_open_expr: Optional[Dict[str, float]] = None,
    left_close_expr: Optional[Dict[str, float]] = None,
    right_open_expr: Optional[Dict[str, float]] = None,
    right_close_expr: Optional[Dict[str, float]] = None,
) -> Dict[str, Any]:
    """Build the action_config dict for BeyondMimic body PD + binary Dex3 grasp.

    Reuses ProtoMotions' ``make_bm_pd_action_config`` (43-dof) for the body offsets
    (default_dof_pos), per-joint action_scale (effort_limit/stiffness), and gains, so
    the 29 body dofs are the EXACT same BM action as the steering experiments. Adds
    the name-derived body/finger index maps + open/close preset tensors. The actor
    must output ``grasp_action_num_out(robot_config)`` (== 29 body + 2) values.
    """
    from protomotions.envs.action import make_bm_pd_action_config

    base = make_bm_pd_action_config(robot_config)

    dof_names = robot_config.kinematic_info.dof_names
    body_idx = [i for i, n in enumerate(dof_names) if "_hand_" not in n]
    left_names = [n for n in dof_names if n.startswith("left_hand_")]
    right_names = [n for n in dof_names if n.startswith("right_hand_")]
    left_finger_idx = [i for i, n in enumerate(dof_names) if n.startswith("left_hand_")]
    right_finger_idx = [i for i, n in enumerate(dof_names) if n.startswith("right_hand_")]

    # Defensive clamp of every open/close preset to the real finger POSITION
    # limits from the MJCF (kinematic_info.dof_limits_*). The default presets above
    # already sit within range, so this is a no-op guard for them; it protects any
    # caller-supplied *_close_expr from driving a PD target past a joint stop
    # (constraint-force spikes + a standing soft-pos-limit penalty that fights the
    # grasp reward). NB: the +-1.4 ``actuatorfrcrange`` in the XML is TORQUE, not
    # position -- the position range for index/middle_0 is +-1.5708.
    lower = robot_config.kinematic_info.dof_limits_lower
    upper = robot_config.kinematic_info.dof_limits_upper

    def _clamp(vals: torch.Tensor, finger_idx: list[int]) -> torch.Tensor:
        lo = lower[torch.tensor(finger_idx, dtype=torch.long)].to(vals.dtype)
        hi = upper[torch.tensor(finger_idx, dtype=torch.long)].to(vals.dtype)
        return torch.clamp(vals, lo, hi)

    left_open_t = _clamp(
        _resolve_expr(left_names, left_open_expr if left_open_expr is not None else LEFT_OPEN_EXPR), left_finger_idx
    )
    left_close_t = _clamp(
        _resolve_expr(left_names, left_close_expr if left_close_expr is not None else LEFT_CLOSE_EXPR), left_finger_idx
    )
    right_open_t = _clamp(
        _resolve_expr(right_names, right_open_expr if right_open_expr is not None else RIGHT_OPEN_EXPR),
        right_finger_idx,
    )
    right_close_t = _clamp(
        _resolve_expr(right_names, right_close_expr if right_close_expr is not None else RIGHT_CLOSE_EXPR),
        right_finger_idx,
    )

    return {
        "fn": grasp_pd_action,
        "pd_action_offset": base["pd_action_offset"],
        "action_scale": base["action_scale"],
        "stiffness": base["stiffness"],
        "damping": base["damping"],
        "body_idx": torch.tensor(body_idx, dtype=torch.long),
        "left_finger_idx": torch.tensor(left_finger_idx, dtype=torch.long),
        "right_finger_idx": torch.tensor(right_finger_idx, dtype=torch.long),
        "left_open": left_open_t,
        "left_close": left_close_t,
        "right_open": right_open_t,
        "right_close": right_close_t,
        "grasp_threshold": grasp_threshold,
    }
