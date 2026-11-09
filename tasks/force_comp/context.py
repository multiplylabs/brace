# SPDX-License-Identifier: Apache-2.0
"""Hand-disturbance context view (force COMPENSATION: the force is an adversary, not a goal).

Attached at runtime by :class:`tasks.force_comp.control.HandDisturbanceControl` via
``ctx.hand_disturbance = HandDisturbanceContext(...)``; experiments reference the class-level
``HandDisturbance`` path object for dynamic-var bindings (``HandDisturbance.force_ext`` ->
FieldPath ``"hand_disturbance.force_ext"``).

Contrast with ``tasks.force_track.context.HandForce``: there the force is a COMMAND the policy is
rewarded for producing, and the mimic goal is displaced to ``x_priv`` so tracking it produces the
force. Here the force is an EXTERNAL DISTURBANCE applied to the hands, the goal stays ``x_ref``,
and the reward set is the unmodified mimic one -- the policy is only ever rewarded for tracking
the reference *despite* the load. Nothing in this view is deployable: every field is privileged
(sim-only ground truth) and is intended for the CRITIC, never the actor.

Fields (per hand, order [left, right]):
    force_ext      [N,2,3]  applied external force, TORSO-YAW frame (N)  -> critic observation
                            The clean, exact wrench pushed into the sim this step. Zero on hands
                            with no active disturbance.
    force_ext_w    [N,2,3]  the same force in the WORLD frame            -> debug / viz
    force_ext_hist [N,T,2,3] newest-first history of ``force_ext``       -> critic observation
                            (optional; lets the critic see the sweep RATE, not just its level)
    ceiling        [N,2]    per-hand feasible force ceiling this step (N) -> critic observation
                            gamma * F_cone(q, n_hat), EMA-filtered -- how much force this POSE can
                            take before the arm saturates its torque limits. Tells the critic how
                            hard the current configuration is, which the raw force alone does not.
    force_scale    [N,1]    per-env adaptive curriculum scale in [0,1]    -> debug / logging
                            FALCON's ``apply_force_scale``: raised when the env survives its
                            episode, lowered when it terminates early.
    n_hat_w        [N,2,3]  push-axis unit vector, WORLD frame            -> debug / viz
                            Zero when that hand has no active disturbance.

WRENCH (external MOMENT) fields. Populated only when the control's ``enable_torque`` is on; zero
otherwise, so every force-only recipe sees exactly what it saw before. The angular twin of the force
block above -- for policies that must tolerate an external TWIST at the hands (a grasped object being
levered, a tool reacting, a hand caught on a fixture) rather than only a push.

    torque_ext     [N,2,3]  applied external moment, TORSO-YAW frame (N.m) -> critic observation
                            The TOTAL moment written into the sim at the hand body origin: the
                            commanded external moment PLUS the lever term ``r x F`` from the
                            randomized application point. Ground truth, so the critic is conditioned
                            on the moment the physics actually received.
    torque_ext_w   [N,2,3]  the same moment in the WORLD frame              -> debug / viz
    torque_ext_hist [N,T,2,3] newest-first history of ``torque_ext``        -> critic observation
    torque_ceiling [N,2]    per-hand feasible MOMENT ceiling this step (N.m) -> critic observation
                            gamma * T_cone(q, m_hat), EMA-filtered -- the angular cone
                            ``min_i tau_i,avail / |(J_r^T m_hat)_i|``. Effort-limited only: unlike
                            the exertion twin there is no ``K_w * max_ang_lead`` reach cap, because
                            RESISTING a moment needs joint torque, not a compliance twist.
    m_hat_w        [N,2,3]  twist-axis unit vector, WORLD frame             -> debug / viz
                            Zero when that hand carries no moment.
"""

from typing import Optional

from protomotions.envs.context_paths import FieldPath, external_namespace
from torch import Tensor


class HandDisturbanceContext:
    force_ext: Tensor = FieldPath()
    force_ext_w: Tensor = FieldPath()
    force_ext_hist: Tensor = FieldPath()
    ceiling: Tensor = FieldPath()
    force_scale: Tensor = FieldPath()
    n_hat_w: Tensor = FieldPath()
    torque_ext: Tensor = FieldPath()
    torque_ext_w: Tensor = FieldPath()
    torque_ext_hist: Tensor = FieldPath()
    torque_ceiling: Tensor = FieldPath()
    m_hat_w: Tensor = FieldPath()

    def __init__(
        self,
        force_ext: Tensor,
        force_ext_w: Tensor,
        force_ext_hist: Tensor,
        ceiling: Tensor,
        force_scale: Tensor,
        n_hat_w: Optional[Tensor] = None,
        torque_ext: Optional[Tensor] = None,
        torque_ext_w: Optional[Tensor] = None,
        torque_ext_hist: Optional[Tensor] = None,
        torque_ceiling: Optional[Tensor] = None,
        m_hat_w: Optional[Tensor] = None,
    ):
        self.force_ext = force_ext
        self.force_ext_w = force_ext_w
        self.force_ext_hist = force_ext_hist
        self.ceiling = ceiling
        self.force_scale = force_scale
        self.n_hat_w = n_hat_w
        self.torque_ext = torque_ext
        self.torque_ext_w = torque_ext_w
        self.torque_ext_hist = torque_ext_hist
        self.torque_ceiling = torque_ceiling
        self.m_hat_w = m_hat_w


_FIELDS = [
    "force_ext",
    "force_ext_w",
    "force_ext_hist",
    "ceiling",
    "force_scale",
    "n_hat_w",
    "torque_ext",
    "torque_ext_w",
    "torque_ext_hist",
    "torque_ceiling",
    "m_hat_w",
]

HandDisturbance = external_namespace("hand_disturbance", _FIELDS)
