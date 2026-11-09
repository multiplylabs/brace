# SPDX-License-Identifier: Apache-2.0
"""Task-mode context view for the DUAL-force student (exertion + compensation in one policy).

Attached at runtime by :class:`tasks.force_dual.control.TaskModeControl` via
``ctx.task_mode = TaskModeContext(...)``; experiments reference the class-level ``TaskMode`` path
object for dynamic-var bindings (``TaskMode.mode_onehot`` -> FieldPath ``"task_mode.mode_onehot"``).

This view exists because the two force teachers this student is distilled from disagree about what
force MEANS. ``tasks.force_track`` treats it as a COMMAND (the goal is displaced to ``x_priv`` and
the policy is paid for producing it); ``tasks.force_comp`` treats it as an ADVERSARY (the goal stays
``x_ref`` and the policy is only paid for tracking under load). Both branches run in the SAME
vectorized env, sharded per-env, and this component owns the shard assignment.

DEPLOYABLE vs TRAINING-ONLY. Only the first two fields ever reach the student's observation:

    mode_onehot   [N,2]      deployable   one-hot [exert, comp]; the operator's flag
    force_cmd_eff [N,H,3]    deployable   EFFECTIVE per-hand force command, anchor-yaw frame (N).
                                          Post torque-cone / balance / window caps -- the quantity
                                          ``x_priv`` is actually consistent with, not the raw dial.
                                          Zero on compensation-mode envs.
    torque_cmd_eff [N,H,3]   deployable   EFFECTIVE per-hand MOMENT command, anchor-yaw frame (N.m)
                                          -- the angular twin of ``force_cmd_eff``, post the COMBINED
                                          effort cap (force and moment share the joint budget) and
                                          the angular reach cap. The moment ``x_priv``'s twist is
                                          actually consistent with. Zero on compensation-mode envs,
                                          and zero on any run whose ``hand_force`` component has
                                          ``enable_torque`` off -- so a force-only recipe that never
                                          reads it is unaffected. NOTE ``tasks.force_track`` keeps its
                                          moment channels in the FULL TORSO frame; the control
                                          component converts them here, so everything this view
                                          publishes shares the anchor-yaw convention.

    exert_gate    [N,1]      internal     [0,1] cross-fade weight for the force_track component
    comp_gate     [N,1]      internal     [0,1] cross-fade weight for the force_comp component
                                          Mutated IN PLACE and handed to the sibling components, so
                                          control-component step order does not matter.

    wrench_priv   [N,H,3]    TRAINING     privileged LINEAR load ON the hand from the world,
                                          anchor-yaw frame (N): ``-force_meas`` on exertion envs,
                                          ``+force_ext`` on compensation envs. Target for the
                                          student's auxiliary force head -- never an input, dropped
                                          at export.
    torque_priv   [N,H,3]    TRAINING     privileged ANGULAR load ON the hand, anchor-yaw frame
                                          (N.m), by the same sign convention: ``-torque_meas`` on
                                          exertion envs (the reaction to what the hand exerts),
                                          ``+torque_ext`` on compensation envs. Together with
                                          ``wrench_priv`` this is the FULL 6-DoF wrench, which is
                                          what the wrench student's auxiliary estimator regresses --
                                          a force-only estimate would leave the moment channel with
                                          no pressure to survive the latent bottleneck at all.
    force_row     [N,H,Ndof] TRAINING     d(n_hat^T F_h)/d(action), the linearized action -> along-
                                          axis hand-force map at the current pose, scattered onto the
                                          full DOF axis. The metric of the force-space BC loss
                                          (``L_force``). Zero on compensation envs and on hands with
                                          no active command.
    hand_pos_local [N,H,3]   TRAINING     ACHIEVED hand position relative to the anchor, expressed in
                                          the anchor-yaw (heading) frame (m). Regression target for the
                                          student's multi-target auxiliary head (UniFP's ``gripper_pos``
                                          concurrent-estimator label). Both modes; never an input.
    root_lin_vel  [N,3]      TRAINING     ACHIEVED root linear velocity in the anchor-yaw (heading)
                                          frame (m/s). Auxiliary-head target (UniFP's ``base_velocity``
                                          label). Both modes; never an input.
"""

from protomotions.envs.context_paths import FieldPath, external_namespace
from torch import Tensor


class TaskModeContext:
    mode_onehot: Tensor = FieldPath()
    force_cmd_eff: Tensor = FieldPath()
    torque_cmd_eff: Tensor = FieldPath()
    exert_gate: Tensor = FieldPath()
    comp_gate: Tensor = FieldPath()
    wrench_priv: Tensor = FieldPath()
    torque_priv: Tensor = FieldPath()
    force_row: Tensor = FieldPath()
    hand_pos_local: Tensor = FieldPath()
    root_lin_vel: Tensor = FieldPath()

    def __init__(
        self,
        mode_onehot: Tensor,
        force_cmd_eff: Tensor,
        torque_cmd_eff: Tensor,
        exert_gate: Tensor,
        comp_gate: Tensor,
        wrench_priv: Tensor,
        torque_priv: Tensor,
        force_row: Tensor,
        hand_pos_local: Tensor,
        root_lin_vel: Tensor,
    ):
        self.mode_onehot = mode_onehot
        self.force_cmd_eff = force_cmd_eff
        self.torque_cmd_eff = torque_cmd_eff
        self.exert_gate = exert_gate
        self.comp_gate = comp_gate
        self.wrench_priv = wrench_priv
        self.torque_priv = torque_priv
        self.force_row = force_row
        self.hand_pos_local = hand_pos_local
        self.root_lin_vel = root_lin_vel


_FIELDS = [
    "mode_onehot",
    "force_cmd_eff",
    "torque_cmd_eff",
    "exert_gate",
    "comp_gate",
    "wrench_priv",
    "torque_priv",
    "force_row",
    "hand_pos_local",
    "root_lin_vel",
]

TaskMode = external_namespace("task_mode", _FIELDS)
