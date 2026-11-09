# SPDX-License-Identifier: Apache-2.0
"""Hand-force context view (Idea 1: hybrid force/position with a moving anchor).

Attached at runtime by :class:`tasks.force_track.control.HandForceControl` via
``ctx.hand_force = HandForceContext(...)``; the experiment/reward reference the
class-level ``HandForce`` path object for dynamic-var bindings
(``HandForce.n_hat_w`` -> FieldPath ``"hand_force.n_hat_w"``).

Fields (per hand, order [left, right]):
    force_cmd       [N,2,3]    commanded force, TORSO-YAW frame        -> (latest frame)
    force_meas      [N,2,3]    exerted (measured) force, TORSO-YAW     -> (latest frame)
    n_hat_w         [N,2,3]    push-axis unit vector in WORLD frame    -> reward (perp mask)
                               (zero when no force is active -> perp reward degrades to full 3-D)
    force_err       [N,2]      signed force error along n_hat (world) -> reward (force term)
                               = n_hat . (force_meas - force_cmd); zero when inactive
    force_cmd_hist  [N,T,2,3]  commanded-force history, newest-first   -> observation
    force_meas_hist [N,T,2,3]  measured-force history, newest-first    -> observation
                               (a multi-step F_meas history lets the policy use it as feedback)
    k_v             [N,2]      per-hand contact stiffness (N/m)         -> reward (force term)
                               (scales the force-reward tolerance so difficulty is K_v-invariant)
    x_priv_bodies   [N,B,3]    IK'd privileged whole-body target (world) -> priv obs + reward
                               (force-centric teacher only; None unless compute_x_priv is on).
                               Reference body positions with the arm/hand displaced by F_cmd/K_v
                               along the push axis; the reward retargets its arm rows onto x_priv.
    x_priv_rot      [N,B,4]    IK'd privileged body ORIENTATIONS (world, w-last) -> ori reward
                               (force-centric teacher only; None unless compute_x_priv is on).
                               The arm links rotated to reach the lead; the orientation-tracking
                               reward retargets its arm rows onto x_priv_rot so position and
                               orientation targets are consistent (both the IK'd lead pose).
    x_priv_vel      [N,B,3]    IK'd privileged body LINEAR VELOCITIES (world) -> body-vel reward
                               (Kelvin-Voigt/damped teacher only; None unless contact_damping is on).
                               The velocity of the x_priv trajectory when the hand is driven at the
                               reference-model desired velocity (ride-along + lead-rate); the
                               body-lin-vel reward retargets its arm rows onto x_priv_vel so the
                               policy is rewarded for the hand VELOCITY that makes the damped contact
                               read F_cmd during motion, not only quasi-statically.
    c_v             [N,2]      per-hand contact DAMPING C_v (N.s/m)     -> privileged obs
                               (Kelvin-Voigt teacher only; 0 when contact_damping is off). Sampled
                               from a relaxation time tau = C_v/K_v, exposed to the critic like k_v.
    dof_priv_delta  [N,Ndof]   joint-space x_priv lead delta_theta      -> DEPLOYABLE goal obs
                               (endpoint-stiffness force teacher only; zeros otherwise). The joint
                               deflection that produces F_cmd against the servo at the reference
                               config, delta_theta = K_q^-1 J^T F_cmd (endpoint compliance, eq. 2 of
                               the endpoint-stiffness note), scattered onto the IK-governed arm DOFs.
                               Added to the reference DOF target so the mimic goal BECOMES x_priv
                               ("x_priv input"): the policy tracks the already-displaced joint target
                               and the moving-anchor spring (still measured relative to x_ref) reads
                               F_meas = F_cmd at the operating point. Only populated when the control's
                               publish_dof_priv_delta flag is on (needs kv_from_endpoint_stiffness).
"""

from typing import Optional

from protomotions.envs.context_paths import FieldPath, external_namespace
from torch import Tensor


class HandForceContext:
    force_cmd: Tensor = FieldPath()
    force_meas: Tensor = FieldPath()
    n_hat_w: Tensor = FieldPath()
    force_err: Tensor = FieldPath()
    force_cmd_hist: Tensor = FieldPath()
    force_meas_hist: Tensor = FieldPath()
    k_v: Tensor = FieldPath()
    x_priv_bodies: Tensor = FieldPath()
    x_priv_rot: Tensor = FieldPath()
    x_priv_vel: Tensor = FieldPath()
    c_v: Tensor = FieldPath()
    sigma_x: float = FieldPath()
    sigma_F_max: float = FieldPath()
    contact: Tensor = FieldPath()
    dof_priv_delta: Tensor = FieldPath()
    xpriv_anchor_rot_delta: Tensor = FieldPath()
    xpriv_anchor_pos_delta: Tensor = FieldPath()
    # --- WRENCH (force + torque) channel. All None/zero unless the control's enable_torque is on, so
    # every force-only experiment is byte-identical. Torque is the angular twin of the force channel:
    # torque_cmd/meas are per-hand moments in the TORSO-FULL frame (not heading -- the brace pitch must
    # divide out, see the formulation note), m_hat_w the commanded moment axis in WORLD, torque_err the
    # signed along-axis moment error m_hat.(tau_meas - tau_cmd), k_w the endpoint angular stiffness.
    torque_cmd: Tensor = FieldPath()
    torque_meas: Tensor = FieldPath()
    m_hat_w: Tensor = FieldPath()
    torque_err: Tensor = FieldPath()
    k_w: Tensor = FieldPath()
    x_priv_ang_vel: Tensor = FieldPath()

    def __init__(
        self,
        force_cmd: Tensor,
        force_meas: Tensor,
        n_hat_w: Tensor,
        force_err: Tensor,
        force_cmd_hist: Tensor,
        force_meas_hist: Tensor,
        k_v: Tensor,
        x_priv_bodies: Optional[Tensor] = None,
        x_priv_rot: Optional[Tensor] = None,
        x_priv_vel: Optional[Tensor] = None,
        c_v: Optional[Tensor] = None,
        sigma_x: float = 0.03,
        sigma_F_max: float = 8.0,
        contact: Optional[Tensor] = None,
        dof_priv_delta: Optional[Tensor] = None,
        xpriv_anchor_rot_delta: Optional[Tensor] = None,
        xpriv_anchor_pos_delta: Optional[Tensor] = None,
        torque_cmd: Optional[Tensor] = None,
        torque_meas: Optional[Tensor] = None,
        m_hat_w: Optional[Tensor] = None,
        torque_err: Optional[Tensor] = None,
        k_w: Optional[Tensor] = None,
        x_priv_ang_vel: Optional[Tensor] = None,
    ):
        self.force_cmd = force_cmd
        self.force_meas = force_meas
        self.n_hat_w = n_hat_w
        self.force_err = force_err
        self.force_cmd_hist = force_cmd_hist
        self.force_meas_hist = force_meas_hist
        self.k_v = k_v
        self.x_priv_bodies = x_priv_bodies
        self.x_priv_rot = x_priv_rot
        # Privileged body linear-velocity target (Kelvin-Voigt teacher; None when off) and the
        # per-hand contact damping C_v (0 when off). See the module docstring.
        self.x_priv_vel = x_priv_vel
        self.c_v = c_v
        # Current force-reward sigma-curriculum scalars (see HandForceControl); the force reward
        # reads these as dynamic vars so the tolerances can anneal over training.
        self.sigma_x = sigma_x
        self.sigma_F_max = sigma_F_max
        # Per-hand contact flag [N,2] (1=in contact, 0=free space). The force reward uses it as an
        # active-mask so a free-space (no-contact) hand isn't penalized for F_meas=0 despite F_cmd>0.
        self.contact = contact
        # Joint-space x_priv lead delta_theta [N,Ndof] (zeros unless the endpoint-stiffness control
        # populates it). Added to the reference DOF target to turn the mimic goal into x_priv.
        self.dof_priv_delta = dof_priv_delta
        # FULL x_priv GOAL anchor deltas (None unless publish_full_xpriv_goal): torso-local bend R
        # [N,4] xyzw (x_priv_anchor = ref_anchor * R) and torso position shift [N,3] (raw frame). The
        # goal builder right-multiplies the reference anchor rot by R and adds the pos shift so the
        # reduced-coords goal carries the braced torso pose, not just the displaced joints.
        self.xpriv_anchor_rot_delta = xpriv_anchor_rot_delta
        self.xpriv_anchor_pos_delta = xpriv_anchor_pos_delta
        # WRENCH torque channel (None/zero unless enable_torque). See the class-body docstring above.
        self.torque_cmd = torque_cmd
        self.torque_meas = torque_meas
        self.m_hat_w = m_hat_w
        self.torque_err = torque_err
        self.k_w = k_w
        # IK'd privileged body ANGULAR velocities (world) [N,B,3] -- the angular twin of x_priv_vel;
        # the force-consistent hand angular velocity that holds tau_cmd during motion under the angular
        # Kelvin-Voigt contact. None unless enable_torque + contact_damping.
        self.x_priv_ang_vel = x_priv_ang_vel


_FIELDS = [
    "force_cmd",
    "force_meas",
    "n_hat_w",
    "force_err",
    "force_cmd_hist",
    "force_meas_hist",
    "k_v",
    "x_priv_bodies",
    "x_priv_rot",
    "x_priv_vel",
    "c_v",
    "sigma_x",
    "sigma_F_max",
    "contact",
    "dof_priv_delta",
    "xpriv_anchor_rot_delta",
    "xpriv_anchor_pos_delta",
    "torque_cmd",
    "torque_meas",
    "m_hat_w",
    "torque_err",
    "k_w",
    "x_priv_ang_vel",
]

HandForce = external_namespace("hand_force", _FIELDS)
