# SPDX-License-Identifier: Apache-2.0
"""Per-env task-mode sharding for the DUAL-force student (exertion + compensation, one policy).

This component owns nothing physical. It owns the ANSWER to "which force task is this env running
right now", and it makes that answer consistent across three places at once:

  1. the two force control components -- ``tasks.force_track.control.HandForceControl`` (the
     Kelvin-Voigt virtual contact the policy pushes against) and
     ``tasks.force_comp.control.HandDisturbanceControl`` (the FALCON adversarial wrench). They
     cannot coherently act on the same hand at the same time, so exactly one is live per env.
  2. the student's observation -- the one-hot ``task_mode`` flag and the effective force command.
  3. the DAgger label -- the agent selects between the two frozen teachers with the same mode
     tensor this component publishes.

WHY A FLAG IS REQUIRED. Both tasks present the policy with the same raw signal: a persistent gap
between the commanded joint target and the achieved ``dof_pos``. The correct response is OPPOSITE.
Exerting, the gap IS the objective (``F = K_arm * lead``) and closing it zeroes the force;
compensating, the gap is sag caused by the adversary and must be closed. Without a disambiguating
input the two frozen teachers emit conflicting labels on observationally similar states and the
joint regression collapses onto their average.

GATING. Each sibling component gets an ``external_gate`` tensor -- allocated ONCE here and mutated
IN PLACE -- which it multiplies into its force. Because the gate is a shared tensor object rather
than a value passed at call time, control-component step order is irrelevant. Gate 0 on the
force_track side means ``F_cmd = 0``, hence no lead, hence ``x_priv == x_ref`` and the goal tensor
degenerates exactly to the compensation teacher's reference (``build_x_priv_reduced_coords_target_poses``
is a thin wrapper that reduces to the stock builder at zero deltas). That degeneracy is what lets a
SINGLE goal observation feed both teachers with no key renaming.

MODE TRANSITIONS. Training only the two modes and not the switch between them is the mistake the
exertion recipe already made once and fixed (per-episode-constant forces -> windowed trapezoids,
because on/off transitions were never shown and produced deploy jitter at onset). So a fraction of
episodes toggle mid-episode, and the gates CROSS-FADE: the outgoing branch ramps to zero over
``toggle_ramp_steps``, the flag flips at the zero crossing, then the incoming branch ramps up. The
policy therefore never sees a force step at a mode change -- only at the flag, which is where the
discontinuity belongs.
"""

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, List, Optional, Tuple

import torch
from protomotions.envs.control.base import ControlComponent, ControlComponentConfig
from protomotions.utils.rotations import calc_heading_quat_inv, quat_rotate
from torch import Tensor

from tasks.force_dual.context import TaskModeContext

if TYPE_CHECKING:
    from protomotions.envs.base_env.env import BaseEnv
    from protomotions.envs.context_views import EnvContext

MODE_EXERT = 0
MODE_COMP = 1
NUM_MODES = 2


@dataclass
class TaskModeControlConfig(ControlComponentConfig):
    _target_: str = "tasks.force_dual.control.TaskModeControl"

    hand_body_names: List[str] = field(default_factory=lambda: ["left_rubber_hand", "right_rubber_hand"])

    # Component names to gate, as they appear in ``env.control_components``. Missing names are
    # tolerated (a single-branch ablation run just omits one component entirely).
    exert_component: str = "hand_force"
    comp_component: str = "hand_disturbance"

    # Fraction of envs assigned to force EXERTION at reset; the rest run compensation. 0.5 is the
    # starting point. The compensation branch has the wider state-visitation spread (25 N pushes
    # knock the student off the motion manifold far more than a 9 N self-exerted force does), so if
    # either branch needs more envs it will be that one.
    exert_prob: float = 0.5

    # Probability that an episode contains ONE mid-episode mode toggle, and the cross-fade length.
    # ~24 steps at 50 Hz is about half a second per side, comfortably slower than the force
    # windowing's own 10-30 step ramps.
    toggle_prob: float = 0.25
    toggle_ramp_steps: int = 24
    # Toggle time is drawn uniformly in this fraction-of-episode window, so it never lands on the
    # first frames (before the policy has settled) or the last (where it would not be observed).
    toggle_window_frac: Tuple[float, float] = (0.25, 0.7)

    # Inference/eval: pin every env to one mode ("exert" | "comp"), disabling sharding and toggles.
    # This is what the per-mode envelope sweeps run in.
    fixed_mode: Optional[str] = None


class TaskModeControl(ControlComponent):
    """Owns the per-env force-task mode. See the module docstring."""

    config: TaskModeControlConfig

    def __init__(self, config: TaskModeControlConfig, env: "BaseEnv"):
        super().__init__(config, env)
        n, device = self.env.num_envs, self.env.device
        self._device = device
        self._H = len(config.hand_body_names)
        self._n_dof = self.env.robot_config.kinematic_info.num_dofs

        # Body indices for the achieved-state auxiliary targets (heading-frame hand position + root
        # velocity). Resolved exactly as tasks.force_track.control does, so the frame convention matches
        # the force channels these sit beside.
        body_names = self.env.robot_config.kinematic_info.body_names
        self._hand_ids = torch.tensor(
            [body_names.index(x) for x in config.hand_body_names], device=device, dtype=torch.long
        )
        self._anchor_idx = int(
            getattr(self.env.robot_config, "anchor_body_index", None)
            or body_names.index(self.env.robot_config.anchor_body_name)
        )

        self._fixed_mode: Optional[int] = None
        if config.fixed_mode is not None:
            key = str(config.fixed_mode).strip().lower()
            if key not in ("exert", "comp"):
                raise ValueError(f"fixed_mode must be 'exert' or 'comp'; got {config.fixed_mode!r}")
            self._fixed_mode = MODE_EXERT if key == "exert" else MODE_COMP

        # Mode the episode STARTS in, and the mode it toggles to. Keeping both means the live mode
        # is a pure function of the episode clock -- no flip bookkeeping to get wrong on reset.
        self._mode_base = torch.zeros(n, dtype=torch.long, device=device)
        self._mode_alt = torch.ones(n, dtype=torch.long, device=device)
        self._toggle_at = torch.full((n,), -1, dtype=torch.long, device=device)

        # Live mode + published observation.
        self._mode = torch.zeros(n, dtype=torch.long, device=device)
        self._mode_onehot = torch.zeros(n, NUM_MODES, device=device)

        # Gates handed to the sibling components. Allocated once, mutated in place -- never
        # reassigned, or the siblings would keep a stale tensor.
        self._exert_gate = torch.zeros(n, 1, device=device)
        self._comp_gate = torch.zeros(n, 1, device=device)

        # Published training-only channels. The torque twins are allocated unconditionally and stay
        # exactly zero on a force-only run (both sibling components allocate their moment buffers the
        # same way, gated on their own enable_torque), so a force recipe that never reads them is
        # unaffected -- no config flag needed to keep the wrench channels resident.
        self._force_cmd_eff = torch.zeros(n, self._H, 3, device=device)
        self._torque_cmd_eff = torch.zeros(n, self._H, 3, device=device)
        self._wrench_priv = torch.zeros(n, self._H, 3, device=device)
        self._torque_priv = torch.zeros(n, self._H, 3, device=device)
        self._force_row = torch.zeros(n, self._H, self._n_dof, device=device)
        self._hand_pos_local = torch.zeros(n, self._H, 3, device=device)
        self._root_lin_vel = torch.zeros(n, 3, device=device)

        self._bound = False
        self._exert: Optional[object] = None
        self._comp: Optional[object] = None

        # Resolve the initial assignment now: reset() is not guaranteed to run before the first
        # observation build, and an unassigned mode would publish an all-zero flag.
        self._assign(torch.arange(n, device=device))
        self._refresh_mode()

    # ------------------------------------------------------------------ wiring
    def _bind(self) -> None:
        """Hand each sibling force component its gate tensor. Idempotent, runs once."""
        if self._bound:
            return
        comps = getattr(self.env, "control_manager", None)
        comps = getattr(comps, "components", {}) if comps is not None else {}
        self._exert = comps.get(self.config.exert_component)
        self._comp = comps.get(self.config.comp_component)
        if self._exert is not None:
            self._exert.external_gate = self._exert_gate
        if self._comp is not None:
            self._comp.external_gate = self._comp_gate
        self._bound = True

    # ------------------------------------------------------------------ mode assignment
    def _assign(self, env_ids: Tensor) -> None:
        """Draw the episode's starting mode, its alternate, and whether/when it toggles."""
        if env_ids.numel() == 0:
            return
        n, device = env_ids.numel(), self._device

        if self._fixed_mode is not None:
            self._mode_base[env_ids] = self._fixed_mode
            self._mode_alt[env_ids] = self._fixed_mode
            self._toggle_at[env_ids] = -1
            return

        base = torch.where(
            torch.rand(n, device=device) < self.config.exert_prob,
            torch.full((n,), MODE_EXERT, dtype=torch.long, device=device),
            torch.full((n,), MODE_COMP, dtype=torch.long, device=device),
        )
        self._mode_base[env_ids] = base
        self._mode_alt[env_ids] = (NUM_MODES - 1) - base  # the other mode

        toggles = torch.rand(n, device=device) < self.config.toggle_prob
        lo, hi = self.config.toggle_window_frac
        horizon = float(max(int(getattr(self.env, "max_episode_length", 0) or 0), 1))
        span = max(horizon * (hi - lo), 1.0)
        at = (horizon * lo + torch.rand(n, device=device) * span).long()
        self._toggle_at[env_ids] = torch.where(toggles, at, torch.full_like(at, -1))

    def _refresh_mode(self) -> None:
        """Recompute the live mode and the two gates from the episode clock.

        Cross-fade shape, for an env whose toggle fires at ``t0`` with ramp ``R``:
            t < t0        -> mode_base, gate 1
            t0 <= t < t0+R -> mode_base, gate 1 - (t-t0)/R      (outgoing fades out)
            t0+R <= t < t0+2R -> mode_alt, gate (t-t0-R)/R      (incoming fades in)
            t >= t0+2R    -> mode_alt, gate 1
        The flag therefore flips exactly where both gates are zero, so a mode change is never a
        force step -- it is a step in the flag only, which is the discontinuity the operator
        actually commands.
        """
        progress = self.env.progress_buf.long()
        has = self._toggle_at >= 0
        r = max(int(self.config.toggle_ramp_steps), 1)
        t = progress - self._toggle_at

        fading_out = has & (t >= 0) & (t < r)
        fading_in = has & (t >= r) & (t < 2 * r)
        tf = t.float()
        amp = torch.ones_like(tf)
        amp = torch.where(fading_out, 1.0 - tf / r, amp)
        amp = torch.where(fading_in, (tf - r) / r, amp)
        amp = amp.clamp(0.0, 1.0)

        self._mode = torch.where(has & (t >= r), self._mode_alt, self._mode_base)

        is_exert = (self._mode == MODE_EXERT).float()
        # copy_ (not assignment): the siblings hold references to these exact tensors.
        self._exert_gate.copy_((amp * is_exert).unsqueeze(-1))
        self._comp_gate.copy_((amp * (1.0 - is_exert)).unsqueeze(-1))

        self._mode_onehot.zero_()
        self._mode_onehot.scatter_(1, self._mode.unsqueeze(-1), 1.0)

    # ------------------------------------------------------------------ gathering
    def _gather(self) -> None:
        """Pull the per-branch quantities the student's observation and losses need.

        Reads the sibling components' buffers directly. They are in-repo and stable, and routing
        this through the context instead would impose a step-order constraint that the in-place
        gate design deliberately avoids.
        """
        self._force_cmd_eff.zero_()
        self._torque_cmd_eff.zero_()
        self._wrench_priv.zero_()
        self._torque_priv.zero_()
        self._force_row.zero_()

        # Fetched ONCE and shared: the achieved-state targets need it, and so does the torso->heading
        # rotation of the exertion branch's moment channels (see _torso_to_heading).
        rs = self.env.simulator.get_robot_state()
        frames = self._anchor_frames(rs)

        if self._exert is not None:
            f_eff = getattr(self._exert, "_F_cmd_eff", None)
            f_meas = getattr(self._exert, "_F_meas_local", None)
            g_row = getattr(self._exert, "_g_force_row", None)
            # ANGULAR twins. Both buffers exist whether or not the component's enable_torque is set
            # (force_track allocates them unconditionally) and are zero when it is not, so no branch
            # on the sibling's config is needed here. Read by getattr every step rather than cached:
            # force_track REASSIGNS _F_cmd_eff/_T_cmd_eff when it applies its feasibility caps.
            t_eff = getattr(self._exert, "_T_cmd_eff", None)
            t_meas = getattr(self._exert, "_T_meas_local", None)
            if f_eff is not None:
                self._force_cmd_eff.copy_(f_eff)
            if t_eff is not None:
                self._torque_cmd_eff.copy_(self._torso_to_heading(t_eff, frames))
            if f_meas is not None:
                # Load ON the hand is the REACTION to what the hand exerts, hence the sign.
                self._wrench_priv.sub_(f_meas)
            if t_meas is not None:
                # Same reaction convention as the force. force_track applies its force at the hand
                # body ORIGIN with no lever term, so -T_meas IS the total moment on the hand -- the
                # same quantity the compensation branch's M_tot is, which is what makes the two
                # branches' contributions to one target commensurable.
                self._torque_priv.sub_(self._torso_to_heading(t_meas, frames))
            if g_row is not None:
                self._force_row.copy_(g_row)

        if self._comp is not None:
            f_ext = getattr(self._comp, "_F_ext_local", None)
            t_ext = getattr(self._comp, "_tq_ext_local", None)
            if f_ext is not None:
                # Already the force applied TO the hand, and already zero on exertion envs (gated),
                # so the two branches simply add.
                self._wrench_priv.add_(f_ext)
            if t_ext is not None:
                # Already anchor-yaw (force_comp rotates by calc_heading_quat_inv) and already the
                # TOTAL moment applied at the hand origin -- the commanded external moment plus the
                # application-point lever term r x F -- so no conversion, and the two branches add.
                self._torque_priv.add_(t_ext)

        self._gather_achieved_state(rs, frames)

    # ------------------------------------------------------------------ frames
    def _anchor_frames(self, rs):
        """``(anchor_rot, heading_inv)`` for this step, or None before the sim has been stepped.

        ``anchor_rot`` is the FULL anchor (torso) orientation; ``heading_inv`` is its yaw-only
        inverse. Together they convert a torso-frame vector to the anchor-yaw (heading) frame."""
        rot = getattr(rs, "rigid_body_rot", None)
        if rot is None:
            return None
        anchor_rot = rot[:, self._anchor_idx]  # [N,4] xyzw
        return anchor_rot, calc_heading_quat_inv(anchor_rot, w_last=True)

    @staticmethod
    def _rot_hands(q: Tensor, v: Tensor) -> Tensor:
        """Rotate per-hand vectors v[N,H,3] by a per-env quaternion q[N,4] (w-last)."""
        qe = q.unsqueeze(1).expand(-1, v.shape[1], -1).reshape(-1, 4)
        return quat_rotate(qe, v.reshape(-1, 3), w_last=True).view_as(v)

    def _torso_to_heading(self, v: Tensor, frames) -> Tensor:
        """Re-express a TORSO-frame per-hand vector in the anchor-YAW (heading) frame.

        WHY THIS EXISTS. ``tasks.force_track`` keeps its MOMENT channels (``_T_dir_local``,
        ``_T_cmd_eff``, ``_T_meas_local``) in the FULL torso frame on purpose: it measures the twist
        with the full anchor divided out on both sides so the deliberate brace PITCH cancels instead
        of reading as a phantom twist. Its FORCE channels, and every channel in
        ``tasks.force_comp``, are anchor-YAW instead. Publishing both branches' moments raw would
        therefore hand the student's estimator ONE target expressed in TWO frames -- rotated relative
        to each other by exactly the torso roll/pitch, which under a brace is not small -- switched
        by the mode bit. So the exertion branch is converted here and everything this component
        publishes shares the heading frame: the force channels, the achieved-state targets, and now
        the moments.

        Composition is torso -> world (full anchor) -> heading (yaw-only inverse), i.e. the pure
        roll/pitch residual. Uses the robot's ACTUAL anchor orientation, not the reference's, so the
        label is in the frame the policy's own proprioception is expressed in.
        """
        if frames is None:
            return v
        anchor_rot, heading_inv = frames
        return self._rot_hands(heading_inv, self._rot_hands(anchor_rot, v))

    def _gather_achieved_state(self, rs, frames) -> None:
        """ACHIEVED hand position + root velocity in the anchor-yaw (heading) frame -- the UniFP
        concurrent-estimator targets. These are NOT force-branch quantities: they are read straight
        from the robot state and are live on BOTH modes, so they are computed unconditionally.

        Frame: the same heading (yaw-only anchor) frame the hand-force channels use, so the whole
        auxiliary target vector shares one convention. Position is anchor-RELATIVE so it is invariant
        to global translation; velocity is only rotated (a spatial rate has no origin)."""
        pos = getattr(rs, "rigid_body_pos", None)
        if pos is None or frames is None:
            return  # setup dummy pass before the sim is stepped; leave the zeros
        _, heading_inv = frames

        anchor_pos = pos[:, self._anchor_idx].unsqueeze(1)  # [N,1,3]
        rel = pos[:, self._hand_ids] - anchor_pos  # [N,H,3] world, anchor-relative
        hi = heading_inv.unsqueeze(1).expand(-1, self._H, -1).reshape(-1, 4)
        self._hand_pos_local.copy_(quat_rotate(hi, rel.reshape(-1, 3), w_last=True).reshape(-1, self._H, 3))

        vel = getattr(rs, "rigid_body_vel", None)
        if vel is not None:
            self._root_lin_vel.copy_(quat_rotate(heading_inv, vel[:, 0], w_last=True))
        else:
            self._root_lin_vel.zero_()

    # ------------------------------------------------------------------ lifecycle
    def reset(self, env_ids: Tensor):
        if env_ids.numel() == 0:
            return
        self._bind()
        self._assign(env_ids)
        self._refresh_mode()

    def step(self):
        self._bind()
        self._refresh_mode()
        self._gather()

    def populate_context(self, ctx: "EnvContext") -> None:
        ctx.task_mode = TaskModeContext(
            mode_onehot=self._mode_onehot,
            force_cmd_eff=self._force_cmd_eff,
            torque_cmd_eff=self._torque_cmd_eff,
            exert_gate=self._exert_gate,
            comp_gate=self._comp_gate,
            wrench_priv=self._wrench_priv,
            torque_priv=self._torque_priv,
            force_row=self._force_row,
            hand_pos_local=self._hand_pos_local,
            root_lin_vel=self._root_lin_vel,
        )

    # ------------------------------------------------------------------ accessors
    @property
    def mode(self) -> Tensor:
        """Live per-env mode [N] (long). The agent selects its teacher label with this."""
        return self._mode
