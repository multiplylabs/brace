"""Exertion fidelity and brace-tracking statistics, collected by wrapping ``env.step``.

Force exertion asks two questions that the mimic evaluator does not answer:

1. **Did the robot produce the force it was asked for?** The virtual contact reports a
   measured force ``F_meas = K_v * p`` from how far the hand leads the moving reference
   anchor along the push axis, so ``n_hat . (F_meas - F_cmd)`` is the signed force error in
   newtons -- the quantity the force reward is built on.
2. **Did it hold the braced pose while doing so?** The whole-body IK publishes ``x_priv``,
   the reference reconfigured to carry the reaction: the pushed hand displaced by the lead,
   the CoM leaned to balance the moment, the legs reconfigured under planted feet. Tracking
   error against ``x_priv`` is a different question from tracking error against the raw
   clip, and it is the one that matters here -- a policy that ignores the brace and tracks
   the original pose is failing at the task even when its MPJPE against the clip looks good.

Both are read off the environment rather than the policy, so the same numbers are collected
for any tracker the harness can step -- no adapter cooperation required.

Two masks keep the averages honest, and both matter:

``active``
    A hand contributes only when it carries a nonzero command AND the episode has it in
    contact. A free-space hand (``no_contact_prob``) is commanded a force it cannot
    produce by construction; averaging its 100% error into the result would measure the
    sampler, not the policy.

``alive``
    Frames are counted only up to an environment's first termination, matching the mimic
    evaluator's pre-failure convention. Without it a fallen robot exerting nothing would
    dominate every average, and the fallen frames would be counted once per force level.

A settling window is reported alongside the all-frame figures, and for force tracking it is
the number to read. An episode begins with the robot placed on the reference and the virtual
contact live from the first frame, so the hand has not yet travelled the lead ``F_cmd/K_v``
that produces the commanded force -- the opening frames measure a step response, not
tracking. ``settle_steps`` (0.5 s by default) excludes them. Both figures are emitted because
the difference between them is itself informative: a policy whose all-frame and settled
errors agree never converged.
"""
from __future__ import annotations

from typing import Dict, Optional

import torch
from torch import Tensor


class ForceExertionMetrics:
    """Accumulates per-step exertion statistics over an evaluation run."""

    def __init__(self, env, hand_body_names=("left_rubber_hand", "right_rubber_hand"), settle_steps: int = 25):
        self._env = env
        self._settle_steps = settle_steps
        # The context publishes the DIAL (what the policy is told to exert); the spring's error
        # term is computed against the EFFECTIVE command, which the control caps per pose by the
        # actuator torque cone, the reachable lead and the balance envelope. Scoring against the
        # dial would charge a policy for force the robot provably cannot produce in that pose, so
        # the effective command is read off the component and used as the target.
        self._control = env.control_manager.components.get("hand_force")
        self._device = env.device
        body_names = list(env.robot_config.kinematic_info.body_names)
        self._hand_ids = torch.tensor(
            [body_names.index(n) for n in hand_body_names], device=self._device, dtype=torch.long
        )
        # Latched per-env liveness; an env is live from reset until its first termination.
        self._alive = torch.ones(env.num_envs, dtype=torch.bool, device=self._device)
        self._episode_step = torch.zeros(env.num_envs, dtype=torch.long, device=self._device)
        # Accumulated PER CLIP rather than as one scalar. Every reported number is a sum over
        # this axis, so the totals are identical to a scalar accumulator's -- but keeping the
        # axis means a metric can be re-averaged over any SUBSET of clips afterwards, offline,
        # without re-running the evaluation. See ``per_clip`` and eval/recompute_subset.py.
        self._num_motions = int(env.motion_lib.num_motions())
        self._sums: Dict[str, Tensor] = {}
        self._counts: Dict[str, Tensor] = {}
        self._attached = False
        self._evaluator = None

    def bind_evaluator(self, evaluator) -> None:
        """Use evaluation failures and clip lengths, not only environment terminations."""
        self._evaluator = evaluator

    def _live(self) -> Tensor:
        live = self._alive.clone()
        manager = self._env.motion_manager
        live &= manager.motion_times < self._env.motion_lib.get_motion_length(manager.motion_ids)
        evaluator = self._evaluator
        if evaluator is not None:
            failed = getattr(evaluator, "_motion_failed", None)
            if failed is not None:
                local_ids = evaluator._global_to_local[manager.motion_ids]
                live &= (local_ids >= 0) & ~failed[local_ids.clamp_min(0)]
            episode = getattr(evaluator, "_episode_ctx", None)
            if episode is not None:
                # MimicEvaluator assigns the current batch to envs 0..batch_size-1.
                batch_size = episode.motion_ids.numel()
                live[batch_size:] = False
                live[:batch_size] &= self._episode_step[:batch_size] < episode.frame_limits
        return live

    # ------------------------------------------------------------------ accumulation
    def _add(self, key: str, values: Tensor, mask: Tensor) -> None:
        """Accumulate ``values`` where ``mask``, tracking the count for a true mean.

        Both are scattered onto the clip axis by the motion each env is currently playing, so
        ``sum()`` reproduces the global figure and any clip mask gives that subset's figure.
        """
        if key not in self._sums:
            zero = torch.zeros(self._num_motions, dtype=torch.float64, device=self._device)
            self._sums[key], self._counts[key] = zero.clone(), zero.clone()
        selected = values[mask]
        if not selected.numel():
            return
        ids = self._env.motion_manager.motion_ids.unsqueeze(-1).expand_as(values)[mask]
        self._sums[key].index_add_(0, ids.long(), selected.double())
        self._counts[key].index_add_(0, ids.long(), torch.ones_like(selected, dtype=torch.float64))

    def per_clip(self) -> Dict[str, Tensor]:
        """The raw per-clip sums and counts, for the offline re-averaging path."""
        out = {}
        for key in self._sums:
            out[f"sum/{key}"] = self._sums[key].cpu()
            out[f"count/{key}"] = self._counts[key].cpu()
        return out

    def _observe(self) -> None:
        """Read the live context once, before the environment steps."""
        context = self._env.context
        hand_force = getattr(context, "hand_force", None)
        if hand_force is None:
            return

        force_cmd, force_meas = hand_force.force_cmd, hand_force.force_meas
        if force_cmd is None:
            return

        dial_mag = force_cmd.norm(dim=-1)  # [N, 2] newtons, what the policy is told
        effective = getattr(self._control, "_F_cmd_eff", None)
        cmd_mag = dial_mag if effective is None else effective.norm(dim=-1)
        contact = hand_force.contact
        commanded = cmd_mag > 0
        if contact is not None:
            commanded = commanded & (contact > 0.5)
        live_env = self._live()
        active = commanded & live_env.unsqueeze(-1)
        # The same mask past the step response, where "did it hold the commanded force" is a
        # fair question to ask of the numbers.
        settled = active & (self._episode_step >= self._settle_steps).unsqueeze(-1)

        # force_err is the SIGNED along-axis error n_hat . (F_meas - F_cmd): negative means
        # the robot is under-producing, which is the interesting direction here.
        # Both vectors are in the torso-yaw frame. The control's published force_err
        # uses the dial in constant-force mode, but the effective command elsewhere.
        # Compute explicitly instead of relying on that mode-dependent convention.
        direction = force_cmd / dial_mag.clamp_min(1e-6).unsqueeze(-1)
        produced = (force_meas * direction).sum(-1)
        signed = produced - cmd_mag
        dial_signed = produced - dial_mag
        for prefix, mask in (("", active), ("settled_", settled)):
            self._add(f"{prefix}force_dial_err_abs_N", dial_signed.abs(), mask)
            self._add(f"{prefix}force_dial_err_signed_N", dial_signed, mask)
            self._add(f"{prefix}force_dial_cmd_N", dial_mag, mask)
            self._add(f"{prefix}force_dial_within_20pct", (dial_signed.abs() <= 0.2 * dial_mag).float(), mask)
        self._add("force_err_signed_N", signed, active)
        self._add("force_err_abs_N", signed.abs(), active)
        self._add("settled_force_err_signed_N", signed, settled)
        self._add("settled_force_err_abs_N", signed.abs(), settled)
        self._add("settled_force_err_sq_N2", signed.square(), settled)
        self._add("settled_force_cmd_N", cmd_mag, settled)
        self._add("settled_force_meas_along_n_N", produced, settled)
        # Relative error is normalized PER SAMPLE, against that step's effective command --
        # not by dividing a mean error by a mean command. The effective command varies step to
        # step with the pose-dependent cap, so the two differ, and only the per-sample form is
        # the error "as a fraction of what was actually asked for".
        relative = signed.abs() / cmd_mag.clamp_min(1e-6)
        self._add("settled_force_err_rel", relative, settled)
        self._add("settled_force_err_rel_sq", relative.square(), settled)
        for pct in (10, 20, 50):
            self._add(f"settled_force_within_{pct}pct", (relative <= pct / 100).float(), settled)
        self._add("force_err_sq_N2", signed.square(), active)
        self._add("force_cmd_effective_N", cmd_mag, active)
        self._add("force_cmd_dial_N", dial_mag, active)
        # How much of the dial the pose actually permits: 1.0 means nothing was capped away.
        self._add("force_cmd_feasible_frac", cmd_mag / dial_mag.clamp_min(1e-6), active)
        # Produced force along the push axis, SIGNED. Not a dot product of the two published
        # vectors: force_meas is in the torso-yaw frame while n_hat_w is in world, so dotting
        # them is meaningless. The push axis is by construction the commanded direction, so
        # n_hat . F_cmd is just the command magnitude and the identity
        #     n_hat . F_meas = force_err + |F_cmd|
        # recovers the produced force exactly, in whatever frame the error was computed.
        self._add("force_produced_along_n_N", produced, active)
        self._add("settled_force_produced_along_n_N", produced, settled)
        # The magnitude runs higher than the signed mean because the contact is two-sided:
        # a hand that trails the anchor is pulled back, which registers as negative along-axis
        # force. The gap between the two is a variance signal, not a bookkeeping error.
        self._add("force_meas_mag_N", force_meas.norm(dim=-1), active)
        # Relative error per active hand, the scale-free version of the same quantity.
        all_relative = signed.abs() / cmd_mag.clamp_min(1e-6)
        self._add("force_err_rel", all_relative, active)
        self._add("force_err_rel_sq", all_relative.square(), active)
        self._add("force_within_20pct", (all_relative <= 0.2).float(), active)

        # Torque (moment) channel -- the angular twin of the force block above, active only when the
        # wrench policy is exerting a commanded moment (enable_torque + a nonzero torque command).
        # torque_err is the signed along-axis error m_hat . (T_meas - T_cmd); the effective command
        # is the moment cone / balance-capped dial, mirroring _F_cmd_eff.
        torque_cmd = getattr(hand_force, "torque_cmd", None)
        if torque_cmd is not None:
            t_dial = torque_cmd.norm(dim=-1)  # [N,2] N.m, the moment the policy is told
            t_eff = getattr(self._control, "_T_cmd_eff", None)
            t_cmd = t_dial if t_eff is None else t_eff.norm(dim=-1)
            t_commanded = t_cmd > 1e-4
            if contact is not None:
                t_commanded = t_commanded & (contact > 0.5)
            t_active = t_commanded & self._alive.unsqueeze(-1)
            t_settled = t_active & (self._episode_step >= self._settle_steps).unsqueeze(-1)
            t_signed = hand_force.torque_err  # signed along-axis moment error (N.m)
            self._add("torque_err_signed_Nm", t_signed, t_active)
            self._add("torque_err_abs_Nm", t_signed.abs(), t_active)
            self._add("torque_cmd_effective_Nm", t_cmd, t_active)
            self._add("torque_cmd_dial_Nm", t_dial, t_active)
            self._add("torque_cmd_feasible_frac", t_cmd / t_dial.clamp_min(1e-6), t_active)
            self._add("torque_produced_along_m_Nm", t_signed + t_cmd, t_active)
            t_rel = t_signed.abs() / t_cmd.clamp_min(1e-6)
            self._add("torque_err_rel", t_rel, t_active)
            self._add("torque_within_20pct", (t_rel <= 0.2).float(), t_active)
            self._add("settled_torque_err_abs_Nm", t_signed.abs(), t_settled)
            self._add("settled_torque_err_signed_Nm", t_signed, t_settled)
            self._add("settled_torque_cmd_Nm", t_cmd, t_settled)
            self._add("settled_torque_err_rel", t_rel, t_settled)

        # Brace tracking: distance from each body to its whole-body-IK target. Reported both
        # globally and root-relative, and the root-relative one is the meaningful figure: the
        # global distance inherits whatever world-position drift the tracker already has, which
        # for a velocity-tracking policy is hundreds of millimetres and has nothing to do with
        # whether it adopted the brace. Same argument as MPJPE-G against MPJPE-L.
        x_priv = hand_force.x_priv_bodies
        if x_priv is not None:
            body_pos = context.current.rigid_body_pos
            per_body = (body_pos - x_priv).norm(dim=-1)  # [N, B] metres
            live = live_env.unsqueeze(-1).expand_as(per_body)
            self._add("brace_err_global_m", per_body, live)

            local_robot = body_pos - body_pos[:, 0:1]
            local_priv = x_priv - x_priv[:, 0:1]
            per_body_local = (local_robot - local_priv).norm(dim=-1)
            self._add("brace_err_local_m", per_body_local, live)
            hands_local = per_body_local[:, self._hand_ids]
            hands_live = live_env.unsqueeze(-1).expand_as(hands_local)
            self._add("brace_err_hands_local_m", hands_local, hands_live)
            settled_live = live & (self._episode_step >= self._settle_steps).unsqueeze(-1)
            self._add("settled_brace_err_local_m", per_body_local, settled_live)
            self._add(
                "settled_brace_err_hands_local_m",
                hands_local,
                hands_live & (self._episode_step >= self._settle_steps).unsqueeze(-1),
            )
            # The same bodies against the UNBRACED clip, so the two references can be compared
            # on one scale: how far the brace asks the robot to move from the original motion.
            ref = getattr(context, "mimic", None)
            if ref is not None and getattr(ref, "ref_state", None) is not None:
                # How far the brace itself moves the reference -- the size of the thing the
                # policy is being asked to follow, root-relative so it is on the same scale.
                ref_pos = ref.ref_state.rigid_body_pos
                local_ref = ref_pos - ref_pos[:, 0:1]
                self._add("brace_offset_from_clip_m", (local_priv - local_ref).norm(dim=-1), live)

    # ------------------------------------------------------------------ wiring
    def attach(self) -> None:
        """Wrap the env instance's ``step`` and ``reset`` (never the ProtoMotions class)."""
        if self._attached:
            return
        self._attached = True
        original_step, original_reset = self._env.step, self._env.reset

        def step_with_metrics(action, *pos, **kw):
            self._observe()  # the state the policy just acted on, before physics
            out = original_step(action, *pos, **kw)
            terminate = out[3] if isinstance(out, tuple) and len(out) > 3 else None
            if terminate is not None:
                self._alive &= ~terminate.bool()
            self._episode_step += 1
            return out

        def reset_with_metrics(env_ids=None, *pos, **kw):
            if env_ids is None:
                self._alive[:] = True
                self._episode_step[:] = 0
            else:
                self._alive[env_ids] = True
                self._episode_step[env_ids] = 0
            return original_reset(env_ids, *pos, **kw)

        self._env.step = step_with_metrics
        self._env.reset = reset_with_metrics

    # ------------------------------------------------------------------ reporting
    def results(self) -> Dict[str, float]:
        """Means over every counted sample, plus the derived summary quantities."""
        totals = {k: (float(self._sums[k].sum()), float(self._counts[k].sum())) for k in self._sums}
        out = {k: s / c for k, (s, c) in totals.items() if c > 0}
        samples = totals.get("force_err_abs_N", (0.0, 0.0))[1]
        out["force_active_hand_steps"] = samples
        if "force_err_sq_N2" in out:
            out["force_err_rms_N"] = out.pop("force_err_sq_N2") ** 0.5
        if "settled_force_err_sq_N2" in out:
            out["settled_force_err_rms_N"] = out.pop("settled_force_err_sq_N2") ** 0.5
        if "settled_force_cmd_N" in out and "settled_force_err_abs_N" in out:
            out["settled_force_err_pct_of_cmd"] = (
                100.0 * out["settled_force_err_abs_N"] / max(out["settled_force_cmd_N"], 1e-6)
            )
        for key in list(out):
            if key.endswith("pct") and "_within_" in key:
                out[key] = 100.0 * out[key]
        for prefix in ("force", "settled_force"):
            key = f"{prefix}_err_rel_sq"
            if key in out:
                out[f"{prefix}_err_rel_rms"] = out.pop(key) ** 0.5
        if "force_cmd_effective_N" in out and "force_err_abs_N" in out:
            # Mean-normalized error: the headline "how many percent off" number.
            out["force_err_pct_of_cmd"] = 100.0 * out["force_err_abs_N"] / max(out["force_cmd_effective_N"], 1e-6)
        for key in (
            "brace_err_global_m",
            "brace_err_local_m",
            "brace_err_hands_local_m",
            "brace_offset_from_clip_m",
            "settled_brace_err_local_m",
            "settled_brace_err_hands_local_m",
        ):
            if key in out:
                out[key.replace("_m", "_mm")] = 1000.0 * out.pop(key)
        return out
