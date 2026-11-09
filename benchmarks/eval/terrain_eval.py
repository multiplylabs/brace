# SPDX-License-Identifier: Apache-2.0
"""Terrain-aware scoring for the tracker benchmark: score against the SLOPE-ADAPTED reference.

On flat ground the reference a tracker is handed and the reference it is graded on are the same
tensor. On a slope they are not, and conflating them produces a table where every method scores
zero for a reason that has nothing to do with the method.

WHAT THE ENVIRONMENT ALREADY DOES. ``MimicControl`` lifts the flat clip rigidly in Z each step
(``get_spawn_to_ref_pose_offset_with_terrain_height_correction``) by however much is needed for no
reference body to sit under the surface. So the reference climbs the hill, but it climbs it as a
rigid body: on a grade the uphill foot lands on the surface and the downhill foot floats, the soles
stay level with the world instead of the slope, and the legs keep their flat-ground configuration.

WHAT THE POLICY IS ACTUALLY ASKED TO HOLD is the terrain-conformed reference ``x_priv``
(``tasks.terrain_force.control.TerrainForceControl`` -> ``ctx.terrain_brace``): the whole-body IK's
re-plant of that clip onto the local slope -- feet on the surface, soles conformed to the normal,
torso held upright, legs reconfigured, and in exertion mode the force brace composed on top. That is
the trajectory the benchmark asks for ("transform it to align with slope ... report relative to the
slope transformed trajectory"), and it is the one this module binds every metric and every success
term to.

The rigidly-lifted clip is NOT thrown away: the evaluator reports all four tracking metrics against
it too, under a ``_xref`` suffix (``aux_ref_path``). The gap between the two columns is the size of
the conform, which is what a reader needs in order to judge whether scoring against ``x_priv``
flattered anybody.

WHY THE THRESHOLDS MOVE. The success criterion is SONIC's: root height within 0.25 m, root
orientation within 1 rad, end-effector heights within 0.25 m, any one violation ending the clip.
Those were set against a flat-ground reference that is exactly reachable. The conformed reference on
a hill is only approximately reachable -- the IK is damped and clamped (``max_priv_delta``), the
slope under a swing foot changes between footfalls, and the conform is quasi-static while the clip is
not -- so a 0.25 m ceiling charges a competent policy for the reference's own residual and every row
collapses toward zero. ``TERRAIN_*`` below relax the two height terms to 0.35 m and leave the
orientation term where it is (1 rad is 57 degrees, already loose, and tilt is the thing a slope
policy must get right). Relaxing is a change to the criterion, so terrain numbers are comparable
within these tables and NOT against the flat ones; every run prints the thresholds it used.
"""

# Every import here is function-local for the same reason as in run_baseline.py, which is this
# module's only caller: torch, IsaacLab and the ProtoMotions env modules have a load ORDER that
# keeps the process alive (onnxruntime first, ProtoMotions after the simulator launch), and a
# module-level import here would pull that graph in at whatever point the CLI happened to import
# this file. PLC0415 flags all of them.
# ruff: noqa: PLC0415
import math
from typing import Dict, Optional

# Relaxed success thresholds for terrain. See the module docstring for why 0.25 does not transfer.
TERRAIN_ANCHOR_HEIGHT_THRESHOLD = 0.35  # m, root height error
TERRAIN_EE_HEIGHT_THRESHOLD = 0.35  # m, end-effector height error
TERRAIN_ANCHOR_ORI_THRESHOLD = 1.0  # rad, unchanged from SONIC's

# Context path of the terrain-conformed body positions, for the evaluator's ``ref_path``.
XPRIV_POS_PATH = "terrain_brace.x_priv_bodies"
# ... and of the rigidly-lifted flat clip, kept as the evaluator's ``aux_ref_path``.
XREF_POS_PATH = "mimic.ref_state.rigid_body_pos"


def xpriv_evaluation_components(
    body_names,
    anchor_height_threshold: float = TERRAIN_ANCHOR_HEIGHT_THRESHOLD,
    anchor_ori_threshold: float = TERRAIN_ANCHOR_ORI_THRESHOLD,
    ee_height_threshold: float = TERRAIN_EE_HEIGHT_THRESHOLD,
) -> Dict[str, object]:
    """The flat benchmark's evaluation components, rebound to ``x_priv`` at terrain thresholds.

    Same seven names as the flat set, so log keys, the table extractor and the per-clip dumps are
    unchanged -- only the reference each one differences against, and the two height thresholds.
    Exactly the same three components carry a threshold, so ``success_rate`` keeps the FORM of
    SONIC's criterion: root height, root orientation, end-effector height, any one ends the clip.
    """
    from protomotions.envs.context_views import EnvContext
    from protomotions.envs.mdp_component import MdpComponent
    from protomotions.envs.terminations.sonic_tracking import (
        anchor_ori_error_angle,
        body_height_max_error,
        resolve_body_indices,
    )
    from protomotions.envs.terminations.tracking import (
        anchor_height_error_value,
        max_body_pos_error,
        mean_body_pos_error,
        mean_body_rot_error,
        relative_body_pos_max_error,
    )
    from tasks.terrain_mimic.context import TerrainBrace

    pos, rot = TerrainBrace.x_priv_bodies, TerrainBrace.x_priv_rot

    return {
        # --- the three thresholded terms: these and only these define success.
        "sonic_anchor_height": MdpComponent(
            compute_func=anchor_height_error_value,
            dynamic_vars={
                "current_anchor_pos": EnvContext.current.anchor_pos,
                "ref_rigid_body_pos": pos,
                "anchor_idx": EnvContext.mimic.anchor_idx,
            },
            static_params={"threshold": anchor_height_threshold},
        ),
        "sonic_anchor_ori": MdpComponent(
            compute_func=anchor_ori_error_angle,
            dynamic_vars={
                "current_anchor_rot": EnvContext.current.anchor_rot,
                "ref_rigid_body_rot": rot,
                "anchor_idx": EnvContext.mimic.anchor_idx,
            },
            static_params={"threshold": anchor_ori_threshold},
        ),
        "sonic_ee_height": MdpComponent(
            compute_func=body_height_max_error,
            dynamic_vars={
                "current_rigid_body_pos": EnvContext.current.rigid_body_pos,
                "ref_rigid_body_pos": pos,
            },
            static_params={
                "body_indices": resolve_body_indices(body_names),
                "threshold": ee_height_threshold,
            },
        ),
        # --- reported, never thresholded: diagnostics, moved to x_priv so they describe the same
        # target the success terms do.
        "local_body_error": MdpComponent(
            compute_func=relative_body_pos_max_error,
            dynamic_vars={
                "current_rigid_body_pos": EnvContext.current.rigid_body_pos,
                "ref_rigid_body_pos": pos,
                "current_anchor_pos": EnvContext.current.anchor_pos,
                "current_anchor_rot": EnvContext.current.anchor_rot,
                "ref_rigid_body_rot": rot,
                "anchor_idx": EnvContext.mimic.anchor_idx,
            },
        ),
        "gt_error": MdpComponent(
            compute_func=mean_body_pos_error,
            dynamic_vars={
                "current_rigid_body_pos": EnvContext.current.rigid_body_pos,
                "ref_rigid_body_pos": pos,
            },
        ),
        "gr_error": MdpComponent(
            compute_func=mean_body_rot_error,
            dynamic_vars={
                "current_rigid_body_rot": EnvContext.current.rigid_body_rot,
                "ref_rigid_body_rot": rot,
            },
        ),
        "max_joint_error": MdpComponent(
            compute_func=max_body_pos_error,
            dynamic_vars={
                "current_rigid_body_pos": EnvContext.current.rigid_body_pos,
                "ref_rigid_body_pos": pos,
            },
        ),
    }


def configure_terrain_evaluator(
    agent_config,
    robot_config,
    anchor_height_threshold: float = TERRAIN_ANCHOR_HEIGHT_THRESHOLD,
    anchor_ori_threshold: float = TERRAIN_ANCHOR_ORI_THRESHOLD,
    ee_height_threshold: float = TERRAIN_EE_HEIGHT_THRESHOLD,
) -> Dict[str, float]:
    """Point the checkpoint's evaluator at ``x_priv`` and let episodes spawn ON the terrain.

    Mutates the evaluator CONFIG, which both the adapter path and our own agent build from, so the
    two sides of the comparison cannot end up with different criteria. Returns the settings it
    applied, for the run's own report.
    """
    evaluator = agent_config.evaluator
    evaluator.evaluation_components = xpriv_evaluation_components(
        robot_config.kinematic_info.body_names,
        anchor_height_threshold=anchor_height_threshold,
        anchor_ori_threshold=anchor_ori_threshold,
        ee_height_threshold=ee_height_threshold,
    )
    # The four SONIC tracking metrics move with the success terms; the rigidly-lifted clip stays on
    # as a second, suffixed column so the size of the conform is visible in every run.
    evaluator.ref_path = XPRIV_POS_PATH
    evaluator.aux_ref_path = XREF_POS_PATH
    evaluator.aux_metric_suffix = "_xref"
    # Without this the mimic evaluator spawns every clip on the terrain's FLAT cells and the whole
    # run is a flat run wearing a terrain config.
    evaluator.spawn_flat = False
    return {
        "anchor_height_threshold_m": anchor_height_threshold,
        "anchor_ori_threshold_rad": anchor_ori_threshold,
        "ee_height_threshold_m": ee_height_threshold,
    }


def restrict_spawn_to_graded_levels(env, min_level: int, seed: int = 0) -> Dict[str, float]:
    """Spawn only in curriculum levels ``>= min_level``, at the SAME cells for every method.

    Two jobs, and the second is what makes a grade comparison mean anything.

    ``Terrain.curriculum`` sets a subterrain's slope from ``difficulty = level_idx / num_levels``,
    so **level 0 is always dead flat** whatever the terrain proportions say. With the shipped five
    levels the ladder is 0.00/0.08/0.16/0.24/0.32 (0°, 4.6°, 9.1°, 13.5°, 17.7°) and a uniform draw
    puts a fifth of the clips on level ground before the pyramids' 3 m centre platforms are counted.
    Measured, that came out as 27% of clips below 1° of grade and another 18% below 4° — a terrain
    benchmark whose headline row is nearly half flat, which is a diluted flat benchmark rather than
    a terrain one.

    OFF THE FLAT ROWS. ``Terrain.curriculum`` sets a subterrain's slope from
    ``difficulty = level_idx / num_levels``, so level 0 is dead flat whatever the terrain
    proportions say. The levels are laid out as x-bands and the terrain already labels every
    walkable x cell with its level (``walkable_x_level``), so this is a filter on that, not new
    geometry.

    THE SAME CELLS EVERY RUN. The stock draw is ``np.random.randint``, so each method's run lands
    its clips on its own terrain -- clip 7 is on a 3 degree slope for one tracker and 17 for the
    next. Every per-grade comparison across methods is then between different ground, which is a
    confound wearing the costume of a result. Seeding a fresh generator per CALL fixes it: the
    evaluator resets its batches in the same order with the same clips for every method, so call
    *k* draws the same cells for the same clips, and the walked grade becomes a property of the
    benchmark rather than of the run. It is the same discipline ``recompute_subset.py`` relies on
    for its reference-side filters.

    Wraps the terrain INSTANCE, so nothing changes for anyone else. ``sample_flat=True`` still goes
    to the original, which keeps the mimic evaluator's flat-spawn default working.
    """
    import numpy as np
    import torch

    terrain = env.terrain
    levels = getattr(terrain, "walkable_x_level", None)
    if levels is None:
        raise ValueError(
            "this terrain exposes no walkable_x_level, so spawn levels cannot be restricted; "
            "pass --terrain-min-level 0 to draw uniformly instead."
        )
    keep = (levels >= int(min_level)).nonzero(as_tuple=True)[0]
    if keep.numel() == 0:
        raise ValueError(
            f"--terrain-min-level {min_level} leaves no walkable cells; the terrain has "
            f"{int(levels.max()) + 1} curriculum levels."
        )

    original = terrain.sample_valid_locations
    x_coords, y_coords = terrain.walkable_x_coords, terrain.walkable_y_coords
    calls = {"n": 0}

    def _hash(values, salt):
        """Stable 64-bit mix of a clip id, so a clip's cell never depends on run order."""
        h = (values.astype(np.uint64) + np.uint64(0x9E3779B97F4A7C15)) * np.uint64(0xBF58476D1CE4E5B9)
        h ^= h >> np.uint64(31)
        h = (h + np.uint64(int(seed) * 0x94D049BB133111EB + salt)) * np.uint64(0x94D049BB133111EB)
        return h ^ (h >> np.uint64(29))

    def sample_graded(num_envs, sample_flat=False):
        if sample_flat:
            return original(num_envs, sample_flat=True)
        calls["n"] += 1
        # Key the cell to the CLIP, not to the call. Keying it to the call would tie a clip's
        # terrain to how many resets had happened first, and the number of mid-episode resets
        # depends on how often the policy failed -- so a worse tracker would get a different hill
        # from a better one and the per-grade tables would compare different ground.
        ids = getattr(env.motion_manager, "motion_ids", None)
        if ids is not None and ids.shape[0] == num_envs:
            raw = ids.detach().cpu().numpy()
            xi = torch.as_tensor((_hash(raw, 1) % np.uint64(keep.numel())).astype(np.int64), device=keep.device)
            yi = torch.as_tensor(
                (_hash(raw, 2) % np.uint64(y_coords.shape[0])).astype(np.int64), device=y_coords.device
            )
        else:
            # Partial reset (a subset of envs, post-failure): the clip ids no longer line up with
            # the envs being placed, and these spawns are not scored. A seeded draw is enough.
            rng = np.random.default_rng([int(seed), calls["n"]])
            xi = torch.as_tensor(rng.integers(0, keep.numel(), num_envs), device=keep.device)
            yi = torch.as_tensor(rng.integers(0, y_coords.shape[0], num_envs), device=y_coords.device)
        locs = torch.stack([x_coords[keep[xi]], y_coords[yi]], dim=-1)
        assert terrain.is_valid_spawn_location(locs).all(), "Invalid graded spawn locations"
        return locs

    terrain.sample_valid_locations = sample_graded
    num_levels = int(levels.max()) + 1
    return {
        "min_level": int(min_level),
        "num_levels": num_levels,
        "spawn_seed": int(seed),
        # What the generator's ladder implies for the retained levels, before the platforms and the
        # robot's own wandering are counted -- the run's own slope_* numbers are the measured truth.
        "nominal_grade_deg_min": round(math.degrees(math.atan(0.4 * min_level / num_levels)), 1),
        "nominal_grade_deg_max": round(math.degrees(math.atan(0.4 * (num_levels - 1) / num_levels)), 1),
    }


class TerrainSlopeStats:
    """Per-clip ground slope under the robot, so a table can be stratified by grade.

    A single success number over a mixed terrain answers "how did it do on the hills we happened to
    draw" rather than "how does it do as the hill steepens", and the second question is the one
    worth asking. This records, per clip, the mean and peak terrain slope actually walked over,
    which (through the per-clip dump) lets any grade band be re-scored offline without re-running
    anything on a GPU.

    Accumulates over the same frame window the tracking metrics use -- up to a clip's first
    threshold violation -- by wrapping the evaluator INSTANCE's ``_check_eval_components``, so
    nothing about the evaluator's behaviour changes for anyone else.
    """

    def __init__(self, env, evaluator, probe_dist: float = 0.3):
        self.env = env
        self.evaluator = evaluator
        self.probe_dist = float(probe_dist)
        self._sum = None
        self._max = None
        self._count = None

    HOOK = "_check_eval_components"

    def attach(self) -> None:
        original = getattr(self.evaluator, self.HOOK)

        def check_recording(env_ids, step_idx, *pos, **kw):
            try:
                self._record(env_ids, step_idx)
            except Exception as exc:  # a diagnostic must never take the measurement down
                print(f"  terrain slope stats disabled: {exc}")
                setattr(self.evaluator, self.HOOK, original)
            return original(env_ids, step_idx, *pos, **kw)

        setattr(self.evaluator, self.HOOK, check_recording)

    def _slope_angle(self, xy):
        """Local terrain slope magnitude at world XY ``[N,2]`` -> radians ``[N]``.

        Central differences over ``probe_dist``, matching the conformer's own slope probe
        (``tasks.terrain_mimic.control._TerrainConformer._slope``) so the recorded grade is the one
        the reference was conformed to.
        """
        import torch

        d = self.probe_dist
        off = torch.tensor([[d, 0.0], [-d, 0.0], [0.0, d], [0.0, -d]], device=xy.device)
        probes = (xy.unsqueeze(1) + off.unsqueeze(0)).reshape(-1, 2)
        loc = torch.cat([probes, torch.zeros_like(probes[:, :1])], dim=-1)
        heights = self.env.terrain.get_ground_heights(loc).reshape(-1, 4)
        dhdx = (heights[:, 0] - heights[:, 1]) / (2.0 * d)
        dhdy = (heights[:, 2] - heights[:, 3]) / (2.0 * d)
        return torch.atan(torch.sqrt(dhdx * dhdx + dhdy * dhdy))

    def _record(self, env_ids, step_idx) -> None:
        import torch

        episode = getattr(self.evaluator, "_episode_ctx", None)
        failed = getattr(self.evaluator, "_motion_failed", None)
        if episode is None or failed is None:
            return
        if self._sum is None:
            num_clips = failed.shape[0]
            self._sum = torch.zeros(num_clips, dtype=torch.float64, device=failed.device)
            self._max = torch.zeros(num_clips, dtype=torch.float64, device=failed.device)
            self._count = torch.zeros(num_clips, dtype=torch.long, device=failed.device)

        still_active = episode.frame_limits > step_idx
        if not bool(still_active.any()):
            return
        active_env_ids = env_ids[still_active]
        # The evaluator's global-clip-id -> local-buffer-index map, read by name for the same
        # reason run_baseline's per-clip hook does: this is deliberately private bookkeeping and
        # a missing attribute should disable the diagnostic, not crash the measurement.
        to_local = getattr(self.evaluator, "_global_to_local", None)
        if to_local is None:
            return
        local_ids = to_local[episode.motion_ids[still_active]]
        keep = ~failed[local_ids]
        if not bool(keep.any()):
            return
        local_ids, active_env_ids = local_ids[keep], active_env_ids[keep]

        root_xy = self.env.simulator.get_robot_state().root_pos[active_env_ids, :2]
        angle = self._slope_angle(root_xy).double()
        self._sum.index_add_(0, local_ids, angle)
        self._count.index_add_(0, local_ids, torch.ones_like(local_ids))
        self._max[local_ids] = torch.maximum(self._max[local_ids], angle)

    def per_clip(self) -> Dict[str, object]:
        """Per-clip slope sums/counts/peaks for the ``.npz`` dump (empty if nothing ran)."""
        if self._sum is None:
            return {}
        return {
            "slope_rad_sum": self._sum.cpu(),
            "slope_rad_max": self._max.cpu(),
            "slope_count": self._count.cpu(),
        }

    def results(self) -> Dict[str, float]:
        """Frame-weighted mean slope and per-clip peak slope, in degrees, for the run's report."""
        if self._sum is None or int(self._count.sum()) == 0:
            return {}
        import math

        deg = 180.0 / math.pi
        scored = self._count > 0
        return {
            "slope_mean_deg": float(self._sum.sum() / self._count.sum()) * deg,
            "slope_peak_mean_deg": float(self._max[scored].mean()) * deg,
            "slope_peak_max_deg": float(self._max.max()) * deg,
        }


def summarize(
    settings: Optional[Dict[str, float]],
    stats: Optional["TerrainSlopeStats"],
    spawn: Optional[Dict[str, float]] = None,
) -> str:
    """One line naming the criterion, the spawn restriction and the terrain actually scored on."""
    parts = []
    if spawn:
        parts.append(
            "spawn: curriculum levels {min_level}-{last} of {num_levels} "
            "(nominal {nominal_grade_deg_min}-{nominal_grade_deg_max} deg)".format(
                last=spawn["num_levels"] - 1, **spawn
            )
        )
    if settings:
        parts.append(
            "success: root height < {anchor_height_threshold_m:.2f} m, "
            "root ori < {anchor_ori_threshold_rad:.2f} rad, "
            "ee height < {ee_height_threshold_m:.2f} m, all vs x_priv".format(**settings)
        )
    if stats is not None:
        results = stats.results()
        if results:
            parts.append(
                "slope walked: mean {slope_mean_deg:.1f} deg, per-clip peak "
                "{slope_peak_mean_deg:.1f} deg, worst {slope_peak_max_deg:.1f} deg".format(**results)
            )
    return " | ".join(parts)
