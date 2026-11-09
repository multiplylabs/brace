"""Slope + raised-platform terrain for RoboJuDo MuJoCo sim2sim validation.

RoboJuDo's MuJoCo env (``robojudo.environment.mujoco_env.MujocoEnv``) loads a single
self-contained scene MJCF -- ``cfg.env.xml``, the G1 robot file, which also carries the
floor plane and lights. To validate a policy on non-flat ground *before* deployment we
splice extra static geometry into a copy of that scene: a ramp that climbs from the floor
to a raised flat platform, placed in front of the robot (+x = robot forward).

This is sim-only and non-invasive -- it never edits the installed ``robojudo`` package.
It parses the base scene, rewrites ``meshdir`` to an absolute path so the copy still finds
the STL meshes, appends the ramp + platform geoms to the scene worldbody, writes the result
to a temp file, and returns that path for the caller to assign back to ``cfg.env.xml``.

Geometry (all tunable): a straight ramp of surface length ``slope_length`` rises from z=0
to z=``platform_height`` over a horizontal run, then a flat platform continues at that
height. Defaults match a 12 cm platform reached by a 115 cm slope.

Usage in a run script::

    from sim_terrain import add_slope_args, maybe_apply_slope
    ...
    add_slope_args(parser)             # in _parse_args()
    ...
    cfg = ConfigManager(...).get_cfg()
    maybe_apply_slope(cfg, args)       # after cfg is built, before the pipeline
"""

from __future__ import annotations

import logging
import math
import os
import tempfile
import xml.etree.ElementTree as ET
from argparse import ArgumentParser, Namespace

logger = logging.getLogger(__name__)


def add_slope_args(parser: ArgumentParser) -> None:
    """Register the ``--slope`` terrain flags on a run script's argument parser."""
    g = parser.add_argument_group("sim2sim terrain (MuJoCo sim only; ignored on real-robot configs)")
    g.add_argument(
        "--slope",
        action="store_true",
        help="Add a ramp + raised flat platform in front of the robot (+x) to the MuJoCo scene.",
    )
    g.add_argument(
        "--platform-height", type=float, default=0.12, help="Height (m) of the flat platform the ramp climbs to."
    )
    g.add_argument(
        "--slope-length", type=float, default=1.15, help="Length (m) of the ramp surface (floor -> platform)."
    )
    g.add_argument(
        "--slope-distance", type=float, default=0.5, help="Flat run-up (m): x-distance from origin to the ramp foot."
    )
    g.add_argument(
        "--platform-length", type=float, default=2.0, help="Length (m) of the flat platform past the top of the ramp."
    )
    g.add_argument("--terrain-width", type=float, default=2.0, help="Width (m, y-extent) of the ramp and platform.")


def _box(name: str, size: str, pos: str, rgba: str, quat: str | None = None) -> ET.Element:
    attrib = {"name": name, "type": "box", "size": size, "pos": pos, "rgba": rgba}
    if quat is not None:
        attrib["quat"] = quat
    return ET.Element("geom", attrib)


def build_slope_scene(base_xml: str, args: Namespace, out_dir: str | None = None) -> str:
    """Write a copy of ``base_xml`` with a ramp + platform spliced in and return its path.

    Args:
        base_xml: Path to the base scene MJCF (the value of ``cfg.env.xml``).
        args: Namespace carrying the ``--slope*`` / ``--platform*`` / ``--terrain-width`` values.
        out_dir: Directory for the generated file (default: a stable temp dir).
    """
    base_xml = os.path.abspath(base_xml)
    base_dir = os.path.dirname(base_xml)

    tree = ET.parse(base_xml)
    root = tree.getroot()

    # Keep mesh (and any other relative asset) references resolvable from the new location.
    compiler = root.find("compiler")
    if compiler is None:
        compiler = ET.SubElement(root, "compiler")
    meshdir = compiler.get("meshdir", "")
    compiler.set("meshdir", os.path.abspath(os.path.join(base_dir, meshdir)))

    length = float(args.slope_length)  # ramp surface length
    height = float(args.platform_height)  # platform top height == ramp rise
    dist = float(args.slope_distance)  # x of the ramp foot
    plat_len = float(args.platform_length)
    half_w = float(args.terrain_width) / 2.0
    if not (0.0 < height < length):
        raise SystemExit(f"--slope needs 0 < --platform-height ({height}) < --slope-length ({length}).")

    theta = math.asin(height / length)  # incline angle (rad)
    run = length * math.cos(theta)  # horizontal extent of the ramp
    thick = 0.10  # ramp box thickness (extends below the walking surface)

    # Ramp: a box tilted about +y so its top face is the walking surface. Rotating the box
    # about y by -theta maps its local +x axis to (cos, 0, sin), i.e. it ascends toward +x.
    half_theta = theta / 2.0
    ramp_quat = f"{math.cos(half_theta):.6f} 0 {-math.sin(half_theta):.6f} 0"
    normal_x, normal_z = -math.sin(theta), math.cos(theta)  # outward normal of the top face
    mid_x, mid_z = dist + run / 2.0, height / 2.0  # midpoint of the top surface
    ramp = _box(
        "slope_ramp",
        size=f"{length / 2.0:.6f} {half_w:.6f} {thick / 2.0:.6f}",
        pos=f"{mid_x - (thick / 2.0) * normal_x:.6f} 0 {mid_z - (thick / 2.0) * normal_z:.6f}",
        quat=ramp_quat,
        rgba="0.55 0.57 0.62 1",
    )

    # Platform: axis-aligned box from z=0 up to z=height, starting at the top of the ramp.
    x_top = dist + run
    platform = _box(
        "slope_platform",
        size=f"{plat_len / 2.0:.6f} {half_w:.6f} {height / 2.0:.6f}",
        pos=f"{x_top + plat_len / 2.0:.6f} 0 {height / 2.0:.6f}",
        rgba="0.50 0.52 0.58 1",
    )

    # Append to the scene worldbody (the last one -- it carries the floor + lights).
    worldbody = root.findall("worldbody")[-1]
    worldbody.append(ramp)
    worldbody.append(platform)

    if out_dir is None:
        out_dir = os.path.join(tempfile.gettempdir(), "robojudo_terrain")
    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, "scene_slope.xml")
    tree.write(out_path)

    logger.info(
        "[sim_terrain] slope scene: ramp L=%.2fm rise=%.2fm (%.1f deg) at x=%.2fm; platform %.2fm long @ z=%.2fm -> %s",
        length,
        height,
        math.degrees(theta),
        dist,
        plat_len,
        height,
        out_path,
    )
    return out_path


def maybe_apply_slope(cfg, args: Namespace, out_dir: str | None = None) -> bool:
    """Splice slope terrain into ``cfg`` if ``--slope`` was passed and the config is a sim config.

    Returns True if the scene was modified. No-op (returns False) when ``--slope`` was not
    given or on real-robot configs (which have no MuJoCo world).
    """
    if not getattr(args, "slope", False):
        return False
    if not getattr(cfg.env, "is_sim", False):
        logger.warning("[sim_terrain] --slope ignored: config is not a MuJoCo sim config (no terrain on real robot).")
        return False
    cfg.env.xml = build_slope_scene(cfg.env.xml, args, out_dir=out_dir)
    return True
