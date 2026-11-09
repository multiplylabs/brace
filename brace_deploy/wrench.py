"""Student command convention shared by clip and live deployment."""
import numpy as np


def student_wrench_commands(force, torque, anchor_rot, exert):
    """Convert effective commands to TaskModeControl's actual-anchor heading frame.

    Force is already in heading coordinates. Exertion torque is expressed in the
    full torso frame; remove only yaw after rotating it into world coordinates.
    Compensation has no exertion command, regardless of the operator's dial.
    Quaternions use xyzw, matching the training observation kernels.
    """
    force = np.asarray(force, dtype=np.float32)
    torque = np.asarray(torque, dtype=np.float32)
    if not exert:
        return np.zeros_like(force), np.zeros_like(torque)
    q = np.asarray(anchor_rot, dtype=np.float64)
    xyz, w = q[:3], q[3]
    world = torque + 2 * np.cross(xyz, np.cross(xyz, torque) + w * torque)
    yaw = np.arctan2(2 * (w * xyz[2] + xyz[0] * xyz[1]),
                     1 - 2 * (xyz[1] ** 2 + xyz[2] ** 2))
    c, s = np.cos(yaw), np.sin(yaw)
    heading = world.copy()
    heading[..., 0] = c * world[..., 0] + s * world[..., 1]
    heading[..., 1] = -s * world[..., 0] + c * world[..., 1]
    return force.copy(), heading.astype(np.float32)
