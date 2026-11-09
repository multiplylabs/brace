"""Forward kinematics helper for the VR motion source.

The VR bridge streams ``(root_pos, root_quat, dof_pos)`` per frame. Trackers with a
position-free reference (e.g. g1_wbc*) consume only the reference **anchor** (torso)
*orientation* per future frame, recovered via :meth:`ForwardKinematics.body_rotations`
(root position irrelevant there, left at zero). Trackers whose obs include a target
*height* (e.g. the rich-obs recipe, which needs ``mimic.future_anchor_pos``) also need
body *positions*; :meth:`body_positions` recovers those by placing the free joint at the
retargeted (ground-referenced) ``root_pos`` so the anchor height is meaningful. Both run
MuJoCo FK on a scratch copy of the same G1 model the policy was exported against.
"""

from __future__ import annotations

import mujoco
import numpy as np


class ForwardKinematics:
    """Cheap FK on a scratch G1 model: (root_quat, dof_pos) -> body rotations."""

    def __init__(self, mjcf_path: str):
        from .assets import standalone_model
        self._wxyz_to_xyzw = lambda q: q[..., [1, 2, 3, 0]]
        self._model = mujoco.MjModel.from_xml_path(str(standalone_model(mjcf_path)))
        self._data = mujoco.MjData(self._model)
        self.num_bodies = self._model.nbody - 1  # exclude the world body

    def body_rotations(self, root_quat_xyzw: np.ndarray, dof_pos: np.ndarray) -> np.ndarray:
        """Return ``[num_bodies, 4]`` body orientations (xyzw) via FK.

        Args:
            root_quat_xyzw: Root (pelvis) orientation, ``[4]`` xyzw.
            dof_pos: Joint positions in MJCF/ONNX order, ``[num_dofs]``.
        """
        q = np.asarray(root_quat_xyzw, dtype=np.float64).reshape(4)
        q /= max(np.linalg.norm(q), 1e-9)
        self._data.qpos[0:3] = 0.0
        # MuJoCo free-joint quaternion is wxyz.
        self._data.qpos[3:7] = q[[3, 0, 1, 2]]
        self._data.qpos[7:] = np.asarray(dof_pos, dtype=np.float64).reshape(-1)
        mujoco.mj_kinematics(self._model, self._data)
        body_rot_wxyz = self._data.xquat[1:].copy()  # [num_bodies, 4] wxyz
        return self._wxyz_to_xyzw(body_rot_wxyz).astype(np.float32)

    def body_positions(self, root_quat_xyzw: np.ndarray, dof_pos: np.ndarray, root_pos: np.ndarray) -> np.ndarray:
        """Return ``[num_bodies, 3]`` world body positions via FK.

        Unlike :meth:`body_rotations` (which leaves the root at the origin -- rotations are
        translation-invariant), this places the free joint at ``root_pos`` so the returned
        positions carry a meaningful (ground-referenced) height. Used for the ``anchor``
        (torso) position target of height-aware trackers.

        Args:
            root_quat_xyzw: Root (pelvis) orientation, ``[4]`` xyzw.
            dof_pos: Joint positions in MJCF/ONNX order, ``[num_dofs]``.
            root_pos: Root (pelvis) world position, ``[3]`` -- the retargeted, ground-
                referenced position from the VR bridge.
        """
        q = np.asarray(root_quat_xyzw, dtype=np.float64).reshape(4)
        q /= max(np.linalg.norm(q), 1e-9)
        self._data.qpos[0:3] = np.asarray(root_pos, dtype=np.float64).reshape(3)
        self._data.qpos[3:7] = q[[3, 0, 1, 2]]  # MuJoCo free-joint quaternion is wxyz
        self._data.qpos[7:] = np.asarray(dof_pos, dtype=np.float64).reshape(-1)
        mujoco.mj_kinematics(self._model, self._data)
        return self._data.xpos[1:].copy().astype(np.float32)  # [num_bodies, 3]
