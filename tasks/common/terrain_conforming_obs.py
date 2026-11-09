# SPDX-License-Identifier: Apache-2.0
"""Terrain-conforming (gravity-aligned) max-coords observations, out-of-tree.

Why
---
The AMP discriminator compares the policy's body motion against a *flat-ground*
human reference. The default ``historical_max_coords_obs`` stream is heading-local
but **world-vertical**: body rotations and the vertical components of body
velocities still carry the absolute torso tilt. On a slope/step the torso pitches
and gains a vertical velocity component the flat reference never has, so the
discriminator reads terrain-adapted gait as "not human" -- which is exactly why
the baseline (``mlp_dr_rma.py``) has to *gate AMP off* on rough ground
(``terrain_gated_style``), throwing away the human-style signal on the terrain you
actually care about.

What this does
--------------
"Terrain conforming" the discriminator features so the flat human prior stays
in-distribution on terrain (no roughness gating needed):

* **Gravity-align (de-tilt):** before the existing local-frame step, rotate the
  whole body state into the *root body frame* (full inverse root rotation). This
  removes the slope-induced pitch/roll from every body rotation and from the
  body velocities, so walking up a 20 deg slope looks like walking on flat ground
  in feature space. Joint coordination, relative limb layout, body-frame limb
  velocities and cadence (the actual "style") are preserved and are
  terrain-invariant.
* **Root height stays terrain-relative:** ``root_h = root_pos.z - ground_height``
  (ground height *under the root*) is already computed downstream, so root height
  is measured above the *local* ground on a slope. No extra work needed.

The transform is applied **identically** to the policy stream (env state history)
and the expert stream (motion-lib reference) via the upstream ``body_transform``
hook, so the two distributions stay consistent: on flat ground the root is upright
=> the de-tilt is ~identity => features match the baseline exactly; on a slope the
policy is de-tilted to match the (always-flat) expert.

Trade-off
---------
Because absolute torso orientation is removed from the *discriminator* features,
the discriminator can no longer directly penalize a tilted/crouched torso. Upright
balance is instead enforced by the fall-height termination and the heading task
reward (the standard AMP "split of labor": disc = style, task/termination =
global/balance). Contact phase (``observe_contacts``) is also terrain-invariant
and can be re-added as a cadence cue if the lost orientation signal hurts.

This is a pure observation-feature change (a ``body_transform``); it needs no
discriminator/agent fork and composes with the unchanged AMP pipeline. To keep the
human prior active everywhere, pair it with disabling ``terrain_gated_style`` in
the recipe.
"""

from protomotions.envs.obs.humanoid_historical import (
    compute_historical_max_coords_from_motion_lib as _from_motion_lib,
)
from protomotions.envs.obs.humanoid_historical import (
    compute_historical_max_coords_from_state as _from_state,
)
from protomotions.utils.rotations import quat_conjugate, quat_mul, quat_rotate
from torch import Tensor

# The whole max-coords pipeline (state + motion-lib) uses xyzw quaternions.
_W_LAST = True


def _gravity_align_body_transform(
    body_pos: Tensor,
    body_rot: Tensor,
    body_vel: Tensor,
    body_ang_vel: Tensor,
):
    """Rotate every body into the root body frame (full inverse root rotation).

    Removes the absolute orientation of the root -- including the slope-induced
    pitch/roll -- from body rotations and from the (world-frame) body velocities,
    while leaving the root *position* untouched so the downstream root-height term
    stays ``root_pos.z - ground_height`` (terrain-relative).

    Composes correctly with the downstream heading-cancellation: after this the
    root rotation is identity, so ``calc_heading_quat_inv`` becomes a no-op and the
    net frame is the gravity-aligned, heading-aligned root frame.

    Args:
        body_pos: ``[batch, num_bodies, 3]`` world body positions.
        body_rot: ``[batch, num_bodies, 4]`` world body rotations (xyzw).
        body_vel: ``[batch, num_bodies, 3]`` world body linear velocities.
        body_ang_vel: ``[batch, num_bodies, 3]`` world body angular velocities.

    Returns:
        The four tensors with the same shapes, expressed in the root body frame.
    """
    batch, num_bodies = body_pos.shape[0], body_pos.shape[1]

    root_rot = body_rot[:, 0, :]  # [batch, 4]
    root_pos = body_pos[:, 0:1, :]  # [batch, 1, 3]

    # q_align @ root_rot = identity -> de-rotates everything into the root frame.
    q_align = quat_conjugate(root_rot, _W_LAST)  # [batch, 4]
    q = q_align.unsqueeze(1).expand(batch, num_bodies, 4).reshape(batch * num_bodies, 4)

    rel_pos = (body_pos - root_pos).reshape(batch * num_bodies, 3)
    new_pos = quat_rotate(q, rel_pos, _W_LAST).reshape(batch, num_bodies, 3) + root_pos
    new_rot = quat_mul(q, body_rot.reshape(batch * num_bodies, 4), _W_LAST).reshape(batch, num_bodies, 4)
    new_vel = quat_rotate(q, body_vel.reshape(batch * num_bodies, 3), _W_LAST).reshape(batch, num_bodies, 3)
    new_ang_vel = quat_rotate(q, body_ang_vel.reshape(batch * num_bodies, 3), _W_LAST).reshape(batch, num_bodies, 3)

    return new_pos, new_rot, new_vel, new_ang_vel


def compute_gravity_aligned_historical_max_coords_from_state(**kwargs) -> Tensor:
    """Gravity-aligned variant of ``compute_historical_max_coords_from_state``."""
    return _from_state(body_transform=_gravity_align_body_transform, **kwargs)


def compute_gravity_aligned_historical_max_coords_from_motion_lib(**kwargs) -> Tensor:
    """Gravity-aligned variant of ``compute_historical_max_coords_from_motion_lib``."""
    return _from_motion_lib(body_transform=_gravity_align_body_transform, **kwargs)


def gravity_aligned_historical_max_coords_obs_factory(
    use_noisy: bool = False,
    local_obs: bool = True,
    root_height_obs: bool = True,
    observe_contacts: bool = False,
    history_steps=None,
):
    """Factory for the gravity-aligned historical max-coords observation.

    Mirrors ``protomotions.envs.component_factories.historical_max_coords_obs_factory``
    but routes through the gravity-aligned state kernel. Pair with
    ``compute_gravity_aligned_historical_max_coords_from_motion_lib`` for the AMP
    ``reference_obs_components`` so expert and policy streams stay consistent.
    """
    from protomotions.envs.context_views import EnvContext
    from protomotions.envs.mdp_component import MdpComponent

    hist = EnvContext.noisy_historical if use_noisy else EnvContext.historical

    params = {
        "local_obs": local_obs,
        "root_height_obs": root_height_obs,
        "observe_contacts": observe_contacts,
        "w_last": _W_LAST,
    }
    if history_steps is not None:
        params["history_steps"] = history_steps

    return MdpComponent(
        compute_func=compute_gravity_aligned_historical_max_coords_from_state,
        dynamic_vars={
            "historical_rigid_body_pos": hist.rigid_body_pos,
            "historical_rigid_body_rot": hist.rigid_body_rot,
            "historical_rigid_body_vel": hist.rigid_body_vel,
            "historical_rigid_body_ang_vel": hist.rigid_body_ang_vel,
            "historical_ground_heights": hist.ground_heights,
            "historical_body_contacts": hist.body_contacts,
        },
        static_params=params,
    )
