# SPDX-License-Identifier: Apache-2.0
"""Terrain-conforming BeyondMimic: privileged terrain-adapted reference (x_priv) + RMA heightmap.

Out-of-tree task package (mirrors ``tasks.force_track``) for tracking a FLAT-ground reference
motion on SMOOTH SLOPES with *proper global tracking*. Instead of de-tilting the reward so the
flat reference stops fighting the slope (the ``mlp_bm_l2c2_terrain_rma`` approach), this package
adapts the *reference* to the terrain: a whole-body IK re-plants the flat clip onto the local
slope (feet on the surface + soles conformed to the slope normal; torso held upright; legs
reconfigure) to produce a privileged, kinematically-consistent target ``x_priv``. The policy is
conditioned on the flat ``x_ref`` + an RMA heightmap latent and rewarded on ``x_priv`` -- the same
input/reward asymmetry as the force ``x_priv`` teacher, with the terrain heightmap playing the
role that the hand force played there.
"""
