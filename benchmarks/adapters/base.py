"""The contract a third-party tracker must satisfy to be scored on our benchmarks.

Comparing trackers is only meaningful when the *environment* is held fixed. Published
success rates differ in simulator, termination criterion, motion set and retargeting all
at once, so a number lifted from one paper and set beside a number from another says very
little. The point of this interface is to remove those degrees of freedom: every adapter
is stepped by the same env, disturbed by the same wrench, and scored by the same
components, so the only difference left between two rows is the policy.

An adapter owns exactly one thing -- turning our environment state into whatever its
policy expects, and turning the policy's output back into a joint-position action in our
DOF order. It does not own resets, metrics, force, or the motion library.

Two properties are load-bearing and easy to get wrong:

``dof_names``
    Every tracker orders the G1's 29 joints its own way. The adapter declares the order
    its network expects; the harness permutes into and out of it. An adapter that returns
    actions in the wrong order still produces plausible-looking motion, so this is
    checked against the robot config at construction rather than trusted.

``reset(env_ids)``
    Trackers with observation history or a recurrent latent must clear that state per
    environment, not globally -- the evaluator resets envs in batches, and stale history
    leaking across a clip boundary shows up as a burst of failures in the first frames
    of every episode, which is indistinguishable from a genuine tracking failure.
"""

from abc import ABC, abstractmethod
from typing import Sequence

from torch import Tensor


class PolicyAdapter(ABC):
    """Wraps a third-party tracker so the shared evaluation harness can step it."""

    @property
    @abstractmethod
    def name(self) -> str:
        """Short identifier used in result tables and output paths."""

    @property
    @abstractmethod
    def dof_names(self) -> Sequence[str]:
        """The 29 G1 joint names in the order this policy's network expects them."""

    @property
    @abstractmethod
    def control_dt(self) -> float:
        """Seconds per policy step. The harness refuses to run if this disagrees with
        the environment's control period -- a tracker stepped at the wrong rate produces
        a plausible but meaningless score."""

    @abstractmethod
    def reset(self, env_ids: Tensor) -> None:
        """Clear per-environment history and latent state for the given environments."""

    @abstractmethod
    def act(self, context) -> Tensor:
        """Map the current environment context to joint-position targets.

        Args:
            context: The env's ``EnvContext`` -- current robot state plus the mimic
                reference, already resolved for this step.

        Returns:
            Joint position targets ``[num_envs, 29]`` in THIS adapter's ``dof_names``
            order; the harness permutes to the simulator's order.
        """
