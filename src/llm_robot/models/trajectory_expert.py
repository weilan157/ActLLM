"""Named arm trajectory expert.

The repository historically called its System-1 model ``FlowActionExpert``.
In practice that class is a *joint-space trajectory residual* model: it adds a
small learned residual on top of the straight-line interpolation from ``q`` to
``q_target`` and also carries an optional rectified-flow sampler.  This module
gives that research baseline an explicit name (``JointTrajectoryResidualExpert``)
and a registry entry so a separate arm policy or dexterous hand policy can be
added later without pretending the two share one action space.

Nothing is removed: ``FlowActionExpert`` stays the concrete implementation and
the registered default under the ``DETERMINISTIC`` and ``FLOW`` variants.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Optional

import numpy as np

from .action_expert import ExpertConfig, FlowActionExpert


@dataclass
class TrajectoryExpertSpec:
    """Description of one registered arm trajectory expert."""

    name: str
    kind: str  # "deterministic_residual" | "flow_matching"
    description: str = ""
    default_config: dict[str, Any] | None = None


# Two sampling paths of the same trained network.  Both are explicit so a caller
# never has to guess which one the executor will use.
TRAJECTORY_EXPERT_SPECS: dict[str, TrajectoryExpertSpec] = {
    "joint_residual_deterministic": TrajectoryExpertSpec(
        name="joint_residual_deterministic",
        kind="deterministic_residual",
        description=(
            "Single forward pass residual over the joint-space interpolation "
            "baseline (q -> q_target). Used by the demo executor with a tight "
            "residual clamp."
        ),
    ),
    "joint_residual_flow": TrajectoryExpertSpec(
        name="joint_residual_flow",
        kind="flow_matching",
        description=(
            "Rectified-flow sampler producing diverse joint chunks from a "
            "Gaussian noise initialisation (stochastic=True)."
        ),
    ),
}


class JointTrajectoryResidualExpert(FlowActionExpert):
    """Explicit name for the current System-1 joint-trajectory residual expert.

    Adds ``position_error_rad`` (the residual actually applied relative to the
    interpolation baseline) to the returned chunk's metadata, so callers can
    measure how much the learned model changed the trajectory.
    """

    def sample(
        self,
        q: np.ndarray,
        qd: np.ndarray,
        q_target: np.ndarray,
        steps: Optional[int] = None,
        generator: Optional[Any] = None,
        skill: str = "reach",
        stochastic: bool = False,
    ):
        chunk = super().sample(
            q,
            qd,
            q_target,
            steps=steps,
            generator=generator,
            skill=skill,
            stochastic=stochastic,
        )
        from .action_expert import _baseline_chunks

        baseline = _baseline_chunks(q, q_target, self.config.chunk_horizon)
        residual = np.asarray(chunk.positions, dtype=float) - baseline
        chunk.metadata["position_error_rad"] = float(np.max(np.abs(residual))) if residual.size else 0.0
        chunk.metadata["expert"] = "joint_residual_flow" if stochastic else "joint_residual_deterministic"
        return chunk


def build_trajectory_expert(
    variant: str = "joint_residual_deterministic",
    config: Optional[ExpertConfig] = None,
) -> JointTrajectoryResidualExpert:
    """Instantiate a trajectory expert by registered variant name."""
    key = str(variant)
    if key not in TRAJECTORY_EXPERT_SPECS:
        raise KeyError(
            f"unknown trajectory expert {variant!r}; available: {sorted(TRAJECTORY_EXPERT_SPECS)}"
        )
    return JointTrajectoryResidualExpert(config=config)
