"""Hybrid motion policy (mode B): LLM proposal + bounded expert residual.

The LLM proposes the Cartesian/joint target (via :class:`LlmMotionPolicy`);
the learned expert is allowed to add only a *bounded residual* around that
proposal, so the expert can shape the trajectory (smoothness, contact) without
being able to pull the arm away from the LLM's intent.
"""

from __future__ import annotations

from typing import Any, Optional

import numpy as np

from .base import ExecutionMode, interpolate_joint_chunk
from .expert_motion_policy import ExpertMotionPolicy
from .llm_motion_policy import LlmMotionPolicy, ProposeFn


class HybridMotionPolicy:
    """System-1 policy: LLM target + expert residual (bounded by ``residual_scale``)."""

    mode = ExecutionMode.HYBRID
    name = "hybrid"

    def __init__(
        self,
        *,
        propose_fn: Optional[ProposeFn] = None,
        expert: Any = None,
        sim: Any = None,
        dt: float = 0.05,
        horizon: int = 10,
        residual_scale: float = 0.3,
        max_step_m: float = 0.02,
    ) -> None:
        if expert is None:
            raise ValueError("HybridMotionPolicy needs an action expert")
        self.llm_policy = LlmMotionPolicy(
            propose_fn=propose_fn,
            sim=sim,
            dt=dt,
            horizon=horizon,
            max_step_m=max_step_m,
        )
        self.expert_policy = ExpertMotionPolicy(expert=expert, dt=dt, horizon=horizon)
        self.expert = expert
        self.dt = float(dt)
        self.horizon = max(1, int(horizon))
        self.residual_scale = max(0.0, float(residual_scale))

    def propose(
        self,
        q: np.ndarray,
        qd: np.ndarray,
        q_target: np.ndarray,
        *,
        skill: str = "reach",
        tcp: Optional[np.ndarray] = None,
        skill_goal: Optional[dict[str, Any]] = None,
        world_state: Optional[dict[str, Any]] = None,
    ) -> Any:
        """LLM anchors the target; the expert contributes a bounded residual."""
        from ..models.action_types import ActionChunk

        llm_chunk = self.llm_policy.propose(
            q, qd, q_target, skill=skill, tcp=tcp, skill_goal=skill_goal,
            world_state=world_state,
        )
        anchor = np.asarray(llm_chunk.positions, dtype=float)
        anchor_target = anchor[-1]
        expert_chunk = self.expert_policy.propose(
            q, qd, anchor_target, skill=skill, tcp=tcp, skill_goal=skill_goal,
            world_state=world_state,
        )
        expert_positions = np.asarray(expert_chunk.positions, dtype=float)
        if expert_positions.shape != anchor.shape or self.residual_scale <= 0.0:
            positions = anchor
        else:
            residual = expert_positions - anchor
            positions = anchor + self.residual_scale * residual
        # Final row must land on the LLM's target (the anchor), so the bounded
        # residual cannot bias the settled pose.
        positions[-1] = anchor_target
        metadata = dict(getattr(llm_chunk, "metadata", {}) or {})
        metadata["policy"] = self.name
        metadata["mode"] = self.mode.value
        metadata["residual_scale"] = self.residual_scale
        metadata["expert"] = type(self.expert).__name__
        return ActionChunk(
            positions=positions,
            dt=self.dt,
            skill=skill,
            metadata=metadata,
        )

    def describe(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "mode": self.mode.value,
            "expert": type(self.expert).__name__,
            "residual_scale": self.residual_scale,
            "horizon": self.horizon,
            "dt": self.dt,
            "has_proposer": self.llm_policy.propose_fn is not None,
        }


__all__ = ["HybridMotionPolicy", "interpolate_joint_chunk"]
