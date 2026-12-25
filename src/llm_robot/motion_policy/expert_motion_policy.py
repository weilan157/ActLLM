"""Learned-expert motion policy (mode B / C): the previous default path.

Wraps any action expert with the executor's ``sample(q, qd, q_target, ...)``
contract (``FlowActionExpert``, ``ActPolicy``, ``DiffusionPolicy``,
``FlowMatchingPolicy``) so the executor can switch execution mode without a
special case.
"""

from __future__ import annotations

from typing import Any, Optional

import numpy as np

from .base import ExecutionMode


class ExpertMotionPolicy:
    """System-1 motion policy backed by a learned action expert."""

    mode = ExecutionMode.EXPERT
    name = "expert"

    def __init__(
        self,
        *,
        expert: Any,
        dt: float = 0.05,
        horizon: int = 10,
        deterministic: bool = True,
    ) -> None:
        if expert is None:
            raise ValueError("ExpertMotionPolicy needs an action expert")
        self.expert = expert
        self.dt = float(dt)
        self.horizon = max(1, int(horizon))
        self.deterministic = bool(deterministic)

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
        """Delegate to the expert's own ``sample`` (signature-normalised)."""
        del tcp, skill_goal, world_state
        q = np.asarray(q, dtype=float).reshape(-1)
        qd = np.asarray(qd, dtype=float).reshape(-1)
        q_target = np.asarray(q_target, dtype=float).reshape(-1)
        try:
            chunk = self.expert.sample(
                q, qd, q_target, skill=skill, deterministic=self.deterministic
            )
        except TypeError:
            # Legacy FlowActionExpert has no ``deterministic`` kwarg.
            chunk = self.expert.sample(q, qd, q_target, skill=skill)
        metadata = dict(getattr(chunk, "metadata", {}) or {})
        metadata.setdefault("policy", self.name)
        metadata["mode"] = self.mode.value
        metadata.setdefault("expert", type(self.expert).__name__)
        try:
            chunk.metadata = metadata
        except Exception:
            pass
        return chunk

    def describe(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "mode": self.mode.value,
            "expert": type(self.expert).__name__,
            "horizon": self.horizon,
            "dt": self.dt,
            "deterministic": self.deterministic,
        }


__all__ = ["ExpertMotionPolicy"]
