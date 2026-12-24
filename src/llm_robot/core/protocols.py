"""Structural interfaces shared by the UI, agent, model, simulation and data layers.

These protocols document the replaceable seams without forcing existing classes
to inherit from a base class.  They are intentionally free of torch, Qt and
DexSuite imports so they can be used in lightweight type checks and docs.
"""

from __future__ import annotations

from typing import Any, Mapping, Protocol, runtime_checkable

import numpy as np


@runtime_checkable
class RobotEnvironment(Protocol):
    """A switchable simulated or real arm backend (DexSuite, planar, hardware...)."""

    env_name: str
    manipulator: str
    arm_dof: int

    def observe(self, capture_images: bool = False) -> Any: ...

    def action_for(self, q: np.ndarray, gripper: float) -> np.ndarray: ...

    def step(self, action: np.ndarray) -> tuple[Any, Any]: ...

    def reset(self, seed: int | None = None) -> Any: ...

    def close(self) -> None: ...


@runtime_checkable
class ActionModel(Protocol):
    """System-1 action generator returning an ``ActionChunk``-like object."""

    def sample(
        self,
        q: np.ndarray,
        qd: np.ndarray,
        q_target: np.ndarray,
        *,
        generator: Any = None,
        skill: str = "reach",
    ) -> Any: ...


@runtime_checkable
class Planner(Protocol):
    """System-2 planner: natural language + state -> ``DemoPlan``-like object."""

    def plan(self, instruction: str, **kwargs: Any) -> Any: ...


@runtime_checkable
class TransitionSink(Protocol):
    """Recording seam implemented by data-layer recorders.

    The executor calls this before every simulated transition with the pre-step
    observation and the canonical command; it must never affect control flow.
    """

    def on_transition(self, obs: Any, transition: Mapping[str, Any]) -> None: ...


__all__ = ["RobotEnvironment", "ActionModel", "Planner", "TransitionSink"]
