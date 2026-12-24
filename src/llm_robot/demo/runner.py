"""Backward-compatible facade for :mod:`llm_robot.agent.executor`.

The action-chunk execution state machine now belongs to the agent layer.  All
historic names (including test-facing private helpers) remain importable here.
"""

from __future__ import annotations

from ..agent.executor import (
    GRASP_DEPTH_OFFSET,
    MAX_COMMAND_RATE_RAD_S,
    MAX_RESIDUAL_RAD,
    SETTLE_VELOCITY_RAD_S,
    ActionChunkRunner,
    _cartesian_waypoints,
    _Phase,
    _phase_plan,
    _place_offset_xy,
    _release_tcp_target,
    _resolve_target,
    _SkillOutcome,
)

__all__ = [
    "ActionChunkRunner",
    "MAX_COMMAND_RATE_RAD_S",
    "GRASP_DEPTH_OFFSET",
    "MAX_RESIDUAL_RAD",
    "SETTLE_VELOCITY_RAD_S",
    "_Phase",
    "_SkillOutcome",
    "_resolve_target",
    "_cartesian_waypoints",
    "_release_tcp_target",
    "_place_offset_xy",
    "_phase_plan",
]
