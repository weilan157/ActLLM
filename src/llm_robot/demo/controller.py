"""Backward-compatible facade for :mod:`llm_robot.agent.orchestrator`.

``DemoController`` is now the agent-layer composition/feedback loop.  Existing
imports (including the README smoke snippet and tests) keep working unchanged.
"""

from __future__ import annotations

from ..agent.orchestrator import (
    DemoController,
    DemoEvent,
    DemoRun,
    build_demo_expert,
    load_or_build_demo_expert,
)

__all__ = [
    "DemoController",
    "DemoRun",
    "DemoEvent",
    "build_demo_expert",
    "load_or_build_demo_expert",
]
