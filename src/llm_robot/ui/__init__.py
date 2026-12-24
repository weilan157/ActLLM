"""Qt user interface layer.

Only this package imports PySide6.  The window consumes immutable snapshots
from :mod:`llm_robot.agent.session` and never executes simulation or network
work on the GUI thread.
"""

from __future__ import annotations

from typing import Any

__all__ = ["DemoWindow", "run_demo"]


def __getattr__(name: str) -> Any:
    if name == "DemoWindow":
        from .window import DemoWindow

        return DemoWindow
    if name == "run_demo":
        from .app import run_demo

        return run_demo
    raise AttributeError(name)
