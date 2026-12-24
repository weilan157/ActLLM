"""Application entry point for the PySide6 desktop demo."""

from __future__ import annotations

import sys
from typing import Optional

from PySide6 import QtWidgets

from .ime import configure_ime_environment
from .qt_utils import configure_font
from .window import DemoWindow


def run_demo(
    env_name: Optional[str] = None,
    mode: str = "auto",
    model: Optional[str] = None,
    manipulator: Optional[str] = None,
    gripper: Optional[str] = None,
) -> int:
    """Launch the Qt window; all simulation/agent work runs in a worker thread."""
    # Must be set before QApplication exists (Linux IME bridge).
    configure_ime_environment()
    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication(sys.argv)
    configure_font(app)
    window = DemoWindow(
        env_name=env_name,
        mode=mode,
        model=model,
        manipulator=manipulator,
        gripper=gripper,
    )
    window.show()
    return int(app.exec())


__all__ = ["DemoWindow", "run_demo"]
