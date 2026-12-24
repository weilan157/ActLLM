"""Backward-compatible facade for the former monolithic ``demo/app.py``.

The Qt window and its helpers now live in :mod:`llm_robot.ui`.  Legacy scripts
and tests may keep importing cache/IME/font helpers from this path.
"""

from __future__ import annotations

from ..ui.app import DemoWindow, run_demo
from ..ui.ime import IME_HINT_TEXT, configure_ime_environment, ime_module_available
from ..ui.qt_utils import (
    CAMERA_VIEWS,
    CJK_FAMILY_CANDIDATES,
    CJK_FONT_CANDIDATES,
    _configure_font,
    _frame_to_pixmap,
    configure_font,
    frame_to_pixmap,
)
from ..ui.robot_cache import (
    ROBOT_CACHE_ENV,
    load_robot_cache,
    robot_cache_path,
    save_robot_cache,
)

__all__ = [
    "DemoWindow",
    "run_demo",
    "load_robot_cache",
    "save_robot_cache",
    "robot_cache_path",
    "ROBOT_CACHE_ENV",
    "configure_ime_environment",
    "ime_module_available",
    "IME_HINT_TEXT",
    "CJK_FONT_CANDIDATES",
    "CJK_FAMILY_CANDIDATES",
    "CAMERA_VIEWS",
    "configure_font",
    "_configure_font",
    "_frame_to_pixmap",
    "frame_to_pixmap",
]
