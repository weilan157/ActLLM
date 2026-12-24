"""Run the Qt snapshot-consumer tests in a clean, UI-only subprocess.

The full suite also builds Genesis/OpenGL scenes on the pytest main thread; on
Windows, creating a QApplication in that same process afterwards can crash in
Qt's native teardown.  The real desktop path starts from a clean process with
only Qt + AgentSession, so the window tests are isolated the same way.
"""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import pytest

pytestmark = pytest.mark.integration

ROOT = Path(__file__).resolve().parents[1]
UI_SUITE = Path(__file__).with_name("_ui_window_suite.py")


def test_ui_window_in_clean_qt_process() -> None:
    env = os.environ.copy()
    env["QT_QPA_PLATFORM"] = "offscreen"
    env["PYTHONUTF8"] = "1"
    env["PYTHONIOENCODING"] = "utf-8"
    proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "pytest",
            str(UI_SUITE),
            "-q",
            "--disable-warnings",
            "-p",
            "no:cacheprovider",
        ],
        cwd=str(ROOT),
        env=env,
        capture_output=True,
        text=True,
        timeout=180,
    )
    assert proc.returncode == 0, (
        "clean-process UI window suite failed\n"
        f"STDOUT:\n{proc.stdout[-3000:]}\nSTDERR:\n{proc.stderr[-6000:]}"
    )
    assert "passed" in proc.stdout, proc.stdout[-2000:]
