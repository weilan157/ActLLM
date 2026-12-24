"""Real Qt window -> AgentSession -> DexSuite -> button-driven run e2e (offline).

Runs in a clean subprocess because the desktop path owns Qt and all Genesis/OpenGL
state in one process (the same reason xr-harness isolates prebuilt entry paths).
The test asserts observable widget state and measured event-loop responsiveness,
not only a controller return value.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

pytestmark = pytest.mark.integration

ROOT = Path(__file__).resolve().parents[1]

_SCRIPT = r"""
import json
import time

from PySide6 import QtWidgets
from llm_robot.ui.window import DemoWindow

app = QtWidgets.QApplication([])
t0 = time.perf_counter()
window = DemoWindow(env_name="reach", mode="offline")
window.show()
construct_s = time.perf_counter() - t0
assert window.snapshot().state in {"starting", "loading"}, window.snapshot().state

last = time.perf_counter()
max_gap = 0.0
deadline = time.time() + 180
ready = None
while time.time() < deadline:
    app.processEvents()
    now = time.perf_counter()
    max_gap = max(max_gap, now - last)
    last = now
    snap = window.snapshot()
    if snap.state in {"ready", "error"} and window.run_button.isEnabled():
        ready = snap
        break
    time.sleep(0.01)
assert ready is not None and ready.state == "ready", (
    window.snapshot().state,
    window.snapshot().status,
)
ready_s = time.perf_counter() - t0
assert len(ready.images) == 3, sorted(ready.images)
assert window.env_combo.currentText() == "reach"
assert "DexSuite 环境 reach 就绪" in window.status_label.text()

window.input_edit.setText("move to (0.40, 0.10, 0.35)")
clicked = time.perf_counter()
window.run_button.click()
assert not window.run_button.isEnabled(), "button must disable while a turn is pending"

last = time.perf_counter()
run_gap = 0.0
deadline = time.time() + 120
final = None
while time.time() < deadline:
    app.processEvents()
    now = time.perf_counter()
    run_gap = max(run_gap, now - last)
    last = now
    snap = window.snapshot()
    if snap.state in {"completed", "failed", "error", "closed"}:
        # Let the 33 ms poll copy the terminal snapshot into the widgets.
        for _ in range(5):
            app.processEvents()
            time.sleep(0.01)
        final = snap
        break
    time.sleep(0.01)
assert final is not None, "turn did not finish"
click_to_done_s = time.perf_counter() - clicked
assert final.state == "completed", (final.state, final.status)
assert final.plan_source == "rules"
assert "第 1 轮" in final.plan_text
assert "全部技能执行完成" in final.log_text
assert "完成" in window.status_label.text()
assert "Rule plan: move" in window.plan_view.toPlainText()
assert "全部技能执行完成" in window.log_view.toPlainText()
assert final.tcp is not None
assert final.images, "camera frames should refresh during the run"
assert window.run_button.isEnabled(), "run must re-enable after completion"

window.close()
app.processEvents()
assert window.snapshot().state == "closed", window.snapshot().state

print("UI_E2E_OK " + json.dumps({
    "construct_s": round(construct_s, 3),
    "ready_s": round(ready_s, 2),
    "max_event_gap_s": round(max_gap, 3),
    "click_to_done_s": round(click_to_done_s, 2),
    "run_gap_s": round(run_gap, 3),
    "tcp": list(final.tcp),
    "images": len(final.images),
}))
"""


def test_real_window_loads_runs_and_updates_widgets(tmp_path: Path) -> None:
    env = os.environ.copy()
    env["QT_QPA_PLATFORM"] = "offscreen"
    env["PYTHONUTF8"] = "1"
    env["PYTHONIOENCODING"] = "utf-8"
    env["LLM_ROBOT_OFFLINE"] = "1"
    env["LLM_ROBOT_DEMO_CACHE"] = str(tmp_path / "robot_cache.json")
    proc = subprocess.run(
        [sys.executable, "-c", _SCRIPT],
        cwd=str(ROOT),
        env=env,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=300,
    )
    assert proc.returncode == 0, (
        "real window e2e failed\n"
        f"STDOUT:\n{proc.stdout[-4000:]}\nSTDERR:\n{proc.stderr[-6000:]}"
    )
    lines = [line for line in proc.stdout.splitlines() if line.startswith("UI_E2E_OK ")]
    assert lines, proc.stdout[-3000:]
    result = json.loads(lines[-1][len("UI_E2E_OK "):])
    assert result["construct_s"] < 3.0, f"window construction blocked too long: {result}"
    assert result["run_gap_s"] < 0.5, f"GUI froze during execution: {result}"
    assert result["click_to_done_s"] < 30.0, result
    assert result["images"] == 3
    assert len(result["tcp"]) == 3
