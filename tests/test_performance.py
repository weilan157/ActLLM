"""Performance budget gate test (delegates to benchmarks/perf_gate.py)."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

pytestmark = pytest.mark.performance

ROOT = Path(__file__).resolve().parents[1]


def test_performance_budgets_pass() -> None:
    env = os.environ.copy()
    env["PYTHONUTF8"] = "1"
    env["PYTHONIOENCODING"] = "utf-8"
    env["LLM_ROBOT_OFFLINE"] = "1"
    proc = subprocess.run(
        [sys.executable, str(ROOT / "benchmarks" / "perf_gate.py")],
        cwd=str(ROOT),
        env=env,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=180,
    )
    assert proc.returncode == 0, f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    lines = [line for line in proc.stdout.splitlines() if line.startswith("PERF_GATE ")]
    assert lines, proc.stdout[-2000:]
    report = json.loads(lines[-1][len("PERF_GATE "):])
    assert report["ok"] is True, report["failures"]
    assert set(report["measurements_ms"]) == set(report["budgets_ms"])
    assert report["measurements_ms"]["import_agent_light_ms"] < 2500
    assert report["measurements_ms"]["ui_window_construct_ms"] < 1500
