"""Performance/regression budgets for ActLLM's hot user paths.

Run directly (plain Python, no pytest needed)::

    .venv\\Scripts\\python.exe benchmarks\\perf_gate.py

The gate deliberately uses generous budgets (roughly 5-20x observed values) so
it catches architectural regressions (e.g. re-importing torch in the UI thread,
rebuilding an expert on every switch, slow CLI startup, or an accidental
O(n²) dataset path) without flaking on shared CI runners.  It prints a JSON
report and exits non-zero on any budget violation.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PYTHON = Path(sys.executable)
BUDGETS_MS: dict[str, float] = {
    "import_agent_light_ms": 2500.0,
    "cli_help_ms": 4000.0,
    "ui_window_construct_ms": 1500.0,
    "expert_cache_hit_ms": 750.0,
    "expert_sample_100_mean_ms": 15.0,
    "dataset_export_16_pairs_ms": 20000.0,
}


def _run_json_script(script: str, *, env_extra: dict[str, str] | None = None, timeout: int = 180) -> dict:
    env = os.environ.copy()
    env["PYTHONUTF8"] = "1"
    env["PYTHONIOENCODING"] = "utf-8"
    env.setdefault("QT_QPA_PLATFORM", "offscreen")
    env.setdefault("LLM_ROBOT_OFFLINE", "1")
    if env_extra:
        env.update(env_extra)
    proc = subprocess.run(
        [str(PYTHON), "-c", script],
        cwd=str(ROOT),
        env=env,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=timeout,
    )
    if proc.returncode != 0:
        raise RuntimeError(
            f"probe failed (exit {proc.returncode})\nSTDOUT:\n{proc.stdout[-3000:]}\nSTDERR:\n{proc.stderr[-5000:]}"
        )
    lines = [line for line in proc.stdout.splitlines() if line.startswith("MEASURE ")]
    if not lines:
        raise RuntimeError(f"probe returned no MEASURE line\nSTDOUT:\n{proc.stdout[-2000:]}")
    return json.loads(lines[-1][len("MEASURE "):])


def measure_import_agent() -> float:
    script = """
import json, sys, time
t = time.perf_counter()
import llm_robot.agent
ms = (time.perf_counter() - t) * 1000.0
assert "torch" not in sys.modules, "importing llm_robot.agent pulled in torch"
assert "PySide6" not in sys.modules, "importing llm_robot.agent pulled in Qt"
print("MEASURE " + json.dumps({"ms": ms}))
"""
    return float(_run_json_script(script)["ms"])


def measure_cli_help() -> float:
    exe = PYTHON.with_name("llm-robot.exe" if os.name == "nt" else "llm-robot")
    cmd = [str(exe)] if exe.exists() else [str(PYTHON), "-m", "llm_robot.cli"]
    env = os.environ.copy()
    env["PYTHONUTF8"] = "1"
    env["LLM_ROBOT_OFFLINE"] = "1"
    started = time.perf_counter()
    proc = subprocess.run(
        [*cmd, "--help"], cwd=str(ROOT), env=env, capture_output=True, text=True, timeout=60
    )
    elapsed = (time.perf_counter() - started) * 1000.0
    if proc.returncode != 0:
        raise RuntimeError(f"--help failed: {proc.stderr[-2000:]}")
    for command in ("dataset", "record-demo", "demo", "run-suite"):
        if command not in proc.stdout:
            raise RuntimeError(f"--help no longer lists {command!r}")
    return elapsed


def measure_ui_construct() -> float:
    script = r"""
import json
import sys
import time

from PySide6 import QtWidgets

import llm_robot.ui.window as window_module
from llm_robot.agent.session import SessionSnapshot


class _FakeSession:
    def __init__(self, *args, **kwargs):
        self._snap = SessionSnapshot(revision=1, state="loading", status="loading", env_name="reach", manipulator="franka", gripper="robotiq")
    def snapshot(self):
        return self._snap
    def close(self, timeout=0):
        pass


window_module.AgentSession = _FakeSession
app = QtWidgets.QApplication([])
start = time.perf_counter()
window = window_module.DemoWindow(env_name="reach", mode="offline")
window.show()
ms = (time.perf_counter() - start) * 1000.0
assert "torch" not in sys.modules, "DemoWindow construction pulled in torch"
assert "dexsuite" not in sys.modules, "DemoWindow construction pulled in dexsuite"
window.close()
app.processEvents()
print("MEASURE " + json.dumps({"ms": ms}))
"""
    return float(_run_json_script(script)["ms"])


def measure_expert_cache_and_inference() -> dict:
    """Build once, then measure cache-hit load and steady-state sampling."""
    import numpy as np

    from llm_robot.agent.expert_cache import load_or_build_demo_expert

    class _FakeSim:
        arm_dof = 3
        joint_low = np.array([-2.6, -2.6, -2.6])
        joint_high = np.array([2.6, 2.6, 2.6])
        control_dt = 0.01

    cache_dir = Path(tempfile.mkdtemp(prefix="actllm_perf_expert_"))
    os.environ["LLM_ROBOT_EXPERT_CACHE"] = str(cache_dir)
    try:
        sim = _FakeSim()
        first = load_or_build_demo_expert(sim)
        start = time.perf_counter()
        second = load_or_build_demo_expert(sim)
        cache_ms = (time.perf_counter() - start) * 1000.0
        # Verify cached weights are genuinely equivalent.
        q = np.array([0.1, -0.2, 0.3])
        qd = np.zeros(3)
        target = np.array([0.4, -0.3, 0.2])
        a = first.sample(q, qd, target).positions
        b = second.sample(q, qd, target).positions
        assert np.allclose(a, b, atol=1e-7), "cached expert produced different outputs"

        start = time.perf_counter()
        for _ in range(100):
            second.sample(q, qd, target)
        mean_sample_ms = (time.perf_counter() - start) * 1000.0 / 100.0
        return {"expert_cache_hit_ms": cache_ms, "expert_sample_100_mean_ms": mean_sample_ms}
    finally:
        shutil.rmtree(cache_dir, ignore_errors=True)


def measure_dataset_export() -> float:
    from llm_robot.datasets.lerobot import export_pairs, validate_dataset

    tmp = Path(tempfile.mkdtemp(prefix="actllm_perf_dataset_"))
    try:
        out = tmp / "reach"
        start = time.perf_counter()
        export_pairs(out, generator="reach", num_pairs=16, seed=0, chunk_horizon=10, overwrite=True)
        report = validate_dataset(out)
        ms = (time.perf_counter() - start) * 1000.0
        if not report.ok:
            raise RuntimeError(f"exported dataset failed validation: {report.errors[:3]}")
        return ms
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def main() -> int:
    measurements: dict[str, float] = {}
    measurements["import_agent_light_ms"] = measure_import_agent()
    measurements["cli_help_ms"] = measure_cli_help()
    measurements["ui_window_construct_ms"] = measure_ui_construct()
    measurements.update(measure_expert_cache_and_inference())
    measurements["dataset_export_16_pairs_ms"] = measure_dataset_export()

    failures: list[str] = []
    for name, budget in BUDGETS_MS.items():
        value = float(measurements[name])
        status = "PASS" if value <= budget else "FAIL"
        if value > budget:
            failures.append(f"{name}={value:.2f}ms > budget {budget:.2f}ms")
        print(f"[{status}] {name}: {value:.2f} ms / {budget:.0f} ms")

    report = {
        "ok": not failures,
        "budgets_ms": BUDGETS_MS,
        "measurements_ms": {key: round(float(value), 3) for key, value in measurements.items()},
        "failures": failures,
    }
    print("PERF_GATE " + json.dumps(report, sort_keys=True))
    return 0 if not failures else 1


if __name__ == "__main__":
    raise SystemExit(main())
