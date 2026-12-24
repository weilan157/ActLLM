"""Real DexSuite integration test for the background AgentSession owner.

Run in a **fresh subprocess**: Genesis/Quadrants binds LLVM initialization to the
thread that first builds a scene.  The desktop app starts AgentSession before
any other DexSuite use, so its worker owns that lifecycle from the beginning.
Other tests in this suite build scenes on the pytest main thread, which would
make a same-process worker build fail with a Quadrants main-thread assertion.
The subprocess gives an accurate clean-launch check for the production path.
"""

from __future__ import annotations

import importlib.util
import os
import subprocess
import sys
from pathlib import Path

import pytest

pytestmark = pytest.mark.integration

ROOT = Path(__file__).resolve().parents[1]

_PROBE = r"""
import json
from llm_robot.agent.session import AgentSession

session = AgentSession(
    env_name="reach",
    manipulator="franka",
    gripper="robotiq",
    mode="offline",
    camera_size=48,
    tick_interval_s=0.01,
    camera_interval_s=0.2,
    max_cached_controllers=0,
)
try:
    ready = session.wait_ready(timeout=180)
    assert ready.state == "ready", ready.status
    assert ready.env_name == "reach"
    assert ready.arm_dof == 7
    assert ready.tcp is not None and len(ready.tcp) == 3
    assert set(ready.images) >= {"front", "overhead", "wrist"}
    assert all(image.ndim == 3 and image.shape[2] == 3 for image in ready.images.values())

    revision = session.run("move to (0.40, 0.10, 0.35)")
    final = session.wait_turn(timeout=120, after_revision=revision)
    assert final.state == "completed", final.status
    assert final.plan_source == "rules"
    assert "第 1 轮" in final.plan_text
    assert "全部技能执行完成" in final.log_text
    assert final.metrics.get("success") is True
    assert final.metrics.get("steps_succeeded") == 1
    assert final.tcp is not None
    assert final.images
    print("SESSION_OK " + json.dumps({
        "state": final.state,
        "steps_succeeded": final.metrics.get("steps_succeeded"),
        "chunks": final.metrics.get("chunks"),
    }))
finally:
    session.close(timeout=5)
assert session.snapshot().state == "closed"
"""


def test_agent_session_loads_and_runs_dexsuite_on_worker_thread() -> None:
    if importlib.util.find_spec("dexsuite") is None:
        pytest.skip("dexsuite is not installed")

    env = os.environ.copy()
    env["PYTHONUTF8"] = "1"
    env["PYTHONIOENCODING"] = "utf-8"
    env["LLM_ROBOT_OFFLINE"] = "1"
    proc = subprocess.run(
        [sys.executable, "-c", _PROBE],
        cwd=str(ROOT),
        env=env,
        capture_output=True,
        text=True,
        timeout=300,
    )
    assert proc.returncode == 0, (
        "clean subprocess AgentSession integration failed\n"
        f"STDOUT:\n{proc.stdout[-4000:]}\nSTDERR:\n{proc.stderr[-6000:]}"
    )
    assert "SESSION_OK" in proc.stdout, proc.stdout[-2000:]
