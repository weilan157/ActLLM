"""Threaded AgentSession tests using a deterministic fake controller.

These tests exercise the non-blocking worker contract (snapshots, commands,
pause/resume, reset and controller LRU caching) without building DexSuite.
"""

from __future__ import annotations

import time
from types import SimpleNamespace

import numpy as np
import pytest

pytestmark = pytest.mark.unit

from llm_robot.agent.session import AgentSession


class _FakePlan:
    def __init__(self, text: str = "Fake plan") -> None:
        self.text = text
        self.steps = [SimpleNamespace(type="move", params={"x": 0.4, "y": 0.1, "z": 0.3})]
        self.source = "rules"
        self.latency_ms = 1.2
        self.error = ""
        self.model = ""
        self.thinking = False


class _FakeRun:
    def __init__(self, instruction: str = "") -> None:
        self.instruction = instruction
        self.plan = _FakePlan()
        self.events: list[dict] = []
        self.completed = False
        self.failed_reason = ""


class _FakeObs:
    def __init__(self, i: int = 0) -> None:
        self.q = np.linspace(-0.1, 0.1, 7) + 0.01 * i
        self.qd = np.full(7, 0.05 * i)
        self.tcp = np.array([0.30, 0.0, 0.40]) + 0.001 * i
        self.gripper = 0.1 * i
        self.time = 0.05 * i
        self.targets = {}
        self.images = {
            "front": np.zeros((4, 4, 3), dtype=np.uint8),
            "overhead": np.zeros((4, 4, 3), dtype=np.uint8),
            "wrist": np.zeros((4, 4, 3), dtype=np.uint8),
        }


class _FakeSim:
    def __init__(self, env_name: str, manipulator: str, gripper: str) -> None:
        self.env_name = env_name
        self.manipulator = manipulator
        self.gripper = gripper
        self.arm_dof = 7
        self.task_success = False
        self.ik_calls = 0
        self._obs = _FakeObs(0)

    def observe(self, capture_images: bool = False) -> _FakeObs:
        return self._obs

    def solve_ik(self, target, q_init=None, orientation="hold") -> np.ndarray:
        self.ik_calls += 1
        return np.zeros(7)


class _FakeRunner:
    def __init__(self) -> None:
        self.events: list[dict] = []
        self.plan = None
        self.tick_log: list[int] = []

    def metrics(self) -> dict:
        return {
            "success": True,
            "steps": 1,
            "steps_succeeded": 1,
            "chunks": 1,
            "simulation_time_s": 0.10,
            "env": "fake",
            "plan_source": "rules",
        }


class FakeController:
    """Stand-in for DemoController with the small surface AgentSession uses."""

    created: list["FakeController"] = []
    ticks_needed: int = 2

    def __init__(
        self,
        env_name: str = "reach",
        *,
        manipulator: str = "franka",
        gripper: str = "robotiq",
        camera_size: int = 160,
        model_path=None,
        seed: int = 0,
        **kwargs,
    ) -> None:
        self.env_name = env_name
        self.manipulator = manipulator
        self.gripper = gripper
        self.camera_size = camera_size
        self.seed = seed
        self.model_path = model_path
        self.use_deepseek = False
        self.llm_settings = kwargs.get("llm_settings")
        self.sim = _FakeSim(env_name, manipulator, gripper)
        self.runner = _FakeRunner()
        self.run = None
        self.turn_count = 0
        self.closed = False
        self._running = False
        self._ticks = 0
        FakeController.created.append(self)

    def start(self, instruction: str):
        self._ticks = 0
        self._running = True
        self.turn_count += 1
        self.run = _FakeRun(instruction)
        self.runner.events = [{"t": 0.0, "kind": "plan", "message": "fake plan"}]
        return self.run

    def tick(self, control_steps: int = 1) -> bool:
        self._ticks += 1
        self.sim._obs = _FakeObs(self._ticks)
        self.runner.events.append({"t": 0.05 * self._ticks, "kind": "skill", "message": f"tick {self._ticks}"})
        if self._ticks >= FakeController.ticks_needed:
            self._running = False
            self.run.completed = True
            self.runner.events.append({"t": 0.05 * self._ticks, "kind": "done", "message": "fake done"})
            return False
        return True

    def is_running(self) -> bool:
        return self._running

    def reset(self) -> None:
        self.run = None
        self.runner.events = []
        self.runner.plan = None
        self.turn_count = 0
        self._ticks = 0
        self._running = False
        self.sim._obs = _FakeObs(0)

    def close(self) -> None:
        self.closed = True


@pytest.fixture
def fake_controller(monkeypatch):
    FakeController.created = []
    FakeController.ticks_needed = 2
    import llm_robot.agent.orchestrator as orchestrator

    monkeypatch.setattr(orchestrator, "DemoController", FakeController)

    def fake_catalog(self):
        return {
            "available_envs": ("reach", "pick_place"),
            "available_manipulators": ("franka",),
            "available_grippers": ("robotiq",),
            "gripper_map": {"franka": ("robotiq",)},
        }

    monkeypatch.setattr(AgentSession, "_catalog", fake_catalog)
    return FakeController


def test_session_loads_runs_resets_and_reuses_scene(fake_controller, tmp_path, monkeypatch) -> None:
    log_file = tmp_path / "session_full.log"
    monkeypatch.setenv("LLM_ROBOT_SESSION_LOG", str(log_file))
    session = AgentSession(
        env_name="reach",
        manipulator="franka",
        gripper="robotiq",
        mode="offline",
        camera_size=32,
        tick_interval_s=0.005,
        camera_interval_s=0.01,
        max_cached_controllers=2,
    )
    try:
        ready = session.wait_ready(timeout=15)
        assert ready.state == "ready"
        assert ready.env_name == "reach"
        assert ready.arm_dof == 7
        assert ready.tcp is not None
        assert set(ready.images) == {"front", "overhead", "wrist"}
        assert len(fake_controller.created) == 1
        first = fake_controller.created[0]
        assert first.sim.ik_calls >= 2  # hold + position-only warmup

        # Load a second environment: builds a new scene, parks the first in LRU.
        revision = session.snapshot().revision
        session.load("pick_place", "franka", "robotiq")
        second = session.wait_ready(timeout=15, after_revision=revision)
        assert second.state == "ready"
        assert second.env_name == "pick_place"
        assert len(fake_controller.created) == 2
        assert second.status.endswith("自由度）")
        assert not first.closed

        # Switch back: no new controller is constructed, cached scene is reset.
        revision = session.snapshot().revision
        before_turn = session.snapshot()
        session.load("reach", "franka", "robotiq")
        hit = session.wait_ready(timeout=15, after_revision=revision)
        assert hit.env_name == "reach"
        assert "缓存复用" in hit.status
        assert len(fake_controller.created) == 2
        assert first is fake_controller.created[0]
        assert hit.images and hit.image_revision > before_turn.image_revision

        # Run a turn; snapshots expose plan/log/metrics without touching the UI.
        run_revision = session.run("move to (0.40, 0.10, 0.35)")
        final = session.wait_turn(timeout=15, after_revision=run_revision)
        assert final.state == "completed"
        assert "完成" in final.status
        assert "第 1 轮" in final.plan_text
        assert "fake done" in final.log_text
        assert final.plan_source == "rules"
        assert final.metrics["steps_succeeded"] == 1
        assert final.images

        # Reset clears the plan but MUST retain the complete log history (and
        # append a reset marker); the same controller returns to ready.
        revision = session.snapshot().revision
        session.reset()
        reset = session.wait_for(
            lambda s: s.state == "ready" and s.revision > revision and s.plan_text == "",
            timeout=15,
        )
        assert "fake done" in reset.log_text
        assert "环境已重置" in reset.log_text and "不截断" in reset.log_text
        assert "完整日志文件" in reset.log_text
        assert log_file.exists()
        persisted = log_file.read_text(encoding="utf-8")
        assert "fake done" in persisted
        assert "环境已重置" in persisted
        assert reset.env_name == "reach"
        assert reset.state == "ready"

        # Cached scenes are all released on close.
        session.close(timeout=5)
        assert "会话结束" in log_file.read_text(encoding="utf-8")
        assert session.snapshot().state == "closed"
        assert first.closed
        assert fake_controller.created[1].closed
    finally:
        session.close(timeout=5)


def test_session_pause_resume_and_cache_disable(fake_controller) -> None:
    FakeController.ticks_needed = 6
    session = AgentSession(
        env_name="reach",
        manipulator="franka",
        gripper="robotiq",
        mode="offline",
        camera_size=32,
        tick_interval_s=0.01,
        camera_interval_s=0.5,
        max_cached_controllers=0,
    )
    try:
        session.wait_ready(timeout=15)
        first = fake_controller.created[0]
        revision = session.snapshot().revision
        session.load("pick_place", "franka", "robotiq")
        session.wait_ready(timeout=15, after_revision=revision)
        # Disabled cache closes the parked controller instead of keeping it.
        assert first.closed
        assert len(fake_controller.created) == 2

        run_revision = session.run("move")
        running = session.wait_for(lambda s: s.state == "running", timeout=10)
        assert running.plan_source == "rules"
        session.set_paused(True)
        paused = session.wait_for(lambda s: s.state == "paused", timeout=10)
        assert paused.paused is True
        ticks_at_pause = fake_controller.created[-1]._ticks
        time.sleep(0.08)
        assert fake_controller.created[-1]._ticks == ticks_at_pause

        session.set_paused(False)
        final = session.wait_turn(timeout=15, after_revision=run_revision)
        assert final.state == "completed"
        assert final.paused is False
    finally:
        session.close(timeout=5)
