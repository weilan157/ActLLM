"""AgentSession task-level retry and memory-preserving UI reset (no DexSuite/network)."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

from llm_robot.agent.session import AgentSession

pytestmark = pytest.mark.unit


class _Plan:
    def __init__(self, text: str = "stack red on blue") -> None:
        self.text = text
        self.steps = [SimpleNamespace(type="pick", params={"label": "red cube"})]
        self.source = "deepseek"
        self.latency_ms = 1.0
        self.error = ""
        self.model = "fake-model"
        self.thinking = False


class _Run:
    def __init__(self, instruction: str) -> None:
        self.instruction = instruction
        self.plan = _Plan()
        self.events: list[dict] = []
        self.completed = False
        self.failed_reason = ""


class _Obs:
    def __init__(self, i: int = 0) -> None:
        self.q = np.linspace(-0.1, 0.1, 7) + 0.01 * i
        self.qd = np.full(7, 0.05 * i)
        self.tcp = np.array([0.30, 0.0, 0.40]) + 0.001 * i
        self.gripper = 0.1 * i
        self.time = 0.05 * i
        self.targets: dict = {}
        self.images = {
            "front": np.zeros((4, 4, 3), dtype=np.uint8),
            "overhead": np.zeros((4, 4, 3), dtype=np.uint8),
            "wrist": np.zeros((4, 4, 3), dtype=np.uint8),
        }


class _Sim:
    def __init__(self) -> None:
        self.env_name = "stack"
        self.manipulator = "franka"
        self.gripper = "robotiq"
        self.arm_dof = 7
        self.task_success = False
        self._obs = _Obs(0)

    def observe(self, capture_images: bool = False) -> _Obs:
        return self._obs

    def solve_ik(self, target, q_init=None, orientation="hold"):
        return np.zeros(7)


class _Runner:
    def __init__(self) -> None:
        self.events: list[dict] = []
        self.plan = None
        self.verified_success = None
        self.failed_reason = ""
        self.aborted = False

    def metrics(self) -> dict:
        return {
            "success": self.verified_success is True,
            "steps": 1,
            "steps_succeeded": 1 if self.verified_success else 0,
            "chunks": 1,
            "simulation_time_s": 0.1,
            "env": "stack",
            "plan_source": "deepseek",
        }


class RetryFakeController:
    """Fails the first ``fail_attempts`` rounds, then verifies successfully."""

    created: list["RetryFakeController"] = []
    fail_attempts: int = 1

    def __init__(self, env_name: str = "stack", **kwargs) -> None:
        self.env_name = env_name
        self.manipulator = kwargs.get("manipulator", "franka")
        self.gripper = kwargs.get("gripper", "robotiq")
        self.camera_size = kwargs.get("camera_size", 160)
        self.seed = kwargs.get("seed", 0)
        self.model_path = kwargs.get("model_path")
        self.use_deepseek = True
        self.real_mode_active = True
        self.llm_settings = kwargs.get("llm_settings")
        self.sim = _Sim()
        self.runner = _Runner()
        self.run = None
        self.turn_count = 0
        self.skill_refinements: list[dict] = []
        self.lessons: list[str] = []
        self.attempts_started = 0
        self.reset_kwargs: list[bool] = []
        self.closed = False
        self._running = False
        self._ticks = 0
        RetryFakeController.created.append(self)

    def start(self, instruction: str):
        self.attempts_started += 1
        self.turn_count += 1
        self._ticks = 0
        self._running = True
        self.run = _Run(instruction)
        self.runner.plan = self.run.plan
        self.runner.verified_success = None
        self.runner.failed_reason = ""
        self.runner.aborted = False
        self.runner.events = [{"t": 0.0, "kind": "plan", "message": f"attempt {self.attempts_started} plan"}]
        return self.run

    def tick(self, control_steps: int = 1) -> bool:
        self._ticks += 1
        self.runner.events.append(
            {"t": 0.05 * self._ticks, "kind": "skill", "message": f"attempt {self.attempts_started} tick {self._ticks}"}
        )
        if self._ticks < 2:
            return True
        self._running = False
        self.run.completed = True
        if self.attempts_started <= self.fail_attempts:
            self.runner.verified_success = False
            self.runner.failed_reason = "mock pick missed"
            self.run.failed_reason = "mock pick missed"
            # Simulate the post-round reflection producing one refined skill.
            self.skill_refinements.append(
                {
                    "round": self.turn_count,
                    "step_index": 0,
                    "source": "reflection",
                    "skill": "pick",
                    "trigger": "wrist pixel missed the cube",
                    "check": "re-ground the current wrist pixel",
                    "action": "re-ground and pick again",
                }
            )
            self.lessons.append("re-ground the current wrist pixel")
            self.runner.events.append({"t": 0.1, "kind": "learn", "message": "refined skill: re-ground and pick again"})
            self.runner.events.append({"t": 0.1, "kind": "error", "message": "mock pick missed"})
        else:
            self.runner.verified_success = True
            self.runner.events.append({"t": 0.1, "kind": "done", "message": "stack done"})
        return False

    def is_running(self) -> bool:
        return self._running

    def reset(self, *, keep_memory: bool = False) -> None:
        self.reset_kwargs.append(bool(keep_memory))
        self.run = None
        self.runner.events = []
        self.runner.plan = None
        self.runner.verified_success = None
        self.runner.failed_reason = ""
        self.runner.aborted = False
        self._ticks = 0
        self._running = False
        self.sim._obs = _Obs(0)
        if not keep_memory:
            self.turn_count = 0
            self.skill_refinements = []
            self.lessons = []

    def observe(self, **kwargs):
        return self.sim.observe(**kwargs)

    def close(self) -> None:
        self.closed = True


@pytest.fixture
def retry_controller(monkeypatch):
    RetryFakeController.created = []
    RetryFakeController.fail_attempts = 1
    import llm_robot.agent.orchestrator as orchestrator

    monkeypatch.setattr(orchestrator, "DemoController", RetryFakeController)

    def fake_catalog(self):
        return {
            "available_envs": ("stack",),
            "available_manipulators": ("franka",),
            "available_grippers": ("robotiq",),
            "gripper_map": {"franka": ("robotiq",)},
        }

    monkeypatch.setattr(AgentSession, "_catalog", fake_catalog)
    return RetryFakeController


def _new_session(tick_interval_s: float = 0.005) -> AgentSession:
    return AgentSession(
        env_name="stack",
        manipulator="franka",
        gripper="robotiq",
        mode="auto",
        camera_size=32,
        tick_interval_s=tick_interval_s,
        camera_interval_s=0.01,
        max_cached_controllers=0,
    )


def test_session_retries_failed_round_and_reset_keeps_skill_memory(retry_controller, monkeypatch) -> None:
    monkeypatch.setenv("LLM_ROBOT_MAX_RETRIES", "2")
    session = _new_session()
    try:
        session.wait_ready(timeout=15)
        revision = session.run("stack red cube on blue cube")
        final = session.wait_turn(timeout=15, after_revision=revision)
        assert final.state == "completed"
        assert final.retry_max == 2 and final.retry_attempts == 1
        assert "重试 1 次后" in final.status
        assert "重试 1/2" in final.log_text and "保留 1 条技能记忆" in final.log_text
        assert "attempt 2 plan" in final.log_text
        controller = retry_controller.created[-1]
        assert controller.attempts_started == 2
        assert controller.reset_kwargs == [True]
        assert len(controller.skill_refinements) == 1
        assert final.metrics["success"] is True

        # UI "重置环境": scene resets but learned refinements survive.
        before = session.snapshot().revision
        session.reset()
        ready = session.wait_for(
            lambda s: s.state == "ready" and s.revision > before, timeout=15
        )
        assert ready.retry_attempts == 0 and ready.retry_max == 0
        assert "保留 1 条精炼技能记忆" in ready.status
        assert controller.reset_kwargs == [True, True]
        assert len(controller.skill_refinements) == 1
        assert controller.run is None
    finally:
        session.close(timeout=5)


def test_session_stops_after_retry_budget(retry_controller, monkeypatch) -> None:
    monkeypatch.setenv("LLM_ROBOT_MAX_RETRIES", "1")
    retry_controller.fail_attempts = 99
    session = _new_session()
    try:
        session.wait_ready(timeout=15)
        revision = session.run("stack red cube on blue cube")
        final = session.wait_turn(timeout=15, after_revision=revision)
        assert final.state == "failed"
        assert final.retry_attempts == 1
        assert "已达最大重试次数 1" in final.log_text
        assert "已重试 1 次" in final.status
        controller = retry_controller.created[-1]
        assert controller.attempts_started == 2
        assert controller.reset_kwargs == [True]
    finally:
        session.close(timeout=5)
