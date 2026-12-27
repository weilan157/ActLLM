"""The Qt window is a thin snapshot consumer; verify it never blocks on work."""

from __future__ import annotations

import os
from dataclasses import replace

import numpy as np
import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")


class _FakeSession:
    """Deterministic stand-in for AgentSession (no thread, no simulator)."""

    def __init__(
        self,
        env_name="reach",
        manipulator="franka",
        gripper="robotiq",
        *,
        mode="auto",
        model_path=None,
        camera_size=160,
        seed=0,
        auto_start=True,
    ) -> None:
        from llm_robot.agent.session import SessionSnapshot

        self.instructions: list[str] = []
        self.loads: list[tuple] = []
        self.resets = 0
        self.closed = False
        self._revision = 0
        self.snapshot_value = SessionSnapshot(
            revision=self._revision,
            state="loading",
            status="后台加载中…",
            env_name=env_name,
            manipulator=manipulator,
            gripper=gripper,
            available_envs=("reach", "pick_place"),
            available_manipulators=("franka",),
            available_grippers=("robotiq",),
            gripper_map={"franka": ("robotiq",)},
            busy=True,
        )

    def snapshot(self):
        return self.snapshot_value

    def _update(self, **changes):
        self._revision += 1
        self.snapshot_value = replace(self.snapshot_value, revision=self._revision, **changes)

    def set_ready(self, **overrides):
        changes = dict(
            state="ready",
            status="DexSuite 环境 reach 就绪（franka+robotiq · 7 自由度）",
            env_name="reach",
            manipulator="franka",
            gripper="robotiq",
            arm_dof=7,
            tcp=(0.30, 0.0, 0.40),
            gripper_value=0.0,
            sim_time=0.0,
            images={"front": np.zeros((4, 4, 3), dtype=np.uint8)},
            image_revision=self._revision + 1,
            busy=False,
        )
        changes.update(overrides)
        self._update(**changes)

    def set_completed(self):
        self._update(
            state="completed",
            status="完成 ✓  steps=1/1 chunks=1 t=0.10s",
            plan_text="[第 1 轮 · rules] Fake plan\n  1. move {'x': 0.4}",
            log_text="───── 第 1 轮 · 指令：move ─────\n[done] 全部技能执行完成",
            plan_source="rules",
            metrics={"steps_succeeded": 1, "steps": 1, "chunks": 1},
            busy=False,
        )

    def run(self, instruction: str) -> int:
        self.instructions.append(instruction)
        current = self.snapshot_value
        self._update(
            state="planning",
            status="规划中（DexSuite reach · 规则）…",
            pending_instruction=instruction,
            busy=True,
        )
        return current.revision

    def load(self, env_name, manipulator, gripper, *, mode=None, model_path=None) -> None:
        self.loads.append((env_name, manipulator, gripper, mode))
        self._update(
            state="loading",
            status="后台加载中…",
            env_name=env_name,
            manipulator=manipulator,
            gripper=gripper,
            busy=True,
        )

    def reset(self) -> None:
        self.resets += 1

    def set_paused(self, paused: bool) -> None:
        self._update(
            state="paused" if paused else "running",
            paused=paused,
            status="已暂停" if paused else "继续执行",
        )

    def close(self, timeout: float = 2.0) -> None:
        self.closed = True


@pytest.fixture(scope="module")
def qapp():
    from PySide6 import QtWidgets

    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    return app


@pytest.fixture
def window(qapp, tmp_path, monkeypatch):
    import llm_robot.ui.window as window_module

    monkeypatch.setenv("LLM_ROBOT_DEMO_CACHE", str(tmp_path / "robot_cache.json"))
    monkeypatch.setattr(window_module, "AgentSession", _FakeSession)
    w = window_module.DemoWindow(env_name="reach", mode="offline")
    yield w
    w.close()
    qapp.processEvents()


def test_window_constructs_immediately_while_session_loads(window) -> None:
    assert window.snapshot().state == "loading"
    assert "后台加载" in window.status_label.text()
    assert not window.run_button.isEnabled()
    assert window.env_combo.currentText() == "reach"


def test_window_renders_snapshot_and_delegates_actions(window) -> None:
    session: _FakeSession = window.session
    session.set_ready()
    window._on_tick()

    assert window.run_button.isEnabled()
    assert window.reset_button.isEnabled()
    assert not window.pause_button.isEnabled()
    assert window.status_label.text().startswith("DexSuite 环境 reach 就绪")
    assert window.camera_labels["front"].pixmap() is not None
    assert "环境画面" in window.view_label.text()
    assert "reach" in window.view_label.text()

    window.input_edit.setText("move to (0.40, 0.10, 0.35)")
    window.run_button.click()
    assert session.instructions == ["move to (0.40, 0.10, 0.35)"]
    assert not window.run_button.isEnabled()  # _run_pending guard

    window._on_tick()
    assert window.snapshot().state == "planning"
    assert not window.run_button.isEnabled()

    session.set_completed()
    window._on_tick()
    assert window.status_label.text().startswith("完成")
    assert "Fake plan" in window.plan_view.toPlainText()
    assert "全部技能执行完成" in window.log_view.toPlainText()
    assert window.run_button.isEnabled()


def test_window_switch_and_reset_commands(window) -> None:
    session: _FakeSession = window.session
    session.set_ready()
    window._on_tick()

    window.env_combo.setCurrentText("pick_place")
    window.switch_button.click()
    assert session.loads[-1][:3] == ("pick_place", "franka", "robotiq")
    window._on_tick()
    assert window.snapshot().state == "loading"
    assert not window.run_button.isEnabled()

    session.set_ready(
        env_name="pick_place",
        status="DexSuite 环境 pick_place 就绪（franka+robotiq · 7 自由度）",
        image_revision=session._revision + 10,
    )
    window._on_tick()
    assert window.env_combo.currentText() == "pick_place"
    assert window.run_button.isEnabled()

    window.reset_button.click()
    assert session.resets == 1


def test_window_thinking_mode_checkboxes_set_env(window, monkeypatch) -> None:
    """The four UI checkboxes control thinking per LLM call (no restart)."""
    for name in (
        "LLM_ROBOT_THINKING",
        "LLM_ROBOT_FEEDBACK_THINKING",
        "LLM_ROBOT_ALIGN_THINKING",
        "LLM_ROBOT_VERIFY_THINKING",
    ):
        monkeypatch.setenv(name, "0")
    window.plan_thinking_check.setChecked(False)
    window.process_thinking_check.setChecked(False)
    window.align_thinking_check.setChecked(False)
    window.verify_thinking_check.setChecked(False)

    window.process_thinking_check.setChecked(True)
    assert os.environ["LLM_ROBOT_FEEDBACK_THINKING"] == "1"
    assert os.environ["LLM_ROBOT_ALIGN_THINKING"] == "0"
    assert os.environ["LLM_ROBOT_THINKING"] == "0"
    assert os.environ["LLM_ROBOT_VERIFY_THINKING"] == "0"

    window.process_thinking_check.setChecked(False)
    assert os.environ["LLM_ROBOT_FEEDBACK_THINKING"] == "0"
    window.align_thinking_check.setChecked(True)
    assert os.environ["LLM_ROBOT_ALIGN_THINKING"] == "1"
    window.align_thinking_check.setChecked(False)
    assert os.environ["LLM_ROBOT_ALIGN_THINKING"] == "0"

    window.plan_thinking_check.setChecked(True)
    assert os.environ["LLM_ROBOT_THINKING"] == "1"
    window.verify_thinking_check.setChecked(True)
    assert os.environ["LLM_ROBOT_VERIFY_THINKING"] == "1"
