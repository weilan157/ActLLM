"""PySide6 window for the DexSuite demo.

The window is intentionally thin: it renders snapshots and sends commands to
:class:`llm_robot.agent.session.AgentSession`.  It never imports PyTorch,
Genesis or DexSuite directly, never builds a scene, never steps simulation and
never performs HTTP calls on the GUI thread.  As a result the window can paint
and respond during startup, environment switches, DeepSeek calls and rendering.
"""

from __future__ import annotations

import os
from typing import Any, Optional

from PySide6 import QtCore, QtWidgets

from ..agent.session import AgentSession, SessionSnapshot
from ..config import Settings
from ..simulation.dexsuite.catalog import GRIPPERS, MANIPULATORS, SINGLE_ARM_ENVS
from .ime import IME_HINT_TEXT
from .qt_utils import CAMERA_VIEWS, configure_font, frame_to_pixmap
from .robot_cache import load_robot_cache, save_robot_cache

WINDOW_TITLE = "llm_robot — DeepSeek 规划 + 动作块 · DexSuite 环境演示"
_RUNTIME_STATES = {"ready", "completed", "failed"}


def _env_flag(name: str, default: bool = False) -> bool:
    raw = os.environ.get(name)
    if raw is None:
        return bool(default)
    return raw.strip().lower() in {"1", "true", "yes", "on"}


class DemoWindow(QtWidgets.QMainWindow):
    """DexSuite environment switcher, live camera view, planning and action-chunk log."""

    def __init__(
        self,
        env_name: Optional[str] = None,
        mode: str = "auto",
        model: Optional[str] = None,
        manipulator: Optional[str] = None,
        gripper: Optional[str] = None,
    ) -> None:
        super().__init__()
        app = QtWidgets.QApplication.instance()
        if app is not None:
            configure_font(app)
        self.setWindowTitle(WINDOW_TITLE)
        self.resize(1360, 820)

        self.settings = Settings.load()
        self.mode = mode
        self.model = model
        self._robot_cache = load_robot_cache()
        self._start_env = env_name or self._robot_cache.get("last_env") or "reach"
        remembered = self._remembered_robot(self._start_env)
        self._start_manipulator = manipulator or (remembered or {}).get("manipulator") or "franka"
        self._start_gripper = gripper or (remembered or {}).get("gripper") or "robotiq"

        self._snapshot: Optional[SessionSnapshot] = None
        self._last_revision = -1
        self._last_image_revision = -1
        self._last_plan_text: Optional[str] = None
        self._last_log_text: Optional[str] = None
        self._applied_runtime_key: Optional[tuple[str, str, str]] = None
        self._run_pending = False
        self._catalog_signature: Optional[tuple[Any, ...]] = None

        self._build_ui()
        # Whatever the combos resolved to is the effective selection.
        self._start_env = self.env_combo.currentText()
        self._start_manipulator = self.manipulator_combo.currentText()
        self._start_gripper = str(self.gripper_combo.currentData() or self.gripper_combo.currentText())

        # The session starts loading in a worker thread; constructing this
        # window no longer imports torch/dexsuite or builds a Genesis scene.
        self.session = AgentSession(
            env_name=self._start_env,
            manipulator=self._start_manipulator,
            gripper=self._start_gripper,
            mode=self.mode,
            model_path=self.model,
            camera_size=160,
            seed=0,
        )
        self._snapshot = self.session.snapshot()
        self._timer = QtCore.QTimer(self)
        self._timer.setInterval(33)
        self._timer.timeout.connect(self._on_tick)
        self._timer.start()
        self._refresh_from_snapshot(force=True)

    # ---- remembered robot selection --------------------------------------
    def _remembered_robot(self, env_name: str) -> Optional[dict[str, str]]:
        entry = (self._robot_cache.get("envs") or {}).get(str(env_name))
        if isinstance(entry, dict) and entry.get("manipulator"):
            return {
                "manipulator": str(entry.get("manipulator")),
                "gripper": str(entry.get("gripper", "robotiq")),
            }
        return None

    def _remember_robot(self, env_name: str, manipulator: str, gripper: str) -> None:
        envs = self._robot_cache.setdefault("envs", {})
        envs[str(env_name)] = {"manipulator": manipulator, "gripper": gripper}
        self._robot_cache["last_env"] = str(env_name)
        save_robot_cache(self._robot_cache)

    # ---- UI construction ------------------------------------------------
    def _build_ui(self) -> None:
        root = QtWidgets.QWidget()
        self.setCentralWidget(root)
        layout = QtWidgets.QHBoxLayout(root)

        left = QtWidgets.QVBoxLayout()
        layout.addLayout(left, stretch=3)

        self.view_label = QtWidgets.QLabel("环境画面")
        self.view_label.setStyleSheet("font-size:12px; color:#64748b;")
        left.addWidget(self.view_label)

        self.camera_grid = QtWidgets.QGridLayout()
        self.camera_labels: dict[str, QtWidgets.QLabel] = {}
        for index, (key, caption) in enumerate(CAMERA_VIEWS):
            cell = QtWidgets.QVBoxLayout()
            cap = QtWidgets.QLabel(caption)
            cap.setStyleSheet("font-size:11px; color:#64748b;")
            frame = QtWidgets.QLabel()
            frame.setMinimumSize(320, 280)
            frame.setAlignment(QtCore.Qt.AlignCenter)
            frame.setStyleSheet("background:#11151c; border-radius:6px; color:#94a3b8;")
            frame.setText("等待环境画面…")
            cell.addWidget(cap)
            cell.addWidget(frame)
            self.camera_grid.addLayout(cell, index // 2, index % 2)
            self.camera_labels[key] = frame
        left.addLayout(self.camera_grid, stretch=1)

        side = QtWidgets.QVBoxLayout()
        layout.addLayout(side, stretch=2)

        title = QtWidgets.QLabel("DeepSeek 规划 + 动作块 · DexSuite 环境切换")
        title.setStyleSheet("font-size:16px; font-weight:700; color:#1f2933;")
        side.addWidget(title)

        hint = QtWidgets.QLabel(
            "选择 DexSuite 环境、机械臂与夹爪并输入指令，支持技能：move / pick / place / grip / wait / home / stop。\n"
            "动作由 System-1 动作块专家生成，100 Hz 等效内部控制，DeepSeek 仅输出技能级计划。"
        )
        hint.setWordWrap(True)
        hint.setStyleSheet("font-size:12px; color:#64748b;")
        side.addWidget(hint)

        env_row = QtWidgets.QHBoxLayout()
        env_row.addWidget(QtWidgets.QLabel("环境："))
        self.env_combo = QtWidgets.QComboBox()
        self.env_combo.addItems(list(SINGLE_ARM_ENVS))
        if self._start_env and self.env_combo.findText(self._start_env) < 0:
            self.env_combo.addItem(self._start_env)
        if self._start_env:
            self.env_combo.setCurrentText(self._start_env)
        env_row.addWidget(self.env_combo, stretch=1)
        self.switch_button = QtWidgets.QPushButton("切换环境")
        self.switch_button.clicked.connect(self._on_switch_env)
        env_row.addWidget(self.switch_button)
        side.addLayout(env_row)

        robot_row = QtWidgets.QHBoxLayout()
        robot_row.addWidget(QtWidgets.QLabel("机械臂："))
        self.manipulator_combo = QtWidgets.QComboBox()
        self.manipulator_combo.addItems(list(MANIPULATORS))
        if self._start_manipulator and self.manipulator_combo.findText(self._start_manipulator) < 0:
            self.manipulator_combo.addItem(self._start_manipulator)
        if self._start_manipulator:
            self.manipulator_combo.setCurrentText(self._start_manipulator)
        robot_row.addWidget(self.manipulator_combo, stretch=1)
        robot_row.addWidget(QtWidgets.QLabel("夹爪："))
        self.gripper_combo = QtWidgets.QComboBox()
        robot_row.addWidget(self.gripper_combo, stretch=1)
        self.apply_robot_button = QtWidgets.QPushButton("应用机型")
        self.apply_robot_button.clicked.connect(self._on_apply_robot)
        robot_row.addWidget(self.apply_robot_button)
        side.addLayout(robot_row)
        self.manipulator_combo.currentTextChanged.connect(self._on_manipulator_changed)
        self._refresh_gripper_choices(self.manipulator_combo.currentText(), preferred=self._start_gripper)

        thinking_row = QtWidgets.QHBoxLayout()
        thinking_row.addWidget(QtWidgets.QLabel("思考模式："))
        self.plan_thinking_check = QtWidgets.QCheckBox("规划/反思")
        self.plan_thinking_check.setToolTip(
            "规划、反思、onboarding 使用思考模式（LLM_ROBOT_THINKING）"
        )
        self.plan_thinking_check.setChecked(_env_flag("LLM_ROBOT_THINKING", False))
        thinking_row.addWidget(self.plan_thinking_check)
        self.process_thinking_check = QtWidgets.QCheckBox("过程监督")
        self.process_thinking_check.setToolTip(
            "逐技能状态反馈/重规划、motion proposal 使用思考模式"
            "（LLM_ROBOT_FEEDBACK_THINKING）"
        )
        self.process_thinking_check.setChecked(
            _env_flag("LLM_ROBOT_FEEDBACK_THINKING", False)
        )
        thinking_row.addWidget(self.process_thinking_check)
        self.align_thinking_check = QtWidgets.QCheckBox("对齐门")
        self.align_thinking_check.setToolTip(
            "预放置悬停对齐门使用思考模式（LLM_ROBOT_ALIGN_THINKING）；"
            "思考失败时会自动用非思考重试一次"
        )
        self.align_thinking_check.setChecked(
            _env_flag("LLM_ROBOT_ALIGN_THINKING", False)
        )
        thinking_row.addWidget(self.align_thinking_check)
        self.verify_thinking_check = QtWidgets.QCheckBox("最终校验")
        self.verify_thinking_check.setToolTip(
            "最终成功校验使用思考模式（LLM_ROBOT_VERIFY_THINKING）"
        )
        self.verify_thinking_check.setChecked(
            _env_flag("LLM_ROBOT_VERIFY_THINKING", True)
        )
        thinking_row.addWidget(self.verify_thinking_check)
        thinking_row.addStretch(1)
        side.addLayout(thinking_row)
        for check in (
            self.plan_thinking_check,
            self.process_thinking_check,
            self.align_thinking_check,
            self.verify_thinking_check,
        ):
            check.toggled.connect(self._on_thinking_changed)
        self._apply_thinking_options()

        row = QtWidgets.QHBoxLayout()
        self.input_edit = QtWidgets.QLineEdit()
        self.input_edit.setPlaceholderText("例如：pick cube and place at goal / move to (0.45, 0.1, 0.35)")
        self.input_edit.returnPressed.connect(self._on_run)
        row.addWidget(self.input_edit, stretch=1)
        self.paste_button = QtWidgets.QPushButton("粘贴")
        self.paste_button.setToolTip("把剪贴板文本粘贴进输入框（配合 Windows 侧输入法）")
        self.paste_button.clicked.connect(self._on_paste)
        row.addWidget(self.paste_button)
        self.run_button = QtWidgets.QPushButton("执行")
        self.run_button.clicked.connect(self._on_run)
        row.addWidget(self.run_button)
        side.addLayout(row)

        # Without a Linux IME (typical for WSLg) the input box cannot receive
        # composed Chinese text; show a hint pointing at paste instead.
        self.ime_hint = QtWidgets.QLabel(IME_HINT_TEXT)
        self.ime_hint.setWordWrap(True)
        self.ime_hint.setStyleSheet("font-size:11px; color:#b45309;")
        self.ime_hint.setVisible(not bool(os.environ.get("QT_IM_MODULE")))
        side.addWidget(self.ime_hint)

        buttons = QtWidgets.QHBoxLayout()
        self.reset_button = QtWidgets.QPushButton("重置环境")
        self.reset_button.clicked.connect(self._on_reset)
        buttons.addWidget(self.reset_button)
        self.pause_button = QtWidgets.QPushButton("暂停/继续")
        self.pause_button.clicked.connect(self._on_pause)
        buttons.addWidget(self.pause_button)
        side.addLayout(buttons)

        self.status_label = QtWidgets.QLabel("正在启动后台会话…")
        self.status_label.setStyleSheet("font-size:12px; color:#0f766e;")
        self.status_label.setWordWrap(True)
        side.addWidget(self.status_label)
        self.clock_label = QtWidgets.QLabel("")
        self.clock_label.setStyleSheet("font-size:11px; color:#64748b;")
        self.clock_label.setToolTip(
            "墙钟在每个界面刷新周期更新；仿真 t 只在后台 worker 返回时更新，"
            "长对齐/LLM 等待期间会暂时不动。"
        )
        side.addWidget(self.clock_label)

        self.plan_view = QtWidgets.QPlainTextEdit()
        self.plan_view.setReadOnly(True)
        self.plan_view.setMaximumHeight(110)
        self.plan_view.setPlaceholderText("规划结果会显示在这里")
        side.addWidget(self.plan_view)

        self.log_view = QtWidgets.QPlainTextEdit()
        self.log_view.setReadOnly(True)
        self.log_view.setPlaceholderText("执行日志")
        side.addWidget(self.log_view, stretch=1)

        self.input_edit.setFocus()

    def _refresh_gripper_choices(self, manipulator: str, *, preferred: Optional[str] = None) -> None:
        """Populate the gripper combo, preferring worker-provided compatibility."""
        if not hasattr(self, "gripper_combo"):
            return
        snap = self._snapshot
        if snap is not None and snap.gripper_map:
            choices = list(snap.grippers_for(manipulator))
        else:
            choices = list(GRIPPERS)
        if not choices:
            choices = list(GRIPPERS)
        current = str(self.gripper_combo.currentData() or self.gripper_combo.currentText() or "")
        desired = preferred or current or self._start_gripper
        if desired and desired not in choices:
            # Integrated arms report a single "builtin" pseudo-choice; dynamic
            # catalogs can also briefly lag behind an explicit user selection.
            choices.append(desired)
        labels = {"builtin": "内置夹爪"}
        self.gripper_combo.blockSignals(True)
        self.gripper_combo.clear()
        for choice in choices:
            self.gripper_combo.addItem(labels.get(choice, choice), choice)
        index = self.gripper_combo.findData(desired)
        if index < 0:
            index = 0
        self.gripper_combo.setCurrentIndex(index)
        self.gripper_combo.blockSignals(False)

    def _apply_thinking_options(self) -> None:
        """Apply UI thinking checkboxes to the env vars read at each LLM call."""
        flags = {
            "LLM_ROBOT_THINKING": bool(self.plan_thinking_check.isChecked()),
            "LLM_ROBOT_FEEDBACK_THINKING": bool(self.process_thinking_check.isChecked()),
            "LLM_ROBOT_ALIGN_THINKING": bool(self.align_thinking_check.isChecked()),
            "LLM_ROBOT_VERIFY_THINKING": bool(self.verify_thinking_check.isChecked()),
        }
        for name, enabled in flags.items():
            os.environ[name] = "1" if enabled else "0"

    def _on_thinking_changed(self, *_args: Any) -> None:
        self._apply_thinking_options()

    def _on_manipulator_changed(self, manipulator: str) -> None:
        self._refresh_gripper_choices(manipulator)

    # ---- catalog/snapshot presentation ----------------------------------
    def _sync_catalog(self, snap: SessionSnapshot) -> None:
        signature = (
            snap.available_envs,
            snap.available_manipulators,
            snap.available_grippers,
            tuple(sorted((snap.gripper_map or {}).items())),
        )
        if signature == self._catalog_signature:
            return
        self._catalog_signature = signature

        current_env = self.env_combo.currentText()
        self.env_combo.blockSignals(True)
        self.env_combo.clear()
        self.env_combo.addItems(list(snap.available_envs))
        if current_env and self.env_combo.findText(current_env) < 0:
            self.env_combo.addItem(current_env)
        self.env_combo.setCurrentText(current_env or (snap.env_name or ""))
        self.env_combo.blockSignals(False)

        current_manip = self.manipulator_combo.currentText()
        self.manipulator_combo.blockSignals(True)
        self.manipulator_combo.clear()
        self.manipulator_combo.addItems(list(snap.available_manipulators))
        if current_manip and self.manipulator_combo.findText(current_manip) < 0:
            self.manipulator_combo.addItem(current_manip)
        self.manipulator_combo.setCurrentText(current_manip or snap.manipulator or "franka")
        self.manipulator_combo.blockSignals(False)
        current_grip = str(self.gripper_combo.currentData() or "")
        self._refresh_gripper_choices(self.manipulator_combo.currentText(), preferred=current_grip or None)

    def _apply_runtime_selection(self, snap: SessionSnapshot) -> None:
        """Reflect the actually loaded env/robot in the selectors (without firing loads)."""
        if snap.env_name and self.env_combo.findText(snap.env_name) < 0:
            self.env_combo.addItem(snap.env_name)
        if snap.manipulator and self.manipulator_combo.findText(snap.manipulator) < 0:
            self.manipulator_combo.addItem(snap.manipulator)
        self.env_combo.blockSignals(True)
        self.manipulator_combo.blockSignals(True)
        self.env_combo.setCurrentText(snap.env_name)
        self.manipulator_combo.setCurrentText(snap.manipulator)
        self.env_combo.blockSignals(False)
        self.manipulator_combo.blockSignals(False)
        self._refresh_gripper_choices(snap.manipulator, preferred=snap.gripper)
        self._remember_robot(snap.env_name, snap.manipulator, snap.gripper)

    def _update_controls(self, snap: SessionSnapshot) -> None:
        state = snap.state
        editable = state in {"ready", "completed", "failed", "error"}
        loaded = state in {"ready", "completed", "failed", "paused"}
        self.env_combo.setEnabled(editable)
        self.manipulator_combo.setEnabled(editable)
        self.gripper_combo.setEnabled(editable)
        self.switch_button.setEnabled(editable)
        self.apply_robot_button.setEnabled(editable)
        self.run_button.setEnabled(state in {"ready", "completed", "failed"} and not self._run_pending)
        self.reset_button.setEnabled(state in {"ready", "completed", "failed", "paused"})
        self.pause_button.setEnabled(state in {"running", "paused"})
        self.pause_button.setText("继续" if state == "paused" else "暂停/继续")
        for check in (
            self.plan_thinking_check,
            self.process_thinking_check,
            self.align_thinking_check,
            self.verify_thinking_check,
        ):
            check.setEnabled(editable)
        # Keep busy state visible in the controls while a load/run is active.
        if state in {"loading", "planning", "running"}:
            self.run_button.setEnabled(False)

    def _refresh_from_snapshot(self, *, force: bool = False) -> None:
        snap = self._snapshot or self.session.snapshot()
        self._snapshot = snap
        if not force and snap.revision == self._last_revision:
            return
        self._last_revision = snap.revision
        self._sync_catalog(snap)

        if snap.state == "loading":
            self._applied_runtime_key = None
            self._run_pending = False
        elif snap.state in _RUNTIME_STATES:
            key = (snap.env_name, snap.manipulator, snap.gripper)
            if key != self._applied_runtime_key:
                self._apply_runtime_selection(snap)
                self._applied_runtime_key = key
            if snap.state != "ready" or self._run_pending and snap.state in {"completed", "failed"}:
                self._run_pending = False
            elif self._run_pending and snap.state == "ready":
                # Cache-hit/refresh completed without starting a turn.
                self._run_pending = False
        elif snap.state in {"planning", "running", "paused", "completed", "failed", "error", "closed"}:
            self._run_pending = False

        self.status_label.setText(snap.status or "")
        if snap.plan_text != self._last_plan_text:
            self._last_plan_text = snap.plan_text
            self.plan_view.setPlainText(snap.plan_text)
        if snap.log_text != self._last_log_text:
            self._last_log_text = snap.log_text
            self.log_view.setPlainText(snap.log_text)
            scrollbar = self.log_view.verticalScrollBar()
            scrollbar.setValue(scrollbar.maximum())
        if getattr(snap, "log_path", ""):
            self.log_view.setToolTip(f"完整日志文件：{snap.log_path}")

        if snap.tcp is not None:
            self.view_label.setText(
                f"环境画面 · {snap.env_name} · TCP=({snap.tcp[0]:.3f}, {snap.tcp[1]:.3f}, {snap.tcp[2]:.3f}) "
                f"· gripper={snap.gripper_value if snap.gripper_value is not None else 0.0:.2f} "
                f"· t={snap.sim_time:.2f}s(仿真) · 任务={snap.turn_wall_s:.0f}s / 会话={snap.wall_elapsed_s:.0f}s(墙钟)"
            )
        elif snap.env_name:
            self.view_label.setText(f"环境画面 · {snap.env_name}")

        if snap.image_revision != self._last_image_revision:
            self._last_image_revision = snap.image_revision
            for key, _caption in CAMERA_VIEWS:
                label = self.camera_labels[key]
                frame = (snap.images or {}).get(key)
                if frame is None:
                    if snap.state in {"loading", "error"}:
                        label.setText("等待环境画面…")
                    else:
                        label.setText("该环境无此相机")
                    continue
                label.setPixmap(frame_to_pixmap(frame, 320, 280))
        self._update_controls(snap)

    # ---- actions --------------------------------------------------------
    def _on_paste(self) -> None:
        clipboard = QtWidgets.QApplication.clipboard()
        text = clipboard.text() if clipboard is not None else ""
        text = str(text or "").strip()
        if not text:
            return
        self.input_edit.setText(text)
        self.input_edit.setFocus()

    def _on_run(self) -> None:
        snap = self._snapshot or self.session.snapshot()
        if snap.state not in {"ready", "completed", "failed"} or self._run_pending:
            return
        instruction = self.input_edit.text().strip()
        if not instruction:
            return
        self._run_pending = True
        self.run_button.setEnabled(False)
        self.session.run(instruction)

    def _on_reset(self) -> None:
        snap = self._snapshot or self.session.snapshot()
        if snap.state not in {"ready", "completed", "failed", "paused"}:
            return
        self._run_pending = False
        self.session.reset()

    def _on_pause(self) -> None:
        snap = self._snapshot or self.session.snapshot()
        if snap.state == "running":
            self.session.set_paused(True)
        elif snap.state == "paused":
            self.session.set_paused(False)

    def _on_switch_env(self) -> None:
        target_env = self.env_combo.currentText()
        remembered = self._remembered_robot(target_env)
        manipulator = (remembered or {}).get("manipulator") or self.manipulator_combo.currentText()
        gripper = (remembered or {}).get("gripper") or str(
            self.gripper_combo.currentData() or self.gripper_combo.currentText()
        )
        if self.manipulator_combo.findText(manipulator) < 0:
            self.manipulator_combo.addItem(manipulator)
        self.manipulator_combo.blockSignals(True)
        self.manipulator_combo.setCurrentText(manipulator)
        self.manipulator_combo.blockSignals(False)
        self._refresh_gripper_choices(manipulator, preferred=gripper)
        self._applied_runtime_key = None
        self._catalog_signature = None
        self.session.load(target_env, manipulator, gripper, mode=self.mode)

    def _on_apply_robot(self) -> None:
        env_name = self.env_combo.currentText()
        manipulator = self.manipulator_combo.currentText()
        gripper = str(self.gripper_combo.currentData() or self.gripper_combo.currentText())
        self._applied_runtime_key = None
        self._catalog_signature = None
        self.session.load(env_name, manipulator, gripper, mode=self.mode)

    # ---- UI loop --------------------------------------------------------
    def _on_tick(self) -> None:
        """Lightweight 30 Hz snapshot poll; all heavy work is on the worker."""
        # Live wall clock: proves the UI is alive even while a synchronous LLM
        # call blocks the worker (sim t stays frozen; wall time keeps moving).
        self.clock_label.setText(
            "墙钟 " + QtCore.QTime.currentTime().toString("HH:mm:ss")
            + " · 仿真 t 在 worker 返回后更新"
        )
        snap = self.session.snapshot()
        if snap.revision != self._last_revision:
            self._snapshot = snap
            self._refresh_from_snapshot()
            if self._run_pending and snap.state == "planning":
                self._run_pending = False

    def closeEvent(self, event) -> None:  # noqa: N802 - Qt API
        self._timer.stop()
        self.session.close(timeout=3.0)
        super().closeEvent(event)

    # ---- introspection hooks (tests/tools) ------------------------------
    def snapshot(self) -> SessionSnapshot:
        return self.session.snapshot()
