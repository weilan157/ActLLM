"""PySide6 desktop UI for DeepSeek planning + action chunks on DexSuite environments."""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from typing import Any, Optional

import numpy as np

os.environ.setdefault("DEXSUITE_STATUS", "0")
os.environ.setdefault("DEXSUITE_SPINNER", "0")

from PySide6 import QtCore, QtGui, QtWidgets  # noqa: E402

from ..config import Settings  # noqa: E402
from .controller import DemoController  # noqa: E402
from .dexsuite_env import (
    MANIPULATORS,
    SINGLE_ARM_ENVS,
    grippers_for,
    list_environments,
    list_grippers,
    list_manipulators,
)  # noqa: E402

CJK_FONT_CANDIDATES = [
    "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
    "/usr/share/fonts/truetype/noto/NotoSansCJK-Regular.ttc",
    "/usr/share/fonts/truetype/wqy/wqy-microhei.ttc",
    "/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc",
    "/mnt/c/Windows/Fonts/msyh.ttc",
    "/mnt/c/Windows/Fonts/simhei.ttf",
    "/mnt/c/Windows/Fonts/simsun.ttc",
    "/mnt/c/Windows/Fonts/Deng.ttf",
]

CJK_FAMILY_CANDIDATES = [
    "Noto Sans CJK SC",
    "WenQuanYi Micro Hei",
    "Microsoft YaHei",
    "SimHei",
    "SimSun",
    "DengXian",
]

CAMERA_VIEWS = (
    ("front", "前视 front"),
    ("overhead", "俯视 overhead"),
    ("wrist", "腕部 wrist"),
)

# Robot choices are remembered per environment so reopening the demo or
# switching back does not require re-selecting the arm/gripper every time.
ROBOT_CACHE_ENV = "LLM_ROBOT_DEMO_CACHE"


def robot_cache_path() -> Path:
    override = os.environ.get(ROBOT_CACHE_ENV)
    if override:
        return Path(override)
    return Path.home() / ".cache" / "llm_robot" / "demo_robot_cache.json"


def load_robot_cache() -> dict[str, Any]:
    """Read the remembered {env: {manipulator, gripper}} choices."""
    path = robot_cache_path()
    empty = {"last_env": "", "envs": {}}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return empty
    if not isinstance(data, dict):
        return empty
    envs = data.get("envs")
    if not isinstance(envs, dict):
        envs = {}
    return {"last_env": str(data.get("last_env", "")), "envs": envs}


def save_robot_cache(cache: dict[str, Any]) -> None:
    path = robot_cache_path()
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(cache, indent=2, ensure_ascii=False), encoding="utf-8")
    except Exception:
        pass


def ime_module_available() -> str:
    """Return the Qt input-method module a Linux IME can provide, else "".

    WSLg does not forward the Windows IME, so Chinese input inside a WSL GUI
    window needs a Linux-side IME (fcitx / fcitx5 / ibus) plus the matching Qt
    platform input context. Without one the UI falls back to clipboard paste.
    """
    import shutil

    for binary, module in (
        ("fcitx5", "fcitx"),
        ("fcitx5-remote", "fcitx"),
        ("fcitx", "fcitx"),
        ("ibus-daemon", "ibus"),
        ("ibus", "ibus"),
    ):
        if shutil.which(binary):
            return module
    return ""


def configure_ime_environment() -> str:
    """Enable Qt's IME bridge when a Linux input method is installed.

    Must run before the QApplication is created. Returns the module name in
    use (or "" when no IME is available, i.e. text has to be pasted).
    """
    existing = os.environ.get("QT_IM_MODULE", "").strip()
    if existing:
        return existing
    module = ime_module_available()
    if module:
        os.environ["QT_IM_MODULE"] = module
        os.environ.setdefault("GTK_IM_MODULE", module)
        os.environ.setdefault("XMODIFIERS", f"@im={module}")
    return module


IME_HINT_TEXT = (
    "未检测到中文输入法（在 WSLg 中，Windows 输入法无法直接输入到 Linux 窗口）："
    "可在 Windows 里打字后 Ctrl+V 或点「粘贴」，或执行 "
    "sudo apt install fcitx5 fcitx5-chinese-addons fcitx5-frontend-qt6 后重启程序。"
)


def _configure_font(app: QtWidgets.QApplication) -> None:
    """Register a CJK-capable font (WSL has no CJK fonts by default) and set it as the UI default."""
    from pathlib import Path

    families: list[str] = []
    for path in CJK_FONT_CANDIDATES:
        if not Path(path).exists():
            continue
        font_id = QtGui.QFontDatabase.addApplicationFont(path)
        if font_id >= 0:
            for family in QtGui.QFontDatabase.applicationFontFamilies(font_id):
                families.append(family)
    available = set(QtGui.QFontDatabase.families())
    chosen = next((family for family in families if family in available), None)
    if chosen is None:
        chosen = next((family for family in CJK_FAMILY_CANDIDATES if family in available), None)
    if chosen is not None:
        font = QtGui.QFont(chosen)
        font.setPointSize(10)
        app.setFont(font)


def _frame_to_pixmap(frame: np.ndarray, max_width: int, max_height: int) -> QtGui.QPixmap:
    frame = np.ascontiguousarray(frame)
    height, width, _ = frame.shape
    image = QtGui.QImage(frame.data, width, height, 3 * width, QtGui.QImage.Format_RGB888)
    pixmap = QtGui.QPixmap.fromImage(image.copy())
    return pixmap.scaled(max_width, max_height, QtCore.Qt.KeepAspectRatio, QtCore.Qt.SmoothTransformation)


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
            _configure_font(app)
        self.setWindowTitle("llm_robot — DeepSeek 规划 + 动作块 · DexSuite 环境演示")
        self.resize(1360, 820)
        self.settings = Settings.load()
        self.mode = mode
        self.model = model
        self._robot_cache = load_robot_cache()
        # Launching without explicit args restores the last used environment and
        # the arm/gripper remembered for it (no need to re-select every time).
        self._start_env = env_name or self._robot_cache.get("last_env") or "reach"
        remembered = self._remembered_robot(self._start_env)
        self.manipulator = manipulator or (remembered or {}).get("manipulator") or "franka"
        self.gripper = gripper or (remembered or {}).get("gripper") or "robotiq"
        self._obs_stamp = 0
        self._render_interval = 6  # render cameras every ~200 ms at 33 ms ticks
        self._step_accum = 0.0
        self._shown_event_count = 0
        self.controller: Optional[DemoController] = None
        self._expert: Optional[Any] = None
        self._loaded_key: Optional[tuple[str, str, str]] = None
        self._build_ui()
        # Whatever the combos resolved to is the effective selection.
        self.manipulator = self.manipulator_combo.currentText()
        self.gripper = str(self.gripper_combo.currentData() or self.gripper_combo.currentText())
        self._load_environment(self._start_env)
        self._timer = QtCore.QTimer(self)
        self._timer.setInterval(33)
        self._timer.timeout.connect(self._on_tick)
        self._timer.start()

    # ---- remembered robot selection --------------------------------------
    def _remembered_robot(self, env_name: str) -> Optional[dict[str, str]]:
        entry = (self._robot_cache.get("envs") or {}).get(str(env_name))
        if isinstance(entry, dict) and entry.get("manipulator"):
            return {
                "manipulator": str(entry.get("manipulator")),
                "gripper": str(entry.get("gripper", "robotiq")),
            }
        return None

    def _remember_robot(self, env_name: str) -> None:
        envs = self._robot_cache.setdefault("envs", {})
        envs[str(env_name)] = {"manipulator": self.manipulator, "gripper": self.gripper}
        self._robot_cache["last_env"] = str(env_name)
        save_robot_cache(self._robot_cache)

    def _sync_robot_combos(self) -> None:
        """Show the active manipulator/gripper in the combos without reloading."""
        index = self.manipulator_combo.findText(self.manipulator)
        if index >= 0:
            self.manipulator_combo.blockSignals(True)
            self.manipulator_combo.setCurrentIndex(index)
            self.manipulator_combo.blockSignals(False)
        self._refresh_gripper_choices(self.manipulator_combo.currentText())
        choices = [self.gripper_combo.itemData(i) for i in range(self.gripper_combo.count())]
        if self.gripper in choices:
            self.gripper_combo.setCurrentIndex(choices.index(self.gripper))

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
        available = list_environments() or list(SINGLE_ARM_ENVS)
        self.env_combo.addItems(available)
        if self._start_env in available:
            self.env_combo.setCurrentText(self._start_env)
        env_row.addWidget(self.env_combo, stretch=1)
        self.switch_button = QtWidgets.QPushButton("切换环境")
        self.switch_button.clicked.connect(self._on_switch_env)
        env_row.addWidget(self.switch_button)
        side.addLayout(env_row)

        robot_row = QtWidgets.QHBoxLayout()
        robot_row.addWidget(QtWidgets.QLabel("机械臂："))
        self.manipulator_combo = QtWidgets.QComboBox()
        manipulators = list_manipulators() or list(MANIPULATORS)
        self.manipulator_combo.addItems(manipulators)
        if self.manipulator in manipulators:
            self.manipulator_combo.setCurrentText(self.manipulator)
        robot_row.addWidget(self.manipulator_combo, stretch=1)
        robot_row.addWidget(QtWidgets.QLabel("夹爪："))
        self.gripper_combo = QtWidgets.QComboBox()
        robot_row.addWidget(self.gripper_combo, stretch=1)
        self.apply_robot_button = QtWidgets.QPushButton("应用机型")
        self.apply_robot_button.clicked.connect(self._on_apply_robot)
        robot_row.addWidget(self.apply_robot_button)
        side.addLayout(robot_row)
        self.manipulator_combo.currentTextChanged.connect(self._refresh_gripper_choices)
        self._refresh_gripper_choices(self.manipulator_combo.currentText())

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

        self.status_label = QtWidgets.QLabel("就绪")
        self.status_label.setStyleSheet("font-size:12px; color:#0f766e;")
        side.addWidget(self.status_label)

        self.plan_view = QtWidgets.QPlainTextEdit()
        self.plan_view.setReadOnly(True)
        self.plan_view.setMaximumHeight(110)
        self.plan_view.setPlaceholderText("规划结果会显示在这里")
        side.addWidget(self.plan_view)

        self.log_view = QtWidgets.QPlainTextEdit()
        self.log_view.setReadOnly(True)
        self.log_view.setPlaceholderText("执行日志")
        side.addWidget(self.log_view, stretch=1)

        self._paused = False
        self.input_edit.setFocus()

    # ---- environment lifecycle -----------------------------------------
    def _refresh_gripper_choices(self, manipulator: str) -> None:
        if not hasattr(self, "gripper_combo"):
            return
        current = self.gripper
        choices = grippers_for(manipulator) or list_grippers() or ["robotiq"]
        labels = {"builtin": "内置夹爪"}
        self.gripper_combo.blockSignals(True)
        self.gripper_combo.clear()
        for choice in choices:
            self.gripper_combo.addItem(labels.get(choice, choice), choice)
        index = choices.index(current) if current in choices else 0
        self.gripper_combo.setCurrentIndex(index)
        self.gripper_combo.blockSignals(False)

    def _on_apply_robot(self) -> None:
        self.manipulator = self.manipulator_combo.currentText()
        self.gripper = str(self.gripper_combo.currentData() or self.gripper_combo.currentText())
        self._load_environment(self.env_combo.currentText())

    def _load_environment(self, env_name: str) -> None:
        key = (str(env_name), str(self.manipulator), str(self.gripper))
        # Same env + robot already loaded: do not rebuild the Genesis scene.
        if self.controller is not None and self._loaded_key == key:
            self.status_label.setText(
                f"DexSuite 环境 {self.controller.env_name} 已加载"
                f"（{self.controller.sim.manipulator}+"
                f"{'内置夹爪' if self.controller.gripper == 'builtin' else self.controller.gripper}"
                f" · {self.controller.sim.arm_dof} 自由度）"
            )
            self._refresh_observation(capture=True)
            return
        if self.controller is not None:
            self.controller.close()
            self.controller = None
        self._loaded_key = None
        llm_settings = self.settings.llm if self.mode in ("auto", "deepseek") else None
        use_deepseek = self.mode in ("auto", "deepseek") and llm_settings is not None and llm_settings.configured
        self.status_label.setText(f"加载 DexSuite 环境 {env_name}（{self.manipulator}+{self.gripper}）…")
        QtWidgets.QApplication.processEvents()
        try:
            controller = DemoController(
                env_name=env_name,
                llm_settings=llm_settings,
                use_deepseek=use_deepseek,
                manipulator=self.manipulator,
                gripper=self.gripper,
                expert=self._expert,
                model_path=self.model or None,
            )
        except Exception as exc:  # keep the UI alive when a robot combo is invalid
            self.status_label.setText(f"加载失败: {exc}")
            return
        self.controller = controller
        self._expert = controller.expert
        self._loaded_key = key
        self._remember_robot(env_name)
        self._sync_robot_combos()
        self._obs_stamp = 0
        self._shown_event_count = 0
        self.log_view.clear()
        self.plan_view.clear()
        self.status_label.setText(
            f"DexSuite 环境 {self.controller.env_name} 就绪"
            f"（{self.controller.sim.manipulator}+"
            f"{'内置夹爪' if self.controller.gripper == 'builtin' else self.controller.gripper}"
            f" · {self.controller.sim.arm_dof} 自由度）"
        )
        self._refresh_observation(capture=True)

    def _on_switch_env(self) -> None:
        target_env = self.env_combo.currentText()
        remembered = self._remembered_robot(target_env)
        if remembered is not None:
            # Restore the arm/gripper last used with this environment.
            self.manipulator = remembered["manipulator"]
            self.gripper = remembered["gripper"]
            self._sync_robot_combos()
        self._load_environment(target_env)

    def _on_reset(self) -> None:
        if self.controller is None:
            return
        self.controller.reset()
        self._shown_event_count = 0
        self.log_view.clear()
        self.plan_view.clear()
        self.status_label.setText(f"已重置 DexSuite 环境 {self.controller.env_name}")
        self._refresh_observation(capture=True)

    def _on_pause(self) -> None:
        self._paused = not self._paused
        self.status_label.setText("已暂停" if self._paused else "继续执行")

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
        if self.controller is None:
            return
        instruction = self.input_edit.text().strip()
        if not instruction:
            return
        turn = int(self.controller.turn_count) + 1
        run = self.controller.start(instruction)
        # Keep earlier turns in the log so the conversation is visible.
        self._shown_event_count = 0
        self.log_view.appendPlainText(f"───── 第 {turn} 轮 · 指令：{instruction} ─────")
        plan_lines = [
            f"[第 {turn} 轮 · {run.plan.source}] {run.plan.text}",
            *(
                f"  {index + 1}. {step.type} {step.params}"
                for index, step in enumerate(run.plan.steps)
            ),
        ]
        if run.plan.source == "deepseek":
            plan_model = run.plan.model or self.settings.llm.model
            plan_mode = "思考" if run.plan.thinking else "不思考"
            plan_lines.append(
                f"模型: DeepSeek {plan_model}（{plan_mode}）· 耗时 {run.plan.latency_ms:.0f} ms"
            )
            if getattr(self.settings.llm, "tiered", False):
                supervisor = self.settings.llm.supervisor
                sup_mode = "思考" if supervisor.thinking else "不思考"
                plan_lines.append(
                    f"监督: DeepSeek {supervisor.model}（{sup_mode}）—— 执行中逐步判定，结束时再复核目标"
                )
        if run.plan.error:
            plan_lines.append(f"提示: {run.plan.error}")
        self.plan_view.setPlainText("\n".join(plan_lines))
        model_tag = "DeepSeek" if run.plan.source == "deepseek" else f"规则({run.plan.source})"
        self.status_label.setText(f"执行中（DexSuite {self.controller.env_name} · 规划 {model_tag}）…")
        self._refresh_log(run)

    # ---- UI loop --------------------------------------------------------
    def _on_tick(self) -> None:
        if self._paused or self.controller is None:
            return
        if self.controller.is_running():
            try:
                self.controller.tick(control_steps=1)
            except Exception as exc:  # pragma: no cover - surface simulation errors
                self.status_label.setText(f"步进失败: {type(exc).__name__}: {exc}")
                return
            if self.controller.run is not None:
                self._refresh_log(self.controller.run)
            if self.controller.run is not None and self.controller.run.completed:
                metrics = self.controller.runner.metrics()
                self.status_label.setText(
                    f"完成 ✓  steps={metrics['steps_succeeded']}/{metrics['steps']} "
                    f"chunks={metrics['chunks']} t={metrics['simulation_time_s']:.2f}s"
                )
        self._refresh_observation(capture=False)

    def _refresh_observation(self, capture: bool = False) -> None:
        if self.controller is None:
            return
        # TCP/gripper readout is cheap; update it every tick so motion is visible
        # even between throttled camera renders.
        obs = self.controller.sim.observe(capture_images=False)
        self.view_label.setText(
            f"环境画面 · {obs.env_name} · TCP=({obs.tcp[0]:.3f}, {obs.tcp[1]:.3f}, {obs.tcp[2]:.3f}) "
            f"· gripper={obs.gripper:.2f} · t={obs.time:.2f}s"
        )
        # Camera rendering costs ~0.12 s for three views, so render every few
        # ticks (or immediately when `capture` is True).
        render_now = capture or (self._obs_stamp % self._render_interval == 0)
        self._obs_stamp += 1
        if not render_now:
            return
        obs = self.controller.sim.observe(capture_images=True)
        images = obs.images
        for key, _caption in CAMERA_VIEWS:
            label = self.camera_labels[key]
            frame = images.get(key)
            if frame is None:
                label.setText("该环境无此相机")
                continue
            label.setPixmap(_frame_to_pixmap(frame, 320, 280))

    def _refresh_log(self, run: Any) -> None:
        events = list(run.events)
        for event in events[self._shown_event_count:]:
            self.log_view.appendPlainText(
                f"t={event['t']:5.2f}s  [{event['kind']}] {event['message']}"
            )
        self._shown_event_count = max(self._shown_event_count, len(events))
        scrollbar = self.log_view.verticalScrollBar()
        scrollbar.setValue(scrollbar.maximum())

    def closeEvent(self, event) -> None:  # noqa: N802 - Qt API
        self._timer.stop()
        if self.controller is not None:
            self.controller.close()
        super().closeEvent(event)


def run_demo(
    env_name: Optional[str] = None,
    mode: str = "auto",
    model: Optional[str] = None,
    manipulator: Optional[str] = None,
    gripper: Optional[str] = None,
) -> int:
    # Enable the Qt input-method bridge before the application object exists
    # (no-op when no Linux IME is installed; the UI then suggests pasting).
    configure_ime_environment()
    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication(sys.argv)
    _configure_font(app)
    window = DemoWindow(
        env_name=env_name,
        mode=mode,
        model=model,
        manipulator=manipulator,
        gripper=gripper,
    )
    window.show()
    return int(app.exec())