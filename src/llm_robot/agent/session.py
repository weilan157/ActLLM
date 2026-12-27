"""Threaded agent session: run the DexSuite demo without blocking a UI thread.

The Qt layer only talks to :class:`AgentSession` through immutable snapshots and
queued commands.  All heavy work (DexSuite/Genesis import, scene construction,
action-expert loading, DeepSeek HTTP calls, simulation stepping, camera
captures) happens on this single background worker, which also owns the
environment.  Keeping the whole simulation on one thread is deliberate: the
upstream renderer/OpenGL state is not assumed to be thread-safe.

No Qt imports live here.  The class is usable from headless tests, a future
web UI or a plain CLI loop.
"""

from __future__ import annotations

import gc
import os
import queue
import threading
import time
import traceback
from collections import OrderedDict
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, Callable, Optional

from ..config import Settings
from ..simulation.dexsuite.catalog import GRIPPERS, MANIPULATORS, SINGLE_ARM_ENVS
from .retry_runner import (
    DEFAULT_MAX_STAGNANT_ATTEMPTS,
    _is_fatal_api_error,
    _plan_signature,
)

DEFAULT_TICK_INTERVAL_S = 0.033
DEFAULT_CAMERA_INTERVAL_S = 0.4
DEFAULT_LOAD_STATUS = "正在准备 DexSuite…"
# Full logs are retained (no rolling truncation); they are also mirrored to a
# per-session file.  Kept as a module name for backwards compatibility.
MAX_LOG_LINES = 0


def _wall_stamp(wall: Optional[float] = None) -> str:
    """Human-readable local wall-clock timestamp with milliseconds."""
    value = time.time() if wall is None else float(wall)
    return time.strftime("%m-%d %H:%M:%S", time.localtime(value)) + (
        f".{int((value % 1.0) * 1000):03d}"
    )


@dataclass(frozen=True)
class SessionSnapshot:
    """A consistent, read-only view for UI threads.

    Image arrays are replaced wholesale, never mutated in place, so readers can
    hold references without copying.  ``revision`` increments on every publish.
    """

    revision: int = 0
    state: str = "starting"  # starting|loading|ready|planning|running|paused|completed|failed|error|closed
    status: str = DEFAULT_LOAD_STATUS
    env_name: str = ""
    manipulator: str = ""
    gripper: str = ""
    arm_dof: int = 0
    plan_text: str = ""
    log_text: str = ""
    log_path: str = ""
    plan_source: str = ""
    plan_model: str = ""
    plan_thinking: bool = False
    tcp: tuple[float, float, float] | None = None
    gripper_value: float | None = None
    sim_time: float = 0.0
    wall_elapsed_s: float = 0.0
    turn_wall_s: float = 0.0
    task_success: bool = False
    metrics: dict[str, Any] = field(default_factory=dict)
    images: dict[str, Any] = field(default_factory=dict)
    image_revision: int = 0
    available_envs: tuple[str, ...] = SINGLE_ARM_ENVS
    available_manipulators: tuple[str, ...] = MANIPULATORS
    available_grippers: tuple[str, ...] = GRIPPERS
    gripper_map: dict[str, tuple[str, ...]] = field(default_factory=dict)
    paused: bool = False
    busy: bool = False
    error: str = ""
    pending_instruction: str = ""
    retry_attempts: int = 0
    retry_max: int = 0

    def grippers_for(self, manipulator: str) -> tuple[str, ...]:
        """Grippers compatible with ``manipulator`` (static fallback if unknown)."""
        return self.gripper_map.get(str(manipulator), self.available_grippers)


@dataclass(frozen=True)
class _LoadCommand:
    env_name: str
    manipulator: str
    gripper: str
    mode: str
    model_path: Optional[str]


@dataclass(frozen=True)
class _RunCommand:
    instruction: str


@dataclass(frozen=True)
class _ResetCommand:
    pass


@dataclass(frozen=True)
class _PauseCommand:
    paused: bool


@dataclass(frozen=True)
class _CloseCommand:
    pass


def _format_plan_text(
    controller: Any,
    run: Any,
    llm_settings: Any = None,
) -> tuple[str, str, str, bool]:
    """Build the plan view text and return (text, source, model, thinking)."""
    plan = getattr(run, "plan", None)
    if plan is None:
        return "", "", "", False
    source = str(getattr(plan, "source", "") or "")
    model = str(getattr(plan, "model", "") or "")
    thinking = bool(getattr(plan, "thinking", False))
    turn = int(getattr(controller, "turn_count", 0) or 0)
    lines = [f"[第 {turn} 轮 · {source}] {plan.text}"]
    for index, step in enumerate(plan.steps, start=1):
        lines.append(f"  {index}. {step.type} {step.params}")
    if source == "deepseek":
        plan_model = model or (
            str(getattr(llm_settings, "model", "") or "") if llm_settings is not None else ""
        )
        mode = "思考" if thinking else "不思考"
        lines.append(f"模型: DeepSeek {plan_model}（{mode}）· 耗时 {float(plan.latency_ms):.0f} ms")
        if llm_settings is not None and bool(getattr(llm_settings, "tiered", False)):
            supervisor = llm_settings.supervisor
            sup_mode = "思考" if supervisor.thinking else "不思考"
            lines.append(
                f"监督: DeepSeek {supervisor.model}（{sup_mode}）—— 执行中逐步判定，结束时再复核目标"
            )
    if getattr(plan, "error", ""):
        lines.append(f"提示: {plan.error}")
    return "\n".join(lines), source, model, thinking


class AgentSession:
    """Own a :class:`DemoController` on a dedicated worker thread.

    Public methods are safe to call from the UI thread.  Configuration is
    submitted as commands; results are read from :meth:`snapshot` (or a future
    listener callback in the UI).  ``auto_start=False`` is useful for tests
    that want to enqueue work before launching the thread.
    """

    def __init__(
        self,
        env_name: str = "reach",
        manipulator: str = "franka",
        gripper: str = "robotiq",
        *,
        mode: str = "auto",
        model_path: Optional[str] = None,
        camera_size: int = 160,
        seed: int = 0,
        tick_interval_s: float = DEFAULT_TICK_INTERVAL_S,
        camera_interval_s: float = DEFAULT_CAMERA_INTERVAL_S,
        max_cached_controllers: Optional[int] = None,
        auto_start: bool = True,
        backend_factory: Optional[Callable[[], Any]] = None,
    ) -> None:
        self._requested = _LoadCommand(
            env_name=str(env_name),
            manipulator=str(manipulator),
            gripper=str(gripper),
            mode=str(mode),
            model_path=str(model_path) if model_path else None,
        )
        self._camera_size = int(camera_size)
        self._seed = int(seed)
        self._tick_interval_s = float(tick_interval_s)
        self._camera_interval_s = float(camera_interval_s)
        if max_cached_controllers is None:
            try:
                max_cached_controllers = int(
                    os.environ.get("LLM_ROBOT_CONTROLLER_CACHE_SIZE", "2")
                )
            except ValueError:
                max_cached_controllers = 2
        self._max_cached_controllers = max(0, int(max_cached_controllers))
        # Optional backend factory (e.g. a ROS 2 / hardware adapter).  When set,
        # the worker builds a DemoController around it instead of DexSuiteSim.
        self._backend_factory = backend_factory
        # key -> constructed DemoController for instant switch-back.  Each scene
        # costs a few hundred MB; two cached scenes plus the active one is a
        # deliberate, configurable trade-off (set the env var to 0 to disable).
        self._controller_cache: "OrderedDict[tuple[Any, ...], Any]" = OrderedDict()
        self._active_key: Optional[tuple[Any, ...]] = None

        self._commands: "queue.Queue[Any]" = queue.Queue()
        self._stop = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._lock = threading.Lock()
        self._snapshot = SessionSnapshot(
            state="starting",
            status=DEFAULT_LOAD_STATUS,
            env_name=self._requested.env_name,
            manipulator=self._requested.manipulator,
            gripper=self._requested.gripper,
        )
        self._revision = 0
        self._image_revision = 0
        self._session_started_mono = time.monotonic()
        self._turn_started_mono: Optional[float] = None
        self._log_path = self._resolve_log_path()
        self._log_file: Any = None

        # Worker-thread-owned state (never read directly from UI code).
        self._controller: Any = None
        self._run: Any = None
        self._llm_settings: Any = None
        self._log_lines: list[str] = []
        self._seen_events = 0
        if self._log_path:
            self._append_plain(f"───── 完整日志文件：{self._log_path} ─────")
        self._plan_text = ""
        self._plan_source = ""
        self._plan_model = ""
        self._plan_thinking = False
        self._plan_metrics: dict[str, Any] = {}
        self._turn_header = ""
        self._images: dict[str, Any] = {}
        self._last_obs: Any = None
        self._last_capture = 0.0
        self._next_tick = 0.0
        self._paused = False
        self._started = False
        # Task-level retry state (UI/worker thread only).  A failed real-mode
        # round is reflected on, reset with learned memory preserved, and
        # retried up to LLM_ROBOT_MAX_RETRIES (default 50) times.
        self._retry_instruction = ""
        self._retry_attempts = 0
        self._retry_max = 0
        self._stagnant_plan_sig: tuple[str, ...] = ()
        self._stagnant_count = 0

        if auto_start:
            self.start()

    # ---- public UI-facing API -------------------------------------------
    def start(self) -> None:
        """Start the worker (enqueueing the initial environment load)."""
        if self._started:
            return
        self._started = True
        self._commands.put(self._requested)
        self._thread = threading.Thread(
            target=self._worker_main,
            name="actllm-agent-session",
            daemon=True,
        )
        self._thread.start()

    def snapshot(self) -> SessionSnapshot:
        """Return the latest immutable snapshot (cheap; safe cross-thread)."""
        return self._snapshot

    def load(
        self,
        env_name: str,
        manipulator: str,
        gripper: str,
        *,
        mode: Optional[str] = None,
        model_path: Optional[str] = None,
    ) -> None:
        """Request a new environment/robot.  The old environment is replaced."""
        current = self._requested
        self._requested = _LoadCommand(
            env_name=str(env_name),
            manipulator=str(manipulator),
            gripper=str(gripper),
            mode=str(mode if mode is not None else current.mode),
            model_path=str(model_path) if model_path else current.model_path,
        )
        self._commands.put(self._requested)

    def run(self, instruction: str) -> int:
        """Queue an instruction; returns the snapshot revision before submitting."""
        text = str(instruction).strip()
        if not text:
            return self.snapshot().revision
        revision = self.snapshot().revision
        self._commands.put(_RunCommand(text))
        return revision

    def reset(self) -> None:
        self._commands.put(_ResetCommand())

    def set_paused(self, paused: bool) -> None:
        self._commands.put(_PauseCommand(bool(paused)))

    def close(self, timeout: float = 2.0) -> None:
        """Stop the worker and release the environment (best effort within timeout)."""
        if not self._started:
            return
        self._stop.set()
        self._commands.put(_CloseCommand())
        thread = self._thread
        if thread is not None and thread.is_alive() and thread is not threading.current_thread():
            thread.join(timeout=timeout)

    def wait_for(
        self,
        predicate: Callable[[SessionSnapshot], bool],
        *,
        timeout: float = 60.0,
    ) -> SessionSnapshot:
        """Block until ``predicate(snapshot)`` is true; for tests/CLI scripting."""
        deadline = time.monotonic() + float(timeout)
        while time.monotonic() < deadline:
            snap = self.snapshot()
            if predicate(snap):
                return snap
            thread = self._thread
            if thread is not None and not thread.is_alive() and not predicate(snap):
                # Worker stopped (e.g. closed) before satisfying the condition.
                break
            time.sleep(0.01)
        snap = self.snapshot()
        raise TimeoutError(
            f"timed out waiting for session state; latest state={snap.state!r} "
            f"status={snap.status!r} error={snap.error!r}"
        )

    def wait_ready(
        self,
        timeout: float = 60.0,
        *,
        after_revision: Optional[int] = None,
    ) -> SessionSnapshot:
        """Wait until an environment is ready; raises on error.

        Pass ``after_revision=<snapshot.revision before load()>`` when waiting
        for a *new* load; otherwise a currently-ready snapshot would satisfy
        the predicate before the worker handles the queued request.
        """
        snap = self.wait_for(
            lambda s: (
                s.state in {"ready", "error", "closed"}
                and (after_revision is None or s.revision > after_revision)
            ),
            timeout=timeout,
        )
        if snap.state == "error":
            raise RuntimeError(snap.error or snap.status)
        if snap.state == "closed":
            raise RuntimeError("session closed before environment became ready")
        return snap

    def wait_turn(
        self,
        timeout: float = 180.0,
        *,
        after_revision: Optional[int] = None,
    ) -> SessionSnapshot:
        """Wait for an instruction turn to reach a terminal state.

        Pass the integer returned by :meth:`run` as ``after_revision`` for a
        race-free wait, especially with very fast fake/simulation turns.
        """
        start_revision = self.snapshot().revision if after_revision is None else int(after_revision)
        return self.wait_for(
            lambda s: (
                s.revision > start_revision
                and s.state in {"completed", "failed", "error", "closed"}
            ),
            timeout=timeout,
        )

    def wait_idle(
        self,
        timeout: float = 180.0,
        *,
        after_revision: Optional[int] = None,
    ) -> SessionSnapshot:
        """Alias for :meth:`wait_turn` (waits for a terminal turn state)."""
        return self.wait_turn(timeout, after_revision=after_revision)

    # ---- worker internals ------------------------------------------------
    def _thread_alive(self) -> bool:
        return self._thread is not None and self._thread.is_alive()

    def _publish(self, **changes: Any) -> SessionSnapshot:
        """Publish a new snapshot; must be called from the worker thread."""
        with self._lock:
            self._revision += 1
            new = replace(self._snapshot, revision=self._revision, **changes)
            self._snapshot = new
            return new

    def _publish_current(self, *, state: str, status: str, **extra: Any) -> SessionSnapshot:
        snap = self._snapshot
        controller = self._controller
        values: dict[str, Any] = {
            "state": state,
            "status": status,
            "env_name": getattr(controller, "env_name", snap.env_name),
            "manipulator": getattr(controller, "manipulator", snap.manipulator),
            "gripper": getattr(getattr(controller, "sim", None), "gripper", snap.gripper),
            "arm_dof": int(getattr(getattr(controller, "sim", None), "arm_dof", snap.arm_dof) or 0),
            "images": self._images,
            "image_revision": self._image_revision,
            "paused": self._paused,
            "busy": state in {"loading", "planning", "running", "paused"},
            "plan_text": self._plan_text,
            # Complete, untruncated log (wall-clock timestamps included).
            "log_text": "\n".join(self._log_lines),
            "log_path": str(self._log_path) if self._log_path is not None else "",
            "plan_source": self._plan_source,
            "plan_model": self._plan_model,
            "plan_thinking": self._plan_thinking,
            "metrics": dict(self._plan_metrics),
            "retry_attempts": int(self._retry_attempts),
            "retry_max": int(self._retry_max),
            "wall_elapsed_s": round(
                max(0.0, time.monotonic() - self._session_started_mono), 1
            ),
            "turn_wall_s": (
                round(max(0.0, time.monotonic() - self._turn_started_mono), 1)
                if self._turn_started_mono is not None
                else 0.0
            ),
        }
        if state not in {"error", "failed"}:
            values["error"] = ""
        obs = self._last_obs
        if obs is not None:
            try:
                tcp = tuple(float(v) for v in obs.tcp[:3])
                values["tcp"] = tcp if len(tcp) == 3 else None
                values["gripper_value"] = float(obs.gripper)
                values["sim_time"] = float(obs.time)
                values["task_success"] = bool(getattr(controller.sim, "task_success", False))
            except Exception:
                pass
        values.update(extra)
        return self._publish(**values)

    def _safe_metrics(self) -> dict[str, Any]:
        controller = self._controller
        if controller is None:
            return {}
        try:
            return dict(controller.runner.metrics())
        except Exception:
            return {}

    def _update_obs_lightweight(self) -> None:
        """Read TCP/gripper quickly without triggering camera work."""
        controller = self._controller
        if controller is None:
            return
        try:
            self._last_obs = controller.sim.observe(capture_images=False)
        except Exception:
            pass

    def _capture_images(self, *, read_obs: bool = True) -> None:
        controller = self._controller
        if controller is None:
            return
        try:
            obs = controller.sim.observe(capture_images=True)
            self._images = {
                str(name): frame
                for name, frame in dict(getattr(obs, "images", {}) or {}).items()
                if frame is not None
            }
            self._image_revision += 1
            if read_obs:
                self._last_obs = obs
            self._last_capture = time.monotonic()
        except Exception:
            # Rendering must never take the whole agent session down; keep the
            # last good frames and surface the traceback in the run log.
            self._append_log("warn", "相机渲染失败: " + traceback.format_exc(limit=2).strip().splitlines()[-1])

    def _resolve_log_path(self) -> Optional[Path]:
        """Where to mirror the complete session log (never truncated)."""
        raw = os.environ.get("LLM_ROBOT_SESSION_LOG")
        if raw is not None:
            value = raw.strip()
            if value.lower() in {"", "0", "off", "none", "false", "disabled"}:
                return None
            candidate = Path(value).expanduser()
        else:
            candidate = Path("artifacts/logs") / (
                f"ui_session_{time.strftime('%Y%m%d-%H%M%S')}.log"
            )
        try:
            if candidate.exists() and candidate.is_dir():
                candidate = candidate / (
                    f"ui_session_{time.strftime('%Y%m%d-%H%M%S')}.log"
                )
            candidate.parent.mkdir(parents=True, exist_ok=True)
        except OSError:
            pass
        return candidate

    def _ensure_log_file(self) -> Any:
        if self._log_file is None and self._log_path is not None:
            try:
                self._log_file = open(self._log_path, "a", encoding="utf-8")
                self._log_file.write(
                    f"===== llm_robot UI session log · started {_wall_stamp()} "
                    f"· pid={os.getpid()} =====\n"
                )
                self._log_file.flush()
            except OSError:
                self._log_file = None
        return self._log_file

    def _write_log(self, line: str) -> None:
        handle = self._ensure_log_file()
        if handle is None:
            return
        try:
            handle.write(line + "\n")
            handle.flush()
        except OSError:
            pass

    def _append_plain(self, line: str) -> None:
        elapsed = max(0.0, time.monotonic() - self._session_started_mono)
        stamped = f"[{_wall_stamp()} +{elapsed:7.1f}s] {line}"
        self._log_lines.append(stamped)
        self._write_log(stamped)

    def _append_log(self, kind: str, message: str) -> None:
        self._append_plain(f"[{kind}] {message}")

    def _append_events(self) -> None:
        controller = self._controller
        if controller is None:
            return
        events = list(getattr(controller.runner, "events", []) or [])
        if self._seen_events > len(events):
            # New turn/reset replaced the event list.
            self._seen_events = 0
        for event in events[self._seen_events:]:
            wall = event.get("wall")
            try:
                wall_value = float(wall) if wall is not None else None
            except (TypeError, ValueError):
                wall_value = None
            elapsed = max(0.0, time.monotonic() - self._session_started_mono)
            self._append_plain(
                f"[{_wall_stamp(wall_value)} +{elapsed:7.1f}s] "
                f"t={float(event.get('t', 0.0)):6.2f}s  "
                f"[{event.get('kind', '')}] {event.get('message', '')}"
            )
        self._seen_events = max(self._seen_events, len(events))

    def _close_log_file(self) -> None:
        handle = self._log_file
        self._log_file = None
        if handle is not None:
            try:
                handle.flush()
                handle.close()
            except OSError:
                pass

    def _catalog(self) -> dict[str, Any]:
        """Refresh DexSuite catalogs; heavy import happens on this worker thread."""
        try:
            from ..simulation.dexsuite import (
                grippers_for,
                list_environments,
                list_grippers,
                list_manipulators,
            )

            envs = tuple(list_environments())
            manipulators = tuple(list_manipulators())
            grippers = tuple(list_grippers())
            mapping = {name: tuple(grippers_for(name) or grippers) for name in manipulators}
            return {
                "available_envs": envs or SINGLE_ARM_ENVS,
                "available_manipulators": manipulators or MANIPULATORS,
                "available_grippers": grippers or GRIPPERS,
                "gripper_map": mapping,
            }
        except Exception:
            return {
                "available_envs": SINGLE_ARM_ENVS,
                "available_manipulators": MANIPULATORS,
                "available_grippers": GRIPPERS,
                "gripper_map": {},
            }

    def _load_key(self, req: _LoadCommand) -> tuple[Any, ...]:
        return (
            req.env_name,
            req.manipulator,
            req.gripper,
            req.mode,
            req.model_path or "",
            self._camera_size,
            self._seed,
        )

    def _clear_display_state(self) -> None:
        """Reset per-turn presentation/memory (called from the worker thread)."""
        self._clear_retry_state()
        self._paused = False
        self._run = None
        self._plan_text = ""
        self._plan_source = ""
        self._plan_model = ""
        self._plan_thinking = False
        self._plan_metrics = {}
        self._turn_header = ""
        self._turn_started_mono = None
        # Keep the complete log across env loads/switches (no truncation).
        if self._log_lines:
            self._append_log("env", "加载/切换环境（完整历史日志保留，继续追加）")
        self._seen_events = 0
        self._last_obs = None

    def _clear_retry_state(self) -> None:
        self._retry_instruction = ""
        self._retry_attempts = 0
        self._retry_max = 0
        self._stagnant_plan_sig = ()
        self._stagnant_count = 0

    def _close_controller(self, controller: Any) -> None:
        if controller is None:
            return
        try:
            controller.close()
        except Exception:
            pass

    def _trim_controller_cache(self) -> None:
        while len(self._controller_cache) > self._max_cached_controllers:
            _key, evicted = self._controller_cache.popitem(last=False)
            self._close_controller(evicted)
            # Genesis env.close() is mostly a no-op; dropping references + GC
            # recovers the bulk of the ~400 MB scene allocation.
            try:
                gc.collect()
            except Exception:
                pass

    def _park_active_controller(self) -> None:
        """Move the active controller to the LRU cache (or close it)."""
        controller = self._controller
        key = self._active_key
        self._controller = None
        self._active_key = None
        if controller is None:
            return
        if self._max_cached_controllers > 0 and key is not None:
            self._controller_cache[key] = controller
            self._controller_cache.move_to_end(key)
            self._trim_controller_cache()
        else:
            self._close_controller(controller)
            try:
                gc.collect()
            except Exception:
                pass

    def _ready_status(self, controller: Any, *, reused: bool = False) -> str:
        gripper_label = "内置夹爪" if controller.gripper == "builtin" else controller.gripper
        suffix = "（缓存复用）" if reused else ""
        return (
            f"DexSuite 环境 {controller.env_name} 就绪"
            f"（{controller.sim.manipulator}+{gripper_label} · {controller.sim.arm_dof} 自由度）{suffix}"
        )

    def _warm_up_ik(self) -> None:
        """Pay the one-off Quadrants IK kernel compile cost before ready.

        A fresh scene's first ``solve_ik`` takes 2.3-7.0 s (JIT); subsequent
        calls take 1-3 ms.  Warming both the hold and position-only paths here
        removes the huge first-tick freeze without changing solver behavior.
        """
        controller = self._controller
        if controller is None:
            return
        try:
            import numpy as np

            obs = controller.sim.observe(capture_images=False)
            target = np.asarray(obs.tcp, dtype=float).reshape(3) + np.array([0.005, 0.0, 0.0])
            for orientation in ("hold", "none"):
                try:
                    controller.sim.solve_ik(
                        target,
                        q_init=getattr(obs, "q", None),
                        orientation=orientation,
                    )
                except Exception:
                    # Some arms cannot hold orientation at the probe point; the
                    # fallback still compiles the position-only kernel.
                    pass
        except Exception:
            pass

    def _handle_load(self, req: _LoadCommand) -> None:
        key = self._load_key(req)

        # Re-applying the already active env/robot should not tear down a ready
        # scene (matches the old UI's early return for the same key).
        if self._controller is not None and self._active_key == key:
            self._catalog_info = self._catalog()
            try:
                self._capture_images()
                self._last_obs = self._controller.sim.observe(capture_images=False)
                status = self._ready_status(self._controller, reused=True)
                self._publish_current(state="ready", status=status, **self._catalog_info)
            except Exception as exc:
                self._publish_current(state="error", status=f"环境刷新失败: {exc}", error=str(exc), busy=False)
            return

        # LRU hit: switching back is a reset + camera refresh instead of a
        # multi-second Genesis rebuild.
        cached = None
        if self._max_cached_controllers > 0:
            cached = self._controller_cache.pop(key, None)
        if cached is not None:
            old = self._controller
            old_key = self._active_key
            self._controller = None
            self._active_key = None
            try:
                cached.reset()
                self._clear_display_state()
                self._controller = cached
                self._active_key = key
                self._llm_settings = Settings.load().llm
                self._catalog_info = self._catalog()
                self._images = {}
                self._image_revision += 1
                self._capture_images()
                self._last_obs = cached.sim.observe(capture_images=False)
                # The reused scene is ready; now park the previous active one
                # under its own key so switching back again stays fast too.
                if old is not None and old is not cached:
                    if self._max_cached_controllers > 0 and old_key is not None:
                        self._controller_cache[old_key] = old
                        self._controller_cache.move_to_end(old_key)
                        self._trim_controller_cache()
                    else:
                        self._close_controller(old)
                self._publish_current(
                    state="ready",
                    status=self._ready_status(cached, reused=True),
                    **self._catalog_info,
                )
                return
            except Exception:
                # A cached scene that cannot reset is useless; drop it and
                # build fresh rather than leaving the session stranded.
                self._close_controller(cached)
                if old is not None:
                    self._controller = old
                    self._active_key = old_key
                try:
                    gc.collect()
                except Exception:
                    pass

        # Cache miss: park the current scene (keeping it warm for switch-back),
        # then construct the new environment with a loading snapshot already
        # visible to the UI.
        self._park_active_controller()
        self._clear_display_state()
        self._images = {}
        self._image_revision += 1
        self._publish(
            state="loading",
            status=f"后台加载 DexSuite 环境 {req.env_name}（{req.manipulator}+{req.gripper}）…",
            env_name=req.env_name,
            manipulator=req.manipulator,
            gripper=req.gripper,
            plan_text="",
            log_text="\n".join(self._log_lines),
            log_path=str(self._log_path) if self._log_path is not None else "",
            plan_source="",
            plan_model="",
            plan_thinking=False,
            tcp=None,
            gripper_value=None,
            sim_time=0.0,
            task_success=False,
            metrics={},
            images={},
            image_revision=self._image_revision,
            busy=True,
            paused=False,
            error="",
            pending_instruction="",
        )
        try:
            # Import controller lazily in this worker thread. Importing it in the
            # UI thread would pull in PyTorch before the first window paint.
            from .orchestrator import DemoController

            settings = Settings.load()
            llm_settings = settings.llm
            use_deepseek = req.mode in ("auto", "deepseek") and bool(llm_settings.configured)
            controller = DemoController(
                env_name=req.env_name,
                llm_settings=llm_settings,
                use_deepseek=use_deepseek,
                manipulator=req.manipulator,
                gripper=req.gripper,
                camera_size=self._camera_size,
                model_path=req.model_path,
                seed=self._seed,
                backend=(self._backend_factory() if self._backend_factory is not None else None),
            )
        except Exception as exc:
            message = f"加载失败: {exc}"
            self._publish(state="error", status=message, error=str(exc), busy=False)
            return

        self._controller = controller
        self._active_key = key
        self._llm_settings = llm_settings
        self._paused = False
        self._catalog_info = self._catalog()
        try:
            # Tell the UI what we are paying for while the IK kernels compile.
            self._publish_current(
                state="loading",
                status=f"预热逆运动学求解器（{controller.env_name}）…",
                **self._catalog_info,
            )
            self._warm_up_ik()
            # Initial camera capture can be the slowest single step (first GL
            # upload); it is intentional here on the worker.
            self._capture_images(read_obs=False)
            self._last_obs = controller.sim.observe(capture_images=False)
            self._publish_current(
                state="ready",
                status=self._ready_status(controller),
                **self._catalog_info,
            )
        except Exception as exc:
            self._publish(
                state="error",
                status=f"环境初始化失败: {exc}",
                error=str(exc),
                busy=False,
                **self._catalog_info,
            )

    def _handle_run(self, req: _RunCommand) -> None:
        controller = self._controller
        if controller is None:
            self._publish(state="error", status="环境尚未就绪，无法执行指令", error="controller not loaded", busy=False)
            return
        if controller.is_running():
            return
        self._clear_retry_state()
        self._retry_instruction = req.instruction
        if bool(getattr(controller, "real_mode_active", False)):
            try:
                from .retry_runner import resolve_max_retries

                self._retry_max = resolve_max_retries()
            except Exception:
                self._retry_max = 0
        self._paused = False
        self._run = None
        self._seen_events = 0
        # Wall-clock task timer (starts before planning; survives retries).
        self._turn_started_mono = time.monotonic()
        # Append the turn header BEFORE the synchronous planning call so the
        # wall-clock gap from request -> plan includes the LLM planning wait.
        self._turn_header = (
            f"───── 第 {int(getattr(controller, 'turn_count', 0) or 0) + 1} 轮 · "
            f"指令：{req.instruction} ─────"
        )
        self._append_plain(self._turn_header)
        if self._retry_max:
            self._append_log(
                "retry",
                f"任务级重试上限 {self._retry_max} 次：失败后反思、保留记忆并同 seed 重置环境再试",
            )
        planner_tag = "DeepSeek" if bool(getattr(controller, "use_deepseek", False)) else "规则"
        self._publish_current(
            state="planning",
            status=f"规划中（DexSuite {controller.env_name} · {planner_tag}）…",
            pending_instruction=req.instruction,
            paused=False,
        )
        try:
            # Planning is synchronous in the controller and can take seconds on
            # a real API; the UI keeps painting from the planning snapshot.
            run = controller.start(req.instruction)
        except Exception as exc:
            self._append_log("error", f"规划失败: {type(exc).__name__}: {exc}")
            self._publish_current(
                state="error",
                status=f"规划失败: {exc}",
                error=str(exc),
                busy=False,
                pending_instruction="",
            )
            return
        self._run = run
        self._append_events()
        (
            self._plan_text,
            self._plan_source,
            self._plan_model,
            self._plan_thinking,
        ) = _format_plan_text(controller, run, self._llm_settings)
        self._plan_metrics = self._safe_metrics()
        source = self._plan_source
        model_tag = "DeepSeek" if source == "deepseek" else f"规则({source})"
        now = time.monotonic()
        self._last_capture = now - self._camera_interval_s  # capture on first tick
        self._next_tick = now
        self._publish_current(
            state="running",
            status=f"执行中（DexSuite {controller.env_name} · 规划 {model_tag}）…",
            pending_instruction="",
        )

    def _handle_reset(self) -> None:
        controller = self._controller
        if controller is None:
            return
        self._clear_retry_state()
        try:
            # "重置环境" means reset the scene/episode, not erase what the
            # agent learned.  Keep refined skills, lessons and skill memory so
            # the next execution starts from the same experience; env switches
            # still use the plain reset (clear memory) path.
            keep_memory = os.environ.get(
                "LLM_ROBOT_RESET_KEEP_MEMORY", "1"
            ).strip().lower() not in {"0", "false", "no", "off"}
            if keep_memory:
                try:
                    controller.reset(keep_memory=True)
                except TypeError:
                    controller.reset()  # controller/test double without the kwarg
            else:
                controller.reset()
            self._run = None
            self._plan_text = ""
            self._plan_source = ""
            self._plan_model = ""
            self._plan_thinking = False
            self._plan_metrics = {}
            self._turn_header = ""
            self._turn_started_mono = None
            # User requirement: env reset must NOT truncate the log history.
            self._append_log(
                "env",
                "环境已重置（完整历史日志保留，不截断；后续轮次继续追加）",
            )
            self._seen_events = 0
            self._paused = False
            self._capture_images()
            self._last_obs = controller.sim.observe(capture_images=False)
            kept = len(getattr(controller, "skill_refinements", []) or [])
            self._publish_current(
                state="ready",
                status=(
                    f"DexSuite 环境 {controller.env_name} 已重置"
                    f"（{controller.sim.manipulator}+{controller.gripper}）"
                    + (f" · 保留 {kept} 条精炼技能记忆" if kept else "")
                ),
                paused=False,
                busy=False,
            )
        except Exception as exc:
            self._publish_current(state="error", status=f"重置失败: {exc}", error=str(exc), busy=False)

    def _handle_pause(self, cmd: _PauseCommand) -> None:
        controller = self._controller
        if controller is None or not controller.is_running():
            return
        self._paused = bool(cmd.paused)
        if self._paused:
            self._publish_current(state="paused", status="已暂停", paused=True)
        else:
            self._next_tick = time.monotonic()
            self._publish_current(state="running", status="继续执行", paused=False)

    def _tick_once(self) -> None:
        controller = self._controller
        if controller is None:
            return
        try:
            still_running = controller.tick(control_steps=1)
        except Exception as exc:
            self._append_log("error", f"执行异常: {type(exc).__name__}: {exc}")
            self._publish_current(
                state="error",
                status=f"执行异常: {exc}",
                error=str(exc),
                busy=False,
            )
            # Best-effort stop; leave the environment intact for reset.
            try:
                controller.runner.aborted = True
                controller.runner.completed = True
                controller.runner.failed_reason = str(exc)
            except Exception:
                pass
            return
        self._run = controller.run
        now = time.monotonic()
        self._next_tick = max(self._next_tick + self._tick_interval_s, now + 0.001)
        self._update_obs_lightweight()
        events_changed = False
        before = self._seen_events
        self._append_events()
        events_changed = self._seen_events != before
        if self._plan_text == "" or events_changed:
            # Rebuild after replans so newly injected corrective steps are visible.
            (
                self._plan_text,
                self._plan_source,
                self._plan_model,
                self._plan_thinking,
            ) = _format_plan_text(controller, controller.run, self._llm_settings)
        self._plan_metrics = self._safe_metrics()
        if now - self._last_capture >= self._camera_interval_s:
            self._capture_images()
        run = controller.run
        if not still_running or run is None or run.completed:
            self._finish_run()
        else:
            self._publish_current(
                state="paused" if self._paused else "running",
                status=("已暂停" if self._paused else f"执行中（DexSuite {controller.env_name} · 规划 {self._model_tag()}）…"),
                paused=self._paused,
            )

    def _model_tag(self) -> str:
        run = self._run
        if run is None:
            return ""
        source = str(getattr(run.plan, "source", "") or "")
        return "DeepSeek" if source == "deepseek" else f"规则({source})"

    def _finish_run(self) -> None:
        controller = self._controller
        if controller is None:
            return
        self._capture_images()
        self._last_obs = controller.sim.observe(capture_images=False)
        self._append_events()
        (
            self._plan_text,
            self._plan_source,
            self._plan_model,
            self._plan_thinking,
        ) = _format_plan_text(controller, controller.run, self._llm_settings)
        metrics = self._safe_metrics()
        self._plan_metrics = metrics
        run = self._run
        failed_reason = str(
            getattr(run, "failed_reason", "")
            or getattr(controller.runner, "failed_reason", "")
            or ""
        )
        verified = getattr(controller.runner, "verified_success", None)
        sim_success = bool(getattr(getattr(controller, "sim", None), "task_success", False))
        aborted = bool(getattr(controller.runner, "aborted", False))
        # In real-LLM mode the final task verdict is the LLM final verification
        # (prompt-driven).  Do not let a hidden simulator task_success flag
        # override the LLM's verdict.  Legacy/rules mode keeps the old fallback.
        real_mode = bool(getattr(controller, "real_mode_active", False))
        if real_mode:
            succeeded = verified is True and not failed_reason and not aborted
        else:
            succeeded = sim_success or (verified is True and not failed_reason and not aborted)
        failed = (not succeeded) and (
            bool(failed_reason) or aborted or verified is False or real_mode
        )
        fatal_api = _is_fatal_api_error(failed_reason)
        try:
            max_stagnant = int(
                os.environ.get(
                    "LLM_ROBOT_MAX_STAGNANT_ATTEMPTS",
                    str(DEFAULT_MAX_STAGNANT_ATTEMPTS),
                )
            )
        except (TypeError, ValueError):
            max_stagnant = DEFAULT_MAX_STAGNANT_ATTEMPTS
        plan_sig = _plan_signature(getattr(run, "plan", None))
        stagnant_stop = False
        prompt_only = os.environ.get("LLM_ROBOT_PROMPT_ONLY", "1").strip().lower() not in {
            "0",
            "false",
            "no",
            "off",
        }
        if failed and plan_sig and not prompt_only:
            if plan_sig == self._stagnant_plan_sig:
                self._stagnant_count += 1
            else:
                self._stagnant_plan_sig = plan_sig
                self._stagnant_count = 1
            if max_stagnant > 0 and self._stagnant_count >= max_stagnant:
                stagnant_stop = True
        if fatal_api:
            self._append_log(
                "retry",
                "DeepSeek 返回余额不足（HTTP 402），停止重试；请充值后重新开始任务",
            )
        elif stagnant_stop:
            self._append_log(
                "retry",
                f"连续 {self._stagnant_count} 次相同的失败计划，停止重试以节省 API；"
                "请检查空间记忆/换用不同视角后重新下达指令",
            )
        if (
            not succeeded
            and failed
            and not fatal_api
            and not stagnant_stop
            and self._retry_instruction
            and self._retry_attempts < self._retry_max
            and bool(getattr(controller, "real_mode_active", False))
        ):
            if self._begin_retry_attempt(failure_reason=failed_reason):
                return
        self._retry_instruction = ""
        retries_done = int(self._retry_attempts)
        if failed and retries_done and retries_done >= self._retry_max:
            self._append_log(
                "retry", f"已达最大重试次数 {self._retry_max}，停止重试"
            )
        if failed:
            state = "failed"
            status = (
                f"结束（{failed_reason or '任务未完成'}）"
                if not retries_done
                else f"失败（已重试 {retries_done} 次）: {failed_reason or '任务未完成'}"
            )
        else:
            state = "completed"
            status = (
                f"完成 ✓"
                + (f"（重试 {retries_done} 次后）" if retries_done else "")
                + f"  steps={metrics.get('steps_succeeded', 0)}/{metrics.get('steps', 0)} "
                f"chunks={metrics.get('chunks', 0)} t={float(metrics.get('simulation_time_s', 0.0)):.2f}s"
            )
        self._paused = False
        self._publish_current(state=state, status=status, busy=False, paused=False)

    def _begin_retry_attempt(self, *, failure_reason: str = "") -> bool:
        """Reflect already happened at round end; reset with memory and retry."""
        controller = self._controller
        if controller is None or not self._retry_instruction:
            return False
        attempt = int(self._retry_attempts) + 1
        limit = int(self._retry_max)
        if self._turn_started_mono is None:
            self._turn_started_mono = time.monotonic()
        kept = len(getattr(controller, "skill_refinements", []) or [])
        self._append_log(
            "retry",
            (
                f"第 {attempt} 次重试（上限 {limit}）：上一轮未通过"
                f"（{failure_reason or '未完成'}）；已反思，保留 {kept} 条技能记忆，"
                "保留记忆重置环境后重新规划"
            ),
        )
        try:
            controller.reset(keep_memory=True)
            run = controller.start(self._retry_instruction)
        except Exception as exc:
            self._append_log("error", f"重试启动失败: {type(exc).__name__}: {exc}")
            if _is_fatal_api_error(str(exc)):
                self._append_log(
                    "retry",
                    "DeepSeek 余额不足（HTTP 402），不再继续重试；请充值后重新开始任务",
                )
            return False
        self._retry_attempts = attempt
        self._run = run
        self._seen_events = 0
        self._plan_text = ""
        self._paused = False
        turn = int(getattr(controller, "turn_count", 0) or 0)
        self._turn_header = (
            f"───── 第 {turn} 轮 · 重试 {attempt}/{limit} · 指令：{self._retry_instruction} ─────"
        )
        self._append_plain(self._turn_header)
        self._append_events()
        (
            self._plan_text,
            self._plan_source,
            self._plan_model,
            self._plan_thinking,
        ) = _format_plan_text(controller, run, self._llm_settings)
        self._plan_metrics = self._safe_metrics()
        now = time.monotonic()
        self._last_capture = now - self._camera_interval_s
        self._next_tick = now
        self._publish_current(
            state="running",
            status=f"执行中（重试 {attempt}/{limit} · 保留 {kept} 条技能记忆）…",
            pending_instruction="",
            paused=False,
        )
        return True

    def _wait_timeout(self) -> float:
        controller = self._controller
        if (
            not self._stop.is_set()
            and controller is not None
            and controller.is_running()
            and not self._paused
        ):
            return max(0.0, min(0.02, self._next_tick - time.monotonic()))
        return 0.02

    def _worker_main(self) -> None:
        try:
            while not self._stop.is_set():
                try:
                    cmd = self._commands.get(timeout=self._wait_timeout())
                except queue.Empty:
                    cmd = None
                if cmd is not None:
                    if isinstance(cmd, _LoadCommand):
                        self._handle_load(cmd)
                    elif isinstance(cmd, _RunCommand):
                        self._handle_run(cmd)
                    elif isinstance(cmd, _ResetCommand):
                        self._handle_reset()
                    elif isinstance(cmd, _PauseCommand):
                        self._handle_pause(cmd)
                    elif isinstance(cmd, _CloseCommand):
                        break
                    continue
                controller = self._controller
                if (
                    controller is not None
                    and controller.is_running()
                    and not self._paused
                    and time.monotonic() >= self._next_tick
                ):
                    self._tick_once()
        except Exception as exc:  # pragma: no cover - last-resort worker guard
            self._publish(
                state="error",
                status=f"后台线程异常: {type(exc).__name__}: {exc}",
                error=f"{type(exc).__name__}: {exc}\n{traceback.format_exc()}",
                busy=False,
            )
        finally:
            try:
                self._append_plain("───── 会话结束（完整日志已保存） ─────")
            except Exception:
                pass
            self._close_log_file()
            controllers = [self._controller, *self._controller_cache.values()]
            for controller in controllers:
                self._close_controller(controller)
            self._controller = None
            self._active_key = None
            self._controller_cache.clear()
            try:
                gc.collect()
            except Exception:
                pass
            try:
                with self._lock:
                    self._revision += 1
                    self._snapshot = replace(
                        self._snapshot,
                        revision=self._revision,
                        state="closed",
                        status="已关闭",
                        busy=False,
                        paused=False,
                    )
            except Exception:
                pass
