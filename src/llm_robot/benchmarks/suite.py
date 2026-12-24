"""Standard test-suite loader and evaluator."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Optional

import numpy as np

from ..models.action_expert import FlowActionExpert
from ..config import RobotSettings
from ..execution.runtime import RuntimeResult, RobotRuntime
from ..simulation.planar_arm import SimArm

DEFAULT_SUITE_PATH = Path(__file__).resolve().parents[3] / "benchmarks" / "standard_suite.json"


@dataclass
class TaskRecord:
    id: str
    instruction: str
    expected: list[dict[str, Any]]
    result: Optional[RuntimeResult] = None
    error: Optional[str] = None
    plan_match: bool = False
    rde: Optional[dict[str, Any]] = None

    def to_dict(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "id": self.id,
            "instruction": self.instruction,
            "expected": self.expected,
            "plan_match": self.plan_match,
            "error": self.error,
        }
        if self.rde is not None:
            payload["rde"] = self.rde
        if self.result is not None:
            payload["result"] = self.result.to_dict()
        return payload


@dataclass
class SuiteReport:
    suite_name: str
    tasks: list[TaskRecord] = field(default_factory=list)
    planner_source: str = ""
    timing_mode: str = ""

    def metrics(self) -> dict[str, Any]:
        total = len(self.tasks)
        horizons = [t.result for t in self.tasks if t.result is not None]
        succeeded = sum(1 for r in horizons if r.success)
        return {
            "tasks": total,
            "task_success": succeeded,
            "task_success_rate": succeeded / total if total else 0.0,
            "plan_match": sum(1 for t in self.tasks if t.plan_match),
            "plan_match_rate": sum(1 for t in self.tasks if t.plan_match) / total if total else 0.0,
            "error_tasks": sum(1 for t in self.tasks if t.error is not None),
        }

    def timing_metrics(self) -> dict[str, float]:
        results = [t.result for t in self.tasks if t.result is not None]
        if not results:
            return {}
        return {
            "mean_chunk_inference_ms": float(np.mean([r.mean_chunk_inference_ms for r in results])),
            "max_chunk_inference_ms": float(np.max([r.max_chunk_inference_ms for r in results])),
            "total_underrun_ticks": int(sum(r.underrun_ticks for r in results)),
            "total_ticks": int(sum(r.ticks for r in results)),
            "max_command_step_rad": float(np.max([r.max_command_step_rad for r in results])),
            "mean_command_step_rad": float(np.mean([r.mean_command_step_rad for r in results])),
            "total_chunk_requests": int(sum(r.chunk_requests for r in results)),
            "mean_planning_wall_ms": float(np.mean([r.planning_wall_ms for r in results])),
        }

    def to_dict(self) -> dict[str, Any]:
        return {
            "suite_name": self.suite_name,
            "planner_source": self.planner_source,
            "timing_mode": self.timing_mode,
            "metrics": self.metrics(),
            "timing_metrics": self.timing_metrics(),
            "tasks": [task.to_dict() for task in self.tasks],
        }


def load_suite(path: Optional[str | Path] = None) -> dict[str, Any]:
    suite_path = Path(path) if path is not None else DEFAULT_SUITE_PATH
    payload = json.loads(suite_path.read_text(encoding="utf-8"))
    if "tasks" not in payload or not isinstance(payload["tasks"], list):
        raise ValueError(f"suite file {suite_path} has no tasks list")
    return payload


def _same_step(expected: dict[str, Any], planned: dict[str, Any]) -> bool:
    if expected.get("type") != planned.get("type"):
        return False
    expected_params = expected.get("params", {})
    planned_params = planned.get("params", {})
    for key, value in expected_params.items():
        if key not in planned_params:
            return False
        try:
            diff = abs(float(planned_params[key]) - float(value))
        except (TypeError, ValueError):
            return False
        # Coordinates are routinely rounded by LLM planners to 2 decimals; allow 2 cm.
        tolerance = 0.02 if key in ("x", "y") else 1e-6
        if diff > tolerance:
            return False
    return True


def _is_subsequence(expected: list[dict[str, Any]], planned: list[dict[str, Any]]) -> bool:
    cursor = 0
    for item in expected:
        while cursor < len(planned) and not _same_step(item, planned[cursor]):
            cursor += 1
        if cursor >= len(planned):
            return False
        cursor += 1
    return True


def plan_matches_expectation(
    planned: list[dict[str, Any]],
    expected: list[dict[str, Any]],
    allow_extra_steps: bool = False,
) -> bool:
    if allow_extra_steps:
        return _is_subsequence(expected, planned)
    if len(planned) != len(expected):
        return False
    return all(_same_step(exp, got) for exp, got in zip(expected, planned))


def _objects_for_task(task: dict[str, Any]) -> list[dict[str, Any]]:
    """Spawn a scene object at the task's pick location when the task defines one."""
    expected = list(task.get("expect", []))
    reach_points = [
        (float(step["params"]["x"]), float(step["params"]["y"]))
        for step in expected
        if step.get("type") == "reach" and "x" in step.get("params", {}) and "y" in step.get("params", {})
    ]
    if not reach_points:
        return []
    rde = task.get("rde") or {}
    items = rde.get("items") or ["item"]
    pick_x, pick_y = 0.0, 0.0
    return [
        {
            "name": str(items[0]),
            "x": reach_points[0][0],
            "y": reach_points[0][1],
            "radius": 0.022,
        }
    ]


def run_suite(
    suite: dict[str, Any],
    expert: FlowActionExpert,
    planner: Any,
    robot_settings: Optional[RobotSettings] = None,
    strict_plan: bool = True,
    realtime: bool = False,
    seed: int = 0,
    progress: Optional[Callable[[TaskRecord], None]] = None,
    limit: Optional[int] = None,
) -> SuiteReport:
    settings = robot_settings or RobotSettings()
    arm = SimArm(control_dt=settings.control_dt)
    report = SuiteReport(
        suite_name=str(suite.get("name", "suite")),
        planner_source=getattr(planner, "name", type(planner).__name__),
        timing_mode="realtime" if realtime else "offline-latency-model",
    )
    runtime = RobotRuntime(
        arm=arm,
        expert=expert,
        planner=planner,
        robot_settings=settings,
        seed=seed,
        record_trace=True,
        realtime=realtime,
    )
    try:
        for index, task in enumerate(suite["tasks"]):
            if limit is not None and index >= limit:
                break
            record = TaskRecord(
                id=str(task["id"]),
                instruction=str(task["instruction"]),
                expected=list(task.get("expect", [])),
                rde=task.get("rde"),
            )
            task_objects = _objects_for_task(task)
            try:
                result = runtime.run(record.instruction, objects=task_objects)
                record.result = result
                planned = [step.to_dict() for step in result.plan.steps]
                record.plan_match = plan_matches_expectation(
                    planned, record.expected, allow_extra_steps=bool(task.get("allow_extra_steps", False))
                )
                if strict_plan and not record.plan_match and not result.success:
                    record.error = "plan mismatch and execution failure"
            except Exception as exc:  # keep running the rest of the suite
                record.error = f"{type(exc).__name__}: {exc}"
            report.tasks.append(record)
            if progress is not None:
                progress(record)
    finally:
        runtime.close()
    return report


def format_suite_report(report: SuiteReport) -> str:
    metrics = report.metrics()
    timing = report.timing_metrics()
    lines = [
        f"Suite: {report.suite_name}",
        f"Planner: {report.planner_source} | Timing: {report.timing_mode}",
        f"Task success: {metrics['task_success']}/{metrics['tasks']} ({metrics['task_success_rate'] * 100:.1f}%)",
        f"Plan match: {metrics['plan_match']}/{metrics['tasks']} ({metrics['plan_match_rate'] * 100:.1f}%)",
    ]
    if timing:
        lines.extend(
            [
                f"Chunk inference: mean {timing['mean_chunk_inference_ms']:.2f} ms, max {timing['max_chunk_inference_ms']:.2f} ms",
                f"Underrun ticks: {timing['total_underrun_ticks']}/{timing['total_ticks']} "
                f"({timing['total_underrun_ticks'] / max(timing['total_ticks'], 1) * 100:.2f}%)",
                f"Command smoothness: max step {timing['max_command_step_rad']:.4f} rad, "
                f"mean step {timing['mean_command_step_rad']:.4f} rad",
                f"Chunk requests: {timing['total_chunk_requests']} | mean planning wall: {timing['mean_planning_wall_ms']:.1f} ms",
            ]
        )
    for task in report.tasks:
        if task.result is not None:
            status = "PASS" if task.result.success else "FAIL"
            duration = task.result.simulation_time_s
            steps_ok = sum(1 for o in task.result.outcomes if o.success)
            lines.append(
                f"  [{status}] {task.id}: {steps_ok}/{len(task.result.outcomes)} steps, "
                f"sim {duration:.2f}s, plan_match={task.plan_match}"
            )
        else:
            lines.append(f"  [ERROR] {task.id}: {task.error}")
    return "\n".join(lines)
