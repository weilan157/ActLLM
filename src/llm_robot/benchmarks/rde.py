"""Robot Daily Exam (RDE) dataset adapter.

RDE is a long-horizon benchmark where an agent acts as the robot of a simulated
scene and receives ten natural-language requests per day. The public release
ships a `subtasks.jsonl` catalog (60 requests across 6 scenes) and `exams.jsonl`
(17 packages). The full official evaluation runs in Docker/Harbor against a
Galaxea R1 Pro simulator; this adapter reuses the real RDE instruction texts and
metadata to exercise our DeepSeek planner + action-expert pipeline on the
planar-arm simulator, so the benchmark tasks are RDE's rather than synthetic.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable, Optional

# Official public dataset (Hugging Face: robot-daily-exam/robot-daily-exam).
DEFAULT_SUBTASKS_PATH = Path(__file__).resolve().parents[3] / "data" / "rde" / "subtasks.jsonl"
DEFAULT_EXAMS_PATH = Path(__file__).resolve().parents[3] / "data" / "rde" / "exams.jsonl"

# RDE scenes are laid out as 6 work areas; the planar arm simulator has a single
# small workspace, so every RDE object is mapped to a deterministic in-workspace
# 2-D pick-and-place station keyed by (scene, kind, order).
SCENES = ("home", "hospital", "library", "office", "restaurant", "supermarket")


def load_subtasks(path: Optional[str | Path] = None) -> list[dict[str, Any]]:
    subtasks_path = Path(path) if path is not None else DEFAULT_SUBTASKS_PATH
    if not subtasks_path.exists():
        raise FileNotFoundError(
            f"RDE subtasks not found at {subtasks_path}. Download from "
            "https://huggingface.co/datasets/robot-daily-exam/robot-daily-exam/resolve/main/data/subtasks.jsonl"
        )
    rows = []
    for line in subtasks_path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line:
            rows.append(json.loads(line))
    return rows


def load_exams(path: Optional[str | Path] = None) -> list[dict[str, Any]]:
    exams_path = Path(path) if path is not None else DEFAULT_EXAMS_PATH
    if not exams_path.exists():
        raise FileNotFoundError(
            f"RDE exams not found at {exams_path}. Download from "
            "https://huggingface.co/datasets/robot-daily-exam/robot-daily-exam/resolve/main/data/exams.jsonl"
        )
    return [json.loads(line) for line in exams_path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _station_point(scene: str, order: int) -> tuple[float, float]:
    """Map an RDE sub-task onto a deterministic, reachable planar-arm coordinate.

    Points stay well inside the arm's 0.70 m reach; the 6 scenes occupy 6
    separated bands so trajectories remain distinguishable in reports.
    """
    scene_index = SCENES.index(scene) if scene in SCENES else 0
    angle = (scene_index * 60.0 + order * 11.0) % 360.0
    radius = 0.18 + 0.04 * (order % 5)
    x = radius * np_cos(angle)
    y = radius * np_sin(angle)
    return round(float(x), 4), round(float(y), 4)


def _delivery_point(scene: str, order: int) -> tuple[float, float]:
    x, y = _station_point(scene, order)
    return round(float(x * 0.5), 4), round(float(-y * 0.5), 4)


def np_cos(deg: float) -> float:
    import math

    return math.cos(math.radians(deg))


def np_sin(deg: float) -> float:
    import math

    return math.sin(math.radians(deg))


@dataclass
class RdeTask:
    task_id: str
    scene: str
    order: int
    time: str
    user: str
    kind: str
    items: list[str]
    text: str
    packages: list[str]

    def instruction(self) -> str:
        """RDE request plus an explicit workspace grounding the planner can act on."""
        x, y = _station_point(self.scene, self.order)
        dx, dy = _delivery_point(self.scene, self.order)
        return (
            f"[RDE {self.scene} day-1 task #{self.order} | user={self.user} | kind={self.kind} "
            f"| items={','.join(self.items)}] {self.text} "
            f"Mapping to the planar arm: the item is at ({x:.2f}, {y:.2f}); "
            f"pick it up there and place it at ({dx:.2f}, {dy:.2f})."
        )


def rde_tasks(
    scene: Optional[str] = None,
    orders: Optional[Iterable[int]] = None,
    subtasks_path: Optional[str | Path] = None,
) -> list[RdeTask]:
    """Load RDE subtasks as executable tasks, optionally filtered by scene/order."""
    rows = load_subtasks(subtasks_path)
    selected: list[RdeTask] = []
    order_filter = set(orders) if orders is not None else None
    for row in rows:
        if scene is not None and row["scene"] != scene:
            continue
        if order_filter is not None and int(row["order"]) not in order_filter:
            continue
        selected.append(
            RdeTask(
                task_id=f"RDE_{row['scene']}_d1_{int(row['order']):02d}",
                scene=row["scene"],
                order=int(row["order"]),
                time=row.get("time", ""),
                user=row.get("user", ""),
                kind=row.get("kind", ""),
                items=list(row.get("items", [])),
                text=row["text"],
                packages=list(row.get("packages", [])),
            )
        )
    return selected


def _is_subsequence(expected: list[dict[str, Any]], planned: list[dict[str, Any]]) -> bool:
    """RDE expects the pick-place core steps, but planners may add trailing home/wait."""
    def same(exp: dict[str, Any], got: dict[str, Any]) -> bool:
        if exp.get("type") != got.get("type"):
            return False
        for key, value in exp.get("params", {}).items():
            if key not in got.get("params", {}):
                return False
            try:
                diff = abs(float(got["params"][key]) - float(value))
            except (TypeError, ValueError):
                return False
            if diff > (0.02 if key in ("x", "y") else 1e-6):
                return False
        return True

    cursor = 0
    for item in expected:
        while cursor < len(planned) and not same(item, planned[cursor]):
            cursor += 1
        if cursor >= len(planned):
            return False
        cursor += 1
    return True


def to_suite_dict(tasks: list[RdeTask]) -> dict[str, Any]:
    """Convert RDE tasks into the suite-report schema used by the run/visualize pipeline."""
    suite_tasks = []
    for task in tasks:
        x, y = _station_point(task.scene, task.order)
        dx, dy = _delivery_point(task.scene, task.order)
        suite_tasks.append(
            {
                "id": task.task_id,
                "instruction": task.instruction(),
                "expect": [
                    {"type": "reach", "params": {"x": x, "y": y}},
                    {"type": "grip", "params": {"value": 1.0}},
                    {"type": "reach", "params": {"x": dx, "y": dy}},
                    {"type": "grip", "params": {"value": 0.0}},
                ],
                "allow_extra_steps": True,
                "rde": {
                    "scene": task.scene,
                    "order": task.order,
                    "time": task.time,
                    "user": task.user,
                    "kind": task.kind,
                    "items": task.items,
                    "text": task.text,
                    "packages": task.packages,
                },
            }
        )
    return {
        "name": f"Robot Daily Exam (RDE) — {len(tasks)} public subtasks",
        "source": "huggingface:robot-daily-exam/robot-daily-exam@v1204",
        "tasks": suite_tasks,
    }


def format_rde_report(report: dict[str, Any]) -> str:
    """Human-readable per-scene RDE result table from a suite report dict."""
    tasks = report.get("tasks", [])
    if not tasks:
        return "(no RDE tasks in report)"
    lines = [
        f"RDE report: {report.get('suite_name', '')}",
        f"Planner: {report.get('planner_source', '')} | timing={report.get('timing_mode', '')}",
    ]
    by_scene: dict[str, list[dict[str, Any]]] = {}
    for task in tasks:
        rde = task.get("rde", {})
        by_scene.setdefault(str(rde.get("scene", "?")), []).append(task)
    for scene in sorted(by_scene):
        scene_tasks = by_scene[scene]
        ok = sum(1 for t in scene_tasks if t.get("result", {}).get("metrics", {}).get("success"))
        lines.append(f"  {scene:<12} {ok}/{len(scene_tasks)} tasks succeeded")
    for task in tasks:
        rde = task.get("rde", {})
        result = task.get("result")
        if result:
            m = result.get("metrics", {})
            status = "PASS" if m.get("success") else "FAIL"
            steps = f"{m.get('steps_succeeded', 0)}/{m.get('steps', 0)}"
            sim = f"{m.get('simulation_time_s', 0.0):.2f}s"
        else:
            status, steps, sim = "ERROR", "-", "-"
        text = str(rde.get("text", ""))[:72]
        lines.append(f"  {task['id']:<22} {status:<5} {steps:<6} {sim:<8} [{rde.get('kind', '')}] {text}")
    metrics = report.get("metrics", {})
    timing = report.get("timing_metrics", {})
    lines.append(
        f"Total: {metrics.get('task_success', 0)}/{metrics.get('tasks', 0)} succeeded; "
        f"mean planning {timing.get('mean_planning_wall_ms', 0.0):.1f} ms; "
        f"mean chunk inference {timing.get('mean_chunk_inference_ms', 0.0):.2f} ms"
    )
    return "\n".join(lines)