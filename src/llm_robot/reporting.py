"""Text reporting for benchmark result JSON files."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any


def load_report(report_path_or_dict: str | Path | dict[str, Any]) -> dict[str, Any]:
    if isinstance(report_path_or_dict, dict):
        return report_path_or_dict
    return json.loads(Path(report_path_or_dict).read_text(encoding="utf-8"))


def format_report_table(report_path_or_dict: str | Path | dict[str, Any]) -> str:
    """Print-friendly per-task execution table for a suite report."""
    report = load_report(report_path_or_dict)
    tasks = report.get("tasks", [])
    if not tasks:
        return "(report has no tasks)"
    header = f"{'ID':<22}{'RESULT':<8}{'STEPS':<8}{'PLAN':<8}{'SIM(s)':>8}{'PLAN(ms)':>10}{'CHUNK(ms)':>11}{'MAX_DQ':>9}"
    lines = [header, "-" * len(header)]
    for task in tasks:
        result = task.get("result")
        if result is None:
            status = "ERROR"
            steps = plan = sim = plan_ms = chunk_ms = max_dq = "-"
        else:
            metrics = result.get("metrics", {})
            status = "PASS" if metrics.get("success") else "FAIL"
            steps = f"{metrics.get('steps_succeeded', 0)}/{metrics.get('steps', 0)}"
            plan = "MATCH" if task.get("plan_match") else "DIFF"
            sim = f"{metrics.get('simulation_time_s', 0.0):.2f}"
            plan_ms = f"{result.get('plan', {}).get('latency_ms', 0.0):.1f}"
            chunk_ms = f"{metrics.get('mean_chunk_inference_ms', 0.0):.2f}"
            max_dq = f"{metrics.get('max_command_step_rad', 0.0):.3f}"
        lines.append(f"{task['id']:<22}{status:<8}{steps:<8}{plan:<8}{sim:>8}{plan_ms:>10}{chunk_ms:>11}{max_dq:>9}")
    lines.append("")
    lines.append("Instruction -> plan steps:")
    for task in tasks:
        result = task.get("result")
        plan_steps = ", ".join(step.get("type", "?") for step in result.get("plan", {}).get("steps", [])) if result else "-"
        lines.append(f"  {task['id']}: {task['instruction']}")
        lines.append(f"      plan: {plan_steps}   |   error: {task.get('error') or '-'}")
    return "\n".join(lines)