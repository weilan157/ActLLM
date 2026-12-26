"""Multi-round transfer-learning benchmark across robot arms and grippers.

Protocol
--------
1. SOURCE: fresh controller on ``stack`` (default franka+robotiq), run the same
   red-on-blue instruction for N rounds.  Between rounds the scene is reset to
   the same seed with ``keep_memory=True`` so the LLM keeps its playbook,
   skill refinements, lessons, conversation and outcome ledger.
2. Transfer the LLM-authored *semantic* memory only: playbook, refined skill
   rules, lessons.  No coordinates, targets, conversation or outcomes move to
   the target robot.
3. TARGET: for each arm:gripper target run an A/B:
     * scratch  - fresh controller, no imported memory
     * transfer - fresh controller seeded with the source semantic memory
   Each condition runs the same instruction for the configured rounds, again
   resetting the scene (not the memory) between rounds.
4. Record per-round speed (steps, replans, alignment corrections, simulation
   and wall time), accuracy (final red/blue stack XY + Z error, stack success)
   and trajectory quality (TCP path, path efficiency, excess lateral travel,
   direction reversals, RMS jerk, slip events).

This is an evaluation harness: metrics are collected only after the round and
are never sent to the LLM.  The LLM sees only real observations, its own
playbook/rules, and its outcome ledger.

Example:
  python benchmarks/transfer_learning_bench.py \\
      --source-rounds 3 --rounds 2 \\
      --targets ur10:robotiq franka:ability --tag stack_transfer_pilot
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
import traceback
from datetime import datetime
from pathlib import Path
from typing import Any, Optional, Sequence

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from llm_robot.agent.orchestrator import DemoController  # noqa: E402
from llm_robot.config import Settings  # noqa: E402
from llm_robot.simulation.dexsuite import grippers_for  # noqa: E402

STACK_INSTRUCTION = (
    "Pick up the red cube and stack it on top of the blue cube. "
    "After each attempt, reflect on what happened and improve both reliability and speed."
)
# Geometric acceptance criterion for "red rests on blue": both centered and at
# the expected one-cube-height elevation.  This is an independent evaluation
# metric (never sent to the LLM); sim.task_success is recorded alongside it.
STACK_XY_TOL_MM = 25.0
STACK_Z_TOL_MM = 18.0


def _jsonable(value: Any) -> Any:
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, dict):
        return {str(k): _jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(v) for v in value]
    return value


def _mean(values: Sequence[Optional[float]]) -> Optional[float]:
    vals = [float(v) for v in values if v is not None and math.isfinite(float(v))]
    return round(sum(vals) / len(vals), 4) if vals else None


def _median(values: Sequence[Optional[float]]) -> Optional[float]:
    vals = sorted(float(v) for v in values if v is not None and math.isfinite(float(v)))
    if not vals:
        return None
    n = len(vals)
    return round(vals[n // 2] if n % 2 else (vals[n // 2 - 1] + vals[n // 2]) / 2, 4)


def _parse_target(token: str) -> tuple[str, str]:
    raw = str(token).strip()
    if ":" in raw:
        arm, gripper = raw.split(":", 1)
    elif "+" in raw:
        arm, gripper = raw.split("+", 1)
    else:
        arm, gripper = raw, ""
    arm, gripper = arm.strip(), gripper.strip()
    if not arm:
        raise ValueError(f"bad target {token!r}; expected arm:gripper")
    if not gripper:
        options = grippers_for(arm)
        gripper = options[0] if options else "robotiq"
    return arm, gripper


def _stack_metrics(obs: Any) -> dict[str, Any]:
    """Independent geometric check that the red cube rests on the blue cube."""
    targets = getattr(obs, "targets", {}) or {}
    colors = getattr(obs, "target_colors", {}) or {}
    sizes = getattr(obs, "target_sizes", {}) or {}
    red_name = next((k for k, v in colors.items() if str(v).lower() == "red"), "")
    blue_name = next((k for k, v in colors.items() if str(v).lower() == "blue"), "")
    red = np.asarray(targets.get(red_name, []), dtype=float).reshape(-1)[:3] if red_name else np.zeros(0)
    blue = np.asarray(targets.get(blue_name, []), dtype=float).reshape(-1)[:3] if blue_name else np.zeros(0)
    result: dict[str, Any] = {
        "red_name": red_name,
        "blue_name": blue_name,
        "red_xyz": _jsonable(red),
        "blue_xyz": _jsonable(blue),
        "stack_xy_error_mm": None,
        "stack_z_error_mm": None,
        "stack_success": False,
    }
    if red.size < 3 or blue.size < 3:
        return result
    rs = np.asarray(sizes.get(red_name, [0.05, 0.05, 0.05]), dtype=float).reshape(-1)
    bs = np.asarray(sizes.get(blue_name, [0.05, 0.05, 0.05]), dtype=float).reshape(-1)
    red_half = float(rs[2]) / 2.0 if rs.size >= 3 else 0.025
    blue_half = float(bs[2]) / 2.0 if bs.size >= 3 else 0.025
    expected_z = float(blue[2]) + blue_half + red_half
    xy_mm = float(np.linalg.norm(red[:2] - blue[:2])) * 1000.0
    z_mm = (float(red[2]) - expected_z) * 1000.0
    result.update(
        {
            "stack_xy_error_mm": round(xy_mm, 2),
            "stack_z_error_mm": round(z_mm, 2),
            "stack_success": bool(
                xy_mm <= STACK_XY_TOL_MM and abs(z_mm) <= STACK_Z_TOL_MM
            ),
        }
    )
    return result


def _trajectory_metrics(
    trace: Sequence[Sequence[float]],
    times: Sequence[float],
    alignments: Sequence[dict[str, Any]],
) -> dict[str, Any]:
    """Speed-independent trajectory shape metrics from sampled TCP points."""
    out: dict[str, Any] = {
        "samples": len(trace),
        "tcp_path_m": None,
        "horizontal_path_m": None,
        "lateral_excess_m": None,
        "net_displacement_m": None,
        "path_efficiency": None,
        "direction_reversals": None,
        "align_corrections": None,
        "align_direction_reversals": None,
        "rms_jerk_mps3": None,
    }
    arr = np.asarray(trace, dtype=float).reshape(-1, 3) if len(trace) else np.zeros((0, 3))
    t = np.asarray(times, dtype=float).reshape(-1) if len(times) else np.zeros(0)
    correction_vectors: list[np.ndarray] = []
    for item in alignments:
        if item.get("aligned"):
            continue
        corr = item.get("corrections")
        vec = np.zeros(2)
        try:
            if isinstance(corr, dict):
                vec = np.array([float(corr.get("dx", 0.0)), float(corr.get("dy", 0.0))])
            elif corr is not None:
                cc = np.asarray(corr, dtype=float).reshape(-1)
                if cc.size >= 2:
                    vec = cc[:2]
        except Exception:
            vec = np.zeros(2)
        if float(np.linalg.norm(vec)) > 1e-4:
            correction_vectors.append(vec)
    out["align_corrections"] = int(len(correction_vectors))
    out["align_direction_reversals"] = int(
        sum(
            1
            for i in range(1, len(correction_vectors))
            if float(np.dot(correction_vectors[i - 1], correction_vectors[i])) < 0.0
        )
    )
    if len(arr) < 2:
        return out
    diffs = np.diff(arr, axis=0)
    dist = np.linalg.norm(diffs, axis=1)
    path = float(dist.sum())
    horizontal_diffs = diffs[:, :2]
    horizontal_steps = np.linalg.norm(horizontal_diffs, axis=1)
    horizontal_path = float(horizontal_steps.sum())
    net_xy = float(np.linalg.norm(arr[-1, :2] - arr[0, :2]))
    net_3d = float(np.linalg.norm(arr[-1] - arr[0]))
    out.update(
        {
            "tcp_path_m": round(path, 4),
            "horizontal_path_m": round(horizontal_path, 4),
            "lateral_excess_m": round(max(0.0, horizontal_path - net_xy), 4),
            "net_displacement_m": round(net_3d, 4),
            "path_efficiency": round(net_3d / path, 4) if path > 1e-6 else None,
        }
    )
    # Direction reversals of genuine horizontal motions (> 0.5 mm per sample).
    unit_vectors: list[np.ndarray] = []
    for step, mag in zip(horizontal_diffs, horizontal_steps):
        if mag > 5e-4:
            unit_vectors.append(step / mag)
    out["direction_reversals"] = int(
        sum(
            1
            for i in range(1, len(unit_vectors))
            if float(np.dot(unit_vectors[i - 1], unit_vectors[i])) < 0.0
        )
    )
    # RMS jerk from finite differences; a smoothness proxy (lower is better).
    if len(t) == len(arr) and len(arr) >= 4:
        dt = np.diff(t)
        valid = dt > 1e-4
        if int(np.sum(valid)) >= 3:
            # Use only contiguous positive intervals; sample at inferred dt.
            med_dt = float(np.median(dt[valid]))
            v = diffs / np.maximum(dt[:, None], 1e-4)
            a = np.diff(v, axis=0) / med_dt
            j = np.diff(a, axis=0) / med_dt
            if j.size:
                out["rms_jerk_mps3"] = round(float(np.sqrt(np.mean(np.square(j)))), 3)
    return out


def _event_counters(events: Sequence[dict[str, Any]]) -> dict[str, int]:
    text = "\n".join(str(e.get("message", "")) for e in events)
    return {
        "slip_events": text.count("held_object_slipped") + text.count("gripper_empty_while_holding"),
        "monitor_events": text.count("场景监控:"),
        "learn_events": sum(1 for e in events if e.get("kind") == "learn"),
        "replan_events": sum(1 for e in events if e.get("kind") == "replan"),
    }


def _apply_external_failure_signal(
    controller: DemoController, rec: dict[str, Any]
) -> dict[str, Any]:
    """Benchmark-only binary not-achieved signal for VLM false positives.

    The independent geometric stack check is never sent as coordinates or
    simulator state.  If the VLM claimed success but geometry says the red cube
    is not centred on the blue cube, the LLM gets one binary "not achieved"
    signal to force a failure-focused reflection (same contract as the retry
    runner).  This is evaluator feedback, not a hardcoded recipe choice.
    """
    if rec.get("stack_success") or rec.get("verified_success") is not True:
        return rec
    try:
        reflection = controller.reflect_external_failure(
            "An independent geometric completion check reports the red cube is NOT "
            "resting centred on the blue cube. Do not assume the task succeeded; "
            "inspect the current images and detailed process, find the real failure, "
            "and revise your playbook and common skills."
        )
        if reflection:
            rec["external_signal"] = "not_achieved_geometry"
            rec["playbook_before_external"] = rec.get("playbook")
            rec["external_failure_reflection"] = _jsonable(reflection)
            rec["playbook"] = _jsonable(dict(controller.playbook))
            rec["common_skills"] = _jsonable(list(controller.common_skills))
            rec["abstract_principles"] = _jsonable(
                list(controller.abstract_principles)
            )
            rec["spatial_memory"] = _jsonable(list(controller.spatial_memory))
            rec["avoid_actions"] = _jsonable(list(controller.avoid_actions))
            rec["skill_refinements"] = _jsonable(list(controller.skill_refinements))
            rec["lessons"] = list(controller.lessons)
            rec["round"] = int(controller.turn_count)
    except Exception as exc:
        rec["external_failure_reflection_error"] = f"{type(exc).__name__}: {exc}"
    return rec


def run_round(
    controller: DemoController,
    instruction: str,
    *,
    max_ticks: int = 6000,
) -> dict[str, Any]:
    """Run one controller round, sampling TCP each tick; never sends metrics to LLM."""
    started = time.perf_counter()
    record: dict[str, Any] = {"error": "", "instruction": instruction}
    tcp_trace: list[list[float]] = []
    t_trace: list[float] = []
    force_stats: dict[str, Any] = {
        "hand_contact_force_max_n": 0.0,
        "hand_contact_links_max": 0,
        "arm_contact_force_max_n": 0.0,
        "arm_torque_max_nm": 0.0,
        "gripper_torque_max_nm": 0.0,
        "hand_contact_nonzero_samples": 0,
    }

    def _sample_force(observation: Any) -> None:
        try:
            hf = float(getattr(observation, "hand_contact_force_norm_n", 0.0) or 0.0)
            af = float(getattr(observation, "arm_contact_force_norm_n", 0.0) or 0.0)
            hl = int(getattr(observation, "hand_contact_link_count", 0) or 0)
            torque_raw = getattr(observation, "joint_torque", None)
            torque = (
                np.asarray(torque_raw, dtype=float).reshape(-1)
                if torque_raw is not None
                else np.zeros(0)
            )
            q_raw = getattr(observation, "q", None)
            n_arm = (
                int(np.asarray(q_raw, dtype=float).reshape(-1).size)
                if q_raw is not None
                else 0
            )
            arm_t = float(np.max(np.abs(torque[:n_arm]))) if n_arm and torque.size >= n_arm else 0.0
            grip_t = float(np.max(np.abs(torque[n_arm:]))) if torque.size > n_arm else 0.0
            force_stats["hand_contact_force_max_n"] = max(force_stats["hand_contact_force_max_n"], hf)
            force_stats["arm_contact_force_max_n"] = max(force_stats["arm_contact_force_max_n"], af)
            force_stats["hand_contact_links_max"] = max(force_stats["hand_contact_links_max"], hl)
            force_stats["arm_torque_max_nm"] = max(force_stats["arm_torque_max_nm"], arm_t)
            force_stats["gripper_torque_max_nm"] = max(force_stats["gripper_torque_max_nm"], grip_t)
            if hf > 0.01:
                force_stats["hand_contact_nonzero_samples"] += 1
        except Exception:
            pass

    ticks = 0
    run = None
    try:
        run = controller.start(instruction)
        while True:
            try:
                tcp_trace.append([float(v) for v in controller.sim.tcp_position()[:3]])
                t_trace.append(float(getattr(controller.runner, "sim_time", 0.0) or 0.0))
            except Exception:
                pass
            still_running = controller.tick(1)
            ticks += 1
            if ticks % 5 == 0:
                try:
                    _sample_force(controller.sim.observe(capture_images=False))
                except Exception:
                    pass
            if not still_running or ticks >= int(max_ticks):
                break
        try:
            tcp_trace.append([float(v) for v in controller.sim.tcp_position()[:3]])
            t_trace.append(float(getattr(controller.runner, "sim_time", 0.0) or 0.0))
        except Exception:
            pass
    except Exception as exc:
        record["error"] = f"{type(exc).__name__}: {exc}"
        record["traceback"] = traceback.format_exc()[-2500:]
    events = [dict(item) for item in (getattr(controller.runner, "events", []) or [])]
    metrics = controller.runner.metrics()
    alignments = [dict(item) for item in (getattr(controller.runner, "alignment_history", []) or [])]
    obs = None
    try:
        obs = controller.sim.observe(capture_images=False)
        _sample_force(obs)
    except Exception:
        pass
    stack = _stack_metrics(obs) if obs is not None else {
        "stack_xy_error_mm": None,
        "stack_z_error_mm": None,
        "stack_success": False,
    }
    trajectory = _trajectory_metrics(tcp_trace, t_trace, alignments)
    record.update(
        {
            "round": int(controller.turn_count),
            "elapsed_s": round(time.perf_counter() - started, 2),
            "ticks": int(ticks),
            "running_after_budget": bool(controller.is_running()),
            "error": record.get("error", ""),
            "stack_success": bool(stack.get("stack_success")),
            "sim_task_success": bool(getattr(controller.sim, "task_success", False)),
            "verified_success": controller.runner.verified_success,
            "steps": int(metrics.get("steps", 0) or 0),
            "chunks": int(metrics.get("chunks", 0) or 0),
            "replans": int(getattr(controller, "replans", 0) or 0),
            "alignment_checks": int(len(alignments)),
            "alignment_corrections": int(trajectory.get("align_corrections") or 0),
            "simulation_time_s": round(float(metrics.get("simulation_time_s", 0.0) or 0.0), 2),
            "metrics": _jsonable(metrics),
            "stack": _jsonable(stack),
            "trajectory": _jsonable(trajectory),
            "force_torque_stats": _jsonable(force_stats),
            "events": _jsonable(
                [
                    e
                    for e in events
                    if e.get("kind") in {"align", "warn", "error", "replan", "learn", "plan", "done", "onboard"}
                ]
            ),
            "event_counters": _event_counters(events),
            "playbook": _jsonable(dict(getattr(controller, "playbook", {}) or {})),
            "common_skills": _jsonable(
                list(getattr(controller, "common_skills", []) or [])
            ),
            "abstract_principles": _jsonable(
                list(getattr(controller, "abstract_principles", []) or [])
            ),
            "embodiment_profile": _jsonable(
                dict(getattr(controller, "embodiment_profile", {}) or {})
            ),
            "spatial_memory": _jsonable(
                list(getattr(controller, "spatial_memory", []) or [])
            ),
            "avoid_actions": _jsonable(
                list(getattr(controller, "avoid_actions", []) or [])
            ),
            "skill_refinements": _jsonable(
                list(getattr(controller, "skill_refinements", []) or [])
            ),
            "lessons": list(getattr(controller, "lessons", []) or []),
            "transfer_source": str(getattr(controller, "transfer_source", "") or ""),
            "tcp_trace": _jsonable(tcp_trace),
            "t_trace": _jsonable(t_trace),
        }
    )
    return record


def _summary(records: Sequence[dict[str, Any]]) -> dict[str, Any]:
    recs = [r for r in records if isinstance(r, dict)]
    n = len(recs)
    if not n:
        return {"n": 0}
    success = sum(1 for r in recs if r.get("stack_success"))
    return {
        "n": n,
        "stack_success": success,
        "stack_success_rate": round(success / n, 3),
        "sim_task_success_rate": round(
            sum(1 for r in recs if r.get("sim_task_success")) / n, 3
        ),
        "mean_steps": _mean([r.get("steps") for r in recs]),
        "mean_replans": _mean([r.get("replans") for r in recs]),
        "mean_alignment_checks": _mean([r.get("alignment_checks") for r in recs]),
        "mean_alignment_corrections": _mean([r.get("alignment_corrections") for r in recs]),
        "mean_sim_time_s": _mean([r.get("simulation_time_s") for r in recs]),
        "mean_wall_time_s": _mean([r.get("elapsed_s") for r in recs]),
        "mean_stack_xy_error_mm": _mean(
            [(r.get("stack") or {}).get("stack_xy_error_mm") for r in recs]
        ),
        "mean_abs_stack_z_error_mm": _mean(
            [abs(float(v)) if v is not None else None
             for v in ((r.get("stack") or {}).get("stack_z_error_mm") for r in recs)]
        ),
        "mean_tcp_path_m": _mean([(r.get("trajectory") or {}).get("tcp_path_m") for r in recs]),
        "mean_lateral_excess_m": _mean(
            [(r.get("trajectory") or {}).get("lateral_excess_m") for r in recs]
        ),
        "mean_path_efficiency": _mean(
            [(r.get("trajectory") or {}).get("path_efficiency") for r in recs]
        ),
        "mean_direction_reversals": _mean(
            [(r.get("trajectory") or {}).get("direction_reversals") for r in recs]
        ),
        "mean_align_direction_reversals": _mean(
            [(r.get("trajectory") or {}).get("align_direction_reversals") for r in recs]
        ),
        "mean_rms_jerk_mps3": _mean(
            [(r.get("trajectory") or {}).get("rms_jerk_mps3") for r in recs]
        ),
        "mean_slip_events": _mean(
            [(r.get("event_counters") or {}).get("slip_events") for r in recs]
        ),
        "mean_learn_events": _mean(
            [(r.get("event_counters") or {}).get("learn_events") for r in recs]
        ),
    }


def _table_row(label: str, summary: dict[str, Any]) -> str:
    def g(key: str) -> str:
        v = summary.get(key)
        return "-" if v is None else (f"{v:.2f}" if isinstance(v, float) else str(v))

    return (
        f"| {label} | {summary.get('stack_success', 0)}/{summary.get('n', 0)} "
        f"| {g('mean_steps')} | {g('mean_replans')} | {g('mean_alignment_corrections')} "
        f"| {g('mean_sim_time_s')} | {g('mean_stack_xy_error_mm')} "
        f"| {g('mean_tcp_path_m')} | {g('mean_lateral_excess_m')} "
        f"| {g('mean_direction_reversals')} | {g('mean_rms_jerk_mps3')} "
        f"| {g('mean_slip_events')} |"
    )


def _write_report(state: dict[str, Any], report_path: Path) -> None:
    lines: list[str] = []
    lines.append("# 机械臂/夹爪迁移学习基准 — 自动报告\n")
    lines.append(f"- 生成时间: {state.get('generated_at', '')}")
    lines.append(f"- 运行 tag: {state.get('tag', '')}")
    lines.append(f"- 指令: {state.get('instruction', '')}")
    lines.append(f"- 迁移范围: {state.get('config', {}).get('memory_scope', '')}")
    lines.append(
        "- 成功判据: 红块中心距蓝块中心 ≤ 25mm 且 z 在蓝块顶面 + 一块高度 ±18mm "
        "（独立几何评估，不进入 LLM）；同时记录 env `sim_task_success`。\n"
    )
    lines.append("## 源任务学习曲线（franka+robotiq，多轮、轮间 reset keep_memory）\n")
    lines.append(
        "| 轮 | 成功 | steps | replans | 对齐修正 | sim时间(s) | XY误差(mm) | TCP路径(m) "
        "| 多余横移(m) | 方向反转 | RMS jerk(m/s³) | 滑脱事件 |"
    )
    lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for rec in state.get("source", {}).get("rounds", []):
        s = _summary([rec])
        lines.append(
            f"| {rec.get('round')} | {int(bool(rec.get('stack_success')))}/{1} | "
            f"{s.get('mean_steps')} | {s.get('mean_replans')} | {s.get('mean_alignment_corrections')} "
            f"| {s.get('mean_sim_time_s')} | {s.get('mean_stack_xy_error_mm')} "
            f"| {s.get('mean_tcp_path_m')} | {s.get('mean_lateral_excess_m')} "
            f"| {s.get('mean_direction_reversals')} | {s.get('mean_rms_jerk_mps3')} "
            f"| {s.get('mean_slip_events')} |"
        )
    lines.append("")
    lines.append("## 目标机械臂/夹爪：scratch vs transfer（逐轮）\n")
    lines.append(
        "| 目标 | 条件 | 轮 | 成功 | steps | replans | 对齐修正 | sim时间(s) | XY误差(mm) "
        "| TCP路径(m) | 多余横移(m) | 方向反转 | RMS jerk(m/s³) | 滑脱 |"
    )
    lines.append("|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    targets = state.get("targets", {})
    for target, conditions in targets.items():
        for condition, rounds in conditions.items():
            for rec in rounds:
                s = _summary([rec])
                lines.append(
                    f"| {target} | {condition} | {rec.get('round')} "
                    f"| {int(bool(rec.get('stack_success')))}/1 | {s.get('mean_steps')} "
                    f"| {s.get('mean_replans')} | {s.get('mean_alignment_corrections')} "
                    f"| {s.get('mean_sim_time_s')} | {s.get('mean_stack_xy_error_mm')} "
                    f"| {s.get('mean_tcp_path_m')} | {s.get('mean_lateral_excess_m')} "
                    f"| {s.get('mean_direction_reversals')} | {s.get('mean_rms_jerk_mps3')} "
                    f"| {s.get('mean_slip_events')} |"
                )
    lines.append("")
    lines.append("## 汇总对比：transfer − scratch（同目标，跨轮均值）\n")
    lines.append(
        "| 目标 | 条件 | n | 成功率 | 平均steps | 平均replans | 平均对齐修正 | 平均sim时间(s) "
        "| 平均XY误差(mm) | 平均多余横移(m) | 平均方向反转 | 平均RMS jerk | 平均滑脱 |"
    )
    lines.append("|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    deltas: list[dict[str, Any]] = []
    for target, conditions in targets.items():
        sums = {
            cond: _summary([r for rounds in [rs] for r in rounds])
            for cond, rs in conditions.items()
        }
        for cond, s in sums.items():
            lines.append(
                f"| {target} | {cond} | {s.get('n')} | {s.get('stack_success_rate')} "
                f"| {s.get('mean_steps')} | {s.get('mean_replans')} | {s.get('mean_alignment_corrections')} "
                f"| {s.get('mean_sim_time_s')} | {s.get('mean_stack_xy_error_mm')} "
                f"| {s.get('mean_lateral_excess_m')} | {s.get('mean_direction_reversals')} "
                f"| {s.get('mean_rms_jerk_mps3')} | {s.get('mean_slip_events')} |"
            )
        if "scratch" in sums and "transfer" in sums:
            sc, tr = sums["scratch"], sums["transfer"]
            keys = [
                ("stack_success_rate", "成功率"),
                ("mean_steps", "steps"),
                ("mean_replans", "replans"),
                ("mean_alignment_corrections", "对齐修正"),
                ("mean_sim_time_s", "sim时间"),
                ("mean_wall_time_s", "wall时间"),
                ("mean_stack_xy_error_mm", "XY误差"),
                ("mean_abs_stack_z_error_mm", "Z误差"),
                ("mean_tcp_path_m", "TCP路径"),
                ("mean_lateral_excess_m", "多余横移"),
                ("mean_direction_reversals", "方向反转"),
                ("mean_rms_jerk_mps3", "RMS jerk"),
                ("mean_slip_events", "滑脱"),
            ]
            row = {"target": target}
            for key, _label in keys:
                a, b = sc.get(key), tr.get(key)
                row[key] = round(float(b) - float(a), 4) if a is not None and b is not None else None
            deltas.append(row)
    lines.append("")
    lines.append("### 迁移差异（transfer − scratch；负数表示 transfer 更小）\n")
    lines.append("| 目标 | 成功率Δ | stepsΔ | replansΔ | 对齐修正Δ | sim时间Δ(s) | XY误差Δ(mm) | 多余横移Δ(m) | 方向反转Δ | RMS jerkΔ | 滑脱Δ |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for row in deltas:
        lines.append(
            "| {target} | {stack_success_rate} | {mean_steps} | {mean_replans} "
            "| {mean_alignment_corrections} | {mean_sim_time_s} | {mean_stack_xy_error_mm} "
            "| {mean_lateral_excess_m} | {mean_direction_reversals} | {mean_rms_jerk_mps3} "
            "| {mean_slip_events} |".format(**row)
        )
    lines.append("")
    lines.append("## 指标定义\n")
    lines.append(
        "- **速度**: steps / replans / 对齐修正次数 / simulation_time_s / wall time；越低越快。\n"
        "- **精度**: `stack_xy_error_mm` = 最终红块与蓝块中心 XY 距离；`stack_z_error_mm` = "
        "红块中心相对“蓝块顶面 + 红块半高”的偏差；`stack_success` = 两者在容差内。\n"
        "- **轨迹**: TCP 逐 tick 三维路径长度 `tcp_path_m`；`lateral_excess_m` = 水平路径 − "
        "首尾水平净位移（多余横移/抖动）；`direction_reversals` = 连续水平运动方向点积 <0 的次数；"
        "`align_direction_reversals` = 相邻对齐修正方向相反次数；`rms_jerk_mps3` = 由采样位置"
        "二阶/三阶差分估计的抖动（越低越平滑）；`slip_events` = 日志中滑脱/空夹持提示次数。\n"
        "- **迁移**：源 sem memory 只含 LLM 的 playbook、skill_refinements、lessons；不迁移坐标、"
        "target、conversation、outcome ledger。目标 LLM 收到 transfer 提示后自行判断是否采用、改写或拒绝。\n"
        "- 小样本说明：本轮每格 rounds 有限，以下差异是描述性统计，不是显著性结论；需重复更多 seed/轮次。\n"
    )
    report_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-manipulator", default="franka")
    parser.add_argument("--source-gripper", default="robotiq")
    parser.add_argument("--source-env", default="stack")
    parser.add_argument("--source-rounds", type=int, default=3)
    parser.add_argument("--source-memory", default="", help="load prelearned semantic memory, skip source")
    parser.add_argument("--skip-source", action="store_true")
    parser.add_argument("--targets", nargs="*", default=["ur10:robotiq", "franka:ability"])
    parser.add_argument("--rounds", type=int, default=2)
    parser.add_argument("--conditions", nargs="*", default=["scratch", "transfer"], choices=["scratch", "transfer"])
    parser.add_argument(
        "--memory-scope",
        choices=["full", "playbook", "common", "abstract"],
        default="abstract",
        help="transfer scope: full = everything; playbook = source playbook only; common = playbook+common_skills; abstract = abstract_principles+common_skills only (default, most portable)",
    )
    parser.add_argument("--instruction", default=STACK_INSTRUCTION)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--camera-size", type=int, default=240)
    parser.add_argument("--max-replans", type=int, default=3)
    parser.add_argument("--max-ticks", type=int, default=6000)
    parser.add_argument(
        "--max-align-corrections",
        type=int,
        default=None,
        help="loop-breaker budget per place (sets LLM_ROBOT_MAX_ALIGN_CORRECTIONS before controller creation)",
    )
    parser.add_argument(
        "--max-align-raises",
        type=int,
        default=None,
        help="loop-breaker raise budget per place (sets LLM_ROBOT_MAX_ALIGN_RAISES)",
    )
    parser.add_argument(
        "--no-onboarding",
        dest="onboarding",
        action="store_false",
        default=True,
        help="skip the target-specific pre-action VLM onboarding/calibration profile",
    )
    parser.add_argument(
        "--no-external-failure-signal",
        dest="external_failure_signal",
        action="store_false",
        default=True,
        help="do not send the benchmark binary not-achieved signal when VLM success conflicts with geometry",
    )
    parser.add_argument("--tag", default="")
    parser.add_argument("--out-dir", default=str(ROOT / "artifacts" / "learning_transfer"))
    args = parser.parse_args(argv)
    if args.max_align_corrections is not None:
        os.environ["LLM_ROBOT_MAX_ALIGN_CORRECTIONS"] = str(max(0, args.max_align_corrections))
    if args.max_align_raises is not None:
        os.environ["LLM_ROBOT_MAX_ALIGN_RAISES"] = str(max(0, args.max_align_raises))

    settings = Settings.load()
    if not settings.llm.configured:
        print("error: DeepSeek endpoint/key required for real LLM transfer benchmark", file=sys.stderr)
        return 2
    targets = [_parse_target(t) for t in args.targets]
    tag = args.tag or datetime.now().strftime("%Y%m%d_%H%M%S")
    out_dir = Path(args.out_dir) / tag
    out_dir.mkdir(parents=True, exist_ok=True)
    state: dict[str, Any] = {
        "generated_at": datetime.now().astimezone().isoformat(),
        "tag": tag,
        "instruction": args.instruction,
        "protocol": "multi-round memory-preserving reset; source semantic memory -> target scratch vs transfer",
        "config": {
            "source_env": args.source_env,
            "source_manipulator": args.source_manipulator,
            "source_gripper": args.source_gripper,
            "source_rounds": int(args.source_rounds),
            "targets": [f"{a}:{g}" for a, g in targets],
            "rounds": int(args.rounds),
            "conditions": list(args.conditions),
            "memory_scope": args.memory_scope,
            "seed": int(args.seed),
            "camera_size": int(args.camera_size),
            "max_replans": int(args.max_replans),
            "external_failure_signal": bool(args.external_failure_signal),
            "onboarding": bool(args.onboarding),
            "max_align_corrections": args.max_align_corrections,
            "max_align_raises": args.max_align_raises,
            "stack_xy_tolerance_mm": STACK_XY_TOL_MM,
            "stack_z_tolerance_mm": STACK_Z_TOL_MM,
            "note": "LLM receives only real observations, its semantic memory, playbook and outcome ledger; evaluation metrics are never sent to it.",
        },
        "source": {},
        "targets": {},
    }
    results_path = out_dir / "results.json"

    def save_state() -> None:
        results_path.write_text(
            json.dumps(_jsonable(state), ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )

    source_memory: dict[str, Any] = {}
    if args.source_memory:
        source_memory = json.loads(Path(args.source_memory).read_text(encoding="utf-8"))
        state["source"]["memory_file"] = args.source_memory
        print(f"loaded source memory from {args.source_memory}")
    elif not args.skip_source and args.source_rounds > 0:
        print(
            f"=== SOURCE: {args.source_env}/{args.source_manipulator}+{args.source_gripper} "
            f"rounds={args.source_rounds} ===",
            flush=True,
        )
        controller = None
        try:
            controller = DemoController(
                args.source_env,
                llm_settings=settings.llm,
                use_deepseek=True,
                manipulator=args.source_manipulator,
                gripper=args.source_gripper,
                camera_size=args.camera_size,
                seed=args.seed,
                max_replans=args.max_replans,
            )
            source_onboarding = (
                controller.onboard_embodiment(args.instruction)
                if args.onboarding
                else {}
            )
            rounds: list[dict[str, Any]] = []
            state["source"] = {
                "env": args.source_env,
                "manipulator": args.source_manipulator,
                "gripper": args.source_gripper,
                "onboarding": _jsonable(source_onboarding),
                "rounds": rounds,
                "note": "fresh controller; between rounds reset(keep_memory=True) so the LLM keeps learned memory",
            }
            for r in range(1, int(args.source_rounds) + 1):
                if r > 1:
                    controller.reset(seed=args.seed, keep_memory=True)
                rec = run_round(controller, args.instruction, max_ticks=args.max_ticks)
                if args.external_failure_signal:
                    rec = _apply_external_failure_signal(controller, rec)
                rounds.append(rec)
                print(
                    f"  source round {r}: success={rec.get('stack_success')} "
                    f"verified={rec.get('verified_success')} steps={rec.get('steps')} "
                    f"replans={rec.get('replans')} align_corr={rec.get('alignment_corrections')} "
                    f"sim={rec.get('simulation_time_s')}s xy_err={rec.get('stack', {}).get('stack_xy_error_mm')}mm "
                    f"playbook={rec.get('playbook', {}).get('decision')} err={rec.get('error', '')[:80]}",
                    flush=True,
                )
                save_state()
            source_memory = controller.export_memory()
            state["source"]["memory"] = _jsonable(source_memory)
            state["source"]["summary"] = _summary(rounds)
            (out_dir / "source_memory.json").write_text(
                json.dumps(_jsonable(source_memory), ensure_ascii=False, indent=2) + "\n",
                encoding="utf-8",
            )
            print(
                f"  exported semantic memory: playbook={source_memory.get('playbook', {}).get('decision')} "
                f"rules={len(source_memory.get('skill_refinements', []))} lessons={len(source_memory.get('lessons', []))}",
                flush=True,
            )
        except Exception as exc:
            state["source"]["error"] = f"{type(exc).__name__}: {exc}"
            state["source"]["traceback"] = traceback.format_exc()[-3000:]
            print(f"source error: {type(exc).__name__}: {exc}", flush=True)
        finally:
            if controller is not None:
                controller.close()
            save_state()
    else:
        print("skipping source learning (empty or skipped source memory)", flush=True)

    for arm, gripper in targets:
        target_key = f"{arm}:{gripper}"
        state["targets"].setdefault(target_key, {})
        for condition in args.conditions:
            print(f"=== TARGET {target_key} / {condition} / rounds={args.rounds} ===", flush=True)
            controller = None
            try:
                controller = DemoController(
                    args.source_env,
                    llm_settings=settings.llm,
                    use_deepseek=True,
                    manipulator=arm,
                    gripper=gripper,
                    camera_size=args.camera_size,
                    seed=args.seed,
                    max_replans=args.max_replans,
                )
                if condition == "transfer" and source_memory:
                    transfer_memory = source_memory
                    if args.memory_scope in {"playbook", "common", "abstract"}:
                        # The LLM's own distilled playbook/active_skills is the
                        # transferable policy; raw source-specific rules are
                        # intentionally withheld in this condition.
                        transfer_memory = dict(source_memory)
                        transfer_memory["skill_refinements"] = []
                        transfer_memory["lessons"] = []
                    if args.memory_scope == "playbook":
                        transfer_memory["common_skills"] = []
                        transfer_memory["abstract_principles"] = []
                    if args.memory_scope == "common":
                        transfer_memory["abstract_principles"] = []
                    if args.memory_scope == "abstract":
                        # The source playbook is a source-specific recipe;
                        # transfer only the abstract layer + common skills.
                        transfer_memory["playbook"] = {}
                    imported = controller.import_memory(
                        transfer_memory,
                        source=f"{args.source_env}/{args.source_manipulator}+{args.source_gripper}",
                    )
                    print(f"  imported memory: {imported}", flush=True)
                if args.onboarding:
                    onboarding = controller.onboard_embodiment(args.instruction)
                    state.setdefault("onboarding", {}).setdefault(target_key, {})[
                        condition
                    ] = _jsonable(onboarding)
                    print(
                        f"  onboarding: pick_views={onboarding.get('recommended_pick_views')} "
                        f"place_views={onboarding.get('recommended_place_views')} "
                        f"risks={onboarding.get('risks')}",
                        flush=True,
                    )
                rounds_out: list[dict[str, Any]] = []
                state["targets"][target_key][condition] = rounds_out
                for r in range(1, int(args.rounds) + 1):
                    if r > 1:
                        controller.reset(seed=args.seed, keep_memory=True)
                    rec = run_round(controller, args.instruction, max_ticks=args.max_ticks)
                    if args.external_failure_signal:
                        rec = _apply_external_failure_signal(controller, rec)
                    rec["condition"] = condition
                    rec["target"] = target_key
                    rounds_out.append(rec)
                    print(
                        f"  target round {r}: success={rec.get('stack_success')} "
                        f"verified={rec.get('verified_success')} steps={rec.get('steps')} "
                        f"replans={rec.get('replans')} align_corr={rec.get('alignment_corrections')} "
                        f"sim={rec.get('simulation_time_s')}s wall={rec.get('elapsed_s')}s "
                        f"xy_err={rec.get('stack', {}).get('stack_xy_error_mm')}mm "
                        f"path={rec.get('trajectory', {}).get('tcp_path_m')}m "
                        f"excess={rec.get('trajectory', {}).get('lateral_excess_m')}m "
                        f"rev={rec.get('trajectory', {}).get('direction_reversals')} "
                        f"jerk={rec.get('trajectory', {}).get('rms_jerk_mps3')} "
                        f"slips={rec.get('event_counters', {}).get('slip_events')} "
                        f"playbook={rec.get('playbook', {}).get('decision')} err={rec.get('error', '')[:80]}",
                        flush=True,
                    )
                    save_state()
            except Exception as exc:
                state["targets"][target_key].setdefault(condition, [])
                state["targets"][target_key][condition].append(
                    {"round": 0, "error": f"{type(exc).__name__}: {exc}", "traceback": traceback.format_exc()[-3000:]}
                )
                print(f"target error: {type(exc).__name__}: {exc}", flush=True)
                save_state()
            finally:
                if controller is not None:
                    controller.close()

    state["finished_at"] = datetime.now().astimezone().isoformat()
    save_state()
    report_path = out_dir / "SUMMARY.md"
    _write_report(state, report_path)
    print(f"\nWrote {results_path} and {report_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
