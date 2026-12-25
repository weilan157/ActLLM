"""Decoupled slow/fast runtime: async stage-1 planning, async chunk inference, 100 Hz control."""

from __future__ import annotations

import queue
import threading
import time
from dataclasses import dataclass, field
from typing import Any, Optional

import numpy as np
import torch

from ..motion_policy.base import ExecutionMode, build_motion_policy, resolve_execution_mode
from ..models.action_expert import FlowActionExpert
from ..models.action_types import ActionChunk
from ..config import RobotSettings
from ..planning.planner import PlanStep, Stage1Plan
from ..simulation.planar_arm import Observation, SimArm
from .skills import SkillExecution


@dataclass
class StepOutcome:
    step: dict[str, Any]
    success: bool
    duration_s: float
    ticks: int
    fallback: bool = False
    chunks_used: int = 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "step": self.step,
            "success": self.success,
            "duration_s": self.duration_s,
            "ticks": self.ticks,
            "fallback": self.fallback,
            "chunks_used": self.chunks_used,
        }


@dataclass
class RuntimeResult:
    instruction: str
    plan: Stage1Plan
    outcomes: list[StepOutcome] = field(default_factory=list)
    ticks: int = 0
    chunk_requests: int = 0
    chunk_switches: int = 0
    underrun_ticks: int = 0
    max_tick_drift_ms: float = 0.0
    mean_chunk_inference_ms: float = 0.0
    max_chunk_inference_ms: float = 0.0
    max_command_step_rad: float = 0.0
    mean_command_step_rad: float = 0.0
    planning_wall_ms: float = 0.0
    simulation_time_s: float = 0.0
    trace: list[dict[str, float]] = field(default_factory=list)
    timing_mode: str = "offline-latency-model"

    @property
    def success(self) -> bool:
        return bool(self.outcomes) and all(outcome.success for outcome in self.outcomes)

    def metrics(self) -> dict[str, Any]:
        return {
            "success": self.success,
            "steps": len(self.outcomes),
            "steps_succeeded": sum(1 for outcome in self.outcomes if outcome.success),
            "ticks": self.ticks,
            "chunk_requests": self.chunk_requests,
            "chunk_switches": self.chunk_switches,
            "underrun_ticks": self.underrun_ticks,
            "underrun_rate": self.underrun_ticks / self.ticks if self.ticks else 0.0,
            "max_tick_drift_ms": self.max_tick_drift_ms,
            "mean_chunk_inference_ms": self.mean_chunk_inference_ms,
            "max_chunk_inference_ms": self.max_chunk_inference_ms,
            "max_command_step_rad": self.max_command_step_rad,
            "mean_command_step_rad": self.mean_command_step_rad,
            "planning_wall_ms": self.planning_wall_ms,
            "simulation_time_s": self.simulation_time_s,
            "timing_mode": self.timing_mode,
        }

    def to_dict(self) -> dict[str, Any]:
        return {
            "instruction": self.instruction,
            "plan": self.plan.to_dict(),
            "outcomes": [outcome.to_dict() for outcome in self.outcomes],
            "metrics": self.metrics(),
            "trace": [dict(row) for row in self.trace],
        }


class _ChunkInferenceWorker(threading.Thread):
    """System-1 worker: samples action chunks off the control loop."""

    def __init__(self, expert: FlowActionExpert, motion_policy: Any = None) -> None:
        super().__init__(daemon=True, name="system1-chunks")
        self.expert = expert
        self.motion_policy = motion_policy
        self._requests: "queue.Queue[Optional[dict[str, Any]]]" = queue.Queue()
        self._responses: "queue.Queue[tuple[int, ActionChunk]]" = queue.Queue()
        self._shutdown_event = threading.Event()

    def submit(self, state: dict[str, Any]) -> None:
        self._requests.put(state)

    def poll(self) -> Optional[tuple[int, ActionChunk]]:
        try:
            return self._responses.get_nowait()
        except queue.Empty:
            return None

    def shutdown(self) -> None:
        self._shutdown_event.set()
        self._requests.put(None)

    def run(self) -> None:
        torch.set_num_threads(1)
        while not self._shutdown_event.is_set():
            state = self._requests.get()
            if state is None:
                break
            started = time.perf_counter()
            chunk = self._sample_chunk(state)
            chunk.inference_ms = (time.perf_counter() - started) * 1000.0
            self._responses.put((int(state["request_id"]), chunk))

    def _sample_chunk(self, state: dict[str, Any]) -> ActionChunk:
        if self.motion_policy is not None:
            try:
                return self.motion_policy.propose(
                    state["q"],
                    state["qd"],
                    state["q_target"],
                    skill=state["skill"],
                )
            except Exception:
                pass
        return self.expert.sample(
            state["q"],
            state["qd"],
            state["q_target"],
            generator=state["generator"],
            skill=state["skill"],
        )


def _begin_skill(step: PlanStep, obs: Observation, arm: SimArm, settings: RobotSettings) -> SkillExecution:
    execution = SkillExecution(
        step=step,
        arm=arm,
        reach_tolerance=settings.reach_tolerance,
        home_tolerance=settings.home_tolerance_rad,
        max_duration_s=settings.max_skill_duration_s,
    )
    execution.begin(obs)
    if step.type == "wait":
        execution.max_duration_s = float(step.params.get("duration_s", 0.5)) + 0.5
    elif step.type == "grip":
        execution.max_duration_s = 1.5
    elif step.type == "stop":
        execution.max_duration_s = 1.0
    return execution


class RobotRuntime:
    """Slow System-2 planner + fast System-1 chunk executor at the control rate."""

    def __init__(
        self,
        arm: SimArm,
        expert: FlowActionExpert,
        planner: Any,
        robot_settings: RobotSettings,
        seed: int = 0,
        record_trace: bool = True,
        realtime: bool = False,
        motion_policy: Any = None,
        execution_mode: Optional[str] = None,
    ) -> None:
        self.arm = arm
        self.expert = expert
        self.planner = planner
        self.execution_mode = resolve_execution_mode(execution_mode, expert=expert)
        self.motion_policy = motion_policy
        if self.motion_policy is None and self.execution_mode is not ExecutionMode.EXPERT:
            try:
                self.motion_policy = build_motion_policy(
                    self.execution_mode,
                    expert=expert,
                    sim=arm,
                    dt=robot_settings.chunk_dt,
                    horizon=robot_settings.chunk_horizon,
                )
            except (ValueError, KeyError):
                self.execution_mode = ExecutionMode.LLM_IK
                self.motion_policy = build_motion_policy(
                    ExecutionMode.LLM_IK,
                    sim=arm,
                    dt=robot_settings.chunk_dt,
                    horizon=robot_settings.chunk_horizon,
                )
        self.settings = robot_settings
        self.seed = seed
        self.record_trace = record_trace
        self.realtime = realtime
        self.ticks_per_row = max(1, int(round(robot_settings.chunk_dt / robot_settings.control_dt)))
        self.ticks_per_chunk = self.ticks_per_row * robot_settings.chunk_horizon
        self._worker = _ChunkInferenceWorker(expert, self.motion_policy)
        self._worker.start()
        self._plan_requests: "queue.Queue[Optional[tuple[str, Observation]]]" = queue.Queue()
        self._plan_responses: "queue.Queue[Any]" = queue.Queue()
        self._planner_thread = threading.Thread(target=self._plan_loop, daemon=True, name="system2-planner")
        self._planner_thread.start()

    def close(self) -> None:
        self._worker.shutdown()
        self._plan_requests.put(None)
        self._planner_thread.join(timeout=1.0)
        self._worker.join(timeout=1.0)

    def _plan_loop(self) -> None:
        while True:
            item = self._plan_requests.get()
            if item is None:
                break
            instruction, obs = item
            started = time.perf_counter()
            try:
                plan = self.planner.plan(instruction, obs, [])
                plan.latency_ms = (time.perf_counter() - started) * 1000.0
            except Exception as exc:
                plan = exc
            self._plan_responses.put(plan)

    def _plan(self, instruction: str, obs: Observation) -> tuple[Stage1Plan, float]:
        self._plan_requests.put((instruction, obs))
        deadline = time.perf_counter() + 180.0
        while True:
            try:
                result = self._plan_responses.get(timeout=0.05)
            except queue.Empty:
                if time.perf_counter() > deadline:
                    raise TimeoutError("stage-1 planner did not respond")
                continue
            if isinstance(result, Exception):
                raise RuntimeError(f"stage-1 planning failed: {result}") from result
            assert isinstance(result, Stage1Plan)
            return result, float(result.latency_ms)

    def _sample_chunk_sync(
        self,
        obs: Observation,
        q_target: np.ndarray,
        generator: Any,
        skill: str,
    ) -> ActionChunk:
        """One chunk from the active motion policy (falls back to the expert)."""
        if self.motion_policy is not None:
            try:
                return self.motion_policy.propose(
                    obs.q, obs.qd, q_target, skill=skill, tcp=getattr(obs, "tcp", None)
                )
            except Exception:
                pass
        return self.expert.sample(
            obs.q, obs.qd, q_target, generator=generator, skill=skill
        )

    def run(self, instruction: str, max_simulation_s: float = 40.0, objects: Optional[list[dict[str, Any]]] = None) -> RuntimeResult:
        settings = self.settings
        arm = self.arm
        arm.clear_objects()
        if objects:
            for item in objects:
                arm.add_object(
                    str(item.get("name", "item")),
                    float(item["x"]),
                    float(item["y"]),
                    radius=float(item.get("radius", 0.022)),
                )
        elif getattr(arm, "default_objects", None):
            for item in arm.default_objects:
                arm.add_object(
                    str(item.get("name", "item")),
                    float(item["x"]),
                    float(item["y"]),
                    radius=float(item.get("radius", 0.022)),
                )
        arm.reset()
        obs = arm.observation()

        plan, planning_wall_ms = self._plan(instruction, obs)
        pending_steps: list[PlanStep] = list(plan.steps)
        next_step_index = 0

        active = _begin_skill(pending_steps[next_step_index], obs, arm, settings)
        next_step_index += 1

        generator = torch.Generator().manual_seed(self.seed)
        trace: list[dict[str, float]] = []
        outcomes: list[StepOutcome] = []
        command_steps: list[float] = []
        inference_samples: list[float] = []
        drifts: list[float] = []

        ticks = 0
        chunk_requests = 0
        chunk_switches = 0
        underrun_ticks = 0
        step_ticks = 0
        step_start_time = obs.time
        step_chunks = 0
        last_q_target = obs.q.copy()
        last_command = obs.q.copy()

        buffer: Optional[np.ndarray] = None
        cursor = 0
        next_buffer: Optional[np.ndarray] = None
        inflight = False
        next_request_id = 0
        min_acceptable_request_id = 0
        prefetch_window = min(self.ticks_per_chunk, max(self.ticks_per_row, 2))

        tick_dt = settings.control_dt
        alpha = settings.command_smoothing
        next_tick_wall = time.perf_counter()
        stop_plan = False

        while True:
            tick_wall = time.perf_counter()
            current = active

            if current.step.type == "stop":
                stop_plan = True

            if stop_plan:
                q_ref = obs.q.copy()
                gripper_cmd: Optional[float] = None
            else:
                last_q_target = current.q_reference
                gripper_cmd = current.gripper_command()

                buffer_ticks = self.ticks_per_chunk if buffer is None else buffer.shape[0] * self.ticks_per_row
                remaining = 0 if buffer is None else max(0, buffer_ticks - cursor)
                if remaining <= prefetch_window and not inflight and next_buffer is None:
                    chunk_requests += 1
                    if self.realtime:
                        request_id = next_request_id
                        next_request_id += 1
                        self._worker.submit(
                            {
                                "request_id": request_id,
                                "q": obs.q,
                                "qd": obs.qd,
                                "q_target": current.q_reference,
                                "generator": generator,
                                "skill": current.step.type,
                            }
                        )
                        inflight = True
                    else:
                        started = time.perf_counter()
                        chunk = self._sample_chunk_sync(
                            obs, current.q_reference, generator, str(current.step.type)
                        )
                        chunk.inference_ms = (time.perf_counter() - started) * 1000.0
                        inference_samples.append(chunk.inference_ms)
                        # Offline timing model: a slower-than-buffer chunk causes underrun ticks.
                        chunk_duration_ms = self.ticks_per_chunk * tick_dt * 1000.0
                        if chunk.inference_ms > chunk_duration_ms:
                            underrun_ticks += int(np.ceil((chunk.inference_ms - chunk_duration_ms) / (tick_dt * 1000.0)))
                        if buffer is None or remaining == 0:
                            buffer = chunk.positions.copy()
                            cursor = 0
                        else:
                            next_buffer = chunk.positions.copy()
                        chunk_switches += 1
                        step_chunks += 1

                if self.realtime and inflight:
                    # Discard chunks sampled for a previous skill before adopting a fresh one.
                    while True:
                        response = self._worker.poll()
                        if response is None:
                            break
                        response_id, chunk = response
                        if response_id < min_acceptable_request_id:
                            continue
                        inflight = False
                        inference_samples.append(chunk.inference_ms)
                        if buffer is None or remaining == 0:
                            buffer = chunk.positions.copy()
                            cursor = 0
                        else:
                            next_buffer = chunk.positions.copy()
                        chunk_switches += 1
                        step_chunks += 1
                        break

                buffer_ticks = self.ticks_per_chunk if buffer is None else buffer.shape[0] * self.ticks_per_row
                if buffer is None or cursor >= buffer_ticks:
                    if next_buffer is not None:
                        buffer = next_buffer
                        next_buffer = None
                        cursor = 0
                    else:
                        underrun_ticks += 1
                        buffer = None

                if buffer is not None:
                    offset = cursor % self.ticks_per_row
                    row = min(cursor // self.ticks_per_row, buffer.shape[0] - 1)
                    row_next = min(row + 1, buffer.shape[0] - 1)
                    frac = offset / float(self.ticks_per_row)
                    q_ref = (1.0 - frac) * buffer[row] + frac * buffer[row_next]
                    cursor += 1
                else:
                    q_ref = last_q_target

            q_cmd = (1.0 - alpha) * q_ref + alpha * last_command
            max_delta = settings.max_command_rate_rad_s * tick_dt
            delta = q_cmd - last_command
            if float(np.max(np.abs(delta))) > max_delta:
                q_cmd = last_command + np.clip(delta, -max_delta, max_delta)
            q_cmd = np.clip(q_cmd, arm.JOINT_LOW, arm.JOINT_HIGH)
            command_steps.append(float(np.max(np.abs(q_cmd - last_command))))
            last_command = q_cmd.copy()

            obs = arm.step(q_cmd, gripper_cmd)
            ticks += 1
            step_ticks += 1
            current.update(obs)

            if self.record_trace:
                trace.append(
                    {
                        "t": obs.time,
                        "x": float(obs.ee[0]),
                        "y": float(obs.ee[1]),
                        "q0": float(obs.q[0]),
                        "q1": float(obs.q[1]),
                        "q2": float(obs.q[2]),
                        "gripper": float(obs.gripper),
                        "cmd_step": command_steps[-1],
                        "objects": obs.objects,
                    }
                )

            if current.done:
                outcomes.append(
                    StepOutcome(
                        step=current.step.to_dict(),
                        success=current.succeeded(obs),
                        duration_s=obs.time - step_start_time,
                        ticks=step_ticks,
                        fallback=current.fallback,
                        chunks_used=step_chunks,
                    )
                )
                if stop_plan or next_step_index >= len(pending_steps):
                    break
                active = _begin_skill(pending_steps[next_step_index], obs, arm, settings)
                next_step_index += 1
                step_ticks = 0
                step_start_time = obs.time
                step_chunks = 0
                buffer = None
                next_buffer = None
                cursor = 0
                inflight = False
                min_acceptable_request_id = next_request_id
                continue

            if self.realtime:
                next_tick_wall += tick_dt
                remaining_wall = next_tick_wall - time.perf_counter()
                if remaining_wall > 0:
                    time.sleep(remaining_wall)
                else:
                    next_tick_wall = time.perf_counter()
                drifts.append(max(0.0, (time.perf_counter() - tick_wall - tick_dt) * 1000.0))

            if obs.time > max_simulation_s:
                outcomes.append(
                    StepOutcome(
                        step=current.step.to_dict(),
                        success=current.succeeded(obs),
                        duration_s=obs.time - step_start_time,
                        ticks=step_ticks,
                        fallback=True,
                        chunks_used=step_chunks,
                    )
                )
                break

        inference = np.asarray(inference_samples) if inference_samples else np.zeros(1)
        steps_arr = np.asarray(command_steps) if command_steps else np.zeros(1)
        return RuntimeResult(
            instruction=instruction,
            plan=plan,
            outcomes=outcomes,
            ticks=ticks,
            chunk_requests=chunk_requests,
            chunk_switches=chunk_switches,
            underrun_ticks=underrun_ticks,
            max_tick_drift_ms=float(np.max(drifts)) if drifts else 0.0,
            mean_chunk_inference_ms=float(np.mean(inference)),
            max_chunk_inference_ms=float(np.max(inference)),
            max_command_step_rad=float(np.max(steps_arr)),
            mean_command_step_rad=float(np.mean(steps_arr)),
            planning_wall_ms=float(planning_wall_ms),
            simulation_time_s=float(obs.time),
            trace=trace,
            timing_mode="realtime" if self.realtime else "offline-latency-model",
        )
