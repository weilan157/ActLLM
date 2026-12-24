"""Translates a validated plan step into joint-space targets and completion checks."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from ..planning.planner import PlanStep
from ..simulation.planar_arm import Observation, SimArm


@dataclass
class SkillExecution:
    """State machine for one plan step executed against the simulated arm."""

    step: PlanStep
    arm: SimArm
    tolerance_rad: float = 0.05
    reach_tolerance: float = 0.02
    home_tolerance: float = 0.08
    max_duration_s: float = 3.0
    q_start: np.ndarray = field(default_factory=lambda: np.zeros(3))
    q_reference: np.ndarray = field(default_factory=lambda: np.zeros(3))
    gripper_target: float = 0.0
    target_xy: np.ndarray | None = None
    started: bool = False
    start_time: float = 0.0
    done: bool = False
    fallback: bool = False

    def begin(self, obs: Observation) -> None:
        self.started = True
        self.start_time = obs.time
        self.q_start = obs.q.copy()
        self.q_reference = obs.q.copy()
        self.gripper_target = obs.gripper
        step_type = self.step.type

        if step_type == "reach":
            target = np.array([self.step.params["x"], self.step.params["y"]], dtype=float)
            self.target_xy = target
            try:
                self.q_reference = self.arm.inverse_kinematics(target, q_init=obs.q)
            except Exception:
                # Unreachable target: keep the current configuration and fail the step gracefully.
                self.fallback = True
                self.q_reference = obs.q.copy()
        elif step_type == "home":
            self.q_reference = self.arm.Q_HOME.copy()
        elif step_type == "grip":
            self.gripper_target = float(self.step.params["value"])
        elif step_type == "stop":
            self.q_reference = obs.q.copy()

    def update(self, obs: Observation) -> None:
        step_type = self.step.type
        if step_type == "reach":
            if obs.ee is not None and self.target_xy is not None:
                if float(np.linalg.norm(obs.ee - self.target_xy)) <= self.reach_tolerance:
                    self.done = True
        elif step_type == "home":
            if float(np.max(np.abs(obs.q - self.arm.Q_HOME))) <= self.home_tolerance:
                self.done = True
        elif step_type == "grip":
            if abs(obs.gripper - self.gripper_target) <= 0.05:
                self.done = True
        elif step_type == "stop":
            if float(np.max(np.abs(obs.qd))) <= 0.05:
                self.done = True
        elif step_type == "wait":
            if obs.time - self.start_time >= float(self.step.params.get("duration_s", 0.5)):
                self.done = True

        if not self.done and (obs.time - self.start_time) >= self.max_duration_s:
            self.done = True
            if step_type in {"reach", "home", "grip", "stop"}:
                self.fallback = True

    def gripper_command(self) -> float | None:
        if self.step.type == "grip":
            return float(self.step.params["value"])
        return None

    def succeeded(self, obs: Observation) -> bool:
        step_type = self.step.type
        if self.fallback:
            return False
        if step_type == "reach":
            return self.target_xy is not None and float(np.linalg.norm(obs.ee - self.target_xy)) <= self.reach_tolerance
        if step_type == "home":
            return float(np.max(np.abs(obs.q - self.arm.Q_HOME))) <= self.home_tolerance
        if step_type == "grip":
            return abs(obs.gripper - float(self.step.params["value"])) <= 0.05
        if step_type == "wait":
            return obs.time - self.start_time >= float(self.step.params.get("duration_s", 0.5))
        if step_type == "stop":
            return float(np.max(np.abs(obs.qd))) <= 0.1
        return False
