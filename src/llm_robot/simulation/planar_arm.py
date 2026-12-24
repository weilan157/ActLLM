"""A 3-DOF planar arm with PD dynamics, analytic kinematics and damped-least-squares IK.

This is the lightweight, dependency-free simulation backend used by the
System-2/System-1 benchmark suite and unit tests.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

import numpy as np


class KinematicsError(RuntimeError):
    """Raised when inverse kinematics cannot find a configuration for a pose."""


@dataclass
class SimObject:
    """A small planar scene-object marker placed at a task location."""

    name: str = "item"
    x: float = 0.0
    y: float = 0.0
    radius: float = 0.022
    init_x: float = 0.0
    init_y: float = 0.0

    def __post_init__(self) -> None:
        self.init_x = float(self.x)
        self.init_y = float(self.y)

    def reset(self) -> None:
        self.x = self.init_x
        self.y = self.init_y

    def to_dict(self) -> dict[str, float | str]:
        return {
            "name": self.name,
            "x": float(self.x),
            "y": float(self.y),
            "radius": float(self.radius),
            "init_x": float(self.init_x),
            "init_y": float(self.init_y),
        }


@dataclass
class Observation:
    q: np.ndarray
    qd: np.ndarray
    ee: np.ndarray
    gripper: float
    time: float
    objects: list[dict] = field(default_factory=list)


class SimArm:
    """Planar 3-link arm under a 100 Hz PD joint-position controller."""

    LINK_LENGTHS = np.array([0.30, 0.25, 0.20], dtype=float)
    JOINT_LOW = np.full(3, -2.6, dtype=float)
    JOINT_HIGH = np.full(3, 2.6, dtype=float)
    Q_HOME = np.array([0.35, -0.55, 0.30], dtype=float)

    def __init__(
        self,
        control_dt: float = 0.01,
        kp: float = 225.0,
        kd: float = 30.0,
        max_joint_speed: float = 4.0,
        gripper_rate: float = 4.0,
    ) -> None:
        self.control_dt = float(control_dt)
        self.kp = float(kp)
        self.kd = float(kd)
        self.max_joint_speed = float(max_joint_speed)
        self.gripper_rate = float(gripper_rate)
        self.q = self.Q_HOME.copy()
        self.qd = np.zeros(3, dtype=float)
        self.gripper = 0.0
        self.time = 0.0
        self.objects: list[SimObject] = []

    def add_object(self, name: str, x: float, y: float, radius: float = 0.022) -> SimObject:
        obj = SimObject(name=name, x=float(x), y=float(y), radius=float(radius))
        self.objects.append(obj)
        return obj

    def clear_objects(self) -> None:
        self.objects.clear()

    def reset(self, q: np.ndarray | None = None, gripper: float = 0.0) -> None:
        self.q = np.clip(self.Q_HOME if q is None else np.asarray(q, dtype=float), self.JOINT_LOW, self.JOINT_HIGH)
        self.qd = np.zeros(3, dtype=float)
        self.gripper = float(np.clip(gripper, 0.0, 1.0))
        self.time = 0.0
        for obj in self.objects:
            obj.reset()

    def forward_kinematics(self, q: np.ndarray | None = None) -> np.ndarray:
        q_ = self.q if q is None else np.asarray(q, dtype=float)
        theta1 = q_[0]
        theta2 = theta1 + q_[1]
        theta3 = theta2 + q_[2]
        x = (
            self.LINK_LENGTHS[0] * np.cos(theta1)
            + self.LINK_LENGTHS[1] * np.cos(theta2)
            + self.LINK_LENGTHS[2] * np.cos(theta3)
        )
        y = (
            self.LINK_LENGTHS[0] * np.sin(theta1)
            + self.LINK_LENGTHS[1] * np.sin(theta2)
            + self.LINK_LENGTHS[2] * np.sin(theta3)
        )
        return np.array([x, y], dtype=float)

    def jacobian(self, q: np.ndarray | None = None) -> np.ndarray:
        q_ = self.q if q is None else np.asarray(q, dtype=float)
        theta1 = q_[0]
        theta2 = theta1 + q_[1]
        theta3 = theta2 + q_[2]
        l0, l1, l2 = self.LINK_LENGTHS
        j = np.array(
            [
                [
                    -l0 * np.sin(theta1) - l1 * np.sin(theta2) - l2 * np.sin(theta3),
                    -l1 * np.sin(theta2) - l2 * np.sin(theta3),
                    -l2 * np.sin(theta3),
                ],
                [
                    l0 * np.cos(theta1) + l1 * np.cos(theta2) + l2 * np.cos(theta3),
                    l1 * np.cos(theta2) + l2 * np.cos(theta3),
                    l2 * np.cos(theta3),
                ],
            ],
            dtype=float,
        )
        return j

    def inverse_kinematics(
        self,
        target_xy: np.ndarray,
        q_init: np.ndarray | None = None,
        iters: int = 300,
        damping: float = 0.05,
        tol: float = 1e-4,
        max_step: float = 0.25,
    ) -> np.ndarray:
        target = np.asarray(target_xy, dtype=float).reshape(2)
        seeds = []
        for seed in [
            q_init,
            self.Q_HOME,
            np.zeros(3),
            np.array([0.8, -1.2, -0.5]),
            np.array([-0.6, 0.9, 0.4]),
            np.array([0.0, 1.2, -1.0]),
            np.array([1.4, -0.8, 0.3]),
        ]:
            if seed is None:
                continue
            candidate = np.clip(np.asarray(seed, dtype=float), self.JOINT_LOW, self.JOINT_HIGH)
            if not any(np.allclose(candidate, existing) for existing in seeds):
                seeds.append(candidate)

        identity = np.eye(2)
        best_q = self.Q_HOME.copy()
        best_err = float("inf")
        for seed in seeds:
            q = seed.copy()
            for _ in range(iters):
                err = target - self.forward_kinematics(q)
                err_norm = float(np.linalg.norm(err))
                if err_norm < best_err:
                    best_err = err_norm
                    best_q = q.copy()
                if err_norm < tol:
                    return q
                j = self.jacobian(q)
                dq = j.T @ np.linalg.solve(j @ j.T + (damping**2) * identity, err)
                dq_norm = float(np.linalg.norm(dq))
                if dq_norm > max_step:
                    dq *= max_step / dq_norm
                q = np.clip(q + dq, self.JOINT_LOW, self.JOINT_HIGH)
        if best_err > 2e-2:
            raise KinematicsError(f"target {target.tolist()} unreachable, residual={best_err:.4f} m")
        return best_q

    def step(self, q_cmd: np.ndarray, gripper_cmd: float | None = None) -> Observation:
        q_cmd = np.clip(np.asarray(q_cmd, dtype=float), self.JOINT_LOW, self.JOINT_HIGH)
        qdd = self.kp * (q_cmd - self.q) - self.kd * self.qd
        self.qd = np.clip(self.qd + qdd * self.control_dt, -self.max_joint_speed, self.max_joint_speed)
        self.q = np.clip(self.q + self.qd * self.control_dt, self.JOINT_LOW, self.JOINT_HIGH)
        if gripper_cmd is not None:
            delta = np.clip(float(gripper_cmd) - self.gripper, -self.gripper_rate * self.control_dt, self.gripper_rate * self.control_dt)
            self.gripper = float(np.clip(self.gripper + delta, 0.0, 1.0))
        self.time += self.control_dt
        return self.observation()

    def observation(self) -> Observation:
        return Observation(
            q=self.q.copy(),
            qd=self.qd.copy(),
            ee=self.forward_kinematics(),
            gripper=self.gripper,
            time=self.time,
            objects=[obj.to_dict() for obj in self.objects],
        )
