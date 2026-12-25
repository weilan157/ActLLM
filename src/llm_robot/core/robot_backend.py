"""Robot backend contract and capability descriptions.

The review flagged that the executor still reaches into DexSuite-specific
methods (``support_surface_z``, ``held_object_height``, ``target_entity_aabb``,
``held_object_offset``) while the real-robot path only hides simulator state
from the LLM.  This module defines the stable seam: a ``RobotBackend`` protocol
plus a capability descriptor each backend advertises.

Two implementations exist today:

* ``DexSuiteBackend`` (simulation/dexsuite adapter; full ground-truth
  capabilities);
* ``RealRobotBackend`` (hardware adapter placeholder; vision/tactile-free
  capabilities, deterministic geometry supplied from calibration).

The executor queries capabilities before using a helper, so on hardware it can
fall back to calibrated-plane placement instead of calling a simulator method
that does not exist.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Protocol, runtime_checkable

import numpy as np


@dataclass(frozen=True)
class BackendCapabilities:
    """What a backend can answer about the world (ground truth vs perception)."""

    world_state_source: str  # "simulator_ground_truth" | "vision" | "perception"
    has_object_ground_truth: bool = False
    has_support_surface: bool = False
    has_held_object_offset: bool = False
    has_tactile: bool = False
    has_depth: bool = False
    has_grasp_state: bool = False
    has_task_success: bool = False
    notes: str = ""

    def as_dict(self) -> dict[str, Any]:
        return {
            "world_state_source": self.world_state_source,
            "has_object_ground_truth": self.has_object_ground_truth,
            "has_support_surface": self.has_support_surface,
            "has_held_object_offset": self.has_held_object_offset,
            "has_tactile": self.has_tactile,
            "has_depth": self.has_depth,
            "has_grasp_state": self.has_grasp_state,
            "has_task_success": self.has_task_success,
            "notes": self.notes,
        }


@dataclass(frozen=True)
class ContactState:
    """Per-hand contact summary a real hand can report (tactile/current)."""

    contacted: bool = False
    slip: bool = False
    max_pressure: float = 0.0
    fingers_in_contact: tuple[int, ...] = ()
    source: str = "none"

    def as_dict(self) -> dict[str, Any]:
        return {
            "contacted": self.contacted,
            "slip": self.slip,
            "max_pressure": float(self.max_pressure),
            "fingers_in_contact": list(self.fingers_in_contact),
            "source": self.source,
        }


@runtime_checkable
class RobotBackend(Protocol):
    """Unified simulation / hardware backend interface for the executor."""

    capabilities: BackendCapabilities

    def observe(self, capture_images: bool = False) -> Any: ...

    control_dt: float

    def tcp_position(self) -> np.ndarray: ...

    def qpos(self) -> np.ndarray: ...

    def gripper_value(self) -> float: ...

    def solve_ik(self, target: np.ndarray, *, q_init: np.ndarray | None = None, orientation: str = "hold") -> np.ndarray: ...

    def action_for(self, q: np.ndarray, gripper: float) -> np.ndarray: ...

    def step(self, action: np.ndarray) -> tuple[Any, Any]: ...

    def reset(self, seed: int | None = None) -> Any: ...

    def close(self) -> None: ...


@runtime_checkable
class SimulatorGroundTruth(Protocol):
    """Optional strong capabilities only a simulator backend can provide."""

    def held_object_offset(self) -> np.ndarray | None: ...
    def held_object_height(self) -> float | None: ...
    def tracked_object_position(self) -> np.ndarray | None: ...
    def last_grasped_position(self) -> np.ndarray | None: ...
    def support_surface_z(self, xy: Any) -> float: ...
    def target_entity_aabb(self, name: str) -> tuple[np.ndarray, np.ndarray] | None: ...


@dataclass
class DummyRealRobotBackend:
    """Minimal hardware-shaped backend used in tests and offline dry runs.

    It keeps a joint state and TCP, accepts actions without physics, relies on
    calibrated geometry for placement height, and reports no ground-truth
    object state (``capabilities`` says so).  A ROS 2 adapter would expose the
    same surface.
    """

    arm_dof: int = 7
    env_name: str = "real"
    manipulator: str = "franka"
    control_dt_s: float = 0.02
    table_z: float = 0.0
    joint_low: Any = None
    joint_high: Any = None
    workspace_min: Any = None
    workspace_max: Any = None
    home_q: Any = None
    _q: np.ndarray = field(default_factory=lambda: np.zeros(7, dtype=float))
    _qd: np.ndarray = field(default_factory=lambda: np.zeros(7, dtype=float))
    _gripper: float = 0.0
    _time: float = 0.0
    _tcp: np.ndarray = field(default_factory=lambda: np.zeros(3, dtype=float))

    def __post_init__(self) -> None:
        dof = int(self.arm_dof)
        self._q = np.zeros(dof, dtype=float)
        self._qd = np.zeros(dof, dtype=float)
        if self.joint_low is None:
            self.joint_low = np.full(dof, -3.0, dtype=float)
        else:
            self.joint_low = np.asarray(self.joint_low, dtype=float).reshape(dof).copy()
        if self.joint_high is None:
            self.joint_high = np.full(dof, 3.0, dtype=float)
        else:
            self.joint_high = np.asarray(self.joint_high, dtype=float).reshape(dof).copy()
        if self.workspace_min is None:
            self.workspace_min = np.array([0.0, -0.5, 0.0], dtype=float)
        else:
            self.workspace_min = np.asarray(self.workspace_min, dtype=float).reshape(3).copy()
        if self.workspace_max is None:
            self.workspace_max = np.array([0.8, 0.5, 0.7], dtype=float)
        else:
            self.workspace_max = np.asarray(self.workspace_max, dtype=float).reshape(3).copy()
        if self.home_q is None:
            self.home_q = np.zeros(dof, dtype=float)
        else:
            self.home_q = np.asarray(self.home_q, dtype=float).reshape(dof).copy()
        self.task_success = False

    @property
    def capabilities(self) -> BackendCapabilities:
        return BackendCapabilities(
            world_state_source="perception",
            has_object_ground_truth=False,
            has_support_surface=False,
            has_held_object_offset=False,
            has_tactile=True,
            has_depth=False,
            has_grasp_state=True,
            has_task_success=False,
            notes="hardware-shaped backend: calibrated plane + vision only",
        )

    @property
    def control_dt(self) -> float:  # type: ignore[override]
        return float(self.control_dt_s)

    def observe(self, capture_images: bool = False) -> Any:  # noqa: ARG002
        from .real_robot import RobotObservation

        frame = np.zeros((8, 8, 3), dtype=np.uint8)
        return RobotObservation(
            images={"front": frame},
            q=self._q.copy(),
            qd=self._qd.copy(),
            gripper=float(self._gripper),
            tcp=self._tcp.copy(),
            time=float(self._time),
        )

    def tcp_position(self) -> np.ndarray:
        return self._tcp.copy()

    def qpos(self) -> np.ndarray:
        return self._q.copy()

    def gripper_value(self) -> float:
        return float(self._gripper)

    def solve_ik(self, target: np.ndarray, *, q_init: np.ndarray | None = None, orientation: str = "hold") -> np.ndarray:
        del q_init, orientation
        self._tcp = np.asarray(target, dtype=float).reshape(3).copy()
        return self._q.copy()

    def action_for(self, q: np.ndarray, gripper: float) -> np.ndarray:
        return np.concatenate([np.asarray(q, dtype=float).reshape(-1), [float(gripper)]])

    def step(self, action: np.ndarray) -> tuple[Any, Any]:
        arr = np.asarray(action, dtype=float).reshape(-1)
        self._q = arr[: int(self.arm_dof)].copy()
        self._gripper = float(np.clip(arr[-1], 0.0, 1.0))
        self._time += float(self.control_dt_s)
        return self.observe(), {}

    def reset(self, seed: int | None = None) -> Any:
        del seed
        self._q[:] = 0.0
        self._qd[:] = 0.0
        self._gripper = 0.0
        self._time = 0.0
        return self.observe()

    def close(self) -> None:
        return None


__all__ = [
    "BackendCapabilities",
    "ContactState",
    "DummyRealRobotBackend",
    "RobotBackend",
    "SimulatorGroundTruth",
]
