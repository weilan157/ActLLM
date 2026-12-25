"""Object state and SE(3) pose types shared by perception and the agent.

The perception layer must describe what a real robot can observe (pose,
dimensions, velocity, grasp regions, confidence) rather than simulator
ground-truth handles.  These dataclasses are plain NumPy containers so they can
be serialized, logged, and fed to policies.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Optional, Sequence

import numpy as np


def _vec3(value: Any, name: str) -> np.ndarray:
    arr = np.asarray(value, dtype=float).reshape(-1)
    if arr.size != 3 or not np.all(np.isfinite(arr)):
        raise ValueError(f"{name} must be a finite 3-vector, got {value!r}")
    return arr


def _quat_xyzw(value: Any) -> np.ndarray:
    arr = np.asarray(value, dtype=float).reshape(-1)
    if arr.size != 4 or not np.all(np.isfinite(arr)):
        raise ValueError(f"quaternion must be a finite 4-vector (x,y,z,w), got {value!r}")
    norm = float(np.linalg.norm(arr))
    if norm < 1e-9:
        raise ValueError("quaternion must not be zero")
    return arr / norm


@dataclass(frozen=True)
class PoseSE3:
    """Rigid pose in the robot base frame (metres, quaternion x,y,z,w)."""

    position: np.ndarray
    orientation: np.ndarray = field(default_factory=lambda: np.array([0.0, 0.0, 0.0, 1.0]))

    def __post_init__(self) -> None:
        object.__setattr__(self, "position", _vec3(self.position, "position"))
        object.__setattr__(self, "orientation", _quat_xyzw(self.orientation))

    @classmethod
    def from_matrix(cls, matrix: Any) -> "PoseSE3":
        m = np.asarray(matrix, dtype=float)
        if m.shape != (4, 4) or not np.all(np.isfinite(m)):
            raise ValueError("pose matrix must be a finite 4x4")
        rot = m[:3, :3]
        # Rotation matrix -> quaternion (x, y, z, w).
        trace = float(rot[0, 0] + rot[1, 1] + rot[2, 2])
        if trace > 0.0:
            s = np.sqrt(trace + 1.0) * 2.0
            q = [
                (rot[2, 1] - rot[1, 2]) / s,
                (rot[0, 2] - rot[2, 0]) / s,
                (rot[1, 0] - rot[0, 1]) / s,
                0.25 * s,
            ]
        elif rot[0, 0] > rot[1, 1] and rot[0, 0] > rot[2, 2]:
            s = np.sqrt(1.0 + rot[0, 0] - rot[1, 1] - rot[2, 2]) * 2.0
            q = [
                0.25 * s,
                (rot[0, 1] + rot[1, 0]) / s,
                (rot[0, 2] + rot[2, 0]) / s,
                (rot[2, 1] - rot[1, 2]) / s,
            ]
        elif rot[1, 1] > rot[2, 2]:
            s = np.sqrt(1.0 + rot[1, 1] - rot[0, 0] - rot[2, 2]) * 2.0
            q = [
                (rot[0, 1] + rot[1, 0]) / s,
                0.25 * s,
                (rot[1, 2] + rot[2, 1]) / s,
                (rot[0, 2] - rot[2, 0]) / s,
            ]
        else:
            s = np.sqrt(1.0 + rot[2, 2] - rot[0, 0] - rot[1, 1]) * 2.0
            q = [
                (rot[0, 2] + rot[2, 0]) / s,
                (rot[1, 2] + rot[2, 1]) / s,
                0.25 * s,
                (rot[1, 0] - rot[0, 1]) / s,
            ]
        return cls(position=m[:3, 3], orientation=np.asarray(q, dtype=float))

    @classmethod
    def from_xyzw(cls, position: Sequence[float], quat_xyzw: Sequence[float]) -> "PoseSE3":
        return cls(position=np.asarray(position, dtype=float), orientation=np.asarray(quat_xyzw, dtype=float))

    @property
    def xyz(self) -> np.ndarray:
        return self.position

    def to_matrix(self) -> np.ndarray:
        x, y, z, w = self.orientation
        rot = np.array(
            [
                [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
            ],
            dtype=float,
        )
        out = np.eye(4, dtype=float)
        out[:3, :3] = rot
        out[:3, 3] = self.position
        return out

    def to_dict(self) -> dict[str, Any]:
        return {
            "position": [float(v) for v in self.position],
            "orientation_xyzw": [float(v) for v in self.orientation],
        }


@dataclass(frozen=True)
class ObjectState:
    """What the robot believes about one object in the scene."""

    object_id: str
    class_name: str
    pose: PoseSE3
    dimensions: np.ndarray = field(default_factory=lambda: np.zeros(3, dtype=float))
    velocity: np.ndarray = field(default_factory=lambda: np.zeros(3, dtype=float))
    grasp_regions: tuple[np.ndarray, ...] = ()
    confidence: float = 1.0
    source: str = "perception"

    def __post_init__(self) -> None:
        if not str(self.object_id).strip():
            raise ValueError("object_id must not be empty")
        dims = np.asarray(self.dimensions, dtype=float).reshape(-1)
        if dims.size != 3 or not np.all(np.isfinite(dims)) or np.any(dims < 0.0):
            raise ValueError(f"dimensions must be a finite non-negative 3-vector, got {self.dimensions!r}")
        vel = np.asarray(self.velocity, dtype=float).reshape(-1)
        if vel.size != 3 or not np.all(np.isfinite(vel)):
            raise ValueError(f"velocity must be a finite 3-vector, got {self.velocity!r}")
        regions = tuple(np.asarray(r, dtype=float).reshape(-1)[:3] for r in self.grasp_regions)
        for region in regions:
            if region.size != 3 or not np.all(np.isfinite(region)):
                raise ValueError("each grasp region must be a finite 3-vector")
        confidence = float(self.confidence)
        if not np.isfinite(confidence):
            raise ValueError("confidence must be finite")
        object.__setattr__(self, "dimensions", dims)
        object.__setattr__(self, "velocity", vel)
        object.__setattr__(self, "grasp_regions", regions)
        object.__setattr__(self, "confidence", float(np.clip(confidence, 0.0, 1.0)))

    @property
    def position(self) -> np.ndarray:
        return self.pose.position

    @property
    def half_extents(self) -> np.ndarray:
        return 0.5 * self.dimensions

    def aabb(self) -> tuple[np.ndarray, np.ndarray]:
        centre = self.pose.position
        half = self.half_extents
        return centre - half, centre + half

    def to_dict(self) -> dict[str, Any]:
        return {
            "object_id": self.object_id,
            "class_name": self.class_name,
            "pose": self.pose.to_dict(),
            "dimensions": [float(v) for v in self.dimensions],
            "velocity": [float(v) for v in self.velocity],
            "grasp_regions": [[float(v) for v in region] for region in self.grasp_regions],
            "confidence": self.confidence,
            "source": self.source,
        }
