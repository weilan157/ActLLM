"""Real-robot observation contract and calibrated camera geometry.

This module defines what the language planner may receive from a real robot:
camera images and proprioceptive state (joint positions/velocities, gripper
closedness, TCP pose, time), plus calibrated camera extrinsics/intrinsics and
a calibrated tabletop geometry.  It deliberately contains **no** object list,
target coordinates, graspability flags, object sizes, environment task-success
flags or other simulator ground truth.
"""

from __future__ import annotations

import math
import os
from dataclasses import dataclass
from typing import Any, Mapping, Optional, Sequence

import numpy as np


class RealRobotObservationError(ValueError):
    """Raised for an invalid real-robot observation or camera calibration."""


def _as_vec(value: Any, size: int, name: str) -> np.ndarray:
    arr = np.asarray(value, dtype=float).reshape(-1)
    if arr.size != size or not np.all(np.isfinite(arr)):
        raise RealRobotObservationError(f"{name} must be a finite {size}-vector, got {value!r}")
    return arr


@dataclass(frozen=True)
class CameraCalibration:
    """Pinhole camera calibration in the robot base frame.

    ``world_to_camera`` is the OpenCV-style 4x4 matrix ``[R|t]`` mapping a
    world point (metres, robot base frame) to camera coordinates (+z forward);
    ``intrinsics`` is the standard 3x3 K matrix.
    """

    name: str
    width: int
    height: int
    intrinsics: np.ndarray
    world_to_camera: np.ndarray

    def __post_init__(self) -> None:
        if not str(self.name).strip():
            raise RealRobotObservationError("camera name must not be empty")
        if int(self.width) < 1 or int(self.height) < 1:
            raise RealRobotObservationError(f"invalid camera resolution {self.width}x{self.height}")
        k = np.asarray(self.intrinsics, dtype=float)
        e = np.asarray(self.world_to_camera, dtype=float)
        if k.shape != (3, 3) or not np.all(np.isfinite(k)):
            raise RealRobotObservationError("camera intrinsics must be a finite 3x3 matrix")
        if e.shape != (4, 4) or not np.all(np.isfinite(e)):
            raise RealRobotObservationError("camera extrinsics must be a finite 4x4 matrix")
        if abs(float(np.linalg.det(e[:3, :3]))) < 1e-9:
            raise RealRobotObservationError("camera extrinsics rotation is singular")
        object.__setattr__(self, "name", str(self.name))
        object.__setattr__(self, "width", int(self.width))
        object.__setattr__(self, "height", int(self.height))
        object.__setattr__(self, "intrinsics", k.copy())
        object.__setattr__(self, "world_to_camera", e.copy())

    @property
    def camera_center(self) -> np.ndarray:
        rotation = self.world_to_camera[:3, :3]
        translation = self.world_to_camera[:3, 3]
        return -rotation.T @ translation

    def project(self, point: Sequence[float]) -> tuple[float, float]:
        """Project a world point in metres to pixel ``(u, v)``."""
        p = np.asarray(point, dtype=float).reshape(-1)
        if p.size < 3 or not np.all(np.isfinite(p[:3])):
            raise RealRobotObservationError(f"invalid world point {point!r}")
        p_cam = self.world_to_camera @ np.array([p[0], p[1], p[2], 1.0], dtype=float)
        if p_cam[2] <= 1e-6:
            raise RealRobotObservationError("world point is behind the camera")
        proj = self.intrinsics @ p_cam[:3]
        return float(proj[0] / proj[2]), float(proj[1] / proj[2])

    def unproject_to_plane(self, pixel: Sequence[float], plane_z: float) -> np.ndarray:
        """Intersect the camera ray through ``pixel`` with the plane z=``plane_z``.

        Returns a 3D point ``[x, y, plane_z]`` in the robot base frame (metres).
        """
        uv = np.asarray(pixel, dtype=float).reshape(-1)
        if uv.size != 2 or not np.all(np.isfinite(uv)):
            raise RealRobotObservationError(f"pixel must be a finite [u, v], got {pixel!r}")
        if not (0.0 <= uv[0] <= self.width - 1 and 0.0 <= uv[1] <= self.height - 1):
            raise RealRobotObservationError(
                f"pixel {uv.tolist()} outside image {self.width}x{self.height} (0..{self.width-1}, 0..{self.height-1})"
            )
        z = float(plane_z)
        if not math.isfinite(z):
            raise RealRobotObservationError(f"plane z must be finite, got {plane_z!r}")
        center, ray_world = self._pixel_ray(uv)
        if abs(float(ray_world[2])) < 1e-9:
            raise RealRobotObservationError("camera ray is parallel to the requested plane")
        scale = (z - float(center[2])) / float(ray_world[2])
        if scale <= 0.0:
            raise RealRobotObservationError("requested plane is behind the camera")
        point = center + scale * ray_world
        point[2] = z
        return point

    def _pixel_ray(self, pixel: Sequence[float]) -> tuple[np.ndarray, np.ndarray]:
        """Return (camera centre, unit ray direction in world frame) for a pixel."""
        uv = np.asarray(pixel, dtype=float).reshape(-1)
        if uv.size != 2 or not np.all(np.isfinite(uv)):
            raise RealRobotObservationError(f"pixel must be a finite [u, v], got {pixel!r}")
        if not (0.0 <= uv[0] <= self.width - 1 and 0.0 <= uv[1] <= self.height - 1):
            raise RealRobotObservationError(
                f"pixel {uv.tolist()} outside image {self.width}x{self.height}"
            )
        try:
            ray_cam = np.linalg.solve(self.intrinsics, np.array([uv[0], uv[1], 1.0], dtype=float))
        except np.linalg.LinAlgError as exc:
            raise RealRobotObservationError("camera intrinsics are singular") from exc
        direction = self.world_to_camera[:3, :3].T @ ray_cam
        norm = float(np.linalg.norm(direction))
        if norm < 1e-12:
            raise RealRobotObservationError("degenerate camera ray")
        return self.camera_center, direction / norm

    def triangulate(
        self,
        other: "CameraCalibration",
        pixel_here: Sequence[float],
        pixel_there: Sequence[float],
        *,
        max_reprojection_error_px: float = 20.0,
    ) -> np.ndarray:
        """Triangulate one 3D point from two calibrated camera views.

        Both pixels must observe the same physical point.  Returns the closest
        point to both camera rays and rejects inconsistent correspondences via
        reprojection error (default 20 px, i.e. the model's pixel clicks must
        roughly agree with one 3D location).
        """
        if not isinstance(other, CameraCalibration):
            raise RealRobotObservationError("triangulate needs a second CameraCalibration")
        c1, d1 = self._pixel_ray(pixel_here)
        c2, d2 = other._pixel_ray(pixel_there)
        a = np.zeros((3, 3), dtype=float)
        b = np.zeros(3, dtype=float)
        for center, direction in ((c1, d1), (c2, d2)):
            projector = np.eye(3) - np.outer(direction, direction)
            a += projector
            b += projector @ center
        try:
            point = np.linalg.solve(a, b)
        except np.linalg.LinAlgError as exc:
            raise RealRobotObservationError(
                "two camera rays are parallel; cannot triangulate this point"
            ) from exc
        if not np.all(np.isfinite(point)):
            raise RealRobotObservationError("triangulation produced a non-finite point")
        errors: list[float] = []
        for camera, pixel in ((self, pixel_here), (other, pixel_there)):
            try:
                projected = camera.project(point)
            except RealRobotObservationError as exc:
                raise RealRobotObservationError(
                    f"triangulated point is not visible in camera {camera.name!r}: {exc}"
                ) from exc
            uv = np.asarray(pixel, dtype=float).reshape(2)
            errors.append(float(np.linalg.norm(np.asarray(projected) - uv)))
        max_error = max(errors)
        if max_error > float(max_reprojection_error_px):
            raise RealRobotObservationError(
                f"two-view pixels disagree: max reprojection error {max_error:.2f}px > "
                f"{float(max_reprojection_error_px):.1f}px; ensure both pixels are the same 3D point"
            )
        return point


@dataclass(frozen=True)
class RobotGeometry:
    """Calibrated tabletop geometry used to turn pixels into grasp/drop points.

    These are setup constants known on a real robot cell (measured table height,
    nominal object-centre height for a tabletop grasp, calibrated drop plane).
    They are never read from the simulator's object state.
    """

    table_z: float = 0.0
    pick_center_height: float = 0.025
    place_height: float = 0.0

    @classmethod
    def from_env(cls) -> "RobotGeometry":
        return cls(
            table_z=_env_float("LLM_ROBOT_TABLE_Z_M", 0.0),
            pick_center_height=_env_float("LLM_ROBOT_PICK_CENTER_Z_M", 0.025),
            place_height=_env_float("LLM_ROBOT_PLACE_HEIGHT_M", 0.0),
        )

    @property
    def pick_plane_z(self) -> float:
        return float(self.table_z + self.pick_center_height)

    @property
    def place_plane_z(self) -> float:
        return float(self.table_z + self.place_height)

    def as_dict(self) -> dict[str, float]:
        return {
            "table_z_m": float(self.table_z),
            "pick_center_height_m": float(self.pick_center_height),
            "place_height_m": float(self.place_height),
            "pick_plane_z_m": float(self.pick_plane_z),
            "place_plane_z_m": float(self.place_plane_z),
        }


def _env_float(name: str, default: float) -> float:
    raw = os.environ.get(name)
    if raw is None or not str(raw).strip():
        return float(default)
    try:
        value = float(raw)
    except ValueError as exc:
        raise RealRobotObservationError(f"{name} must be a number, got {raw!r}") from exc
    if not math.isfinite(value):
        raise RealRobotObservationError(f"{name} must be finite, got {raw!r}")
    return value


@dataclass(frozen=True)
class RobotObservation:
    """The complete observation a real single-arm robot can provide to the planner."""

    images: Mapping[str, np.ndarray]
    q: np.ndarray
    qd: np.ndarray
    gripper: float
    tcp: np.ndarray
    tcp_quat: Optional[np.ndarray] = None
    time: float = 0.0
    workspace_min: Optional[np.ndarray] = None
    workspace_max: Optional[np.ndarray] = None
    # Optional per-camera metric depth maps (metres, float HxW).  A real depth
    # camera reports HxW float; the simulator renders the same shape.  When
    # absent the planner falls back to planar unprojection.
    depth_images: Optional[Mapping[str, np.ndarray]] = None
    # Proprioceptive force/torque feedback (optional; real backends may not
    # have sensors).  These are robot-observable contact cues, never object
    # ground truth.  joint_torque concatenates arm joints then gripper joints.
    joint_torque: Optional[np.ndarray] = None
    hand_contact_force_world: Optional[np.ndarray] = None
    hand_contact_force_norm_n: Optional[float] = None
    hand_contact_link_count: Optional[int] = None
    arm_contact_force_norm_n: Optional[float] = None

    def __post_init__(self) -> None:
        q_raw = np.asarray(self.q, dtype=float).reshape(-1)
        if q_raw.size < 1:
            raise RealRobotObservationError("q must contain at least one joint position")
        q = _as_vec(self.q, int(q_raw.size), "q")
        qd = _as_vec(self.qd, int(q.size), "qd")
        tcp = _as_vec(self.tcp, 3, "tcp")
        if not math.isfinite(float(self.gripper)) or not 0.0 <= float(self.gripper) <= 1.0:
            raise RealRobotObservationError(
                f"gripper closedness must be in [0, 1], got {self.gripper!r}"
            )
        if not math.isfinite(float(self.time)):
            raise RealRobotObservationError(f"time must be finite, got {self.time!r}")
        images: dict[str, np.ndarray] = {}
        for name, frame in dict(self.images or {}).items():
            arr = np.asarray(frame)
            if arr.ndim != 3 or arr.shape[2] != 3:
                raise RealRobotObservationError(
                    f"camera {name!r} image must be HxWx3 RGB, got shape {arr.shape}"
                )
            if arr.dtype != np.uint8:
                raise RealRobotObservationError(
                    f"camera {name!r} image must be uint8 RGB, got dtype {arr.dtype}"
                )
            images[str(name)] = np.ascontiguousarray(arr)
        if not images:
            raise RealRobotObservationError("RobotObservation needs at least one RGB camera image")
        depth: dict[str, np.ndarray] = {}
        for name, frame in dict(self.depth_images or {}).items():
            arr = np.asarray(frame, dtype=float)
            if arr.ndim == 3:
                arr = arr[..., 0]
            if arr.ndim != 2:
                raise RealRobotObservationError(
                    f"camera {name!r} depth map must be HxW, got shape {arr.shape}"
                )
            depth[str(name)] = np.ascontiguousarray(arr.astype(np.float32))
        quat: Optional[np.ndarray] = None
        if self.tcp_quat is not None:
            quat = _as_vec(self.tcp_quat, 4, "tcp_quat")
        lo: Optional[np.ndarray] = None
        hi: Optional[np.ndarray] = None
        if self.workspace_min is not None:
            lo = _as_vec(self.workspace_min, 3, "workspace_min")
        if self.workspace_max is not None:
            hi = _as_vec(self.workspace_max, 3, "workspace_max")
        if (lo is None) != (hi is None):
            raise RealRobotObservationError("workspace_min and workspace_max must be provided together")
        if lo is not None and hi is not None:
            if np.any(hi < lo):
                raise RealRobotObservationError("workspace_max must not be below workspace_min")
        object.__setattr__(self, "images", images)
        object.__setattr__(self, "depth_images", depth or None)
        object.__setattr__(self, "q", q)
        object.__setattr__(self, "qd", qd)
        object.__setattr__(self, "tcp", tcp)
        object.__setattr__(self, "tcp_quat", quat)
        object.__setattr__(self, "gripper", float(self.gripper))
        object.__setattr__(self, "time", float(self.time))
        object.__setattr__(self, "workspace_min", lo)
        object.__setattr__(self, "workspace_max", hi)

    def state_dict(self) -> dict[str, Any]:
        """Only real-robot-observable state (no targets/objects/task_success)."""
        state: dict[str, Any] = {
            "q_rad": [float(v) for v in self.q],
            "qd_rad_s": [float(v) for v in self.qd],
            "gripper_closedness": float(self.gripper),
            "tcp_xyz_m": [float(v) for v in self.tcp],
            "time_s": float(self.time),
            "cameras": {
                name: {"height": int(frame.shape[0]), "width": int(frame.shape[1])}
                for name, frame in self.images.items()
            },
        }
        if self.depth_images:
            state["depth_cameras"] = {
                name: {
                    "height": int(frame.shape[0]),
                    "width": int(frame.shape[1]),
                    "min_m": float(np.nanmin(frame)) if np.isfinite(frame).any() else None,
                    "max_m": float(np.nanmax(frame)) if np.isfinite(frame).any() else None,
                }
                for name, frame in self.depth_images.items()
            }
        if self.tcp_quat is not None:
            state["tcp_quat_xyzw"] = [float(v) for v in self.tcp_quat]
        if self.workspace_min is not None and self.workspace_max is not None:
            state["workspace_safety_bounds_m"] = {
                "min": [float(v) for v in self.workspace_min],
                "max": [float(v) for v in self.workspace_max],
            }
        return state

    def assert_no_oracle_fields(self) -> None:
        """Guard used by tests: state_dict must not contain simulator ground truth."""
        forbidden = {"targets", "objects", "target_sizes", "target_graspable", "task_success", "held"}
        leaked = forbidden.intersection(self.state_dict())
        if leaked:
            raise RealRobotObservationError(f"oracle fields leaked into real observation: {sorted(leaked)}")


__all__ = [
    "RealRobotObservationError",
    "CameraCalibration",
    "RobotGeometry",
    "RobotObservation",
]
