"""Camera model and pixel/depth unprojection for the perception layer.

The robot package already has a calibrated pinhole camera (``CameraCalibration``
in ``core.real_robot``) with plane and two-view grounding.  The perception
layer extends that with depth-based unprojection and an explicit uncertainty
estimate, so a pixel observation becomes a 3-D point (or a bearing ray when no
depth is available) instead of a point on a fixed plane.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Optional, Sequence

import numpy as np


@dataclass(frozen=True)
class UnprojectionResult:
    """One pixel unprojected into the robot base frame."""

    point: np.ndarray
    ray_direction: np.ndarray
    source: str  # "depth" | "plane" | "triangulated" | "ray"
    depth_m: Optional[float] = None
    uncertainty_m: float = float("inf")

    def to_dict(self) -> dict[str, Any]:
        return {
            "point": [float(v) for v in self.point],
            "ray_direction": [float(v) for v in self.ray_direction],
            "source": self.source,
            "depth_m": None if self.depth_m is None else float(self.depth_m),
            "uncertainty_m": None
            if not np.isfinite(self.uncertainty_m)
            else float(self.uncertainty_m),
        }


@dataclass(frozen=True)
class CameraModel:
    """Pinhole camera with extrinsics (world -> camera) and intrinsics."""

    name: str
    width: int
    height: int
    intrinsics: np.ndarray
    world_to_camera: np.ndarray
    depth_scale: float = 1.0  # metres per depth unit (1.0 for metric depth maps)

    def __post_init__(self) -> None:
        if not str(self.name).strip():
            raise ValueError("camera name must not be empty")
        k = np.asarray(self.intrinsics, dtype=float)
        e = np.asarray(self.world_to_camera, dtype=float)
        if k.shape != (3, 3) or not np.all(np.isfinite(k)):
            raise ValueError("intrinsics must be a finite 3x3 matrix")
        if e.shape != (4, 4) or not np.all(np.isfinite(e)):
            raise ValueError("world_to_camera must be a finite 4x4 matrix")
        if abs(float(np.linalg.det(e[:3, :3]))) < 1e-9:
            raise ValueError("world_to_camera rotation is singular")
        object.__setattr__(self, "name", str(self.name))
        object.__setattr__(self, "width", int(self.width))
        object.__setattr__(self, "height", int(self.height))
        object.__setattr__(self, "intrinsics", k.copy())
        object.__setattr__(self, "world_to_camera", e.copy())
        object.__setattr__(self, "depth_scale", float(self.depth_scale))

    @classmethod
    def from_calibration(cls, calibration: Any, *, name: Optional[str] = None) -> "CameraModel":
        """Build from ``core.real_robot.CameraCalibration`` (duck-typed)."""
        return cls(
            name=name or str(getattr(calibration, "name", "camera")),
            width=int(calibration.width),
            height=int(calibration.height),
            intrinsics=np.asarray(calibration.intrinsics, dtype=float),
            world_to_camera=np.asarray(calibration.world_to_camera, dtype=float),
        )

    @property
    def camera_center(self) -> np.ndarray:
        rot = self.world_to_camera[:3, :3]
        trans = self.world_to_camera[:3, 3]
        return -rot.T @ trans

    @property
    def camera_to_world(self) -> np.ndarray:
        rot = self.world_to_camera[:3, :3]
        trans = self.world_to_camera[:3, 3]
        out = np.eye(4, dtype=float)
        out[:3, :3] = rot.T
        out[:3, 3] = -rot.T @ trans
        return out

    def pixel_ray(self, pixel: Sequence[float]) -> tuple[np.ndarray, np.ndarray]:
        """Return ``(origin, unit direction)`` in the robot base frame."""
        uv = np.asarray(pixel, dtype=float).reshape(-1)
        if uv.size != 2 or not np.all(np.isfinite(uv)):
            raise ValueError(f"pixel must be a finite [u, v], got {pixel!r}")
        if not (0.0 <= uv[0] <= self.width - 1 and 0.0 <= uv[1] <= self.height - 1):
            raise ValueError(f"pixel {uv.tolist()} outside image {self.width}x{self.height}")
        ray_cam = np.linalg.solve(self.intrinsics, np.array([uv[0], uv[1], 1.0], dtype=float))
        ray_world = self.world_to_camera[:3, :3].T @ ray_cam
        norm = float(np.linalg.norm(ray_world))
        if norm < 1e-12:
            raise ValueError("degenerate camera ray")
        return self.camera_center, ray_world / norm

    def depth_at(self, depth_image: Any, pixel: Sequence[float]) -> Optional[float]:
        """Nearest-neighbour depth lookup (metres); None for invalid pixels."""
        if depth_image is None:
            return None
        depth = np.asarray(depth_image, dtype=float)
        if depth.ndim != 2:
            raise ValueError(f"depth image must be 2-D, got shape {depth.shape}")
        uv = np.asarray(pixel, dtype=float).reshape(-1)
        u = int(np.clip(round(float(uv[0])), 0, depth.shape[1] - 1))
        v = int(np.clip(round(float(uv[1])), 0, depth.shape[0] - 1))
        value = float(depth[v, u]) * float(self.depth_scale)
        if not np.isfinite(value) or value <= 0.0:
            return None
        return value

    def unproject(
        self,
        pixel: Sequence[float],
        *,
        depth_m: Optional[float] = None,
        plane_z: Optional[float] = None,
        sigma_px: float = 1.0,
    ) -> UnprojectionResult:
        """Unproject a pixel using a depth value, a plane, or just a ray.

        ``uncertainty_m`` propagates pixel noise and (for depth) depth noise:
        ``z * sigma_px / f`` along the image plane and ``sigma_z * z^2 / (f * b)``
        is unavailable without baseline so a conservative 2% of depth is added.
        """
        origin, direction = self.pixel_ray(pixel)
        if depth_m is not None:
            d = float(depth_m)
            if not np.isfinite(d) or d <= 0.0:
                raise ValueError(f"depth_m must be positive and finite, got {depth_m!r}")
            point = origin + direction * d
            focal = float(self.intrinsics[0, 0])
            lateral = d * float(sigma_px) / max(focal, 1e-6)
            uncertainty = float(np.hypot(lateral, 0.02 * d))
            return UnprojectionResult(
                point=point,
                ray_direction=direction,
                source="depth",
                depth_m=d,
                uncertainty_m=uncertainty,
            )
        if plane_z is not None:
            z = float(plane_z)
            if not np.isfinite(z):
                raise ValueError(f"plane_z must be finite, got {plane_z!r}")
            if abs(float(direction[2])) < 1e-9:
                raise ValueError("camera ray is parallel to the requested plane")
            scale = (z - float(origin[2])) / float(direction[2])
            if scale <= 0.0:
                raise ValueError("requested plane is behind the camera")
            point = origin + direction * scale
            point = np.array([point[0], point[1], z], dtype=float)
            depth = float(np.linalg.norm(point - origin))
            # Uncertainty grows with grazing angle: dz / |cos(theta)|.
            cos_theta = max(abs(float(direction[2])), 1e-3)
            focal = float(self.intrinsics[0, 0])
            uncertainty = float(depth * float(sigma_px) / max(focal, 1e-6) / cos_theta)
            return UnprojectionResult(
                point=point,
                ray_direction=direction,
                source="plane",
                depth_m=depth,
                uncertainty_m=uncertainty,
            )
        return UnprojectionResult(
            point=origin.copy(),
            ray_direction=direction,
            source="ray",
            depth_m=None,
            uncertainty_m=float("inf"),
        )

    def project(self, point: Sequence[float]) -> tuple[float, float]:
        p = np.asarray(point, dtype=float).reshape(-1)
        if p.size < 3 or not np.all(np.isfinite(p[:3])):
            raise ValueError(f"invalid world point {point!r}")
        p_cam = self.world_to_camera @ np.array([p[0], p[1], p[2], 1.0], dtype=float)
        if p_cam[2] <= 1e-6:
            raise ValueError("world point is behind the camera")
        proj = self.intrinsics @ p_cam[:3]
        return float(proj[0] / proj[2]), float(proj[1] / proj[2])


class CameraManager:
    """Registry of calibrated cameras with depth-aware pixel grounding."""

    def __init__(self, cameras: Optional[dict[str, CameraModel]] = None) -> None:
        self.cameras: dict[str, CameraModel] = dict(cameras or {})

    def __contains__(self, name: str) -> bool:
        return str(name) in self.cameras

    def names(self) -> list[str]:
        return list(self.cameras)

    def get(self, name: str) -> CameraModel:
        try:
            return self.cameras[str(name)]
        except KeyError as exc:
            raise KeyError(f"camera {name!r} is not calibrated; available: {sorted(self.cameras)}") from exc

    def register(self, camera: CameraModel) -> None:
        if camera.name in self.cameras:
            raise ValueError(f"camera {camera.name!r} is already registered")
        self.cameras[camera.name] = camera

    def update(self, camera: CameraModel) -> None:
        self.cameras[camera.name] = camera

    def ground_pixel(
        self,
        camera_name: str,
        pixel: Sequence[float],
        *,
        depth_image: Any = None,
        depth_image_name: Optional[str] = None,
        plane_z: Optional[float] = None,
        fallback_plane_z: Optional[float] = None,
        sigma_px: float = 1.0,
    ) -> UnprojectionResult:
        """Ground a pixel: depth first, then plane, then ray only."""
        camera = self.get(camera_name)
        depth = camera.depth_at(depth_image, pixel)
        if depth is None and depth_image_name:
            other = self.cameras.get(depth_image_name)
            if other is not None:
                # Same pixel grid assumption only when the other camera has the
                # same name -> its own depth map is expected.
                if depth_image_name == camera_name:
                    depth = other.depth_at(depth_image, pixel)
        if depth is not None:
            return camera.unproject(pixel, depth_m=depth, sigma_px=sigma_px)
        if plane_z is not None:
            return camera.unproject(pixel, plane_z=plane_z, sigma_px=sigma_px)
        if fallback_plane_z is not None:
            return camera.unproject(pixel, plane_z=fallback_plane_z, sigma_px=sigma_px)
        return camera.unproject(pixel, sigma_px=sigma_px)

    @classmethod
    def from_calibrations(cls, calibrations: dict[str, Any]) -> "CameraManager":
        return cls({name: CameraModel.from_calibration(cal) for name, cal in calibrations.items()})
