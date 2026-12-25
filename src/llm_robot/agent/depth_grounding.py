"""Depth-aware pixel grounding for the real-robot input path.

When the backend provides a metric depth map, a pixel can be unprojected along
its camera ray at the *measured* depth instead of being intersected with a
calibrated tabletop plane.  That removes the planar assumption (and the
associated depth error) that caused the front-camera placement miss.

The module is intentionally tiny and side-effect free so both the parser and
the planner can use it; it falls back to planar unprojection whenever no depth
map is available.
"""

from __future__ import annotations

from typing import Any, Mapping, Optional, Sequence

import numpy as np


def depth_at_pixel(
    depth_image: Any,
    pixel: Sequence[float],
    *,
    depth_scale: float = 1.0,
    search_radius_px: int = 1,
) -> Optional[float]:
    """Nearest valid depth (metres) around ``pixel``; None if unavailable.

    A small search radius makes the lookup robust to a 1-px model click; the
    smallest valid positive depth in the window is returned (the nearest
    surface along the ray).
    """
    if depth_image is None:
        return None
    depth = np.asarray(depth_image, dtype=float)
    if depth.ndim == 3:
        depth = depth[..., 0]
    if depth.ndim != 2 or depth.size == 0:
        return None
    uv = np.asarray(pixel, dtype=float).reshape(-1)
    if uv.size < 2 or not np.all(np.isfinite(uv[:2])):
        return None
    height, width = depth.shape
    u0 = int(np.clip(round(float(uv[0])), 0, width - 1))
    v0 = int(np.clip(round(float(uv[1])), 0, height - 1))
    radius = max(0, int(search_radius_px))
    v_lo = max(0, v0 - radius)
    v_hi = min(height, v0 + radius + 1)
    u_lo = max(0, u0 - radius)
    u_hi = min(width, u0 + radius + 1)
    window = depth[v_lo:v_hi, u_lo:u_hi]
    valid = window[np.isfinite(window) & (window > 0.0)]
    if valid.size == 0:
        return None
    return float(valid.min()) * float(depth_scale)


def unproject_pixel_with_depth(
    calibration: Any,
    pixel: Sequence[float],
    depth_image: Any,
    *,
    depth_scale: float = 1.0,
    search_radius_px: int = 1,
) -> Optional[np.ndarray]:
    """Unproject ``pixel`` using its measured depth.

    Depth maps from renderers and depth cameras are **z-buffer** depths: the
    distance along the camera's optical axis (+z in camera coordinates), not
    the Euclidean distance along the ray.  The point is therefore computed in
    camera coordinates as ``z * K^-1 [u, v, 1]`` and transformed to the base
    frame; a ray-distance interpretation (``origin + dir * depth``) would
    under-estimate points away from the image centre.

    ``calibration`` is a ``CameraCalibration`` (duck-typed).  Returns a
    base-frame 3-D point or None.
    """
    if calibration is None or depth_image is None:
        return None
    depth_m = depth_at_pixel(
        depth_image, pixel, depth_scale=depth_scale, search_radius_px=search_radius_px
    )
    if depth_m is None:
        return None
    u, v = [float(x) for x in np.asarray(pixel, dtype=float).reshape(-1)[:2]]
    width = int(getattr(calibration, "width", 0) or 0)
    height = int(getattr(calibration, "height", 0) or 0)
    if width > 0 and height > 0:
        if not (0 <= u <= width - 1 and 0 <= v <= height - 1):
            return None
    intrinsics = getattr(calibration, "intrinsics", None)
    world_to_camera = getattr(calibration, "world_to_camera", None)
    if intrinsics is None or world_to_camera is None:
        return None
    try:
        ray_cam = np.linalg.solve(
            np.asarray(intrinsics, dtype=float), np.array([u, v, 1.0], dtype=float)
        )
    except np.linalg.LinAlgError:
        return None
    point_cam = ray_cam * float(depth_m)  # z = depth_m (z-buffer depth)
    rotation = np.asarray(world_to_camera, dtype=float)[:3, :3]
    translation = np.asarray(world_to_camera, dtype=float)[:3, 3]
    point = rotation.T @ (point_cam - translation)
    if not np.all(np.isfinite(point)):
        return None
    return point


def project_point_to_pixel(
    calibration: Any, point: Sequence[float]
) -> Optional[tuple[float, float]]:
    """Project a base-frame point to a pixel (None if behind the camera)."""
    if calibration is None:
        return None
    try:
        u, v = calibration.project(point)
        return float(u), float(v)
    except Exception:
        return None


def point_cloud_from_observation(
    observation: Any,
    *,
    camera_name: Optional[str] = None,
    stride: int = 4,
    max_depth_m: float = 5.0,
) -> Optional[np.ndarray]:
    """Back-project one camera's depth map from a ``RobotObservation``.

    Uses the perception layer's ``CameraModel``; returns ``(N, 3)`` points in
    the robot base frame or None when the observation carries no depth map.
    """
    depth_images = getattr(observation, "depth_images", None) or {}
    if not depth_images:
        return None
    from ..perception.camera_manager import CameraModel
    from ..perception.depth_fusion import point_cloud_from_depth

    names = [camera_name] if camera_name in depth_images else list(depth_images)
    clouds = []
    for name in names:
        calibration = getattr(observation, "calibrations", {}).get(name)
        if calibration is None:
            continue
        model = CameraModel.from_calibration(calibration, name=str(name))
        clouds.append(
            point_cloud_from_depth(
                model, depth_images[name], stride=max(1, int(stride)), max_depth_m=max_depth_m
            )
        )
    if not clouds:
        return None
    clouds = [c for c in clouds if c.size]
    if not clouds:
        return np.zeros((0, 3), dtype=float)
    return np.concatenate(clouds, axis=0)


__all__ = [
    "depth_at_pixel",
    "point_cloud_from_observation",
    "project_point_to_pixel",
    "unproject_pixel_with_depth",
]
