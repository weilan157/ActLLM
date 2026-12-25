"""Depth-map back-projection and multi-view point fusion (NumPy only)."""

from __future__ import annotations

from typing import Any, Iterable, Sequence

import numpy as np

from .camera_manager import CameraModel


def point_cloud_from_depth(
    camera: CameraModel,
    depth_image: Any,
    *,
    stride: int = 1,
    max_depth_m: float = 5.0,
    min_depth_m: float = 0.02,
) -> np.ndarray:
    """Back-project a depth map into a world-frame point cloud ``(N, 3)``."""
    depth = np.asarray(depth_image, dtype=float)
    if depth.ndim != 2:
        raise ValueError(f"depth image must be 2-D, got shape {depth.shape}")
    step = max(1, int(stride))
    rows = depth[::step, ::step]
    vv, uu = np.mgrid[0 : depth.shape[0] : step, 0 : depth.shape[1] : step]
    d = rows * float(camera.depth_scale)
    valid = np.isfinite(d) & (d > min_depth_m) & (d < max_depth_m)
    if not np.any(valid):
        return np.zeros((0, 3), dtype=float)
    uv = np.stack([uu[valid], vv[valid]], axis=1).astype(float)
    d_valid = d[valid]
    k_inv = np.linalg.inv(camera.intrinsics)
    ones = np.ones((uv.shape[0], 1), dtype=float)
    rays_cam = (k_inv @ np.concatenate([uv, ones], axis=1).T).T
    pts_cam = rays_cam * d_valid[:, None]
    rot = camera.world_to_camera[:3, :3]
    trans = camera.world_to_camera[:3, 3]
    pts_world = (pts_cam - trans[None, :]) @ rot  # rot^T applied row-wise
    return pts_world.astype(float)


def fuse_points(
    clouds: Iterable[Sequence[Sequence[float]]],
    *,
    voxel_size: float = 0.01,
    min_support: int = 1,
) -> np.ndarray:
    """Fuse several point clouds by voxel averaging.

    Points in the same ``voxel_size`` cube are averaged; voxels seen by fewer
    than ``min_support`` views are dropped when ``min_support > 1``.
    """
    size = float(voxel_size)
    if not np.isfinite(size) or size <= 0.0:
        raise ValueError(f"voxel_size must be positive and finite, got {voxel_size!r}")
    buckets: dict[tuple[int, int, int], list[np.ndarray]] = {}
    for cloud in clouds:
        arr = np.asarray(cloud, dtype=float).reshape(-1, 3)
        if arr.shape[0] == 0:
            continue
        arr = arr[np.all(np.isfinite(arr), axis=1)]
        keys = np.floor(arr / size).astype(np.int64)
        for key, point in zip(keys, arr):
            buckets.setdefault((int(key[0]), int(key[1]), int(key[2])), []).append(point)
    out = []
    for points in buckets.values():
        if len(points) < max(1, int(min_support)):
            continue
        out.append(np.mean(np.asarray(points, dtype=float), axis=0))
    if not out:
        return np.zeros((0, 3), dtype=float)
    return np.asarray(out, dtype=float)


def bounding_box_from_cloud(points: Sequence[Sequence[float]]) -> tuple[np.ndarray, np.ndarray]:
    """Axis-aligned bounding box of a point cloud; raises on empty input."""
    arr = np.asarray(points, dtype=float).reshape(-1, 3)
    arr = arr[np.all(np.isfinite(arr), axis=1)]
    if arr.shape[0] == 0:
        raise ValueError("cannot compute a bounding box for an empty cloud")
    return arr.min(axis=0), arr.max(axis=0)
