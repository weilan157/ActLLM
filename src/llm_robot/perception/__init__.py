"""Perception layer for ActLLM: camera geometry, object state, scene graph.

Layers (see docs/ARCHITECTURE.md):

* ``object_state``: world-frame object description (SE(3) pose, dimensions,
  velocities, grasp regions, confidence) independent of any simulator.
* ``camera_manager``: calibrated pinhole camera model and pixel/depth
  unprojection with uncertainty estimates.
* ``depth_fusion``: multi-view point back-projection and fusion.
* ``scene_graph``: lightweight graph of objects and their spatial relations.

Pure NumPy: no torch, Qt, dexsuite or simulator imports.
"""

from __future__ import annotations

from .camera_manager import CameraManager, CameraModel, UnprojectionResult
from .depth_fusion import bounding_box_from_cloud, fuse_points, point_cloud_from_depth
from .object_state import ObjectState, PoseSE3
from .scene_graph import SceneEdge, SceneGraph

__all__ = [
    "CameraManager",
    "CameraModel",
    "ObjectState",
    "PoseSE3",
    "SceneEdge",
    "SceneGraph",
    "UnprojectionResult",
    "bounding_box_from_cloud",
    "fuse_points",
    "point_cloud_from_depth",
]
