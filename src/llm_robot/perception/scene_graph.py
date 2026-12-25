"""Spatial scene graph built from perceived object states."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Optional, Sequence

import numpy as np

from .object_state import ObjectState


@dataclass(frozen=True)
class SceneEdge:
    """Directed spatial relation between two objects."""

    source: str
    target: str
    relation: str  # "left_of" | "right_of" | "in_front" | "behind" | "on_top_of" | "beside" | "near"
    distance_m: float
    confidence: float = 1.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "source": self.source,
            "target": self.target,
            "relation": self.relation,
            "distance_m": float(self.distance_m),
            "confidence": float(self.confidence),
        }


class SceneGraph:
    """Objects plus their pairwise spatial relations (robot base frame)."""

    def __init__(self, objects: Optional[Sequence[ObjectState]] = None) -> None:
        self.objects: dict[str, ObjectState] = {}
        for obj in objects or []:
            self.add(obj)

    def add(self, obj: ObjectState) -> None:
        if not isinstance(obj, ObjectState):
            raise TypeError(f"expected ObjectState, got {type(obj).__name__}")
        self.objects[obj.object_id] = obj

    def get(self, object_id: str) -> Optional[ObjectState]:
        return self.objects.get(str(object_id))

    def remove(self, object_id: str) -> None:
        self.objects.pop(str(object_id), None)

    def nearest(self, position: Sequence[float], *, max_distance: Optional[float] = None) -> Optional[ObjectState]:
        point = np.asarray(position, dtype=float).reshape(-1)[:3]
        if point.size != 3:
            raise ValueError("position must be 3-D")
        best: Optional[ObjectState] = None
        best_dist = float("inf")
        for obj in self.objects.values():
            dist = float(np.linalg.norm(obj.pose.position - point))
            if dist < best_dist and (max_distance is None or dist <= float(max_distance)):
                best, best_dist = obj, dist
        return best

    def relations(self, *, near_distance_m: float = 0.15, top_tolerance_m: float = 0.02) -> list[SceneEdge]:
        """Compute directed spatial relations for every ordered pair."""
        edges: list[SceneEdge] = []
        items = list(self.objects.values())
        for a in items:
            for b in items:
                if a.object_id == b.object_id:
                    continue
                delta = b.pose.position - a.pose.position
                dist = float(np.linalg.norm(delta[:2]))
                z_gap = float(a.pose.position[2] - b.pose.position[2])
                b_top = float(b.aabb()[1][2])
                a_bottom = float(a.aabb()[0][2])
                if abs(a_bottom - b_top) <= top_tolerance_m and dist <= max(
                    float(np.linalg.norm(b.half_extents[:2])) + float(np.linalg.norm(a.half_extents[:2])),
                    0.1,
                ):
                    edges.append(SceneEdge(a.object_id, b.object_id, "on_top_of", abs(a_bottom - b_top)))
                    continue
                if dist > near_distance_m:
                    continue
                if abs(delta[0]) >= abs(delta[1]):
                    relation = "left_of" if delta[0] < 0 else "right_of"
                else:
                    relation = "in_front" if delta[1] < 0 else "behind"
                if dist <= 0.09:
                    edges.append(SceneEdge(a.object_id, b.object_id, "beside", dist))
                edges.append(SceneEdge(a.object_id, b.object_id, relation, dist))
                edges.append(SceneEdge(a.object_id, b.object_id, "near", dist))
        return edges

    def to_dict(self) -> dict[str, Any]:
        return {
            "objects": {key: obj.to_dict() for key, obj in self.objects.items()},
            "edges": [edge.to_dict() for edge in self.relations()],
        }
