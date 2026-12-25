"""Scene Memory: structured, searchable task experience (XR-Harness style).

The user's stacking experiments produced a clear, reusable fact: a *front*
view click on a small cube gave a large localisation error, while a *wrist*
view + recovery worked.  ``skill_memory`` stores that as prose-ish samples;
``SceneMemory`` stores it as a **structured record** that can be filtered and
re-ranked, with the explicit rule that history is guidance only — it never
replaces current evidence and its old coordinates must never be reused as
targets.

Record shape (JSON-friendly)::

    {
      "task": "stack_object", "object": "red_cube", "target": "blue_cube",
      "camera": "front", "target_pixel_width": 10, "outcome": "failed",
      "failure_type": "target_localization_error",
      "recovery": {"camera": "wrist", "outcome": "success"},
      "device": "franka+robotiq", "calibration_version": "…",
      "object_size_m": 0.05, "occlusion": 0.2,
      "localization_uncertainty_m": 0.03,
      "skill": "place", "stage": "align_gate",
      "vision_agrees_physics": false,
    }
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Iterable, Mapping, Optional


@dataclass
class SceneMemoryEntry:
    """One structured task-experience record."""

    task: str = ""
    object: str = ""
    target: str = ""
    camera: str = ""
    target_pixel_width: Optional[float] = None
    outcome: str = ""  # "success" | "failed" | "partial"
    failure_type: str = ""
    recovery_camera: str = ""
    recovery_outcome: str = ""
    device: str = ""
    calibration_version: str = ""
    object_size_m: Optional[float] = None
    occlusion: Optional[float] = None
    localization_uncertainty_m: Optional[float] = None
    skill: str = ""
    stage: str = ""
    vision_agrees_physics: Optional[bool] = None
    notes: str = ""
    extra: dict[str, Any] = field(default_factory=dict)

    def as_dict(self) -> dict[str, Any]:
        out = asdict(self)
        out["recovery"] = {
            "camera": self.recovery_camera,
            "outcome": self.recovery_outcome,
        }
        return out

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> "SceneMemoryEntry":
        recovery = payload.get("recovery") or {}
        if not isinstance(recovery, Mapping):
            recovery = {}
        return cls(
            task=str(payload.get("task", "")),
            object=str(payload.get("object", "")),
            target=str(payload.get("target", "")),
            camera=str(payload.get("camera", "")),
            target_pixel_width=_opt_float(payload.get("target_pixel_width")),
            outcome=str(payload.get("outcome", "")),
            failure_type=str(payload.get("failure_type", "")),
            recovery_camera=str(
                payload.get("recovery_camera", recovery.get("camera", ""))
            ),
            recovery_outcome=str(
                payload.get("recovery_outcome", recovery.get("outcome", ""))
            ),
            device=str(payload.get("device", "")),
            calibration_version=str(payload.get("calibration_version", "")),
            object_size_m=_opt_float(payload.get("object_size_m")),
            occlusion=_opt_float(payload.get("occlusion")),
            localization_uncertainty_m=_opt_float(payload.get("localization_uncertainty_m")),
            skill=str(payload.get("skill", "")),
            stage=str(payload.get("stage", "")),
            vision_agrees_physics=payload.get("vision_agrees_physics"),
            notes=str(payload.get("notes", "")),
            extra=dict(payload.get("extra", {}) or {}),
        )


def _opt_float(value: Any) -> Optional[float]:
    if value is None:
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


class SceneMemory:
    """A searchable store of task experiences (in-memory + optional JSON)."""

    def __init__(self, entries: Optional[Iterable[SceneMemoryEntry]] = None) -> None:
        self._entries: list[SceneMemoryEntry] = list(entries or [])

    def __len__(self) -> int:
        return len(self._entries)

    def add(self, entry: SceneMemoryEntry) -> None:
        self._entries.append(entry)

    def record(self, **kwargs: Any) -> SceneMemoryEntry:
        """Add one entry from keyword fields (extra unknown keys -> extra)."""
        known = {k: kwargs.pop(k) for k in list(kwargs) if k in _ENTRY_FIELDS}
        entry = SceneMemoryEntry(**known)
        if kwargs:
            entry.extra = dict(kwargs)
        self._entries.append(entry)
        return entry

    def entries(self) -> list[SceneMemoryEntry]:
        return list(self._entries)

    def search(
        self,
        *,
        task: str = "",
        object: str = "",
        target: str = "",
        camera: str = "",
        outcome: str = "",
        failure_type: str = "",
        skill: str = "",
        limit: int = 10,
    ) -> list[SceneMemoryEntry]:
        """Filter entries by structured fields (empty = don't filter)."""
        matches = []
        for entry in self._entries:
            if task and entry.task != task:
                continue
            if object and entry.object != object:
                continue
            if target and entry.target != target:
                continue
            if camera and entry.camera != camera:
                continue
            if outcome and entry.outcome != outcome:
                continue
            if failure_type and entry.failure_type != failure_type:
                continue
            if skill and entry.skill != skill:
                continue
            matches.append(entry)
        return matches[-max(1, int(limit)) :]

    def recommend_camera(
        self, *, task: str = "", object: str = "", target: str = "", skill: str = ""
    ) -> dict[str, Any]:
        """Suggest a camera based on past success/failure for this task.

        Guidance only: returns a recommendation + confidence from counts, and
        never any coordinates.  The rule from XR-Harness is explicit — history
        must not replace current evidence.
        """
        success: dict[str, int] = {}
        failure: dict[str, int] = {}
        for entry in self._entries:
            if task and entry.task != task:
                continue
            if object and entry.object != object:
                continue
            if target and entry.target != target:
                continue
            if skill and entry.skill != skill:
                continue
            cam = entry.camera or ""
            if not cam:
                continue
            if entry.outcome == "success":
                success[cam] = success.get(cam, 0) + 1
            elif entry.outcome == "failed":
                failure[cam] = failure.get(cam, 0) + 1
        candidates = set(success) | set(failure)
        if not candidates:
            return {"camera": "", "confidence": 0.0, "counts": {}}
        scored = {
            cam: (success.get(cam, 0), failure.get(cam, 0)) for cam in candidates
        }
        best = max(
            scored,
            key=lambda cam: (scored[cam][0], -scored[cam][1]),
        )
        total = sum(sum(v) for v in scored.values())
        confidence = round(scored[best][0] / total, 3) if total else 0.0
        return {
            "camera": best,
            "confidence": confidence,
            "counts": {cam: {"success": s, "failed": f} for cam, (s, f) in scored.items()},
            "guidance_only": True,
        }

    def summary(self) -> dict[str, Any]:
        by_outcome: dict[str, int] = {}
        by_failure: dict[str, int] = {}
        by_camera: dict[str, int] = {}
        for entry in self._entries:
            by_outcome[entry.outcome] = by_outcome.get(entry.outcome, 0) + 1
            if entry.failure_type:
                by_failure[entry.failure_type] = by_failure.get(entry.failure_type, 0) + 1
            if entry.camera:
                by_camera[entry.camera] = by_camera.get(entry.camera, 0) + 1
        return {
            "total": len(self._entries),
            "by_outcome": by_outcome,
            "by_failure": by_failure,
            "by_camera": by_camera,
        }

    def to_json(self) -> str:
        return json.dumps([entry.as_dict() for entry in self._entries], ensure_ascii=False)

    @classmethod
    def from_json(cls, text: str) -> "SceneMemory":
        payload = json.loads(text or "[]")
        if not isinstance(payload, list):
            payload = []
        return cls(
            SceneMemoryEntry.from_dict(item)
            for item in payload
            if isinstance(item, Mapping)
        )

    def save(self, path: str | Path) -> None:
        Path(path).write_text(self.to_json(), encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path) -> "SceneMemory":
        p = Path(path)
        if not p.exists():
            return cls()
        return cls.from_json(p.read_text(encoding="utf-8"))


_ENTRY_FIELDS = frozenset(SceneMemoryEntry.__dataclass_fields__.keys()) - {"extra"}


__all__ = ["SceneMemory", "SceneMemoryEntry"]
