"""The *Monitor*: continuous scene-change observation (XR-Harness style).

The Watcher answers "is this skill done?"; the Monitor watches *over time*
and reports what changed unexpectedly: an object moved without a command, a
held object slipped out, the scene got occluded, or a target disappeared.

It is deliberately stateless about planning — it just emits ``MonitorEvent``
records — so the recovery policy (System 2) can decide to re-observe, re-pick
or re-plan.  Only robot-observable data is used (object positions the backend
exposes, gripper closedness, tracking flags); the simulator's task-success
flag is never read.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Mapping, Optional


class MonitorEventKind(str, Enum):
    OBJECT_MOVED = "object_moved"
    OBJECT_DISAPPEARED = "object_disappeared"
    OBJECT_APPEARED = "object_appeared"
    HELD_OBJECT_SLIPPED = "held_object_slipped"
    GRIPPER_EMPTY_WHILE_HOLDING = "gripper_empty_while_holding"
    OCCLUSION = "occlusion"
    NO_CHANGE = "no_change"


@dataclass(frozen=True)
class MonitorEvent:
    kind: MonitorEventKind
    label: str = ""
    detail: str = ""
    magnitude_m: Optional[float] = None

    def as_dict(self) -> dict[str, Any]:
        return {
            "kind": self.kind.value,
            "label": self.label,
            "detail": self.detail,
            "magnitude_m": self.magnitude_m,
        }


@dataclass(frozen=True)
class SceneMonitorConfig:
    """Tunables for what counts as a notable scene change."""

    move_threshold_m: float = 0.02
    slip_threshold_m: float = 0.015
    disappear_px_ratio: float = 0.5
    holding_closedness_gate: float = 0.85


class SceneMonitor:
    """Watches object positions + gripper state between observations.

    Usage::

        monitor = SceneMonitor()
        events = monitor.observe(positions={"red": [x,y,z], ...}, gripper=0.6)
        events2 = monitor.observe(positions={"red": [x,y,z2], ...}, gripper=1.0)

    ``observe`` returns the events detected *at this sample*; the baseline is
    the previous sample (the first call just seeds the baseline).
    """

    def __init__(self, config: Optional[SceneMonitorConfig] = None) -> None:
        self.config = config or SceneMonitorConfig()
        self._last_positions: Optional[dict[str, tuple[float, float, float]]] = None
        self._last_gripper: Optional[float] = None
        self.events: list[MonitorEvent] = []

    def reset(self) -> None:
        self._last_positions = None
        self._last_gripper = None
        self.events = []

    def observe(
        self,
        *,
        positions: Optional[Mapping[str, Any]] = None,
        gripper: Optional[float] = None,
        holding: Optional[bool] = None,
        expected_holding: bool = False,
    ) -> list[MonitorEvent]:
        """Sample the scene and return the notable changes since last time."""
        current = _normalize_positions(positions)
        events: list[MonitorEvent] = []

        if current is not None and self._last_positions is not None:
            for label, xyz in current.items():
                prev = self._last_positions.get(label)
                if prev is None:
                    events.append(
                        MonitorEvent(
                            MonitorEventKind.OBJECT_APPEARED,
                            label=label,
                            detail="object entered the field of view",
                        )
                    )
                    continue
                delta = float(
                    ((xyz[0] - prev[0]) ** 2 + (xyz[1] - prev[1]) ** 2 + (xyz[2] - prev[2]) ** 2)
                    ** 0.5
                )
                if delta >= self.config.move_threshold_m:
                    events.append(
                        MonitorEvent(
                            MonitorEventKind.OBJECT_MOVED,
                            label=label,
                            detail=f"moved {delta * 100:.1f} cm",
                            magnitude_m=round(delta, 5),
                        )
                    )
            for label in self._last_positions:
                if label not in current:
                    events.append(
                        MonitorEvent(
                            MonitorEventKind.OBJECT_DISAPPEARED,
                            label=label,
                            detail="object left the field of view / occluded",
                        )
                    )

        # Gripper-based slip watch: while the controller believes it is
        # holding, a fully-closed gripper means the object slipped out.
        if (
            expected_holding
            and gripper is not None
            and float(gripper) >= self.config.holding_closedness_gate
        ):
            events.append(
                MonitorEvent(
                    MonitorEventKind.GRIPPER_EMPTY_WHILE_HOLDING,
                    detail=f"gripper closedness {float(gripper):.2f} while holding",
                )
            )
        if holding is False and expected_holding:
            events.append(
                MonitorEvent(
                    MonitorEventKind.HELD_OBJECT_SLIPPED,
                    detail="perception reports the object is no longer held",
                )
            )

        if current is not None:
            self._last_positions = current
        self._last_gripper = None if gripper is None else float(gripper)
        self.events.extend(events)
        return events

    def summary(self) -> dict[str, Any]:
        counts: dict[str, int] = {}
        for event in self.events:
            counts[event.kind.value] = counts.get(event.kind.value, 0) + 1
        return {
            "total": len(self.events),
            "by_kind": counts,
            "last_positions": self._last_positions,
            "last_gripper": self._last_gripper,
        }


def _normalize_positions(
    positions: Optional[Mapping[str, Any]]
) -> Optional[dict[str, tuple[float, float, float]]]:
    if not positions:
        return None
    out: dict[str, tuple[float, float, float]] = {}
    for label, value in positions.items():
        try:
            vals = [float(v) for v in list(value)[:3]]
        except (TypeError, ValueError):
            continue
        if len(vals) == 3:
            out[str(label)] = (vals[0], vals[1], vals[2])
    return out or None


__all__ = [
    "MonitorEvent",
    "MonitorEventKind",
    "SceneMonitor",
    "SceneMonitorConfig",
]
