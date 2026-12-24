"""Validation and normalization of model-emitted DexSuite skill steps."""

from __future__ import annotations

from typing import Any, Optional

import numpy as np

from .schemas import ALLOWED_STEP_TYPES, MAX_PLAN_STEPS, DemoPlanStep
from .targets import _resolve_target_name


def _validate_steps(
    steps: Any,
    *,
    workspace_min: np.ndarray,
    workspace_max: np.ndarray,
    targets: dict[str, np.ndarray],
    color_map: Optional[dict[str, str]] = None,
    target_graspable: Optional[dict[str, bool]] = None,
) -> list[DemoPlanStep]:
    if not isinstance(steps, list) or not steps:
        raise ValueError("plan must contain a non-empty 'steps' list")
    if len(steps) > MAX_PLAN_STEPS:
        raise ValueError(f"plan has {len(steps)} steps, maximum is {MAX_PLAN_STEPS}")
    lo = np.asarray(workspace_min, dtype=float).reshape(-1)
    hi = np.asarray(workspace_max, dtype=float).reshape(-1)
    validated: list[DemoPlanStep] = []
    for index, item in enumerate(steps):
        if not isinstance(item, dict):
            raise ValueError(f"step {index} must be an object")
        step_type = str(item.get("type", ""))
        if step_type not in ALLOWED_STEP_TYPES:
            raise ValueError(f"step {index} has unsupported type {step_type!r}")
        params = item.get("params", {}) or {}
        if not isinstance(params, dict):
            raise ValueError(f"step {index} params must be an object")
        clean: dict[str, Any] = {}
        if step_type == "move":
            relative = bool(params.get("relative")) or any(
                key in params for key in ("dx", "dy", "dz")
            )
            if relative:
                try:
                    delta = [
                        float(params.get("dx", 0.0)),
                        float(params.get("dy", 0.0)),
                        float(params.get("dz", 0.0)),
                    ]
                except (TypeError, ValueError) as exc:
                    raise ValueError(
                        f"step {index} relative move requires numeric dx, dy, dz"
                    ) from exc
                if not all(np.isfinite(v) for v in delta):
                    raise ValueError(f"step {index} relative move deltas must be finite")
                delta = [float(np.clip(v, -0.6, 0.6)) for v in delta]
                clean = {"relative": True, "dx": delta[0], "dy": delta[1], "dz": delta[2]}
            else:
                try:
                    xyz = [float(params["x"]), float(params["y"]), float(params.get("z", 0.2))]
                except (KeyError, TypeError, ValueError) as exc:
                    raise ValueError(f"step {index} move requires numeric x, y (and optional z)") from exc
                if not all(np.isfinite(v) for v in xyz):
                    raise ValueError(f"step {index} move coordinates must be finite")
                for axis in range(3):
                    if lo.size > axis and hi.size > axis:
                        xyz[axis] = float(np.clip(xyz[axis], lo[axis], hi[axis]))
                clean = {"x": xyz[0], "y": xyz[1], "z": xyz[2]}
        elif step_type == "grip":
            try:
                value = float(params.get("value", 0.0))
            except (TypeError, ValueError) as exc:
                raise ValueError(f"step {index} grip value must be numeric") from exc
            if not np.isfinite(value):
                raise ValueError(f"step {index} grip value must be finite")
            clean = {"value": float(np.clip(value, 0.0, 1.0))}
        elif step_type == "wait":
            try:
                duration = float(params.get("duration_s", 0.5))
            except (TypeError, ValueError) as exc:
                raise ValueError(f"step {index} wait duration must be numeric") from exc
            if not np.isfinite(duration):
                raise ValueError(f"step {index} wait duration must be finite")
            clean = {"duration_s": float(np.clip(duration, 0.0, 3.0))}
        elif step_type in ("pick", "place"):
            target = str(params.get("target", "")).strip()
            resolved = _resolve_target_name(target, targets, color_map) or target
            if (
                step_type == "pick"
                and target_graspable is not None
                and resolved in target_graspable
                and not target_graspable[resolved]
            ):
                raise ValueError(
                    f"step {index} cannot pick {resolved!r}: it is a fixed marker, not a graspable object"
                )
            clean = {"target": resolved}
            if "approach_dz" in params:
                try:
                    clean["approach_dz"] = float(params["approach_dz"])
                except (TypeError, ValueError):
                    pass
            if step_type == "place" and params.get("offset") is not None:
                offset = params["offset"]
                try:
                    if isinstance(offset, dict):
                        delta = [
                            float(offset.get("dx", 0.0)),
                            float(offset.get("dy", 0.0)),
                            float(offset.get("dz", 0.0)),
                        ]
                    else:
                        seq = list(offset)
                        delta = [
                            float(seq[0]),
                            float(seq[1]),
                            float(seq[2]) if len(seq) > 2 else 0.0,
                        ]
                except (TypeError, ValueError, IndexError):
                    delta = []
                if len(delta) == 3 and all(np.isfinite(v) for v in delta):
                    clean["offset"] = [float(np.clip(v, -0.2, 0.2)) for v in delta]
        validated.append(
            DemoPlanStep(type=step_type, params=clean, description=str(item.get("description", "")))
        )
    return validated
