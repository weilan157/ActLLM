"""JSON extraction and response parsing for the DexSuite planning agent."""

from __future__ import annotations

import json
import re
from typing import Any, Optional

import numpy as np

from .schemas import DemoPlan, DemoPlanStep, FeedbackDecision
from .validation import _validate_steps


def _extract_json_object(raw: str) -> dict[str, Any]:
    text = raw.strip()
    fence = re.search(r"```(?:json)?\s*(.*?)```", text, flags=re.DOTALL)
    if fence:
        text = fence.group(1).strip()
    try:
        parsed = json.loads(text)
    except json.JSONDecodeError:
        start = text.find("{")
        end = text.rfind("}")
        if start < 0 or end <= start:
            raise ValueError(f"response contains no JSON object: {raw[:200]!r}")
        parsed = json.loads(text[start : end + 1])
    if not isinstance(parsed, dict):
        raise ValueError("planner response JSON must be an object")
    return parsed


def parse_plan_response(
    raw: str,
    *,
    workspace_min: np.ndarray,
    workspace_max: np.ndarray,
    targets: dict[str, np.ndarray],
    latency_ms: float = 0.0,
    source: str = "deepseek",
    target_colors: Optional[dict[str, str]] = None,
    target_graspable: Optional[dict[str, bool]] = None,
) -> DemoPlan:
    payload = _extract_json_object(raw)
    steps = _validate_steps(
        payload.get("steps"),
        workspace_min=workspace_min,
        workspace_max=workspace_max,
        targets=targets,
        color_map=target_colors,
        target_graspable=target_graspable,
    )
    return DemoPlan(
        text=str(payload.get("text", "")),
        steps=steps,
        source=source,
        latency_ms=latency_ms,
    )


def parse_feedback_response(
    raw: str,
    *,
    workspace_min: np.ndarray,
    workspace_max: np.ndarray,
    targets: dict[str, np.ndarray],
    latency_ms: float = 0.0,
    source: str = "deepseek",
    target_colors: Optional[dict[str, str]] = None,
    target_graspable: Optional[dict[str, bool]] = None,
) -> FeedbackDecision:
    payload = _extract_json_object(raw)
    success = bool(payload.get("success", False))
    reason = str(payload.get("reason", ""))
    raw_steps = payload.get("steps") or []
    steps: list[DemoPlanStep] = []
    if raw_steps:
        steps = _validate_steps(
            raw_steps,
            workspace_min=workspace_min,
            workspace_max=workspace_max,
            targets=targets,
            color_map=target_colors,
            target_graspable=target_graspable,
        )
    return FeedbackDecision(
        success=success,
        reason=reason,
        steps=steps,
        source=source,
        latency_ms=latency_ms,
    )


def parse_verify_response(
    raw: str,
    *,
    workspace_min: np.ndarray,
    workspace_max: np.ndarray,
    targets: dict[str, np.ndarray],
    latency_ms: float = 0.0,
    source: str = "deepseek",
    target_colors: Optional[dict[str, str]] = None,
    target_graspable: Optional[dict[str, bool]] = None,
    model: str = "",
) -> FeedbackDecision:
    """Parse the final verification reply (`aligned` or `success`)."""
    payload = _extract_json_object(raw)
    if "aligned" in payload:
        success = bool(payload.get("aligned"))
    else:
        success = bool(payload.get("success", False))
    reason = str(payload.get("reason", ""))
    raw_steps = payload.get("steps") or []
    steps: list[DemoPlanStep] = []
    if raw_steps:
        steps = _validate_steps(
            raw_steps,
            workspace_min=workspace_min,
            workspace_max=workspace_max,
            targets=targets,
            color_map=target_colors,
            target_graspable=target_graspable,
        )
    return FeedbackDecision(
        success=success,
        reason=reason,
        steps=steps,
        source=source,
        latency_ms=latency_ms,
        model=model,
    )
