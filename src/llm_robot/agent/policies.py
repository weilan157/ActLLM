"""Post-plan policies for DexSuite instructions: beside offsets and grasp-target refusal."""

from __future__ import annotations

from typing import Optional

import numpy as np

from .schemas import DemoPlan, DemoPlanStep
from .targets import COLOR_LABELS_ZH, _color_name_map, _find_targets_in_order


BESIDE_WORDS = ("边上", "旁边", "一侧", "隔壁", "next to", "beside", "side of")
BESIDE_OFFSET_M = 0.06


def _beside_offset(target: np.ndarray, distance: float = BESIDE_OFFSET_M) -> list[float]:
    """Horizontal offset that puts an object next to `target` rather than on it."""
    vec = np.asarray(target, dtype=float).reshape(-1)
    xy = vec[:2]
    norm = float(np.linalg.norm(xy))
    direction = (-xy / norm) if norm > 1e-3 else np.array([1.0, 0.0], dtype=float)
    return [float(direction[0] * distance), float(direction[1] * distance), 0.0]


def _apply_beside_offsets(
    plan: "DemoPlan",
    instruction: str,
    targets: dict[str, np.ndarray],
) -> "DemoPlan":
    """Give `place` steps a small offset when the instruction says "beside"."""
    lowered = str(instruction).lower()
    if not any(word in lowered for word in BESIDE_WORDS):
        return plan
    for step in plan.steps:
        if step.type != "place" or step.params.get("offset") is not None:
            continue
        target = targets.get(str(step.params.get("target", "")))
        if target is None:
            continue
        step.params["offset"] = _beside_offset(target)
    return plan


def _enforce_grasp_target(
    plan: "DemoPlan",
    instruction: str,
    targets: dict[str, np.ndarray],
    target_graspable: Optional[dict[str, bool]],
    color_map: Optional[dict[str, str]] = None,
) -> "DemoPlan":
    """Refuse to silently swap a requested (un-pickable) target for another object.

    Example: "抓住红色小球到空中" where the red ball is the fixed goal marker.
    The model tends to pick "the nearest graspable object" instead, which looks
    like the robot misunderstood the instruction. If only fixed markers were
    named yet the plan picks something else, replace the plan with a stop.
    """
    if target_graspable is None:
        return plan
    picks = [str(step.params.get("target", "")) for step in plan.steps if step.type == "pick"]
    if not picks:
        return plan
    mentioned = _find_targets_in_order(instruction, targets, color_map)
    if not mentioned:
        return plan
    if any(target_graspable.get(name, True) for name in mentioned):
        # The user did name something graspable - picking it is legitimate.
        return plan
    markers = [name for name in mentioned if target_graspable.get(name) is False]
    if not markers:
        return plan
    colors = color_map if color_map else _color_name_map(targets)
    labels = []
    for name in markers:
        color = colors.get(name)
        prefix = COLOR_LABELS_ZH.get(str(color), "") if color else ""
        labels.append(f"{prefix}{name}" if prefix else name)
    refused = DemoPlan(
        text=(
            f"{'、'.join(labels)} 是固定标记（fixed marker），物理上无法抓取；"
            "不会用其它物体代替，本轮结束。"
        ),
        steps=[
            DemoPlanStep(type="stop", params={}, description="refuse: target is not graspable")
        ],
        source=plan.source,
        latency_ms=plan.latency_ms,
    )
    refused.error = (
        f"instruction asks to grasp {'/'.join(markers)}, which is a fixed marker; "
        f"refused instead of picking {picks[0]}"
    )
    return refused
