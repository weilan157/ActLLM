"""Structured skill-failure memory (Skill Memory, not just prose lessons).

The round reflection already produces a natural-language lesson; this module
records the *structured* failure signature that makes the lesson selectable by
policy: which skill failed, how, in which view, with what uncertainty, and what
recovery worked.  It is plain JSON-serialisable data so it can be stored,
statistics computed over it, and matched against future failures.
"""

from __future__ import annotations

from typing import Any, Mapping, Optional, Sequence

# Failure classes used to pick a recovery policy deterministically.
FAILURE_TARGET_LOCALIZATION_ERROR = "target_localization_error"
FAILURE_TARGET_OCCLUDED = "target_occluded"
FAILURE_PLACEMENT_HEIGHT_ERROR = "placement_height_error"
FAILURE_OBJECT_SLIPPED = "object_slipped"
FAILURE_GRASP_LOST = "grasp_lost"
FAILURE_ALIGNMENT_NOT_CONVERGED = "alignment_not_converged"
FAILURE_RELEASED_BESIDE_TARGET = "released_beside_target"
FAILURE_UNKNOWN = "unknown"

# Default recovery suggestion per failure class (System 2 policy hint).
DEFAULT_RECOVERY: dict[str, dict[str, str]] = {
    FAILURE_TARGET_LOCALIZATION_ERROR: {
        "action": "switch_camera",
        "hint": "target pixel is unreliable in the current view; switch to a closer camera (wrist) or a second view",
    },
    FAILURE_TARGET_OCCLUDED: {
        "action": "raise_or_change_view",
        "hint": "raise the hover or change view before judging alignment",
    },
    FAILURE_PLACEMENT_HEIGHT_ERROR: {
        "action": "reestimate_support",
        "hint": "support surface height was wrong; re-estimate the supporting object's top plane",
    },
    FAILURE_OBJECT_SLIPPED: {
        "action": "repick",
        "hint": "object slipped out of the gripper; re-pick before placing",
    },
    FAILURE_GRASP_LOST: {
        "action": "repick",
        "hint": "gripper is empty; re-pick the object",
    },
    FAILURE_ALIGNMENT_NOT_CONVERGED: {
        "action": "replan",
        "hint": "alignment did not converge within the budget; re-ground the target and replan",
    },
    FAILURE_RELEASED_BESIDE_TARGET: {
        "action": "reverify_geometry",
        "hint": "released beside the target; check target XY and support height before retrying",
    },
    FAILURE_UNKNOWN: {
        "action": "replan",
        "hint": "inspect the images and replan",
    },
}


def _as_float(value: Any, default: float = 0.0) -> float:
    try:
        out = float(value)
    except (TypeError, ValueError):
        return float(default)
    return out


def _as_int(value: Any, default: int = 0) -> int:
    try:
        return int(value)
    except (TypeError, ValueError):
        return int(default)


def classify_failure(
    *,
    skill: str,
    reason: str = "",
    alignment_gates: Sequence[Mapping[str, Any]] = (),
    holding: Optional[bool] = None,
) -> str:
    """Map an observed failure to a structured failure class (deterministic)."""
    text = str(reason or "").lower()
    gates = list(alignment_gates or ())
    if holding is False:
        return FAILURE_GRASP_LOST
    if "slip" in text or "slipped" in text:
        return FAILURE_OBJECT_SLIPPED
    if "occlud" in text:
        return FAILURE_TARGET_OCCLUDED
    if "budget" in text or "time" in text or "not converged" in text:
        return FAILURE_ALIGNMENT_NOT_CONVERGED
    if "interlock" in text:
        return FAILURE_ALIGNMENT_NOT_CONVERGED
    if "beside" in text or "next to" in text:
        return FAILURE_RELEASED_BESIDE_TARGET
    if "height" in text or "support" in text:
        return FAILURE_PLACEMENT_HEIGHT_ERROR
    if any(bool(g.get("holding") is False) for g in gates):
        return FAILURE_GRASP_LOST
    if any(g.get("action") == "abort" for g in gates) and skill == "place":
        return FAILURE_ALIGNMENT_NOT_CONVERGED
    if "unreachable" in text or "blocked" in text:
        return FAILURE_TARGET_LOCALIZATION_ERROR
    return FAILURE_UNKNOWN


def build_failure_sample(
    *,
    skill: str,
    reason: str = "",
    target_camera: str = "",
    target_pixel: Optional[Sequence[float]] = None,
    target_pixel_width: Optional[float] = None,
    target_pose_uncertainty: Optional[float] = None,
    alignment_gates: Sequence[Mapping[str, Any]] = (),
    holding: Optional[bool] = None,
    physical_result: str = "",
    recovery_camera: str = "",
    recovery_result: str = "",
    extra: Optional[Mapping[str, Any]] = None,
) -> dict[str, Any]:
    """Build one JSON-serialisable failure sample for the skill memory."""
    gates = [dict(g) for g in (alignment_gates or ())]
    failure_type = classify_failure(
        skill=skill, reason=reason, alignment_gates=gates, holding=holding
    )
    last_gate = gates[-1] if gates else {}
    sample: dict[str, Any] = {
        "skill": str(skill),
        "failure_type": failure_type,
        "reason": str(reason or "")[:300],
        "target_camera": str(target_camera or ""),
        "target_pixel_width": (
            None if target_pixel_width is None else round(_as_float(target_pixel_width), 3)
        ),
        "target_pose_uncertainty": (
            None
            if target_pose_uncertainty is None
            else round(_as_float(target_pose_uncertainty), 4)
        ),
        "alignment_verdict": str(
            last_gate.get("proposed_action") or last_gate.get("action") or ""
        ),
        "alignment_attempts": len(gates),
        "holding": None if holding is None else bool(holding),
        "physical_result": str(physical_result or ""),
        "recovery_camera": str(recovery_camera or ""),
        "recovery_result": str(recovery_result or ""),
        "recovery": dict(DEFAULT_RECOVERY.get(failure_type, DEFAULT_RECOVERY[FAILURE_UNKNOWN])),
    }
    if target_pixel is not None:
        try:
            sample["target_pixel"] = [round(float(v), 3) for v in list(target_pixel)[:2]]
        except (TypeError, ValueError):
            sample["target_pixel"] = None
    if extra:
        for key, value in extra.items():
            sample.setdefault(str(key), value)
    return sample


def summarize_failure_samples(samples: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Count failure classes per skill (for policy selection / reporting)."""
    by_skill: dict[str, dict[str, int]] = {}
    by_type: dict[str, int] = {}
    for sample in samples or ():
        skill = str(sample.get("skill", "unknown"))
        kind = str(sample.get("failure_type", FAILURE_UNKNOWN))
        bucket = by_skill.setdefault(skill, {})
        bucket[kind] = bucket.get(kind, 0) + 1
        by_type[kind] = by_type.get(kind, 0) + 1
    return {"total": len(list(samples or ())), "by_skill": by_skill, "by_type": by_type}


__all__ = [
    "DEFAULT_RECOVERY",
    "FAILURE_ALIGNMENT_NOT_CONVERGED",
    "FAILURE_GRASP_LOST",
    "FAILURE_OBJECT_SLIPPED",
    "FAILURE_PLACEMENT_HEIGHT_ERROR",
    "FAILURE_RELEASED_BESIDE_TARGET",
    "FAILURE_TARGET_LOCALIZATION_ERROR",
    "FAILURE_TARGET_OCCLUDED",
    "FAILURE_UNKNOWN",
    "build_failure_sample",
    "classify_failure",
    "summarize_failure_samples",
]
