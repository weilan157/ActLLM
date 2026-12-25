"""The *Watcher*: independent skill-outcome verification (XR-Harness style).

A controller returning "command finished" is NOT proof a skill succeeded.
XR-Harness splits the judgement into three layers; this module encodes the
same split so ActLLM's placement/pick success is never inferred from a
control receipt alone:

    1. command completion  - did the skill's phases end as requested?
    2. physical state      - is the object actually where it should be?
    3. task completion     - are the scene relations + stability satisfied?

Only layer 2/3 evidence (vision / depth / contact / tracked pose) can set a
verdict; layer 1 is necessary but never sufficient.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Mapping, Optional, Sequence


class VerificationVerdict(str, Enum):
    PASS = "pass"
    FAIL = "fail"
    UNKNOWN = "unknown"


@dataclass(frozen=True)
class VerificationReport:
    """One Watcher verdict with the evidence that produced it."""

    verdict: VerificationVerdict
    layer: int = 1  # 1=command, 2=physical contact, 3=task relation
    evidence: str = ""
    reasons: tuple[str, ...] = ()

    def as_dict(self) -> dict[str, Any]:
        return {
            "verdict": self.verdict.value,
            "layer": int(self.layer),
            "evidence": self.evidence,
            "reasons": list(self.reasons),
        }


@dataclass(frozen=True)
class PlacementVerification:
    """Structured check of a place/stack result."""

    object_on_target_support: bool = False
    object_is_stable: bool = False
    gripper_released: bool = False
    object_remains_after_retreat: bool = False
    object_xy_error_m: Optional[float] = None
    object_height_m: Optional[float] = None
    target_height_m: Optional[float] = None
    reasons: tuple[str, ...] = field(default_factory=tuple)

    def as_dict(self) -> dict[str, Any]:
        return {
            "object_on_target_support": self.object_on_target_support,
            "object_is_stable": self.object_is_stable,
            "gripper_released": self.gripper_released,
            "object_remains_after_retreat": self.object_remains_after_retreat,
            "object_xy_error_m": self.object_xy_error_m,
            "object_height_m": self.object_height_m,
            "target_height_m": self.target_height_m,
            "reasons": list(self.reasons),
        }

    @property
    def success(self) -> bool:
        return (
            self.object_on_target_support
            and self.object_is_stable
            and self.gripper_released
        )


def verify_place(
    *,
    object_xyz: Optional[Sequence[float]],
    target_xyz: Optional[Sequence[float]],
    target_size_m: Optional[Sequence[float]] = None,
    gripper: Optional[float] = None,
    object_velocity_m_s: Optional[float] = None,
    was_moved_after_retreat: Optional[bool] = None,
    xy_tolerance_m: float = 0.03,
    z_tolerance_m: float = 0.035,
    max_velocity_m_s: float = 0.05,
) -> PlacementVerification:
    """Check whether a held object really landed on the target support.

    ``object_on_target_support`` uses the 3-D resting height, not just 2-D
    pixel proximity (the XR-Harness Watcher point): a stack must sit one object
    height above the support's centre, not merely be close in XY.

    All inputs are perception / robot-observable (object pose from vision or
    the simulator's tracked pose; gripper closedness; velocity).  Missing
    inputs yield ``False`` with an explicit reason.
    """
    reasons: list[str] = []
    if object_xyz is None or target_xyz is None:
        return PlacementVerification(reasons=("object or target pose unavailable",))
    obj = _as_vec3(object_xyz)
    tgt = _as_vec3(target_xyz)
    if obj is None or tgt is None:
        return PlacementVerification(reasons=("non-finite object/target pose",))

    size = _as_vec3(target_size_m) if target_size_m is not None else None
    height = float(size[2]) if size is not None and size[2] > 0 else None
    expected_z = tgt[2] + (height if height is not None else 0.0)
    xy_error = float(((obj[0] - tgt[0]) ** 2 + (obj[1] - tgt[1]) ** 2) ** 0.5)
    z_error = abs(float(obj[2]) - expected_z)

    on_support = xy_error <= xy_tolerance_m and z_error <= z_tolerance_m
    if not on_support:
        reasons.append(
            f"rest pose off target: xy {xy_error * 100:.1f} cm, z {z_error * 100:.1f} cm"
        )
    stable = True
    if object_velocity_m_s is not None:
        stable = float(object_velocity_m_s) <= max_velocity_m_s
        if not stable:
            reasons.append(f"object still moving ({float(object_velocity_m_s):.3f} m/s)")
    released = bool(gripper is not None and float(gripper) <= 0.25)
    if gripper is None:
        reasons.append("gripper state unavailable")
    elif not released:
        reasons.append(f"gripper still closed ({float(gripper):.2f})")
    remains = True if was_moved_after_retreat is None else not bool(was_moved_after_retreat)
    if not remains:
        reasons.append("object moved after the retreat")
    return PlacementVerification(
        object_on_target_support=bool(on_support),
        object_is_stable=bool(stable),
        gripper_released=bool(released),
        object_remains_after_retreat=bool(remains),
        object_xy_error_m=round(xy_error, 5),
        object_height_m=round(float(obj[2]), 5),
        target_height_m=round(float(tgt[2]), 5),
        reasons=tuple(reasons),
    )


class SkillVerifier:
    """The *Watcher* — verifies skill outcomes from physical evidence.

    Usage::

        watcher = SkillVerifier()
        report = watcher.verify(step_type="place", observation=obs, ...)

    The verifier never decides safety (that is System 0's release interlock);
    it only reports whether the physical outcome matches the request.
    """

    def __init__(self, *, xy_tolerance_m: float = 0.03, z_tolerance_m: float = 0.035) -> None:
        self.xy_tolerance_m = float(xy_tolerance_m)
        self.z_tolerance_m = float(z_tolerance_m)

    def verify_place(self, **kwargs: Any) -> PlacementVerification:
        kwargs.setdefault("xy_tolerance_m", self.xy_tolerance_m)
        kwargs.setdefault("z_tolerance_m", self.z_tolerance_m)
        return verify_place(**kwargs)

    def verify_pick(
        self,
        *,
        gripper: Optional[float],
        object_lifted: Optional[bool],
        object_in_hand: Optional[bool] = None,
    ) -> VerificationReport:
        """Layer-2/3 check that a pick actually acquired the object."""
        reasons: list[str] = []
        if object_in_hand is None and object_lifted is None:
            return VerificationReport(
                VerificationVerdict.UNKNOWN,
                layer=2,
                reasons=("no lift/hold evidence",),
            )
        lifted = bool(object_lifted) if object_lifted is not None else bool(object_in_hand)
        held = bool(object_in_hand) if object_in_hand is not None else lifted
        if not lifted:
            reasons.append("object did not rise with the gripper")
        if not held:
            reasons.append("object not between the fingers")
        if gripper is not None and float(gripper) >= 0.98 and not lifted:
            reasons.append("gripper fully closed on empty air")
        verdict = (
            VerificationVerdict.PASS
            if (lifted and held and not reasons)
            else VerificationVerdict.FAIL
        )
        return VerificationReport(
            verdict,
            layer=3,
            evidence="lift/hold from images + gripper state",
            reasons=tuple(reasons),
        )

    def from_observation(self, step: Any, observation: Any) -> VerificationReport:
        """Best-effort verification using only what the observation exposes.

        Backends without ground truth (real hardware) will usually return
        ``UNKNOWN`` here; the LLM watcher / alignment gate decides instead.
        """
        get = (
            observation.get
            if isinstance(observation, Mapping)
            else (lambda key, default=None: getattr(observation, key, default))
        )
        step_type = str(getattr(step, "type", "") or get("type", ""))
        gripper = get("gripper", None)
        if step_type == "pick":
            obj_pos = get("tracked_object_xyz", None) or get("object_position", None)
            target = getattr(step, "params", {}).get("target_xyz") if hasattr(step, "params") else None
            lifted = None
            if obj_pos is not None and target is not None:
                lifted = float(obj_pos[2]) > float(target[2]) + 0.01
            return self.verify_pick(gripper=gripper, object_lifted=lifted)
        return VerificationReport(
            VerificationVerdict.UNKNOWN,
            layer=1,
            reasons=(f"no verifier for step type {step_type!r}",),
        )


def _as_vec3(value: Any) -> Optional[tuple[float, float, float]]:
    try:
        vals = [float(v) for v in list(value)[:3]]
    except (TypeError, ValueError):
        return None
    if len(vals) < 3:
        return None
    return (vals[0], vals[1], vals[2])


__all__ = [
    "PlacementVerification",
    "SkillVerifier",
    "VerificationReport",
    "VerificationVerdict",
    "verify_place",
]
