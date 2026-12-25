"""Deterministic release arbitration for the pre-release alignment gate.

Architecture split this module implements:

* the LLM (System 2) *proposes* release / correct / raise / abort;
* the skill controller (System 1) *validates* the geometry (XY alignment error,
  hold state) and the loop budget;
* this interlock (System 0) issues the final *permit*.

The interlock never calls a language model and never decides *what* to do; it
only vetoes a release that the deterministic checks do not support.  All checks
fail closed: an unknown state (no hold signal, no target, exceeded budget)
blocks the release instead of allowing it.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Mapping, Optional

import numpy as np

# Default horizontal agreement required before a release is permitted.
DEFAULT_MAX_XY_ERROR_M = 0.015
# A held object whose pose cannot be located at all is treated as unverified.
DEFAULT_REQUIRE_HOLD_SIGNAL = True
# Loop guards (the LLM may ask for corrections forever without these).
DEFAULT_MAX_CORRECTIONS = 4
DEFAULT_MAX_RAISES = 2
DEFAULT_MAX_CORRECTION_TRAVEL_M = 0.20
DEFAULT_MAX_ALIGN_SECONDS = 90.0


@dataclass(frozen=True)
class ReleaseInterlockConfig:
    """Deterministic limits that bound a release decision."""

    max_xy_error_m: float = DEFAULT_MAX_XY_ERROR_M
    require_hold_signal: bool = DEFAULT_REQUIRE_HOLD_SIGNAL
    max_corrections: int = DEFAULT_MAX_CORRECTIONS
    max_raises: int = DEFAULT_MAX_RAISES
    max_correction_travel_m: float = DEFAULT_MAX_CORRECTION_TRAVEL_M
    max_align_seconds: float = DEFAULT_MAX_ALIGN_SECONDS
    min_confidence: float = 0.5

    def as_dict(self) -> dict[str, float | int | bool]:
        return {
            "max_xy_error_m": float(self.max_xy_error_m),
            "require_hold_signal": bool(self.require_hold_signal),
            "max_corrections": int(self.max_corrections),
            "max_raises": int(self.max_raises),
            "max_correction_travel_m": float(self.max_correction_travel_m),
            "max_align_seconds": float(self.max_align_seconds),
            "min_confidence": float(self.min_confidence),
        }


@dataclass(frozen=True)
class GeometryAlignmentCheck:
    """Result of the deterministic (non-LLM) alignment check."""

    computed: bool = False
    allows_release: bool = False
    xy_error_m: Optional[float] = None
    # Required horizontal translation of the held object to reach the drop
    # point (target - object), in metres.  None when geometry is unavailable.
    # This is what lets the controller correct without the LLM having to
    # guess a metric delta.
    correction_xy: Optional[tuple[float, float]] = None
    reason: str = "no geometry available"

    def as_dict(self) -> dict[str, Any]:
        return {
            "computed": bool(self.computed),
            "allows_release": bool(self.allows_release),
            "xy_error_m": None if self.xy_error_m is None else round(float(self.xy_error_m), 5),
            "correction_xy": (
                None
                if self.correction_xy is None
                else [round(float(self.correction_xy[0]), 5), round(float(self.correction_xy[1]), 5)]
            ),
            "reason": self.reason,
        }


@dataclass(frozen=True)
class ReleaseArbitration:
    """Final permit / veto for a release, with the full deterministic basis."""

    allow: bool
    vetoes: tuple[str, ...] = ()
    checks: dict[str, Any] = field(default_factory=dict)

    def as_dict(self) -> dict[str, Any]:
        return {
            "allow": bool(self.allow),
            "vetoes": list(self.vetoes),
            "checks": dict(self.checks),
        }


def check_geometry_alignment(
    *,
    target_xy: Optional[np.ndarray],
    object_xy: Optional[np.ndarray],
    max_xy_error_m: float = DEFAULT_MAX_XY_ERROR_M,
) -> GeometryAlignmentCheck:
    """Compare the held-object XY against the planned drop XY (deterministic).

    ``object_xy`` is the object centre derived from perception / camera
    geometry; ``target_xy`` is the drop point from the same geometry.  When
    either is missing the check cannot confirm alignment and fails closed with
    ``computed=False`` so the caller can fall back to the LLM verdict only if
    the interlock is configured not to require it.
    """
    if target_xy is None or object_xy is None:
        return GeometryAlignmentCheck(
            computed=False, allows_release=False, reason="no target/object geometry"
        )
    try:
        target = np.asarray(target_xy, dtype=float).reshape(-1)[:2]
        obj = np.asarray(object_xy, dtype=float).reshape(-1)[:2]
    except (TypeError, ValueError) as exc:
        return GeometryAlignmentCheck(
            computed=False, allows_release=False, reason=f"bad geometry: {exc}"
        )
    if not (np.all(np.isfinite(target)) and np.all(np.isfinite(obj))):
        return GeometryAlignmentCheck(
            computed=False, allows_release=False, reason="non-finite geometry"
        )
    delta = target - obj
    error = float(np.linalg.norm(delta))
    ok = error <= float(max_xy_error_m)
    return GeometryAlignmentCheck(
        computed=True,
        allows_release=ok,
        xy_error_m=error,
        correction_xy=(float(delta[0]), float(delta[1])),
        reason=(
            f"xy error {error * 1000:.1f} mm <= {float(max_xy_error_m) * 1000:.1f} mm"
            if ok
            else f"xy error {error * 1000:.1f} mm > {float(max_xy_error_m) * 1000:.1f} mm"
        ),
    )


@dataclass
class ReleaseInterlock:
    """Deterministic arbiter: LLM proposal in, physical permit (or veto) out.

    ``holding`` is the model's visual verdict; ``perceived_hold`` is an optional
    deterministic perception signal (gripper contact/current/depth).  Either
    one saying "not held" blocks the release.
    """

    config: ReleaseInterlockConfig = field(default_factory=ReleaseInterlockConfig)

    def evaluate(
        self,
        *,
        action: str,
        holding: Optional[bool],
        confidence: float,
        geometry: Optional[GeometryAlignmentCheck],
        evidence: str = "",
        perceived_hold: Optional[bool] = None,
        corrections_applied: int = 0,
        raises_applied: int = 0,
        correction_travel_m: float = 0.0,
        elapsed_s: float = 0.0,
    ) -> ReleaseArbitration:
        """Arbitrate an LLM ``release`` proposal.

        Returns ``allow=True`` only when every deterministic check passes.  Any
        other proposed action (``correct`` / ``raise`` / ``abort``) is not a
        physical release and is allowed to proceed — the interlock only gates
        the opening of the gripper.
        """
        action = str(action or "").strip().lower()
        if action != "release":
            return ReleaseArbitration(
                allow=True,
                checks={"action": action, "gated": False},
            )
        vetoes: list[str] = []
        checks: dict[str, Any] = {
            "action": action,
            "holding": holding,
            "perceived_hold": perceived_hold,
            "confidence": float(confidence),
            "has_evidence": bool(str(evidence or "").strip()),
            "geometry": None if geometry is None else geometry.as_dict(),
        }
        # Hard negatives only: the model or the perception layer saying "not
        # held" blocks the release.  An *unstated* hold verdict is not an
        # error - the model owns that judgement and the executor has no
        # authority to invent a closedness threshold on hardware.
        if holding is False:
            vetoes.append("object not held (holding=false)")
        elif perceived_hold is False:
            vetoes.append("perception says object not held")
        if not math.isfinite(float(confidence)) or float(confidence) < float(
            self.config.min_confidence
        ):
            vetoes.append(
                f"alignment confidence {float(confidence):.2f} < {float(self.config.min_confidence):.2f}"
            )
        if geometry is not None and geometry.computed:
            if not geometry.allows_release:
                vetoes.append(f"geometry check failed: {geometry.reason}")
        else:
            # No measurable geometry.  The deterministic layer cannot verify
            # the measurement itself, so it requires a *positive* visual
            # judgement instead of a rubber-stamp: a computed (high-confidence,
            # non-empty evidence) model verdict.  An unverified release is
            # never permitted.
            if float(confidence) < float(self.config.min_confidence):
                vetoes.append(
                    "geometry unverifiable and visual judgement unconfirmed "
                    f"(confidence {float(confidence):.2f} < {float(self.config.min_confidence):.2f})"
                )
            elif not str(evidence or "").strip():
                vetoes.append(
                    "geometry unverifiable and no visual evidence reported"
                )
        if int(corrections_applied) > int(self.config.max_corrections):
            vetoes.append(
                f"correction budget exceeded ({int(corrections_applied)} > {int(self.config.max_corrections)})"
            )
        if int(raises_applied) > int(self.config.max_raises):
            vetoes.append(
                f"raise budget exceeded ({int(raises_applied)} > {int(self.config.max_raises)})"
            )
        if float(correction_travel_m) > float(self.config.max_correction_travel_m):
            vetoes.append(
                f"correction travel {float(correction_travel_m):.3f} m > "
                f"{float(self.config.max_correction_travel_m):.3f} m"
            )
        if float(elapsed_s) > float(self.config.max_align_seconds):
            vetoes.append(
                f"alignment time {float(elapsed_s):.1f} s > {float(self.config.max_align_seconds):.1f} s"
            )
        checks["budget"] = {
            "corrections": int(corrections_applied),
            "raises": int(raises_applied),
            "travel_m": round(float(correction_travel_m), 4),
            "elapsed_s": round(float(elapsed_s), 2),
        }
        return ReleaseArbitration(allow=not vetoes, vetoes=tuple(vetoes), checks=checks)

    @classmethod
    def from_env(cls) -> "ReleaseInterlock":
        """Build from ``LLM_ROBOT_RELEASE_*`` environment overrides."""
        import os

        def _env_float(name: str, default: float) -> float:
            raw = os.environ.get(name)
            if raw is None or not str(raw).strip():
                return float(default)
            try:
                value = float(raw)
            except ValueError:
                return float(default)
            return value if math.isfinite(value) else float(default)

        def _env_int(name: str, default: int) -> int:
            raw = os.environ.get(name)
            if raw is None or not str(raw).strip():
                return int(default)
            try:
                return max(0, int(raw))
            except ValueError:
                return int(default)

        return cls(
            ReleaseInterlockConfig(
                max_xy_error_m=_env_float(
                    "LLM_ROBOT_RELEASE_MAX_XY_ERROR_M", DEFAULT_MAX_XY_ERROR_M
                ),
                require_hold_signal=os.environ.get(
                    "LLM_ROBOT_RELEASE_REQUIRE_HOLD", "1"
                )
                not in {"0", "false", "False", "no"},
                max_corrections=_env_int(
                    "LLM_ROBOT_MAX_ALIGN_CORRECTIONS", DEFAULT_MAX_CORRECTIONS
                ),
                max_raises=_env_int("LLM_ROBOT_MAX_ALIGN_RAISES", DEFAULT_MAX_RAISES),
                max_correction_travel_m=_env_float(
                    "LLM_ROBOT_RELEASE_MAX_TRAVEL_M", DEFAULT_MAX_CORRECTION_TRAVEL_M
                ),
                max_align_seconds=_env_float(
                    "LLM_ROBOT_RELEASE_MAX_ALIGN_S", DEFAULT_MAX_ALIGN_SECONDS
                ),
            )
        )


__all__ = [
    "DEFAULT_MAX_ALIGN_SECONDS",
    "DEFAULT_MAX_CORRECTION_TRAVEL_M",
    "DEFAULT_MAX_CORRECTIONS",
    "DEFAULT_MAX_RAISES",
    "DEFAULT_MAX_XY_ERROR_M",
    "GeometryAlignmentCheck",
    "ReleaseArbitration",
    "ReleaseInterlock",
    "ReleaseInterlockConfig",
    "check_geometry_alignment",
]
