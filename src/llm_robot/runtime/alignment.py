"""The XR-Harness "Cerebellum" half of the alignment gate.

``ActionChunkRunner._run_alignment_gate`` used to do five different jobs in
one 340-line method: parse the LLM's raw reply, apply the deterministic
geometry / release-interlock arbitration, enforce the correction / raise /
time / travel budgets, *decide* what to do, and *execute* it (insert phases,
log, record history).  Several of the bugs in the stacking experiments came
from that coupling (the correction shifting the goal together with the arm,
geometry overriding the model's metres, an oscillating geometry delta).

This module is the pure decision layer: given the model's proposal (as a
plain mapping), the geometry check, the release interlock and the current
budget counters it returns an :class:`AlignmentOutcome` describing *what to
do* — release / correct (with the exact delta) / raise (with the lift) /
abort — plus the record to append and the log lines to emit.  It never
touches the robot, the phase list or the logs: the executor executes.

Being pure data + NumPy keeps it importable from the agent layer and testable
without a simulator.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Mapping, Optional, Sequence

import numpy as np

from ..safety.release_interlock import GeometryAlignmentCheck, ReleaseArbitration

# Alignment actions (mirrors the LLM's own vocabulary).
ACTION_RELEASE = "release"
ACTION_CORRECT = "correct"
ACTION_RAISE = "raise"
ACTION_ABORT = "abort"
_ACTIONS = {ACTION_RELEASE, ACTION_CORRECT, ACTION_RAISE, ACTION_ABORT}


@dataclass(frozen=True)
class AlignmentBudget:
    """The deterministic loop budget for one place step's alignment gate."""

    corrections_applied: int = 0
    raises_applied: int = 0
    travel_m: float = 0.0
    elapsed_s: float = 0.0
    max_corrections: int = 4
    max_raises: int = 2
    max_travel_m: float = 0.20
    max_elapsed_s: float = 90.0
    max_correction_m: float = 0.04

    def correction_exhausted(self) -> bool:
        return int(self.corrections_applied) >= int(self.max_corrections)

    def raise_exhausted(self) -> bool:
        return int(self.raises_applied) >= int(self.max_raises)

    def time_exhausted(self) -> bool:
        return float(self.elapsed_s) > float(self.max_elapsed_s)

    def travel_exhausted(self) -> bool:
        return float(self.travel_m) > float(self.max_travel_m)


@dataclass(frozen=True)
class AlignmentOutcome:
    """What the executor should do after one alignment-gate decision."""

    action: str = ACTION_ABORT
    corrections: tuple[float, float, float] = (0.0, 0.0, 0.0)
    raise_dz: float = 0.0
    reason: str = ""
    # True when the release interlock vetoed a model-proposed release.
    vetoed: bool = False
    # Full release-interlock arbitration record (as a dict), when a release
    # was evaluated.  None when the gate did not attempt a release.
    interlock: Optional[dict[str, Any]] = None
    # True when the geometry delta replaced a zero model correction.
    geometry_correction: bool = False
    # True when a geometry delta was rejected as oscillating.
    oscillation_rejected: bool = False
    abort_reason: str = ""
    log_lines: tuple[tuple[str, str], ...] = ()
    budget_exhausted: str = ""


def normalize_action(
    *,
    aligned: bool,
    action: str,
    corrections: np.ndarray,
) -> str:
    """Resolve the effective action from the model's (possibly partial) reply."""
    action = (action or "").strip().lower()
    if action not in _ACTIONS:
        if aligned:
            return ACTION_RELEASE
        if float(np.linalg.norm(corrections)) >= 1e-4:
            return ACTION_CORRECT
        return ACTION_ABORT
    return action


def normalize_corrections(raw_corr: Any) -> np.ndarray:
    """Coerce a {dx,dy,dz} dict or a 3-vector into a clipped horizontal delta."""
    try:
        if isinstance(raw_corr, Mapping):
            raw_corr = [
                raw_corr.get("dx", 0.0),
                raw_corr.get("dy", 0.0),
                raw_corr.get("dz", 0.0),
            ]
        corr = np.asarray(raw_corr, dtype=float).reshape(-1)
    except (TypeError, ValueError):
        corr = np.zeros(3, dtype=float)
    if corr.size < 3:
        corr = np.pad(corr, (0, 3 - corr.size))
    corr = np.clip(corr[:3], -0.05, 0.05)
    corr[2] = 0.0  # the alignment gate is horizontal only
    return corr


def geometry_fallback_correction(
    geometry: GeometryAlignmentCheck,
    *,
    last_correction: Optional[Sequence[float]],
    max_correction_m: float = 0.04,
) -> tuple[Optional[np.ndarray], bool]:
    """Compute a bounded geometry-derived delta, or None if unusable.

    Returns ``(delta, oscillation_rejected)``.  The geometry delta comes from
    the model's own ``object_pixel``, which jitters; if a large residual
    (>=15 mm) points back the way the last applied correction came from, it is
    rejected instead of ping-ponging.  A small reversed residual (e.g. 3–12 mm)
    is a normal overshoot from the previous correction and is allowed to
    converge instead of aborting the placement.
    """
    if not geometry.computed or geometry.correction_xy is None:
        return None, False
    raw = np.array(
        [float(geometry.correction_xy[0]), float(geometry.correction_xy[1]), 0.0],
        dtype=float,
    )
    if float(np.linalg.norm(raw)) < 2.0e-3:
        return None, False
    limit = max(0.005, float(max_correction_m))
    norm = float(np.linalg.norm(raw))
    if norm > limit:
        raw = raw * (limit / norm)
    candidate = np.clip(raw, -0.05, 0.05)
    if last_correction is not None:
        last = np.asarray(last_correction, dtype=float).reshape(-1)[:2]
        if (
            float(np.linalg.norm(candidate[:2])) >= 0.015
            and float(np.linalg.norm(last)) >= 2.0e-3
            and float(np.dot(candidate[:2], last)) < 0.0
        ):
            return None, True
    return candidate, False


def evaluate_alignment(
    *,
    aligned: bool,
    action: str,
    corrections: np.ndarray,
    holding: Optional[bool],
    confidence: float,
    evidence: str,
    geometry: GeometryAlignmentCheck,
    interlock_evaluate: Any,
    budget: AlignmentBudget,
    perceived_hold: Optional[bool],
    last_correction: Optional[Sequence[float]] = None,
    last_xy_error_m: Optional[float] = None,
    raise_dz: float = 0.04,
    reason: str = "",
) -> AlignmentOutcome:
    """Turn one LLM proposal + deterministic checks into an outcome.

    ``interlock_evaluate`` is a callable taking the same keyword arguments as
    ``ReleaseInterlock.evaluate`` and returning a ``ReleaseArbitration``; it is
    passed in so this module does not need to know the interlock's config.
    """
    logs: list[tuple[str, str]] = []
    action = normalize_action(aligned=aligned, action=action, corrections=corrections)
    proposed = action
    if aligned and action == ACTION_RELEASE:
        corrections = np.zeros(3, dtype=float)

    arbitration: Optional[ReleaseArbitration] = None
    vetoed = False
    geometry_used = False
    if holding is False:
        # Hard constraint: an empty gripper must never be released.
        action = ACTION_ABORT
        reason = reason or "object not held (holding=false)"

    if action == ACTION_RELEASE:
        arbitration = interlock_evaluate(
            action=ACTION_RELEASE,
            holding=None if holding is None else bool(holding),
            confidence=confidence,
            geometry=geometry,
            evidence=evidence,
            perceived_hold=perceived_hold,
            corrections_applied=int(budget.corrections_applied),
            raises_applied=int(budget.raises_applied),
            correction_travel_m=float(budget.travel_m),
            elapsed_s=float(budget.elapsed_s),
        )
        if not arbitration.allow:
            vetoed = True
            veto = "; ".join(arbitration.vetoes)
            if geometry.computed and not geometry.allows_release and float(
                np.linalg.norm(corrections)
            ) >= 1e-4:
                action = ACTION_CORRECT
            elif (
                geometry.computed
                and not geometry.allows_release
                and geometry.correction_xy is not None
            ):
                # The interlock vetoed a release that the geometry itself can
                # fix: it knows the exact remaining XY offset (e.g. 17.7 mm
                # vs the 15 mm gate).  Correct instead of aborting into a
                # replan that just re-issues the same place.
                fallback, oscillated = geometry_fallback_correction(
                    geometry,
                    last_correction=last_correction,
                    max_correction_m=budget.max_correction_m,
                )
                if fallback is not None:
                    corrections = fallback
                    action = ACTION_CORRECT
                    geometry_used = True
                    logs.append(
                        (
                            "align",
                            "释放被几何否决，改用几何差修正 "
                            f"Δ={np.round(corrections, 4).tolist()} m（xy error "
                            f"{float(geometry.xy_error_m or 0.0) * 1000:.0f} mm）",
                        )
                    )
                else:
                    if oscillated:
                        logs.append(
                            (
                                "warn",
                                "几何差与上一次修正方向相反（object_pixel 不稳定），不采用",
                            )
                        )
                    action = ACTION_ABORT
            else:
                action = ACTION_ABORT
            reason = f"release interlock veto: {veto}"
            logs.append(("warn", f"释放仲裁拒绝（{veto}）→ 不释放"))

    if action == ACTION_RELEASE:
        return AlignmentOutcome(
            action=ACTION_RELEASE,
            corrections=tuple(float(v) for v in corrections),
            reason=reason,
            vetoed=False,
            interlock=arbitration.as_dict() if arbitration is not None else None,
            log_lines=tuple(
                logs
                + [("align", "对齐已确认（LLM + 几何仲裁）：慢速下降 → 稳定 → 松开")]
            ),
        )

    interlock_record = arbitration.as_dict() if arbitration is not None else None

    # Loop budget checks (before executing a raise/correct).
    if action == ACTION_CORRECT and budget.correction_exhausted():
        return AlignmentOutcome(
            action=ACTION_ABORT,
            reason=reason,
            vetoed=vetoed,
            interlock=interlock_record,
            abort_reason="alignment correction budget exhausted",
            budget_exhausted="corrections",
            log_lines=tuple(
                logs
                + [
                    (
                        "warn",
                        f"对齐修正已达上限 {budget.max_corrections} 次，不再接收微调请求 → 中止",
                    )
                ]
            ),
        )
    if action == ACTION_RAISE and budget.raise_exhausted():
        return AlignmentOutcome(
            action=ACTION_ABORT,
            reason=reason,
            vetoed=vetoed,
            interlock=interlock_record,
            abort_reason="alignment raise budget exhausted",
            budget_exhausted="raises",
            log_lines=tuple(
                logs
                + [("warn", f"对齐抬升已达上限 {budget.max_raises} 次 → 中止")]
            ),
        )
    if budget.time_exhausted():
        return AlignmentOutcome(
            action=ACTION_ABORT,
            reason=reason,
            vetoed=vetoed,
            interlock=interlock_record,
            abort_reason="alignment time budget exhausted",
            budget_exhausted="time",
            log_lines=tuple(
                logs
                + [
                    (
                        "warn",
                        f"对齐耗时 {budget.elapsed_s:.1f}s 超过上限 {budget.max_elapsed_s:.0f}s → 中止",
                    )
                ]
            ),
        )
    if budget.travel_exhausted():
        return AlignmentOutcome(
            action=ACTION_ABORT,
            reason=reason,
            vetoed=vetoed,
            interlock=interlock_record,
            abort_reason="alignment travel budget exhausted",
            budget_exhausted="travel",
            log_lines=tuple(
                logs
                + [
                    (
                        "warn",
                        f"对齐累计位移 {budget.travel_m * 100:.1f}cm 超过上限 "
                        f"{budget.max_travel_m * 100:.0f}cm → 中止",
                    )
                ]
            ),
        )

    if action == ACTION_RAISE:
        dz = max(0.005, min(0.15, float(raise_dz or 0.04)))
        return AlignmentOutcome(
            action=ACTION_RAISE,
            raise_dz=dz,
            reason=reason,
            vetoed=vetoed,
            interlock=interlock_record,
            log_lines=tuple(
                logs
                + [
                    (
                        "align",
                        f"LLM 请求抬升悬停 {dz * 100:.0f}cm 复看",
                    )
                ]
            ),
        )

    if action == ACTION_CORRECT and geometry.computed and geometry.correction_xy is not None:
        # Prefer the measured geometry residual whenever the model asked to
        # correct.  Visual "peek direction" in a close-up can flip sign
        # between attempts (the UI log showed ±y oscillation); the controller
        # already owns a measured XY residual and the release interlock
        # requires geometric agreement, so a speculative model delta must not
        # override it.  The LLM still decides release/correct/raise/abort.
        candidate, oscillated = geometry_fallback_correction(
            geometry,
            last_correction=last_correction,
            max_correction_m=budget.max_correction_m,
        )
        residual_m = float(np.linalg.norm(
            np.asarray(geometry.correction_xy, dtype=float).reshape(-1)[:2]
        ))
        if (
            not oscillated
            and last_xy_error_m is not None
            and float(last_xy_error_m) >= 0.005
            and residual_m >= 0.005
        ):
            previous_m = float(last_xy_error_m)
            grew = residual_m > previous_m * 1.15 + 1e-4
            stalled = residual_m >= previous_m - 0.0015
            if grew or stalled:
                return AlignmentOutcome(
                    action=ACTION_ABORT,
                    reason=reason,
                    vetoed=vetoed,
                    interlock=interlock_record,
                    geometry_correction=False,
                    oscillation_rejected=False,
                    abort_reason=(
                        "geometry residual did not shrink after the last correction "
                        f"({previous_m * 1000:.1f} mm -> {residual_m * 1000:.1f} mm); "
                        "abort to re-ground instead of burning the correction budget"
                    ),
                    log_lines=tuple(
                        logs
                        + [
                            (
                                "warn",
                                "几何残差未收敛（上次 "
                                f"{previous_m * 1000:.1f} mm → 本次 "
                                f"{residual_m * 1000:.1f} mm），停止链式微调 "
                                "→ 中止交由重规划（收敛断路器）",
                            )
                        ]
                    ),
                )
        if oscillated:
            return AlignmentOutcome(
                action=ACTION_ABORT,
                reason=reason,
                vetoed=vetoed,
                interlock=interlock_record,
                geometry_correction=False,
                oscillation_rejected=True,
                abort_reason=(
                    "geometry correction direction reversed; abort to re-ground "
                    "instead of chaining opposite nudges"
                ),
                log_lines=tuple(
                    logs
                    + [
                        (
                            "warn",
                            "几何差与上一次修正方向相反（object_pixel 不稳定），"
                            "拒绝继续微调 → 中止交由重规划（断路器）",
                        )
                    ]
                ),
            )
        if candidate is not None:
            model_delta = np.asarray(corrections, dtype=float).reshape(-1)[:2]
            if last_correction is not None:
                last = np.asarray(last_correction, dtype=float).reshape(-1)[:2]
                if (
                    float(last.size) >= 2
                    and float(np.linalg.norm(candidate[:2])) < 0.015
                    and float(np.dot(candidate[:2], last)) < 0.0
                ):
                    logs.append(
                        (
                            "align",
                            "几何差方向与上次相反但幅值很小（≤15 mm），视为过冲，"
                            "允许小幅收敛后再判断，不触发振荡断路器",
                        )
                    )
            logs.append(
                (
                    "align",
                    "采用实测几何差修正 "
                    f"Δ={np.round(candidate, 4).tolist()} m（xy error "
                    f"{float(geometry.xy_error_m or 0.0) * 1000:.0f} mm）；"
                    f"LLM 视觉请求 Δ={np.round(model_delta, 4).tolist()} m",
                )
            )
            return AlignmentOutcome(
                action=ACTION_CORRECT,
                corrections=tuple(float(v) for v in candidate),
                reason=reason,
                vetoed=vetoed,
                interlock=interlock_record,
                geometry_correction=True,
                oscillation_rejected=False,
                log_lines=tuple(logs),
            )

    if action == ACTION_ABORT or float(np.linalg.norm(corrections)) < 1e-4:
        # No metric dx/dy from the model -> try the geometry fallback.
        # Only when the model itself asked to correct: an explicit abort or a
        # release veto is the deterministic layer's decision and must stand.
        candidate, oscillated = geometry_fallback_correction(
            geometry,
            last_correction=last_correction,
            max_correction_m=budget.max_correction_m,
        ) if (not vetoed and proposed != ACTION_ABORT) else (None, False)
        if oscillated:
            logs.append(
                (
                    "warn",
                    "几何差与上一次修正方向相反（object_pixel 不稳定），不采用，交由重规划",
                )
            )
        if candidate is not None:
            corrections = candidate
            action = ACTION_CORRECT
            geometry_used = True
            logs.append(
                (
                    "align",
                    "对齐门未获 LLM 数值修正，改用几何差修正 "
                    f"Δ={np.round(corrections, 4).tolist()} m（xy error "
                    f"{float(geometry.xy_error_m or 0.0) * 1000:.0f} mm）",
                )
            )
            return AlignmentOutcome(
                action=ACTION_CORRECT,
                corrections=tuple(float(v) for v in corrections),
                reason=reason,
                vetoed=vetoed,
                interlock=interlock_record,
                geometry_correction=True,
                oscillation_rejected=False,
                log_lines=tuple(logs),
            )
        if action == ACTION_ABORT or float(np.linalg.norm(corrections)) < 1e-4:
            return AlignmentOutcome(
                action=ACTION_ABORT,
                reason=reason,
                vetoed=vetoed,
                interlock=interlock_record,
                oscillation_rejected=oscillated,
                abort_reason=(
                    f"alignment not confirmed: {reason or 'supervisor rejected without correction'}"
                ),
                log_lines=tuple(
                    logs
                    + [
                        (
                            "warn",
                            f"LLM 判定不释放（{reason or '对齐未确认'}），保持夹爪闭合并重规划",
                        )
                    ]
                ),
            )

    return AlignmentOutcome(
        action=ACTION_CORRECT,
        corrections=tuple(float(v) for v in corrections),
        reason=reason,
        vetoed=vetoed,
        interlock=interlock_record,
        geometry_correction=geometry_used,
        log_lines=tuple(logs),
    )


__all__ = [
    "ACTION_ABORT",
    "ACTION_CORRECT",
    "ACTION_RAISE",
    "ACTION_RELEASE",
    "AlignmentBudget",
    "AlignmentOutcome",
    "evaluate_alignment",
    "geometry_fallback_correction",
    "normalize_action",
    "normalize_corrections",
]
