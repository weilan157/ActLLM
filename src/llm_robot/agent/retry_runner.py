"""Task-level retry loop with reflection-driven skill memory.

A failed round is already followed by ``DemoController`` reflection.  This
module wraps that loop: reset the scene to the same seed while *keeping*
lessons / refined skills / structured skill memory / scene memory / the
multi-turn conversation, then replan the same instruction with those learned
skills.  It is used by the benchmark matrix and ``llm-robot agent-run``.

Two success criteria are supported:

- ``verified`` (default for real-robot operation): the VLM final verification
  must say aligned; no simulator oracle is consulted.
- ``task_success`` (benchmark evaluation only): the environment's independent
  task-success flag decides whether to stop retrying.  It is never passed to
  the LLM; if the VLM said success but evaluation says not achieved, only a
  binary "external completion check: NOT achieved" signal is sent to a forced
  failure reflection (no coordinates, no target names, no simulator flags).
"""

from __future__ import annotations

import os
import time
import json
from dataclasses import dataclass, field
from typing import Any, Callable, Optional

DEFAULT_MAX_RETRIES = 50
DEFAULT_EXTERNAL_FAILURE_NOTE = (
    "An external completion check reports the instruction has NOT been achieved "
    "yet. Re-inspect the latest images and detailed process; the previous visual "
    "success verdict may have been overconfident. Identify what actually went "
    "wrong and change the next attempt's skill (trigger -> check -> action)."
)
SUCCESS_CRITERIA = ("verified", "task_success")
DEFAULT_MAX_STAGNANT_ATTEMPTS = 4
_FATAL_API_MARKERS = (
    "insufficient balance",
    "insufficient_balance",
    "http 402",
    "error code: 402",
)


def _is_fatal_api_error(error: str) -> bool:
    text = str(error or "").lower()
    return any(marker in text for marker in _FATAL_API_MARKERS)


def _plan_signature(plan: Any) -> tuple[str, ...]:
    """Stable signature of a planned action sequence (for stagnation stops)."""
    if plan is None:
        return ()
    steps = []
    for step in list(getattr(plan, "steps", []) or []):
        try:
            params = json.dumps(
                getattr(step, "params", {}) or {},
                sort_keys=True,
                ensure_ascii=False,
                default=str,
            )
        except Exception:
            params = str(getattr(step, "params", ""))
        steps.append(f"{getattr(step, 'type', '')}:{params}")
    return tuple(steps)


def resolve_max_retries(value: Optional[int] = None) -> int:
    """Resolve retry count: explicit value, else LLM_ROBOT_MAX_RETRIES, else 50.

    The number is *retries after the first attempt*: total attempts = retries + 1.
    """
    raw = value if value is not None else os.environ.get("LLM_ROBOT_MAX_RETRIES", str(DEFAULT_MAX_RETRIES))
    try:
        retries = int(raw)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"retry count must be an integer, got {raw!r}") from exc
    if retries < 0:
        raise ValueError("retry count must be >= 0")
    return retries


def _jsonable(value: Any) -> Any:
    try:
        import numpy as np

        if isinstance(value, np.ndarray):
            return value.tolist()
        if isinstance(value, np.generic):
            return value.item()
    except Exception:
        pass
    if isinstance(value, dict):
        return {str(k): _jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(v) for v in value]
    return value


def _refinement_key(item: dict[str, Any]) -> tuple[str, ...]:
    return tuple(
        str(item.get(key, ""))
        for key in ("skill", "trigger", "check", "action", "round", "source")
    )


def _new_refinements(before: list[dict[str, Any]], after: list[dict[str, Any]]) -> list[dict[str, Any]]:
    old = {_refinement_key(item) for item in before}
    return [_jsonable(item) for item in after if _refinement_key(item) not in old]


@dataclass
class RetryOutcome:
    """Compact summary returned by :func:`run_with_retries`."""

    instruction: str
    success_criterion: str
    max_retries: int
    attempts_used: int = 0
    success: bool = False
    success_on_attempt: Optional[int] = None
    retries_used: int = 0
    failure_then_success: bool = False
    reflection_helped: bool = False
    elapsed_s: float = 0.0
    stopped_reason: str = ""
    attempts: list[dict[str, Any]] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "instruction": self.instruction,
            "success_criterion": self.success_criterion,
            "max_retries": self.max_retries,
            "total_attempt_allowance": self.max_retries + 1,
            "attempts_used": self.attempts_used,
            "success": self.success,
            "success_on_attempt": self.success_on_attempt,
            "retries_used": self.retries_used,
            "failure_then_success": self.failure_then_success,
            "reflection_helped": self.reflection_helped,
            "elapsed_s": round(self.elapsed_s, 2),
            "stopped_reason": self.stopped_reason,
            "attempts": _jsonable(self.attempts),
        }


def _attempt_success(controller: Any, criterion: str) -> tuple[bool, bool, bool]:
    """Return (criterion_success, task_success, verified_success) for one attempt."""
    task_success = bool(getattr(controller.sim, "task_success", False))
    verified = getattr(controller.runner, "verified_success", None)
    verified_success = verified is True
    criterion_success = task_success if criterion == "task_success" else verified_success
    return criterion_success, task_success, verified_success


def run_with_retries(
    controller: Any,
    instruction: str,
    *,
    max_retries: int = DEFAULT_MAX_RETRIES,
    success_criterion: str = "verified",
    max_ticks: int = 6000,
    reset_seed: Optional[int] = None,
    external_note: str = DEFAULT_EXTERNAL_FAILURE_NOTE,
    max_stagnant_attempts: Optional[int] = None,
    on_attempt: Optional[Callable[[dict[str, Any]], None]] = None,
) -> RetryOutcome:
    """Run ``instruction`` until success or ``max_retries`` failed retries.

    ``max_retries`` is the number of additional attempts after the first:
    total attempts allowed = ``max_retries + 1``.  Every failed attempt is
    followed by reflection (already done by the controller) and a
    memory-preserving scene reset before the next attempt.
    """
    criterion = str(success_criterion).strip().lower()
    if criterion not in SUCCESS_CRITERIA:
        raise ValueError(f"success_criterion must be one of {SUCCESS_CRITERIA}, got {success_criterion!r}")
    retries = int(max_retries)
    if retries < 0:
        raise ValueError("max_retries must be >= 0")
    outcome = RetryOutcome(
        instruction=str(instruction),
        success_criterion=criterion,
        max_retries=retries,
    )
    started = time.perf_counter()
    total_attempts = retries + 1
    had_failed_attempt_with_refinement = False
    if max_stagnant_attempts is None:
        try:
            max_stagnant_attempts = int(
                os.environ.get(
                    "LLM_ROBOT_MAX_STAGNANT_ATTEMPTS",
                    str(DEFAULT_MAX_STAGNANT_ATTEMPTS),
                )
            )
        except (TypeError, ValueError):
            max_stagnant_attempts = DEFAULT_MAX_STAGNANT_ATTEMPTS
    stagnant_count = 0
    last_signature: tuple[str, ...] = ()

    for attempt_number in range(1, total_attempts + 1):
        if attempt_number > 1:
            # Reset the scene to the same initial state but keep what was
            # learned from the previous failed attempt(s).
            controller.reset(seed=reset_seed, keep_memory=True)
        before_refinements = [dict(item) for item in getattr(controller, "skill_refinements", [])]
        before_rounds = len(getattr(controller, "round_history", []) or [])
        attempt_started = time.perf_counter()
        record: dict[str, Any] = {
            "attempt": attempt_number,
            "is_retry": attempt_number > 1,
            "replanned_with_memory": attempt_number > 1,
        }
        error = ""
        plan = None
        run = None
        ticks = 0
        stopped_by_ticks = False
        try:
            run = controller.start(instruction)
            plan = getattr(run, "plan", None)
            while controller.tick(1) and ticks < int(max_ticks):
                ticks += 1
            stopped_by_ticks = bool(controller.is_running() and ticks >= int(max_ticks))
        except Exception as exc:  # planning/API error: record and let retry loop proceed
            error = f"{type(exc).__name__}: {exc}"
        criterion_success, task_success, verified_success = _attempt_success(controller, criterion)
        if error:
            criterion_success = False
        external_reflection: dict[str, Any] = {}
        # Evaluation says "not achieved" but the VLM verification reported
        # success.  Send only the binary retry signal to a forced failure
        # reflection so the next attempt gets a useful refined skill.
        if (
            not criterion_success
            and criterion == "task_success"
            and verified_success
            and not error
            and hasattr(controller, "reflect_external_failure")
        ):
            try:
                external_reflection = controller.reflect_external_failure(external_note) or {}
            except Exception as exc:
                external_reflection = {"error": f"{type(exc).__name__}: {exc}"}
        after_refinements = [dict(item) for item in getattr(controller, "skill_refinements", [])]
        new_refinements = _new_refinements(before_refinements, after_refinements)
        rounds = list(getattr(controller, "round_history", []) or [])
        new_rounds = _jsonable(rounds[before_rounds:]) if len(rounds) > before_rounds else []
        reflection = {}
        if new_rounds:
            reflection = new_rounds[-1].get("reflection", {}) or {}
        runner = getattr(controller, "runner", None)
        metrics = runner.metrics() if runner is not None and hasattr(runner, "metrics") else {}
        events = list(getattr(runner, "events", []) or [])
        plans = []
        if plan is not None and hasattr(plan, "to_dict"):
            plans = _jsonable(plan.to_dict())
        record.update(
            {
                "plan": plans,
                "error": error,
                "plan_signature": list(_plan_signature(plan)) if plan is not None else None,
                "stopped_by_ticks": stopped_by_ticks,
                "ticks": int(ticks),
                "elapsed_s": round(time.perf_counter() - attempt_started, 2),
                "task_success": task_success,
                "verified_success": verified_success,
                "success": bool(criterion_success),
                "failed_reason": str(getattr(runner, "failed_reason", "") or ""),
                "replans": int(getattr(controller, "replans", 0) or 0),
                "metrics": _jsonable(metrics),
                "events": _jsonable(events),
                "alignment_history": _jsonable(list(getattr(runner, "alignment_history", []) or [])),
                "rounds_this_attempt": new_rounds,
                "reflection": _jsonable(reflection),
                "external_reflection": _jsonable(external_reflection)
                if external_reflection
                else None,
                "new_refinements": new_refinements,
                "skill_refinements": _jsonable(after_refinements),
                "lessons": list(getattr(controller, "lessons", []) or []),
                "skill_memory": _jsonable(list(getattr(controller, "skill_memory", []) or [])),
                "failure_memory_summary": _jsonable(controller.failure_memory_summary())
                if hasattr(controller, "failure_memory_summary")
                else {},
                "scene_memory_summary": _jsonable(controller.scene_memory_summary())
                if hasattr(controller, "scene_memory_summary")
                else {},
            }
        )
        if new_refinements and not criterion_success:
            had_failed_attempt_with_refinement = True
        outcome.attempts.append(record)
        outcome.attempts_used = attempt_number
        if on_attempt is not None:
            try:
                on_attempt(record)
            except Exception:
                pass
        if criterion_success:
            outcome.success = True
            outcome.success_on_attempt = attempt_number
            outcome.failure_then_success = attempt_number > 1
            outcome.retries_used = attempt_number - 1
            outcome.reflection_helped = bool(attempt_number > 1 and had_failed_attempt_with_refinement)
            break
        if error and _is_fatal_api_error(error):
            # 402 Insufficient Balance cannot be cured by retrying; stop
            # immediately instead of burning more failed attempts.
            outcome.stopped_reason = "api_unavailable_balance"
            break
        signature = _plan_signature(plan)
        prompt_only = os.environ.get("LLM_ROBOT_PROMPT_ONLY", "1").strip().lower() not in {
            "0",
            "false",
            "no",
            "off",
        }
        if signature and not prompt_only:
            if signature == last_signature:
                stagnant_count += 1
            else:
                stagnant_count = 1
                last_signature = signature
            if (
                max_stagnant_attempts
                and int(max_stagnant_attempts) > 0
                and stagnant_count >= int(max_stagnant_attempts)
            ):
                # The same exact plan keeps failing.  Stop burning API budget;
                # the next useful change needs new information, not another
                # identical retry.
                outcome.stopped_reason = "stagnant_same_plan"
                break
        if stopped_by_ticks:
            # Do not start another full attempt after an explicit tick budget.
            break
    outcome.elapsed_s = time.perf_counter() - started
    if not outcome.success:
        outcome.retries_used = max(0, outcome.attempts_used - 1)
    return outcome


__all__ = [
    "DEFAULT_EXTERNAL_FAILURE_NOTE",
    "DEFAULT_MAX_RETRIES",
    "RetryOutcome",
    "SUCCESS_CRITERIA",
    "resolve_max_retries",
    "run_with_retries",
]
