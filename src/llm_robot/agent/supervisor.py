"""Per-step feedback judgement and final verification for the DexSuite agent.

The supervisor owns the cheap ``supervisor_settings`` tier for
``decide_from_feedback`` and the reasoning ``llm_settings`` tier for the final
``verify_completion`` check.  It is composed by
``DexSuitePlanner`` and never imports the controller or runner.
"""

from __future__ import annotations

import time
from typing import Callable, Optional, Sequence, TYPE_CHECKING

import numpy as np

from .llm import LLMStage
from .parsers import parse_feedback_response, parse_verify_response
from .prompts import build_feedback_prompt, build_verify_prompt
from .schemas import DemoPlanStep, FeedbackDecision
from .targets import _position_targets

if TYPE_CHECKING:
    from .rule_planner import RuleBasedDexSuitePlanner


class DexSuiteSupervisor:
    """Decide whether a skill outcome fulfils the instruction, and verify the end state."""

    def __init__(
        self,
        stage: LLMStage,
        get_fallback: Callable[[], "RuleBasedDexSuitePlanner"],
    ) -> None:
        self._stage = stage
        self._get_fallback = get_fallback

    @property
    def _deepseek_ready(self) -> bool:
        return self._stage.ready

    def decide_from_feedback(
        self,
        instruction: str,
        *,
        last_step: Optional[DemoPlanStep] = None,
        last_success: bool = True,
        last_reason: str = "",
        env_name: str = "",
        tcp: Optional[np.ndarray] = None,
        workspace_min: Optional[np.ndarray] = None,
        workspace_max: Optional[np.ndarray] = None,
        targets: Optional[dict[str, np.ndarray]] = None,
        target_colors: Optional[dict[str, str]] = None,
        target_graspable: Optional[dict[str, bool]] = None,
        objects: Optional[list[list[float]]] = None,
        gripper: float = 0.0,
        task_success: bool = False,
        replan_index: int = 0,
        place_target: Optional[list[float]] = None,
        target_sizes: Optional[dict[str, Sequence[float]]] = None,
    ) -> "FeedbackDecision":
        """Judge the current state and optionally return corrective steps.

        This is the agent-style closed loop: the executor feeds the observed
        state (TCP, targets, gripper, object positions, last outcome) back so the
        model can decide whether the instruction is fulfilled.
        """
        targets = _position_targets(targets or {})
        state = {
            "last_step": None
            if last_step is None
            else {"type": last_step.type, "params": dict(last_step.params)},
            "last_success": bool(last_success),
            "last_reason": str(last_reason),
            "tcp": None if tcp is None else np.asarray(tcp, dtype=float).reshape(-1)[:3].tolist(),
            "gripper": float(gripper),
            "targets": {name: np.asarray(vec, dtype=float).reshape(-1)[:3].tolist() for name, vec in targets.items()},
            "target_graspable": dict(target_graspable or {}),
            "objects": [[float(v) for v in (np.asarray(p, dtype=float).reshape(-1)[:3])] for p in (objects or [])],
            "task_success": bool(task_success),
            "replan_index": int(replan_index),
            "place_target": None
            if place_target is None
            else [float(v) for v in np.asarray(place_target, dtype=float).reshape(-1)[:3]],
            "target_sizes": {
                str(name): [float(v) for v in np.asarray(size, dtype=float).reshape(-1)[:3]]
                for name, size in (target_sizes or {}).items()
            },
        }
        if self._deepseek_ready:
            supervisor = self._stage.supervisor_settings or self._stage.llm_settings
            client = self._stage.client(supervisor)
            started = time.perf_counter()
            try:
                messages = build_feedback_prompt(
                    instruction,
                    env_name=env_name,
                    tcp=tcp if tcp is not None else np.zeros(3),
                    workspace_min=workspace_min if workspace_min is not None else np.zeros(3),
                    workspace_max=workspace_max if workspace_max is not None else np.ones(3),
                    targets=targets,
                    target_colors=target_colors,
                    target_graspable=target_graspable,
                    target_sizes=target_sizes,
                    state=state,
                )
                raw, latency_ms = self._stage.complete_json(client, messages, started=started)
                decision = parse_feedback_response(
                    raw,
                    workspace_min=workspace_min if workspace_min is not None else np.zeros(3),
                    workspace_max=workspace_max if workspace_max is not None else np.ones(3),
                    targets=targets,
                    target_colors=target_colors,
                    target_graspable=target_graspable,
                    latency_ms=latency_ms,
                    source="deepseek",
                )
                decision.model = str(supervisor.model)
                decision.thinking = bool(supervisor.thinking)
                return decision
            except Exception as exc:
                rule = self._rule_feedback(
                    instruction,
                    last_step=last_step,
                    last_success=last_success,
                    last_reason=last_reason,
                    targets=targets,
                    target_graspable=target_graspable,
                    replan_index=replan_index,
                )
                rule.error = f"DeepSeek 反馈判定失败，已回退规则: {type(exc).__name__}: {exc}"
                rule.source = "rules(fallback)"
                return rule
            finally:
                client.close()
        return self._rule_feedback(
            instruction,
            last_step=last_step,
            last_success=last_success,
            last_reason=last_reason,
            targets=targets,
            target_graspable=target_graspable,
            replan_index=replan_index,
        )

    def verify_completion(
        self,
        instruction: str,
        *,
        trace: Optional[list[str]] = None,
        env_name: str = "",
        tcp: Optional[np.ndarray] = None,
        workspace_min: Optional[np.ndarray] = None,
        workspace_max: Optional[np.ndarray] = None,
        targets: Optional[dict[str, np.ndarray]] = None,
        target_colors: Optional[dict[str, str]] = None,
        target_graspable: Optional[dict[str, bool]] = None,
        target_sizes: Optional[dict[str, Sequence[float]]] = None,
        objects: Optional[list[list[float]]] = None,
        gripper: float = 0.0,
        task_success: bool = False,
        place_target: Optional[list[float]] = None,
    ) -> "FeedbackDecision":
        """Final goal check done by the thinking model once the plan finished.

        The per-step supervision loop runs on the cheap non-thinking model; this
        final call re-enables the reasoning model and asks whether the final
        scene really matches the instruction (returning corrective steps when
        it does not).
        """
        targets = _position_targets(targets or {})
        state = {
            "tcp": None if tcp is None else np.asarray(tcp, dtype=float).reshape(-1)[:3].tolist(),
            "gripper": float(gripper),
            "targets": {
                name: np.asarray(vec, dtype=float).reshape(-1)[:3].tolist()
                for name, vec in targets.items()
            },
            "target_graspable": dict(target_graspable or {}),
            "objects": [
                [float(v) for v in np.asarray(p, dtype=float).reshape(-1)[:3]]
                for p in (objects or [])
            ],
            "task_success": bool(task_success),
            "place_target": None
            if place_target is None
            else [float(v) for v in np.asarray(place_target, dtype=float).reshape(-1)[:3]],
            "target_sizes": {
                str(name): [float(v) for v in np.asarray(size, dtype=float).reshape(-1)[:3]]
                for name, size in (target_sizes or {}).items()
            },
        }
        if self._deepseek_ready:
            client = self._stage.client(self._stage.llm_settings)
            started = time.perf_counter()
            try:
                messages = build_verify_prompt(
                    instruction,
                    env_name=env_name,
                    tcp=tcp if tcp is not None else np.zeros(3),
                    workspace_min=workspace_min if workspace_min is not None else np.zeros(3),
                    workspace_max=workspace_max if workspace_max is not None else np.ones(3),
                    targets=targets,
                    target_colors=target_colors,
                    target_graspable=target_graspable,
                    target_sizes=target_sizes,
                    state=state,
                    trace=list(trace or []),
                )
                raw, latency_ms = self._stage.complete_json(client, messages, started=started)
                decision = parse_verify_response(
                    raw,
                    workspace_min=workspace_min if workspace_min is not None else np.zeros(3),
                    workspace_max=workspace_max if workspace_max is not None else np.ones(3),
                    targets=targets,
                    target_colors=target_colors,
                    target_graspable=target_graspable,
                    latency_ms=latency_ms,
                    source="deepseek",
                    model=str(self._stage.llm_settings.model),
                )
                decision.thinking = bool(self._stage.llm_settings.thinking)
                return decision
            except Exception as exc:
                # A verification failure must not fail a task the executor
                # already carried out: fall back to accepting the outcome.
                return FeedbackDecision(
                    success=True,
                    reason="verification unavailable; accepted executor outcome",
                    steps=[],
                    source="rules(fallback)",
                    error=f"DeepSeek 最终校验失败: {type(exc).__name__}: {exc}",
                )
            finally:
                client.close()
        return FeedbackDecision(
            success=True,
            reason="no reasoning model; accepted executor outcome",
            steps=[],
            source="rules",
        )

    def _rule_feedback(
        self,
        instruction: str,
        *,
        last_step: Optional[DemoPlanStep],
        last_success: bool,
        last_reason: str,
        targets: dict[str, np.ndarray],
        target_graspable: Optional[dict[str, bool]],
        replan_index: int,
    ) -> "FeedbackDecision":
        return self._get_fallback().decide_from_feedback(
            instruction,
            last_step=last_step,
            last_success=last_success,
            last_reason=last_reason,
            targets=targets,
            target_graspable=target_graspable,
            replan_index=replan_index,
        )
