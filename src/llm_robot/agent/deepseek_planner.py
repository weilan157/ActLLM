"""DeepSeek-backed DexSuite planner (``DexSuitePlanner``) and one-shot helper.

The facade in this module owns high-level planning and deterministic fallback;
per-step feedback judgement and final verification are delegated to
``agent.supervisor.DexSuiteSupervisor``.  It is a pure agent-layer module: it
never imports the controller, runner or simulator.
"""

from __future__ import annotations

import os
import time
from dataclasses import replace
from typing import Any, Callable, Mapping, Optional, Sequence

import numpy as np

from ..config import LLMSettings
from ..core.real_robot import CameraCalibration, RobotGeometry, RobotObservation
from .llm import LLMStage
from .parsers import parse_plan_response
from .policies import _apply_beside_offsets, _enforce_grasp_target
from .prompts import build_plan_prompt
from .real_parser import (
    parse_real_align_response,
    parse_real_feedback_response,
    parse_real_motion_response,
    parse_real_onboarding_response,
    parse_real_plan_response,
    parse_real_reflection_response,
    parse_real_verify_response,
)
from .real_prompts import (
    build_real_align_messages,
    build_real_feedback_messages,
    build_real_motion_messages,
    build_real_onboarding_messages,
    build_real_plan_messages,
    build_real_reflect_messages,
    build_real_verify_messages,
)
from .rule_planner import RuleBasedDexSuitePlanner
from .schemas import (
    AlignmentDecision,
    DemoPlan,
    DemoPlanStep,
    FeedbackDecision,
    MotionProposal,
)
from .supervisor import DexSuiteSupervisor
from .targets import _position_targets

# Single LLM motion proposal may never move the TCP more than this per axis;
# the executor applies its own (stricter) step limit as well.
MAX_MOTION_PROPOSAL_STEP_M = 0.05


class DexSuitePlanner:
    """DeepSeek-backed stage-1 planner for DexSuite environments with rule fallback.

    Model tiers:
    - `llm_settings.model` (the thinking/reasoning model) runs the high-level
      planning and the final goal verification.
    - `llm_settings.supervisor_model` (a cheap non-thinking model, optional)
      runs the per-step supervision loop (`decide_from_feedback`).
    """

    def __init__(
        self,
        llm_settings: Optional[LLMSettings] = None,
        use_deepseek: bool = True,
        fallback: Optional["RuleBasedDexSuitePlanner"] = None,
        supervisor_settings: Optional[LLMSettings] = None,
        client_factory: Optional[Callable[[LLMSettings], Any]] = None,
    ) -> None:
        self.llm_settings = llm_settings
        self.use_deepseek = bool(use_deepseek)
        self.fallback = fallback
        # Model tiers and the injectable client factory live in LLMStage so the
        # planning and supervision calls share exactly one client lifecycle.
        self._stage = LLMStage(
            llm_settings,
            use_deepseek=self.use_deepseek,
            supervisor_settings=supervisor_settings,
            client_factory=client_factory,
        )
        self.supervisor_settings: Optional[LLMSettings] = self._stage.supervisor_settings
        self.client_factory: Callable[[LLMSettings], Any] = self._stage.client_factory
        self.name = "deepseek" if (use_deepseek and llm_settings and llm_settings.configured) else "rules"
        self._supervisor = DexSuiteSupervisor(self._stage, self._ensure_fallback)

    def _client(self, settings: LLMSettings) -> Any:
        return self._stage.client(settings)

    def _prompt_only(self) -> bool:
        """True (default): semantic checks live in prompts, not hard validators.

        ``LLM_ROBOT_PROMPT_ONLY=0`` restores the legacy strict validation
        (workspace reject/clip, step-count caps, ...); the default is the
        prompt-only mode requested by the user.
        """
        raw = os.environ.get("LLM_ROBOT_PROMPT_ONLY", "1").strip().lower()
        return raw not in {"0", "false", "no", "off"}

    def _ensure_fallback(self) -> "RuleBasedDexSuitePlanner":
        if self.fallback is None:
            self.fallback = RuleBasedDexSuitePlanner()
        return self.fallback

    def _complete_json_with_repair(
        self,
        client: Any,
        messages: list[dict[str, Any]],
        *,
        started: float,
        parse: Callable[[str, float], Any],
        max_attempts: int = 3,
    ) -> Any:
        """Ask the LLM to correct a reply that fails deterministic validation.

        Feedback / final-verification replies can include immediate corrective
        steps.  If those steps violate the workspace or step schema, do not
        collapse to a rules-fallback failure: show the validator error back to
        the LLM (prompt-only repair) and let it re-ground or return an explicit
        failure with steps=[].
        """
        current = list(messages)
        last_exc: Optional[Exception] = None
        for attempt in range(max(1, int(max_attempts))):
            raw, latency_ms = self._stage.complete_json(
                client, current, started=started
            )
            try:
                return parse(raw, latency_ms)
            except Exception as exc:
                last_exc = exc
                if attempt >= max_attempts - 1:
                    raise
                current = current + [
                    {"role": "assistant", "content": raw},
                    {
                        "role": "user",
                        "content": (
                            "The previous JSON reply failed validation: "
                            f"{type(exc).__name__}: {exc}. Return ONLY the corrected "
                            "JSON object. Every corrective step must use a "
                            "camera+pixel that grounds inside the declared workspace "
                            "bounds; re-read the CURRENT images and choose a reachable "
                            "point/view, or use a small relative move. If no valid "
                            "corrective step exists (e.g. the object is outside the "
                            "reachable workspace), return the failure verdict "
                            "(success=false / aligned=false) with steps=[] and a "
                            "concise reason instead of an out-of-workspace target."
                        ),
                    },
                ]
        if last_exc is not None:
            raise last_exc
        raise RuntimeError("JSON validation repair produced no result")

    @property
    def _deepseek_ready(self) -> bool:
        return bool(
            self.use_deepseek and self.llm_settings is not None and self.llm_settings.configured
        )

    @property
    def deepseek_ready(self) -> bool:
        """Whether real multimodal DeepSeek calls can be made."""
        return self._deepseek_ready

    def _robot_llm_settings(self) -> LLMSettings:
        """Settings for real-mode planning/final verification.

        Thinking mode on image-heavy prompts can exhaust the token budget before
        any JSON is emitted (observed as empty ``finish_reason=length`` on
        reach/push/lift/...).  Robot mode therefore defaults to non-thinking
        planning with a larger safety budget; set ``LLM_ROBOT_THINKING=1`` to
        opt back into reasoning.
        """
        base = self.llm_settings
        if base is None:
            raise RuntimeError("no LLM settings configured")
        raw = os.environ.get("LLM_ROBOT_THINKING", "0").strip().lower()
        thinking = raw in {"1", "true", "yes", "on"}
        try:
            thinking_timeout = float(
                os.environ.get("LLM_ROBOT_THINKING_TIMEOUT_S", "60")
            )
        except ValueError:
            thinking_timeout = 60.0
        return replace(
            base,
            thinking=thinking,
            reasoning_effort=(base.reasoning_effort or "high") if thinking else "",
            max_tokens=max(int(base.max_tokens), 8192 if thinking else 4096),
            timeout_s=max(float(base.timeout_s), max(10.0, thinking_timeout))
            if thinking
            else float(base.timeout_s),
        )

    def _robot_align_llm_settings(self) -> LLMSettings:
        """Settings for the pre-release alignment gate.

        Alignment correction is a spatial-reasoning problem: the model must
        work out a metric horizontal offset from the images.  Non-thinking
        replies here were inconsistent (it repeated the same guessed "+2 cm"
        or gave zero corrections), so the gate runs with thinking ENABLED by
        default.  Set ``LLM_ROBOT_ALIGN_THINKING=0`` to force it off.
        """
        base = self._robot_llm_settings()
        raw = os.environ.get("LLM_ROBOT_ALIGN_THINKING", "1").strip().lower()
        thinking = raw not in {"0", "false", "no", "off"}
        # The alignment gate runs inside the control loop (synchronous): a
        # hung endpoint must not freeze the UI/simulator for the generic
        # 30s x 3-attempt budget.  Cap the gate's own timeout and retries so
        # an unavailable model fails closed quickly instead.
        try:
            align_timeout = float(os.environ.get("LLM_ROBOT_ALIGN_TIMEOUT_S", "20"))
        except ValueError:
            align_timeout = 20.0
        try:
            align_retries = int(os.environ.get("LLM_ROBOT_ALIGN_MAX_RETRIES", "0"))
        except ValueError:
            align_retries = 0
        return replace(
            base,
            thinking=thinking,
            reasoning_effort=(base.reasoning_effort or "high") if thinking else "",
            max_tokens=max(int(base.max_tokens), 8192),
            timeout_s=(
                max(60.0, align_timeout)
                if thinking
                else min(float(base.timeout_s), max(5.0, align_timeout))
            ),
            max_retries=max(0, align_retries),
        )

    def _robot_verify_llm_settings(self) -> LLMSettings:
        """Settings for the final success adjudication.

        Final verification is a 3-D support/slip judgement: whether the top
        cube really rests on the target top face, or only appears to overlap it
        from a wrist perspective.  It therefore runs in thinking mode by
        default, with a longer timeout than ordinary planning.  Set
        ``LLM_ROBOT_VERIFY_THINKING=0`` to force non-thinking, or
        ``LLM_ROBOT_VERIFY_TIMEOUT_S`` to tune the timeout.
        """
        base = self._robot_llm_settings()
        raw = os.environ.get("LLM_ROBOT_VERIFY_THINKING", "1").strip().lower()
        thinking = raw not in {"0", "false", "no", "off"}
        try:
            verify_timeout = float(os.environ.get("LLM_ROBOT_VERIFY_TIMEOUT_S", "60"))
        except ValueError:
            verify_timeout = 60.0
        timeout_s = max(float(base.timeout_s), max(10.0, verify_timeout))
        return replace(
            base,
            thinking=thinking,
            reasoning_effort=(base.reasoning_effort or "high") if thinking else "",
            max_tokens=max(int(base.max_tokens), 8192),
            timeout_s=timeout_s,
        )

    def _robot_feedback_llm_settings(self) -> LLMSettings:
        """Settings for per-step supervision (feedback/replan) during execution.

        The UI can toggle intermediate supervision thinking independently of
        planning/reflection and final verification.  Without an explicit
        ``LLM_ROBOT_FEEDBACK_THINKING`` the existing supervisor tier setting is
        respected (non-thinking by default).
        """
        base = self._stage.supervisor_settings or self._robot_llm_settings()
        raw = os.environ.get("LLM_ROBOT_FEEDBACK_THINKING")
        if raw is None:
            thinking = bool(getattr(base, "thinking", False))
        else:
            thinking = raw.strip().lower() in {"1", "true", "yes", "on"}
        try:
            feedback_timeout = float(
                os.environ.get("LLM_ROBOT_FEEDBACK_TIMEOUT_S", "0") or 0
            )
        except ValueError:
            feedback_timeout = 0.0
        timeout_s = max(
            float(base.timeout_s),
            feedback_timeout,
            60.0 if thinking else 0.0,
        )
        return replace(
            base,
            thinking=thinking,
            reasoning_effort=(base.reasoning_effort or "high") if thinking else "",
            max_tokens=max(int(base.max_tokens), 8192 if thinking else 2048),
            timeout_s=timeout_s,
        )

    # ------------------------------------------------------------------
    # Real-robot multimodal path: images + joint state/TCP/gripper only.
    # The legacy oracle-state path above stays available for offline rules,
    # benchmark reproductions and backwards-compatible direct API callers.
    # ------------------------------------------------------------------
    def plan_real(
        self,
        instruction: str,
        *,
        observation: RobotObservation,
        calibrations: dict[str, CameraCalibration],
        geometry: RobotGeometry,
        workspace_min: np.ndarray,
        workspace_max: np.ndarray,
        history: Optional[list[dict[str, Any]]] = None,
        skill_refinements: Optional[list[dict[str, Any]]] = None,
        playbook: Optional[dict[str, Any]] = None,
        outcome_ledger: Optional[list[dict[str, Any]]] = None,
        common_skills: Optional[list[dict[str, Any]]] = None,
        abstract_principles: Optional[list[dict[str, Any]]] = None,
        embodiment_profile: Optional[dict[str, Any]] = None,
        spatial_memory: Optional[list[dict[str, Any]]] = None,
        avoid_actions: Optional[list[dict[str, Any]]] = None,
        previous_round_images: Optional[Mapping[str, Any]] = None,
    ) -> DemoPlan:
        """Plan from real-robot inputs: RGB images + proprioception, no oracle targets."""
        if not self._deepseek_ready:
            raise RuntimeError(
                "real-robot multimodal planning requires a configured DeepSeek endpoint "
                "(DEEPSEEK_API_KEY); set LLM_ROBOT_INPUT_MODE=oracle to use the legacy path"
            )
        settings = self._robot_llm_settings()
        client = self._stage.client(settings)
        started = time.perf_counter()
        try:
            messages = build_real_plan_messages(
                instruction,
                observation=observation,
                workspace_min=workspace_min,
                workspace_max=workspace_max,
                history=history,
                skill_refinements=skill_refinements,
                playbook=playbook,
                outcome_ledger=outcome_ledger,
                common_skills=common_skills,
                abstract_principles=abstract_principles,
                embodiment_profile=embodiment_profile,
                spatial_memory=spatial_memory,
                avoid_actions=avoid_actions,
                previous_round_images=previous_round_images,
            )
            # Deterministic validation can reject a grounded plan (e.g. a
            # single-view move, a pixel outside the workspace or a two-view
            # correspondence that disagrees).  Give the model the validator
            # error once and let it repair its own JSON before failing.
            for attempt in range(3):
                raw, latency_ms = self._stage.complete_json(client, messages, started=started)
                try:
                    plan = parse_real_plan_response(
                        raw,
                        calibrations=calibrations,
                        geometry=geometry,
                        workspace_min=workspace_min,
                        workspace_max=workspace_max,
                        depth_images=getattr(observation, "depth_images", None),
                        latency_ms=latency_ms,
                        source="deepseek",
                        strict=not self._prompt_only(),
                    )
                    plan.source = "deepseek"
                    plan.model = str(settings.model)
                    plan.thinking = bool(settings.thinking)
                    return plan
                except Exception as exc:
                    if attempt >= 2:
                        raise
                    repair = (
                        "The previous JSON plan failed deterministic validation: "
                        f"{type(exc).__name__}: {exc}. "
                        "Correct the plan and return ONLY the JSON object. "
                        "A move to a visible point needs camera+pixel AND camera2+pixel2 "
                        "for the same 3D point; a push needs goal_camera+goal_pixel; "
                        "all targets must stay inside the workspace. Do not repeat the rejected "
                        "fields or the rejected camera pair: re-read the CURRENT images, choose a "
                        "different view pair where both views clearly show the same object (use the "
                        "target onboarding's recommended views when they exist), or fall back to a "
                        "single view only when the object is genuinely visible in one view. Never "
                        "guess a second pixel on the table/background."
                    )
                    messages = messages + [
                        {"role": "assistant", "content": raw},
                        {"role": "user", "content": repair},
                    ]
        except Exception as exc:
            raise RuntimeError(
                f"real-robot vision planning failed: {type(exc).__name__}: {exc}"
            ) from exc
        finally:
            client.close()

    def onboard_real(
        self,
        instruction: str,
        *,
        observation: RobotObservation,
        workspace_min: np.ndarray,
        workspace_max: np.ndarray,
        embodiment_name: str = "",
    ) -> dict[str, Any]:
        """Ask the model for target-specific pre-action visual calibration."""
        if not self._deepseek_ready:
            return {}
        settings = self._robot_llm_settings()
        client = self._stage.client(settings)
        started = time.perf_counter()
        try:
            messages = build_real_onboarding_messages(
                instruction,
                observation=observation,
                workspace_min=workspace_min,
                workspace_max=workspace_max,
                embodiment_name=embodiment_name,
            )
            raw, latency_ms = self._stage.complete_json(
                client, messages, started=started
            )
            profile = parse_real_onboarding_response(raw)
            profile["latency_ms"] = round(float(latency_ms), 1)
            profile["model"] = str(settings.model)
            return profile
        finally:
            client.close()

    def decide_from_feedback_real(
        self,
        instruction: str,
        *,
        observation: RobotObservation,
        calibrations: dict[str, CameraCalibration],
        geometry: RobotGeometry,
        workspace_min: np.ndarray,
        workspace_max: np.ndarray,
        last_step: Optional[DemoPlanStep] = None,
        last_success: Optional[bool] = None,
        last_reason: str = "",
        trace: Optional[list[str]] = None,
        remaining_steps: Optional[list[DemoPlanStep]] = None,
        history: Optional[list[dict[str, Any]]] = None,
        failure_process: Optional[Any] = None,
    ) -> FeedbackDecision:
        """Judge a step from fresh images/real state; never calls the oracle rule fallback."""
        if not self._deepseek_ready:
            return FeedbackDecision(
                success=False,
                reason="real-robot vision feedback unavailable: model not configured",
                steps=[],
                source="rules(fallback)",
            )
        settings = self._robot_feedback_llm_settings()
        client = self._stage.client(settings)
        started = time.perf_counter()
        try:
            messages = build_real_feedback_messages(
                instruction,
                observation=observation,
                workspace_min=workspace_min,
                workspace_max=workspace_max,
                last_step=last_step,
                last_success=last_success,
                last_reason=last_reason,
                trace=trace,
                remaining_steps=remaining_steps,
                history=history,
                failure_process=failure_process,
            )
            def _parse_feedback(raw_text: str, latency_value: float) -> FeedbackDecision:
                return parse_real_feedback_response(
                    raw_text,
                    calibrations=calibrations,
                    geometry=geometry,
                    workspace_min=workspace_min,
                    workspace_max=workspace_max,
                    depth_images=getattr(observation, "depth_images", None),
                    latency_ms=latency_value,
                    source="deepseek",
                    strict=not self._prompt_only(),
                )

            decision = self._complete_json_with_repair(
                client, messages, started=started, parse=_parse_feedback
            )
            decision.model = str(settings.model)
            decision.thinking = bool(settings.thinking)
            return decision
        except Exception as exc:
            return FeedbackDecision(
                success=False,
                reason=f"real-robot vision feedback unavailable: {type(exc).__name__}: {exc}",
                steps=[],
                source="rules(fallback)",
                error=f"{type(exc).__name__}: {exc}",
            )
        finally:
            client.close()

    def verify_completion_real(
        self,
        instruction: str,
        *,
        observation: RobotObservation,
        calibrations: dict[str, CameraCalibration],
        geometry: RobotGeometry,
        workspace_min: np.ndarray,
        workspace_max: np.ndarray,
        trace: Optional[list[str]] = None,
        history: Optional[list[dict[str, Any]]] = None,
        failure_process: Optional[Any] = None,
        deterministic_evidence: Optional[Mapping[str, Any]] = None,
    ) -> FeedbackDecision:
        """Final visual verification; on failure returns a conservative non-success."""
        if not self._deepseek_ready:
            return FeedbackDecision(
                success=False,
                reason="real-robot vision verification unavailable: model not configured",
                steps=[],
                source="rules(fallback)",
            )
        settings = self._robot_verify_llm_settings()
        client = self._stage.client(settings)
        started = time.perf_counter()
        try:
            messages = build_real_verify_messages(
                instruction,
                observation=observation,
                workspace_min=workspace_min,
                workspace_max=workspace_max,
                trace=trace,
                history=history,
                failure_process=failure_process,
                deterministic_evidence=deterministic_evidence,
            )
            def _parse_verify(raw_text: str, latency_value: float) -> FeedbackDecision:
                return parse_real_verify_response(
                    raw_text,
                    calibrations=calibrations,
                    geometry=geometry,
                    workspace_min=workspace_min,
                    workspace_max=workspace_max,
                    depth_images=getattr(observation, "depth_images", None),
                    latency_ms=latency_value,
                    source="deepseek",
                    model=str(settings.model),
                    strict=not self._prompt_only(),
                )

            decision = self._complete_json_with_repair(
                client, messages, started=started, parse=_parse_verify
            )
            decision.thinking = bool(settings.thinking)
            return decision
        except Exception as exc:
            return FeedbackDecision(
                success=False,
                reason=f"real-robot vision verification unavailable: {type(exc).__name__}: {exc}",
                steps=[],
                source="rules(fallback)",
                error=f"{type(exc).__name__}: {exc}",
            )
        finally:
            client.close()

    def propose_motion_real(
        self,
        instruction: str,
        *,
        observation: RobotObservation,
        calibrations: dict[str, CameraCalibration],
        geometry: RobotGeometry,
        workspace_min: np.ndarray,
        workspace_max: np.ndarray,
        skill: str = "",
        phase: str = "",
        tcp: Optional[Sequence[float]] = None,
        q: Optional[Sequence[float]] = None,
        qd: Optional[Sequence[float]] = None,
        q_target: Optional[Sequence[float]] = None,
        trace: Optional[list[str]] = None,
        history: Optional[list[dict[str, Any]]] = None,
        skill_goal: Optional[dict[str, Any]] = None,
    ) -> MotionProposal:
        """LLM motion proposal for one skill phase (``llm_ik`` execution mode).

        The model proposes a *relative TCP pose* (or an absolute base pose);
        the executor converts it to a Cartesian target and solves IK
        deterministically.  Any error returns a zero-translation proposal (the
        executor then keeps its own IK target).
        """
        if not self._deepseek_ready:
            return MotionProposal(
                reason="motion proposer unavailable: model not configured",
                source="rules(fallback)",
            )
        settings = self._robot_feedback_llm_settings()
        client = self._stage.client(settings)
        started = time.perf_counter()
        try:
            messages = build_real_motion_messages(
                instruction,
                observation=observation,
                workspace_min=workspace_min,
                workspace_max=workspace_max,
                skill=skill,
                phase=phase,
                tcp=tcp,
                trace=trace,
                history=history,
                skill_goal={
                    **(dict(skill_goal or {})),
                    "geometry": geometry.as_dict(),
                    "workspace_min": [float(v) for v in np.asarray(workspace_min).reshape(-1)[:3]],
                    "workspace_max": [float(v) for v in np.asarray(workspace_max).reshape(-1)[:3]],
                    "calibrations": sorted(str(k) for k in (calibrations or {})),
                },
            )
            raw, latency_ms = self._stage.complete_json(client, messages, started=started)
            decision = parse_real_motion_response(
                raw,
                latency_ms=latency_ms,
                source="deepseek",
                model=str(settings.model),
                max_step_m=(
                    0.0 if self._prompt_only() else MAX_MOTION_PROPOSAL_STEP_M
                ),
            )
            decision.thinking = bool(settings.thinking)
            return decision
        except Exception as exc:
            return MotionProposal(
                reason=f"motion proposer unavailable: {type(exc).__name__}: {exc}",
                confidence=0.0,
                source="rules(fallback)",
                error=f"{type(exc).__name__}: {exc}",
            )
        finally:
            client.close()

    def check_alignment_real(
        self,
        instruction: str,
        *,
        observation: RobotObservation,
        calibrations: dict[str, CameraCalibration],
        geometry: RobotGeometry,
        workspace_min: np.ndarray,
        workspace_max: np.ndarray,
        step: DemoPlanStep,
        trace: Optional[list[str]] = None,
        history: Optional[list[dict[str, Any]]] = None,
        attempt: int = 1,
        max_attempts: int = 0,
        previous_attempts: Optional[list[dict[str, Any]]] = None,
    ) -> AlignmentDecision:
        """Visual pre-release alignment gate (LLM decides the next action).

        On any error/ambiguity this fails closed (abort, no release) so the
        executor will never open the gripper without a model decision.  The
        model returns aligned / action / holding / corrections; a correction
        is a small relative TCP move (metres, robot base frame), applied
        slowly by the executor.
        """
        if not self._deepseek_ready:
            return AlignmentDecision(
                aligned=False,
                reason="alignment gate unavailable: model not configured",
                source="rules(fallback)",
            )
        # Alignment correction needs spatial reasoning: run the gate in
        # thinking mode (configurable via LLM_ROBOT_ALIGN_THINKING).
        settings = self._robot_align_llm_settings()
        def _attempt(attempt_settings: LLMSettings) -> AlignmentDecision:
            client = self._stage.client(attempt_settings)
            started = time.perf_counter()
            try:
                messages = build_real_align_messages(
                    instruction,
                    observation=observation,
                    workspace_min=workspace_min,
                    workspace_max=workspace_max,
                    step=step,
                    trace=trace,
                    history=history,
                    attempt=attempt,
                    max_attempts=max_attempts,
                    previous_attempts=previous_attempts,
                )
                raw, latency_ms = self._stage.complete_json(
                    client, messages, started=started
                )
                decision = parse_real_align_response(
                    raw,
                    latency_ms=latency_ms,
                    source="deepseek",
                    model=str(attempt_settings.model),
                    strict=not self._prompt_only(),
                )
                # If the model neither confirmed alignment nor said what to do
                # (empty action / zero corrections / no holding verdict), ask it
                # once to make its decision explicit.  We never invent an action.
                if (
                    not decision.aligned
                    and not decision.action
                    and float(np.linalg.norm(decision.corrections)) < 1e-4
                ):
                    repair = (
                        "You returned aligned=false with no action and zero corrections. "
                        "Choose one explicit next action for the controller: "
                        "\"release\" (only if aligned), \"correct\" (with nonzero dx/dy), "
                        "\"raise\" (with raise_dz) or \"abort\" (do not release). Also state "
                        "\"holding\": true|false from the images. Return the JSON now."
                    )
                    repair_messages = messages + [
                        {"role": "assistant", "content": raw},
                        {"role": "user", "content": repair},
                    ]
                    raw, repair_latency = self._stage.complete_json(
                        client, repair_messages, started=started
                    )
                    latency_ms = float(latency_ms) + float(repair_latency)
                    decision = parse_real_align_response(
                        raw,
                        latency_ms=latency_ms,
                        source="deepseek",
                        model=str(attempt_settings.model),
                        strict=not self._prompt_only(),
                    )
                decision.thinking = bool(attempt_settings.thinking)
                return decision
            finally:
                client.close()

        try:
            return _attempt(settings)
        except Exception as exc:
            # Thinking alignment can hit transport timeouts or return empty
            # content (reasoning token budget).  Retry once non-thinking so the
            # gate still gets an LLM verdict instead of becoming unavailable
            # for two consecutive checks and aborting the whole place.
            if bool(settings.thinking):
                try:
                    fallback = replace(
                        settings,
                        thinking=False,
                        reasoning_effort="",
                        max_tokens=min(int(settings.max_tokens), 4096),
                        timeout_s=max(float(settings.timeout_s), 30.0),
                    )
                    decision = _attempt(fallback)
                    setattr(decision, "fallback_reason", f"{type(exc).__name__}: {exc}")
                    return decision
                except Exception:
                    pass
            return AlignmentDecision(
                aligned=False,
                corrections=[0.0, 0.0, 0.0],
                reason=f"alignment gate unavailable: {type(exc).__name__}: {exc}",
                confidence=0.0,
                source="rules(fallback)",
                error=f"{type(exc).__name__}: {exc}",
            )

    def reflect_real(
        self,
        instruction: str,
        *,
        observation: RobotObservation,
        workspace_min: np.ndarray,
        workspace_max: np.ndarray,
        trace: Optional[list[str]] = None,
        history: Optional[list[dict[str, Any]]] = None,
        summary: str = "",
        alignment_history: Optional[list[dict[str, Any]]] = None,
        failure_process: Optional[Any] = None,
        external_note: str = "",
        playbook: Optional[dict[str, Any]] = None,
        outcome_ledger: Optional[list[dict[str, Any]]] = None,
        common_skills: Optional[list[dict[str, Any]]] = None,
        abstract_principles: Optional[list[dict[str, Any]]] = None,
        embodiment_profile: Optional[dict[str, Any]] = None,
        spatial_memory: Optional[list[dict[str, Any]]] = None,
    ) -> dict[str, Any]:
        """Post-round reflection for cross-round lesson memory; never raises."""
        if not self._deepseek_ready:
            return {"outcome": "partial", "lesson": "", "next_time": "", "skill_tips": {}, "source": "rules(fallback)"}
        def _attempt(attempt_settings: LLMSettings) -> dict[str, Any]:
            client = self._stage.client(attempt_settings)
            started = time.perf_counter()
            try:
                messages = build_real_reflect_messages(
                    instruction,
                    observation=observation,
                    workspace_min=workspace_min,
                    workspace_max=workspace_max,
                    trace=trace,
                    history=history,
                    summary=summary,
                    alignment_history=alignment_history,
                    failure_process=failure_process,
                    external_note=external_note,
                    playbook=playbook,
                    outcome_ledger=outcome_ledger,
                    common_skills=common_skills,
                    abstract_principles=abstract_principles,
                    embodiment_profile=embodiment_profile,
                    spatial_memory=spatial_memory,
                )
                raw, latency_ms = self._stage.complete_json(
                    client, messages, started=started
                )
                reflection = parse_real_reflection_response(
                    raw,
                    latency_ms=latency_ms,
                    source="deepseek",
                    model=str(attempt_settings.model),
                )
                reflection["thinking"] = bool(attempt_settings.thinking)
                return reflection
            finally:
                client.close()

        settings = self._robot_llm_settings()
        try:
            return _attempt(settings)
        except Exception as exc:
            # End-of-round reflection is the ONLY learning step now.  If a
            # thinking-mode reflection times out or fails, retry once without
            # thinking so a transient timeout does not erase the whole round's
            # lesson/playbook/spatial memory.
            if bool(settings.thinking):
                try:
                    fallback = replace(
                        settings,
                        thinking=False,
                        reasoning_effort="",
                        timeout_s=max(float(settings.timeout_s), 30.0),
                    )
                    reflection = _attempt(fallback)
                    reflection["fallback_reason"] = f"{type(exc).__name__}: {exc}"
                    return reflection
                except Exception as exc2:
                    return {
                        "outcome": "partial",
                        "lesson": "",
                        "next_time": "",
                        "skill_tips": {},
                        "source": "rules(fallback)",
                        "error": (
                            f"thinking reflection failed: {type(exc).__name__}: {exc}; "
                            f"non-thinking retry failed: {type(exc2).__name__}: {exc2}"
                        ),
                    }
            return {
                "outcome": "partial",
                "lesson": "",
                "next_time": "",
                "skill_tips": {},
                "source": "rules(fallback)",
                "error": f"{type(exc).__name__}: {exc}",
            }

    def plan(
        self,
        instruction: str,
        *,
        env_name: str,
        tcp: np.ndarray,
        workspace_min: np.ndarray,
        workspace_max: np.ndarray,
        targets: dict[str, np.ndarray],
        target_colors: Optional[dict[str, str]] = None,
        target_graspable: Optional[dict[str, bool]] = None,
        target_sizes: Optional[dict[str, Sequence[float]]] = None,
        history: Optional[list[dict[str, str]]] = None,
    ) -> DemoPlan:
        targets = _position_targets(targets)
        if self._deepseek_ready:
            client = self._stage.client(self.llm_settings)
            started = time.perf_counter()
            try:
                messages = build_plan_prompt(
                    instruction,
                    env_name=env_name,
                    tcp=tcp,
                    workspace_min=workspace_min,
                    workspace_max=workspace_max,
                    targets=targets,
                    target_colors=target_colors,
                    target_graspable=target_graspable,
                    target_sizes=target_sizes,
                    history=history,
                )
                raw, latency_ms = self._stage.complete_json(client, messages, started=started)
                plan = parse_plan_response(
                    raw,
                    workspace_min=workspace_min,
                    workspace_max=workspace_max,
                    targets=targets,
                    latency_ms=latency_ms,
                    source="deepseek",
                    target_colors=target_colors,
                    target_graspable=target_graspable,
                )
                plan.source = "deepseek"
                plan.model = str(self.llm_settings.model)
                plan.thinking = bool(self.llm_settings.thinking)
                plan = _apply_beside_offsets(plan, instruction, targets)
                return _enforce_grasp_target(
                    plan, instruction, targets, target_graspable, target_colors
                )
            except Exception as exc:
                fallback = self.rule_plan(
                    instruction,
                    env_name=env_name,
                    tcp=tcp,
                    workspace_min=workspace_min,
                    workspace_max=workspace_max,
                    targets=targets,
                    target_colors=target_colors,
                    target_graspable=target_graspable,
                )
                fallback.error = f"DeepSeek 调用失败，已回退规则规划: {type(exc).__name__}: {exc}"
                fallback.source = "rules(fallback)"
                return fallback
            finally:
                client.close()
        fallback = self.rule_plan(
            instruction,
            env_name=env_name,
            tcp=tcp,
            workspace_min=workspace_min,
            workspace_max=workspace_max,
            targets=targets,
            target_colors=target_colors,
            target_graspable=target_graspable,
        )
        if not (self.use_deepseek and self.llm_settings is not None and self.llm_settings.configured):
            if self.use_deepseek and self.llm_settings is not None:
                fallback.error = "未配置 DEEPSEEK_API_KEY（或 LLM_ROBOT_OFFLINE=1），使用规则规划"
            else:
                fallback.error = "当前为离线模式，使用规则规划"
        return fallback

    def rule_plan(
        self,
        instruction: str,
        *,
        env_name: str,
        tcp: np.ndarray,
        workspace_min: np.ndarray,
        workspace_max: np.ndarray,
        targets: dict[str, np.ndarray],
        target_colors: Optional[dict[str, str]] = None,
        target_graspable: Optional[dict[str, bool]] = None,
    ) -> DemoPlan:
        return self._ensure_fallback().plan(
            instruction,
            env_name=env_name,
            tcp=tcp,
            workspace_min=workspace_min,
            workspace_max=workspace_max,
            targets=targets,
            target_colors=target_colors,
            target_graspable=target_graspable,
        )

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
        return self._supervisor.decide_from_feedback(
            instruction,
            last_step=last_step,
            last_success=last_success,
            last_reason=last_reason,
            env_name=env_name,
            tcp=tcp,
            workspace_min=workspace_min,
            workspace_max=workspace_max,
            targets=targets,
            target_colors=target_colors,
            target_graspable=target_graspable,
            objects=objects,
            gripper=gripper,
            task_success=task_success,
            replan_index=replan_index,
            place_target=place_target,
            target_sizes=target_sizes,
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
        return self._supervisor.verify_completion(
            instruction,
            trace=trace,
            env_name=env_name,
            tcp=tcp,
            workspace_min=workspace_min,
            workspace_max=workspace_max,
            targets=targets,
            target_colors=target_colors,
            target_graspable=target_graspable,
            target_sizes=target_sizes,
            objects=objects,
            gripper=gripper,
            task_success=task_success,
            place_target=place_target,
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
        return self._supervisor._rule_feedback(
            instruction,
            last_step=last_step,
            last_success=last_success,
            last_reason=last_reason,
            targets=targets,
            target_graspable=target_graspable,
            replan_index=replan_index,
        )


def plan_dexsuite_instruction(
    instruction: str,
    *,
    env_name: str,
    tcp: np.ndarray,
    workspace_min: np.ndarray,
    workspace_max: np.ndarray,
    targets: dict[str, np.ndarray],
    target_colors: Optional[dict[str, str]] = None,
    target_graspable: Optional[dict[str, bool]] = None,
    target_sizes: Optional[dict[str, Sequence[float]]] = None,
    history: Optional[list[dict[str, str]]] = None,
    llm_settings: Optional[LLMSettings] = None,
    use_deepseek: bool = True,
) -> DemoPlan:
    """Convenience wrapper for one-off planning calls."""
    planner = DexSuitePlanner(llm_settings=llm_settings, use_deepseek=use_deepseek)
    return planner.plan(
        instruction,
        env_name=env_name,
        tcp=tcp,
        workspace_min=workspace_min,
        workspace_max=workspace_max,
        targets=targets,
        target_colors=target_colors,
        target_graspable=target_graspable,
        target_sizes=target_sizes,
        history=history,
    )
