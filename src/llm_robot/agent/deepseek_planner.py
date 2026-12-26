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
from typing import Any, Callable, Optional, Sequence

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


def _vec_close(a: Any, b: Any, tol: float) -> bool:
    try:
        va = np.asarray(a, dtype=float).reshape(-1)
        vb = np.asarray(b, dtype=float).reshape(-1)
        if va.size == 0 or va.size != vb.size:
            return False
        return bool(np.all(np.isfinite(va)) and np.all(np.abs(va - vb) <= tol))
    except (TypeError, ValueError):
        return False


def _step_matches_avoided(step: Any, avoid: dict[str, Any]) -> bool:
    """True when a planned step is the exact failed action to avoid."""
    if str(getattr(step, "type", "")) != str(avoid.get("type", "")):
        return False
    params = dict(getattr(step, "params", {}) or {})
    if avoid.get("target_xyz") is not None:
        return _vec_close(params.get("target_xyz"), avoid.get("target_xyz"), 0.004)
    if avoid.get("relative"):
        # Relative moves can be encoded with target_xyz too; compare deltas if present.
        keys = ("dx", "dy", "dz")
        if all(k in avoid for k in keys):
            return all(
                _vec_close([params.get(k, 0.0)], [avoid.get(k, 0.0)], 0.004)
                for k in keys
            )
    if all(k in avoid for k in ("x", "y", "z")):
        return all(
            _vec_close([params.get(k, 0.0)], [avoid.get(k, 0.0)], 0.004)
            for k in ("x", "y", "z")
        )
    if avoid.get("camera") and avoid.get("pixel") is not None:
        return (
            str(params.get("camera", "")) == str(avoid.get("camera", ""))
            and _vec_close(params.get("pixel"), avoid.get("pixel"), 2.5)
            and (
                not avoid.get("camera2")
                or (
                    str(params.get("camera2", "")) == str(avoid.get("camera2", ""))
                    and _vec_close(params.get("pixel2"), avoid.get("pixel2"), 2.5)
                )
            )
        )
    return False


def _plan_repeats_avoided(
    plan: DemoPlan, avoid_actions: Optional[list[dict[str, Any]]]
) -> Optional[dict[str, Any]]:
    for step in list(getattr(plan, "steps", []) or []):
        for avoid in avoid_actions or []:
            if isinstance(avoid, dict) and _step_matches_avoided(step, avoid):
                return dict(avoid)
    return None


_SPATIAL_STOPWORDS = {
    "cube", "cubes", "top", "face", "surface", "final", "stack", "stacked",
    "on", "the", "current", "after", "round", "slip", "slipped", "object",
    "target", "point", "centre", "center", "base", "side", "and", "of",
}


def _object_tokens(text: Any) -> set[str]:
    import re

    words = re.findall(r"[a-z0-9]+", str(text or "").lower())
    return {w for w in words if w not in _SPATIAL_STOPWORDS}


def _objects_match(label: Any, memory_object: Any) -> bool:
    a, b = _object_tokens(label), _object_tokens(memory_object)
    if not a or not b:
        return False
    return bool(a & b)


def _spatial_anchor_conflict(
    plan: DemoPlan, spatial_memory: Optional[list[dict[str, Any]]]
) -> Optional[dict[str, Any]]:
    """Reject a fresh target that contradicts a high-confidence verified anchor.

    This is a sanity check against the LLM's own spatial memory, not an oracle:
    * a place target z far below a verified top-face anchor is a base/side click;
    * a pick target z far above a verified grasp anchor is an air click.
    The planner gets the concrete conflict and repairs/re-grounds the click.
    """
    for index, step in enumerate(list(getattr(plan, "steps", []) or [])):
        step_type = str(getattr(step, "type", ""))
        if step_type not in {"pick", "place"}:
            continue
        params = dict(getattr(step, "params", {}) or {})
        xyz = params.get("target_xyz")
        if xyz is None:
            continue
        try:
            target = np.asarray(xyz, dtype=float).reshape(-1)
        except (TypeError, ValueError):
            continue
        if target.size < 3 or not np.all(np.isfinite(target[:3])):
            continue
        label = params.get("label", "")
        if step_type == "place":
            top_zs: list[float] = []
            for memory in spatial_memory or []:
                if not isinstance(memory, dict):
                    continue
                try:
                    confidence = float(memory.get("confidence", 0.0) or 0.0)
                except (TypeError, ValueError):
                    confidence = 0.0
                kind = str(memory.get("kind", "")).lower()
                surface = str(memory.get("surface", "")).lower()
                if (
                    kind in {"place", "target"}
                    and confidence >= 0.4
                    and surface not in {"base", "side", "center", "final_stack"}
                    and _objects_match(label, memory.get("object"))
                ):
                    try:
                        mem = np.asarray(memory.get("target_xyz"), dtype=float).reshape(-1)
                        if mem.size >= 3 and float(mem[2]) > 0.001:
                            top_zs.append(float(mem[2]))
                    except (TypeError, ValueError):
                        pass
            if top_zs and float(target[2]) > min(top_zs) + 0.06:
                best = min(
                    (
                        dict(m)
                        for m in (spatial_memory or [])
                        if isinstance(m, dict)
                        and str(m.get("kind", "")).lower() in {"place", "target"}
                        and _objects_match(label, m.get("object"))
                        and m.get("target_xyz") is not None
                    ),
                    key=lambda m: float(np.asarray(m["target_xyz"]).reshape(-1)[2]),
                )
                return {
                    "step_index": index,
                    "type": "place",
                    "object": label,
                    "target_xyz": [round(float(v), 4) for v in target[:3]],
                    "anchor": best,
                    "reason": (
                        "place target z is >6 cm above the lowest verified "
                        "top-face/target anchor; likely a hover height, not a "
                        "top-face drop point"
                    ),
                }
        for memory in spatial_memory or []:
            if not isinstance(memory, dict):
                continue
            try:
                confidence = float(memory.get("confidence", 0.0) or 0.0)
            except (TypeError, ValueError):
                confidence = 0.0
            mem_xyz = memory.get("target_xyz")
            if mem_xyz is None or not _objects_match(label, memory.get("object")):
                continue
            try:
                mem = np.asarray(mem_xyz, dtype=float).reshape(-1)
            except (TypeError, ValueError):
                continue
            if mem.size < 3:
                continue
            kind = str(memory.get("kind", "")).lower()
            surface = str(memory.get("surface", "")).lower()
            if (
                step_type == "place"
                and kind == "place"
                and confidence >= 0.8
                and surface not in {"base", "side", "center"}
                and float(target[2]) < float(mem[2]) - 0.018
            ):
                return {
                    "step_index": index,
                    "type": "place",
                    "object": label,
                    "target_xyz": [round(float(v), 4) for v in target[:3]],
                    "anchor": dict(memory),
                    "reason": (
                        "place target z is >1.8 cm below the verified top-face "
                        "anchor; likely a base/side click"
                    ),
                }
            if (
                step_type == "pick"
                and kind == "grasp"
                and confidence >= 0.85
                and float(target[2]) > float(mem[2]) + 0.04
            ):
                return {
                    "step_index": index,
                    "type": "pick",
                    "object": label,
                    "target_xyz": [round(float(v), 4) for v in target[:3]],
                    "anchor": dict(memory),
                    "reason": (
                        "pick target z is >4 cm above the verified grasp anchor; "
                        "likely an air/table click"
                    ),
                }
    return None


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

    def _ensure_fallback(self) -> "RuleBasedDexSuitePlanner":
        if self.fallback is None:
            self.fallback = RuleBasedDexSuitePlanner()
        return self.fallback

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
        return replace(
            base,
            thinking=thinking,
            max_tokens=max(int(base.max_tokens), 4096),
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
            max_tokens=max(int(base.max_tokens), 4096),
            timeout_s=min(float(base.timeout_s), max(5.0, align_timeout)),
            max_retries=max(0, align_retries),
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
            )
            # Deterministic validation can reject a grounded plan (e.g. a
            # single-view move, a pixel outside the workspace or a two-view
            # correspondence that disagrees).  Give the model the validator
            # error once and let it repair its own JSON before failing.
            for attempt in range(3):
                raw, latency_ms = self._stage.complete_json(client, messages, started=started)
                plan = None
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
                    )
                    repeated = _plan_repeats_avoided(plan, avoid_actions)
                    if repeated:
                        raise ValueError(
                            "plan repeats an action that already failed in the "
                            "previous round of this same scene: "
                            + str(repeated)
                        )
                    anchor_conflict = _spatial_anchor_conflict(plan, spatial_memory)
                    if anchor_conflict:
                        raise ValueError(
                            "spatial anchor conflict: " + str(anchor_conflict)
                        )
                    plan.source = "deepseek"
                    plan.model = str(settings.model)
                    plan.thinking = bool(settings.thinking)
                    return plan
                except Exception as exc:
                    if attempt >= 2:
                        # Avoid-action / spatial-anchor checks are advisory
                        # guards: never let them abort the whole retry loop
                        # (the UI previously stopped with "重试启动失败" when
                        # the LLM could not produce a different plan).  Accept
                        # the last parsed plan; the stagnation cap / avoid
                        # prompts still limit repeated failures.
                        soft_conflict = (
                            "repeats an action that already failed" in str(exc)
                            or "spatial anchor conflict" in str(exc)
                        )
                        if plan is not None and soft_conflict:
                            plan.source = "deepseek"
                            plan.model = str(settings.model)
                            plan.thinking = bool(settings.thinking)
                            try:
                                setattr(plan, "validation_warnings", [str(exc)])
                            except Exception:
                                pass
                            return plan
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
                    if "repeats an action that already failed" in str(exc):
                        repair += (
                            " The plan repeated an EXACT previously failed action. "
                            "Do not reuse its target_xyz, relative delta, or camera-pixel pair: "
                            "re-ground from the CURRENT images, choose a different pixel pair/"
                            "view/depth/approach, or use a different target point."
                        )
                    if "spatial anchor conflict" in str(exc):
                        repair += (
                            " Your place/pick target contradicts a high-confidence spatial "
                            "memory anchor from the LLM's own earlier successful action "
                            "(e.g. place z is far below the verified top-face anchor, "
                            "place z is a hover height >6 cm above the top-face anchor, or "
                            "pick z is far above the verified grasp anchor). Re-ground the "
                            "TOP FACE / object centre from the CURRENT images; do not use "
                            "a base/side pixel, a hover height, or a hand-typed air height. "
                            "Keep the verified top-face anchor when fresh clicks disagree."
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
        settings = self._stage.supervisor_settings or self.llm_settings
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
            raw, latency_ms = self._stage.complete_json(client, messages, started=started)
            decision = parse_real_feedback_response(
                raw,
                calibrations=calibrations,
                geometry=geometry,
                workspace_min=workspace_min,
                workspace_max=workspace_max,
                        depth_images=getattr(observation, "depth_images", None),
                latency_ms=latency_ms,
                source="deepseek",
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
    ) -> FeedbackDecision:
        """Final visual verification; on failure returns a conservative non-success."""
        if not self._deepseek_ready:
            return FeedbackDecision(
                success=False,
                reason="real-robot vision verification unavailable: model not configured",
                steps=[],
                source="rules(fallback)",
            )
        settings = self._robot_llm_settings()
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
            )
            raw, latency_ms = self._stage.complete_json(client, messages, started=started)
            decision = parse_real_verify_response(
                raw,
                calibrations=calibrations,
                geometry=geometry,
                workspace_min=workspace_min,
                workspace_max=workspace_max,
                        depth_images=getattr(observation, "depth_images", None),
                latency_ms=latency_ms,
                source="deepseek",
                model=str(settings.model),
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
        settings = self._robot_llm_settings()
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
                max_step_m=MAX_MOTION_PROPOSAL_STEP_M,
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
        client = self._stage.client(settings)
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
            raw, latency_ms = self._stage.complete_json(client, messages, started=started)
            decision = parse_real_align_response(
                raw,
                latency_ms=latency_ms,
                source="deepseek",
                model=str(settings.model),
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
                    model=str(settings.model),
                )
            decision.thinking = bool(settings.thinking)
            return decision
        except Exception as exc:
            return AlignmentDecision(
                aligned=False,
                corrections=[0.0, 0.0, 0.0],
                reason=f"alignment gate unavailable: {type(exc).__name__}: {exc}",
                confidence=0.0,
                source="rules(fallback)",
                error=f"{type(exc).__name__}: {exc}",
            )
        finally:
            client.close()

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
        settings = self._robot_llm_settings()
        client = self._stage.client(settings)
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
            raw, latency_ms = self._stage.complete_json(client, messages, started=started)
            reflection = parse_real_reflection_response(
                raw,
                latency_ms=latency_ms,
                source="deepseek",
                model=str(settings.model),
            )
            reflection["thinking"] = bool(settings.thinking)
            return reflection
        except Exception as exc:
            return {
                "outcome": "partial",
                "lesson": "",
                "next_time": "",
                "skill_tips": {},
                "source": "rules(fallback)",
                "error": f"{type(exc).__name__}: {exc}",
            }
        finally:
            client.close()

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
