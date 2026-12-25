"""Shared data structures for the DexSuite planning agent."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Optional


@dataclass
class DemoPlanStep:
    type: str
    params: dict[str, Any] = field(default_factory=dict)
    description: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {"type": self.type, "params": dict(self.params), "description": self.description}


@dataclass
class DemoPlan:
    text: str = ""
    steps: list[DemoPlanStep] = field(default_factory=list)
    source: str = "rules"
    latency_ms: float = 0.0
    error: str = ""
    model: str = ""
    thinking: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "text": self.text,
            "steps": [step.to_dict() for step in self.steps],
            "source": self.source,
            "latency_ms": self.latency_ms,
            "error": self.error,
            "model": self.model,
            "thinking": self.thinking,
        }


@dataclass
class FeedbackDecision:
    """Result of feeding observed state back to the planner (agent loop)."""

    success: bool = False
    reason: str = ""
    steps: list[DemoPlanStep] = field(default_factory=list)
    source: str = "rules"
    latency_ms: float = 0.0
    error: str = ""
    model: str = ""
    thinking: bool = False
    # LLM-distilled reusable skill refinement (trigger -> check -> action) from
    # a failed step; fed back into later planning/reflection.
    skill_refinement: dict[str, str] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        out = {
            "success": self.success,
            "reason": self.reason,
            "steps": [step.to_dict() for step in self.steps],
            "source": self.source,
            "latency_ms": self.latency_ms,
            "error": self.error,
            "model": self.model,
            "thinking": self.thinking,
        }
        if self.skill_refinement:
            out["skill_refinement"] = dict(self.skill_refinement)
        return out


@dataclass
class AlignmentDecision:
    """Visual alignment gate decision at the pre-release hover pose.

    The LLM owns every judgement: whether the object is still held, whether
    the pose is aligned, and what the next action should be.  The controller
    only executes the returned action (no hardcoded closedness or retry
    thresholds).
    """

    aligned: bool = False
    corrections: list[float] = field(default_factory=lambda: [0.0, 0.0, 0.0])
    reason: str = ""
    confidence: float = 0.0
    evidence: str = ""
    # LLM-chosen next action at the gate:
    #   "release"    -> aligned, descend and open the gripper
    #   "correct"    -> apply `corrections` slowly and ask the gate again
    #   "raise"      -> lift the hover to get a clearer view, then ask again
    #   "abort"      -> do not release; keep the gripper closed and re-plan
    # "" means unspecified: derived from `aligned` + `corrections`.
    action: str = ""
    # LLM judgement on whether the object is still between the fingers.
    # None = not stated by the model; True/False = explicit model verdict.
    holding: Optional[bool] = None
    source: str = "rules"
    latency_ms: float = 0.0
    error: str = ""
    model: str = ""
    thinking: bool = False

    def to_dict(self) -> dict[str, Any]:
        out = {
            "aligned": self.aligned,
            "corrections": [float(v) for v in self.corrections],
            "reason": self.reason,
            "confidence": self.confidence,
            "evidence": self.evidence,
            "action": self.action,
            "source": self.source,
            "latency_ms": self.latency_ms,
            "error": self.error,
            "model": self.model,
            "thinking": self.thinking,
        }
        if self.holding is not None:
            out["holding"] = bool(self.holding)
        return out


ALLOWED_STEP_TYPES: tuple[str, ...] = ("move", "grip", "wait", "home", "pick", "place", "push", "stop")
MAX_PLAN_STEPS = 10
