"""Shared data structures for the DexSuite planning agent."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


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

    def to_dict(self) -> dict[str, Any]:
        return {
            "success": self.success,
            "reason": self.reason,
            "steps": [step.to_dict() for step in self.steps],
            "source": self.source,
            "latency_ms": self.latency_ms,
            "error": self.error,
            "model": self.model,
            "thinking": self.thinking,
        }


@dataclass
class AlignmentDecision:
    """Visual alignment gate decision at the pre-release hover pose."""

    aligned: bool = False
    corrections: list[float] = field(default_factory=lambda: [0.0, 0.0, 0.0])
    reason: str = ""
    confidence: float = 0.0
    evidence: str = ""
    source: str = "rules"
    latency_ms: float = 0.0
    error: str = ""
    model: str = ""
    thinking: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "aligned": self.aligned,
            "corrections": [float(v) for v in self.corrections],
            "reason": self.reason,
            "confidence": self.confidence,
            "evidence": self.evidence,
            "source": self.source,
            "latency_ms": self.latency_ms,
            "error": self.error,
            "model": self.model,
            "thinking": self.thinking,
        }


ALLOWED_STEP_TYPES: tuple[str, ...] = ("move", "grip", "wait", "home", "pick", "place", "push", "stop")
MAX_PLAN_STEPS = 10
