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
    # Pixel + camera name of the HELD OBJECT's centre as seen by the model.
    # The deterministic layer projects it onto the placement plane and compares
    # with the planned drop point (geometry check; also yields a metric
    # horizontal correction when the model gave no dx/dy of its own).
    object_pixel: Optional[list[float]] = None
    object_camera: str = ""
    # Optional second view of the same held-object centre; when both are
    # present the geometry layer triangulates the exact 3-D position instead
    # of intersecting a single view with a plane.
    object_pixel2: Optional[list[float]] = None
    object_camera2: str = ""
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
            "object_pixel": (
                None if self.object_pixel is None else [float(v) for v in self.object_pixel]
            ),
            "object_camera": self.object_camera,
            "object_pixel2": (
                None if self.object_pixel2 is None else [float(v) for v in self.object_pixel2]
            ),
            "object_camera2": self.object_camera2,
            "source": self.source,
            "latency_ms": self.latency_ms,
            "error": self.error,
            "model": self.model,
            "thinking": self.thinking,
        }
        if self.holding is not None:
            out["holding"] = bool(self.holding)
        return out


@dataclass
class MotionProposal:
    """One LLM motion proposal for a skill phase (``llm_ik`` mode).

    The model proposes *intent* - a relative TCP pose or an absolute base
    pose - and the deterministic layer (IK + rate-limited interpolation +
    safety) decides whether/how to execute it.  Frames are explicit so the
    proposal is unambiguous.
    """

    frame: str = "tcp"  # "tcp" (relative) | "base" (absolute)
    translation_m: list[float] = field(default_factory=lambda: [0.0, 0.0, 0.0])
    target_xyz: Optional[list[float]] = None
    rotation_rpy_rad: list[float] = field(default_factory=lambda: [0.0, 0.0, 0.0])
    gripper: str = "hold"  # "hold" | "open" | "close"
    termination: str = ""
    skill: str = ""
    reason: str = ""
    confidence: float = 0.0
    source: str = "deepseek"
    latency_ms: float = 0.0
    error: str = ""
    model: str = ""
    thinking: bool = False

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "skill": str(self.skill),
            "reference_frame": str(self.frame),
            "motion": {
                "type": "relative_pose" if self.frame == "tcp" else "absolute_pose",
                "translation_m": [float(v) for v in self.translation_m],
                "rotation_rpy_rad": [float(v) for v in self.rotation_rpy_rad],
            },
            "gripper": {"command": str(self.gripper)},
            "termination": {"condition": str(self.termination)},
            "reason": str(self.reason),
            "confidence": float(self.confidence),
            "source": self.source,
            "latency_ms": float(self.latency_ms),
            "model": self.model,
            "thinking": self.thinking,
        }
        if self.target_xyz is not None:
            out["motion"]["target_xyz"] = [float(v) for v in self.target_xyz]
        if self.error:
            out["error"] = str(self.error)
        return out


ALLOWED_STEP_TYPES: tuple[str, ...] = ("move", "grip", "wait", "home", "pick", "place", "push", "stop")
MAX_PLAN_STEPS = 10
