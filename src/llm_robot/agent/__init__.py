"""Agent planning layer for the DexSuite demo.

The modules in this package are pure planning/agent logic: they never import
``llm_robot.demo`` (controller, runner or simulator).  The legacy
``llm_robot.demo.planner`` path re-exports the same objects for compatibility.
"""

from .deepseek_planner import DexSuitePlanner, plan_dexsuite_instruction
from .llm import LLMStage
from .parsers import (
    parse_feedback_response,
    parse_plan_response,
    parse_verify_response,
)
from .prompts import (
    build_feedback_prompt,
    build_plan_prompt,
    build_verify_prompt,
)
from .rule_planner import RuleBasedDexSuitePlanner
from .schemas import (
    ALLOWED_STEP_TYPES,
    MAX_PLAN_STEPS,
    AlignmentDecision,
    DemoPlan,
    DemoPlanStep,
    FeedbackDecision,
)
from .supervisor import DexSuiteSupervisor

__all__ = [
    "ALLOWED_STEP_TYPES",
    "MAX_PLAN_STEPS",
    "AlignmentDecision",
    "DemoPlan",
    "DemoPlanStep",
    "FeedbackDecision",
    "DexSuitePlanner",
    "RuleBasedDexSuitePlanner",
    "LLMStage",
    "DexSuiteSupervisor",
    "build_plan_prompt",
    "build_feedback_prompt",
    "build_verify_prompt",
    "parse_plan_response",
    "parse_feedback_response",
    "parse_verify_response",
    "plan_dexsuite_instruction",
    "ActionChunkRunner",
    "DemoController",
    "DemoRun",
    "DemoEvent",
    "build_demo_expert",
    "load_or_build_demo_expert",
    "AgentSession",
    "SessionSnapshot",
]


def __getattr__(name: str):
    """Lazily expose execution/orchestration classes without importing torch eagerly."""
    if name == "ActionChunkRunner":
        from .executor import ActionChunkRunner

        return ActionChunkRunner
    if name in {
        "DemoController",
        "DemoRun",
        "DemoEvent",
        "build_demo_expert",
        "load_or_build_demo_expert",
    }:
        from . import orchestrator

        return getattr(orchestrator, name)
    if name in {"AgentSession", "SessionSnapshot"}:
        from .session import AgentSession, SessionSnapshot

        return AgentSession if name == "AgentSession" else SessionSnapshot
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
