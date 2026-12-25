"""System-1 motion proposal layer: how a skill phase gets its next action.

The executor consumes an ``ActionChunk``; *who proposes* that chunk is a
replaceable seam.  Three policies share one tiny interface:

* :class:`~.base.MotionPolicy` base protocol;
* :class:`~.llm_motion_policy.LlmMotionPolicy`  - LLM proposes a relative pose
  (delta xyz / rpy) and classical IK + rate-limited interpolation executes;
* :class:`~.expert_motion_policy.ExpertMotionPolicy` - the learned
  ``FlowActionExpert`` / action-policy family (previous default);
* :class:`~.hybrid_motion_policy.HybridMotionPolicy` - LLM proposes, the
  expert may shape/stabilise the chunk (mode B in the architecture note).

The LLM only *proposes* targets; IK, joint limits, speed limits and the
release interlock remain deterministic (System 0).
"""

from .base import (
    ExecutionMode,
    MotionCommand,
    MotionPolicy,
    build_motion_policy,
    default_execution_mode,
    resolve_execution_mode,
)
from .expert_motion_policy import ExpertMotionPolicy
from .hybrid_motion_policy import HybridMotionPolicy
from .llm_motion_policy import LlmMotionPolicy, ProposeFn

__all__ = [
    "ExecutionMode",
    "ExpertMotionPolicy",
    "HybridMotionPolicy",
    "LlmMotionPolicy",
    "MotionCommand",
    "MotionPolicy",
    "ProposeFn",
    "build_motion_policy",
    "default_execution_mode",
    "resolve_execution_mode",
]
