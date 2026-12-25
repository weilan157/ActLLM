"""Model layer: System-1 action experts, tokenizers and DeepSeek clients.

The package is intentionally lazy: importing :mod:`llm_robot.models` does not
eagerly import PyTorch.  Access an expert attribute when you actually need the
model, or import the concrete module directly.
"""

from __future__ import annotations

from typing import Any

from .action_types import ActionChunk

__all__ = [
    "ActionChunk",
    "ExpertConfig",
    "FlowActionExpert",
    "JointTrajectoryResidualExpert",
    "PolicyRegistry",
    "PolicySpec",
    "default_policy_registry",
    "DiscreteActionTokenizer",
    "estimate_autoregressive_latency",
    "train_flow_expert",
    "evaluate_expert",
    "DeepSeekClient",
    "DeepSeekAPIError",
]


def __getattr__(name: str) -> Any:
    if name in {
        "ExpertConfig",
        "FlowActionExpert",
        "train_flow_expert",
        "evaluate_expert",
        "_baseline_chunks",
    }:
        from . import action_expert

        return getattr(action_expert, name)
    if name in {"DiscreteActionTokenizer", "estimate_autoregressive_latency"}:
        from . import tokenizer

        return getattr(tokenizer, name)
    if name in {"DeepSeekClient", "DeepSeekAPIError"}:
        from . import deepseek_client

        return getattr(deepseek_client, name)
    if name == "JointTrajectoryResidualExpert":
        from .trajectory_expert import JointTrajectoryResidualExpert

        return JointTrajectoryResidualExpert
    if name in {"PolicyRegistry", "PolicySpec", "default_policy_registry"}:
        from . import policy_registry

        return getattr(policy_registry, name)
    raise AttributeError(name)
