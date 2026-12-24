"""Legacy action package facade.

The concrete implementations live in :mod:`llm_robot.models`.  Exports are
lazy so importing a lightweight type (e.g. ``ActionChunk``) no longer pulls in
PyTorch.  Use ``llm_robot.models.*`` for new code.
"""

from __future__ import annotations

from typing import Any

from .types import ActionChunk

__all__ = [
    "ActionChunk",
    "DiscreteActionTokenizer",
    "ExpertConfig",
    "FlowActionExpert",
    "estimate_autoregressive_latency",
    "generate_reach_dataset",
    "train_flow_expert",
]


def __getattr__(name: str) -> Any:
    if name in {"ExpertConfig", "FlowActionExpert", "generate_reach_dataset", "train_flow_expert"}:
        from . import flow_expert

        return getattr(flow_expert, name)
    if name in {"DiscreteActionTokenizer", "estimate_autoregressive_latency"}:
        from . import tokenizer

        return getattr(tokenizer, name)
    raise AttributeError(name)
