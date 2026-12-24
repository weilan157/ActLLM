"""Backward-compatible facade for :mod:`llm_robot.models.tokenizer`."""

from __future__ import annotations

from ..models.tokenizer import DiscreteActionTokenizer, estimate_autoregressive_latency

__all__ = ["DiscreteActionTokenizer", "estimate_autoregressive_latency"]
