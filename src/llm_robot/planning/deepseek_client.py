"""Backward-compatible facade for :mod:`llm_robot.models.deepseek_client`."""

from __future__ import annotations

from ..models.deepseek_client import (
    RETRYABLE_STATUS,
    DeepSeekAPIError,
    DeepSeekClient,
    _extract_content,
)

__all__ = ["DeepSeekClient", "DeepSeekAPIError"]
