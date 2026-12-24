"""Benchmarking and standard test-suite tooling.

Exports are resolved lazily so protocol-only commands (``llm-robot robodojo``)
do not import torch/the action expert just to read the 42-task catalog.
"""

from __future__ import annotations

import importlib
from typing import Any

__all__ = ["format_suite_report", "load_suite", "plan_matches_expectation", "run_suite"]

_SUITE_EXPORTS = frozenset(__all__)


def __getattr__(name: str) -> Any:
    if name in _SUITE_EXPORTS:
        value = getattr(importlib.import_module(".suite", __name__), name)
        globals()[name] = value
        return value
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
