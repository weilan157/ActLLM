"""Legacy DexSuite demo facade.

The implementation is being split into ``simulation/``, ``agent/``, ``models/``
and ``ui/``.  Existing imports keep working through lazy re-exports and thin
submodule shims; importing this package no longer loads PyTorch or PySide6.
"""

from __future__ import annotations

import importlib
from typing import Any

__all__ = [
    "DexSuiteSim",
    "DexSuiteObservation",
    "DexSuiteIKError",
    "DexSuiteImportError",
    "SINGLE_ARM_ENVS",
    "list_environments",
    "list_manipulators",
    "list_grippers",
    "grippers_for",
    "DemoPlan",
    "DemoPlanStep",
    "FeedbackDecision",
    "DexSuitePlanner",
    "RuleBasedDexSuitePlanner",
    "build_plan_prompt",
    "build_feedback_prompt",
    "parse_plan_response",
    "parse_feedback_response",
    "plan_dexsuite_instruction",
    "DemoController",
    "DemoEvent",
    "DemoRun",
    "build_demo_expert",
    "ActionChunkRunner",
]

_EXPORTS: dict[str, tuple[str, str]] = {}
for _name in (
    "DexSuiteSim",
    "DexSuiteObservation",
    "DexSuiteIKError",
    "DexSuiteImportError",
    "SINGLE_ARM_ENVS",
    "list_environments",
    "list_manipulators",
    "list_grippers",
    "grippers_for",
):
    _EXPORTS[_name] = (".dexsuite_env", _name)
for _name in (
    "DemoPlan",
    "DemoPlanStep",
    "FeedbackDecision",
    "DexSuitePlanner",
    "RuleBasedDexSuitePlanner",
    "build_plan_prompt",
    "build_feedback_prompt",
    "parse_plan_response",
    "parse_feedback_response",
    "plan_dexsuite_instruction",
):
    _EXPORTS[_name] = (".planner", _name)
for _name in ("DemoController", "DemoEvent", "DemoRun", "build_demo_expert"):
    _EXPORTS[_name] = (".controller", _name)
_EXPORTS["ActionChunkRunner"] = (".runner", "ActionChunkRunner")

_MODULES = {"app", "planner", "controller", "runner", "dexsuite_env"}


def __getattr__(name: str) -> Any:
    if name in _MODULES:
        module = importlib.import_module(f"{__name__}.{name}")
        globals()[name] = module
        return module
    target = _EXPORTS.get(name)
    if target is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    module = importlib.import_module(target[0], __name__)
    value = getattr(module, target[1])
    globals()[name] = value
    return value
