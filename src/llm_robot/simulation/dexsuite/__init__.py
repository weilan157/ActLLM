"""DexSuite simulation backend (lazy package facade).

``catalog`` is intentionally importable without loading torch/Genesis;
``bootstrap`` owns upstream import quirks and ``adapter`` owns the actual
environment/observation contract.
"""

from __future__ import annotations

from typing import Any

from .catalog import (
    GRIPPERS,
    IK_MAX_POS_ERROR,
    MANIPULATORS,
    SINGLE_ARM_ENVS,
)

__all__ = [
    "DexSuiteSim",
    "DexSuiteObservation",
    "DexSuiteIKError",
    "DexSuiteImportError",
    "SINGLE_ARM_ENVS",
    "MANIPULATORS",
    "GRIPPERS",
    "IK_MAX_POS_ERROR",
    "import_dexsuite",
    "list_environments",
    "list_manipulators",
    "list_grippers",
    "grippers_for",
]


def __getattr__(name: str) -> Any:
    if name in {"DexSuiteSim", "DexSuiteObservation"}:
        from . import adapter

        return getattr(adapter, name)
    if name in {
        "DexSuiteIKError",
        "DexSuiteImportError",
        "import_dexsuite",
        "list_environments",
        "list_manipulators",
        "list_grippers",
        "grippers_for",
    }:
        from . import bootstrap

        return getattr(bootstrap, name)
    raise AttributeError(name)
