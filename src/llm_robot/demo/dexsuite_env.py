"""Backward-compatible facade for :mod:`llm_robot.simulation.dexsuite`.

New code should import from :mod:`llm_robot.simulation.dexsuite` (or the
canonical modules inside it).  The public and private names below are kept as
explicit aliases so existing scripts and multi-robot tests continue to work.
"""

from __future__ import annotations

from ..simulation.dexsuite.adapter import DexSuiteObservation, DexSuiteSim
from ..simulation.dexsuite.bootstrap import (
    GRIPPERS,
    IK_MAX_POS_ERROR,
    MANIPULATORS,
    SINGLE_ARM_ENVS,
    DexSuiteIKError,
    DexSuiteImportError,
    _DEVICE_READY,
    _MIMIC_PATCHED,
    _ensure_torch_jit_script_compat,
    _patch_mimic_urdfs,
    _rotate_inv_wxyz,
    _to_numpy,
    _vec,
    _warm_up_torch_dynamo,
    grippers_for,
    import_dexsuite,
    list_environments,
    list_grippers,
    list_manipulators,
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
