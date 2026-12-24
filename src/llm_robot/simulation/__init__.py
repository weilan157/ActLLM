"""Simulation backends and their shared environment contracts.

Simulation modules only depend on NumPy plus their own backend (DexSuite,
Genesis, MuJoCo, ...).  Heavy optional backends are loaded lazily through
``__getattr__`` so importing ``llm_robot.simulation`` stays cheap.
"""

from __future__ import annotations

from typing import Any

__all__ = [
    "SimArm",
    "SimObject",
    "Observation",
    "KinematicsError",
    "DexSuiteSim",
    "DexSuiteObservation",
    "DexSuiteIKError",
    "DexSuiteImportError",
    "SINGLE_ARM_ENVS",
    "MANIPULATORS",
    "GRIPPERS",
    "import_dexsuite",
    "list_environments",
    "list_manipulators",
    "list_grippers",
    "grippers_for",
    "generate_reach_dataset",
    "generate_joint_dataset",
]


def __getattr__(name: str) -> Any:
    if name in {"SimArm", "SimObject", "Observation", "KinematicsError"}:
        from . import planar_arm

        return getattr(planar_arm, name)
    if name in {
        "DexSuiteSim",
        "DexSuiteObservation",
        "DexSuiteIKError",
        "DexSuiteImportError",
        "SINGLE_ARM_ENVS",
        "MANIPULATORS",
        "GRIPPERS",
        "import_dexsuite",
        "list_environments",
        "list_manipulators",
        "list_grippers",
        "grippers_for",
    }:
        from . import dexsuite

        return getattr(dexsuite, name)
    if name in {"generate_reach_dataset", "generate_joint_dataset"}:
        from . import synthesis

        return getattr(synthesis, name)
    raise AttributeError(name)
