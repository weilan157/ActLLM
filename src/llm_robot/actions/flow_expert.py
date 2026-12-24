"""Backward-compatible facade for :mod:`llm_robot.models.action_expert`.

The implementation now lives in the model layer; this module keeps the historic
import path (and private helpers used by tests/benchmarks) working.
"""

from __future__ import annotations

from ..models.action_expert import (
    POSITION_SCALE,
    VELOCITY_SCALE,
    ExpertConfig,
    FlowActionExpert,
    _ActionNet,
    _baseline_chunks,
    _residual_targets,
    _sinusoidal_embedding,
    evaluate_expert,
    train_flow_expert,
)
from ..simulation.planar_arm import SimArm
from ..simulation.synthesis import (
    _rollout_chunk,
    _rollout_joint_chunk,
    generate_joint_dataset,
    generate_reach_dataset,
)

__all__ = [
    "POSITION_SCALE",
    "VELOCITY_SCALE",
    "ExpertConfig",
    "FlowActionExpert",
    "generate_reach_dataset",
    "generate_joint_dataset",
    "train_flow_expert",
    "evaluate_expert",
]
