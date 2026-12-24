"""Backward-compatible facade for :mod:`llm_robot.simulation.planar_arm`."""

from __future__ import annotations

from ..simulation.planar_arm import KinematicsError, Observation, SimArm, SimObject

__all__ = ["SimArm", "SimObject", "Observation", "KinematicsError"]
