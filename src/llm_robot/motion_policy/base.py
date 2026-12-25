"""Core types for the System-1 motion proposal layer.

A ``MotionPolicy`` maps the current (q, qd, q_target) to an ``ActionChunk``,
which is the only thing the executor replays.  How it gets there differs:

* ``LlmMotionPolicy``   - a relative pose proposal is converted to a Cartesian
  target, solved with IK, and interpolated over the chunk horizon;
* ``ExpertMotionPolicy`` - the learned action expert samples a chunk;
* ``HybridMotionPolicy`` - the LLM target seeds the chunk, the expert adds a
  bounded residual.

The same mode switch drives both the DexSuite executor and the planar runtime,
so every experiment compares the same skill-level interface.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Optional, Protocol, Sequence, runtime_checkable

import numpy as np


class ExecutionMode(str, Enum):
    """The three switchable System-1 execution modes."""

    LLM_IK = "llm_ik"  # LLM proposes relative pose -> IK -> joint interpolation
    EXPERT = "expert"  # learned action expert (FlowActionExpert / ACT / diffusion / flow)
    HYBRID = "hybrid"  # LLM proposal + bounded expert residual

    @classmethod
    def parse(cls, value: Any) -> "ExecutionMode":
        if isinstance(value, ExecutionMode):
            return value
        text = str(value or "").strip().lower().replace("-", "_")
        aliases = {
            "llm": cls.LLM_IK,
            "llm_ik": cls.LLM_IK,
            "ik": cls.LLM_IK,
            "llm_ik_mode": cls.LLM_IK,
            "expert": cls.EXPERT,
            "flow": cls.EXPERT,
            "action_expert": cls.EXPERT,
            "hybrid": cls.HYBRID,
            "llm_expert": cls.HYBRID,
        }
        if text in aliases:
            return aliases[text]
        raise ValueError(
            f"unknown execution mode {value!r}; expected one of "
            f"{[m.value for m in cls]}"
        )


@dataclass(frozen=True)
class MotionCommand:
    """One structured motion intent (what an LLM may propose).

    Exactly one of ``translation_m`` (delta xyz), ``target_xyz`` (absolute
    base-frame position) or ``rotation_rpy_rad`` is meaningful; see
    :mod:`~llm_robot.motion_policy.llm_motion_policy` for the rules.

    Frames are explicit so a proposal is unambiguous:

    * ``frame="tcp"`` / ``"relative_tcp"`` -> ``translation_m`` is a delta in
      the current TCP frame (``T_base_target = T_base_tcp @ delta``);
    * ``frame="base"`` / ``"absolute_base"`` -> ``target_xyz`` is in the robot
      base frame.
    """

    frame: str = "base"
    translation_m: Optional[np.ndarray] = None  # base-frame delta (after frame conversion)
    target_xyz: Optional[np.ndarray] = None
    rotation_rpy_rad: Optional[np.ndarray] = None
    gripper: Optional[str] = None  # "hold" | "open" | "close"
    termination: str = ""
    skill: str = ""
    reason: str = ""

    def as_dict(self) -> dict[str, Any]:
        return {
            "frame": self.frame,
            "translation_m": (
                None if self.translation_m is None else [float(v) for v in self.translation_m]
            ),
            "target_xyz": (
                None if self.target_xyz is None else [float(v) for v in self.target_xyz]
            ),
            "rotation_rpy_rad": (
                None
                if self.rotation_rpy_rad is None
                else [float(v) for v in self.rotation_rpy_rad]
            ),
            "gripper": self.gripper,
            "termination": self.termination,
            "skill": self.skill,
            "reason": self.reason,
        }


@runtime_checkable
class MotionPolicy(Protocol):
    """A System-1 proposer: observation + target -> action chunk."""

    name: str
    mode: ExecutionMode

    def propose(
        self,
        q: np.ndarray,
        qd: np.ndarray,
        q_target: np.ndarray,
        *,
        skill: str = "reach",
        tcp: Optional[np.ndarray] = None,
        skill_goal: Optional[MappingLike] = None,
        world_state: Optional[MappingLike] = None,
    ) -> Any: ...


# Lightweight structural type alias (no typing import noise at call sites).
MappingLike = dict[str, Any]


class _ModePolicyFactory:
    """Map an :class:`ExecutionMode` to a concrete policy (and a description)."""

    def __init__(self) -> None:
        self._builders: dict[ExecutionMode, Any] = {}
        self._descriptions: dict[ExecutionMode, str] = {}

    def register(self, mode: ExecutionMode, builder: Any, description: str = "") -> None:
        self._builders[ExecutionMode.parse(mode)] = builder
        self._descriptions[ExecutionMode.parse(mode)] = description

    def build(self, mode: Any, **kwargs: Any) -> Any:
        parsed = ExecutionMode.parse(mode)
        if parsed not in self._builders:
            raise KeyError(
                f"no motion policy registered for mode {parsed.value!r}; "
                f"available: {sorted(m.value for m in self._builders)}"
            )
        return self._builders[parsed](**kwargs)

    def describe(self) -> dict[str, str]:
        return {mode.value: text for mode, text in self._descriptions.items()}


def default_execution_mode() -> ExecutionMode:
    """The default System-1 mode: ``llm_ik`` (LLM + classical IK).

    Overridable with ``LLM_ROBOT_EXECUTION_MODE`` (``llm_ik`` | ``expert`` |
    ``hybrid``).  An invalid value falls back to ``llm_ik`` with no crash: a
    bad env var must never block a launch.
    """
    raw = os.environ.get("LLM_ROBOT_EXECUTION_MODE", "llm_ik")
    try:
        return ExecutionMode.parse(raw)
    except ValueError:
        return ExecutionMode.LLM_IK


def resolve_execution_mode(
    value: Any = None, *, expert: Any = None
) -> ExecutionMode:
    """Resolve the execution mode from an explicit value or the environment.

    If ``value`` is None, the env default is used.  A caller that explicitly
    passed a learned ``expert`` (the legacy constructor) keeps the expert path
    unless an env override says otherwise.
    """
    if value is not None:
        return ExecutionMode.parse(value)
    env_override = os.environ.get("LLM_ROBOT_EXECUTION_MODE", "").strip()
    if env_override:
        try:
            return ExecutionMode.parse(env_override)
        except ValueError:
            pass
    if expert is not None:
        return ExecutionMode.EXPERT
    return ExecutionMode.LLM_IK


def build_motion_policy(
    mode: Any = None,
    *,
    expert: Any = None,
    propose_fn: Any = None,
    sim: Any = None,
    dt: float = 0.05,
    horizon: int = 10,
    residual_scale: float = 0.3,
    max_step_m: float = 0.02,
) -> Any:
    """Build the ``MotionPolicy`` for an execution mode.

    ``mode=None`` resolves via :func:`resolve_execution_mode` (explicit expert
    => expert mode; otherwise ``llm_ik``).  Every mode accepts the same
    arguments so callers never branch on the class.
    """
    from .expert_motion_policy import ExpertMotionPolicy
    from .hybrid_motion_policy import HybridMotionPolicy
    from .llm_motion_policy import LlmMotionPolicy

    resolved = resolve_execution_mode(mode, expert=expert)
    if resolved is ExecutionMode.LLM_IK:
        return LlmMotionPolicy(
            propose_fn=propose_fn,
            sim=sim,
            dt=dt,
            horizon=horizon,
            max_step_m=max_step_m,
        )
    if resolved is ExecutionMode.EXPERT:
        if expert is None:
            raise ValueError("expert execution mode requires an action expert")
        return ExpertMotionPolicy(expert=expert, dt=dt, horizon=horizon)
    if resolved is ExecutionMode.HYBRID:
        if expert is None:
            raise ValueError("hybrid execution mode requires an action expert")
        return HybridMotionPolicy(
            propose_fn=propose_fn,
            expert=expert,
            sim=sim,
            dt=dt,
            horizon=horizon,
            residual_scale=residual_scale,
            max_step_m=max_step_m,
        )
    raise AssertionError(resolved)


def interpolate_joint_chunk(
    q: np.ndarray, q_target: np.ndarray, horizon: int
) -> np.ndarray:
    """Straight-line joint interpolation from ``q`` to ``q_target``.

    The chunk starts one step in (``1/horizon``) and ends exactly on the
    target, matching :func:`llm_robot.models.action_expert._baseline_chunks`.
    """
    q = np.asarray(q, dtype=float).reshape(-1)
    q_target = np.asarray(q_target, dtype=float).reshape(-1)
    horizon = max(1, int(horizon))
    fractions = np.linspace(1.0 / horizon, 1.0, horizon)[:, None]
    return q[None, :] + fractions * (q_target - q)[None, :]


def clip_step(previous: np.ndarray, target: np.ndarray, max_step: float) -> np.ndarray:
    """Limit one joint's per-chunk step to ``max_step`` (anti-jitter guard)."""
    previous = np.asarray(previous, dtype=float).reshape(-1)
    target = np.asarray(target, dtype=float).reshape(-1)
    delta = target - previous
    limit = float(max_step)
    if limit <= 0.0:
        return target
    return previous + np.clip(delta, -limit, limit)


def yaw_of_quat_wxyz(quat: Sequence[float]) -> float:
    """Yaw (about base z) of a wxyz quaternion, for rpy-style proposals."""
    w, x, y, z = [float(v) for v in quat]
    siny_cosp = 2.0 * (w * z + x * y)
    cosy_cosp = 1.0 - 2.0 * (y * y + z * z)
    import math

    return math.atan2(siny_cosp, cosy_cosp)


__all__ = [
    "ExecutionMode",
    "MotionCommand",
    "MotionPolicy",
    "build_motion_policy",
    "clip_step",
    "default_execution_mode",
    "interpolate_joint_chunk",
    "resolve_execution_mode",
    "yaw_of_quat_wxyz",
]
