"""LLM + IK motion policy (mode A): LLM proposes, classical IK executes.

The language model is *not* in the 100 Hz control loop.  It proposes a
structured motion intent (a relative TCP pose or an absolute base-frame pose)
for the current skill phase; this module converts that intent into a Cartesian
target, solves IK with joint limits / reachability checks, and interpolates a
rate-limited joint chunk.  Everything after the proposal is deterministic.

A ``propose_fn`` provides the LLM's answer; it is called at most once per
``refresh_interval_s`` (default: once per phase) so API latency stays out of
the control loop and the arm never stalls waiting for a network round-trip.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass
from typing import Any, Callable, Optional

import numpy as np

from .base import (
    ExecutionMode,
    MotionCommand,
    clip_step,
    interpolate_joint_chunk,
)

# The LLM never commands a single jump larger than this along one axis; the
# rest is reached by repeated closed-loop passes (same anti-jitter guard the
# expert path applies to its residual).
DEFAULT_MAX_STEP_M = 0.02


@dataclass
class LlmProposalResult:
    """What a ``propose_fn`` returns: a command plus optional metadata."""

    command: MotionCommand
    reason: str = ""
    confidence: float = 1.0
    source: str = "llm"


ProposeFn = Callable[[dict[str, Any]], Any]


def _as_xyz(value: Any) -> Optional[np.ndarray]:
    if value is None:
        return None
    arr = np.asarray(value, dtype=float).reshape(-1)
    if arr.size < 3 or not np.all(np.isfinite(arr[:3])):
        return None
    return arr[:3].copy()


def _as_rpy(value: Any) -> Optional[np.ndarray]:
    if value is None:
        return None
    arr = np.asarray(value, dtype=float).reshape(-1)
    if arr.size < 3 or not np.all(np.isfinite(arr[:3])):
        return None
    return arr[:3].copy()


def _command_from_payload(payload: Any) -> Optional[MotionCommand]:
    """Accept a dict / ``LlmProposalResult`` / ``MotionCommand`` from the LLM."""
    if isinstance(payload, MotionCommand):
        return payload
    if isinstance(payload, LlmProposalResult):
        return payload.command
    if not isinstance(payload, dict):
        return None
    # Allow the payload to nest the command under "motion" (see the
    # architecture note's JSON schema) or be flat.
    nested = payload.get("motion") if isinstance(payload.get("motion"), dict) else None
    body = nested if nested is not None else payload
    # ``reference_frame`` may sit on the outer payload (the documented schema)
    # or inside the nested ``motion`` object; check both.
    frame = str(
        payload.get("reference_frame")
        or body.get("reference_frame")
        or payload.get("frame")
        or body.get("frame")
        or "base"
    ).strip().lower()
    translation = _as_xyz(
        body.get("translation_m")
        if body.get("translation_m") is not None
        else body.get("translation")
    )
    target = _as_xyz(body.get("target_xyz"))
    rotation = _as_rpy(
        body.get("rotation_rpy_rad")
        if body.get("rotation_rpy_rad") is not None
        else body.get("rotation_rpy")
    )
    gripper = payload.get("gripper")
    if isinstance(gripper, dict):
        gripper = gripper.get("command")
    termination = payload.get("termination")
    if isinstance(termination, dict):
        termination = termination.get("condition", "")
    return MotionCommand(
        frame=frame,
        translation_m=translation,
        target_xyz=target,
        rotation_rpy_rad=rotation,
        gripper=None if gripper is None else str(gripper),
        termination=str(termination or ""),
        skill=str(payload.get("skill", "") or ""),
        reason=str(payload.get("reason", "") or ""),
    )


class LlmMotionPolicy:
    """System-1 motion policy in ``llm_ik`` mode.

    Parameters
    ----------
    propose_fn:
        ``(context) -> dict | MotionCommand | None``.  Receives the current
        observation context (q, qd, tcp, tcp_quat, skill, phase target) and
        returns the LLM's proposal.  ``None`` or a malformed payload falls
        back to the deterministic baseline (interpolate to ``q_target``), so a
        missing model never stalls execution.
    sim:
        Optional robot backend used for ``solve_ik`` and ``workspace_min/max``.
    """

    mode = ExecutionMode.LLM_IK
    name = "llm_ik"

    def __init__(
        self,
        *,
        propose_fn: Optional[ProposeFn] = None,
        sim: Any = None,
        dt: float = 0.05,
        horizon: int = 10,
        max_step_m: float = DEFAULT_MAX_STEP_M,
        refresh_interval_s: float = 0.0,
        clip_joint_step: Optional[float] = None,
        fallback: bool = True,
    ) -> None:
        self.propose_fn = propose_fn
        self.sim = sim
        self.dt = float(dt)
        self.horizon = max(1, int(horizon))
        self.max_step_m = float(max_step_m)
        self.refresh_interval_s = float(refresh_interval_s)
        self.clip_joint_step = clip_joint_step
        self.fallback = bool(fallback)
        self.proposals: list[dict[str, Any]] = []
        self._last_proposal_time: Optional[float] = None
        self._last_proposal: Optional[MotionCommand] = None
        self._last_target: Optional[np.ndarray] = None
        self._last_q_target: Optional[np.ndarray] = None

    # ---- proposal plumbing -------------------------------------------
    def _context(
        self,
        q: np.ndarray,
        qd: np.ndarray,
        q_target: np.ndarray,
        *,
        skill: str,
        tcp: Optional[np.ndarray],
        skill_goal: Optional[dict[str, Any]],
        world_state: Optional[dict[str, Any]],
        now: float,
    ) -> dict[str, Any]:
        return {
            "q": np.asarray(q, dtype=float).reshape(-1),
            "qd": np.asarray(qd, dtype=float).reshape(-1),
            "q_target": np.asarray(q_target, dtype=float).reshape(-1),
            "tcp": None if tcp is None else np.asarray(tcp, dtype=float).reshape(-1)[:3],
            "skill": str(skill),
            "skill_goal": dict(skill_goal or {}),
            "world_state": dict(world_state or {}),
            "last_proposal": (
                None if self._last_proposal is None else self._last_proposal.as_dict()
            ),
            "time_s": float(now),
        }

    def _propose(
        self,
        q: np.ndarray,
        qd: np.ndarray,
        q_target: np.ndarray,
        *,
        skill: str,
        tcp: Optional[np.ndarray],
        skill_goal: Optional[dict[str, Any]],
        world_state: Optional[dict[str, Any]],
    ) -> Optional[MotionCommand]:
        if self.propose_fn is None:
            return None
        now = time.perf_counter()
        if (
            self.refresh_interval_s > 0.0
            and self._last_proposal_time is not None
            and (now - self._last_proposal_time) < self.refresh_interval_s
        ):
            return self._last_proposal
        context = self._context(
            q, qd, q_target, skill=skill, tcp=tcp, skill_goal=skill_goal,
            world_state=world_state, now=now,
        )
        try:
            payload = self.propose_fn(context)
        except Exception as exc:  # a failed proposal falls back deterministically
            self.proposals.append(
                {
                    "time_s": round(now, 3),
                    "skill": skill,
                    "error": f"{type(exc).__name__}: {exc}",
                    "applied": False,
                }
            )
            return None
        command = _command_from_payload(payload)
        self._last_proposal_time = now
        self._last_proposal = command
        self.proposals.append(
            {
                "time_s": round(now, 3),
                "skill": skill,
                "command": None if command is None else command.as_dict(),
                "applied": command is not None,
            }
        )
        return command

    # ---- command -> Cartesian target --------------------------------
    def _resolve_target(
        self,
        command: MotionCommand,
        q_target: np.ndarray,
        tcp: Optional[np.ndarray],
    ) -> Optional[np.ndarray]:
        """Convert a proposal into an absolute base-frame XYZ target."""
        # Absolute base-frame target.
        if command.target_xyz is not None:
            return np.asarray(command.target_xyz, dtype=float).reshape(3)
        delta = command.translation_m
        if delta is None:
            return None
        delta = np.asarray(delta, dtype=float).reshape(3)
        # Never allow a single proposal to jump further than max_step_m.
        norm = float(np.linalg.norm(delta))
        if self.max_step_m > 0.0 and norm > self.max_step_m:
            delta = delta * (self.max_step_m / norm)
        frame = str(command.frame or "").strip().lower()
        if frame in {"tcp", "relative_tcp", "tool", "ee", "end_effector"}:
            # Relative to the current TCP frame: T_target = T_tcp @ delta.
            anchor = tcp if tcp is not None else self._current_tcp()
            if anchor is None:
                return None
            rotation = self._tcp_rotation()
            if rotation is not None:
                delta_world = rotation @ delta
            else:
                delta_world = delta
            return np.asarray(anchor, dtype=float).reshape(3) + delta_world
        # Base-frame delta from the current TCP (or from the IK target when
        # the backend does not report TCP).
        anchor = tcp if tcp is not None else self._current_tcp()
        if anchor is not None:
            return np.asarray(anchor, dtype=float).reshape(3) + delta
        return None

    def _tcp_rotation(self) -> Optional[np.ndarray]:
        """3x3 rotation of the TCP in the base frame (from the sim, if known)."""
        getter = getattr(self.sim, "tcp_quat", None)
        if getter is None:
            return None
        try:
            quat = np.asarray(getter(), dtype=float).reshape(-1)[:4]
        except Exception:
            return None
        if quat.size != 4 or not np.all(np.isfinite(quat)):
            return None
        w, x, y, z = quat
        norm = float(np.linalg.norm(quat))
        if norm < 1e-9:
            return None
        w, x, y, z = w / norm, x / norm, y / norm, z / norm
        return np.array(
            [
                [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
            ],
            dtype=float,
        )

    def _current_tcp(self) -> Optional[np.ndarray]:
        getter = getattr(self.sim, "tcp_position", None)
        if getter is None:
            return None
        try:
            return np.asarray(getter(), dtype=float).reshape(-1)[:3]
        except Exception:
            return None

    # ---- IK ---------------------------------------------------------
    def _solve(self, target_xyz: np.ndarray, q_init: np.ndarray) -> Optional[np.ndarray]:
        if target_xyz is None:
            return None
        target = np.asarray(target_xyz, dtype=float).reshape(3)
        lo = getattr(self.sim, "workspace_min", None)
        hi = getattr(self.sim, "workspace_max", None)
        if lo is not None and hi is not None:
            lo = np.asarray(lo, dtype=float).reshape(-1)[:3]
            hi = np.asarray(hi, dtype=float).reshape(-1)[:3]
            if np.any(lo > hi):
                lo, hi = hi, lo
            target = np.clip(target, lo, hi)
        if self.sim is None or not hasattr(self.sim, "solve_ik"):
            return None
        try:
            q_sol = self.sim.solve_ik(target, q_init=q_init)
        except Exception:
            return None
        q_sol = np.asarray(q_sol, dtype=float).reshape(-1)
        if not np.all(np.isfinite(q_sol)):
            return None
        # Joint limits (System 0): IK from a simulator respects limits, but a
        # real backend may not; clamping here keeps the chunk legal.
        low = getattr(self.sim, "joint_low", None)
        high = getattr(self.sim, "joint_high", None)
        if low is not None and high is not None:
            low = np.asarray(low, dtype=float).reshape(-1)
            high = np.asarray(high, dtype=float).reshape(-1)
            if low.size >= q_sol.size and high.size >= q_sol.size:
                q_sol = np.clip(q_sol, low[: q_sol.size], high[: q_sol.size])
        return q_sol

    # ---- public entry point -----------------------------------------
    def propose(
        self,
        q: np.ndarray,
        qd: np.ndarray,
        q_target: np.ndarray,
        *,
        skill: str = "reach",
        tcp: Optional[np.ndarray] = None,
        skill_goal: Optional[dict[str, Any]] = None,
        world_state: Optional[dict[str, Any]] = None,
    ) -> Any:
        """Return the joint action chunk for the current phase.

        The baseline is always the deterministic joint interpolation toward
        ``q_target``; an LLM proposal (when available) replaces the Cartesian
        target that passes through IK, and the chunk still starts from the
        current ``q`` so motion stays continuous.
        """
        from ..models.action_types import ActionChunk

        q = np.asarray(q, dtype=float).reshape(-1)
        qd = np.asarray(qd, dtype=float).reshape(-1)
        q_target = np.asarray(q_target, dtype=float).reshape(-1)
        if tcp is None:
            # Fall back to the backend's forward-kinematics TCP so the LLM
            # context and the TCP-frame conversion always have an anchor.
            tcp = self._current_tcp()
        command = self._propose(
            q, qd, q_target, skill=skill, tcp=tcp, skill_goal=skill_goal,
            world_state=world_state,
        )
        joint_target = q_target
        applied = False
        if command is not None:
            resolved = self._resolve_target(command, q_target, tcp)
            if resolved is not None:
                solved = self._solve(resolved, q)
                if solved is not None and solved.size == q.size:
                    joint_target = solved
                    applied = True
                    self._last_target = np.asarray(resolved, dtype=float)
        if self.clip_joint_step is not None and applied:
            joint_target = clip_step(
                None if self._last_q_target is None else self._last_q_target,
                joint_target,
                float(self.clip_joint_step),
            )
        chunk = interpolate_joint_chunk(q, joint_target, self.horizon)
        if applied:
            self._last_q_target = np.asarray(joint_target, dtype=float).copy()
        metadata = {
            "policy": self.name,
            "mode": self.mode.value,
            "proposal_applied": bool(applied),
            "command": None if command is None else command.as_dict(),
        }
        return ActionChunk(
            positions=chunk,
            dt=self.dt,
            skill=skill,
            metadata=metadata,
        )

    # ---- inspection -------------------------------------------------
    def last_proposal(self) -> Optional[dict[str, Any]]:
        if self._last_proposal is None:
            return None
        return self._last_proposal.as_dict()

    def describe(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "mode": self.mode.value,
            "horizon": self.horizon,
            "dt": self.dt,
            "max_step_m": self.max_step_m,
            "has_proposer": self.propose_fn is not None,
            "proposals": len(self.proposals),
        }


__all__ = [
    "DEFAULT_MAX_STEP_M",
    "LlmMotionPolicy",
    "LlmProposalResult",
    "ProposeFn",
]
