"""Hand policy contract for dexterous manipulators.

The arm trajectory expert produces joint trajectories for a single arm.  A
dexterous hand needs a different observation and action space (finger joints,
tactile features, contact state, grasp adjustment), which the review explicitly
called out.  This module defines that contract and a lightweight deterministic
pinch controller so the rest of the system can talk to a hand policy before a
learned model exists.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Optional, Sequence

import numpy as np


@dataclass(frozen=True)
class HandObservation:
    """What a hand policy consumes: finger joints, tactile and contact state."""

    finger_pos: np.ndarray
    finger_vel: np.ndarray
    contact: np.ndarray  # per-fingertip contact flag/probability in [0, 1]
    tactile: Optional[np.ndarray] = None  # pressure distribution (N_tactile,)
    object_pose: Optional[np.ndarray] = None  # 7-vector [x,y,z,qx,qy,qz,qw]
    grasp_state: str = "open"  # "open" | "closing" | "holding" | "slipping"

    def __post_init__(self) -> None:
        pos = np.asarray(self.finger_pos, dtype=float).reshape(-1)
        vel = np.asarray(self.finger_vel, dtype=float).reshape(-1)
        contact = np.asarray(self.contact, dtype=float).reshape(-1)
        if pos.size < 1:
            raise ValueError("finger_pos must not be empty")
        if vel.size != pos.size:
            raise ValueError("finger_vel must have the same size as finger_pos")
        if contact.size != pos.size:
            raise ValueError("contact must have the same size as finger_pos")
        if not (np.all(np.isfinite(pos)) and np.all(np.isfinite(vel)) and np.all(np.isfinite(contact))):
            raise ValueError("hand observation arrays must be finite")
        object.__setattr__(self, "finger_pos", pos)
        object.__setattr__(self, "finger_vel", vel)
        object.__setattr__(self, "contact", np.clip(contact, 0.0, 1.0))
        if self.tactile is not None:
            tactile = np.asarray(self.tactile, dtype=float).reshape(-1)
            if not np.all(np.isfinite(tactile)):
                raise ValueError("tactile must be finite")
            object.__setattr__(self, "tactile", tactile)
        if self.object_pose is not None:
            pose = np.asarray(self.object_pose, dtype=float).reshape(-1)
            if pose.size != 7 or not np.all(np.isfinite(pose)):
                raise ValueError("object_pose must be a finite 7-vector [x,y,z,qx,qy,qz,qw]")
            object.__setattr__(self, "object_pose", pose)

    @property
    def dof(self) -> int:
        return int(self.finger_pos.size)


@dataclass
class HandAction:
    """One hand action chunk: per-finger position targets over a horizon."""

    positions: np.ndarray
    grasp_force: Optional[np.ndarray] = None
    contact_mode: str = "position"
    phase: str = "open"

    def __post_init__(self) -> None:
        arr = np.asarray(self.positions, dtype=float)
        if arr.ndim != 2:
            raise ValueError(f"hand positions must be (K, D), got shape {arr.shape}")
        if not np.all(np.isfinite(arr)):
            raise ValueError("hand positions must be finite")
        object.__setattr__(self, "positions", arr)
        if self.grasp_force is not None:
            force = np.asarray(self.grasp_force, dtype=float).reshape(-1)
            if force.size != arr.shape[1] or not np.all(np.isfinite(force)):
                raise ValueError("grasp_force must be a finite D-vector")
            object.__setattr__(self, "grasp_force", force)

    @property
    def horizon(self) -> int:
        return int(self.positions.shape[0])

    @property
    def dof(self) -> int:
        return int(self.positions.shape[1])


class PinchGraspPolicy:
    """Deterministic hand policy: close until tactile contact, then hold.

    ``observe`` returns a target finger position for one control step:

    * no contact yet -> move toward the closed target at ``closing_rate``;
    * contact detected -> hold position and stop closing (``grasp_force`` gets
      a small proportional squeeze);
    * contact lost while "holding" -> report ``slipping`` so a caller can
      re-close.
    """

    def __init__(
        self,
        open_pos: Sequence[float],
        closed_pos: Sequence[float],
        *,
        closing_rate: float = 0.6,
        contact_threshold: float = 0.2,
        force_gain: float = 0.5,
    ) -> None:
        self.open_pos = np.asarray(open_pos, dtype=float).reshape(-1)
        self.closed_pos = np.asarray(closed_pos, dtype=float).reshape(-1)
        if self.open_pos.size != self.closed_pos.size or self.open_pos.size < 1:
            raise ValueError("open_pos and closed_pos must be non-empty and equal-sized")
        self.closing_rate = float(closing_rate)
        self.contact_threshold = float(contact_threshold)
        self.force_gain = float(force_gain)
        self._holding = False

    def reset(self) -> None:
        self._holding = False

    def observe(self, obs: HandObservation) -> HandAction:
        if obs.dof != self.open_pos.size:
            raise ValueError(f"observation has {obs.dof} DoFs, policy expects {self.open_pos.size}")
        contacted = bool(np.any(obs.contact >= self.contact_threshold))
        current = obs.finger_pos
        if contacted:
            self._holding = True
            force = self.force_gain * np.maximum(obs.contact, 0.0)
            return HandAction(
                positions=np.repeat(current[None, :], 1, axis=0),
                grasp_force=force,
                contact_mode="tactile",
                phase="holding",
            )
        if self._holding:
            # Contact was lost -> re-close a little to recover.
            target = current + np.clip(self.closed_pos - current, -self.closing_rate, self.closing_rate)
            return HandAction(
                positions=np.repeat(target[None, :], 1, axis=0),
                phase="slipping",
            )
        target = current + np.clip(self.closed_pos - current, -self.closing_rate, self.closing_rate)
        return HandAction(
            positions=np.repeat(target[None, :], 1, axis=0),
            phase="closing",
        )


def hand_contact_summary(obs: HandObservation) -> dict[str, Any]:
    """Small JSON-able summary of contact/tactile state for prompts or logs."""
    return {
        "dof": obs.dof,
        "max_contact": float(np.max(obs.contact)) if obs.contact.size else 0.0,
        "contacted_fingers": [int(i) for i, c in enumerate(obs.contact) if c >= 0.2],
        "tactile_peak": None if obs.tactile is None else float(np.max(np.abs(obs.tactile))),
        "grasp_state": obs.grasp_state,
    }
