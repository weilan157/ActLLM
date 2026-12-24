"""Canonical observation/action mapping between ActLLM robot code and the dataset schema.

The mapping is the one used by both ``FlowActionExpert`` training and the
DexSuite demo runner:

* ``observation.state``: ``[q(D), qd(D), gripper.closedness]`` (rad, rad/s, [0,1])
* ``observation.q_target``: ``[q_target(D)]`` (rad)
* ``action``: ``[joint_target(D), gripper.closedness]`` (absolute targets)

Gripper *closedness* is the normalized ``[0, 1]`` opening value already used by
both ``SimArm.gripper`` and ``DexSuiteSim.gripper``.  DexSuite's native action
vector encodes the gripper as ``[-1, 1]`` (``2 * closedness - 1``); use
:func:`gripper_action_to_closedness` / :func:`closedness_to_gripper_action` at
the env boundary.
"""

from __future__ import annotations

from typing import Any, Mapping, Sequence

import numpy as np

from .schema import action_dim, is_scalar_feature, state_dim

POSITION_SCALE = 2.6
VELOCITY_SCALE = 4.0


class AdapterError(ValueError):
    """Raised for malformed canonical observations or actions."""


def _as_vector(value: Any, length: int, name: str) -> np.ndarray:
    arr = np.asarray(value, dtype=np.float64).reshape(-1)
    if arr.size != length:
        raise AdapterError(f"{name} must have {length} values, got shape {np.asarray(value).shape}")
    if not np.all(np.isfinite(arr)):
        raise AdapterError(f"{name} contains non-finite values")
    return arr


def _as_closedness(value: Any, name: str = "gripper_closedness") -> float:
    arr = np.asarray(value, dtype=np.float64).reshape(-1)
    if arr.size != 1:
        raise AdapterError(f"{name} must be a scalar, got shape {np.asarray(value).shape}")
    out = float(arr[0])
    if not np.isfinite(out):
        raise AdapterError(f"{name} must be finite")
    return out


def make_observation_state(
    q: Any,
    qd: Any,
    gripper_closedness: Any,
    *,
    dtype: Any = np.float32,
) -> np.ndarray:
    """Build ``observation.state = [q(D), qd(D), gripper.closedness]``."""
    q_arr = np.asarray(q, dtype=np.float64).reshape(-1)
    if q_arr.size < 1:
        raise AdapterError("q must not be empty")
    d = int(q_arr.size)
    qd_arr = _as_vector(qd, d, "qd")
    g = _as_closedness(gripper_closedness)
    state = np.concatenate([q_arr, qd_arr, np.asarray([g], dtype=np.float64)])
    return state.astype(dtype)


def make_q_target(q_target: Any, *, dtype: Any = np.float32) -> np.ndarray:
    """Build ``observation.q_target`` (joint target, rad)."""
    arr = np.asarray(q_target, dtype=np.float64).reshape(-1)
    if arr.size < 1:
        raise AdapterError("q_target must not be empty")
    if not np.all(np.isfinite(arr)):
        raise AdapterError("q_target contains non-finite values")
    return arr.astype(dtype)


def make_action(
    joint_target: Any,
    gripper_closedness: Any,
    *,
    dtype: Any = np.float32,
) -> np.ndarray:
    """Build ``action = [joint_target(D), gripper.closedness]`` (absolute targets)."""
    q = np.asarray(joint_target, dtype=np.float64).reshape(-1)
    if q.size < 1:
        raise AdapterError("joint_target must not be empty")
    if not np.all(np.isfinite(q)):
        raise AdapterError("joint_target contains non-finite values")
    g = _as_closedness(gripper_closedness)
    return np.concatenate([q, np.asarray([g], dtype=np.float64)]).astype(dtype)


def split_observation_state(state: Any, arm_dof: int) -> tuple[np.ndarray, np.ndarray, float]:
    """Split ``observation.state`` into ``(q, qd, gripper_closedness)``."""
    arr = np.asarray(state, dtype=np.float64).reshape(-1)
    d = int(arm_dof)
    if arr.size != state_dim(d):
        raise AdapterError(f"observation.state must have {state_dim(d)} values, got {arr.size}")
    return arr[:d].copy(), arr[d : 2 * d].copy(), float(arr[2 * d])


def split_action(action: Any, arm_dof: int) -> tuple[np.ndarray, float]:
    """Split ``action`` into ``(joint_target, gripper_closedness)``."""
    arr = np.asarray(action, dtype=np.float64).reshape(-1)
    d = int(arm_dof)
    if arr.size != action_dim(d):
        raise AdapterError(f"action must have {action_dim(d)} values, got {arr.size}")
    return arr[:d].copy(), float(arr[d])


def make_conditions(
    q: Any,
    qd: Any,
    q_target: Any,
    *,
    position_scale: float = POSITION_SCALE,
    velocity_scale: float = VELOCITY_SCALE,
    dtype: Any = np.float32,
) -> np.ndarray:
    """Build the legacy ``FlowActionExpert`` condition vector.

    ``concat(q / position_scale, qd / velocity_scale, q_target / position_scale)``
    -- identical to ``FlowActionExpert._condition``.
    """
    q_arr = np.asarray(q, dtype=np.float64).reshape(-1)
    d = int(q_arr.size)
    if d < 1:
        raise AdapterError("q must not be empty")
    qd_arr = _as_vector(qd, d, "qd")
    target_arr = _as_vector(q_target, d, "q_target")
    cond = np.concatenate(
        [
            q_arr / float(position_scale),
            qd_arr / float(velocity_scale),
            target_arr / float(position_scale),
        ]
    )
    return cond.astype(dtype)


def conditions_from_frame(
    state: Any,
    q_target: Any,
    arm_dof: int,
    *,
    position_scale: float = POSITION_SCALE,
    velocity_scale: float = VELOCITY_SCALE,
    dtype: Any = np.float32,
) -> np.ndarray:
    """Recover the legacy condition vector from one dataset frame."""
    q, qd, _gripper = split_observation_state(state, arm_dof)
    return make_conditions(
        q,
        qd,
        q_target,
        position_scale=position_scale,
        velocity_scale=velocity_scale,
        dtype=dtype,
    )


def gripper_action_to_closedness(gripper_action: Any) -> np.ndarray:
    """Convert DexSuite's native gripper action in [-1, 1] to closedness in [0, 1]."""
    arr = np.asarray(gripper_action, dtype=np.float64)
    return (arr + 1.0) / 2.0


def closedness_to_gripper_action(closedness: Any) -> np.ndarray:
    """Convert closedness in [0, 1] to DexSuite's native gripper action in [-1, 1]."""
    arr = np.asarray(closedness, dtype=np.float64)
    return 2.0 * arr - 1.0


def frame_from_parts(
    *,
    q: Any,
    qd: Any,
    q_target: Any,
    joint_target: Any,
    gripper_closedness: Any,
    gripper_target: Any | None = None,
) -> dict[str, np.ndarray]:
    """Assemble one canonical, row-wise frame dictionary from robot state/command.

    ``gripper_target`` defaults to the current ``gripper_closedness`` (hold).
    Extra observation features are not included here; merge them into the
    returned dict if the schema declares them.
    """
    grip = _as_closedness(gripper_closedness)
    target_grip = grip if gripper_target is None else _as_closedness(gripper_target, "gripper_target")
    return {
        "observation.state": make_observation_state(q, qd, grip),
        "observation.q_target": make_q_target(q_target),
        "action": make_action(joint_target, target_grip),
    }


__all__ = [
    "POSITION_SCALE",
    "VELOCITY_SCALE",
    "AdapterError",
    "make_observation_state",
    "make_q_target",
    "make_action",
    "split_observation_state",
    "split_action",
    "make_conditions",
    "conditions_from_frame",
    "gripper_action_to_closedness",
    "closedness_to_gripper_action",
    "frame_from_parts",
]
