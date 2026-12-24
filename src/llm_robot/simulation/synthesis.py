"""Synthetic trajectory generation for System-1 action-expert training.

These generators live in the simulation layer: they encode simulated robot
dynamics (PD rollout) and are the only piece of the legacy action-expert module
that knew about a specific simulator.  ``FlowActionExpert`` itself now depends
only on arrays and PyTorch.
"""

from __future__ import annotations

import numpy as np

from ..core.constants import POSITION_SCALE, VELOCITY_SCALE
from .planar_arm import SimArm


def _rollout_chunk(
    arm: SimArm,
    q: np.ndarray,
    qd: np.ndarray,
    q_target: np.ndarray,
    horizon: int,
    chunk_dt: float,
) -> np.ndarray:
    arm.reset(q=q, gripper=0.0)
    arm.qd = np.asarray(qd, dtype=float).copy()
    ticks_per_chunk = int(round(chunk_dt / arm.control_dt))
    if ticks_per_chunk < 1:
        raise ValueError("chunk_dt must be a multiple of control_dt")
    samples = []
    for _ in range(horizon):
        for _ in range(ticks_per_chunk):
            arm.step(q_target)
        samples.append(arm.q.copy())
    return np.asarray(samples, dtype=float)


def generate_reach_dataset(
    arm: SimArm,
    num_pairs: int = 800,
    seed: int = 0,
    chunk_horizon: int = 10,
    chunk_dt: float = 0.05,
    min_target_distance: float = 0.35,
) -> dict[str, np.ndarray]:
    """Generate (current state, IK target) -> joint trajectory chunk pairs."""
    rng = np.random.default_rng(seed)
    conds, chunks = [], []
    attempts = 0
    max_attempts = num_pairs * 20
    while len(chunks) < num_pairs and attempts < max_attempts:
        attempts += 1
        q = rng.uniform(-1.2, 1.2, size=3)
        qd = rng.uniform(-0.5, 0.5, size=3)
        q_target = rng.uniform(-1.5, 1.5, size=3)
        if float(np.linalg.norm(q_target - q)) < min_target_distance:
            continue
        chunk = _rollout_chunk(arm, q, qd, q_target, chunk_horizon, chunk_dt)
        if not np.all(np.abs(chunk) <= 2.6):
            continue
        conds.append(
            np.concatenate([q / POSITION_SCALE, qd / VELOCITY_SCALE, q_target / POSITION_SCALE])
        )
        chunks.append(chunk)
    if len(chunks) < num_pairs:
        raise RuntimeError(f"only generated {len(chunks)}/{num_pairs} usable training pairs")
    return {
        "conditions": np.asarray(conds, dtype=np.float32),
        "chunks": np.asarray(chunks, dtype=np.float32),
    }


def _rollout_joint_chunk(
    q: np.ndarray,
    qd: np.ndarray,
    q_target: np.ndarray,
    *,
    horizon: int,
    chunk_dt: float,
    control_dt: float,
    kp: float,
    kd: float,
    max_joint_speed: float,
    joint_low: np.ndarray,
    joint_high: np.ndarray,
) -> np.ndarray:
    """Simulate a PD joint-position controller and return the chunk of joint positions."""
    ticks_per_chunk = int(round(chunk_dt / control_dt))
    if ticks_per_chunk < 1:
        raise ValueError("chunk_dt must be a multiple of control_dt")
    q_state = np.asarray(q, dtype=float).reshape(-1).copy()
    v_state = np.asarray(qd, dtype=float).reshape(-1).copy()
    target = np.asarray(q_target, dtype=float).reshape(-1)
    samples = []
    for _ in range(horizon):
        for _ in range(ticks_per_chunk):
            qdd = kp * (target - q_state) - kd * v_state
            v_state = np.clip(v_state + qdd * control_dt, -max_joint_speed, max_joint_speed)
            q_state = np.clip(q_state + v_state * control_dt, joint_low, joint_high)
        samples.append(q_state.copy())
    return np.asarray(samples, dtype=float)


def generate_joint_dataset(
    joint_dim: int,
    joint_low: np.ndarray,
    joint_high: np.ndarray,
    num_pairs: int = 800,
    seed: int = 0,
    chunk_horizon: int = 10,
    chunk_dt: float = 0.05,
    control_dt: float = 0.01,
    kp: float = 225.0,
    kd: float = 30.0,
    max_joint_speed: float = 4.0,
    min_target_distance: float = 0.35,
    near_fraction: float = 0.25,
    near_radius: float = 0.15,
) -> dict[str, np.ndarray]:
    """Generate joint-state -> joint trajectory chunks for an arbitrary DoF robot."""
    low = np.asarray(joint_low, dtype=float).reshape(-1)
    high = np.asarray(joint_high, dtype=float).reshape(-1)
    if low.size != joint_dim or high.size != joint_dim:
        raise ValueError(f"joint limits must have dim {joint_dim}")
    rng = np.random.default_rng(seed)
    conds, chunks = [], []
    attempts = 0
    max_attempts = num_pairs * 20
    while len(chunks) < num_pairs and attempts < max_attempts:
        attempts += 1
        q = rng.uniform(low * 0.45, high * 0.45)
        qd = rng.uniform(-0.5, 0.5, size=joint_dim)
        if rng.random() < near_fraction:
            q_target = np.clip(q + rng.uniform(-near_radius, near_radius, size=joint_dim), low * 0.65, high * 0.65)
        else:
            q_target = rng.uniform(low * 0.65, high * 0.65)
            if float(np.linalg.norm(q_target - q)) < min_target_distance:
                continue
        chunk = _rollout_joint_chunk(
            q,
            qd,
            q_target,
            horizon=chunk_horizon,
            chunk_dt=chunk_dt,
            control_dt=control_dt,
            kp=kp,
            kd=kd,
            max_joint_speed=max_joint_speed,
            joint_low=low,
            joint_high=high,
        )
        conds.append(
            np.concatenate([q / POSITION_SCALE, qd / VELOCITY_SCALE, q_target / POSITION_SCALE])
        )
        chunks.append(chunk)
    if len(chunks) < num_pairs:
        raise RuntimeError(f"only generated {len(chunks)}/{num_pairs} usable training pairs")
    return {
        "conditions": np.asarray(conds, dtype=np.float32),
        "chunks": np.asarray(chunks, dtype=np.float32),
    }
