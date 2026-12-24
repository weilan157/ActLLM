"""Export ActionChunk training pairs to LeRobot v3 episodes and recover them.

``export_pairs`` accepts either the in-memory dictionaries returned by
``llm_robot.actions.flow_expert.generate_reach_dataset`` /
``generate_joint_dataset`` (``conditions``/``chunks``) or asks those lazy
generators to run for it.

Layout of each exported episode (``K = chunks.shape[1]`` frames)::

    observation.state[0]   = [q0, qd0, 0.0]            # q0, qd0 from conditions
    observation.state[k]   = [chunk[k-1], qd_k, 0.0]   # k >= 1; qd_k = backward diff
    observation.q_target[k] = q_target                  # constant over the episode
    action[k, :D]          = chunk[k]                   # EXACT float32 copy
    action[k, D]           = 0.0                        # gripper closedness (open)
    timestamp[k]           = k / fps

Thus the legacy training pair ``(conditions[i], chunks[i])`` is recoverable:

* ``chunks[i] == episode.data["action"][:, :D]`` (bit-exact float32);
* ``conditions[i]`` is rebuilt from frame 0
  ``state[:D] / 2.6``, ``state[D:2D] / 4.0`` and
  ``observation.q_target[0] / 2.6``;
* the K-step absolute action window is
  ``LeRobotDataset(..., delta_timestamps={"action": [k / fps for k in range(K)]})[0]["action"]``
  or ``ds.get_action_window(start, K)``.

The synthetic generator does not return per-step ``qd`` values; they are
derived by causal finite differences (documented above).  ``q_target`` is
constant per synthetic episode and the gripper stays open (closedness 0.0),
matching what ``generate_*`` simulate.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

from .adapter import (
    POSITION_SCALE,
    VELOCITY_SCALE,
    make_conditions,
    split_observation_state,
)
from .reader import LeRobotDataset
from .schema import DatasetSchema, build_schema, schema_arm_dof
from .writer import LeRobotDatasetWriter

DEFAULT_CHUNK_HORIZON = 10
DEFAULT_CHUNK_DT = 0.05
DEFAULT_CONTROL_DT = 0.01


def _resolve_fps_and_dt(
    fps: int | None,
    chunk_dt: float | None,
) -> tuple[int, float]:
    """Resolve a consistent integer fps and chunk_dt (seconds)."""
    if chunk_dt is None:
        resolved_fps = 20 if fps is None else int(fps)
        if resolved_fps < 1:
            raise ValueError(f"fps must be >= 1, got {fps}")
        resolved_dt = 1.0 / float(resolved_fps)
    else:
        resolved_dt = float(chunk_dt)
        if not np.isfinite(resolved_dt) or resolved_dt <= 0:
            raise ValueError(f"chunk_dt must be a positive finite number, got {chunk_dt}")
        if fps is None:
            resolved_fps = int(round(1.0 / resolved_dt))
            if resolved_fps < 1 or abs(resolved_fps * resolved_dt - 1.0) > 1e-6:
                raise ValueError(
                    f"chunk_dt={chunk_dt} does not correspond to an integer fps; pass fps explicitly"
                )
        else:
            resolved_fps = int(fps)
            if resolved_fps < 1 or abs(resolved_fps * resolved_dt - 1.0) > 1e-6:
                raise ValueError(
                    f"fps={fps} and chunk_dt={chunk_dt} are inconsistent "
                    f"(expected fps * chunk_dt == 1)"
                )
    return resolved_fps, resolved_dt


def _check_generator_ticks(chunk_dt: float, control_dt: float) -> None:
    ticks = float(chunk_dt) / float(control_dt)
    if ticks < 1.0 or abs(ticks - round(ticks)) > 1e-6:
        raise ValueError(
            f"chunk_dt ({chunk_dt}) must be a positive integer multiple of "
            f"control_dt ({control_dt}) for the synthetic generators"
        )


def _import_sim_arm():
    """Lazily import SimArm across the old and new (refactored) module paths."""
    candidates = (
        ("llm_robot.simulation.planar_arm", "SimArm"),
        ("llm_robot.simulation", "SimArm"),
        ("llm_robot.sim.planar", "SimArm"),
        ("llm_robot.robot.sim_arm", "SimArm"),
        ("llm_robot.actions.flow_expert", "SimArm"),
    )
    last_error: Exception | None = None
    for module_name, attr in candidates:
        try:
            module = __import__(module_name, fromlist=[attr])
            return getattr(module, attr)
        except Exception as exc:  # noqa: BLE001 - try the next compatible location
            last_error = exc
    raise ImportError(
        "could not import SimArm from llm_robot.simulation.planar_arm / "
        "llm_robot.robot.sim_arm / llm_robot.actions.flow_expert"
    ) from last_error


def _import_generators():
    """Lazily import the pair generators from the new or legacy module path."""
    last_error: Exception | None = None
    for module_name in (
        "llm_robot.simulation.synthesis",
        "llm_robot.models.action_expert",
        "llm_robot.actions.flow_expert",
    ):
        try:
            module = __import__(module_name, fromlist=["generate_reach_dataset", "generate_joint_dataset"])
        except Exception as exc:  # noqa: BLE001 - try the next compatible location
            last_error = exc
            continue
        if hasattr(module, "generate_reach_dataset") and hasattr(module, "generate_joint_dataset"):
            return module.generate_reach_dataset, module.generate_joint_dataset
    raise ImportError(
        "could not import generate_reach_dataset/generate_joint_dataset from "
        "llm_robot.simulation.synthesis / llm_robot.actions.flow_expert"
    ) from last_error


def _generate_pairs(
    *,
    generator: str,
    num_pairs: int,
    seed: int,
    chunk_horizon: int,
    chunk_dt: float,
    control_dt: float | None,
    joint_dim: int | None,
    joint_low: Sequence[float] | None,
    joint_high: Sequence[float] | None,
    generator_kwargs: Mapping[str, Any] | None,
) -> tuple[dict[str, np.ndarray], int]:
    """Run one of the legacy pair generators and return ``(dataset, arm_dof)``."""
    extra = dict(generator_kwargs or {})
    if generator in ("reach", "generate_reach_dataset"):
        generate_reach_dataset, _ = _import_generators()
        arm_cls = _import_sim_arm()
        arm = arm_cls(control_dt=DEFAULT_CONTROL_DT if control_dt is None else float(control_dt))
        _check_generator_ticks(chunk_dt, float(arm.control_dt))
        dataset = generate_reach_dataset(
            arm,
            num_pairs=int(num_pairs),
            seed=int(seed),
            chunk_horizon=int(chunk_horizon),
            chunk_dt=float(chunk_dt),
            **extra,
        )
        return dataset, 3

    if generator in ("joint", "generate_joint_dataset"):
        if joint_dim is None:
            if joint_low is not None:
                joint_dim = len(joint_low)
            elif joint_high is not None:
                joint_dim = len(joint_high)
            else:
                raise ValueError("generator='joint' requires joint_dim (or joint_low/joint_high)")
        arm_dof = int(joint_dim)
        if arm_dof < 1:
            raise ValueError(f"joint_dim must be >= 1, got {joint_dim}")
        low = (
            np.full(arm_dof, -2.8, dtype=float)
            if joint_low is None
            else np.asarray(joint_low, dtype=float).reshape(-1)
        )
        high = (
            np.full(arm_dof, 2.8, dtype=float)
            if joint_high is None
            else np.asarray(joint_high, dtype=float).reshape(-1)
        )
        if low.size != arm_dof or high.size != arm_dof:
            raise ValueError(
                f"joint_low/joint_high must have {arm_dof} values, got {low.size}/{high.size}"
            )
        resolved_control_dt = DEFAULT_CONTROL_DT if control_dt is None else float(control_dt)
        _check_generator_ticks(chunk_dt, resolved_control_dt)
        _, generate_joint_dataset = _import_generators()
        dataset = generate_joint_dataset(
            arm_dof,
            low,
            high,
            num_pairs=int(num_pairs),
            seed=int(seed),
            chunk_horizon=int(chunk_horizon),
            chunk_dt=float(chunk_dt),
            control_dt=resolved_control_dt,
            **extra,
        )
        return dataset, arm_dof

    raise ValueError(
        f"unknown generator {generator!r}; choose 'reach', 'joint', "
        "'generate_reach_dataset' or 'generate_joint_dataset'"
    )


def _pairs_to_columns(
    conditions: np.ndarray,
    chunks: np.ndarray,
    *,
    arm_dof: int,
    chunk_dt: float,
) -> dict[str, np.ndarray]:
    """Convert one ``(conditions_i, chunks_i)`` pair into canonical frame columns."""
    q0 = conditions[:arm_dof].astype(np.float64) * POSITION_SCALE
    qd0 = conditions[arm_dof : 2 * arm_dof].astype(np.float64) * VELOCITY_SCALE
    q_target = conditions[2 * arm_dof : 3 * arm_dof].astype(np.float64) * POSITION_SCALE
    horizon = int(chunks.shape[0])

    q_states = np.empty((horizon, arm_dof), dtype=np.float64)
    q_states[0] = q0
    if horizon > 1:
        q_states[1:] = chunks[: horizon - 1].astype(np.float64)
    qd_states = np.empty((horizon, arm_dof), dtype=np.float64)
    qd_states[0] = qd0
    if horizon > 1:
        qd_states[1:] = (chunks[: horizon - 1].astype(np.float64) - q_states[: horizon - 1]) / float(
            chunk_dt
        )

    state = np.concatenate(
        [q_states, qd_states, np.zeros((horizon, 1), dtype=np.float64)], axis=1
    ).astype(np.float32)
    target = np.repeat(q_target[None, :], horizon, axis=0).astype(np.float32)
    action = np.concatenate(
        [chunks.astype(np.float32, copy=False), np.zeros((horizon, 1), dtype=np.float32)], axis=1
    )
    return {
        "observation.state": state,
        "observation.q_target": target,
        "action": action,
    }


def export_pairs(
    out: str | Path,
    *,
    conditions: np.ndarray | None = None,
    chunks: np.ndarray | None = None,
    generator: str | None = None,
    num_pairs: int = 64,
    seed: int = 0,
    chunk_horizon: int | None = None,
    chunk_dt: float | None = None,
    fps: int | None = None,
    control_dt: float | None = None,
    joint_dim: int | None = None,
    joint_low: Sequence[float] | None = None,
    joint_high: Sequence[float] | None = None,
    generator_kwargs: Mapping[str, Any] | None = None,
    robot_type: str | None = None,
    task: str | None = None,
    chunks_size: int = 1000,
    data_files_size_in_mb: int = 100,
    overwrite: bool = False,
) -> Path:
    """Export synthetic ``(conditions, chunks)`` pairs as v3 episodes.

    Parameters
    ----------
    out:
        New dataset root directory.
    conditions, chunks:
        Arrays returned by ``generate_reach_dataset`` / ``generate_joint_dataset``:
        ``conditions`` is ``(N, 3D)`` and ``chunks`` is ``(N, K, D)`` float32.
        When given, ``generator`` must be omitted.
    generator:
        ``"reach"``/``"generate_reach_dataset"`` or
        ``"joint"``/``"generate_joint_dataset"``.  The corresponding generator
        is imported lazily from ``llm_robot.actions.flow_expert`` and called
        with ``num_pairs``/``seed``/``chunk_horizon``/``chunk_dt``.
    chunk_horizon, chunk_dt, fps:
        ``K``, the chunk step in seconds (default 0.05 for generators), and
        the dataset fps (derived as ``round(1 / chunk_dt)``).  For an
        array-only export ``K`` is taken from ``chunks.shape[1]`` and
        ``chunk_dt`` defaults to ``1 / fps``.
    control_dt:
        Internal simulated control step, only for the synthetic generators
        (default 0.01 s; ``chunk_dt`` must be an integer multiple of it).
    joint_dim / joint_low / joint_high:
        Forwarded to ``generate_joint_dataset``.  Bounds default to ±2.8 rad.
    generator_kwargs:
        Extra keyword arguments forwarded verbatim to the generator.
    robot_type, task:
        Written to ``info.json`` / this episode's task.  Task defaults to a
        synthetic description.
    chunks_size, data_files_size_in_mb, overwrite:
        Writer storage options.

    Returns
    -------
    pathlib.Path
        The dataset root that was written.
    """
    if conditions is not None and generator is not None:
        raise ValueError("pass either conditions/chunks or generator=, not both")
    if (conditions is None) != (chunks is None):
        raise ValueError("pass both 'conditions' and 'chunks' (or neither when using generator=)")
    if conditions is None and generator is None:
        raise ValueError("export_pairs requires conditions/chunks or generator=")

    resolved_fps, resolved_dt = _resolve_fps_and_dt(fps, chunk_dt)
    if generator is not None:
        horizon = DEFAULT_CHUNK_HORIZON if chunk_horizon is None else int(chunk_horizon)
        if horizon < 1:
            raise ValueError(f"chunk_horizon must be >= 1, got {horizon}")
        dataset, arm_dof = _generate_pairs(
            generator=generator,
            num_pairs=int(num_pairs),
            seed=int(seed),
            chunk_horizon=horizon,
            chunk_dt=resolved_dt,
            control_dt=control_dt,
            joint_dim=joint_dim,
            joint_low=joint_low,
            joint_high=joint_high,
            generator_kwargs=generator_kwargs,
        )
        conditions = np.asarray(dataset["conditions"], dtype=np.float32)
        chunks = np.asarray(dataset["chunks"], dtype=np.float32)
        if task is None:
            if generator in ("reach", "generate_reach_dataset"):
                task = "synthetic: reach a sampled joint target"
            else:
                task = "synthetic: track a sampled joint target"
        if robot_type is None:
            robot_type = "actllm_planar3" if arm_dof == 3 else f"actllm_arm_{arm_dof}dof"
    else:
        conditions_arr = np.asarray(conditions, dtype=np.float32)
        chunks_arr = np.asarray(chunks, dtype=np.float32)
        if conditions_arr.ndim != 2:
            raise ValueError(f"conditions must be 2-D (N, 3D), got shape {conditions_arr.shape}")
        if chunks_arr.ndim != 3:
            raise ValueError(f"chunks must be 3-D (N, K, D), got shape {chunks_arr.shape}")
        if conditions_arr.shape[0] != chunks_arr.shape[0]:
            raise ValueError(
                f"conditions/chunks pair count mismatch: {conditions_arr.shape[0]} vs {chunks_arr.shape[0]}"
            )
        if conditions_arr.shape[0] < 1:
            raise ValueError("cannot export an empty set of pairs")
        arm_dof = int(chunks_arr.shape[2])
        if conditions_arr.shape[1] != 3 * arm_dof:
            raise ValueError(
                f"conditions must have 3*D={3 * arm_dof} columns for D={arm_dof}, "
                f"got {conditions_arr.shape[1]}"
            )
        k_from_chunks = int(chunks_arr.shape[1])
        if chunk_horizon is not None and int(chunk_horizon) != k_from_chunks:
            raise ValueError(
                f"chunk_horizon={chunk_horizon} does not match chunks.shape[1]={k_from_chunks}"
            )
        if task is None:
            task = "synthetic: track a sampled joint target"
        if robot_type is None:
            robot_type = "actllm_planar3" if arm_dof == 3 else f"actllm_arm_{arm_dof}dof"
        # Derive per-chunk dt from the actual float32 chunk arrays; this is the
        # same value used for qd finite differences.
        conditions, chunks = conditions_arr, chunks_arr

    arm_dof = int(arm_dof)
    if chunks.ndim != 3 or conditions.ndim != 2:
        raise ValueError("internal error: generator output must be conditions (N,3D) and chunks (N,K,D)")
    if chunks.shape[2] != arm_dof or conditions.shape[1] != 3 * arm_dof:
        raise ValueError("internal error: generator output dimensions are inconsistent")
    horizon = int(chunks.shape[1])
    if horizon < 1:
        raise ValueError("chunks must have at least one step")

    schema: DatasetSchema = build_schema(
        arm_dof, fps=resolved_fps, robot_type=robot_type, include_q_target=True
    )
    writer = LeRobotDatasetWriter(
        out,
        schema=schema,
        task=task,
        chunks_size=int(chunks_size),
        data_files_size_in_mb=int(data_files_size_in_mb),
        overwrite=overwrite,
    )
    try:
        for index in range(int(conditions.shape[0])):
            columns = _pairs_to_columns(
                conditions[index], chunks[index], arm_dof=arm_dof, chunk_dt=resolved_dt
            )
            writer.add_episode(columns)
        writer.finalize()
    except Exception:
        writer.abort()
        raise
    return Path(out)


def load_pairs(
    source: str | Path | LeRobotDataset,
    *,
    horizon: int | None = None,
    position_scale: float = POSITION_SCALE,
    velocity_scale: float = VELOCITY_SCALE,
) -> dict[str, np.ndarray]:
    """Recover ``(conditions, chunks)`` arrays from a dataset made by :func:`export_pairs`.

    The returned dictionary has the same keys/dtypes as the legacy generators:
    ``conditions`` (N, 3D) float32 and ``chunks`` (N, K, D) float32.

    If ``horizon`` is omitted, all episodes must have the same length (which
    is the case for :func:`export_pairs`) and that length is used as ``K``.
    """
    dataset = source if isinstance(source, LeRobotDataset) else LeRobotDataset(source)
    features = dataset.features
    if "observation.q_target" not in features:
        raise ValueError("dataset has no 'observation.q_target'; cannot recover conditions")
    arm_dof = schema_arm_dof(features)
    state_shape = tuple(features["observation.state"]["shape"])
    action_shape = tuple(features["action"]["shape"])
    if state_shape != (2 * arm_dof + 1,) or action_shape != (arm_dof + 1,):
        raise ValueError(
            f"dataset is not canonical: state {state_shape}, action {action_shape}, D={arm_dof}"
        )

    episode_indices = list(dataset.episode_indices)
    if not episode_indices:
        raise ValueError("dataset has no episodes")
    lengths = {int(dataset.get_episode(ep).length) for ep in episode_indices}
    if horizon is None:
        if len(lengths) != 1:
            raise ValueError(
                f"episodes have varying lengths {sorted(lengths)}; pass horizon= explicitly"
            )
        resolved_horizon = lengths.pop()
    else:
        resolved_horizon = int(horizon)
        if resolved_horizon < 1:
            raise ValueError("horizon must be >= 1")
        if min(lengths) < resolved_horizon:
            raise ValueError(
                f"horizon={resolved_horizon} is larger than the shortest episode ({min(lengths)})"
            )
    if resolved_horizon < 1:
        raise ValueError("horizon must be >= 1")

    conditions_list: list[np.ndarray] = []
    chunks_list: list[np.ndarray] = []
    for episode_index in episode_indices:
        episode = dataset.get_episode(episode_index)
        state0 = episode.data["observation.state"][0]
        q, qd, _gripper = split_observation_state(state0, arm_dof)
        q_target = episode.data["observation.q_target"][0]
        conditions_list.append(
            make_conditions(
                q,
                qd,
                q_target,
                position_scale=position_scale,
                velocity_scale=velocity_scale,
                dtype=np.float32,
            )
        )
        action = episode.data["action"][:resolved_horizon]
        if action.shape != (resolved_horizon, arm_dof + 1):
            raise ValueError(
                f"episode {episode_index}: unexpected action shape {action.shape}; "
                f"expected ({resolved_horizon}, {arm_dof + 1})"
            )
        chunks_list.append(action[:, :arm_dof].astype(np.float32, copy=True))
    return {
        "conditions": np.stack(conditions_list, axis=0).astype(np.float32),
        "chunks": np.stack(chunks_list, axis=0).astype(np.float32),
    }


__all__ = ["export_pairs", "load_pairs"]
