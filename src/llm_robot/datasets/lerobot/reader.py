"""Reader for LeRobot v3.0 datasets written by :mod:`llm_robot.datasets.lerobot`.

The reader is deliberately NumPy/pandas/pyarrow-only (no ``datasets``, no
torch) so it can be used from data preparation scripts and tests without
loading the model stack.

Public API
----------
``LeRobotDataset(root)``
    * ``len(ds)`` -> number of frames (or frames in the selected episodes)
    * ``ds[i]`` -> one frame: ``{feature: np.ndarray | np.generic, "task": str}``
      scalar features (``shape == (1,)``) become numpy scalars, vector
      features keep their declared shape.  When ``delta_timestamps`` was given
      to the constructor (or ``get_item``), each requested key is replaced by
      a window ``(T, *shape)`` and gets a ``<key>_is_pad`` mask.
    * ``ds.get_episode(episode_index)`` -> :class:`Episode` with stacked,
      episode-local feature arrays.
    * ``ds.get_action_window(index, horizon)`` -> ``(action[K, D+1], is_pad[K])``
    * ``ds.chunk_starts(horizon)`` -> global start indices whose K-frame
      window stays inside a single episode.
    * ``ds.get_item(index, delta_timestamps=...)`` -> LeRobot-style delta view.
    * ``ds.info``, ``ds.features``, ``ds.stats``, ``ds.tasks``,
      ``ds.episodes``, ``ds.fps``, ``ds.robot_type``.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd

from .schema import (
    DEFAULT_TASKS_PATH,
    INFO_PATH,
    STATS_PATH,
    features_from_info,
    is_scalar_feature,
    numpy_dtype,
)


class DatasetReadError(RuntimeError):
    """Raised when a dataset directory cannot be read as a LeRobot v3 dataset."""


@dataclass
class Episode:
    """All frames of one episode, stacked per feature.

    ``data[feature]`` has shape ``(L, *feature_shape)`` for vector features and
    ``(L,)`` for scalar features.  ``stats`` maps feature -> stat -> array (the
    per-episode values stored in the episodes parquet), when present.
    """

    episode_index: int
    length: int
    tasks: list[str]
    task: str
    dataset_from_index: int
    dataset_to_index: int
    data: dict[str, np.ndarray]
    metadata: dict[str, Any] = field(default_factory=dict)
    stats: dict[str, dict[str, np.ndarray]] | None = None


def _plain(value: Any) -> Any:
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, list):
        return [_plain(item) for item in value]
    if isinstance(value, tuple):
        return [_plain(item) for item in value]
    return value


class LeRobotDataset:
    """Read-only view over a v3.0 dataset written by this package."""

    def __init__(
        self,
        root: str | Path,
        *,
        episodes: Sequence[int] | None = None,
        delta_timestamps: Mapping[str, Sequence[float]] | None = None,
        tolerance_s: float = 1e-4,
    ) -> None:
        self.root = Path(root)
        info_path = self.root / INFO_PATH
        if not info_path.exists():
            raise DatasetReadError(f"missing {INFO_PATH} under {self.root}")
        try:
            self.info: dict[str, Any] = json.loads(info_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError as exc:
            raise DatasetReadError(f"cannot parse {info_path}: {exc}") from exc
        if not isinstance(self.info, dict):
            raise DatasetReadError(f"{info_path} must contain a JSON object")

        version = str(self.info.get("codebase_version", ""))
        if version != "v3.0":
            raise DatasetReadError(
                f"unsupported codebase_version {version!r}; this reader expects 'v3.0'"
            )
        try:
            self.fps = int(self.info["fps"])
        except (KeyError, TypeError, ValueError) as exc:
            raise DatasetReadError(f"info.json has an invalid 'fps': {self.info.get('fps')!r}") from exc
        if self.fps <= 0:
            raise DatasetReadError(f"info.json fps must be positive, got {self.fps}")
        self.robot_type = self.info.get("robot_type")
        self.tolerance_s = float(tolerance_s)
        try:
            self.features: dict[str, dict[str, Any]] = features_from_info(self.info)
        except Exception as exc:
            raise DatasetReadError(f"invalid feature schema in info.json: {exc}") from exc

        stats_path = self.root / STATS_PATH
        self.stats: dict[str, Any] | None = None
        if stats_path.exists():
            try:
                self.stats = json.loads(stats_path.read_text(encoding="utf-8"))
            except json.JSONDecodeError as exc:
                raise DatasetReadError(f"cannot parse {stats_path}: {exc}") from exc

        self._task_by_index, self.tasks = self._load_tasks()
        self._episodes_df = self._load_episodes()
        self._episode_lookup: dict[int, dict[str, Any]] = {
            int(row["episode_index"]): row for _, row in self._episodes_df.iterrows()
        }
        self.episodes: list[dict[str, Any]] = [
            self._public_episode(row) for _, row in self._episodes_df.iterrows()
        ]
        self._load_data()

        if episodes is not None:
            selected = [int(ep) for ep in episodes]
            unknown = [ep for ep in selected if ep not in self._episode_lookup]
            if unknown:
                raise ValueError(f"unknown episode indices: {unknown}")
            self.episode_indices = selected
            self._view = self._df[self._df["episode_index"].isin(selected)].reset_index(drop=True)
        else:
            self.episode_indices = [int(ep) for ep in self._episodes_df["episode_index"]]
            self._view = self._df

        self.delta_timestamps = None
        self.delta_indices: dict[str, list[int]] | None = None
        if delta_timestamps is not None:
            self.delta_indices = self._build_delta_indices(delta_timestamps, self.tolerance_s)
            self.delta_timestamps = {
                str(key): [float(delta) for delta in deltas]
                for key, deltas in delta_timestamps.items()
            }

    # --------------------------------------------------------------- properties
    @property
    def num_episodes(self) -> int:
        return len(self._episodes_df)

    @property
    def total_frames(self) -> int:
        return int(self.info.get("total_frames", len(self._df)))

    def __len__(self) -> int:
        return len(self._view)

    def __repr__(self) -> str:  # pragma: no cover - cosmetic
        return (
            f"LeRobotDataset(root={str(self.root)!r}, episodes={self.num_episodes}, "
            f"frames={len(self)}, fps={self.fps})"
        )

    def close(self) -> None:
        """No-op; kept for symmetry with LeRobot datasets."""

    # ----------------------------------------------------------------- loading
    def _load_tasks(self) -> tuple[dict[int, str], list[str]]:
        path = self.root / DEFAULT_TASKS_PATH
        if not path.exists():
            raise DatasetReadError(f"missing {DEFAULT_TASKS_PATH} under {self.root}")
        try:
            df = pd.read_parquet(path)
        except Exception as exc:
            raise DatasetReadError(f"cannot read {path}: {exc}") from exc
        if "task_index" not in df.columns:
            raise DatasetReadError("meta/tasks.parquet is missing the 'task_index' column")
        indices = [int(value) for value in df["task_index"].tolist()]
        if "task" in df.columns:
            strings = [str(value) for value in df["task"].tolist()]
        else:
            strings = [str(value) for value in df.index.tolist()]
        if len(set(indices)) != len(indices):
            raise DatasetReadError("meta/tasks.parquet contains duplicate task_index values")
        pairs = sorted(zip(indices, strings))
        by_index = {index: task for index, task in pairs}
        return by_index, [task for _, task in pairs]

    def _load_episodes(self) -> pd.DataFrame:
        ep_dir = self.root / "meta" / "episodes"
        paths = sorted(ep_dir.glob("*/*.parquet"))
        if not paths:
            raise DatasetReadError(f"no episode metadata parquet files under {ep_dir}")
        frames = []
        for path in paths:
            try:
                frames.append(pd.read_parquet(path))
            except Exception as exc:
                raise DatasetReadError(f"cannot read {path}: {exc}") from exc
        df = pd.concat(frames, ignore_index=True)
        required = {
            "episode_index",
            "tasks",
            "length",
            "data/chunk_index",
            "data/file_index",
            "dataset_from_index",
            "dataset_to_index",
        }
        missing = sorted(required - set(df.columns))
        if missing:
            raise DatasetReadError(f"episodes metadata is missing columns: {missing}")
        if len(set(int(v) for v in df["episode_index"])) != len(df):
            raise DatasetReadError("episodes metadata contains duplicate episode_index values")
        return df.sort_values("episode_index").reset_index(drop=True)

    def _load_data(self) -> None:
        data_dir = self.root / "data"
        paths = sorted(data_dir.glob("*/*.parquet"))
        if not paths:
            raise DatasetReadError(f"no data parquet files under {data_dir}")
        frames = []
        for path in paths:
            try:
                frames.append(pd.read_parquet(path))
            except Exception as exc:
                raise DatasetReadError(f"cannot read {path}: {exc}") from exc
        df = pd.concat(frames, ignore_index=True)
        if "index" not in df.columns:
            raise DatasetReadError("data parquet files are missing the 'index' column")
        missing = sorted(set(self.features) - set(df.columns))
        if missing:
            raise DatasetReadError(f"data parquet files are missing feature columns: {missing}")
        df = df.sort_values("index", kind="stable").reset_index(drop=True)
        self._df = df
        self._abs_to_pos = {int(value): pos for pos, value in enumerate(df["index"].tolist())}

    @staticmethod
    def _public_episode(row: pd.Series) -> dict[str, Any]:
        out: dict[str, Any] = {}
        for key, value in row.items():
            if str(key).startswith("stats/"):
                continue
            if key == "tasks":
                out[key] = [str(item) for item in _plain(value)]
            else:
                out[key] = _plain(value)
        return out

    # ----------------------------------------------------------- delta plumbing
    def _build_delta_indices(
        self,
        delta_timestamps: Mapping[str, Sequence[float]],
        tolerance_s: float,
    ) -> dict[str, list[int]]:
        if not isinstance(delta_timestamps, Mapping):
            raise TypeError("delta_timestamps must be a mapping of feature -> deltas")
        delta_indices: dict[str, list[int]] = {}
        for key, deltas in delta_timestamps.items():
            if key not in self.features:
                raise ValueError(f"delta_timestamps references unknown feature {key!r}")
            values = [float(delta) for delta in deltas]
            if not values:
                raise ValueError(f"delta_timestamps[{key!r}] must not be empty")
            indices: list[int] = []
            for delta in values:
                scaled = delta * self.fps
                index = int(round(scaled))
                if abs(scaled - index) / float(self.fps) > tolerance_s:
                    raise ValueError(
                        f"delta_timestamps[{key!r}] value {delta} is not a multiple of "
                        f"1/{self.fps} +/- {tolerance_s}s"
                    )
                indices.append(index)
            delta_indices[str(key)] = indices
        return delta_indices

    # ---------------------------------------------------------------- row access
    def _row_from_series(self, row: pd.Series) -> dict[str, Any]:
        out: dict[str, Any] = {}
        for key, spec in self.features.items():
            dtype = numpy_dtype(str(spec["dtype"]))
            raw = row[key]
            arr = np.asarray(raw, dtype=dtype)
            if is_scalar_feature(spec):
                flat = arr.reshape(-1)
                if flat.size != 1:
                    raise DatasetReadError(
                        f"scalar feature {key!r} has {flat.size} values in a data row"
                    )
                out[key] = flat[0]
            else:
                shape = tuple(int(dim) for dim in spec["shape"])
                if arr.shape != shape:
                    try:
                        arr = arr.reshape(shape)
                    except ValueError as exc:
                        raise DatasetReadError(
                            f"feature {key!r} has shape {arr.shape}, expected {shape}"
                        ) from exc
                out[key] = arr
        task_index = int(row["task_index"])
        out["task"] = self._task_by_index.get(task_index, "")
        return out

    def _row_at_view_position(self, position: int) -> dict[str, Any]:
        row = self._view.iloc[position]
        return self._row_from_series(row)

    @staticmethod
    def _normalize_position(index: int, length: int) -> int:
        if not isinstance(index, (int, np.integer)) or isinstance(index, bool):
            raise TypeError(f"index must be an integer, got {type(index).__name__}")
        position = int(index)
        if position < 0:
            position += length
        if position < 0 or position >= length:
            raise IndexError(f"index {index} out of range for dataset of length {length}")
        return position

    def __getitem__(self, index: int | slice) -> Any:
        if isinstance(index, slice):
            return [self._get_one(position) for position in range(*index.indices(len(self)))]
        return self._get_one(index)

    def _get_one(self, index: int) -> dict[str, Any]:
        position = self._normalize_position(index, len(self))
        if self.delta_indices is not None:
            return self.get_item(position, delta_timestamps=self.delta_timestamps)
        return self._row_at_view_position(position)

    # ---------------------------------------------------------- delta-timestamp
    def get_item(
        self,
        index: int,
        delta_timestamps: Mapping[str, Sequence[float]] | None = None,
        *,
        tolerance_s: float | None = None,
    ) -> dict[str, Any]:
        """Return one frame, optionally with LeRobot-style delta windows.

        Out-of-episode query frames are clamped to the episode boundary and
        reported through ``<key>_is_pad`` (same semantics as LeRobot's
        ``LeRobotDataset``); a window never leaks into a neighbouring episode.
        """
        position = self._normalize_position(index, len(self))
        if delta_timestamps is None:
            return self._row_at_view_position(position)
        tolerance = self.tolerance_s if tolerance_s is None else float(tolerance_s)
        delta_indices = (
            self.delta_indices
            if delta_timestamps is self.delta_timestamps and self.delta_indices is not None
            else self._build_delta_indices(delta_timestamps, tolerance)
        )
        base = self._row_at_view_position(position)
        absolute_index = int(base["index"])
        episode_index = int(base["episode_index"])
        ep_meta = self._episode_lookup[episode_index]
        ep_start = int(ep_meta["dataset_from_index"])
        ep_end = int(ep_meta["dataset_to_index"])
        item = dict(base)
        for key, offsets in delta_indices.items():
            spec = self.features[key]
            dtype = numpy_dtype(str(spec["dtype"]))
            shape = tuple(int(dim) for dim in spec["shape"])
            query_abs = [
                max(ep_start, min(ep_end - 1, absolute_index + int(offset))) for offset in offsets
            ]
            pad = np.asarray(
                [
                    (absolute_index + int(offset) < ep_start) or (absolute_index + int(offset) >= ep_end)
                    for offset in offsets
                ],
                dtype=bool,
            )
            window: list[Any] = []
            for query_index in query_abs:
                row_position = self._abs_to_pos.get(int(query_index))
                if row_position is None:
                    raise DatasetReadError(f"missing frame index {query_index} in data parquet")
                raw = self._df.iloc[row_position][key]
                arr = np.asarray(raw, dtype=dtype)
                if is_scalar_feature(spec):
                    window.append(arr.reshape(-1)[0])
                else:
                    window.append(arr.reshape(shape))
            stacked = np.stack(window, axis=0)
            item[key] = stacked
            item[f"{key}_is_pad"] = pad
        return item

    def get_action_window(
        self, index: int, horizon: int, *, key: str = "action"
    ) -> tuple[np.ndarray, np.ndarray]:
        """Return ``(window[K, *shape], is_pad[K])`` for ``key`` starting at ``index``.

        Frames outside the episode are clamped to the boundary and flagged in
        ``is_pad``; use :meth:`chunk_starts` for windows that are fully valid.
        """
        if key not in self.features:
            raise ValueError(f"unknown feature {key!r}")
        horizon = int(horizon)
        if horizon < 1:
            raise ValueError("horizon must be >= 1")
        deltas = [step / float(self.fps) for step in range(horizon)]
        item = self.get_item(index, {key: deltas})
        return item[key], item[f"{key}_is_pad"]

    def chunk_starts(self, horizon: int) -> np.ndarray:
        """Global frame indices ``i`` such that ``[i, i+horizon)`` is one episode."""
        horizon = int(horizon)
        if horizon < 1:
            raise ValueError("horizon must be >= 1")
        selected = set(self.episode_indices)
        starts: list[int] = []
        for _, ep in self._episodes_df.iterrows():
            episode_index = int(ep["episode_index"])
            if episode_index not in selected:
                continue
            length = int(ep["length"])
            from_index = int(ep["dataset_from_index"])
            for local in range(0, length - horizon + 1):
                starts.append(from_index + local)
        return np.asarray(starts, dtype=np.int64)

    # ------------------------------------------------------------------ episode
    def get_episode(self, episode_index: int) -> Episode:
        """Return all frames of one episode, stacked per feature."""
        episode_index = int(episode_index)
        ep_meta = self._episode_lookup.get(episode_index)
        if ep_meta is None:
            raise IndexError(f"episode {episode_index} not found in dataset")
        length = int(ep_meta["length"])
        from_index = int(ep_meta["dataset_from_index"])
        to_index = int(ep_meta["dataset_to_index"])
        mask = (self._df["episode_index"] == episode_index) & (
            self._df["index"] >= from_index
        ) & (self._df["index"] < to_index)
        rows = self._df[mask].sort_values("index", kind="stable")
        if len(rows) != length:
            raise DatasetReadError(
                f"episode {episode_index}: metadata length {length} but found {len(rows)} frames"
            )
        data: dict[str, np.ndarray] = {}
        for key, spec in self.features.items():
            dtype = numpy_dtype(str(spec["dtype"]))
            shape = tuple(int(dim) for dim in spec["shape"])
            if is_scalar_feature(spec):
                data[key] = np.asarray(
                    [np.asarray(raw, dtype=dtype).reshape(-1)[0] for raw in rows[key].tolist()],
                    dtype=dtype,
                )
            else:
                data[key] = np.stack(
                    [np.asarray(raw, dtype=dtype).reshape(shape) for raw in rows[key].tolist()],
                    axis=0,
                )

        raw_tasks = ep_meta.get("tasks", [])
        tasks = [str(item) for item in _plain(raw_tasks)]
        stats: dict[str, dict[str, np.ndarray]] = {}
        metadata: dict[str, Any] = {}
        for key, value in ep_meta.items():
            key_s = str(key)
            if key_s.startswith("stats/"):
                parts = key_s.split("/")
                if len(parts) == 3:
                    stat_dtype = np.int64 if parts[2] == "count" else np.float64
                    stats.setdefault(parts[1], {})[parts[2]] = np.asarray(
                        _plain(value), dtype=stat_dtype
                    )
            else:
                metadata[key_s] = _plain(value)
        return Episode(
            episode_index=episode_index,
            length=length,
            tasks=tasks,
            task=tasks[0] if tasks else "",
            dataset_from_index=from_index,
            dataset_to_index=to_index,
            data=data,
            metadata=metadata,
            stats=stats or None,
        )


__all__ = ["LeRobotDataset", "Episode", "DatasetReadError"]
