"""Structural / semantic validation for LeRobot v3.0 datasets.

``validate_dataset(root)`` never raises for a malformed dataset: it returns a
:class:`ValidationReport` with a list of human-readable errors (and warnings).
Only truly unusable roots (missing directory/info) short-circuit early.

Checks performed
----------------
* ``meta/info.json`` required v3 fields, feature schema and canonical dims;
* ``meta/tasks.parquet`` layout, contiguous task indices and ``total_tasks``;
* ``meta/episodes/...`` required columns, contiguous episode/offset ranges,
  self-locators, data-file mapping and per-episode stats;
* ``data/...`` columns/dtypes/shapes per frame, contiguous global ``index``,
  per-episode ``frame_index``/``timestamp``, task indices and file mapping;
* ``meta/stats.json`` recomputation (min/max/mean/std/count) over all frames;
* re-computation of each episode's stats stored in the episodes parquet.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping

import numpy as np
import pandas as pd

from .schema import (
    CODEBASE_VERSION,
    DEFAULT_FEATURES,
    INFO_PATH,
    STATS_PATH,
    STAT_KEYS,
    features_from_info,
    is_scalar_feature,
    numpy_dtype,
)
from .stats import compute_episode_stats, compute_feature_stats

_CHUNK_PATH_RE = re.compile(r"chunk-(\d+)/file-(\d+)\.parquet$")


class DatasetValidationError(ValueError):
    """Raised by ``ValidationReport.raise_for_errors``."""

    def __init__(self, report: "ValidationReport") -> None:
        self.report = report
        lines = [f"dataset validation failed for {report.root}:"]
        lines.extend(f"  - {error}" for error in report.errors)
        super().__init__("\n".join(lines))


@dataclass
class ValidationReport:
    root: str
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    total_episodes: int | None = None
    total_frames: int | None = None

    @property
    def ok(self) -> bool:
        return not self.errors

    def __bool__(self) -> bool:
        return self.ok

    def to_dict(self) -> dict[str, Any]:
        return {
            "ok": self.ok,
            "root": self.root,
            "total_episodes": self.total_episodes,
            "total_frames": self.total_frames,
            "errors": list(self.errors),
            "warnings": list(self.warnings),
        }

    def raise_for_errors(self) -> None:
        if self.errors:
            raise DatasetValidationError(self)


def _load_json_object(path: Path) -> tuple[dict[str, Any] | None, str | None]:
    if not path.exists():
        return None, f"{path.name}: missing"
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except Exception as exc:  # noqa: BLE001 - report any parse failure
        return None, f"{path.name}: cannot parse JSON: {exc}"
    if not isinstance(payload, dict):
        return None, f"{path.name}: expected a JSON object"
    return payload, None


def _path_chunk_file(relative: str) -> tuple[int, int] | None:
    match = _CHUNK_PATH_RE.search(relative.replace("\\", "/"))
    if match is None:
        return None
    return int(match.group(1)), int(match.group(2))


def _is_int(value: Any) -> bool:
    return isinstance(value, (int, np.integer)) and not isinstance(value, bool)


def _allclose(stored: Any, expected: np.ndarray, *, rtol: float = 1e-5, atol: float = 1e-6) -> bool:
    try:
        actual = np.asarray(stored, dtype=np.float64).reshape(-1)
    except Exception:  # noqa: BLE001
        return False
    target = np.asarray(expected, dtype=np.float64).reshape(-1)
    if actual.shape != target.shape:
        return False
    if not np.all(np.isfinite(actual)) or not np.all(np.isfinite(target)):
        return False
    return bool(np.allclose(actual, target, rtol=rtol, atol=atol))


def _data_column_to_array(
    column: pd.Series, key: str, spec: Mapping[str, Any], errors: list[str]
) -> np.ndarray | None:
    """Validate one data column and return its normalized ``(L, *shape)`` array."""
    dtype = numpy_dtype(str(spec["dtype"]))
    shape = tuple(int(dim) for dim in spec["shape"])
    values = column.tolist()
    if is_scalar_feature(spec):
        if column.isna().any():
            errors.append(f"data: feature {key!r} contains null values")
            return None
        try:
            arr = np.asarray(values, dtype=dtype).reshape(len(values))
        except Exception as exc:  # noqa: BLE001
            errors.append(f"data: feature {key!r} cannot be cast to {spec['dtype']}: {exc}")
            return None
        if np.issubdtype(dtype, np.floating) and not np.all(np.isfinite(arr)):
            errors.append(f"data: feature {key!r} contains NaN/Inf")
            return None
        return arr

    parsed: list[np.ndarray] = []
    bad = 0
    first_problem = ""
    for value in values:
        if value is None:
            bad += 1
            first_problem = "null value"
            continue
        try:
            arr = np.asarray(value, dtype=dtype).reshape(-1)
        except Exception as exc:  # noqa: BLE001
            bad += 1
            first_problem = f"cannot cast ({exc})"
            continue
        if arr.size != int(np.prod(shape)):
            bad += 1
            first_problem = f"has {arr.size} values, expected {int(np.prod(shape))}"
            continue
        if np.issubdtype(dtype, np.floating) and not np.all(np.isfinite(arr)):
            bad += 1
            first_problem = "contains NaN/Inf"
            continue
        parsed.append(arr.reshape(shape))
    if bad:
        errors.append(
            f"data: feature {key!r} has {bad}/{len(values)} invalid frames ({first_problem})"
        )
        return None
    if not parsed:
        return None
    return np.stack(parsed, axis=0).astype(dtype, copy=False)


def validate_dataset(root: str | Path, *, check_stats: bool = True) -> ValidationReport:
    """Validate a dataset directory and return a :class:`ValidationReport`."""
    root = Path(root)
    report = ValidationReport(root=str(root))
    errors = report.errors
    warnings = report.warnings

    if not root.is_dir():
        errors.append(f"root: dataset directory does not exist: {root}")
        return report

    info, info_error = _load_json_object(root / INFO_PATH)
    if info_error or info is None:
        errors.append(f"meta/info.json: {info_error or 'missing'}")
        return report

    # ------------------------------------------------------------- info.json
    required_info = (
        "codebase_version",
        "fps",
        "features",
        "total_episodes",
        "total_frames",
        "total_tasks",
        "chunks_size",
        "data_files_size_in_mb",
        "video_files_size_in_mb",
        "data_path",
        "video_path",
        "robot_type",
        "splits",
    )
    for key in required_info:
        if key not in info:
            errors.append(f"meta/info.json: missing required field {key!r}")
    for legacy in ("total_videos", "total_chunks"):
        if legacy in info:
            warnings.append(f"meta/info.json: {legacy!r} is a v2.x field and is ignored by v3 readers")

    if info.get("codebase_version") != CODEBASE_VERSION:
        errors.append(
            f"meta/info.json: codebase_version must be {CODEBASE_VERSION!r}, "
            f"got {info.get('codebase_version')!r}"
        )
    fps = info.get("fps")
    fps_ok = _is_int(fps) and int(fps) > 0
    if not fps_ok:
        errors.append(f"meta/info.json: fps must be a positive integer, got {fps!r}")
        fps_int = None
    else:
        fps_int = int(fps)
    for key in ("total_episodes", "total_frames", "total_tasks", "chunks_size",
                "data_files_size_in_mb", "video_files_size_in_mb"):
        value = info.get(key)
        if not _is_int(value) or int(value) < 0:
            errors.append(f"meta/info.json: {key!r} must be a non-negative integer, got {value!r}")
    for key in ("chunks_size", "data_files_size_in_mb", "video_files_size_in_mb"):
        value = info.get(key)
        if _is_int(value) and int(value) < 1:
            errors.append(f"meta/info.json: {key!r} must be >= 1, got {value!r}")
    data_path_template = info.get("data_path")
    if not isinstance(data_path_template, str) or "{" not in data_path_template:
        errors.append(f"meta/info.json: data_path must be a format template, got {data_path_template!r}")
    splits = info.get("splits")
    if splits is not None and not isinstance(splits, dict):
        errors.append(f"meta/info.json: splits must be a mapping, got {type(splits).__name__}")
    elif isinstance(splits, dict):
        train_split = splits.get("train")
        if isinstance(train_split, str) and ":" in train_split:
            try:
                lo_s, hi_s = train_split.split(":", 1)
                lo, hi = int(lo_s), int(hi_s)
                if lo < 0 or hi < lo:
                    raise ValueError("invalid range")
                if _is_int(info.get("total_episodes")) and hi != int(info["total_episodes"]):
                    errors.append(
                        f"meta/info.json: splits.train {train_split!r} does not cover all "
                        f"{info['total_episodes']} episodes"
                    )
            except ValueError:
                errors.append(f"meta/info.json: splits.train has invalid range {train_split!r}")
        elif train_split is not None:
            errors.append(f"meta/info.json: splits.train must be an 'a:b' string, got {train_split!r}")

    features: dict[str, dict[str, Any]] | None = None
    try:
        features = features_from_info(info)
    except Exception as exc:  # noqa: BLE001
        errors.append(f"meta/info.json: invalid features: {exc}")
    arm_dof: int | None = None
    if features is not None:
        arm_dof = (int(features["observation.state"]["shape"][0]) - 1) // 2
        for key, expected in DEFAULT_FEATURES.items():
            got = features.get(key)
            if got is None:
                # features_from_info already raises for missing defaults; kept for clarity.
                errors.append(f"meta/info.json: missing default feature {key!r}")
                continue
            if got["dtype"] != expected["dtype"] or got["shape"] != expected["shape"]:
                errors.append(
                    f"meta/info.json: default feature {key!r} must be {expected['dtype']} "
                    f"{expected['shape']}, got {got['dtype']} {got['shape']}"
                )

    # ------------------------------------------------------------------ tasks
    task_map: dict[int, str] = {}
    tasks_path = root / "meta" / "tasks.parquet"
    if not tasks_path.exists():
        errors.append("meta/tasks.parquet: missing")
    else:
        try:
            tasks_df = pd.read_parquet(tasks_path)
        except Exception as exc:  # noqa: BLE001
            errors.append(f"meta/tasks.parquet: cannot read: {exc}")
            tasks_df = None
        if tasks_df is not None:
            if "task_index" not in tasks_df.columns:
                errors.append("meta/tasks.parquet: missing 'task_index' column")
            else:
                try:
                    indices = [int(value) for value in tasks_df["task_index"].tolist()]
                except Exception as exc:  # noqa: BLE001
                    errors.append(f"meta/tasks.parquet: invalid task_index: {exc}")
                    indices = []
                if indices:
                    if len(set(indices)) != len(indices):
                        errors.append("meta/tasks.parquet: duplicate task_index values")
                    if sorted(indices) != list(range(len(indices))):
                        errors.append(
                            f"meta/tasks.parquet: task_index must be contiguous 0..{len(indices) - 1}"
                        )
                    if "task" in tasks_df.columns:
                        strings = [str(value) for value in tasks_df["task"].tolist()]
                    else:
                        strings = [str(value) for value in tasks_df.index.tolist()]
                    task_map = dict(zip(indices, strings))
                    if any(not value.strip() for value in task_map.values()):
                        errors.append("meta/tasks.parquet: task strings must not be empty")
            if _is_int(info.get("total_tasks")) and int(info["total_tasks"]) != len(tasks_df):
                errors.append(
                    f"meta/info.json: total_tasks={info['total_tasks']} but tasks.parquet has "
                    f"{len(tasks_df)} rows"
                )

    # --------------------------------------------------------------- episodes
    episodes_df: pd.DataFrame | None = None
    ep_paths = sorted((root / "meta" / "episodes").glob("*/*.parquet"))
    if not ep_paths:
        errors.append("meta/episodes: no episode metadata parquet files found")
    else:
        parts: list[pd.DataFrame] = []
        for path in ep_paths:
            relative = path.relative_to(root).as_posix()
            chunk_file = _path_chunk_file(relative)
            if chunk_file is None:
                errors.append(f"meta/episodes/{relative}: unexpected path (expected chunk-XXX/file-XXX.parquet)")
                continue
            try:
                part = pd.read_parquet(path)
            except Exception as exc:  # noqa: BLE001
                errors.append(f"meta/episodes/{relative}: cannot read: {exc}")
                continue
            part = part.copy()
            part["__ep_chunk__"] = chunk_file[0]
            part["__ep_file__"] = chunk_file[1]
            parts.append(part)
        if parts:
            episodes_df = pd.concat(parts, ignore_index=True)
            required_ep = {
                "episode_index",
                "tasks",
                "length",
                "data/chunk_index",
                "data/file_index",
                "dataset_from_index",
                "dataset_to_index",
                "meta/episodes/chunk_index",
                "meta/episodes/file_index",
            }
            missing_ep = sorted(required_ep - set(episodes_df.columns))
            if missing_ep:
                errors.append(f"meta/episodes: missing required columns {missing_ep}")
                episodes_df = None
            if episodes_df is not None:
                try:
                    episodes_df["episode_index"] = episodes_df["episode_index"].astype(np.int64)
                    episodes_df["length"] = episodes_df["length"].astype(np.int64)
                    episodes_df["dataset_from_index"] = episodes_df["dataset_from_index"].astype(np.int64)
                    episodes_df["dataset_to_index"] = episodes_df["dataset_to_index"].astype(np.int64)
                except Exception as exc:  # noqa: BLE001
                    errors.append(f"meta/episodes: integer columns invalid: {exc}")
                    episodes_df = None
        if episodes_df is not None:
            order = episodes_df.sort_values("episode_index").reset_index(drop=True)
            if len(set(int(v) for v in order["episode_index"])) != len(order):
                errors.append("meta/episodes: duplicate episode_index values")
            if [int(v) for v in order["episode_index"]] != list(range(len(order))):
                errors.append(
                    f"meta/episodes: episode_index must be contiguous 0..{len(order) - 1}"
                )
            if _is_int(info.get("total_episodes")) and int(info["total_episodes"]) != len(order):
                errors.append(
                    f"meta/info.json: total_episodes={info['total_episodes']} but episodes metadata "
                    f"has {len(order)} rows"
                )
            total_length = int(order["length"].sum()) if len(order) else 0
            if _is_int(info.get("total_frames")) and int(info["total_frames"]) != total_length:
                errors.append(
                    f"meta/info.json: total_frames={info['total_frames']} but sum(length)={total_length}"
                )
            expected_from = 0
            for _, ep in order.iterrows():
                from_i = int(ep["dataset_from_index"])
                to_i = int(ep["dataset_to_index"])
                length = int(ep["length"])
                if length < 1:
                    errors.append(f"meta/episodes: episode {int(ep['episode_index'])} has length < 1")
                if from_i != expected_from:
                    errors.append(
                        f"meta/episodes: episode {int(ep['episode_index'])} dataset_from_index="
                        f"{from_i}, expected {expected_from} (offsets must be contiguous)"
                    )
                if to_i - from_i != length:
                    errors.append(
                        f"meta/episodes: episode {int(ep['episode_index'])} dataset_to_index - "
                        f"dataset_from_index={to_i - from_i}, expected length {length}"
                    )
                if int(ep.get("meta/episodes/chunk_index", -1)) != int(ep["__ep_chunk__"]) or int(
                    ep.get("meta/episodes/file_index", -1)
                ) != int(ep["__ep_file__"]):
                    errors.append(
                        f"meta/episodes: self-locator columns of episode {int(ep['episode_index'])} "
                        "do not match the parquet file they are stored in"
                    )
                raw_tasks = ep.get("tasks")
                try:
                    tasks_list = [str(item) for item in list(raw_tasks)]
                except Exception:  # noqa: BLE001
                    tasks_list = []
                if not tasks_list:
                    errors.append(f"meta/episodes: episode {int(ep['episode_index'])} has no tasks")
                elif task_map:
                    unknown = [task for task in tasks_list if task not in task_map.values()]
                    if unknown:
                        errors.append(
                            f"meta/episodes: episode {int(ep['episode_index'])} references tasks "
                            f"not present in meta/tasks.parquet: {unknown}"
                        )
                expected_from = to_i
            if _is_int(info.get("total_frames")) and expected_from != int(info["total_frames"]):
                errors.append(
                    f"meta/episodes: episode offsets end at {expected_from}, "
                    f"info.total_frames={info['total_frames']}"
                )
            episodes_df = order

    # ------------------------------------------------------------------- data
    data_files = sorted((root / "data").glob("*/*.parquet"))
    all_values: dict[str, np.ndarray] | None = None
    data_df: pd.DataFrame | None = None
    if not data_files:
        errors.append("data: no parquet files found under data/*/")
    else:
        frames: list[pd.DataFrame] = []
        loaded_sources: list[tuple[int, int, str]] = []
        for path in data_files:
            relative = path.relative_to(root).as_posix()
            chunk_file = _path_chunk_file(relative)
            if chunk_file is None:
                errors.append(f"data/{relative}: unexpected path (expected chunk-XXX/file-XXX.parquet)")
                continue
            try:
                part = pd.read_parquet(path)
            except Exception as exc:  # noqa: BLE001
                errors.append(f"data/{relative}: cannot read: {exc}")
                continue
            part = part.copy()
            part["__data_chunk__"] = chunk_file[0]
            part["__data_file__"] = chunk_file[1]
            frames.append(part)
            loaded_sources.append((chunk_file[0], chunk_file[1], relative))
        if frames:
            data_df = pd.concat(frames, ignore_index=True)
            expected_cols = set(features) if features is not None else None
            if expected_cols is not None:
                missing_cols = sorted(expected_cols - set(data_df.columns))
                extra_cols = sorted(
                    set(data_df.columns) - expected_cols - {"__data_chunk__", "__data_file__"}
                )
                if missing_cols:
                    errors.append(f"data: missing feature columns {missing_cols}")
                if extra_cols:
                    errors.append(f"data: unexpected columns {extra_cols}")

            if "index" in data_df.columns:
                try:
                    data_df = data_df.sort_values("index", kind="stable").reset_index(drop=True)
                    index_values = np.asarray(data_df["index"], dtype=np.int64)
                    if not np.array_equal(index_values, np.arange(len(data_df), dtype=np.int64)):
                        errors.append("data: 'index' must be contiguous 0..total_frames-1 in reading order")
                except Exception as exc:  # noqa: BLE001
                    errors.append(f"data: invalid 'index' column: {exc}")
                    data_df = None
            elif data_df is not None:
                errors.append("data: missing 'index' column")
                data_df = None

        if data_df is not None and features is not None:
            # Per-feature column validation and global arrays for stats.
            all_values = {}
            for key, spec in features.items():
                if key not in data_df.columns:
                    continue
                arr = _data_column_to_array(data_df[key], key, spec, errors)
                if arr is not None:
                    all_values[key] = arr

            # Per-frame default-column checks.
            if "frame_index" in data_df.columns and "episode_index" in data_df.columns:
                try:
                    frame_index = np.asarray(data_df["frame_index"], dtype=np.int64)
                except Exception:  # noqa: BLE001
                    frame_index = None
                if frame_index is not None and fps_int is not None and "timestamp" in data_df.columns:
                    timestamp = np.asarray(data_df["timestamp"], dtype=np.float64)
                    expected_ts = frame_index.astype(np.float64) / float(fps_int)
                    if len(timestamp) != len(frame_index) or not np.allclose(
                        timestamp, expected_ts, rtol=0.0, atol=1e-5
                    ):
                        errors.append("data: timestamp must equal frame_index / fps")
            else:
                errors.append("data: missing 'frame_index' or 'episode_index' column")
            if "task_index" in data_df.columns and task_map:
                bad_task = sorted(
                    {int(v) for v in data_df["task_index"].tolist() if int(v) not in task_map}
                )
                if bad_task:
                    errors.append(f"data: task_index references unknown tasks: {bad_task}")
            if "episode_index" in data_df.columns and episodes_df is not None:
                data_eps = {int(v) for v in data_df["episode_index"].unique().tolist()}
                meta_eps = {int(v) for v in episodes_df["episode_index"].tolist()}
                extra_eps = sorted(data_eps - meta_eps)
                missing_eps = sorted(meta_eps - data_eps)
                if extra_eps:
                    errors.append(f"data: episode_index values missing from episodes metadata: {extra_eps}")
                if missing_eps:
                    errors.append(f"data: episodes declared in metadata but absent from data: {missing_eps}")

                data_groups = {
                    int(ep): group.sort_values("index", kind="stable")
                    for ep, group in data_df.groupby("episode_index", sort=False)
                }
                ep_values: dict[int, dict[str, np.ndarray]] = {}
                for _, ep in episodes_df.iterrows():
                    episode_index = int(ep["episode_index"])
                    group = data_groups.get(episode_index)
                    length = int(ep["length"])
                    from_i = int(ep["dataset_from_index"])
                    to_i = int(ep["dataset_to_index"])
                    if group is None:
                        continue
                    if len(group) != length:
                        errors.append(
                            f"data: episode {episode_index} has {len(group)} frames, metadata length={length}"
                        )
                        continue
                    positions = np.asarray(group.index, dtype=np.int64)
                    min_index = int(group["index"].min())
                    max_index = int(group["index"].max())
                    if min_index != from_i or max_index != to_i - 1:
                        errors.append(
                            f"data: episode {episode_index} index range [{min_index}, {max_index}] "
                            f"does not match metadata [{from_i}, {to_i - 1}]"
                        )
                    frame_idx = np.asarray(group["frame_index"], dtype=np.int64)
                    if not np.array_equal(frame_idx, np.arange(length, dtype=np.int64)):
                        errors.append(
                            f"data: episode {episode_index} frame_index must be 0..{length - 1}"
                        )
                    source_chunks = set(int(v) for v in group["__data_chunk__"].tolist())
                    source_files = set(int(v) for v in group["__data_file__"].tolist())
                    expected_source = (int(ep["data/chunk_index"]), int(ep["data/file_index"]))
                    if source_chunks != {expected_source[0]} or source_files != {expected_source[1]}:
                        errors.append(
                            f"data: episode {episode_index} is stored in "
                            f"chunk/file {sorted(zip(source_chunks, source_files))}, "
                            f"metadata points to {expected_source}"
                        )
                    ep_task_unknown = False
                    for position in positions:
                        task_idx = int(data_df.at[int(position), "task_index"])
                        if task_map and task_map.get(task_idx) not in [str(t) for t in list(ep["tasks"])]:
                            ep_task_unknown = True
                            break
                    if ep_task_unknown:
                        errors.append(
                            f"data: episode {episode_index} has task_index values not listed in "
                            "its episode tasks"
                        )
                    if all_values:
                        ep_values[episode_index] = {
                            key: values[positions] for key, values in all_values.items()
                        }

                # Per-episode stats stored in the episodes parquet.
                if check_stats and all_values and ep_values:
                    for _, ep in episodes_df.iterrows():
                        episode_index = int(ep["episode_index"])
                        values = ep_values.get(episode_index)
                        if values is None:
                            continue
                        try:
                            expected_stats = compute_episode_stats(values, features)
                        except Exception as exc:  # noqa: BLE001
                            errors.append(
                                f"meta/episodes: cannot recompute stats for episode {episode_index}: {exc}"
                            )
                            continue
                        for key in features:
                            for stat in STAT_KEYS:
                                column = f"stats/{key}/{stat}"
                                if column not in ep:
                                    errors.append(
                                        f"meta/episodes: episode {episode_index} missing {column!r}"
                                    )
                                    continue
                                if not _allclose(ep[column], expected_stats[key][stat]):
                                    errors.append(
                                        f"meta/episodes: episode {episode_index} {column!r} does not "
                                        "match the data"
                                    )

            # Resolve info.data_path against the actual data files.
            if isinstance(data_path_template, str):
                for chunk_index, file_index, relative in loaded_sources:
                    try:
                        expected_relative = data_path_template.format(
                            chunk_index=chunk_index, file_index=file_index
                        )
                    except Exception as exc:  # noqa: BLE001
                        errors.append(f"meta/info.json: data_path cannot be formatted: {exc}")
                        break
                    if expected_relative.replace("\\", "/") != relative:
                        errors.append(
                            f"meta/info.json: data_path formats to {expected_relative!r} for "
                            f"chunk {chunk_index}/file {file_index}, actual file is {relative!r}"
                        )
            if _is_int(info.get("total_frames")) and int(info["total_frames"]) != len(data_df):
                errors.append(
                    f"meta/info.json: total_frames={info['total_frames']} but data has "
                    f"{len(data_df)} rows"
                )

    # ------------------------------------------------------------------ stats
    if check_stats:
        stats_payload, stats_error = _load_json_object(root / STATS_PATH)
        if stats_error or stats_payload is None:
            errors.append(f"meta/stats.json: {stats_error or 'missing'}")
        elif features is not None:
            numeric_keys = set(features)
            missing_keys = sorted(numeric_keys - set(stats_payload))
            extra_keys = sorted(set(stats_payload) - numeric_keys)
            if missing_keys:
                errors.append(f"meta/stats.json: missing stats for features {missing_keys}")
            if extra_keys:
                warnings.append(f"meta/stats.json: stats for unknown features {extra_keys}")
            for key in features:
                if key not in stats_payload:
                    continue
                item = stats_payload[key]
                if not isinstance(item, dict):
                    errors.append(f"meta/stats.json: stats for {key!r} must be an object")
                    continue
                for stat in STAT_KEYS:
                    if stat not in item:
                        errors.append(f"meta/stats.json: {key!r} missing stat {stat!r}")
                if all_values is not None and key in all_values:
                    expected = compute_feature_stats(all_values[key])
                    for stat in STAT_KEYS:
                        if stat not in item:
                            continue
                        if stat == "count":
                            try:
                                count = [int(v) for v in np.asarray(item["count"]).reshape(-1).tolist()]
                            except Exception:  # noqa: BLE001
                                errors.append(f"meta/stats.json: {key!r} count is invalid")
                                continue
                            if data_df is not None and count != [len(data_df)]:
                                errors.append(
                                    f"meta/stats.json: {key!r} count={count} does not match "
                                    f"total frames {len(data_df)}"
                                )
                            if count != [int(expected["count"][0])]:
                                errors.append(
                                    f"meta/stats.json: {key!r} count={count} != {int(expected['count'][0])}"
                                )
                        elif not _allclose(item[stat], expected[stat]):
                            errors.append(
                                f"meta/stats.json: {key!r} {stat!r} does not match the data"
                            )
                else:
                    # Still check count consistency with info total_frames.
                    count_value = item.get("count")
                    if count_value is not None and _is_int(info.get("total_frames")):
                        try:
                            count = [int(v) for v in np.asarray(count_value).reshape(-1).tolist()]
                        except Exception:  # noqa: BLE001
                            count = []
                        if count != [int(info["total_frames"])]:
                            errors.append(
                                f"meta/stats.json: {key!r} count={count_value!r} does not match "
                                f"total_frames={info['total_frames']}"
                            )

    # ---------------------------------------------------------------- summary
    report.total_episodes = (
        int(info.get("total_episodes"))
        if _is_int(info.get("total_episodes"))
        else (len(episodes_df) if episodes_df is not None else None)
    )
    report.total_frames = (
        int(info.get("total_frames"))
        if _is_int(info.get("total_frames"))
        else (len(data_df) if data_df is not None else None)
    )
    return report


__all__ = ["ValidationReport", "DatasetValidationError", "validate_dataset"]
