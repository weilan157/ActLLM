"""Canonical LeRobot v3.0 schema for ActLLM datasets.

The constants and metadata layout follow ``huggingface/lerobot`` v3.0
(``CODEBASE_VERSION = "v3.0"``):

* ``meta/info.json`` uses the ``DatasetInfo`` fields (``codebase_version``,
  ``fps``, ``features``, ``total_episodes``, ``total_frames``,
  ``total_tasks``, ``chunks_size``, ``data_files_size_in_mb``,
  ``video_files_size_in_mb``, ``data_path``, ``video_path``,
  ``robot_type``, ``splits``).  ``total_videos``/``total_chunks`` were
  v2.x-only fields and are intentionally not emitted.
* ``meta/tasks.parquet`` is a DataFrame indexed by the task string
  (index name ``"task"``) with an int64 ``task_index`` column.
* ``meta/episodes/chunk-XXX/file-XXX.parquet`` has one row per episode,
  with scalar columns, a ``tasks`` list column and flattened
  ``stats/<feature>/<stat>`` columns.
* ``data/chunk-XXX/file-XXX.parquet`` holds all frames; ``timestamp`` is
  ``frame_index / fps`` and ``index`` is global and contiguous.

Canonical robot mapping (``D = arm_dof``)::

    observation.state   (2D+1,) = [q(D) rad, qd(D) rad/s, gripper closedness]
    observation.q_target (D,)   = joint target (rad), optional but emitted by export_pairs
    action              (D+1,)  = [joint target(D) rad, gripper closedness]

Gripper values are *closedness* in [0, 1] (0=open, 1=closed).  The native
DexSuite gripper action ([-1, 1]) is converted by the adapter helpers.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass, field
from typing import Any, Mapping, Sequence

import numpy as np

CODEBASE_VERSION = "v3.0"

DEFAULT_CHUNK_SIZE = 1000
DEFAULT_DATA_FILE_SIZE_IN_MB = 100
DEFAULT_VIDEO_FILE_SIZE_IN_MB = 200
DEFAULT_FPS = 20

CHUNK_FILE_PATTERN = "chunk-{chunk_index:03d}/file-{file_index:03d}"
DEFAULT_DATA_PATH = "data/" + CHUNK_FILE_PATTERN + ".parquet"
DEFAULT_VIDEO_PATH = "videos/{video_key}/" + CHUNK_FILE_PATTERN + ".mp4"
DEFAULT_EPISODES_PATH = "meta/episodes/" + CHUNK_FILE_PATTERN + ".parquet"
DEFAULT_TASKS_PATH = "meta/tasks.parquet"
INFO_PATH = "meta/info.json"
STATS_PATH = "meta/stats.json"
EPISODES_DIR = "meta/episodes"
DATA_DIR = "data"

# Stats columns stored per episode inside the episodes parquet.
STAT_KEYS: tuple[str, ...] = ("min", "max", "mean", "std", "count")

# Feature order matches the standard LeRobot default columns.
DEFAULT_FEATURES: dict[str, dict[str, Any]] = {
    "timestamp": {"dtype": "float32", "shape": (1,), "names": None},
    "frame_index": {"dtype": "int64", "shape": (1,), "names": None},
    "episode_index": {"dtype": "int64", "shape": (1,), "names": None},
    "index": {"dtype": "int64", "shape": (1,), "names": None},
    "task_index": {"dtype": "int64", "shape": (1,), "names": None},
}

# Dtypes this layer can write/read as plain numeric columns.
SUPPORTED_NUMERIC_DTYPES: tuple[str, ...] = (
    "float32",
    "float64",
    "int32",
    "int64",
    "bool",
)

_DTYPE_TO_NUMPY: dict[str, np.dtype] = {
    "float32": np.dtype(np.float32),
    "float64": np.dtype(np.float64),
    "int32": np.dtype(np.int32),
    "int64": np.dtype(np.int64),
    "bool": np.dtype(np.bool_),
}


class SchemaError(ValueError):
    """Raised when a feature specification is not a valid ActLLM/LeRobot schema."""


class UnsupportedFeatureError(SchemaError):
    """Raised for feature dtypes/shapes this lightweight layer does not support."""


def numpy_dtype(dtype: str) -> np.dtype:
    """Return the numpy dtype for a LeRobot dtype string."""
    try:
        return _DTYPE_TO_NUMPY[dtype]
    except KeyError as exc:  # pragma: no cover - defensive
        raise UnsupportedFeatureError(f"unsupported feature dtype {dtype!r}") from exc


def is_scalar_feature(feature: Mapping[str, Any]) -> bool:
    """A feature is scalar when its declared shape is ``(1,)`` (LeRobot convention)."""
    return tuple(feature.get("shape", ())) == (1,)


def canonical_state_names(arm_dof: int) -> list[str]:
    return (
        [f"joint_{i}.pos" for i in range(arm_dof)]
        + [f"joint_{i}.vel" for i in range(arm_dof)]
        + ["gripper.closedness"]
    )


def canonical_q_target_names(arm_dof: int) -> list[str]:
    return [f"joint_{i}.pos" for i in range(arm_dof)]


def canonical_action_names(arm_dof: int) -> list[str]:
    return [f"joint_{i}.pos" for i in range(arm_dof)] + ["gripper.closedness"]


def state_dim(arm_dof: int) -> int:
    return 2 * int(arm_dof) + 1


def action_dim(arm_dof: int) -> int:
    return int(arm_dof) + 1


def _normalize_names(names: Sequence[str] | None, shape: tuple[int, ...], key: str) -> tuple[str, ...] | None:
    if names is None:
        return None
    result = tuple(str(name) for name in names)
    if any("/" in name for name in result):
        raise SchemaError(f"feature {key!r} names must not contain '/': {result}")
    expected = int(np.prod(shape))
    if len(result) != expected:
        raise SchemaError(
            f"feature {key!r} has {len(result)} names but shape {shape} needs {expected}"
        )
    return result


def normalize_feature(key: str, spec: Mapping[str, Any] | "FeatureSpec") -> dict[str, Any]:
    """Validate and normalize one feature spec into ``{dtype, shape(tuple), names(tuple|None)}``."""
    if isinstance(spec, FeatureSpec):
        spec = {"dtype": spec.dtype, "shape": spec.shape, "names": spec.names}
    if not isinstance(spec, Mapping):
        raise SchemaError(f"feature {key!r} must be a mapping, got {type(spec).__name__}")
    if "dtype" not in spec or "shape" not in spec:
        raise SchemaError(f"feature {key!r} must define 'dtype' and 'shape'")
    dtype = str(spec["dtype"])
    shape_raw = spec["shape"]
    if isinstance(shape_raw, (int, np.integer)):
        shape = (int(shape_raw),)
    else:
        shape = tuple(int(dim) for dim in shape_raw)
    if not shape or any(dim <= 0 for dim in shape):
        raise SchemaError(f"feature {key!r} shape must contain positive dimensions, got {shape}")
    if dtype not in SUPPORTED_NUMERIC_DTYPES:
        raise UnsupportedFeatureError(
            f"feature {key!r} dtype {dtype!r} is not supported; "
            f"supported numeric dtypes are {SUPPORTED_NUMERIC_DTYPES}"
        )
    if len(shape) != 1:
        raise UnsupportedFeatureError(
            f"feature {key!r} shape {shape} has {len(shape)} dims; "
            "this layer supports scalar (1,) and 1-D vector features"
        )
    names = _normalize_names(spec.get("names"), shape, key)
    return {"dtype": dtype, "shape": shape, "names": names}


def validate_features(features: Mapping[str, Mapping[str, Any]]) -> dict[str, dict[str, Any]]:
    """Validate a full feature table (user features + LeRobot default columns).

    Returns a normalized deep copy with tuple shapes.  Enforces the canonical
    ``observation.state``/``action``/``observation.q_target`` dimensions so
    readers and writers cannot silently disagree about ``D``.
    """
    if not isinstance(features, Mapping) or not features:
        raise SchemaError("features must be a non-empty mapping")
    normalized: dict[str, dict[str, Any]] = {}
    for key in features:
        if "/" in str(key):
            raise SchemaError(f"feature name {key!r} must not contain '/'")
        normalized[str(key)] = normalize_feature(str(key), features[key])

    for key, expected in DEFAULT_FEATURES.items():
        if key not in normalized:
            raise SchemaError(f"required LeRobot default feature {key!r} is missing")
        got = normalized[key]
        if got["dtype"] != expected["dtype"] or got["shape"] != expected["shape"]:
            raise SchemaError(
                f"default feature {key!r} must be dtype={expected['dtype']} "
                f"shape={expected['shape']}, got dtype={got['dtype']} shape={got['shape']}"
            )

    for required in ("observation.state", "action"):
        if required not in normalized:
            raise SchemaError(f"required canonical feature {required!r} is missing")

    # Infer D from observation.state (2D+1) and cross-check every canonical key.
    state_shape = normalized["observation.state"]["shape"]
    if state_shape[0] % 2 != 1 or state_shape[0] < 3:
        raise SchemaError(
            "observation.state must have shape (2*arm_dof+1,), "
            f"got {state_shape}; expected [q(D), qd(D), gripper.closedness]"
        )
    arm_dof = (state_shape[0] - 1) // 2
    expected_action = (action_dim(arm_dof),)
    if normalized["action"]["shape"] != expected_action:
        raise SchemaError(
            f"action must have shape {expected_action} (D+1), got {normalized['action']['shape']}"
        )
    if "observation.q_target" in normalized:
        expected_target = (arm_dof,)
        if normalized["observation.q_target"]["shape"] != expected_target:
            raise SchemaError(
                f"observation.q_target must have shape {expected_target}, "
                f"got {normalized['observation.q_target']['shape']}"
            )
    return normalized


@dataclass(frozen=True)
class FeatureSpec:
    """Convenience description of one extra feature (used by :func:`build_schema`)."""

    dtype: str = "float32"
    shape: tuple[int, ...] = (1,)
    names: Sequence[str] | None = None

    def to_dict(self) -> dict[str, Any]:
        return {"dtype": self.dtype, "shape": tuple(self.shape), "names": self.names}


@dataclass(frozen=True)
class DatasetSchema:
    """Full schema of one canonical ActLLM dataset."""

    arm_dof: int
    fps: int
    features: dict[str, dict[str, Any]]
    robot_type: str | None = None

    def to_info_features(self) -> dict[str, dict[str, Any]]:
        """Return a JSON-ready ``info.json["features"]`` copy.

        Per-feature ``fps`` is included, matching real v3 datasets converted
        from v2.1 (LeRobot readers ignore it and use the top-level ``fps``).
        """
        out: dict[str, dict[str, Any]] = {}
        for key, spec in self.features.items():
            item: dict[str, Any] = {
                "dtype": spec["dtype"],
                "shape": [int(dim) for dim in spec["shape"]],
                "names": list(spec["names"]) if spec["names"] is not None else None,
                "fps": int(self.fps),
            }
            out[key] = item
        return out

    def feature_keys(self) -> list[str]:
        return list(self.features)

    def user_feature_keys(self) -> list[str]:
        return [key for key in self.features if key not in DEFAULT_FEATURES]

    def state_dim(self) -> int:
        return int(self.features["observation.state"]["shape"][0])

    def action_dim(self) -> int:
        return int(self.features["action"]["shape"][0])


def build_schema(
    arm_dof: int,
    *,
    fps: int = DEFAULT_FPS,
    robot_type: str | None = None,
    include_q_target: bool = True,
    extra_features: Mapping[str, FeatureSpec | Mapping[str, Any]] | None = None,
) -> DatasetSchema:
    """Build the canonical LeRobot v3 schema for an ``arm_dof``-DoF arm.

    Parameters
    ----------
    arm_dof:
        Number of arm joints ``D``.  ``observation.state`` is ``2D+1`` long,
        ``action`` is ``D+1`` long and ``observation.q_target`` (optional) is
        ``D`` long.
    fps:
        Dataset / policy frequency.  For ActionChunk data this is normally
        20 Hz (``chunk_dt = 0.05`` s), *not* the internal 100 Hz control rate.
    robot_type:
        Stored in ``info.json["robot_type"]``.
    include_q_target:
        Emit the expert conditioning target ``observation.q_target``.
    extra_features:
        Additional 1-D numeric features (e.g. ``observation.tcp`` with shape
        ``(3,)`` and names ``("x", "y", "z")``).
    """
    arm_dof = int(arm_dof)
    fps = int(fps)
    if arm_dof < 1:
        raise SchemaError(f"arm_dof must be >= 1, got {arm_dof}")
    if fps < 1:
        raise SchemaError(f"fps must be >= 1, got {fps}")

    features: dict[str, dict[str, Any]] = {
        "observation.state": {
            "dtype": "float32",
            "shape": (state_dim(arm_dof),),
            "names": tuple(canonical_state_names(arm_dof)),
        },
    }
    if include_q_target:
        features["observation.q_target"] = {
            "dtype": "float32",
            "shape": (arm_dof,),
            "names": tuple(canonical_q_target_names(arm_dof)),
        }
    features["action"] = {
        "dtype": "float32",
        "shape": (action_dim(arm_dof),),
        "names": tuple(canonical_action_names(arm_dof)),
    }
    if extra_features:
        for key, spec in extra_features.items():
            if key in DEFAULT_FEATURES or key in features:
                raise SchemaError(f"extra feature {key!r} collides with an existing feature")
            features[str(key)] = normalize_feature(str(key), spec)
    features.update(copy.deepcopy(DEFAULT_FEATURES))

    normalized = validate_features(features)
    return DatasetSchema(
        arm_dof=arm_dof,
        fps=fps,
        features=normalized,
        robot_type=robot_type,
    )


def schema_arm_dof(features: Mapping[str, Mapping[str, Any]]) -> int:
    """Infer ``D`` from a validated feature table."""
    shape = tuple(features["observation.state"]["shape"])
    return (int(shape[0]) - 1) // 2


def features_from_info(info: Mapping[str, Any]) -> dict[str, dict[str, Any]]:
    """Validate and normalize the features block loaded from ``meta/info.json``."""
    raw = info.get("features")
    if not isinstance(raw, Mapping):
        raise SchemaError("info.json has no 'features' mapping")
    # Strip non-structural metadata (e.g. per-feature 'fps') before validation;
    # real LeRobot info.json carries fps inside each feature.
    cleaned: dict[str, dict[str, Any]] = {}
    for key, spec in raw.items():
        if not isinstance(spec, Mapping):
            raise SchemaError(f"feature {key!r} must be a mapping")
        cleaned[str(key)] = {
            "dtype": spec.get("dtype"),
            "shape": spec.get("shape"),
            "names": spec.get("names"),
        }
    return validate_features(cleaned)


__all__ = [
    "CODEBASE_VERSION",
    "DEFAULT_CHUNK_SIZE",
    "DEFAULT_DATA_FILE_SIZE_IN_MB",
    "DEFAULT_VIDEO_FILE_SIZE_IN_MB",
    "DEFAULT_FPS",
    "DEFAULT_DATA_PATH",
    "DEFAULT_VIDEO_PATH",
    "DEFAULT_EPISODES_PATH",
    "DEFAULT_TASKS_PATH",
    "INFO_PATH",
    "STATS_PATH",
    "EPISODES_DIR",
    "DATA_DIR",
    "STAT_KEYS",
    "DEFAULT_FEATURES",
    "SUPPORTED_NUMERIC_DTYPES",
    "SchemaError",
    "UnsupportedFeatureError",
    "FeatureSpec",
    "DatasetSchema",
    "build_schema",
    "validate_features",
    "features_from_info",
    "schema_arm_dof",
    "numpy_dtype",
    "is_scalar_feature",
    "canonical_state_names",
    "canonical_q_target_names",
    "canonical_action_names",
    "state_dim",
    "action_dim",
]
