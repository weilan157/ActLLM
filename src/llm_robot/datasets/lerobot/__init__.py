"""LeRobot v3.0-aligned dataset read/write/export layer for ActLLM.

Main entry points::

    from llm_robot.datasets.lerobot import (
        LeRobotDatasetWriter, LeRobotDataset, validate_dataset,
        export_pairs, load_pairs, build_schema,
    )

Canonical mapping (``D = arm_dof``)::

    observation.state    (2D+1,) = [q, qd, gripper.closedness]
    observation.q_target (D,)    = joint target (rad), optional
    action               (D+1,)  = [joint target, gripper.closedness]  (absolute)

The writer emits real Parquet v3.0 files (``meta/info.json``,
``meta/stats.json``, ``meta/tasks.parquet``,
``meta/episodes/chunk-000/file-000.parquet``,
``data/chunk-000/file-000.parquet``) and only depends on numpy, pandas and
pyarrow -- not on HuggingFace ``datasets`` or ``lerobot``.
"""

from __future__ import annotations

from .adapter import (
    POSITION_SCALE,
    VELOCITY_SCALE,
    AdapterError,
    closedness_to_gripper_action,
    conditions_from_frame,
    frame_from_parts,
    gripper_action_to_closedness,
    make_action,
    make_conditions,
    make_observation_state,
    make_q_target,
    split_action,
    split_observation_state,
)
from .export import export_pairs, load_pairs
from .multimodal import (
    MULTIMODAL_DIR,
    MultimodalDatasetStore,
    MultimodalEpisode,
    MultimodalStoreError,
    build_multimodal_schema,
    multimodal_extra_features,
)
from .reader import DatasetReadError, Episode, LeRobotDataset
from .recording import RecordedDemo, TrajectoryRecorder, record_demo_episode
from .schema import (
    CODEBASE_VERSION,
    DEFAULT_CHUNK_SIZE,
    DEFAULT_DATA_FILE_SIZE_IN_MB,
    DEFAULT_FEATURES,
    DEFAULT_FPS,
    DEFAULT_VIDEO_FILE_SIZE_IN_MB,
    STAT_KEYS,
    DatasetSchema,
    FeatureSpec,
    SchemaError,
    UnsupportedFeatureError,
    build_schema,
    canonical_action_names,
    canonical_q_target_names,
    canonical_state_names,
    features_from_info,
    schema_arm_dof,
    validate_features,
)
from .stats import aggregate_stats, compute_episode_stats, compute_feature_stats, stats_to_jsonable
from .validate import DatasetValidationError, ValidationReport, validate_dataset
from .writer import LeRobotDatasetWriter

__all__ = [
    "CODEBASE_VERSION",
    "DEFAULT_CHUNK_SIZE",
    "DEFAULT_DATA_FILE_SIZE_IN_MB",
    "DEFAULT_FEATURES",
    "DEFAULT_FPS",
    "DEFAULT_VIDEO_FILE_SIZE_IN_MB",
    "STAT_KEYS",
    "POSITION_SCALE",
    "VELOCITY_SCALE",
    "DatasetSchema",
    "FeatureSpec",
    "SchemaError",
    "UnsupportedFeatureError",
    "AdapterError",
    "build_schema",
    "validate_features",
    "features_from_info",
    "schema_arm_dof",
    "canonical_state_names",
    "canonical_q_target_names",
    "canonical_action_names",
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
    "compute_feature_stats",
    "compute_episode_stats",
    "aggregate_stats",
    "stats_to_jsonable",
    "LeRobotDatasetWriter",
    "LeRobotDataset",
    "Episode",
    "DatasetReadError",
    "ValidationReport",
    "DatasetValidationError",
    "validate_dataset",
    "export_pairs",
    "load_pairs",
    "TrajectoryRecorder",
    "RecordedDemo",
    "record_demo_episode",
    "MULTIMODAL_DIR",
    "MultimodalDatasetStore",
    "MultimodalEpisode",
    "MultimodalStoreError",
    "build_multimodal_schema",
    "multimodal_extra_features",
]
