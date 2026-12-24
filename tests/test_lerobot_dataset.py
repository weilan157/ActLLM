"""Tests for the LeRobot v3.0-aligned dataset layer (writer/reader/export/validate).

These tests are intentionally headless and fast: no Qt, no DexSuite scene, and
only tiny synthetic data.  The two generator tests import ``torch`` indirectly
through ``llm_robot.actions.flow_expert`` (the module is imported lazily).
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

pytestmark = pytest.mark.unit

from llm_robot.datasets.lerobot import (
    CODEBASE_VERSION,
    DEFAULT_DATA_FILE_SIZE_IN_MB,
    DEFAULT_VIDEO_FILE_SIZE_IN_MB,
    DatasetSchema,
    FeatureSpec,
    LeRobotDataset,
    LeRobotDatasetWriter,
    SchemaError,
    build_schema,
    canonical_action_names,
    canonical_q_target_names,
    canonical_state_names,
    closedness_to_gripper_action,
    conditions_from_frame,
    export_pairs,
    frame_from_parts,
    gripper_action_to_closedness,
    load_pairs,
    make_action,
    make_conditions,
    make_observation_state,
    make_q_target,
    split_action,
    split_observation_state,
    validate_dataset,
)
from llm_robot.datasets.lerobot.stats import aggregate_stats, compute_feature_stats


# --------------------------------------------------------------------------- helpers
def _random_episode(rng: np.random.Generator, arm_dof: int, length: int) -> dict[str, np.ndarray]:
    q = rng.normal(0.0, 0.5, size=(length, arm_dof)).astype(np.float32)
    qd = rng.normal(0.0, 0.2, size=(length, arm_dof)).astype(np.float32)
    gripper = rng.uniform(0.0, 1.0, size=length).astype(np.float32)
    q_target = rng.normal(0.0, 0.5, size=(length, arm_dof)).astype(np.float32)
    action = rng.normal(0.0, 0.5, size=(length, arm_dof + 1)).astype(np.float32)
    action[:, -1] = rng.uniform(0.0, 1.0, size=length).astype(np.float32)
    state = np.concatenate([q, qd, gripper[:, None]], axis=1).astype(np.float32)
    return {
        "observation.state": state,
        "observation.q_target": q_target,
        "action": action,
    }


def _write_toy(
    root: Path,
    *,
    arm_dof: int = 7,
    lengths: tuple[int, ...] = (4, 6),
    tasks: tuple[str, ...] = ("pick the cube", "place the cube"),
    fps: int = 20,
    robot_type: str = "dexsuite_franka_robotiq",
) -> Path:
    assert len(lengths) == len(tasks)
    rng = np.random.default_rng(12345)
    writer = LeRobotDatasetWriter(
        root, arm_dof=arm_dof, fps=fps, robot_type=robot_type, task=None
    )
    for length, task in zip(lengths, tasks):
        writer.add_episode(_random_episode(rng, arm_dof, length), task=task)
    writer.finalize()
    return root


def _data_path(root: Path) -> Path:
    return sorted((root / "data").glob("*/*.parquet"))[0]


def _episodes_path(root: Path) -> Path:
    return sorted((root / "meta" / "episodes").glob("*/*.parquet"))[0]


def _edit_parquet(path: Path, edit) -> None:
    df = pd.read_parquet(path)
    result = edit(df)
    df = df if result is None else result
    df.to_parquet(path, index=False)


def _edit_json(path: Path, edit) -> None:
    payload = json.loads(path.read_text(encoding="utf-8"))
    result = edit(payload)
    payload = payload if result is None else result
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


# --------------------------------------------------------------------------- fixtures
@pytest.fixture(scope="module")
def toy_root(tmp_path_factory) -> Path:
    root = tmp_path_factory.mktemp("toy_lerobot") / "dataset"
    return _write_toy(root)


@pytest.fixture()
def dataset_copy(toy_root: Path, tmp_path: Path) -> Path:
    destination = tmp_path / "dataset"
    shutil.copytree(toy_root, destination)
    return destination


# --------------------------------------------------------------------------- metadata
def test_metadata_matches_lerobot_v3_layout(toy_root: Path) -> None:
    root = toy_root
    expected_files = {
        "meta/info.json",
        "meta/stats.json",
        "meta/tasks.parquet",
        "meta/episodes/chunk-000/file-000.parquet",
        "data/chunk-000/file-000.parquet",
    }
    present = {path.relative_to(root).as_posix() for path in root.rglob("*") if path.is_file()}
    assert expected_files <= present

    info = json.loads((root / "meta" / "info.json").read_text(encoding="utf-8"))
    # Exact DatasetInfo field set for v3.0 (no v2.x total_videos/total_chunks).
    assert set(info) == {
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
    }
    assert "total_videos" not in info and "total_chunks" not in info
    assert info["codebase_version"] == CODEBASE_VERSION == "v3.0"
    assert info["fps"] == 20
    assert info["total_episodes"] == 2
    assert info["total_frames"] == 10
    assert info["total_tasks"] == 2
    assert info["chunks_size"] == 1000
    assert info["data_files_size_in_mb"] == DEFAULT_DATA_FILE_SIZE_IN_MB == 100
    assert info["video_files_size_in_mb"] == DEFAULT_VIDEO_FILE_SIZE_IN_MB == 200
    assert info["data_path"] == "data/chunk-{chunk_index:03d}/file-{file_index:03d}.parquet"
    assert info["video_path"] is None
    assert info["robot_type"] == "dexsuite_franka_robotiq"
    assert info["splits"] == {"train": "0:2"}

    features = info["features"]
    assert set(features) == {
        "observation.state",
        "observation.q_target",
        "action",
        "timestamp",
        "frame_index",
        "episode_index",
        "index",
        "task_index",
    }
    state = features["observation.state"]
    assert state["dtype"] == "float32"
    assert state["shape"] == [15]
    assert state["names"] == canonical_state_names(7)
    assert state["fps"] == 20
    assert features["observation.q_target"]["shape"] == [7]
    assert features["observation.q_target"]["names"] == canonical_q_target_names(7)
    assert features["action"]["shape"] == [8]
    assert features["action"]["names"] == canonical_action_names(7)
    assert features["timestamp"] == {
        "dtype": "float32",
        "shape": [1],
        "names": None,
        "fps": 20,
    }
    for key in ("frame_index", "episode_index", "index", "task_index"):
        assert features[key]["dtype"] == "int64"
        assert features[key]["shape"] == [1]
        assert features[key]["names"] is None

    # Data table: real Parquet with all feature columns and default columns.
    table = pq.read_table(root / "data" / "chunk-000" / "file-000.parquet")
    assert table.column_names == list(features)
    assert table.num_rows == 10
    assert pa.types.is_float32(table.schema.field("timestamp").type)
    assert pa.types.is_int64(table.schema.field("frame_index").type)
    state_type = table.schema.field("observation.state").type
    assert pa.types.is_list(state_type) or pa.types.is_fixed_size_list(state_type)
    # Re-read through pandas/pyarrow: default columns are scalar, vectors are lists.
    raw = table.to_pydict()
    assert raw["timestamp"][:4] == pytest.approx([0.0, 0.05, 0.1, 0.15])
    assert raw["frame_index"] == [0, 1, 2, 3, 0, 1, 2, 3, 4, 5]
    assert raw["episode_index"] == [0, 0, 0, 0, 1, 1, 1, 1, 1, 1]
    assert raw["index"] == list(range(10))
    assert raw["task_index"] == [0, 0, 0, 0, 1, 1, 1, 1, 1, 1]
    assert len(raw["observation.state"][0]) == 15
    assert len(raw["action"][0]) == 8

    # tasks.parquet: task string index + task_index column (v3 layout).
    tasks = pd.read_parquet(root / "meta" / "tasks.parquet")
    assert tasks.index.name == "task"
    assert list(tasks.index) == ["pick the cube", "place the cube"]
    assert tasks["task_index"].tolist() == [0, 1]
    assert str(tasks["task_index"].dtype) == "int64"

    # Episodes metadata: one row per episode, scalar offsets, tasks list and stats.
    episodes = pd.read_parquet(_episodes_path(root))
    for column in (
        "episode_index",
        "tasks",
        "length",
        "data/chunk_index",
        "data/file_index",
        "dataset_from_index",
        "dataset_to_index",
        "meta/episodes/chunk_index",
        "meta/episodes/file_index",
    ):
        assert column in episodes.columns
    assert episodes["episode_index"].tolist() == [0, 1]
    assert episodes["length"].tolist() == [4, 6]
    assert [list(x) for x in episodes["tasks"]] == [
        ["pick the cube"],
        ["place the cube"],
    ]
    assert episodes["data/chunk_index"].tolist() == [0, 0]
    assert episodes["data/file_index"].tolist() == [0, 0]
    assert episodes["dataset_from_index"].tolist() == [0, 4]
    assert episodes["dataset_to_index"].tolist() == [4, 10]
    assert episodes["meta/episodes/chunk_index"].tolist() == [0, 0]
    assert episodes["meta/episodes/file_index"].tolist() == [0, 0]
    for key in features:
        for stat in ("min", "max", "mean", "std", "count"):
            assert f"stats/{key}/{stat}" in episodes.columns
    assert list(episodes.loc[0, "stats/action/count"]) == [4]
    assert list(episodes.loc[1, "stats/action/count"]) == [6]
    assert len(episodes.loc[0, "stats/action/mean"]) == 8


def test_validate_accepts_clean_dataset(toy_root: Path) -> None:
    report = validate_dataset(toy_root)
    assert report.ok is True
    assert report.errors == []
    assert report.warnings == []
    assert report.total_episodes == 2
    assert report.total_frames == 10
    assert report.to_dict()["ok"] is True
    report.raise_for_errors()  # must not raise


# --------------------------------------------------------------------------- roundtrip
def test_writer_reader_roundtrip_arbitrary_dof(tmp_path: Path) -> None:
    arm_dof = 5
    lengths = (4, 1, 6)
    rng = np.random.default_rng(7)
    episodes = [_random_episode(rng, arm_dof, length) for length in lengths]
    root = tmp_path / "dataset"
    writer = LeRobotDatasetWriter(
        root, arm_dof=arm_dof, fps=20, robot_type="actllm_arm_5dof", task="track a target"
    )

    # 1) columnar frames
    assert writer.add_episode(episodes[0]) == 0
    # 2) row-wise frames (LeRobot add_frame style)
    rows = [
        {key: values[index] for key, values in episodes[1].items()}
        for index in range(lengths[1])
    ]
    assert writer.add_episode(rows) == 1
    # 3) columnar frames again
    assert writer.add_episode(episodes[2]) == 2
    assert writer.num_episodes == 3
    assert writer.total_frames == 11
    assert writer.finalize() == root
    assert writer.finalize() == root  # idempotent

    dataset = LeRobotDataset(root)
    assert len(dataset) == 11
    assert dataset.num_episodes == 3
    assert dataset.fps == 20
    assert dataset.robot_type == "actllm_arm_5dof"
    assert dataset.tasks == ["track a target"]
    assert dataset.features["observation.state"]["shape"] == (11,)
    assert dataset.features["action"]["shape"] == (6,)

    offsets = {0: 0, 1: 4, 2: 5}
    for episode_index, expected in enumerate(episodes):
        episode = dataset.get_episode(episode_index)
        assert episode.length == expected["observation.state"].shape[0]
        assert episode.task == "track a target"
        assert episode.tasks == ["track a target"]
        assert episode.dataset_from_index == offsets[episode_index]
        assert episode.dataset_to_index == offsets[episode_index] + episode.length
        for key, values in expected.items():
            assert np.array_equal(episode.data[key], values)
        assert episode.stats is not None
        assert int(episode.stats["action"]["count"][0]) == episode.length
        assert episode.metadata["data/chunk_index"] == 0
        assert episode.metadata["data/file_index"] == 0

    # Per-frame access: all features + "task", scalars as numpy scalars.
    for global_index in (0, 3, 4, 5, 10):
        if global_index < 4:
            episode_index, local = 0, global_index
        elif global_index == 4:
            episode_index, local = 1, 0
        else:
            episode_index, local = 2, global_index - 5
        item = dataset[global_index]
        for key in ("observation.state", "observation.q_target", "action"):
            assert np.array_equal(np.asarray(item[key]), episodes[episode_index][key][local])
        assert item["task"] == "track a target"
        assert int(item["index"]) == global_index
        assert int(item["episode_index"]) == episode_index
        assert int(item["frame_index"]) == local
        assert float(item["timestamp"]) == pytest.approx(local / 20.0)

    assert np.array_equal(np.asarray(dataset[-1]["action"]), episodes[2]["action"][-1])
    sliced = dataset[0:2]
    assert len(sliced) == 2
    assert int(sliced[0]["frame_index"]) == 0
    assert int(sliced[1]["frame_index"]) == 1

    with pytest.raises(IndexError):
        dataset[11]
    with pytest.raises(IndexError):
        dataset.get_episode(3)
    with pytest.raises(TypeError):
        dataset["0"]  # type: ignore[index]

    report = validate_dataset(root)
    assert report.ok, report.errors
    assert report.total_episodes == 3
    assert report.total_frames == 11


def test_reader_delta_timestamps_windows_and_episode_subset(tmp_path: Path) -> None:
    arm_dof = 3
    lengths = (3, 5, 2)
    rng = np.random.default_rng(99)
    episodes = [_random_episode(rng, arm_dof, length) for length in lengths]
    root = tmp_path / "dataset"
    writer = LeRobotDatasetWriter(root, arm_dof=arm_dof, fps=20, task="window test")
    for episode in episodes:
        writer.add_episode(episode)
    writer.finalize()

    starts = [0, 3, 4, 5]  # ep0 len 3 -> 0; ep1 len 5 -> 3,4,5; ep2 len 2 -> none
    dataset = LeRobotDataset(root)
    assert dataset.chunk_starts(3).tolist() == starts
    for start in starts:
        if start < 3:
            episode_index, local = 0, start
        else:
            episode_index, local = 1, start - 3
        window, pad = dataset.get_action_window(start, 3)
        assert window.shape == (3, arm_dof + 1)
        assert not pad.any()
        assert np.array_equal(window, episodes[episode_index]["action"][local : local + 3])

    # Last frame of ep0: future frames clamp and are flagged, never leak into ep1.
    window, pad = dataset.get_action_window(2, 3)
    assert pad.tolist() == [False, True, True]
    assert np.array_equal(window, np.repeat(episodes[0]["action"][2:3], 3, axis=0))

    # First frame of ep2 (global index 8): only 2 frames exist, third query clamps.
    window, pad = dataset.get_action_window(8, 3)
    assert pad.tolist() == [False, False, True]
    assert np.array_equal(
        window,
        np.stack(
            [
                episodes[2]["action"][0],
                episodes[2]["action"][1],
                episodes[2]["action"][1],
            ]
        ),
    )

    # LeRobot-style delta_timestamps reader.
    deltas = [0.0, 0.05, 0.10]
    delta_reader = LeRobotDataset(
        root,
        delta_timestamps={"action": deltas, "observation.state": deltas},
    )
    item = delta_reader[3]  # first frame of ep1
    assert item["action"].shape == (3, arm_dof + 1)
    assert item["observation.state"].shape == (3, 2 * arm_dof + 1)
    assert item["action_is_pad"].tolist() == [False, False, False]
    assert np.array_equal(item["action"], episodes[1]["action"][:3])
    assert np.array_equal(item["observation.state"], episodes[1]["observation.state"][:3])
    # Unrequested features remain at the current frame.
    assert int(item["frame_index"]) == 0

    padded = delta_reader[7]  # last frame of ep1 (ep1 spans global indices 3..7)
    assert padded["action_is_pad"].tolist() == [False, True, True]
    assert np.array_equal(padded["action"], np.repeat(episodes[1]["action"][-1:], 3, axis=0))

    # get_item supports ad-hoc delta windows and leaves the reader unchanged.
    ad_hoc = dataset.get_item(0, {"action": [0.0, 0.05]})
    assert ad_hoc["action"].shape == (2, arm_dof + 1)
    assert "action_is_pad" in ad_hoc
    assert "action_is_pad" not in dataset[0]

    with pytest.raises(ValueError, match="unknown feature"):
        LeRobotDataset(root, delta_timestamps={"nope": [0.0]})
    with pytest.raises(ValueError, match="multiple of"):
        LeRobotDataset(root, delta_timestamps={"action": [0.03]})
    with pytest.raises(ValueError, match="must not be empty"):
        LeRobotDataset(root, delta_timestamps={"action": []})
    with pytest.raises(ValueError, match="horizon"):
        dataset.get_action_window(0, 0)

    # Episode-filtered reader: positional index 0 is the first frame of ep1.
    subset = LeRobotDataset(root, episodes=[1])
    assert len(subset) == 5
    assert subset.num_episodes == 3  # metadata still describes the full dataset
    assert subset.episode_indices == [1]
    assert int(subset[0]["episode_index"]) == 1
    assert int(subset[0]["index"]) == 3
    assert subset.chunk_starts(3).tolist() == [3, 4, 5]
    with pytest.raises(ValueError, match="unknown episode"):
        LeRobotDataset(root, episodes=[42])


# --------------------------------------------------------------------------- stats
def test_stats_match_direct_computation(toy_root: Path) -> None:
    root = toy_root
    info = json.loads((root / "meta" / "info.json").read_text(encoding="utf-8"))
    features = info["features"]
    stats = json.loads((root / "meta" / "stats.json").read_text(encoding="utf-8"))
    data = pd.read_parquet(_data_path(root)).sort_values("index").reset_index(drop=True)
    assert int(info["total_frames"]) == len(data)
    assert set(stats) == set(features)

    expected_arrays: dict[str, np.ndarray] = {}
    for key, spec in features.items():
        if spec["shape"] == [1]:
            arr = np.asarray(data[key].tolist(), dtype=np.float64)
        else:
            arr = np.asarray(data[key].tolist(), dtype=np.float64)
            assert arr.shape[1:] == tuple(spec["shape"])
        expected_arrays[key] = arr
        expected = compute_feature_stats(arr)
        assert stats[key]["count"] == [len(data)]
        for stat in ("min", "max", "mean", "std"):
            np.testing.assert_allclose(
                np.asarray(stats[key][stat], dtype=np.float64),
                expected[stat],
                rtol=1e-5,
                atol=1e-6,
            )
        # Population std (ddof=0), as in LeRobot's compute_stats.
        np.testing.assert_allclose(
            np.asarray(stats[key]["std"], dtype=np.float64),
            arr.std(axis=0, ddof=0),
            rtol=1e-5,
            atol=1e-6,
        )

    # Global mean across unequal episode lengths must be length-weighted (4 vs 6).
    direct_action_mean = expected_arrays["action"].mean(axis=0)
    np.testing.assert_allclose(
        np.asarray(stats["action"]["mean"], dtype=np.float64), direct_action_mean, rtol=1e-6
    )

    # Per-episode stats stored in the episodes parquet must match each episode.
    episodes = pd.read_parquet(_episodes_path(root))
    for _, ep in episodes.iterrows():
        from_index = int(ep["dataset_from_index"])
        to_index = int(ep["dataset_to_index"])
        length = int(ep["length"])
        for key in features:
            episode_values = expected_arrays[key][from_index:to_index]
            if episode_values.ndim == 1:
                episode_values = episode_values.reshape(length, 1)
            expected = compute_feature_stats(episode_values)
            for stat in ("min", "max", "mean", "std"):
                np.testing.assert_allclose(
                    np.asarray(ep[f"stats/{key}/{stat}"], dtype=np.float64),
                    expected[stat],
                    rtol=1e-5,
                    atol=1e-6,
                )
            assert list(ep[f"stats/{key}/count"]) == [length]


def test_aggregate_stats_weights_unequal_episode_lengths() -> None:
    per_episode = [
        {"x": compute_feature_stats(np.asarray([[1.0, 10.0], [2.0, 20.0]]))},
        {"x": compute_feature_stats(np.asarray([[100.0, 1000.0]]))},
    ]
    aggregated = aggregate_stats(per_episode)
    all_values = np.asarray([[1.0, 10.0], [2.0, 20.0], [100.0, 1000.0]])
    expected = compute_feature_stats(all_values)
    for stat in ("min", "max", "mean", "std"):
        np.testing.assert_allclose(aggregated["x"][stat], expected[stat], rtol=1e-6, atol=1e-9)
    assert int(aggregated["x"]["count"][0]) == 3

    single = compute_feature_stats(np.asarray([[5.0, -1.0]]))
    assert single["std"].tolist() == [0.0, 0.0]
    assert single["count"].tolist() == [1]
    assert aggregate_stats([]) == {}
    with pytest.raises(ValueError):
        compute_feature_stats(np.zeros((0, 2)))


# --------------------------------------------------------------------------- validation negatives
def _mut_info_total_frames(root: Path) -> None:
    def edit(info):
        info["total_frames"] += 1

    _edit_json(root / "meta" / "info.json", edit)


def _mut_info_state_shape(root: Path) -> None:
    def edit(info):
        info["features"]["observation.state"]["shape"] = [10]

    _edit_json(root / "meta" / "info.json", edit)


def _mut_info_codebase_version(root: Path) -> None:
    def edit(info):
        info["codebase_version"] = "v2.1"

    _edit_json(root / "meta" / "info.json", edit)


def _mut_info_fps(root: Path) -> None:
    def edit(info):
        info["fps"] = 0

    _edit_json(root / "meta" / "info.json", edit)


def _mut_info_splits(root: Path) -> None:
    def edit(info):
        info["splits"] = {"train": "0:3"}

    _edit_json(root / "meta" / "info.json", edit)


def _mut_info_missing_splits(root: Path) -> None:
    def edit(info):
        del info["splits"]

    _edit_json(root / "meta" / "info.json", edit)


def _mut_data_timestamp(root: Path) -> None:
    _edit_parquet(_data_path(root), lambda df: df.__setitem__("timestamp", df["timestamp"].where(df.index != 1, 9.0)))


def _mut_data_index_gap(root: Path) -> None:
    def edit(df):
        df.loc[2, "index"] = 99

    _edit_parquet(_data_path(root), edit)


def _mut_data_episode_index(root: Path) -> None:
    def edit(df):
        df.loc[0, "episode_index"] = 99

    _edit_parquet(_data_path(root), edit)


def _mut_data_short_action(root: Path) -> None:
    def edit(df):
        df.at[0, "action"] = np.zeros(3, dtype=np.float32)

    _edit_parquet(_data_path(root), edit)


def _mut_data_drop_column(root: Path) -> None:
    _edit_parquet(_data_path(root), lambda df: df.drop(columns=["observation.q_target"]))


def _mut_data_delete_file(root: Path) -> None:
    _data_path(root).unlink()


def _mut_episodes_to_index(root: Path) -> None:
    def edit(df):
        df.loc[0, "dataset_to_index"] = 5

    _edit_parquet(_episodes_path(root), edit)


def _mut_episodes_duplicate(root: Path) -> None:
    def edit(df):
        df.loc[1, "episode_index"] = 0

    _edit_parquet(_episodes_path(root), edit)


def _mut_episodes_ghost_task(root: Path) -> None:
    path = _episodes_path(root)
    table = pq.read_table(path)
    tasks = table.column("tasks").to_pylist()
    tasks[0] = ["ghost"]
    table = table.set_column(
        table.schema.get_field_index("tasks"),
        "tasks",
        pa.array(tasks, type=pa.list_(pa.string())),
    )
    pq.write_table(table, path)


def _mut_episodes_self_locator(root: Path) -> None:
    def edit(df):
        df["meta/episodes/file_index"] = 1

    _edit_parquet(_episodes_path(root), edit)


def _mut_episodes_stats_mean(root: Path) -> None:
    def edit(df):
        df.at[0, "stats/action/mean"] = np.zeros(8, dtype=np.float64)

    _edit_parquet(_episodes_path(root), edit)


def _mut_stats_mean(root: Path) -> None:
    def edit(stats):
        stats["action"]["mean"][0] += 1.0

    _edit_json(root / "meta" / "stats.json", edit)


def _mut_stats_count(root: Path) -> None:
    def edit(stats):
        stats["action"]["count"] = [999]

    _edit_json(root / "meta" / "stats.json", edit)


def _mut_stats_drop_feature(root: Path) -> None:
    def edit(stats):
        del stats["observation.q_target"]

    _edit_json(root / "meta" / "stats.json", edit)


def _mut_stats_delete(root: Path) -> None:
    (root / "meta" / "stats.json").unlink()


def _mut_tasks_index(root: Path) -> None:
    def edit(df):
        df.loc[0, "task_index"] = 5

    _edit_parquet(root / "meta" / "tasks.parquet", edit)


def _mut_tasks_delete(root: Path) -> None:
    (root / "meta" / "tasks.parquet").unlink()


_NEGATIVE_CASES = [
    ("info_total_frames", _mut_info_total_frames, "total_frames"),
    ("info_state_shape", _mut_info_state_shape, "observation.state"),
    ("info_codebase_version", _mut_info_codebase_version, "codebase_version"),
    ("info_fps", _mut_info_fps, "fps"),
    ("info_splits", _mut_info_splits, "splits.train"),
    ("info_missing_splits", _mut_info_missing_splits, "missing required field 'splits'"),
    ("data_timestamp", _mut_data_timestamp, "timestamp"),
    ("data_index_gap", _mut_data_index_gap, "contiguous"),
    ("data_episode_index", _mut_data_episode_index, "missing from episodes metadata"),
    ("data_short_action", _mut_data_short_action, "feature 'action'"),
    ("data_drop_column", _mut_data_drop_column, "missing feature columns"),
    ("data_delete_file", _mut_data_delete_file, "no parquet files found"),
    ("episodes_to_index", _mut_episodes_to_index, "dataset_to_index"),
    ("episodes_duplicate", _mut_episodes_duplicate, "duplicate episode_index"),
    ("episodes_ghost_task", _mut_episodes_ghost_task, "not present in meta/tasks.parquet"),
    ("episodes_self_locator", _mut_episodes_self_locator, "self-locator"),
    ("episodes_stats_mean", _mut_episodes_stats_mean, "stats/action/mean"),
    ("stats_mean", _mut_stats_mean, "does not match the data"),
    ("stats_count", _mut_stats_count, "count"),
    ("stats_drop_feature", _mut_stats_drop_feature, "missing stats for features"),
    ("stats_delete", _mut_stats_delete, "stats.json"),
    ("tasks_index", _mut_tasks_index, "task_index"),
    ("tasks_delete", _mut_tasks_delete, "tasks.parquet"),
]


@pytest.mark.parametrize(
    "mutate,expected",
    [(mutate, expected) for _, mutate, expected in _NEGATIVE_CASES],
    ids=[name for name, _, _ in _NEGATIVE_CASES],
)
def test_validate_negative_cases(dataset_copy: Path, mutate, expected: str) -> None:
    mutate(dataset_copy)
    report = validate_dataset(dataset_copy)
    assert not report.ok
    assert report.errors
    text = "\n".join(report.errors)
    assert expected in text, f"expected {expected!r} in validation errors:\n{text}"
    with pytest.raises(Exception):
        report.raise_for_errors()

    # skip_stats mode still reports structural problems (only skip the stats-only cases).
    if expected not in {
        "does not match the data",
        "count",
        "missing stats for features",
        "stats.json",
        "stats/action/mean",
    }:
        structural = validate_dataset(dataset_copy, check_stats=False)
        assert not structural.ok


# --------------------------------------------------------------------------- writer errors
def test_writer_rejects_invalid_episodes(tmp_path: Path) -> None:
    writer = LeRobotDatasetWriter(tmp_path / "bad", arm_dof=3, fps=20, task="t")
    good = _random_episode(np.random.default_rng(0), 3, 3)

    with pytest.raises(ValueError, match="missing features"):
        writer.add_episode({key: value for key, value in good.items() if key != "action"})
    with pytest.raises(ValueError, match="unexpected features"):
        writer.add_episode({**good, "extra": np.zeros(3, dtype=np.float32)})
    with pytest.raises(ValueError, match="default columns"):
        writer.add_episode({**good, "timestamp": np.zeros(3, dtype=np.float32)})
    bad_action = {**good, "action": good["action"][:, :2]}
    with pytest.raises(ValueError, match="shape"):
        writer.add_episode(bad_action)
    with_nan = {key: value.copy() for key, value in good.items()}
    with_nan["action"][0, 0] = np.nan
    with pytest.raises(ValueError, match="NaN/Inf"):
        writer.add_episode(with_nan)
    with pytest.raises(ValueError, match="empty episode"):
        writer.add_episode([])
    rows = [
        {
            "observation.state": good["observation.state"][index],
            "observation.q_target": good["observation.q_target"][index],
            "action": good["action"][index][:2],
        }
        for index in range(3)
    ]
    with pytest.raises(ValueError, match="shape"):
        writer.add_episode(rows)
    with pytest.raises(ValueError, match="task"):
        LeRobotDatasetWriter(tmp_path / "notask", arm_dof=3, fps=20).add_episode(good)

    assert writer.num_episodes == 0
    with pytest.raises(ValueError, match="no episodes"):
        writer.finalize()
    writer.abort()


def test_writer_constructor_task_and_overwrite(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="arm_dof"):
        LeRobotDatasetWriter(tmp_path / "missing_arm")
    with pytest.raises(ValueError, match="chunks_size"):
        LeRobotDatasetWriter(tmp_path / "bad_chunks", arm_dof=3, fps=20, chunks_size=0)
    with pytest.raises(ValueError, match="either 'schema' or 'arm_dof'"):
        schema = build_schema(3, fps=20)
        LeRobotDatasetWriter(tmp_path / "both", arm_dof=3, schema=schema)

    good = _random_episode(np.random.default_rng(1), 3, 2)
    root = tmp_path / "overwrite"
    with LeRobotDatasetWriter(root, arm_dof=3, fps=20, task="first") as writer:
        writer.add_episode(good)
        writer.add_episode(good)
    assert validate_dataset(root).ok
    assert LeRobotDataset(root).tasks == ["first"]
    assert len(LeRobotDataset(root)) == 4

    with pytest.raises(FileExistsError):
        LeRobotDatasetWriter(root, arm_dof=3, fps=20, task="second")
    with LeRobotDatasetWriter(root, arm_dof=3, fps=20, task="second", overwrite=True) as writer:
        writer.add_episode(good)
    assert LeRobotDataset(root).tasks == ["second"]
    assert len(LeRobotDataset(root)) == 2
    assert validate_dataset(root).ok

    # add_episode after finalize must fail, finalize is idempotent.
    writer = LeRobotDatasetWriter(tmp_path / "finalized", arm_dof=3, fps=20, task="t")
    writer.add_episode(good)
    path = writer.finalize()
    assert path == tmp_path / "finalized"
    assert writer.finalize() == path
    with pytest.raises(RuntimeError, match="finalized"):
        writer.add_episode(good)

    # failing context manager aborts without final metadata.
    aborted_root = tmp_path / "aborted"
    with pytest.raises(RuntimeError):
        with LeRobotDatasetWriter(aborted_root, arm_dof=3, fps=20, task="x") as writer:
            writer.add_episode(good)
            raise RuntimeError("boom")
    assert not (aborted_root / "meta" / "tasks.parquet").exists()
    assert not validate_dataset(aborted_root).ok


def test_writer_rolls_data_files_and_chunk_directories(tmp_path: Path) -> None:
    """Small files/chunks force v3-style rollover; reader and validator still work."""
    arm_dof = 2
    length = 100
    num_episodes = 160  # ~1.2 MB uncompressed payload -> at least two 1 MB files
    rng = np.random.default_rng(2024)
    root = tmp_path / "multi"
    writer = LeRobotDatasetWriter(
        root,
        arm_dof=arm_dof,
        fps=20,
        robot_type="actllm_arm_2dof",
        task="multi-file",
        chunks_size=1,
        data_files_size_in_mb=1,
    )
    last_episode = None
    for _ in range(num_episodes):
        episode = _random_episode(rng, arm_dof, length)
        writer.add_episode(episode)
        last_episode = episode
    writer.finalize()

    data_files = sorted((root / "data").glob("*/*.parquet"))
    assert len(data_files) >= 2
    assert len({path.parent.name for path in data_files}) >= 2  # chunks_size=1 -> new chunk per file
    episodes = pd.read_parquet(_episodes_path(root))
    assert episodes["data/chunk_index"].nunique() >= 2
    info = json.loads((root / "meta" / "info.json").read_text(encoding="utf-8"))
    assert info["chunks_size"] == 1
    assert info["data_files_size_in_mb"] == 1
    assert "total_chunks" not in info

    dataset = LeRobotDataset(root)
    assert len(dataset) == num_episodes * length
    assert dataset.num_episodes == num_episodes
    last = dataset.get_episode(num_episodes - 1)
    assert last.length == length
    assert np.array_equal(last.data["action"], last_episode["action"])
    assert int(dataset[-1]["episode_index"]) == num_episodes - 1
    assert len(dataset.chunk_starts(length)) == num_episodes

    report = validate_dataset(root)
    assert report.ok, report.errors[:5]
    assert report.total_episodes == num_episodes
    assert report.total_frames == num_episodes * length


# --------------------------------------------------------------------------- adapter
def test_canonical_schema_and_adapter_helpers() -> None:
    schema = build_schema(7, fps=20, robot_type="dexsuite_franka_robotiq")
    assert schema.arm_dof == 7
    assert schema.state_dim() == 15
    assert schema.action_dim() == 8
    assert list(schema.features) == [
        "observation.state",
        "observation.q_target",
        "action",
        "timestamp",
        "frame_index",
        "episode_index",
        "index",
        "task_index",
    ]
    assert list(schema.features["observation.state"]["names"]) == canonical_state_names(7)
    assert list(schema.features["observation.q_target"]["names"]) == canonical_q_target_names(7)
    assert list(schema.features["action"]["names"]) == canonical_action_names(7)
    info_features = schema.to_info_features()
    assert info_features["observation.state"]["shape"] == [15]
    assert info_features["observation.state"]["fps"] == 20
    assert info_features["timestamp"]["names"] is None

    no_target = build_schema(3, fps=10, include_q_target=False)
    assert "observation.q_target" not in no_target.features
    assert no_target.features["action"]["shape"] == (4,)

    extra = build_schema(
        3,
        fps=20,
        extra_features={"observation.tcp": FeatureSpec("float32", (3,), ("x", "y", "z"))},
    )
    assert extra.features["observation.tcp"]["names"] == ("x", "y", "z")
    assert extra.features["observation.tcp"]["shape"] == (3,)
    with pytest.raises(SchemaError, match="collides"):
        build_schema(3, extra_features={"action": FeatureSpec("float32", (4,))})
    with pytest.raises(SchemaError):
        build_schema(0)
    with pytest.raises(SchemaError):
        build_schema(3, fps=0)
    with pytest.raises(SchemaError):
        build_schema(3, extra_features={"observation.bad": FeatureSpec("float32", (2,), ("only_one",))})

    arm_dof = 7
    q = np.linspace(-1.0, 1.0, arm_dof).astype(np.float64)
    qd = np.linspace(-0.5, 0.5, arm_dof).astype(np.float64)
    q_target = q + 0.2
    state = make_observation_state(q, qd, 0.25)
    assert state.shape == (15,)
    assert state.dtype == np.float32
    q2, qd2, gripper2 = split_observation_state(state, arm_dof)
    np.testing.assert_allclose(q2, q, atol=1e-6)
    np.testing.assert_allclose(qd2, qd, atol=1e-6)
    assert gripper2 == pytest.approx(0.25, abs=1e-6)

    action = make_action(q_target, 0.75)
    assert action.shape == (8,)
    target2, gripper_target2 = split_action(action, arm_dof)
    np.testing.assert_allclose(target2, q_target, atol=1e-6)
    assert gripper_target2 == pytest.approx(0.75, abs=1e-6)

    condition = make_conditions(q, qd, q_target)
    expected_condition = np.concatenate([q / 2.6, qd / 4.0, q_target / 2.6]).astype(np.float32)
    np.testing.assert_allclose(condition, expected_condition, atol=1e-7)
    np.testing.assert_allclose(
        conditions_from_frame(state, make_q_target(q_target), arm_dof),
        expected_condition,
        atol=1e-6,
    )
    np.testing.assert_allclose(closedness_to_gripper_action(np.asarray([0.0, 0.25, 1.0])), [-1.0, -0.5, 1.0])
    np.testing.assert_allclose(
        gripper_action_to_closedness(np.asarray([-1.0, 0.0, 1.0])), [0.0, 0.5, 1.0]
    )
    frame = frame_from_parts(
        q=q,
        qd=qd,
        q_target=q_target,
        joint_target=q_target,
        gripper_closedness=0.25,
        gripper_target=0.75,
    )
    assert set(frame) == {"observation.state", "observation.q_target", "action"}
    assert frame["action"].shape == (8,)
    assert frame["action"][-1] == pytest.approx(0.75)


def test_validate_negative_case_message_is_actionable(dataset_copy: Path) -> None:
    _mut_episodes_stats_mean(dataset_copy)
    report = validate_dataset(dataset_copy)
    assert not report.ok
    text = "\n".join(report.errors)
    assert "episode 0" in text and "stats/action/mean" in text
    payload = report.to_dict()
    assert payload["ok"] is False
    assert payload["errors"] == report.errors


# --------------------------------------------------------------------------- export_pairs
def test_export_pairs_from_arrays_roundtrip(tmp_path: Path) -> None:
    rng = np.random.default_rng(5)
    arm_dof = 4
    num_pairs, horizon = 3, 5
    conditions = rng.normal(0.0, 0.2, size=(num_pairs, 3 * arm_dof)).astype(np.float32)
    chunks = rng.normal(0.0, 0.3, size=(num_pairs, horizon, arm_dof)).astype(np.float32)
    out = tmp_path / "pairs"
    returned = export_pairs(
        out,
        conditions=conditions,
        chunks=chunks,
        fps=10,
        robot_type="manual4",
        task="synthetic: array pairs",
        chunk_horizon=horizon,
    )
    assert returned == out

    info = json.loads((out / "meta" / "info.json").read_text(encoding="utf-8"))
    assert info["fps"] == 10
    assert info["robot_type"] == "manual4"
    assert info["total_episodes"] == num_pairs
    assert info["total_frames"] == num_pairs * horizon
    assert info["features"]["observation.state"]["shape"] == [2 * arm_dof + 1]
    assert info["features"]["observation.q_target"]["shape"] == [arm_dof]
    assert info["features"]["action"]["shape"] == [arm_dof + 1]

    dataset = LeRobotDataset(out)
    assert len(dataset) == num_pairs * horizon
    recovered = load_pairs(dataset)
    assert recovered["conditions"].shape == conditions.shape
    assert recovered["chunks"].shape == chunks.shape
    assert recovered["chunks"].dtype == np.float32
    assert np.array_equal(recovered["chunks"], chunks)
    np.testing.assert_allclose(recovered["conditions"], conditions, atol=1e-6, rtol=0)
    assert dataset.tasks == ["synthetic: array pairs"]

    for index in range(num_pairs):
        episode = dataset.get_episode(index)
        assert episode.length == horizon
        assert np.array_equal(episode.data["action"][:, :arm_dof], chunks[index])
        assert np.all(episode.data["action"][:, arm_dof] == 0.0)
        assert np.all(episode.data["observation.q_target"] == episode.data["observation.q_target"][0])
        assert episode.data["timestamp"].tolist() == pytest.approx(
            [step / 10.0 for step in range(horizon)]
        )
        # q_target is the last condition block, in rad.
        np.testing.assert_allclose(
            episode.data["observation.q_target"][0],
            conditions[index, 2 * arm_dof : 3 * arm_dof] * 2.6,
            atol=1e-5,
        )
        # State at frame 0 returns the original condition.
        state0 = episode.data["observation.state"][0]
        np.testing.assert_allclose(state0[:arm_dof], conditions[index, :arm_dof] * 2.6, atol=1e-5)
        np.testing.assert_allclose(
            state0[arm_dof : 2 * arm_dof], conditions[index, arm_dof : 2 * arm_dof] * 4.0, atol=1e-5
        )
        assert state0[-1] == 0.0
        if horizon > 1:
            # State at frame k >= 1 is the previous step's joint target.
            np.testing.assert_allclose(
                episode.data["observation.state"][1:, :arm_dof], chunks[index, :-1], atol=1e-6
            )

    # K-step absolute action window via delta timestamps.
    deltas = [step / 10.0 for step in range(horizon)]
    windowed = LeRobotDataset(out, delta_timestamps={"action": deltas})
    for index in range(num_pairs):
        item = windowed[index * horizon]
        assert item["action"].shape == (horizon, arm_dof + 1)
        assert not item["action_is_pad"].any()
        assert np.array_equal(item["action"][:, :arm_dof], chunks[index])
    # Boundary window clamps inside the episode and flags padding.
    boundary = windowed[horizon - 1]
    assert boundary["action_is_pad"].tolist() == [False] + [True] * (horizon - 1)
    repeated_action = np.repeat(
        np.concatenate([chunks[0][-1:], np.zeros((1, 1), dtype=np.float32)], axis=1),
        horizon,
        axis=0,
    )
    assert np.array_equal(
        boundary["action"],
        repeated_action,
    )
    assert dataset.chunk_starts(horizon).tolist() == [i * horizon for i in range(num_pairs)]
    assert validate_dataset(out).ok


def test_export_pairs_reach_generator_d3(tmp_path: Path) -> None:
    from llm_robot.actions.flow_expert import generate_reach_dataset
    from llm_robot.robot.sim_arm import SimArm

    out = tmp_path / "reach"
    horizon = 4
    export_pairs(
        out,
        generator="reach",
        num_pairs=4,
        seed=3,
        chunk_horizon=horizon,
        chunk_dt=0.05,
        robot_type="actllm_planar3",
        task="synthetic: reach a sampled joint target",
    )
    expected = generate_reach_dataset(
        SimArm(), num_pairs=4, seed=3, chunk_horizon=horizon, chunk_dt=0.05
    )

    dataset = LeRobotDataset(out)
    assert dataset.info["robot_type"] == "actllm_planar3"
    assert dataset.info["fps"] == 20
    assert len(dataset) == 4 * horizon
    recovered = load_pairs(dataset)
    assert recovered["conditions"].shape == (4, 9)
    assert recovered["chunks"].shape == (4, horizon, 3)
    assert np.array_equal(recovered["chunks"], expected["chunks"])
    np.testing.assert_allclose(
        recovered["conditions"], expected["conditions"], atol=1e-6, rtol=0
    )

    for index in range(4):
        episode = dataset.get_episode(index)
        assert episode.length == horizon
        assert np.array_equal(episode.data["action"][:, :3], expected["chunks"][index])
        assert np.all(episode.data["action"][:, 3] == 0.0)

    deltas = [step / 20.0 for step in range(horizon)]
    windowed = LeRobotDataset(out, delta_timestamps={"action": deltas})
    for index in range(4):
        item = windowed[index * horizon]
        assert item["action"].shape == (horizon, 4)
        assert not item["action_is_pad"].any()
        assert np.array_equal(item["action"][:, :3], expected["chunks"][index])
    report = validate_dataset(out)
    assert report.ok, report.errors


def test_export_pairs_joint_generator_d7(tmp_path: Path) -> None:
    from llm_robot.actions.flow_expert import generate_joint_dataset

    out = tmp_path / "joint7"
    horizon = 4
    low = np.full(7, -2.8)
    high = np.full(7, 2.8)
    export_pairs(
        out,
        generator="joint",
        joint_dim=7,
        joint_low=low,
        joint_high=high,
        num_pairs=4,
        seed=2,
        chunk_horizon=horizon,
        chunk_dt=0.05,
        robot_type="dexsuite_franka_robotiq",
    )
    expected = generate_joint_dataset(
        7,
        low,
        high,
        num_pairs=4,
        seed=2,
        chunk_horizon=horizon,
        chunk_dt=0.05,
        control_dt=0.01,
    )

    dataset = LeRobotDataset(out)
    assert dataset.info["robot_type"] == "dexsuite_franka_robotiq"
    assert dataset.info["total_episodes"] == 4
    assert dataset.features["observation.state"]["shape"] == (15,)
    assert dataset.features["observation.q_target"]["shape"] == (7,)
    assert dataset.features["action"]["shape"] == (8,)
    recovered = load_pairs(dataset)
    assert recovered["conditions"].shape == (4, 21)
    assert recovered["chunks"].shape == (4, horizon, 7)
    assert np.array_equal(recovered["chunks"], expected["chunks"])
    np.testing.assert_allclose(
        recovered["conditions"], expected["conditions"], atol=1e-6, rtol=0
    )
    for index in range(4):
        episode = dataset.get_episode(index)
        assert np.array_equal(episode.data["action"][:, :7], expected["chunks"][index])
        assert episode.data["observation.state"].shape == (horizon, 15)
        assert episode.data["observation.q_target"].shape == (horizon, 7)
    deltas = [step / 20.0 for step in range(horizon)]
    windowed = LeRobotDataset(out, delta_timestamps={"action": deltas})
    for index in range(4):
        item = windowed[index * horizon]
        assert item["action"].shape == (horizon, 8)
        assert np.array_equal(item["action"][:, :7], expected["chunks"][index])
    report = validate_dataset(out)
    assert report.ok, report.errors


@pytest.mark.parametrize(
    "kwargs,error",
    [
        ({"conditions": np.zeros((2, 9), np.float32)}, "both 'conditions' and 'chunks'"),
        ({"conditions": np.zeros((2, 9), np.float32), "chunks": np.zeros((2, 4, 3), np.float32), "generator": "reach"}, "not both"),
        ({}, "requires conditions/chunks or generator"),
        ({"generator": "nope"}, "unknown generator"),
        ({"generator": "joint", "num_pairs": 1}, "requires joint_dim"),
        (
            {
                "conditions": np.zeros((2, 9), np.float32),
                "chunks": np.zeros((2, 4, 3), np.float32),
                "chunk_horizon": 5,
            },
            "chunk_horizon",
        ),
        (
            {
                "conditions": np.zeros((2, 9), np.float32),
                "chunks": np.zeros((2, 4, 3), np.float32),
                "fps": 20,
                "chunk_dt": 0.04,
            },
            "inconsistent",
        ),
        (
            {"conditions": np.zeros((2, 8), np.float32), "chunks": np.zeros((2, 4, 3), np.float32)},
            "3\\*D",
        ),
        (
            {"conditions": np.zeros((2, 9), np.float32), "chunks": np.zeros((4, 3), np.float32)},
            "3-D",
        ),
        (
            {"conditions": np.zeros((0, 9), np.float32), "chunks": np.zeros((0, 4, 3), np.float32)},
            "empty",
        ),
    ],
)
def test_export_pairs_rejects_invalid_inputs(tmp_path: Path, kwargs: dict, error: str) -> None:
    with pytest.raises(ValueError, match=error):
        export_pairs(tmp_path / "should_not_exist", **kwargs)
    assert not (tmp_path / "should_not_exist").exists()
