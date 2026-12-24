"""Trajectory recording seam: executor transitions -> canonical LeRobot rows."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

pytestmark = pytest.mark.unit

from llm_robot.datasets.lerobot import (
    LeRobotDataset,
    LeRobotDatasetWriter,
    TrajectoryRecorder,
    validate_dataset,
)


def _obs(i: int, dof: int = 7) -> SimpleNamespace:
    q = np.linspace(-0.1, 0.1, dof, dtype=np.float64) + 0.01 * i
    qd = np.full(dof, 0.25 * i, dtype=np.float64)
    return SimpleNamespace(q=q, qd=qd, gripper=0.1 * i, tcp=np.zeros(3), time=0.05 * i)


def test_recorder_writes_canonical_state_target_and_action(tmp_path) -> None:
    root = tmp_path / "recorded"
    dof = 7
    writer = LeRobotDatasetWriter(
        root,
        arm_dof=dof,
        fps=20,
        robot_type="dexsuite_franka_robotiq",
        task="move to target",
        include_q_target=True,
    )
    recorder = TrajectoryRecorder(writer=writer, arm_dof=dof, task="move to target")
    targets = []
    actions = []
    for i in range(3):
        q_target = np.full(dof, 0.25 + 0.01 * i, dtype=np.float64)
        action = np.concatenate([np.full(dof, 0.20 + 0.01 * i), [0.15 + 0.1 * i]]).astype(np.float32)
        targets.append(q_target.astype(np.float32))
        actions.append(action)
        recorder.on_transition(
            _obs(i, dof),
            {"action": action, "q_target": q_target, "phase": "move"},
        )

    assert len(recorder.frames) == 3
    episode_index = recorder.finish()
    assert episode_index == 0
    writer.finalize()

    report = validate_dataset(root)
    assert report.ok, report.errors
    assert report.total_episodes == 1
    assert report.total_frames == 3

    dataset = LeRobotDataset(root)
    assert len(dataset) == 3
    assert dataset.info["codebase_version"] == "v3.0"
    assert dataset.info["fps"] == 20
    assert dataset.info["robot_type"] == "dexsuite_franka_robotiq"
    frame = dataset[0]
    state = frame["observation.state"]
    assert state.shape == (2 * dof + 1,)
    np.testing.assert_allclose(state[:dof], _obs(0, dof).q, atol=1e-6)
    np.testing.assert_allclose(state[dof : 2 * dof], _obs(0, dof).qd, atol=1e-6)
    assert float(state[-1]) == pytest.approx(0.0)
    np.testing.assert_allclose(frame["observation.q_target"], targets[0], atol=1e-6)
    np.testing.assert_allclose(frame["action"], actions[0], atol=1e-6)
    assert float(frame["action"][-1]) == pytest.approx(0.15, abs=1e-6)

    window, pad = dataset.get_action_window(0, 3)
    assert window.shape == (3, dof + 1)
    assert not pad.any()
    np.testing.assert_allclose(window, np.stack(actions), atol=1e-6)
    dataset.close()


def test_recorder_rejects_empty_and_bad_action(tmp_path) -> None:
    writer = LeRobotDatasetWriter(tmp_path / "empty", arm_dof=3, task="t")
    recorder = TrajectoryRecorder(writer=writer, arm_dof=3, task="t")
    with pytest.raises(ValueError, match="no transitions"):
        recorder.finish()

    obs = SimpleNamespace(q=np.zeros(3), qd=np.zeros(3), gripper=0.0)
    with pytest.raises(ValueError, match="canonical action"):
        recorder.on_transition(obs, {"action": np.zeros(2), "q_target": np.zeros(3)})
    writer.abort()


def test_record_demo_episode_metadata_defaults() -> None:
    """The recording helper stays importable without loading DexSuite/torch."""
    import inspect

    from llm_robot.datasets.lerobot import record_demo_episode

    signature = inspect.signature(record_demo_episode)
    assert signature.parameters["env_name"].default == "reach"
    assert signature.parameters["manipulator"].default == "franka"
    assert signature.parameters["gripper"].default == "robotiq"
    assert signature.parameters["mode"].default == "offline"
    assert signature.parameters["fps"].default == 20
