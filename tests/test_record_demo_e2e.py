"""Real `llm-robot record-demo` entrypoint -> LeRobot v3 dataset e2e.

Uses a clean subprocess so no earlier main-thread Genesis scene interferes with
the worker-owned desktop path.  The produced Parquet dataset is re-read
independently and validated, aligning with the "verify the world" standard.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from llm_robot.datasets.lerobot import LeRobotDataset, validate_dataset

pytestmark = [pytest.mark.integration, pytest.mark.e2e]

ROOT = Path(__file__).resolve().parents[1]


def _cli_path() -> Path:
    exe = Path(sys.executable).with_name("llm-robot.exe" if os.name == "nt" else "llm-robot")
    if not exe.exists():
        pytest.skip(f"installed console entrypoint not found: {exe}")
    return exe


def test_record_demo_cli_writes_valid_lerobot_episode(tmp_path: Path) -> None:
    out = tmp_path / "recorded_reach"
    instruction = "move to (0.40, 0.10, 0.35)"
    env = os.environ.copy()
    env["PYTHONUTF8"] = "1"
    env["PYTHONIOENCODING"] = "utf-8"
    env["LLM_ROBOT_OFFLINE"] = "1"
    proc = subprocess.run(
        [
            str(_cli_path()),
            "record-demo",
            "--out",
            str(out),
            "--instruction",
            instruction,
            "--env",
            "reach",
            "--manipulator",
            "franka",
            "--gripper",
            "robotiq",
            "--mode",
            "offline",
            "--overwrite",
        ],
        cwd=str(ROOT),
        env=env,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=300,
    )
    assert proc.returncode == 0, (
        "record-demo CLI failed\n"
        f"STDOUT:\n{proc.stdout[-4000:]}\nSTDERR:\n{proc.stderr[-6000:]}"
    )
    # Re-open the generated Parquet files independently of the CLI process.
    info = json.loads((out / "meta" / "info.json").read_text(encoding="utf-8"))
    assert info["codebase_version"] == "v3.0"
    assert info["fps"] == 20
    assert info["robot_type"] == "dexsuite_franka_robotiq"
    assert info["total_episodes"] == 1
    assert info["total_frames"] > 2
    dataset = LeRobotDataset(out)
    try:
        assert dataset.num_episodes == 1
        assert len(dataset) == info["total_frames"]
        assert list(dataset.tasks) == [instruction]

        frames = [dataset[i] for i in range(len(dataset))]
        states = np.stack([frame["observation.state"] for frame in frames])
        targets = np.stack([frame["observation.q_target"] for frame in frames])
        actions = np.stack([frame["action"] for frame in frames])
        assert states.shape == (len(dataset), 15)
        assert targets.shape == (len(dataset), 7)
        assert actions.shape == (len(dataset), 8)
        assert np.isfinite(states).all() and np.isfinite(actions).all()
        assert float(states[:, -1].min()) >= 0.0
        assert float(states[:, -1].max()) <= 1.0
        assert float(actions[:, -1].min()) >= 0.0
        assert float(actions[:, -1].max()) <= 1.0
        # A live trajectory must actually move, not just repeat constant rows.
        assert float(np.max(np.abs(actions[-1, :7] - actions[0, :7]))) > 0.02
        timestamps = np.array([float(frame["timestamp"]) for frame in frames])
        np.testing.assert_allclose(np.diff(timestamps), 0.05, atol=1e-5)
        assert np.allclose(np.diff(targets, axis=0), 0.0, atol=1e-6), "fixed-coordinate target should be constant"
    finally:
        dataset.close()
    report = validate_dataset(out)
    assert report.ok, report.errors
