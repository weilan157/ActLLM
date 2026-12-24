"""Real console-entrypoint e2e tests (keyless, external-world assertions).

These follow XR Harness's "test the real entry path" and "verify the world, not
the self-report" rules: invoke the installed ``llm-robot`` executable, then
independently re-read the produced Parquet/JSON files instead of trusting the
command's own success message.  Non-zero exits are asserted for corrupt input.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from llm_robot.datasets.lerobot import LeRobotDataset, validate_dataset

pytestmark = pytest.mark.e2e

ROOT = Path(__file__).resolve().parents[1]


def _cli_path() -> Path:
    exe = Path(sys.executable).with_name("llm-robot.exe" if os.name == "nt" else "llm-robot")
    if not exe.exists():
        pytest.skip(f"installed console entrypoint not found: {exe}")
    return exe


def _env() -> dict[str, str]:
    env = os.environ.copy()
    env["PYTHONUTF8"] = "1"
    env["PYTHONIOENCODING"] = "utf-8"
    env["LLM_ROBOT_OFFLINE"] = "1"
    return env


def _run(args: list[str], *, cwd: Path = ROOT, timeout: int = 120) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [str(_cli_path()), *args],
        cwd=str(cwd),
        env=_env(),
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=timeout,
    )


def test_console_help_lists_original_and_dataset_commands() -> None:
    proc = _run(["--help"])
    assert proc.returncode == 0, proc.stderr
    for command in ("train-expert", "test-api", "run-suite", "run", "agent-run", "report", "rde", "demo", "dataset", "record-demo"):
        assert command in proc.stdout, f"missing command in real --help output: {command}"


def test_dataset_cli_export_inspect_validate_and_corruption_rejection(tmp_path: Path) -> None:
    out = tmp_path / "lerobot" / "reach"
    export = _run(
        [
            "dataset",
            "export",
            "--out",
            str(out),
            "--generator",
            "reach",
            "--num-pairs",
            "4",
            "--seed",
            "3",
            "--chunk-horizon",
            "4",
            "--overwrite",
        ]
    )
    assert export.returncode == 0, f"STDOUT:\n{export.stdout}\nSTDERR:\n{export.stderr}"

    # Independently read the produced files; do not trust stdout alone.
    info = json.loads((out / "meta" / "info.json").read_text(encoding="utf-8"))
    assert info["codebase_version"] == "v3.0"
    assert info["total_episodes"] == 4
    assert info["total_frames"] == 16
    assert (out / "meta" / "tasks.parquet").is_file()
    assert (out / "meta" / "episodes" / "chunk-000" / "file-000.parquet").is_file()
    assert (out / "data" / "chunk-000" / "file-000.parquet").is_file()

    dataset = LeRobotDataset(out)
    try:
        assert dataset.num_episodes == 4
        assert len(dataset) == 16
        assert dataset[0]["observation.state"].shape == (7,)
        assert dataset[0]["observation.q_target"].shape == (3,)
        assert dataset[0]["action"].shape == (4,)
        window, pad = dataset.get_action_window(0, 4)
        assert window.shape == (4, 4) and not pad.any()
    finally:
        dataset.close()
    report = validate_dataset(out)
    assert report.ok, report.errors

    inspect = _run(["dataset", "inspect", str(out)])
    assert inspect.returncode == 0, inspect.stderr
    inspected = json.loads(inspect.stdout)
    assert inspected["codebase_version"] == "v3.0"
    assert inspected["episodes"] == 4 and inspected["frames"] == 16
    assert "observation.state" in inspected["features"]

    validate = _run(["dataset", "validate", str(out)])
    assert validate.returncode == 0, validate.stderr
    assert json.loads(validate.stdout)["ok"] is True

    # Negative control: corrupt the independent metadata copy; validator must fail.
    bad = tmp_path / "bad_dataset"
    shutil.copytree(out, bad)
    stats_path = bad / "meta" / "stats.json"
    stats = json.loads(stats_path.read_text(encoding="utf-8"))
    stats["action"]["mean"][0] += 100.0
    stats_path.write_text(json.dumps(stats, ensure_ascii=False), encoding="utf-8")
    bad_result = _run(["dataset", "validate", str(bad)])
    assert bad_result.returncode != 0, "corrupted stats must produce a non-zero exit code"
    combined = (bad_result.stdout + bad_result.stderr).lower()
    assert "stats" in combined or "mean" in combined
    assert json.loads(bad_result.stdout)["ok"] is False


def test_offline_run_cli_writes_an_independently_readable_report(tmp_path: Path) -> None:
    model = tmp_path / "flow_expert.pt"
    out = tmp_path / "last_run.json"
    proc = _run(
        [
            "run",
            "Move to (0.30, -0.25), close the gripper, then return home.",
            "--mode",
            "offline",
            "--dataset-size",
            "48",
            "--steps",
            "30",
            "--model",
            str(model),
            "--out",
            str(out),
        ],
        timeout=180,
    )
    assert proc.returncode == 0, f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    assert model.is_file() and model.stat().st_size > 0
    payload = json.loads(out.read_text(encoding="utf-8"))
    assert payload["plan"]["source"] == "rules"
    assert [step["type"] for step in payload["plan"]["steps"]] == ["reach", "grip", "home"]
    assert payload["metrics"]["success"] is True
    assert payload["metrics"]["steps_succeeded"] == 3
    assert payload["metrics"]["underrun_ticks"] == 0
    assert payload["outcomes"] and all(item["success"] for item in payload["outcomes"])
    assert payload["trace"], "execution trace must be written for later analysis"
    assert len(payload["trace"][0]) >= 1
    # Trace rows are genuine robot state rather than a status echo.
    assert "q0" in payload["trace"][0] and "x" in payload["trace"][0]
    assert payload["trace"][-1]["t"] > payload["trace"][0]["t"]
