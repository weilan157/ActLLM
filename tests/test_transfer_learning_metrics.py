"""Pure metric tests for the arm/gripper transfer-learning benchmark."""

from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "benchmarks") not in sys.path:
    sys.path.insert(0, str(ROOT / "benchmarks"))

from transfer_learning_bench import (  # noqa: E402
    _parse_target,
    _stack_metrics,
    _trajectory_metrics,
)

pytestmark = pytest.mark.unit


def _obs(red, blue):
    return SimpleNamespace(
        targets={"cube_a_pos": red, "cube_b_pos": blue},
        target_colors={"cube_a_pos": "red", "cube_b_pos": "blue"},
        target_sizes={
            "cube_a_pos": [0.05, 0.05, 0.05],
            "cube_b_pos": [0.05, 0.05, 0.05],
        },
    )


def test_stack_metric_requires_centered_and_elevated_red_cube() -> None:
    ok = _stack_metrics(_obs([0.605, 0.102, 0.074], [0.600, 0.100, 0.024]))
    assert ok["stack_success"] is True
    assert ok["stack_xy_error_mm"] == pytest.approx(5.39, abs=0.05)
    assert ok["stack_z_error_mm"] == pytest.approx(0.0, abs=0.1)

    on_table = _stack_metrics(_obs([0.600, 0.100, 0.024], [0.600, 0.100, 0.024]))
    assert on_table["stack_success"] is False
    assert on_table["stack_z_error_mm"] == pytest.approx(-50.0, abs=0.1)

    far = _stack_metrics(_obs([0.700, 0.200, 0.074], [0.600, 0.100, 0.024]))
    assert far["stack_success"] is False
    assert far["stack_xy_error_mm"] == pytest.approx(141.4, abs=0.2)


def test_trajectory_metrics_capture_path_excess_reversals_and_jerk() -> None:
    trace = [
        [0.0, 0.0, 0.0],
        [0.0, 0.1, 0.0],
        [0.0, 0.2, 0.0],
        [0.0, 0.1, 0.0],
        [0.0, 0.0, 0.0],
    ]
    times = [0.0, 0.1, 0.2, 0.3, 0.4]
    alignments = [
        {"aligned": False, "corrections": [0.0, -0.02, 0.0]},
        {"aligned": False, "corrections": [0.0, 0.015, 0.0]},
        {"aligned": True, "corrections": [0.0, 0.0, 0.0]},
    ]
    metrics = _trajectory_metrics(trace, times, alignments)
    assert metrics["tcp_path_m"] == pytest.approx(0.4, abs=1e-4)
    assert metrics["horizontal_path_m"] == pytest.approx(0.4, abs=1e-4)
    assert metrics["lateral_excess_m"] == pytest.approx(0.4, abs=1e-4)
    assert metrics["path_efficiency"] == pytest.approx(0.0, abs=1e-4)
    assert metrics["direction_reversals"] == 1
    assert metrics["align_corrections"] == 2
    assert metrics["align_direction_reversals"] == 1
    assert metrics["rms_jerk_mps3"] is not None and metrics["rms_jerk_mps3"] > 0.0
    assert metrics["samples"] == 5

    empty = _trajectory_metrics([], [], [])
    assert empty["samples"] == 0 and empty["tcp_path_m"] is None


def test_parse_target_supports_colon_plus_and_default_gripper() -> None:
    assert _parse_target("ur10:robotiq") == ("ur10", "robotiq")
    assert _parse_target("gen3+allegro") == ("gen3", "allegro")
    arm, gripper = _parse_target("franka")
    assert arm == "franka" and gripper
    with pytest.raises(ValueError):
        _parse_target(":robotiq")
