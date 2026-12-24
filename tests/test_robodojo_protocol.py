"""RoboDojo / XR Harness protocol alignment tests (no simulator required).

These tests lock the *protocol*: 42-task catalog, 252-episode XR Harness
schedule, partial-credit rubrics, SR/Score macro aggregation and the hard rule
that ActLLM must not report a score it has not earned.
"""

from __future__ import annotations

import json
import subprocess
import sys

import pytest

from llm_robot.benchmarks import robodojo
from llm_robot.cli import main

pytestmark = pytest.mark.unit


def _catalog():
    return robodojo.load_task_rules()


def _all_success_results(schedule):
    return [
        robodojo.EpisodeResult(
            task_id=ep.task_id,
            seed=ep.seed,
            layout=ep.layout,
            trial=ep.trial,
            success=True,
            score=100.0,
        )
        for ep in schedule
    ]


def _mixed_results(schedule):
    """Deterministic 252-episode result set exercising SR != partial Score.

    - Generalization: all 100 except fold_clothes: 3×100 + 3×20 (partial, not success)
    - Precision: all 0
    - Long-Horizon: classify_objects 4/6 successes, rest 0
    - Memory: cover_blocks 2/6 successes, rest 0
    - Open: align_blocks 5/6 successes, rest 0
    """
    results = []
    for ep in schedule:
        result = robodojo.EpisodeResult(
            task_id=ep.task_id,
            seed=ep.seed,
            layout=ep.layout,
            trial=ep.trial,
            success=False,
            score=0.0,
        )
        if ep.dimension == "Generalization" and ep.task_id != "fold_clothes":
            result = robodojo.EpisodeResult(
                task_id=ep.task_id, seed=ep.seed, layout=ep.layout, trial=ep.trial,
                success=True, score=100.0,
            )
        elif ep.task_id == "fold_clothes":
            # Public rubric ladder includes 0, 20 and 100.
            index = schedule.index(ep)
            # Three full-credit, three partial-credit (20) episodes.
            fold_indices = [
                i for i, item in enumerate(schedule) if item.task_id == "fold_clothes"
            ]
            if fold_indices.index(index) < 3:
                result = robodojo.EpisodeResult(
                    task_id=ep.task_id, seed=ep.seed, layout=ep.layout, trial=ep.trial,
                    success=True, score=100.0,
                )
            else:
                result = robodojo.EpisodeResult(
                    task_id=ep.task_id, seed=ep.seed, layout=ep.layout, trial=ep.trial,
                    success=False, score=20.0,
                )
        elif ep.task_id == "classify_objects":
            index = [i for i, item in enumerate(schedule) if item.task_id == "classify_objects"].index(
                schedule.index(ep)
            )
            if index < 4:
                result = robodojo.EpisodeResult(
                    task_id=ep.task_id, seed=ep.seed, layout=ep.layout, trial=ep.trial,
                    success=True, score=100.0,
                )
        elif ep.task_id == "cover_blocks":
            index = [i for i, item in enumerate(schedule) if item.task_id == "cover_blocks"].index(
                schedule.index(ep)
            )
            if index < 2:
                result = robodojo.EpisodeResult(
                    task_id=ep.task_id, seed=ep.seed, layout=ep.layout, trial=ep.trial,
                    success=True, score=100.0,
                )
        elif ep.task_id == "align_blocks":
            index = [i for i, item in enumerate(schedule) if item.task_id == "align_blocks"].index(
                schedule.index(ep)
            )
            if index < 5:
                result = robodojo.EpisodeResult(
                    task_id=ep.task_id, seed=ep.seed, layout=ep.layout, trial=ep.trial,
                    success=True, score=100.0,
                )
        results.append(result)
    return results


class TestCatalog:
    def test_42_tasks_and_five_dimensions(self) -> None:
        rules = _catalog()
        assert len(rules) == 42
        assert robodojo.DIMENSION_COUNTS == {
            "Generalization": 12,
            "Precision": 8,
            "Long-Horizon": 8,
            "Memory": 6,
            "Open": 8,
        }
        for dimension, count in robodojo.DIMENSION_COUNTS.items():
            assert sum(1 for task in rules.values() if task.category == dimension) == count
        assert all(task.description for task in rules.values())

    def test_public_rubrics_and_fallback(self) -> None:
        rules = _catalog()
        complete = [task for task in rules.values() if task.rubric_complete]
        fallback = sorted(task.task_id for task in rules.values() if not task.rubric_complete)
        assert len(complete) == 38
        assert fallback == [
            "pour_balls_into_vase",
            "put_bottles_into_dustbin",
            "swap_blocks",
            "sweep_blocks",
        ]
        for task in complete:
            scores = sorted(level.score for level in task.scoring)
            assert scores[0] == 0.0 and scores[-1] == 100.0
            assert scores == sorted(set(scores))
        assert all(task.allowed_scores is None for task in rules.values() if not task.rubric_complete)

    def test_paired_generalization_is_exactly_the_twelve_generalization_tasks(self) -> None:
        rules = _catalog()
        paired = {task.task_id for task in rules.values() if task.is_paired_generalization}
        assert len(paired) == 12
        assert set(robodojo.DIMENSION_COUNTS) == set(robodojo.DIMENSIONS)
        assert "Open" not in robodojo.AGENT_TRACK_DIMENSIONS
        assert len(robodojo.AGENT_TRACK_DIMENSIONS) == 4


class TestSchedules:
    def test_xr_harness_252_episode_matrix(self) -> None:
        schedule = robodojo.build_episode_schedule("xr_harness_252")
        stats = robodojo.schedule_counts(schedule)
        assert len(schedule) == 252
        assert stats["total"] == 252
        assert stats["tasks"] == 42
        assert stats["episodes_per_task"] == [6]
        assert stats["by_seed"] == {0: 84, 1: 84, 2: 84}
        assert stats["by_dimension"] == {
            "Generalization": 72,
            "Precision": 48,
            "Long-Horizon": 48,
            "Memory": 36,
            "Open": 48,
        }
        assert stats["by_layout"] == {"standard": 216, "random": 36}
        rules = _catalog()
        for task_id, task in rules.items():
            episodes = [ep for ep in schedule if ep.task_id == task_id]
            assert len(episodes) == 6
            if task.category == "Generalization":
                assert sum(ep.layout == "standard" for ep in episodes) == 3
                assert sum(ep.layout == "random" for ep in episodes) == 3
            else:
                assert {ep.layout for ep in episodes} == {"standard"}

    def test_official_full_6300_matrix(self) -> None:
        schedule = robodojo.build_episode_schedule("official_full_6300")
        stats = robodojo.schedule_counts(schedule)
        assert len(schedule) == 6300
        assert stats["tasks"] == 42
        assert stats["episodes_per_task"] == [150]
        assert stats["by_seed"] == {0: 2100, 1: 2100, 2: 2100}
        assert stats["by_layout"] == {"standard": 5400, "random": 900}
        assert stats["by_dimension"] == {
            "Generalization": 1800,
            "Precision": 1200,
            "Long-Horizon": 1200,
            "Memory": 900,
            "Open": 1200,
        }
        rules = _catalog()
        gen = [ep for ep in schedule if rules[ep.task_id].category == "Generalization"]
        assert sum(ep.layout == "standard" for ep in gen) == 900
        assert sum(ep.layout == "random" for ep in gen) == 900
        assert len({ep.uid for ep in schedule}) == 6300

    def test_unknown_profile_rejected(self) -> None:
        with pytest.raises(robodojo.RoboDojoProtocolError):
            robodojo.build_episode_schedule("not_a_profile")

    def test_protocol_overview_matches_schedules(self) -> None:
        overview = robodojo.build_protocol_overview()
        assert overview["tasks"] == 42
        assert overview["rubric_complete_tasks"] == 38
        assert overview["episode_profiles"]["xr_harness_252"]["total"] == 252
        assert overview["episode_profiles"]["official_full_6300"]["total"] == 6300


class TestScoring:
    def test_perfect_results(self) -> None:
        schedule = robodojo.build_episode_schedule("xr_harness_252")
        summary = robodojo.summarize_results(_all_success_results(schedule))
        assert summary.total_episodes == 252
        assert summary.valid_episodes == 252
        assert summary.invalid_episodes == 0
        assert summary.avg_five_dim_success_rate == pytest.approx(100.0)
        assert summary.avg_agent_track_success_rate == pytest.approx(100.0)
        assert summary.avg_five_dim_score == pytest.approx(100.0)

    def test_macro_average_and_sr_score_separation(self) -> None:
        schedule = robodojo.build_episode_schedule("xr_harness_252")
        summary = robodojo.summarize_results(_mixed_results(schedule))

        # fold_clothes: 3*100 + 3*20 => task SR 50%, task Score 60%.
        assert summary.dimensions["Generalization"].success_rate == pytest.approx(
            (11 * 100.0 + 50.0) / 12, abs=1e-9
        )
        assert summary.dimensions["Generalization"].mean_score == pytest.approx(
            (11 * 100.0 + 60.0) / 12, abs=1e-9
        )
        # This is exactly why SR and Score are not interchangeable.
        assert summary.dimensions["Generalization"].success_rate != pytest.approx(
            summary.dimensions["Generalization"].mean_score
        )
        assert summary.dimensions["Precision"].success_rate == pytest.approx(0.0)
        # Dimension metrics are macro means over tasks: one operated task / all tasks in the dimension.
        assert summary.dimensions["Long-Horizon"].success_rate == pytest.approx(200.0 / 3 / 8)
        assert summary.dimensions["Memory"].success_rate == pytest.approx(100.0 / 3 / 6)
        assert summary.dimensions["Open"].success_rate == pytest.approx(500.0 / 6 / 8)

        # Overall averages are means of the five / four dimension means, not episode-weighted.
        five_sr = (
            summary.dimensions["Generalization"].success_rate
            + summary.dimensions["Precision"].success_rate
            + summary.dimensions["Long-Horizon"].success_rate
            + summary.dimensions["Memory"].success_rate
            + summary.dimensions["Open"].success_rate
        ) / 5
        four_sr = (
            summary.dimensions["Generalization"].success_rate
            + summary.dimensions["Precision"].success_rate
            + summary.dimensions["Long-Horizon"].success_rate
            + summary.dimensions["Memory"].success_rate
        ) / 4
        assert summary.avg_five_dim_success_rate == pytest.approx(five_sr)
        assert summary.avg_agent_track_success_rate == pytest.approx(four_sr)
        assert summary.avg_five_dim_success_rate == pytest.approx(24.0277777778, abs=1e-6)
        assert summary.avg_five_dim_score == pytest.approx(24.1944444444, abs=1e-6)
        assert summary.avg_agent_track_success_rate == pytest.approx(27.4305555556, abs=1e-6)
        assert summary.avg_agent_track_score == pytest.approx(27.6388888889, abs=1e-6)
        assert summary.dimensions["Generalization"].task_count == 12
        assert summary.dimensions["Memory"].task_count == 6

    def test_missing_duplicate_and_extra_episodes_rejected(self) -> None:
        schedule = robodojo.build_episode_schedule("xr_harness_252")
        good = _all_success_results(schedule)
        with pytest.raises(robodojo.RoboDojoProtocolError, match="needs exactly 252"):
            robodojo.summarize_results(good[:-1])
        with pytest.raises(robodojo.RoboDojoProtocolError, match="duplicate"):
            robodojo.summarize_results(good + [good[0]])
        extra = robodojo.EpisodeResult(
            task_id="fold_clothes", seed=9, layout="standard", trial=0, success=True, score=100.0
        )
        with pytest.raises(robodojo.RoboDojoProtocolError, match="extra="):
            robodojo.summarize_results(good + [extra])

    def test_rubric_level_and_success_score_consistency(self) -> None:
        schedule = robodojo.build_episode_schedule("xr_harness_252")
        good = _all_success_results(schedule)
        target_uid = "fold_clothes::seed0::standard::trial0"
        target = next(r for r in good if r.uid == target_uid)
        # fold_clothes public ladder = [0, 20, 100]; 33 is not a legal partial score.
        replacement = robodojo.EpisodeResult(
            task_id="fold_clothes", seed=0, layout="standard", trial=0, success=False, score=33.0
        )
        bad = [replacement if r.uid == target_uid else r for r in good]
        with pytest.raises(robodojo.RoboDojoProtocolError, match="not a public rubric level"):
            robodojo.summarize_results(bad)

        # Full-credit score must also be reported as success; partial score must not be success.
        bad2 = [
            robodojo.EpisodeResult(
                task_id=target.task_id, seed=target.seed, layout=target.layout,
                trial=target.trial, success=False, score=100.0,
            )
            if r.uid == target_uid else r
            for r in good
        ]
        with pytest.raises(robodojo.RoboDojoProtocolError, match="inconsistent with full-credit"):
            robodojo.summarize_results(bad2)
        bad3 = [
            robodojo.EpisodeResult(
                task_id=target.task_id, seed=target.seed, layout=target.layout,
                trial=target.trial, success=True, score=20.0,
            )
            if r.uid == target_uid else r
            for r in good
        ]
        with pytest.raises(robodojo.RoboDojoProtocolError, match="inconsistent with full-credit"):
            robodojo.summarize_results(bad3)

    def test_invalid_episodes_are_counted_not_silently_dropped(self) -> None:
        schedule = robodojo.build_episode_schedule("xr_harness_252")
        good = _all_success_results(schedule)
        target_uid = "cover_blocks::seed0::standard::trial0"
        bad_invalid = [
            robodojo.EpisodeResult(
                task_id="cover_blocks", seed=0, layout="standard", trial=0,
                valid=False, failure_reason="worker crashed before reset",
            )
            if r.uid == target_uid else r
            for r in good
        ]
        summary = robodojo.summarize_results(bad_invalid)
        assert summary.total_episodes == 252
        assert summary.valid_episodes == 251
        assert summary.invalid_episodes == 1
        assert summary.dimensions["Memory"].invalid_episodes == 1
        cover = next(t for t in summary.dimensions["Memory"].tasks if t.task_id == "cover_blocks")
        assert cover.valid_episodes == 5 and cover.invalid_episodes == 1
        assert cover.success_rate == pytest.approx(100.0)  # 5/5 valid

        # Invalid episode must carry a reason and must not carry a score.
        no_reason = [
            robodojo.EpisodeResult(
                task_id="cover_blocks", seed=0, layout="standard", trial=0,
                valid=False, failure_reason="",
            )
            if r.uid == target_uid else r
            for r in good
        ]
        with pytest.raises(robodojo.RoboDojoProtocolError, match="failure_reason"):
            robodojo.summarize_results(no_reason)
        scored_invalid = [
            robodojo.EpisodeResult(
                task_id="cover_blocks", seed=0, layout="standard", trial=0,
                valid=False, failure_reason="x", score=0.0,
            )
            if r.uid == target_uid else r
            for r in good
        ]
        with pytest.raises(robodojo.RoboDojoProtocolError, match="unscored"):
            robodojo.summarize_results(scored_invalid)

    def test_fallback_rubric_accepts_reported_score_and_flags_it(self) -> None:
        schedule = robodojo.build_episode_schedule("xr_harness_252")
        good = _all_success_results(schedule)
        target_uid = "sweep_blocks::seed0::standard::trial0"
        modified = [
            robodojo.EpisodeResult(
                task_id="sweep_blocks", seed=0, layout="standard", trial=0,
                success=False, score=37.0,
            )
            if r.uid == target_uid else r
            for r in good
        ]
        summary = robodojo.summarize_results(modified)
        assert summary.rubric_fallback_tasks == 4
        sweep = next(t for t in summary.dimensions["Generalization"].tasks if t.task_id == "sweep_blocks")
        assert sweep.rubric_complete is False
        assert sweep.mean_score == pytest.approx((5 * 100.0 + 37.0) / 6)

    def test_summary_to_dict_separates_the_two_average_definitions(self) -> None:
        schedule = robodojo.build_episode_schedule("xr_harness_252")
        summary = robodojo.summarize_results(_mixed_results(schedule))
        data = summary.to_dict()
        assert data["profile"] == "xr_harness_252"
        assert data["total_episodes"] == 252
        assert data["rubric_complete_tasks"] == 38 and data["rubric_fallback_tasks"] == 4
        assert "avg_all_five_dimensions" in data and "avg_agent_track" in data
        assert "includes Open" in data["avg_all_five_dimensions"]["label"]
        assert "excludes Open" in data["avg_agent_track"]["label"]
        assert data["dimensions"]["Memory"]["task_count"] == 6
        assert data["avg_all_five_dimensions"]["success_rate_pct"] == pytest.approx(24.03)
        assert data["avg_agent_track"]["success_rate_pct"] == pytest.approx(27.43)
        json.dumps(data)  # must be JSON serializable

    def test_reference_table_shows_why_average_scope_matters(self) -> None:
        # Values transcribed from the XR Harness page screenshot (2026-12-24).
        row = {
            "Generalization": (91.67, 93.61),
            "Precision": (85.42, 86.04),
            "Long-Horizon": (91.67, 95.83),
            "Memory": (100.00, 100.00),
            "Open": (85.42, 92.50),
        }
        five_sr = sum(v[0] for v in row.values()) / 5
        five_score = sum(v[1] for v in row.values()) / 5
        four_sr = sum(row[k][0] for k in robodojo.AGENT_TRACK_DIMENSIONS) / 4
        four_score = sum(row[k][1] for k in robodojo.AGENT_TRACK_DIMENSIONS) / 4
        assert round(five_sr, 2) == 90.84  # XR Harness page "Avg." column
        assert round(five_score, 2) == 93.60
        assert round(four_sr, 2) == 92.19  # what official Agent Track would average
        assert round(four_score, 2) == 93.87
        assert five_sr != four_sr


class TestReadinessAudit:
    def test_audit_reports_no_score_and_expected_gaps(self) -> None:
        report = robodojo.build_readiness_audit()
        assert report["score_available"] is False
        assert report["comparable_to_xr_harness_table"] is False
        assert "No RoboDojo evaluation was run" in report["official_score_statement"]
        assert report["completion"]["checks_total"] == 15
        assert report["completion"]["met"] == 3
        assert report["completion"]["partial"] == 3
        assert report["completion"]["missing"] == 9
        assert report["completion"]["execution_ready"] is False
        assert report["completion"]["by_area"]["protocol"] == {"met": 3, "partial": 1, "missing": 0}
        assert all(value["supported"] == 0 for value in report["task_coverage"].values())
        assert report["task_coverage"]["Generalization"]["total"] == 12
        assert report["episode_schedules"]["xr_harness_252"]["total"] == 252
        assert report["episode_schedules"]["official_full_6300"]["total"] == 6300
        statuses = {check["id"]: check["status"] for check in report["checks"]}
        assert statuses["P1"] == "met" and statuses["P2"] == "met" and statuses["P4"] == "met"
        assert statuses["P3"] == "partial" and statuses["R8"] == "partial"
        assert statuses["R4"] == "partial"
        for missing_id in ("R1", "R2", "R3", "R5", "R6", "R7", "R9", "R10", "E1"):
            assert statuses[missing_id] == "missing", missing_id
        assert "0/252 episodes executed" in next(c["evidence"] for c in report["checks"] if c["id"] == "R10")
        json.dumps(report)  # JSON serializable

    def test_audit_is_honest_about_four_fallback_rubrics(self) -> None:
        report = robodojo.build_readiness_audit()
        p3 = next(check for check in report["checks"] if check["id"] == "P3")
        assert p3["status"] == "partial"
        assert "38/42" in p3["evidence"]
        for name in ("sweep_blocks", "pour_balls_into_vase", "put_bottles_into_dustbin", "swap_blocks"):
            assert name in p3["evidence"]

    def test_robodojo_protocol_module_is_lightweight(self) -> None:
        code = (
            "import sys; import llm_robot.benchmarks.robodojo as r; "
            "r.load_task_rules(); "
            "assert 'torch' not in sys.modules; assert 'PySide6' not in sys.modules; "
            "assert 'dexsuite' not in sys.modules"
        )
        proc = subprocess.run(
            [sys.executable, "-c", code],
            cwd=str(robodojo.REPO_ROOT),
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=60,
        )
        assert proc.returncode == 0, proc.stderr


class TestCli:
    def test_cli_protocol_audit_and_score(self, tmp_path, capsys) -> None:
        assert main(["robodojo", "protocol"]) == 0
        out = capsys.readouterr().out
        assert "42 tasks" in out and "252 episodes" in out and "6300 episodes" in out
        assert "38/42" in out

        audit_path = tmp_path / "audit.json"
        assert main(["robodojo", "audit", "--out", str(audit_path)]) == 0
        out = capsys.readouterr().out
        assert "met=3 partial=3 missing=9" in out
        report = json.loads(audit_path.read_text(encoding="utf-8"))
        assert report["score_available"] is False

        schedule = robodojo.build_episode_schedule("xr_harness_252")
        results = _all_success_results(schedule)
        result_path = tmp_path / "results.json"
        result_path.write_text(
            json.dumps({"episodes": [r.__dict__ for r in results]}), encoding="utf-8"
        )
        summary_path = tmp_path / "summary.json"
        assert main(["robodojo", "score", str(result_path), "--out", str(summary_path)]) == 0
        out = capsys.readouterr().out
        assert "XR Harness page average" in out
        assert "official Agent Track average" in out
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
        assert summary["total_episodes"] == 252
        assert summary["avg_agent_track"]["success_rate_pct"] == 100.0

    def test_cli_score_rejects_incomplete_results(self, tmp_path, capsys) -> None:
        schedule = robodojo.build_episode_schedule("xr_harness_252")
        results = _all_success_results(schedule)[:-1]
        path = tmp_path / "incomplete.json"
        path.write_text(json.dumps([r.__dict__ for r in results]), encoding="utf-8")
        assert main(["robodojo", "score", str(path)]) == 2
        err = capsys.readouterr().err
        assert "needs exactly 252 episodes" in err
