"""RoboDojo / XR Harness benchmark protocol and strict gap audit.

This module implements the **protocol side** of RoboDojo's Agent Track without
pretending ActLLM can run the real benchmark.  It loads the 42 public task
rubrics, builds the 252-episode XR Harness evaluation matrix (and the official
full 6,300-episode matrix), validates per-episode SR/Score results, and
computes the dimension macro averages.

It also provides :func:`build_readiness_audit`, which reports—with evidence—
how far the current ActLLM repository is from producing a comparable RoboDojo
result.  The audit deliberately never invents an SR/Score for ActLLM.

Reference protocol (see docs/ROBODOJO_ALIGNMENT.md):
- 42 simulation tasks / 5 capability dimensions: Generalization 12, Precision 8,
  Long-Horizon 8, Memory 6, Open 8.
- Each episode gets task-rubric partial score 0–100; SR is full-task completion.
- XR Harness page: 252 episodes/model (42 tasks × 3 seeds × 2 episodes;
  12 Generalization tasks spend them as 1 standard + 1 random per seed, the
  other 30 as two standard episodes per seed).
- Official full RoboDojo: 42 tasks × 50 episodes × 3 seeds = 6,300 episodes
  (Generalization: 25 standard + 25 random per seed).
- Agent Track's leaderboard average excludes Open (4-dim macro average); the
  XR Harness page's own rows' "Avg." includes Open (5-dim macro average).
"""

from __future__ import annotations

import json
import math
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable, Mapping, Optional, Sequence

DIMENSIONS: tuple[str, ...] = (
    "Generalization",
    "Precision",
    "Long-Horizon",
    "Memory",
    "Open",
)
AGENT_TRACK_DIMENSIONS: tuple[str, ...] = DIMENSIONS[:4]  # official Agent Track excludes Open
DIMENSION_COUNTS: dict[str, int] = {
    "Generalization": 12,
    "Precision": 8,
    "Long-Horizon": 8,
    "Memory": 6,
    "Open": 8,
}
XR_HARNESS_PROFILE = "xr_harness_252"
OFFICIAL_FULL_PROFILE = "official_full_6300"
SCHEDULE_PROFILES: dict[str, int] = {
    XR_HARNESS_PROFILE: 252,
    OFFICIAL_FULL_PROFILE: 6300,
}
REPO_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_RULES_PATH = REPO_ROOT / "data" / "robodojo" / "public_rules.json"


class RoboDojoProtocolError(ValueError):
    """Raised when a task catalog, schedule or episode result violates the protocol."""


@dataclass(frozen=True)
class ScoringLevel:
    """One rung of a RoboDojo task's partial-credit rubric."""

    score: float
    condition: str


@dataclass(frozen=True)
class TaskRubric:
    """Public task description + partial-credit ladder (0–100)."""

    task_id: str
    category: str
    description: str
    scoring: tuple[ScoringLevel, ...]
    source_url: str = ""
    source_sha256: str = ""

    @property
    def rubric_complete(self) -> bool:
        if not self.scoring:
            return False
        values = [level.score for level in self.scoring]
        return min(values) == 0.0 and max(values) == 100.0

    @property
    def allowed_scores(self) -> Optional[tuple[float, ...]]:
        """Exact public rubric rungs, or ``None`` when the snapshot lacks tiers."""
        if not self.rubric_complete:
            return None
        return tuple(level.score for level in self.scoring)

    @property
    def is_paired_generalization(self) -> bool:
        """Generalization tasks are evaluated in standard + ``_random`` layouts."""
        return self.category == "Generalization"


@dataclass(frozen=True)
class EpisodeSpec:
    """One scheduled RoboDojo episode."""

    task_id: str
    dimension: str
    seed: int
    layout: str  # "standard" | "random"
    trial: int  # index within this task/seed/layout bucket

    @property
    def uid(self) -> str:
        return f"{self.task_id}::seed{self.seed}::{self.layout}::trial{self.trial}"


@dataclass(frozen=True)
class EpisodeResult:
    """One evaluated episode, independent of any particular simulator API.

    ``valid=False`` denotes an infrastructure-invalid episode (must carry a
    non-empty ``failure_reason`` and is excluded from SR/Score denominators but
    still counted in the report).  A valid but unsuccessful task is ``valid=True,
    success=False, score<100`` and *does* count as a failure.
    """

    task_id: str
    seed: int
    layout: str
    trial: int
    success: bool = False
    score: Optional[float] = None
    valid: bool = True
    failure_reason: str = ""

    @property
    def uid(self) -> str:
        return f"{self.task_id}::seed{self.seed}::{self.layout}::trial{self.trial}"

    @classmethod
    def from_mapping(cls, raw: Mapping[str, Any]) -> "EpisodeResult":
        try:
            return cls(
                task_id=str(raw["task_id"]),
                seed=int(raw["seed"]),
                layout=str(raw["layout"]),
                trial=int(raw["trial"]),
                success=bool(raw.get("success", False)),
                score=(None if raw.get("score") is None else float(raw["score"])),
                valid=bool(raw.get("valid", True)),
                failure_reason=str(raw.get("failure_reason", "")),
            )
        except (KeyError, TypeError, ValueError) as exc:
            raise RoboDojoProtocolError(f"malformed episode result {dict(raw)!r}: {exc}") from exc


@dataclass(frozen=True)
class TaskSummary:
    task_id: str
    dimension: str
    episodes: int
    valid_episodes: int
    invalid_episodes: int
    successes: int
    success_rate: Optional[float]  # percent (0–100)
    mean_score: Optional[float]  # 0–100
    rubric_complete: bool


@dataclass(frozen=True)
class DimensionSummary:
    dimension: str
    task_count: int
    episodes: int
    valid_episodes: int
    invalid_episodes: int
    success_rate: Optional[float]
    mean_score: Optional[float]
    tasks: tuple[TaskSummary, ...]


@dataclass(frozen=True)
class RoboDojoSummary:
    """Aggregated result for a complete RoboDojo profile."""

    profile: str
    total_episodes: int
    valid_episodes: int
    invalid_episodes: int
    dimensions: dict[str, DimensionSummary]
    avg_five_dim_success_rate: Optional[float]
    avg_five_dim_score: Optional[float]
    avg_agent_track_success_rate: Optional[float]
    avg_agent_track_score: Optional[float]
    rubric_complete_tasks: int
    rubric_fallback_tasks: int

    def to_dict(self, *, round_digits: int = 2) -> dict[str, Any]:
        def rounded(value: Optional[float]) -> Optional[float]:
            return None if value is None else round(float(value), round_digits)

        return {
            "profile": self.profile,
            "total_episodes": self.total_episodes,
            "valid_episodes": self.valid_episodes,
            "invalid_episodes": self.invalid_episodes,
            "rubric_complete_tasks": self.rubric_complete_tasks,
            "rubric_fallback_tasks": self.rubric_fallback_tasks,
            "dimensions": {
                name: {
                    "task_count": dim.task_count,
                    "episodes": dim.episodes,
                    "valid_episodes": dim.valid_episodes,
                    "invalid_episodes": dim.invalid_episodes,
                    "success_rate_pct": rounded(dim.success_rate),
                    "mean_score": rounded(dim.mean_score),
                    "tasks": [
                        {
                            "task_id": task.task_id,
                            "episodes": task.episodes,
                            "valid_episodes": task.valid_episodes,
                            "invalid_episodes": task.invalid_episodes,
                            "success_rate_pct": rounded(task.success_rate),
                            "mean_score": rounded(task.mean_score),
                            "rubric_complete": task.rubric_complete,
                        }
                        for task in dim.tasks
                    ],
                }
                for name, dim in self.dimensions.items()
            },
            "avg_all_five_dimensions": {
                "label": "XR Harness page Avg. (includes Open)",
                "success_rate_pct": rounded(self.avg_five_dim_success_rate),
                "mean_score": rounded(self.avg_five_dim_score),
            },
            "avg_agent_track": {
                "label": "Official RoboDojo Agent Track Avg. (4 dims; excludes Open)",
                "success_rate_pct": rounded(self.avg_agent_track_success_rate),
                "mean_score": rounded(self.avg_agent_track_score),
            },
        }


# ---------------------------------------------------------------------------
# Catalog and schedule
# ---------------------------------------------------------------------------


def load_task_rules(path: str | Path | None = None) -> dict[str, TaskRubric]:
    """Load and validate the 42-task RoboDojo public rubric snapshot."""
    rules_path = Path(path) if path is not None else Path(
        os.environ.get("ROBODOJO_RULES_PATH", str(DEFAULT_RULES_PATH))
    )
    try:
        payload = json.loads(rules_path.read_text(encoding="utf-8"))
    except Exception as exc:
        raise RoboDojoProtocolError(f"cannot load RoboDojo rules from {rules_path}: {exc}") from exc
    raw_tasks = payload.get("tasks") if isinstance(payload, dict) else None
    if not isinstance(raw_tasks, dict):
        raise RoboDojoProtocolError(f"{rules_path} has no 'tasks' object")

    rules: dict[str, TaskRubric] = {}
    for task_id, raw in raw_tasks.items():
        if not isinstance(raw, dict):
            raise RoboDojoProtocolError(f"task {task_id!r} is not an object")
        category = str(raw.get("category", ""))
        if category not in DIMENSION_COUNTS:
            raise RoboDojoProtocolError(f"task {task_id!r} has unknown category {category!r}")
        scoring: list[ScoringLevel] = []
        for entry in raw.get("scoring") or []:
            try:
                scoring.append(ScoringLevel(float(entry["score"]), str(entry["condition"])))
            except (KeyError, TypeError, ValueError) as exc:
                raise RoboDojoProtocolError(f"task {task_id!r} has malformed scoring entry {entry!r}") from exc
        rules[str(task_id)] = TaskRubric(
            task_id=str(task_id),
            category=category,
            description=str(raw.get("description", "")),
            scoring=tuple(scoring),
            source_url=str(raw.get("source_url", "")),
            source_sha256=str(raw.get("source_sha256", "")),
        )

    if len(rules) != 42:
        raise RoboDojoProtocolError(f"RoboDojo catalog must contain 42 tasks, got {len(rules)}")
    counts = {dim: 0 for dim in DIMENSIONS}
    for task in rules.values():
        counts[task.category] += 1
    if counts != DIMENSION_COUNTS:
        raise RoboDojoProtocolError(f"unexpected RoboDojo dimension counts: {counts}")
    return rules


def build_episode_schedule(
    profile: str = XR_HARNESS_PROFILE,
    *,
    rules: Optional[Mapping[str, TaskRubric]] = None,
) -> list[EpisodeSpec]:
    """Build the deterministic evaluation schedule for a profile.

    ``xr_harness_252`` mirrors the XR Harness page: 3 seeds; 30 single-layout
    tasks use two standard episodes per seed, 12 Generalization pairs use one
    standard + one random episode per seed.  ``official_full_6300`` is the
    official full RoboDojo evaluation: per seed, 50 episodes for each of the 30
    single-layout tasks and 25 standard + 25 random for each of the 12 paired
    Generalization tasks.
    """
    if profile not in SCHEDULE_PROFILES:
        raise RoboDojoProtocolError(
            f"unknown profile {profile!r}; choose one of {sorted(SCHEDULE_PROFILES)}"
        )
    catalog = rules if rules is not None else load_task_rules()
    schedule: list[EpisodeSpec] = []
    for seed in (0, 1, 2):
        for task in catalog.values():
            if profile == XR_HARNESS_PROFILE:
                if task.is_paired_generalization:
                    schedule.append(EpisodeSpec(task.task_id, task.category, seed, "standard", 0))
                    schedule.append(EpisodeSpec(task.task_id, task.category, seed, "random", 0))
                else:
                    for trial in (0, 1):
                        schedule.append(EpisodeSpec(task.task_id, task.category, seed, "standard", trial))
            else:  # official_full_6300
                if task.is_paired_generalization:
                    for trial in range(25):
                        schedule.append(EpisodeSpec(task.task_id, task.category, seed, "standard", trial))
                    for trial in range(25):
                        schedule.append(EpisodeSpec(task.task_id, task.category, seed, "random", trial))
                else:
                    for trial in range(50):
                        schedule.append(EpisodeSpec(task.task_id, task.category, seed, "standard", trial))

    expected = SCHEDULE_PROFILES[profile]
    if len(schedule) != expected:
        raise RoboDojoProtocolError(f"profile {profile} built {len(schedule)} episodes, expected {expected}")
    if len({episode.uid for episode in schedule}) != len(schedule):
        raise RoboDojoProtocolError(f"profile {profile} contains duplicate episode IDs")
    return schedule


def schedule_counts(schedule: Sequence[EpisodeSpec]) -> dict[str, Any]:
    """Compact summary of an evaluation schedule (useful for reports/tests)."""
    by_dimension = {dim: 0 for dim in DIMENSIONS}
    by_task: dict[str, int] = {}
    by_seed: dict[int, int] = {}
    for episode in schedule:
        by_dimension[episode.dimension] += 1
        by_task[episode.task_id] = by_task.get(episode.task_id, 0) + 1
        by_seed[episode.seed] = by_seed.get(episode.seed, 0) + 1
    layouts: dict[str, int] = {}
    for episode in schedule:
        layouts[episode.layout] = layouts.get(episode.layout, 0) + 1
    return {
        "total": len(schedule),
        "by_dimension": by_dimension,
        "by_seed": by_seed,
        "by_layout": layouts,
        "tasks": len(by_task),
        "episodes_per_task": sorted(set(by_task.values())),
    }


def build_protocol_overview(*, rules: Optional[Mapping[str, TaskRubric]] = None) -> dict[str, Any]:
    """Catalog/schedule overview printed by ``llm-robot robodojo protocol``."""
    catalog = rules if rules is not None else load_task_rules()
    return {
        "benchmark": "RoboDojo",
        "tasks": len(catalog),
        "dimension_counts": {
            dim: sum(1 for task in catalog.values() if task.category == dim) for dim in DIMENSIONS
        },
        "rubric_complete_tasks": sum(1 for task in catalog.values() if task.rubric_complete),
        "rubric_fallback_tasks": sorted(
            task.task_id for task in catalog.values() if not task.rubric_complete
        ),
        "episode_profiles": {
            profile: schedule_counts(build_episode_schedule(profile, rules=catalog))
            for profile in SCHEDULE_PROFILES
        },
    }


# ---------------------------------------------------------------------------
# Result validation and aggregation
# ---------------------------------------------------------------------------


def _allowed_values(task: TaskRubric) -> Optional[tuple[float, ...]]:
    return task.allowed_scores


def validate_episode_result(
    result: EpisodeResult,
    task: TaskRubric,
    *,
    allow_score_success_mismatch: bool = False,
) -> None:
    """Validate one result against its task rubric and protocol invariants."""
    if not isinstance(result, EpisodeResult):
        raise RoboDojoProtocolError(f"expected EpisodeResult, got {type(result).__name__}")
    if result.task_id != task.task_id:
        raise RoboDojoProtocolError(f"result task {result.task_id!r} does not match rubric {task.task_id!r}")
    if not isinstance(result.seed, int) or result.seed < 0:
        raise RoboDojoProtocolError(f"{result.uid}: seed must be a nonnegative integer")
    if result.layout not in {"standard", "random"}:
        raise RoboDojoProtocolError(f"{result.uid}: layout must be 'standard' or 'random'")
    if result.layout == "random" and not task.is_paired_generalization:
        raise RoboDojoProtocolError(f"{result.uid}: task has no randomized Generalization layout")
    if result.trial < 0:
        raise RoboDojoProtocolError(f"{result.uid}: trial must be nonnegative")

    if not result.valid:
        if not result.failure_reason.strip():
            raise RoboDojoProtocolError(f"{result.uid}: invalid episode must record a failure_reason")
        if result.success:
            raise RoboDojoProtocolError(f"{result.uid}: invalid episode cannot be marked success")
        if result.score is not None:
            raise RoboDojoProtocolError(f"{result.uid}: invalid episode must stay unscored (score=None)")
        return

    if result.score is None or not math.isfinite(float(result.score)):
        raise RoboDojoProtocolError(f"{result.uid}: valid episode requires a finite score")
    score = float(result.score)
    if not 0.0 <= score <= 100.0:
        raise RoboDojoProtocolError(f"{result.uid}: score {score} is outside 0–100")
    allowed = _allowed_values(task)
    if allowed is not None:
        if not any(abs(score - value) <= 1e-6 for value in allowed):
            raise RoboDojoProtocolError(
                f"{result.uid}: score {score} is not a public rubric level {list(allowed)} "
                f"for {task.task_id}"
            )
    if not allow_score_success_mismatch:
        full = abs(score - 100.0) <= 1e-6
        if bool(result.success) != full:
            raise RoboDojoProtocolError(
                f"{result.uid}: success={result.success} inconsistent with full-credit score={score}; "
                "official SR and Score must agree on full completion"
            )


def _episode_key(task_id: str, seed: int, layout: str, trial: int) -> tuple[str, int, str, int]:
    return (str(task_id), int(seed), str(layout), int(trial))


def summarize_results(
    results: Iterable[EpisodeResult | Mapping[str, Any]],
    *,
    profile: str = XR_HARNESS_PROFILE,
    rules: Optional[Mapping[str, TaskRubric]] = None,
    allow_score_success_mismatch: bool = False,
) -> RoboDojoSummary:
    """Strictly validate a complete profile and compute SR / Score macro averages.

    Missing, duplicate, extra or rubric-inconsistent episodes are errors.  This
    is deliberate: XR Harness's policy forbids silently dropping or rerunning
    failed episodes.
    """
    catalog = rules if rules is not None else load_task_rules()
    schedule = build_episode_schedule(profile, rules=catalog)
    expected_by_uid = {episode.uid: episode for episode in schedule}
    supplied: dict[str, EpisodeResult] = {}
    for raw in results:
        result = raw if isinstance(raw, EpisodeResult) else EpisodeResult.from_mapping(raw)
        if result.uid in supplied:
            raise RoboDojoProtocolError(f"duplicate episode result: {result.uid}")
        supplied[result.uid] = result

    missing = sorted(set(expected_by_uid) - set(supplied))
    extra = sorted(set(supplied) - set(expected_by_uid))
    if missing or extra:
        raise RoboDojoProtocolError(
            f"profile {profile} needs exactly {len(schedule)} episodes; "
            f"missing={len(missing)} {missing[:3]}, extra={len(extra)} {extra[:3]}"
        )

    validated: list[EpisodeResult] = []
    for uid, episode in expected_by_uid.items():
        result = supplied[uid]
        if _episode_key(result.task_id, result.seed, result.layout, result.trial) != _episode_key(
            episode.task_id, episode.seed, episode.layout, episode.trial
        ):
            raise RoboDojoProtocolError(f"episode identity mismatch for {uid}")
        task = catalog[episode.task_id]
        validate_episode_result(
            result,
            task,
            allow_score_success_mismatch=allow_score_success_mismatch,
        )
        validated.append(result)

    by_task: dict[str, list[EpisodeResult]] = {}
    for result in validated:
        by_task.setdefault(result.task_id, []).append(result)

    task_summaries: dict[str, TaskSummary] = {}
    for task_id, task in catalog.items():
        episodes = by_task.get(task_id, [])
        valid_episodes = [episode for episode in episodes if episode.valid]
        invalid = len(episodes) - len(valid_episodes)
        if not valid_episodes:
            raise RoboDojoProtocolError(f"task {task_id!r} has no valid episodes")
        success_rate = 100.0 * sum(1 for episode in valid_episodes if episode.success) / len(valid_episodes)
        mean_score = sum(float(episode.score) for episode in valid_episodes) / len(valid_episodes)
        task_summaries[task_id] = TaskSummary(
            task_id=task_id,
            dimension=task.category,
            episodes=len(episodes),
            valid_episodes=len(valid_episodes),
            invalid_episodes=invalid,
            successes=sum(1 for episode in valid_episodes if episode.success),
            success_rate=success_rate,
            mean_score=mean_score,
            rubric_complete=task.rubric_complete,
        )

    dimensions: dict[str, DimensionSummary] = {}
    for dimension in DIMENSIONS:
        members = [task_summaries[task_id] for task_id, task in catalog.items() if task.category == dimension]
        episodes = [result for result in validated if catalog[result.task_id].category == dimension]
        valid_episodes = [episode for episode in episodes if episode.valid]
        dimensions[dimension] = DimensionSummary(
            dimension=dimension,
            task_count=len(members),
            episodes=len(episodes),
            valid_episodes=len(valid_episodes),
            invalid_episodes=len(episodes) - len(valid_episodes),
            success_rate=sum(float(task.success_rate) for task in members) / len(members),
            mean_score=sum(float(task.mean_score) for task in members) / len(members),
            tasks=tuple(members),
        )

    five_sr = sum(float(dimensions[dim].success_rate) for dim in DIMENSIONS) / len(DIMENSIONS)
    five_score = sum(float(dimensions[dim].mean_score) for dim in DIMENSIONS) / len(DIMENSIONS)
    four_sr = sum(float(dimensions[dim].success_rate) for dim in AGENT_TRACK_DIMENSIONS) / len(AGENT_TRACK_DIMENSIONS)
    four_score = sum(float(dimensions[dim].mean_score) for dim in AGENT_TRACK_DIMENSIONS) / len(AGENT_TRACK_DIMENSIONS)

    return RoboDojoSummary(
        profile=profile,
        total_episodes=len(validated),
        valid_episodes=sum(1 for result in validated if result.valid),
        invalid_episodes=sum(1 for result in validated if not result.valid),
        dimensions=dimensions,
        avg_five_dim_success_rate=five_sr,
        avg_five_dim_score=five_score,
        avg_agent_track_success_rate=four_sr,
        avg_agent_track_score=four_score,
        rubric_complete_tasks=sum(1 for task in catalog.values() if task.rubric_complete),
        rubric_fallback_tasks=sum(1 for task in catalog.values() if not task.rubric_complete),
    )


def format_summary(summary: RoboDojoSummary) -> str:
    """Human-readable table; explicitly separates the two average definitions."""
    lines = [
        f"RoboDojo profile: {summary.profile} ({summary.total_episodes} episodes; "
        f"valid={summary.valid_episodes}, invalid={summary.invalid_episodes})",
        f"Rubric tiers available: {summary.rubric_complete_tasks}/42 tasks "
        f"({summary.rubric_fallback_tasks} fallback without public tiers)",
        "",
        f"{'Dimension':<16} {'Tasks':>5} {'SR (%)':>9} {'Score/100':>10}",
        "-" * 44,
    ]
    for name in DIMENSIONS:
        dim = summary.dimensions[name]
        lines.append(
            f"{name:<16} {dim.task_count:>5} {dim.success_rate:>9.2f} {dim.mean_score:>10.2f}"
        )
    lines.extend(
        [
            "-" * 44,
            f"{'Avg. (5 dims)':<16} {'':>5} {summary.avg_five_dim_success_rate:>9.2f} "
            f"{summary.avg_five_dim_score:>10.2f}  ← XR Harness page average (includes Open)",
            f"{'Avg. (Agent)':<16} {'':>5} {summary.avg_agent_track_success_rate:>9.2f} "
            f"{summary.avg_agent_track_score:>10.2f}  ← official Agent Track average (excludes Open)",
        ]
    )
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Strict readiness audit — no invented score
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class AlignmentCheck:
    check_id: str
    area: str  # "protocol" | "runtime" | "evidence"
    requirement: str
    status: str  # "met" | "partial" | "missing"
    evidence: str
    gap: str
    priority: str = "P1"


def _module_available(name: str) -> bool:
    try:
        import importlib.util

        return importlib.util.find_spec(name) is not None
    except Exception:
        return False


def _read_source(relative: str) -> str:
    path = REPO_ROOT / "src" / "llm_robot" / relative
    try:
        return path.read_text(encoding="utf-8-sig")
    except Exception:
        return ""


def build_readiness_audit(*, rules: Optional[Mapping[str, TaskRubric]] = None) -> dict[str, Any]:
    """Build an evidence-backed RoboDojo readiness/gap report for this checkout.

    The report never contains an ActLLM SR/Score: the 42 environments have not
    been executed and the official RoboDojo runtime/scorer is absent.
    """
    catalog = rules if rules is not None else load_task_rules()
    complete = sum(1 for task in catalog.values() if task.rubric_complete)
    fallback = len(catalog) - complete
    xr_schedule = build_episode_schedule(XR_HARNESS_PROFILE, rules=catalog)
    full_schedule = build_episode_schedule(OFFICIAL_FULL_PROFILE, rules=catalog)
    xr_stats = schedule_counts(xr_schedule)
    full_stats = schedule_counts(full_schedule)

    isaac_present = any(_module_available(name) for name in ("isaaclab", "isaacsim", "robodojo"))
    agent_source = "\n".join(
        _read_source(path)
        for path in (
            "agent/executor.py",
            "agent/orchestrator.py",
            "agent/deepseek_planner.py",
            "simulation/dexsuite/adapter.py",
            "benchmarks/suite.py",
        )
    )
    real_input_source = "\n".join(
        _read_source(path)
        for path in (
            "agent/real_prompts.py",
            "agent/real_parser.py",
            "agent/orchestrator.py",
            "agent/deepseek_planner.py",
            "core/real_robot.py",
        )
    )
    dexsuite_catalog = _read_source("simulation/dexsuite/catalog.py")
    single_arm = "SINGLE_ARM_ENVS" in dexsuite_catalog
    bimanual_markers = any(token in agent_source.lower() for token in ("right_arm", "bimanual"))
    images_used_by_policy = "image_url" in real_input_source and "RobotObservation" in real_input_source
    privileged_targets = "obs.targets" in agent_source or "targets=obs.targets" in agent_source
    mcp_markers = any(
        token in agent_source.lower()
        for token in ("robot_describe", "robot_get_obs", "execute_policy", "execute_action")
    )

    checks: list[AlignmentCheck] = [
        AlignmentCheck(
            "P1",
            "protocol",
            "42-task RoboDojo catalog with 5 capability dimensions and public per-task rubric",
            "met",
            f"data/robodojo/public_rules.json: {len(catalog)} tasks; counts "
            f"{xr_stats['by_dimension']}; rubric tiers {complete}/42 complete",
            "Catalog only; environments/rubrics are not executable locally.",
            "P0",
        ),
        AlignmentCheck(
            "P2",
            "protocol",
            "252-episode XR Harness schedule (3 seeds; 2 episodes/seed; standard+random for 12 Generalization)",
            "met",
            f"build_episode_schedule('xr_harness_252'): {xr_stats['total']} episodes; "
            f"by_seed={xr_stats['by_seed']}; by_layout={xr_stats['by_layout']}; "
            f"tasks={xr_stats['tasks']}",
            "Schedule generation only; no simulator episodes were run.",
            "P0",
        ),
        AlignmentCheck(
            "P3",
            "protocol",
            "Per-task partial credit 0–100 validated against public scoring tiers",
            "partial",
            f"{complete}/42 tasks have 0–100 public scoring ladders; "
            f"{fallback} tasks ({', '.join(sorted(t.task_id for t in catalog.values() if not t.rubric_complete))}) "
            "need official get_score() and are accepted only as audited fallback values",
            "Official scorer / missing tiers for 4 tasks are not available locally; "
            "cannot validate tier-by-tier partial credit for them.",
            "P1",
        ),
        AlignmentCheck(
            "P4",
            "protocol",
            "SR (full completion) + Score (partial 0–100), macro-averaged per dimension; "
            "Agent Track 4-dim average and 5-dim page average kept distinct",
            "met",
            "summarize_results enforces exactly 252/6300 episodes, rubric-consistent full credit, "
            "invalid-episode reporting, task→dimension→overall macro averages; 4-dim and 5-dim both reported",
            "No real results exist to feed the aggregator yet.",
            "P0",
        ),
        AlignmentCheck(
            "R1",
            "runtime",
            "Official RoboDojo simulation runtime (Isaac Sim + IsaacLab/cuRobo + pinned assets)",
            "missing",
            f"isaaclab/isaacsim/robodojo importable: {isaac_present}; "
            "repo uses DexSuite/Genesis CPU stack instead",
            "Install pinned RoboDojo/Isaac stack and assets; validate 1 seed/1 task first.",
            "P0",
        ),
        AlignmentCheck(
            "R2",
            "runtime",
            "Bimanual ARX-X5 robot with two arms and two grippers",
            "missing",
            f"ActLLM catalog is SINGLE_ARM_ENVS (single arm): {single_arm}; "
            f"bimanual/right-arm markers in agent/sim source: {bimanual_markers}; "
            "DexSuiteSim exposes one arm_dof and one gripper",
            "No dual-arm kinematics/control/action space; RoboDojo tasks require two grippers and dual-arm coordination.",
            "P0",
        ),
        AlignmentCheck(
            "R3",
            "runtime",
            "All 42 RoboDojo task environments implemented/connected",
            "missing",
            "0/42 tasks executable; existing standard suite has 7 planar-arm tasks and RDE adapter has different tasks",
            "Need official RoboDojo task environments/assets; ActLLM's 11 DexSuite envs are not RoboDojo tasks.",
            "P0",
        ),
        AlignmentCheck(
            "R4",
            "runtime",
            "LLM input uses allowed real-robot observations only (RGB/calibrated state); "
            "no simulator ground-truth/scorer leakage",
            "partial",
            f"Default LLM_ROBOT_INPUT_MODE=robot sends only RGB images + q/qd/gripper/TCP/time/workspace "
            f"(real_prompts.py, RobotObservation; images_used_for_planning={images_used_by_policy}); "
            f"legacy oracle LLM path remains opt-in (privileged_targets_in_legacy_source={privileged_targets}); "
            "executor internal success/release geometry still reads simulator object state",
            "Close executor's internal simulator-object dependencies, remove the oracle legacy path from "
            "leaderboard runs, and evaluate through the official RoboDojo RGB/tool harness.",
            "P0",
        ),
        AlignmentCheck(
            "R5",
            "runtime",
            "Agent tool surface (7 robot tools/MCP) or RoboDojo XPolicyLab policy server adapter",
            "missing",
            f"MCP/7-tool markers in agent source: {mcp_markers}; no XPolicyLab/RoboDojo server implementation",
            "Current interface is internal Python (DemoController/AgentSession); official runs need "
            "robot_describe/status/get_obs/execute_action/execute_policy/env_state/get_recording or XPolicyLab.",
            "P0",
        ),
        AlignmentCheck(
            "R6",
            "runtime",
            "Per-task native step limits + wall-clock budgets enforced",
            "missing",
            "No per-task RoboDojo native step limits or 100–180 minute wall budgets; "
            "only generic runner limits (max_ticks/max_phase_seconds/max_chunks)",
            "Need official step limits, wall budget accounting, invalid/failed episode reasons, no silent reruns.",
            "P1",
        ),
        AlignmentCheck(
            "R7",
            "runtime",
            "3 evaluation seeds × layout banks; 12 paired Generalization tasks with standard + randomized layouts",
            "missing",
            "No layout reset/domain-randomization runner; run_suite runs all tasks once with one settings object; "
            "seed only affects expert sampling/data generation",
            "Need seed-controlled reset/layout loading (official layout banks, paired _random variants).",
            "P0",
        ),
        AlignmentCheck(
            "R8",
            "runtime",
            "Fresh conversation/episode memory per episode (no cross-episode memory)",
            "partial",
            "Suite runtime is reused across tasks; DemoController deliberately keeps multi-turn conversation "
            "(useful for UI, not a 252-episode fresh-session harness); reset exists",
            "Need one fresh session/workspace per episode and no cross-episode memory.",
            "P1",
        ),
        AlignmentCheck(
            "R9",
            "runtime",
            "Official result artifacts: native_success, native_score_raw, validity/failure reason, recordings, "
            "per-episode trace and one-time scoring",
            "missing",
            "Current SuiteReport records step success/chunk metrics/trace, not RoboDojo native scores, "
            "recording IDs/videos, invalid-episode fields or official evaluator output",
            "Emit official result schema and archive every episode (including failures) for audit.",
            "P1",
        ),
        AlignmentCheck(
            "R10",
            "runtime",
            "252 complete valid episodes executed and reported (or official 6,300)",
            "missing",
            "0/252 episodes executed against RoboDojo; no SR/Score produced",
            "This is the gating item: without official environments/scorer, no comparable result exists.",
            "P0",
        ),
        AlignmentCheck(
            "E1",
            "evidence",
            "Official/leaderboard-submittable result with frozen system and reproducibility record",
            "missing",
            "Not started; no RoboDojo profile, no XPolicyLab packaging, no submission, no leaderboard entry",
            "Requires official environment run + frozen system/version disclosure + XPolicyLab submission.",
            "P1",
        ),
    ]

    counts = {"met": 0, "partial": 0, "missing": 0}
    for check in checks:
        counts[check.status] += 1
    area_counts: dict[str, dict[str, int]] = {}
    for check in checks:
        bucket = area_counts.setdefault(check.area, {"met": 0, "partial": 0, "missing": 0})
        bucket[check.status] += 1

    return {
        "benchmark": "RoboDojo (XR Harness Agent Track evaluation shown on x2robot.com/pages/xr-harness)",
        "reference_commit": "d3c8a87997ce61d383eea0598a5e6499f31431d8",
        "score_available": False,
        "comparable_to_xr_harness_table": False,
        "official_score_statement": (
            "No RoboDojo evaluation was run. ActLLM has no RoboDojo SR/Score and must not be compared "
            "to the XR Harness table until R1–R10 are closed."
        ),
        "completion": {
            "checks_total": len(checks),
            "met": counts["met"],
            "partial": counts["partial"],
            "missing": counts["missing"],
            "by_area": area_counts,
            "protocol_tooling_complete": False,
            "execution_ready": False,
        },
        "task_coverage": {
            dimension: {"total": DIMENSION_COUNTS[dimension], "supported": 0}
            for dimension in DIMENSIONS
        },
        "episode_schedules": {
            XR_HARNESS_PROFILE: xr_stats,
            OFFICIAL_FULL_PROFILE: full_stats,
        },
        "dimension_task_counts": DIMENSION_COUNTS,
        "checks": [
            {
                "id": check.check_id,
                "area": check.area,
                "requirement": check.requirement,
                "status": check.status,
                "evidence": check.evidence,
                "gap": check.gap,
                "priority": check.priority,
            }
            for check in checks
        ],
        "reusable_foundation": [
            "FlowActionExpert + action-chunk runtime (simulation-generic)",
            "DeepSeek System-2 planner + feedback/verify + rule fallback",
            "AgentSession / DemoController / snapshot UI architecture",
            "LeRobot v3.0-aligned tabular dataset writer/reader/validation",
            "Benchmark report/CLI/golden/performance/e2e test infrastructure",
        ],
        "not_comparable_notes": [
            "RoboDojo full official eval is 6,300 episodes (42 tasks × 50 × 3 seeds); "
            "the XR Harness page's 252-episode local catalog is not the full official suite.",
            "Official Agent Track Avg. excludes the Open dimension (4-dim macro average); "
            "the XR Harness page's row Avg. includes Open (5-dim macro average). Do not compare them directly.",
            "Table image shows XR Harness rows separately from the RoboDojo official leaderboard; "
            "these are different harness/model settings, not interchangeable leaderboard rows.",
        ],
    }


def format_readiness_audit(report: Mapping[str, Any]) -> str:
    """Markdown-ish terminal summary of the readiness audit."""
    comp = report["completion"]
    lines = [
        "RoboDojo / XR Harness strict alignment audit",
        f"Checks: {comp['checks_total']} | met={comp['met']} partial={comp['partial']} missing={comp['missing']}",
        f"score_available={report['score_available']} comparable={report['comparable_to_xr_harness_table']}",
        "",
        f"{'ID':<4} {'Area':<8} {'Status':<8} Requirement",
        "-" * 100,
    ]
    for check in report["checks"]:
        lines.append(f"{check['id']:<4} {check['area']:<8} {check['status']:<8} {check['requirement']}")
    lines.extend(["", report["official_score_statement"]])
    return "\n".join(lines)


__all__ = [
    "DIMENSIONS",
    "AGENT_TRACK_DIMENSIONS",
    "DIMENSION_COUNTS",
    "XR_HARNESS_PROFILE",
    "OFFICIAL_FULL_PROFILE",
    "SCHEDULE_PROFILES",
    "DEFAULT_RULES_PATH",
    "RoboDojoProtocolError",
    "ScoringLevel",
    "TaskRubric",
    "EpisodeSpec",
    "EpisodeResult",
    "TaskSummary",
    "DimensionSummary",
    "RoboDojoSummary",
    "AlignmentCheck",
    "load_task_rules",
    "build_episode_schedule",
    "schedule_counts",
    "build_protocol_overview",
    "validate_episode_result",
    "summarize_results",
    "format_summary",
    "build_readiness_audit",
    "format_readiness_audit",
]
