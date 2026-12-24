"""Owner-local golden snapshots for deterministic, human-visible planner output.

The XR Harness testing policy requires keyless recorded/expected evidence for
human-visible changes.  ActLLM does not have a TypeScript session-trace replay
store; its equivalent is this explicit JSON snapshot of the deterministic
offline planner plus the prompt digest tests in ``test_agent_modules.py``.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from llm_robot.agent.rule_planner import RuleBasedDexSuitePlanner

pytestmark = pytest.mark.snapshot

SNAPSHOT = Path(__file__).with_name("snapshots") / "rule_plans.json"


def test_rule_plan_golden_snapshot() -> None:
    data = json.loads(SNAPSHOT.read_text(encoding="utf-8"))
    assert data["planner"] == "RuleBasedDexSuitePlanner"
    workspace_min = np.asarray(data["workspace"]["min"], dtype=float)
    workspace_max = np.asarray(data["workspace"]["max"], dtype=float)
    default_targets = {key: np.asarray(value, dtype=float) for key, value in data["targets"].items()}

    for case in data["cases"]:
        overrides = case.get("overrides") or {}
        targets = {
            key: np.asarray(value, dtype=float)
            for key, value in (overrides.get("targets") or data["targets"]).items()
        } or default_targets
        graspable = overrides.get("target_graspable", data["target_graspable"])
        plan = RuleBasedDexSuitePlanner().plan(
            case["instruction"],
            env_name=case["env"],
            tcp=np.asarray(case["tcp"], dtype=float),
            workspace_min=workspace_min,
            workspace_max=workspace_max,
            targets=targets,
            target_colors=data["target_colors"],
            target_graspable=graspable,
        )
        actual = json.loads(json.dumps(plan.to_dict(), ensure_ascii=False))
        assert actual == case["expected"], f"golden plan drift in {case['id']}"


def test_snapshot_covers_required_plan_outcomes() -> None:
    data = json.loads(SNAPSHOT.read_text(encoding="utf-8"))
    steps_by_case = {case["id"]: [step["type"] for step in case["expected"]["steps"]] for case in data["cases"]}
    assert steps_by_case["T1_reach"] == ["move"]
    assert steps_by_case["T2_pick_place"] == ["pick", "place"]
    assert steps_by_case["T3_beside"] == ["pick", "place"]
    assert steps_by_case["T4_fixed_marker"] == ["move"]
    assert steps_by_case["T5_stop"] == ["stop"]
    beside = next(case for case in data["cases"] if case["id"] == "T3_beside")
    offset = beside["expected"]["steps"][1]["params"]["offset"]
    assert len(offset) == 3 and 0.03 <= float(np.linalg.norm(offset[:2])) <= 0.1
