"""Task-level retry loop with reflection/skill memory preserved across resets."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from llm_robot.agent.retry_runner import (
    DEFAULT_MAX_RETRIES,
    _is_fatal_api_error,
    resolve_max_retries,
    run_with_retries,
)
from llm_robot.agent.deepseek_planner import (
    _plan_repeats_avoided,
    _spatial_anchor_conflict,
)

pytestmark = pytest.mark.unit


class _FakeRunner:
    def __init__(self):
        self.verified_success = None
        self.failed_reason = ""
        self.events = []
        self.alignment_history = []
        self.completed = True
        self._metrics = {"steps": 1}

    def metrics(self):
        return dict(self._metrics)


class _FakeSim:
    def __init__(self):
        self.task_success = False


class FakeController:
    """Minimal controller duck-type for retry-runner tests (no simulator/API)."""

    def __init__(self, outcomes):
        self.outcomes = list(outcomes)
        self.attempt = 0
        self.runner = _FakeRunner()
        self.sim = _FakeSim()
        self.skill_refinements = []
        self.lessons = []
        self.round_history = []
        self.conversation = []
        self.turn_count = 0
        self.replans = 0
        self.reset_calls = []
        self.external_calls = 0
        self._pending = {}

    def reset(self, seed=None, *, keep_memory=False):
        self.reset_calls.append(bool(keep_memory))
        self.runner.verified_success = None
        self.runner.failed_reason = ""
        self.runner.events = []
        self.runner.alignment_history = []
        self.replans = 0
        if not keep_memory:
            self.skill_refinements = []
            self.lessons = []
            self.round_history = []
            self.conversation = []
            self.turn_count = 0
        return None

    def start(self, instruction):
        self.attempt += 1
        if self.attempt > len(self.outcomes):
            raise AssertionError("retry loop exceeded scripted outcomes")
        self._pending = dict(self.outcomes[self.attempt - 1])
        self.sim.task_success = bool(self._pending.get("task_success", False))
        self.runner.verified_success = self._pending.get("verified_success")
        self.runner.failed_reason = str(self._pending.get("failed_reason", ""))
        return SimpleNamespace(plan=None)

    def tick(self, control_steps=1):
        self.turn_count += 1
        pending = self._pending
        refinement = pending.get("refinement")
        if refinement:
            record = {"round": self.turn_count, "source": "reflection", **refinement}
            self.skill_refinements.append(record)
            self.round_history.append(
                {
                    "round": self.turn_count,
                    "reflection": {
                        "outcome": "failure",
                        "lesson": pending.get("lesson", ""),
                        "skill_tips": {},
                        "refined_skill": refinement,
                    },
                    "external_completion_check": False,
                }
            )
            self.lessons.append(str(pending.get("lesson", "")))
        elif pending.get("record_round", True):
            self.round_history.append(
                {
                    "round": self.turn_count,
                    "reflection": {"outcome": "success", "lesson": "", "skill_tips": {}},
                    "external_completion_check": False,
                }
            )
        return False

    def reflect_external_failure(self, note=""):
        self.external_calls += 1
        refinement = {
            "skill": "place",
            "trigger": "external check says not achieved",
            "check": "re-inspect latest images/trace",
            "action": "change the next attempt's approach",
            "round": self.turn_count,
        }
        self.skill_refinements.append({**refinement, "source": "reflection"})
        self.round_history.append(
            {
                "round": self.turn_count,
                "reflection": {
                    "outcome": "failure",
                    "lesson": "external not-achieved signal",
                    "skill_tips": {},
                    "refined_skill": refinement,
                },
                "external_completion_check": True,
            }
        )
        self.lessons.append("external not-achieved signal")
        return self.round_history[-1]["reflection"]

    def is_running(self):
        return False

    def failure_memory_summary(self):
        return {"total": len(self.skill_refinements)}

    def scene_memory_summary(self):
        return {"total": len(self.round_history)}


def test_task_success_retry_reflects_and_succeeds_with_memory_preserved() -> None:
    controller = FakeController(
        [
            {"task_success": False, "verified_success": True, "record_round": False},
            {"task_success": True, "verified_success": True},
        ]
    )
    outcome = run_with_retries(
        controller,
        "stack the cubes",
        max_retries=50,
        success_criterion="task_success",
    )
    assert outcome.success is True
    assert outcome.attempts_used == 2 and outcome.success_on_attempt == 2
    assert outcome.retries_used == 1
    assert outcome.failure_then_success is True
    assert outcome.reflection_helped is True
    assert controller.reset_calls == [True]
    assert controller.external_calls == 1
    assert outcome.attempts[1]["is_retry"] is True
    assert outcome.attempts[1]["replanned_with_memory"] is True
    assert outcome.attempts[1]["external_reflection"] is None
    assert outcome.attempts[0]["external_reflection"]["outcome"] == "failure"
    # The rule from the external failure reflection is present in attempt 2.
    assert any(
        r["trigger"] == "external check says not achieved"
        for r in outcome.attempts[1]["skill_refinements"]
    )
    assert outcome.attempts[1]["new_refinements"] == []


def test_verified_criterion_never_consults_simulator_task_success() -> None:
    controller = FakeController(
        [{"task_success": False, "verified_success": True}]
    )
    outcome = run_with_retries(
        controller,
        "place the cube",
        max_retries=50,
        success_criterion="verified",
    )
    assert outcome.success is True
    assert outcome.attempts_used == 1
    assert outcome.attempts[0]["task_success"] is False
    assert controller.external_calls == 0
    assert controller.reset_calls == []


def test_retry_budget_is_configurable_and_stops_after_retries() -> None:
    controller = FakeController(
        [
            {"task_success": False, "verified_success": False, "failed_reason": "missed"},
            {"task_success": False, "verified_success": False, "failed_reason": "missed"},
            {"task_success": False, "verified_success": False, "failed_reason": "missed"},
        ]
    )
    outcome = run_with_retries(controller, "stack", max_retries=2, success_criterion="task_success")
    assert outcome.success is False
    assert outcome.attempts_used == 3
    assert outcome.retries_used == 2
    assert outcome.max_retries == 2
    assert controller.reset_calls == [True, True]
    assert outcome.failure_then_success is False


def test_failure_reflection_can_enable_later_success() -> None:
    refinement = {
        "skill": "place",
        "trigger": "previous drop was beside the target",
        "check": "object pixel vs target pixel before release",
        "action": "switch to overhead target pixel and align 1 cm",
    }
    controller = FakeController(
        [
            {
                "task_success": False,
                "verified_success": False,
                "failed_reason": "beside target",
                "refinement": refinement,
                "lesson": "use overhead target pixel",
            },
            {"task_success": True, "verified_success": True},
        ]
    )
    outcome = run_with_retries(controller, "stack", max_retries=5, success_criterion="task_success")
    assert outcome.success is True
    assert outcome.attempts_used == 2
    assert outcome.reflection_helped is True
    assert outcome.attempts[0]["new_refinements"]
    assert outcome.attempts[0]["new_refinements"][0]["skill"] == "place"
    assert any(
        r["action"] == "switch to overhead target pixel and align 1 cm"
        for r in outcome.attempts[1]["skill_refinements"]
    )
    assert outcome.attempts[1]["new_refinements"] == []


def test_resolve_max_retries_defaults_50_and_validates(monkeypatch) -> None:
    monkeypatch.delenv("LLM_ROBOT_MAX_RETRIES", raising=False)
    assert DEFAULT_MAX_RETRIES == 50
    assert resolve_max_retries() == 50
    monkeypatch.setenv("LLM_ROBOT_MAX_RETRIES", "7")
    assert resolve_max_retries() == 7
    assert resolve_max_retries(2) == 2
    with pytest.raises(ValueError):
        resolve_max_retries(-1)
    with pytest.raises(ValueError):
        resolve_max_retries("many")
    with pytest.raises(ValueError):
        run_with_retries(FakeController([]), "x", success_criterion="bogus")


def test_spatial_avoid_matcher_and_retry_loop_guards() -> None:
    # 1) An exact repeated failed pick target is detected (within 4 mm).
    plan = SimpleNamespace(
        steps=[
            SimpleNamespace(
                type="pick", params={"target_xyz": [0.1001, 0.2, 0.03]}
            )
        ]
    )
    avoid = [{"type": "pick", "target_xyz": [0.1, 0.2, 0.03]}]
    assert _plan_repeats_avoided(plan, avoid) == avoid[0]
    assert _plan_repeats_avoided(plan, [{"type": "place", "target_xyz": [0.1, 0.2, 0.03]}]) is None

    # 1b) Spatial memory protects the verified top-face anchor: a base-level
    # place click (z 0.027 vs top z 0.049) is rejected, while the top point is
    # accepted; an air-level pick (z 0.121 vs grasp anchor 0.019) is rejected.
    anchors = [
        {
            "kind": "place", "object": "blue cube top face", "surface": "top",
            "target_xyz": [0.6, 0.095, 0.049], "confidence": 0.94,
        },
        {
            "kind": "object", "object": "blue cube", "surface": "base",
            "target_xyz": [0.604, 0.099, 0.009], "confidence": 0.85,
        },
        {
            "kind": "target", "object": "blue cube",
            "target_xyz": [0.615, 0.098, 0.051], "confidence": 0.4,
        },
        {
            "kind": "grasp", "object": "red cube", "surface": "center",
            "target_xyz": [0.409, 0.167, 0.019], "confidence": 0.98,
        },
    ]
    low_place = SimpleNamespace(
        steps=[
            SimpleNamespace(
                type="place",
                params={"label": "blue cube", "target_xyz": [0.566, 0.099, 0.027]},
            )
        ]
    )
    assert _spatial_anchor_conflict(low_place, anchors)["type"] == "place"
    good_place = SimpleNamespace(
        steps=[
            SimpleNamespace(
                type="place",
                params={"label": "blue cube", "target_xyz": [0.600, 0.095, 0.049]},
            )
        ]
    )
    assert _spatial_anchor_conflict(good_place, anchors) is None
    hover_place = SimpleNamespace(
        steps=[
            SimpleNamespace(
                type="place",
                params={"label": "blue cube", "target_xyz": [0.612, 0.100, 0.133]},
            )
        ]
    )
    hover_conflict = _spatial_anchor_conflict(hover_place, anchors)
    assert hover_conflict["type"] == "place"
    assert "hover" in hover_conflict["reason"]
    air_pick = SimpleNamespace(
        steps=[
            SimpleNamespace(
                type="pick",
                params={"label": "red cube", "target_xyz": [0.5637, -0.019, 0.121]},
            )
        ]
    )
    assert _spatial_anchor_conflict(air_pick, anchors)["type"] == "pick"
    assert _spatial_anchor_conflict(good_place, anchors[:1]) is None

    # 2) HTTP 402 / Insufficient Balance must stop immediately, never retry.
    class FatalController(FakeController):
        def start(self, instruction):
            raise RuntimeError(
                "DeepSeek HTTP 402: Insufficient Balance (insufficient_balance_error)"
            )

    assert _is_fatal_api_error("DeepSeek HTTP 402: Insufficient Balance") is True
    fatal = FatalController([])
    fatal_outcome = run_with_retries(
        fatal, "stack", max_retries=50, success_criterion="verified"
    )
    assert fatal_outcome.attempts_used == 1
    assert fatal_outcome.stopped_reason == "api_unavailable_balance"
    assert fatal.reset_calls == []

    # 3) The identical failing plan repeated K times stops instead of burning
    #    the whole retry budget.
    class StagnantController(FakeController):
        def start(self, instruction):
            self.attempt += 1
            self.runner.verified_success = False
            return SimpleNamespace(
                plan=SimpleNamespace(
                    steps=[
                        SimpleNamespace(
                            type="pick",
                            params={
                                "camera": "front",
                                "pixel": [97.0, 160.0],
                                "target_xyz": [0.5637, -0.019, 0.121],
                            },
                        )
                    ]
                )
            )

    stagnant = StagnantController([{}] * 20)
    stagnant_outcome = run_with_retries(
        stagnant,
        "stack",
        max_retries=10,
        success_criterion="verified",
        max_stagnant_attempts=3,
    )
    assert stagnant_outcome.success is False
    assert stagnant_outcome.attempts_used == 3
    assert stagnant_outcome.stopped_reason == "stagnant_same_plan"


def test_llm_authored_playbook_and_outcome_ledger_are_parsed_and_rendered() -> None:
    """Convergence/speed is LLM-owned: store its playbook, show it the ledger."""
    import json as _json

    from llm_robot.agent.orchestrator import DemoController
    from llm_robot.agent.real_parser import parse_real_reflection_response
    from llm_robot.agent.real_prompts import format_outcome_ledger

    reflection = parse_real_reflection_response(
        _json.dumps(
            {
                "outcome": "success",
                "lesson": "two-view pick then higher hover",
                "next_time": "repeat and remove extra correction",
                "skill_tips": {"place": "hover high"},
                "refined_skill": {
                    "skill": "place",
                    "trigger": "after a firm pick",
                    "check": "held cube centred over target",
                    "action": "hover high and apply one small correction",
                },
                "playbook": {
                    "decision": "speed_optimize",
                    "recipe": "wrist+front pick; overhead+front place at high hover",
                    "active_skills": [
                        {
                            "skill": "pick",
                            "trigger": "red cube on table",
                            "check": "cube between pads, closedness 0.5-0.65",
                            "action": "wrist+front centre pick",
                        },
                        {
                            "skill": "place",
                            "trigger": "after firm pick",
                            "check": "held cube centred over blue cube",
                            "action": "hover high, one small correction, release",
                        },
                    ],
                    "speed_goal": "fewer than 2 replans and 1 alignment correction",
                    "reason": "2 prior rounds succeeded with wrist+front pick; the faster trial used 1 correction",
                },
                "common_skills": [
                    {
                        "skill": "pick",
                        "trigger": "cube visible in wrist and front views",
                        "check": "cube between pads and closedness mid-range",
                        "action": "re-read current cube centre, pick, verify held before carrying",
                        "why_general": "image- and proprioception-based, no absolute coordinates",
                    }
                ],
                "abstract_principles": [
                    {
                        "principle": "re-establish camera geometry on a new robot before forcing a source camera pair; verify two-view consistency",
                        "why_general": "applies to any arm/camera calibration, not one pixel pair",
                    }
                ],
            }
        )
    )
    assert reflection["refined_skill"]["skill"] == "place"
    pb = reflection["playbook"]
    assert pb["decision"] == "speed_optimize"
    assert pb["recipe"].startswith("wrist+front pick")
    assert len(pb["active_skills"]) == 2
    assert pb["active_skills"][0]["skill"] == "pick"
    assert pb["speed_goal"].startswith("fewer than 2 replans")
    assert "faster trial" in pb["reason"]
    common = reflection["common_skills"]
    assert len(common) == 1 and common[0]["skill"] == "pick"
    assert "no absolute coordinates" in common[0]["why_general"]
    assert reflection["abstract_principles"][0]["principle"].startswith("re-establish camera")

    malformed = parse_real_reflection_response(
        _json.dumps({"outcome": "partial", "playbook": {"decision": "force_my_recipe"}})
    )
    assert malformed["playbook"] == {}

    # Controller ledger is information only; it does not select a recipe.
    controller = object.__new__(DemoController)
    controller.max_outcome_history = 8
    controller.round_history = [
        {
            "round": 6,
            "verified_success": False,
            "steps": 4,
            "replans": 3,
            "alignment_checks": 2,
            "alignment_corrections": 2,
            "simulation_time_s": 18.5,
            "reflection": {
                "outcome": "failure",
                "lesson": "cube slipped during lateral nudge",
                "refined_skill": {"skill": "place", "action": "avoid repeated y nudges"},
            },
        },
        {
            "round": 7,
            "verified_success": True,
            "steps": 2,
            "replans": 1,
            "alignment_checks": 1,
            "alignment_corrections": 0,
            "simulation_time_s": 10.9,
            "reflection": {
                "outcome": "success",
                "lesson": "high hover with wrist+front pick worked",
                "refined_skill": {"skill": "place", "action": "hover high and release promptly"},
            },
        },
    ]
    ledger = controller._outcome_ledger()
    assert [row["round"] for row in ledger] == [6, 7]
    assert ledger[-1]["outcome"] == "success"
    assert ledger[-1]["steps"] == 2 and ledger[-1]["simulation_time_s"] == 10.9
    assert ledger[-1]["refined_action"] == "hover high and release promptly"
    rendered = format_outcome_ledger(ledger)
    assert "round 6: failure" in rendered and "round 7: success" in rendered
    assert "steps=2" in rendered and "sim_time=10.9s" in rendered

    # Semantic memory transfer: playbook/rules/lessons only, never coordinates,
    # targets, conversation or outcome ledger from the source embodiment.
    controller.sim = SimpleNamespace(env_name="stack")
    controller.manipulator = "franka"
    controller.gripper = "robotiq"
    controller._instruction = "stack red on blue"
    controller.playbook = pb
    controller.skill_refinements = [
        {
            "round": 7,
            "skill": "place",
            "trigger": "after firm pick",
            "check": "red cube centered over blue",
            "action": "hover high and release promptly",
        }
    ]
    controller.lessons = ["hover high; do not nudge repeatedly"]
    controller.common_skills = common
    controller.abstract_principles = reflection["abstract_principles"]
    controller.transfer_source = ""
    memory = controller.export_memory()
    assert memory["playbook"]["decision"] == "speed_optimize"
    assert memory["skill_refinements"][0]["skill"] == "place"
    assert memory["lessons"]
    assert memory["common_skills"][0]["skill"] == "pick"
    assert memory["abstract_principles"][0]["principle"].startswith("re-establish camera")
    assert not ({"targets", "conversation", "round_history", "tcp_trace"} & set(memory))

    target = object.__new__(DemoController)
    target.max_lessons = 6
    target.playbook = {}
    target.skill_refinements = []
    target.lessons = []
    target.common_skills = []
    target.abstract_principles = []
    target.transfer_source = ""
    counts = target.import_memory(memory, source="stack/franka+robotiq")
    assert counts == {
        "playbook": len(pb),
        "common_skills": 1,
        "abstract_principles": 1,
        "skill_refinements": 1,
        "lessons": 1,
    }
    assert target.playbook["decision"] == "speed_optimize"
    assert target.skill_refinements[0]["action"] == "hover high and release promptly"
    assert target.common_skills[0]["skill"] == "pick"
    assert target.abstract_principles[0]["principle"].startswith("re-establish camera")
    assert target.transfer_source == "stack/franka+robotiq"
