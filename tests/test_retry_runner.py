"""Task-level retry loop with reflection/skill memory preserved across resets."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from llm_robot.agent.retry_runner import (
    DEFAULT_MAX_RETRIES,
    resolve_max_retries,
    run_with_retries,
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


def test_proven_recipe_freezes_on_success_and_only_faster_success_replaces() -> None:
    """Learning must converge: failures never overwrite a proven recipe; only
    a faster verified success replaces it; planning hides failure noise."""
    from llm_robot.agent.orchestrator import DemoController
    from llm_robot.agent.real_prompts import format_skill_refinements

    class _Runner:
        def __init__(self):
            self.steps = 3
            self.sim_time = 10.0
            self.alignment_history = []
            self.logs = []

        def metrics(self):
            return {"steps": self.steps, "simulation_time_s": self.sim_time}

        def log(self, kind, message):
            self.logs.append((kind, message))

    controller = object.__new__(DemoController)
    controller.runner = _Runner()
    controller.turn_count = 0
    controller._instruction = "stack red on blue"
    controller.skill_refinements = []
    controller.proven_skills = []
    controller.proven_instruction = ""
    controller.proven_review = []
    controller.best_success = {}
    controller.conversation = []

    def add_success_round(*, steps: int, replans: int, align: list, action: str, sim: float) -> None:
        controller.turn_count += 1
        controller.runner.steps = steps
        controller.runner.sim_time = sim
        controller.runner.alignment_history = align
        controller.replans = replans
        controller.skill_refinements.append(
            {
                "round": controller.turn_count,
                "skill": "pick",
                "trigger": "fresh wrist view",
                "check": "wrist+front pair",
                "action": action,
            }
        )
        controller.conversation = [
            {"role": "user", "content": f"success review round {controller.turn_count}"},
            {"role": "assistant", "content": f"proven lesson {controller.turn_count}"},
        ]
        controller._maybe_promote_success_recipe(True)

    # Round 1: first verified success → proven recipe cost (3, 2+1=3, 10.0).
    add_success_round(
        steps=3,
        replans=2,
        align=[{"aligned": False}, {"aligned": True}],
        action="wrist+front centre pick",
        sim=10.0,
    )
    assert [r["action"] for r in controller.proven_skills] == ["wrist+front centre pick"]
    assert controller.proven_skills[0]["proven"] is True
    assert controller.proven_instruction == "stack red on blue"
    assert controller.best_success["cost"] == [3, 3, 10.0]
    assert "PROVEN" in controller.runner.logs[-1][1]
    p_review, p_rules = controller._plan_memory([{"role": "user", "content": "old failure"}])
    assert p_review == controller.proven_review
    assert p_rules[0]["action"] == "wrist+front centre pick"
    assert p_rules[-1]["skill"] == "best_recipe" and p_rules[-1]["proven"] is True
    assert "[pick] [PROVEN]" in format_skill_refinements(p_rules)

    # Round 2: failure adds a loud exploratory rule; it must not replace the recipe.
    controller.turn_count += 1
    controller.runner.alignment_history = []
    controller.replans = 3
    controller.skill_refinements.append(
        {
            "round": controller.turn_count,
            "skill": "pick",
            "trigger": "after a failed place",
            "check": "nudge",
            "action": "ping-pong ±2cm nudge (exploratory failure rule)",
        }
    )
    controller.conversation += [
        {"role": "user", "content": "failed review round 2"},
        {"role": "assistant", "content": "failed lesson round 2"},
    ]
    before = [dict(item) for item in controller.proven_skills]
    controller._maybe_promote_success_recipe(False)
    assert controller.proven_skills == before
    p_review, p_rules = controller._plan_memory([{"role": "user", "content": "round 2 failure"}])
    assert not any("ping-pong" in r["action"] for r in p_rules)
    assert any(r["action"] == "wrist+front centre pick" for r in p_rules)
    assert "失败探索规则不会覆盖" in controller.runner.logs[-1][1]

    # Round 3: a verified success with MORE steps (4 > 3) is slower → keep old best.
    add_success_round(
        steps=4,
        replans=0,
        align=[],
        action="slow four-step recipe",
        sim=7.0,
    )
    assert controller.proven_skills[0]["action"] == "wrist+front centre pick"
    assert controller.best_success["round"] == 1
    assert "未更快" in controller.runner.logs[-1][1]

    # Round 4: fewer steps + corrections → new best recipe promotes.
    add_success_round(
        steps=2,
        replans=1,
        align=[{"aligned": False}, {"aligned": True}],
        action="fast two-step recipe",
        sim=6.0,
    )
    assert controller.proven_skills[0]["action"] == "fast two-step recipe"
    assert controller.best_success["cost"] == [2, 2, 6.0]
    assert controller.best_success["round"] == 4

    # Round 5: same steps but more replans → slower than best, keep fast recipe.
    add_success_round(
        steps=2,
        replans=2,
        align=[{"aligned": False}, {"aligned": True}],
        action="same-step slower recipe",
        sim=5.0,
    )
    assert controller.proven_skills[0]["action"] == "fast two-step recipe"
    assert controller.best_success["round"] == 4

    # A different instruction must not inherit this instruction's proven recipe.
    controller._instruction = "pick up the mug"
    other_review, other_rules = controller._plan_memory([{"role": "user", "content": "other"}])
    assert other_review == [{"role": "user", "content": "other"}]
    assert not any(r.get("proven") for r in other_rules)
