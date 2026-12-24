"""Tests for the stage-1 planner, flow expert, tokenizer and execution runtime."""

from __future__ import annotations

import json
import os

import numpy as np
import pytest
import torch

from llm_robot.actions.flow_expert import (
    ExpertConfig,
    FlowActionExpert,
    generate_reach_dataset,
    train_flow_expert,
)
from llm_robot.actions.tokenizer import DiscreteActionTokenizer, estimate_autoregressive_latency
from llm_robot.config import LLMSettings, RobotSettings
from llm_robot.execution.runtime import RobotRuntime
from llm_robot.planning.deepseek_client import DeepSeekAPIError, DeepSeekClient
from llm_robot.planning.planner import (
    DeepSeekPlanner,
    PlannerError,
    RuleBasedPlanner,
    build_stage1_prompt,
    parse_stage1_response,
    validate_steps,
)
from llm_robot.robot.sim_arm import SimArm


@pytest.fixture(scope="module")
def small_expert() -> FlowActionExpert:
    torch.manual_seed(0)
    arm = SimArm()
    config = ExpertConfig(chunk_horizon=6, chunk_dt=0.05, hidden_dim=64, depth=2, flow_steps=6)
    dataset = generate_reach_dataset(arm, num_pairs=120, seed=1, chunk_horizon=6, chunk_dt=0.05)
    return train_flow_expert(config, dataset, steps=300, batch_size=64, seed=0)


class TestTok:
    def test_round_trip_and_quantization_error(self) -> None:
        tokenizer = DiscreteActionTokenizer()
        positions = np.array([[0.0, 0.5, -1.0], [1.2, -0.4, 0.3]])
        tokens = tokenizer.encode_positions(positions)
        decoded = tokenizer.decode_positions(tokens, horizon=2)
        assert tokens.shape == positions.shape
        assert np.max(np.abs(decoded - positions)) <= 0.011
        report = tokenizer.quantization_report(positions)
        assert report["tokens_per_chunk"] == 6
        assert report["max_abs_error_rad"] <= 0.011

    def test_text_token_vocabulary_roundtrip(self) -> None:
        tokenizer = DiscreteActionTokenizer()
        positions = np.array([[0.1, 0.2, 0.3]])
        ids = tokenizer.encode_text_tokens(positions)
        assert all(i >= tokenizer.vocab_offset for i in ids)
        restored = tokenizer.decode_text_tokens(ids, horizon=1)
        assert np.max(np.abs(restored - positions)) <= 0.011

    def test_autoregressive_latency_exceeds_chunk_duration(self) -> None:
        report = estimate_autoregressive_latency(horizon=10, joint_dim=3, tokens_per_second=10.0, chunk_duration_s=0.5)
        assert report["tokens_per_chunk"] == 30
        assert report["estimated_latency_s"] == 3.0
        assert report["real_time_capable"] is False


class TestFlowExpert:
    def test_sample_shape_range_and_reproducibility(self, small_expert: FlowActionExpert) -> None:
        q = np.array([0.1, -0.2, 0.3])
        qd = np.zeros(3)
        target = np.array([0.4, -0.3, 0.2])
        gen_a = torch.Generator().manual_seed(7)
        gen_b = torch.Generator().manual_seed(7)
        chunk_a = small_expert.sample(q, qd, target, generator=gen_a)
        chunk_b = small_expert.sample(q, qd, target, generator=gen_b)
        assert chunk_a.positions.shape == (6, 3)
        assert chunk_a.dt == 0.05
        assert np.all(np.isfinite(chunk_a.positions))
        assert np.array_equal(chunk_a.positions, chunk_b.positions)
        assert chunk_a.horizon == 6 and chunk_a.duration_s == pytest.approx(0.3)

    def test_save_load_roundtrip(self, small_expert: FlowActionExpert, tmp_path) -> None:
        path = tmp_path / "expert.pt"
        small_expert.save(path)
        restored = FlowActionExpert.load(path)
        gen = torch.Generator().manual_seed(3)
        a = small_expert.sample(np.zeros(3), np.zeros(3), np.array([0.2, 0.2, 0.2]), generator=gen)
        gen2 = torch.Generator().manual_seed(3)
        b = restored.sample(np.zeros(3), np.zeros(3), np.array([0.2, 0.2, 0.2]), generator=gen2)
        assert np.allclose(a.positions, b.positions)

    def test_generated_chunks_are_smooth(self) -> None:
        arm = SimArm()
        dataset = generate_reach_dataset(arm, num_pairs=6, seed=2, chunk_horizon=6, chunk_dt=0.05)
        diffs = np.diff(dataset["chunks"], axis=1)
        assert np.isfinite(diffs).all()
        assert float(dataset["chunks"].max()) < 2.7


class TestPlannerDiscovery:
    def test_valid_response(self) -> None:
        raw = json.dumps(
            {
                "text": "Reach then close",
                "steps": [
                    {"type": "reach", "params": {"x": 0.2, "y": -0.3}},
                    {"type": "grip", "params": {"value": 1.0}},
                ],
            }
        )
        plan = parse_stage1_response(raw, latency_ms=12.5)
        assert plan.source == "deepseek"
        assert [step.type for step in plan.steps] == ["reach", "grip"]
        assert plan.steps[0].params == {"x": 0.2, "y": -0.3}
        assert plan.latency_ms == 12.5

    def test_extracts_json_from_markdown_fence(self) -> None:
        raw = '```json\n{"text": "stop", "steps": [{"type": "stop", "params": {}}]}\n```'
        plan = parse_stage1_response(raw)
        assert plan.steps[0].type == "stop"

    @pytest.mark.parametrize(
        "raw",
        [
            "not json at all",
            json.dumps({"steps": []}),
            json.dumps({"steps": [{"type": "launch", "params": {}}]}),
            json.dumps({"steps": [{"type": "reach", "params": {"x": 5.0, "y": 0.0}}]}),
            json.dumps({"steps": [{"type": "reach", "params": {"x": 0.1}}]}),
            json.dumps({"steps": [{"type": "grip", "params": {"value": "tight"}}]}),
        ],
    )
    def test_invalid_responses_raise_planner_error(self, raw: str) -> None:
        with pytest.raises(PlannerError):
            parse_stage1_response(raw)

    def test_prompt_contains_state_and_instruction(self) -> None:
        arm = SimArm()
        obs = arm.observation()
        messages = build_stage1_prompt("Move to (0.1, 0.2)", obs, history=["reach"])
        assert messages[0]["role"] == "system"
        assert "Move to (0.1, 0.2)" in messages[1]["content"]
        assert "Current observation" in messages[1]["content"]
        assert "gripper=" in messages[1]["content"]

    def test_validate_steps_clamps_and_rejects_oversize(self) -> None:
        steps = validate_steps([{"type": "grip", "params": {"value": 3.0}}, {"type": "wait", "params": {"duration_s": -2}}])
        assert steps[0].params["value"] == 1.0
        assert steps[1].params["duration_s"] == 0.0
        with pytest.raises(PlannerError):
            validate_steps([{"type": "stop", "params": {}}] * 9)

    def test_rule_planner_handles_compound_instructions(self) -> None:
        arm = SimArm()
        obs = arm.observation()
        planner = RuleBasedPlanner()
        plan = planner.plan("Move to (0.30, -0.25), close the gripper, then return home.", obs)
        assert [step.type for step in plan.steps] == ["reach", "grip", "home"]
        assert plan.steps[0].params == {"x": 0.3, "y": -0.25}
        assert plan.steps[1].params == {"value": 1.0}

    def test_rule_planner_wait_parses_duration(self) -> None:
        arm = SimArm()
        plan = RuleBasedPlanner().plan("Move to (-0.20, -0.45), wait 0.3 seconds, then return home.", arm.observation())
        wait = [step for step in plan.steps if step.type == "wait"][0]
        assert wait.params["duration_s"] == pytest.approx(0.3)


class FakeResponse:
    def __init__(self, status_code: int, text: str) -> None:
        self.status_code = status_code
        self.text = text

    def json(self):
        return json.loads(self.text)


class FakeHTTP:
    def __init__(self, responses: list[FakeResponse]) -> None:
        self.responses = list(responses)
        self.calls = []

    def post(self, url, headers=None, json=None):
        self.calls.append({"url": url, "headers": headers, "json": json})
        return self.responses.pop(0)

    def close(self) -> None:
        pass


class TestDeepSeekClient:
    def test_missing_key_raises_without_network(self) -> None:
        settings = LLMSettings(api_key="", base_url="https://api.deepseek.com")
        client = DeepSeekClient(settings, http_client=FakeHTTP([]))
        with pytest.raises(DeepSeekAPIError, match="DEEPSEEK_API_KEY"):
            client.chat([{"role": "user", "content": "hi"}])

    def test_headers_body_and_json_mode(self) -> None:
        settings = LLMSettings(api_key="sk-test-123456", base_url="https://api.deepseek.com", model="deepseek-chat")
        body = {"choices": [{"message": {"content": '{"text":"ok","steps":[{"type":"stop","params":{}}]}'}}]}
        http = FakeHTTP([FakeResponse(200, json.dumps(body))])
        client = DeepSeekClient(settings, http_client=http)
        reply = client.complete([{"role": "user", "content": "plan"}], json_mode=True)
        assert "stop" in reply
        call = http.calls[0]
        assert call["url"] == "https://api.deepseek.com/chat/completions"
        assert call["headers"]["Authorization"] == "Bearer sk-test-123456"
        assert call["json"]["response_format"] == {"type": "json_object"}
        assert call["json"]["model"] == "deepseek-chat"
        assert call["json"]["stream"] is False

    def test_retries_retryable_status_then_succeeds(self) -> None:
        settings = LLMSettings(api_key="sk-test-123456", max_retries=2, retry_backoff_s=0.0)
        ok = {"choices": [{"message": {"content": "pong"}}]}
        http = FakeHTTP([FakeResponse(429, "rate limited"), FakeResponse(200, json.dumps(ok))])
        client = DeepSeekClient(settings, http_client=http)
        assert client.complete([{"role": "user", "content": "ping"}]) == "pong"
        assert len(http.calls) == 2

    def test_non_retryable_error_fails_fast(self) -> None:
        settings = LLMSettings(api_key="sk-test-123456", max_retries=3, retry_backoff_s=0.0)
        http = FakeHTTP([FakeResponse(401, "unauthorized")])
        client = DeepSeekClient(settings, http_client=http)
        with pytest.raises(DeepSeekAPIError) as info:
            client.complete([{"role": "user", "content": "ping"}])
        assert info.value.status_code == 401
        assert len(http.calls) == 1

    def test_reasoning_model_empty_content_retries_with_bigger_budget(self) -> None:
        # deepseek-flash spends the budget on reasoning_content; with a small
        # max_tokens the content is empty and finish_reason == "length".
        settings = LLMSettings(api_key="sk-test-123456", model="deepseek-flash", max_tokens=512)
        truncated = {
            "choices": [
                {
                    "finish_reason": "length",
                    "message": {"content": "", "reasoning_content": "thinking..."},
                }
            ]
        }
        ok = {
            "choices": [
                {
                    "finish_reason": "stop",
                    "message": {
                        "content": json.dumps(
                            {"text": "pick", "steps": [{"type": "pick", "params": {"target": "cube_a_pos"}}]}
                        )
                    },
                }
            ]
        }
        http = FakeHTTP([FakeResponse(200, json.dumps(truncated)), FakeResponse(200, json.dumps(ok))])
        client = DeepSeekClient(settings, http_client=http)
        reply = client.complete([{"role": "user", "content": "plan"}], json_mode=True)
        assert "pick" in reply
        assert len(http.calls) == 2
        assert http.calls[1]["json"]["max_tokens"] >= 1024

    def test_empty_content_without_length_raises_helpful_error(self) -> None:
        settings = LLMSettings(api_key="sk-test-123456", model="deepseek-flash")
        empty = {"choices": [{"finish_reason": "stop", "message": {"content": ""}}]}
        client = DeepSeekClient(settings, http_client=FakeHTTP([FakeResponse(200, json.dumps(empty))]))
        with pytest.raises(DeepSeekAPIError, match="empty content"):
            client.complete([{"role": "user", "content": "plan"}], json_mode=True)

    def test_planner_uses_client_and_records_latency(self) -> None:
        class FakeClient:
            def complete(self, messages, json_mode=False):
                assert json_mode is True
                return json.dumps({"text": "do it", "steps": [{"type": "home", "params": {}}]})

        plan = DeepSeekPlanner(FakeClient()).plan("go home", SimArm().observation())
        assert plan.source == "deepseek"
        assert plan.steps[0].type == "home"
        assert plan.latency_ms >= 0.0


class TestRuntime:
    def test_runtime_executes_plan_with_chunks_and_stays_smooth(self, small_expert: FlowActionExpert) -> None:
        arm = SimArm()
        settings = RobotSettings(control_hz=100, chunk_hz=20, chunk_horizon=6, reach_tolerance=0.05, command_smoothing=0.6)
        runtime = RobotRuntime(arm, small_expert, RuleBasedPlanner(), settings, seed=0, record_trace=True)
        try:
            result = runtime.run("Move to (0.35, 0.25).")
        finally:
            runtime.close()
        assert result.success is True
        assert result.ticks > 0
        assert result.chunk_requests >= 1
        assert result.mean_chunk_inference_ms >= 0.0
        # 100 Hz loop never commanded a jump larger than the configured rate limit.
        assert result.max_command_step_rad <= settings.max_command_rate_rad_s / settings.control_hz + 1e-6
        assert len(result.trace) == result.ticks

    def test_runtime_handles_stop_plan(self, small_expert: FlowActionExpert) -> None:
        arm = SimArm()
        settings = RobotSettings()
        runtime = RobotRuntime(arm, small_expert, RuleBasedPlanner(), settings)
        try:
            result = runtime.run("Move to (0.4, 0.1), then stop immediately.")
        finally:
            runtime.close()
        assert result.outcomes
        assert any(outcome.step["type"] == "stop" for outcome in result.outcomes)

    def test_runtime_reports_failed_unreachable_reach(self, small_expert: FlowActionExpert) -> None:
        class Planner:
            name = "fake"

            def plan(self, instruction, obs, history=None):
                from llm_robot.planning.planner import PlanStep, Stage1Plan

                return Stage1Plan(steps=[PlanStep(type="reach", params={"x": 0.69, "y": 0.69})], text="unreachable")

        arm = SimArm()
        settings = RobotSettings(max_skill_duration_s=1.5)
        runtime = RobotRuntime(arm, small_expert, Planner(), settings)
        try:
            result = runtime.run("go far")
        finally:
            runtime.close()
        assert result.success is False
        assert result.outcomes[0].fallback is True


class TestReporting:
    def test_format_report_table_lists_every_task(self, tmp_path) -> None:
        from llm_robot.reporting import format_report_table

        report = {
            "suite_name": "unit",
            "planner_source": "rules",
            "timing_mode": "offline",
            "metrics": {"task_success": 1, "tasks": 2},
            "timing_metrics": {},
            "tasks": [
                {
                    "id": "T1_ok",
                    "instruction": "move",
                    "expected": [{"type": "reach", "params": {}}],
                    "plan_match": True,
                    "error": None,
                    "result": {
                        "instruction": "move",
                        "plan": {"source": "rules", "latency_ms": 1.0, "steps": [{"type": "reach", "params": {}}]},
                        "outcomes": [],
                        "metrics": {
                            "success": True,
                            "steps": 1,
                            "steps_succeeded": 1,
                            "simulation_time_s": 0.5,
                            "mean_chunk_inference_ms": 0.2,
                            "max_command_step_rad": 0.04,
                        },
                        "trace": [],
                    },
                },
                {"id": "T2_err", "instruction": "bad", "expected": [], "plan_match": False, "error": "boom", "result": None},
            ],
        }
        path = tmp_path / "report.json"
        path.write_text(json.dumps(report), encoding="utf-8")
        table = format_report_table(path)
        assert "T1_ok" in table
        assert "PASS" in table
        assert "T2_err" in table
        assert "ERROR" in table
        assert "reach" in table

class TestRdeAdapter:
    def test_loads_official_rde_subtasks(self) -> None:
        from llm_robot.benchmarks.rde import SCENES, load_subtasks, rde_tasks

        rows = load_subtasks()
        assert len(rows) == 60
        assert {row["scene"] for row in rows} == set(SCENES)
        tasks = rde_tasks()
        assert len(tasks) == 60
        assert tasks[0].task_id.startswith("RDE_")

    def test_scene_and_order_filters(self) -> None:
        from llm_robot.benchmarks.rde import rde_tasks

        home = rde_tasks(scene="home")
        assert len(home) == 10 and all(task.scene == "home" for task in home)
        one = rde_tasks(scene="home", orders=[1, 7])
        assert [task.order for task in one] == [1, 7]

    def test_instruction_grounds_workspace_and_stays_reachable(self) -> None:
        import math

        from llm_robot.benchmarks.rde import rde_tasks, to_suite_dict

        tasks = rde_tasks(scene="hospital", orders=[1, 5])
        suite = to_suite_dict(tasks)
        assert suite["tasks"][0]["allow_extra_steps"] is True
        assert suite["tasks"][0]["rde"]["kind"] in {"deliver", "meds", "clear"}
        for item in suite["tasks"]:
            reach_steps = [step for step in item["expect"] if step["type"] == "reach"]
            assert len(reach_steps) == 2
            for step in reach_steps:
                radius = math.hypot(step["params"]["x"], step["params"]["y"])
                assert radius < 0.70
            assert "Mapping to the planar arm" in item["instruction"]

    def test_rde_plan_match_allows_trailing_home_and_rounding(self) -> None:
        from llm_robot.benchmarks.suite import plan_matches_expectation

        expected = [
            {"type": "reach", "params": {"x": 0.216, "y": 0.042}},
            {"type": "grip", "params": {"value": 1.0}},
            {"type": "reach", "params": {"x": 0.108, "y": -0.021}},
            {"type": "grip", "params": {"value": 0.0}},
        ]
        planned = [
            {"type": "reach", "params": {"x": 0.22, "y": 0.04}},
            {"type": "grip", "params": {"value": 1.0}},
            {"type": "reach", "params": {"x": 0.11, "y": -0.02}},
            {"type": "grip", "params": {"value": 0.0}},
            {"type": "home", "params": {}},
        ]
        assert plan_matches_expectation(planned, expected, allow_extra_steps=True) is True
        assert plan_matches_expectation(planned, expected, allow_extra_steps=False) is False
        # A missing core step is still rejected.
        assert plan_matches_expectation(planned[:3], expected, allow_extra_steps=True) is False

    def test_format_rde_report_groups_by_scene(self) -> None:
        from llm_robot.benchmarks.rde import rde_tasks, to_suite_dict, format_rde_report

        suite = to_suite_dict(rde_tasks(scene="home", orders=[1, 2]))
        for task in suite["tasks"]:
            task["result"] = {
                "metrics": {"success": True, "steps_succeeded": 4, "steps": 4, "simulation_time_s": 1.0},
            }
        report = {
            "suite_name": suite["name"],
            "planner_source": "rules",
            "timing_mode": "offline",
            "metrics": {"task_success": 2, "tasks": 2},
            "timing_metrics": {"mean_planning_wall_ms": 1.0, "mean_chunk_inference_ms": 0.2},
            "tasks": suite["tasks"],
        }
        text = format_rde_report(report)
        assert "home         2/2 tasks succeeded" in text
        assert "RDE_home_d1_01" in text
        assert "Total: 2/2 succeeded" in text


class TestObjectInteraction:
    def test_objects_are_static_markers_never_grabbed(self) -> None:
        arm = SimArm()
        arm.add_object("mug", 0.22, 0.04)
        arm.reset()
        q_pick = arm.inverse_kinematics(np.array([0.22, 0.04]))
        for _ in range(200):
            arm.step(q_pick)
        for _ in range(60):
            arm.step(q_pick, gripper_cmd=1.0)
        obs = arm.observation()
        obj = obs.objects[0]
        # The kinematic arm has no contact physics, so closing the fingers must
        # not teleport the object to the gripper.
        assert "held" not in obj
        assert obj["x"] == 0.22 and obj["y"] == 0.04

    def test_reset_restores_object_initial_position(self) -> None:
        arm = SimArm()
        arm.add_object("cup", 0.15, 0.10)
        arm.reset()
        obj = arm.observation().objects[0]
        assert obj["x"] == 0.15 and obj["y"] == 0.10

    def test_runtime_trace_records_object_state(self, small_expert: FlowActionExpert) -> None:
        arm = SimArm()
        settings = RobotSettings(chunk_hz=20, chunk_horizon=6, reach_tolerance=0.05)
        runtime = RobotRuntime(arm, small_expert, RuleBasedPlanner(), settings, seed=0)
        try:
            result = runtime.run(
                "Move to (0.20, 0.10), close the gripper.",
                objects=[{"name": "mug", "x": 0.20, "y": 0.10, "radius": 0.022}],
            )
        finally:
            runtime.close()
        assert result.trace
        assert "objects" in result.trace[0]
        assert result.trace[0]["objects"][0]["name"] == "mug"
        assert result.trace[0]["objects"][0]["x"] == 0.20

    def test_task_object_spawns_at_pick_location(self) -> None:
        from llm_robot.benchmarks.suite import _objects_for_task

        task = {
            "id": "T",
            "expect": [
                {"type": "reach", "params": {"x": 0.22, "y": 0.04}},
                {"type": "grip", "params": {"value": 1.0}},
            ],
            "rde": {"items": ["mug"]},
        }
        objects = _objects_for_task(task)
        assert len(objects) == 1
        assert objects[0]["name"] == "mug"
        assert objects[0]["x"] == 0.22 and objects[0]["y"] == 0.04
        assert _objects_for_task({"id": "no_expect", "expect": []}) == []


class TestDemoRobotCache:
    def test_robot_cache_roundtrip(self, tmp_path, monkeypatch) -> None:
        from llm_robot.demo.app import load_robot_cache, save_robot_cache

        monkeypatch.setenv("LLM_ROBOT_DEMO_CACHE", str(tmp_path / "cache.json"))
        assert load_robot_cache() == {"last_env": "", "envs": {}}
        cache = {
            "last_env": "pick_place",
            "envs": {"pick_place": {"manipulator": "ur10", "gripper": "ability"}},
        }
        save_robot_cache(cache)
        loaded = load_robot_cache()
        assert loaded["last_env"] == "pick_place"
        assert loaded["envs"]["pick_place"] == {"manipulator": "ur10", "gripper": "ability"}

    def test_robot_cache_handles_corrupt_file(self, tmp_path, monkeypatch) -> None:
        from llm_robot.demo.app import load_robot_cache

        path = tmp_path / "cache.json"
        path.write_text("not json", encoding="utf-8")
        monkeypatch.setenv("LLM_ROBOT_DEMO_CACHE", str(path))
        assert load_robot_cache() == {"last_env": "", "envs": {}}


class TestDemoIme:
    def test_configure_ime_keeps_explicit_module(self, monkeypatch) -> None:
        from llm_robot.demo.app import configure_ime_environment

        monkeypatch.setenv("QT_IM_MODULE", "ibus")
        assert configure_ime_environment() == "ibus"
        assert os.environ["QT_IM_MODULE"] == "ibus"

    def test_configure_ime_detects_linux_ime(self, monkeypatch) -> None:
        import shutil

        from llm_robot.demo import app

        monkeypatch.delenv("QT_IM_MODULE", raising=False)
        monkeypatch.setattr(
            shutil, "which", lambda name: "/usr/bin/fcitx5" if name == "fcitx5" else None
        )
        assert app.ime_module_available() == "fcitx"
        assert app.configure_ime_environment() == "fcitx"
        assert os.environ["QT_IM_MODULE"] == "fcitx"

    def test_no_ime_falls_back_to_paste_hint(self, monkeypatch) -> None:
        import shutil

        from llm_robot.demo import app

        monkeypatch.delenv("QT_IM_MODULE", raising=False)
        monkeypatch.setattr(shutil, "which", lambda name: None)
        assert app.ime_module_available() == ""
        assert app.configure_ime_environment() == ""
        assert "QT_IM_MODULE" not in os.environ
        assert "粘贴" in app.IME_HINT_TEXT


class TestDexSuitePlanner:
    def _targets(self) -> dict:
        return {
            "cube_pos": np.array([0.40, 0.00, 0.02]),
            "goal_pos": np.array([0.50, 0.25, 0.01]),
        }

    def _bounds(self) -> tuple[np.ndarray, np.ndarray]:
        return np.array([0.15, -0.50, -0.10]), np.array([0.65, 0.50, 0.60])

    def test_rule_planner_parses_pick_and_place(self) -> None:
        from llm_robot.demo.planner import RuleBasedDexSuitePlanner

        lo, hi = self._bounds()
        planner = RuleBasedDexSuitePlanner()
        plan = planner.plan(
            "pick the cube and place it at the goal",
            env_name="pick_place",
            tcp=np.array([0.3, 0.0, 0.4]),
            workspace_min=lo,
            workspace_max=hi,
            targets=self._targets(),
        )
        assert [step.type for step in plan.steps] == ["pick", "place"]
        assert plan.steps[0].params["target"] == "cube_pos"
        assert plan.steps[1].params["target"] == "goal_pos"

        move = planner.plan(
            "move to (0.45, 0.10, 0.35)",
            env_name="pick_place",
            tcp=np.array([0.3, 0.0, 0.4]),
            workspace_min=lo,
            workspace_max=hi,
            targets=self._targets(),
        )
        assert [step.type for step in move.steps] == ["move"]
        assert move.steps[0].params == {"x": 0.45, "y": 0.10, "z": 0.35}

        stop = planner.plan(
            "stop",
            env_name="pick_place",
            tcp=np.array([0.3, 0.0, 0.4]),
            workspace_min=lo,
            workspace_max=hi,
            targets=self._targets(),
        )
        assert [step.type for step in stop.steps] == ["stop"]

    def test_rule_planner_resolves_colour_targets(self) -> None:
        from llm_robot.demo.planner import RuleBasedDexSuitePlanner

        lo, hi = self._bounds()
        targets = {
            "cube_a_pos": np.array([0.41, 0.17, 0.02]),
            "cube_b_pos": np.array([0.61, 0.10, 0.02]),
            "cube_c_pos": np.array([0.54, -0.10, 0.02]),
        }
        planner = RuleBasedDexSuitePlanner()
        for instruction in (
            "把红色方块放到蓝色方块上",
            "pick the red cube and place it on the blue cube",
        ):
            plan = planner.plan(
                instruction,
                env_name="stack",
                tcp=np.array([0.3, 0.0, 0.4]),
                workspace_min=lo,
                workspace_max=hi,
                targets=targets,
            )
            assert [step.type for step in plan.steps] == ["pick", "place"]
            assert plan.steps[0].params["target"] == "cube_a_pos"
            assert plan.steps[1].params["target"] == "cube_b_pos"

    def test_rule_planner_uses_true_colour_labels_and_ignores_quaternions(self) -> None:
        from llm_robot.demo.planner import RuleBasedDexSuitePlanner

        lo, hi = self._bounds()
        targets = {
            "cube_a_pos": np.array([0.41, 0.17, 0.02]),
            "cube_b_pos": np.array([0.61, 0.10, 0.02]),
            "cube_c_pos": np.array([0.54, -0.10, 0.02]),
            # Quaternions leaked into the old target list and got picked as 3D goals.
            "cube_a_quat": np.array([1.0, 0.0, 0.0, 0.0]),
        }
        colors = {"cube_a_pos": "red", "cube_b_pos": "blue", "cube_c_pos": "green"}
        plan = RuleBasedDexSuitePlanner().plan(
            "把绿色方块放到红色方块上",
            env_name="stack",
            tcp=np.array([0.3, 0.0, 0.4]),
            workspace_min=lo,
            workspace_max=hi,
            targets=targets,
            target_colors=colors,
        )
        assert [step.type for step in plan.steps] == ["pick", "place"]
        assert plan.steps[0].params["target"] == "cube_c_pos"
        assert plan.steps[1].params["target"] == "cube_a_pos"

    def test_parse_plan_response_resolves_colour_names_from_model(self) -> None:
        from llm_robot.demo.planner import parse_plan_response

        lo, hi = self._bounds()
        targets = {
            "cube_a_pos": np.array([0.41, 0.17, 0.02]),
            "cube_b_pos": np.array([0.61, 0.10, 0.02]),
            "cube_c_pos": np.array([0.54, -0.10, 0.02]),
        }
        colors = {"cube_a_pos": "red", "cube_b_pos": "blue", "cube_c_pos": "green"}
        raw = json.dumps(
            {
                "text": "pick green place on red",
                "steps": [
                    {"type": "pick", "params": {"target": "green_cube"}},
                    {"type": "place", "params": {"target": "red_cube"}},
                ],
            }
        )
        plan = parse_plan_response(
            raw,
            workspace_min=lo,
            workspace_max=hi,
            targets=targets,
            target_colors=colors,
        )
        assert plan.steps[0].params["target"] == "cube_c_pos"
        assert plan.steps[1].params["target"] == "cube_a_pos"

    def test_parse_plan_response_clamps_and_validates(self) -> None:
        from llm_robot.demo.planner import parse_plan_response

        lo, hi = self._bounds()
        raw = json.dumps(
            {
                "text": "move and grip",
                "steps": [
                    {"type": "move", "params": {"x": 9.0, "y": 0.1, "z": 0.3}},
                    {"type": "grip", "params": {"value": 3.0}},
                ],
            }
        )
        plan = parse_plan_response(
            raw,
            workspace_min=lo,
            workspace_max=hi,
            targets=self._targets(),
            latency_ms=5.0,
        )
        assert plan.source == "deepseek"
        assert plan.steps[0].params["x"] == hi[0]
        assert plan.steps[1].params["value"] == 1.0
        assert plan.latency_ms == 5.0

        with pytest.raises(ValueError):
            parse_plan_response(
                json.dumps({"steps": [{"type": "launch", "params": {}}]}),
                workspace_min=lo,
                workspace_max=hi,
                targets=self._targets(),
            )

    def test_prompt_contains_environment_targets_and_tcp(self) -> None:
        from llm_robot.demo.planner import build_plan_prompt

        lo, hi = self._bounds()
        messages = build_plan_prompt(
            "pick the cube",
            env_name="pick_place",
            tcp=np.array([0.3, 0.0, 0.4]),
            workspace_min=lo,
            workspace_max=hi,
            targets=self._targets(),
        )
        assert messages[0]["role"] == "system"
        assert "pick_place" in messages[0]["content"]
        assert "cube_pos" in messages[0]["content"]
        assert "pick the cube" in messages[1]["content"]

    def test_relative_move_is_validated_and_clamped(self) -> None:
        from llm_robot.demo.planner import parse_plan_response

        lo, hi = self._bounds()
        raw = json.dumps(
            {
                "text": "nudge",
                "steps": [
                    {"type": "move", "params": {"dx": 0.0, "dy": 0.0, "dz": -0.02}},
                    {"type": "move", "params": {"relative": True, "dx": 9.0, "dy": 0.0, "dz": 0.0}},
                ],
            }
        )
        plan = parse_plan_response(
            raw,
            workspace_min=lo,
            workspace_max=hi,
            targets=self._targets(),
        )
        assert plan.steps[0].params == {"relative": True, "dx": 0.0, "dy": 0.0, "dz": -0.02}
        assert plan.steps[1].params["dx"] == 0.6

    def test_pick_on_fixed_marker_is_rejected(self) -> None:
        from llm_robot.demo.planner import parse_plan_response

        lo, hi = self._bounds()
        raw = json.dumps(
            {"text": "grab the marker", "steps": [{"type": "pick", "params": {"target": "target_pos"}}]}
        )
        with pytest.raises(ValueError):
            parse_plan_response(
                raw,
                workspace_min=lo,
                workspace_max=hi,
                targets={"target_pos": np.array([0.5, 0.0, 0.16])},
                target_graspable={"target_pos": False},
            )

    def test_rule_planner_reaches_fixed_marker_instead_of_picking(self) -> None:
        from llm_robot.demo.planner import RuleBasedDexSuitePlanner

        lo, hi = self._bounds()
        plan = RuleBasedDexSuitePlanner().plan(
            "抓住红球到空中悬停",
            env_name="reach",
            tcp=np.array([0.3, 0.0, 0.4]),
            workspace_min=lo,
            workspace_max=hi,
            targets={"target_pos": np.array([0.5, 0.0, 0.16])},
            target_graspable={"target_pos": False},
        )
        types = [step.type for step in plan.steps]
        assert "pick" not in types
        assert types[0] == "move"
        assert plan.steps[0].params["x"] == pytest.approx(0.5)
        assert any(step.type == "grip" for step in plan.steps)
        assert plan.steps[-1].type == "move" and plan.steps[-1].params.get("relative") is True

    def test_rule_feedback_retries_or_refuses_fixed_marker(self) -> None:
        from llm_robot.demo.planner import DemoPlanStep, RuleBasedDexSuitePlanner

        planner = RuleBasedDexSuitePlanner()
        pick = DemoPlanStep(type="pick", params={"target": "cube_pos"})
        retry = planner.decide_from_feedback(
            "pick the cube",
            last_step=pick,
            last_success=False,
            last_reason="grasp not acquired",
            targets={"cube_pos": np.array([0.4, 0.0, 0.02])},
            target_graspable={"cube_pos": True},
            replan_index=0,
        )
        assert retry.success is False
        assert [step.type for step in retry.steps] == ["pick"]
        assert retry.steps[0].params["target"] == "cube_pos"

        exhausted = planner.decide_from_feedback(
            "pick the cube",
            last_step=pick,
            last_success=False,
            targets={"cube_pos": np.array([0.4, 0.0, 0.02])},
            target_graspable={"cube_pos": True},
            replan_index=1,
        )
        assert exhausted.steps == []

        marker = planner.decide_from_feedback(
            "grab the red ball",
            last_step=DemoPlanStep(type="pick", params={"target": "target_pos"}),
            last_success=False,
            targets={"target_pos": np.array([0.5, 0.0, 0.16])},
            target_graspable={"target_pos": False},
            replan_index=0,
        )
        assert marker.steps == []
        assert "fixed marker" in marker.reason

        ok = planner.decide_from_feedback(
            "pick the cube",
            last_step=pick,
            last_success=True,
            targets={},
            target_graspable={},
        )
        assert ok.success is True and ok.steps == []

    def test_parse_feedback_response_with_corrective_step(self) -> None:
        from llm_robot.demo.planner import parse_feedback_response

        lo, hi = self._bounds()
        raw = json.dumps(
            {
                "success": False,
                "reason": "cube is still on the table",
                "steps": [{"type": "move", "params": {"relative": True, "dx": 0.0, "dy": 0.0, "dz": -0.02}}],
            }
        )
        decision = parse_feedback_response(
            raw,
            workspace_min=lo,
            workspace_max=hi,
            targets=self._targets(),
        )
        assert decision.success is False
        assert "still on the table" in decision.reason
        assert decision.steps[0].type == "move"
        assert decision.steps[0].params["relative"] is True

        done = parse_feedback_response(
            json.dumps({"success": True, "reason": "cube is at the goal", "steps": []}),
            workspace_min=lo,
            workspace_max=hi,
            targets=self._targets(),
        )
        assert done.success is True and done.steps == []

    def test_tiered_models_routed_by_stage(self) -> None:
        from llm_robot.config import LLMSettings
        from llm_robot.demo.planner import DemoPlanStep, DexSuitePlanner

        lo, hi = self._bounds()
        # Same model for every stage; only the thinking switch differs.
        settings = LLMSettings(
            api_key="test-key",
            model="deepseek-flash",
            thinking=True,
            supervisor_thinking=False,
        )
        assert settings.tiered is True
        assert settings.supervisor.model == "deepseek-flash"
        assert settings.supervisor.thinking is False

        calls: list[tuple[str, bool]] = []
        replies = {
            True: [
                json.dumps(
                    {
                        "text": "pick the cube",
                        "steps": [{"type": "pick", "params": {"target": "cube_pos"}}],
                    }
                ),
                json.dumps({"aligned": True, "reason": "cube is lifted", "steps": []}),
            ],
            False: [
                json.dumps({"success": False, "reason": "grasp slipped", "steps": []}),
            ],
        }

        class _FakeClient:
            def __init__(self, client_settings) -> None:
                self.settings = client_settings

            def complete(self, messages, json_mode: bool = False) -> str:
                calls.append((self.settings.model, self.settings.thinking))
                return replies[self.settings.thinking].pop(0)

            def close(self) -> None:
                pass

        planner = DexSuitePlanner(
            llm_settings=settings,
            use_deepseek=True,
            client_factory=_FakeClient,
        )
        plan = planner.plan(
            "pick the cube",
            env_name="pick_place",
            tcp=np.array([0.3, 0.0, 0.4]),
            workspace_min=lo,
            workspace_max=hi,
            targets=self._targets(),
            target_graspable={"cube_pos": True, "goal_pos": False},
        )
        assert plan.source == "deepseek" and plan.model == "deepseek-flash"
        assert plan.thinking is True
        assert [step.type for step in plan.steps] == ["pick"]

        # Per-step supervision runs with thinking turned OFF (same model).
        decision = planner.decide_from_feedback(
            "pick the cube",
            last_step=DemoPlanStep(type="pick", params={"target": "cube_pos"}),
            last_success=False,
            last_reason="grasp not acquired",
            env_name="pick_place",
            tcp=np.array([0.3, 0.0, 0.4]),
            workspace_min=lo,
            workspace_max=hi,
            targets=self._targets(),
        )
        assert decision.source == "deepseek" and decision.model == "deepseek-flash"
        assert decision.thinking is False

        # The final check switches thinking back ON.
        verdict = planner.verify_completion(
            "pick the cube",
            trace=["pick {'target': 'cube_pos'} -> ok"],
            env_name="pick_place",
            tcp=np.array([0.3, 0.0, 0.4]),
            workspace_min=lo,
            workspace_max=hi,
            targets=self._targets(),
            target_graspable={"cube_pos": True, "goal_pos": False},
        )
        assert verdict.success is True
        assert verdict.model == "deepseek-flash" and verdict.thinking is True
        assert calls == [
            ("deepseek-flash", True),
            ("deepseek-flash", False),
            ("deepseek-flash", True),
        ]

    def test_request_body_switches_thinking_on_the_same_model(self) -> None:
        from llm_robot.config import LLMSettings
        from llm_robot.planning.deepseek_client import DeepSeekClient

        messages = [{"role": "user", "content": "hi"}]
        settings = LLMSettings(
            api_key="test-key",
            model="deepseek-flash",
            thinking=True,
            reasoning_effort="high",
            supervisor_thinking=False,
        )
        planner_client = DeepSeekClient(settings)
        supervisor_client = DeepSeekClient(settings.supervisor)
        try:
            planned = planner_client._body(messages, True, None)
            assert planned["model"] == "deepseek-flash"
            assert planned["thinking"] == {"type": "enabled"}
            assert planned["reasoning_effort"] == "high"
            assert "temperature" not in planned  # ignored by the API in thinking mode

            supervised = supervisor_client._body(messages, True, None)
            assert supervised["model"] == "deepseek-flash"
            assert supervised["thinking"] == {"type": "disabled"}
            assert "reasoning_effort" not in supervised
            assert supervised["temperature"] == settings.temperature

            # Per-request override still works for callers that want it.
            disabled = planner_client._body(messages, True, None, thinking=False)
            assert disabled["thinking"] == {"type": "disabled"}
            effort = planner_client._body(
                messages, True, None, thinking=True, reasoning_effort="low"
            )
            assert effort["reasoning_effort"] == "low"
        finally:
            planner_client.close()
            supervisor_client.close()

    def test_verify_prompt_asks_for_alignment_and_lists_trace(self) -> None:
        from llm_robot.demo.planner import build_verify_prompt, parse_verify_response

        lo, hi = self._bounds()
        messages = build_verify_prompt(
            "place the cube beside the goal",
            env_name="pick_place",
            tcp=np.array([0.577, 0.358, 0.13]),
            workspace_min=lo,
            workspace_max=hi,
            targets=self._targets(),
            target_graspable={"cube_pos": True, "goal_pos": False},
            state={
                "tcp": [0.577, 0.358, 0.13],
                "gripper": 0.0,
                "targets": {"cube_pos": [0.574, 0.350, 0.019], "goal_pos": [0.637, 0.358, 0.01]},
                "objects": [[0.574, 0.350, 0.019]],
                "task_success": False,
                "place_target": [0.577, 0.358, 0.021],
            },
            trace=["pick {'target': 'cube_pos'} -> ok", "place {'target': 'goal_pos'} -> ok"],
        )
        system = messages[0]["content"]
        assert "FINAL verification" in system
        user = messages[-1]["content"]
        assert "Executed plan:" in user
        assert "place {'target': 'goal_pos'} -> ok" in user
        assert "intended place target (offset applied)" in user

        decision = parse_verify_response(
            json.dumps({"aligned": False, "reason": "cube still on the table", "steps": []}),
            workspace_min=lo,
            workspace_max=hi,
            targets=self._targets(),
            model="deepseek-reasoner",
        )
        assert decision.success is False and decision.model == "deepseek-reasoner"
        ok = parse_verify_response(
            json.dumps({"aligned": True, "reason": "done", "steps": []}),
            workspace_min=lo,
            workspace_max=hi,
            targets=self._targets(),
        )
        assert ok.success is True

    def test_feedback_prompt_contains_state_summary(self) -> None:
        from llm_robot.demo.planner import build_feedback_prompt

        lo, hi = self._bounds()
        messages = build_feedback_prompt(
            "pick the cube",
            env_name="pick_place",
            tcp=np.array([0.3, 0.0, 0.4]),
            workspace_min=lo,
            workspace_max=hi,
            targets=self._targets(),
            target_graspable={"cube_pos": True, "goal_pos": False},
            state={
                "last_step": {"type": "pick", "params": {"target": "cube_pos"}},
                "last_success": False,
                "last_reason": "grasp not acquired",
                "tcp": [0.3, 0.0, 0.4],
                "gripper": 0.7,
                "targets": {"cube_pos": [0.4, 0.0, 0.02], "goal_pos": [0.5, 0.25, 0.01]},
                "target_graspable": {"cube_pos": True, "goal_pos": False},
                "objects": [[0.4, 0.0, 0.02]],
                "task_success": False,
                "held": True,
            },
        )
        system = messages[0]["content"]
        assert "success" in system and "relative" in system
        assert "graspable object" in system and "fixed marker" in system
        feedback = messages[-1]["content"]
        assert "State feedback" in feedback
        assert "last_success: False" in feedback or "success: False" in feedback
        assert "distance=" in feedback
        assert "graspable object" in feedback and "fixed marker" in feedback
        assert "holds an object: True" in feedback

    def test_feedback_reports_intended_place_target(self) -> None:
        from llm_robot.demo.planner import build_feedback_prompt

        lo, hi = self._bounds()
        messages = build_feedback_prompt(
            "place the cube beside the goal",
            env_name="pick_place",
            tcp=np.array([0.577, 0.358, 0.13]),
            workspace_min=lo,
            workspace_max=hi,
            targets=self._targets(),
            target_graspable={"cube_pos": True, "goal_pos": False},
            state={
                "last_step": {"type": "place", "params": {"target": "goal_pos"}},
                "last_success": True,
                "last_reason": "",
                "tcp": [0.577, 0.358, 0.13],
                "gripper": 0.0,
                "targets": {"cube_pos": [0.574, 0.350, 0.019], "goal_pos": [0.637, 0.358, 0.01]},
                "target_graspable": {"cube_pos": True, "goal_pos": False},
                "objects": [[0.574, 0.350, 0.019]],
                "task_success": False,
                "held": False,
                "place_target": [0.577, 0.358, 0.01],
            },
        )
        feedback = messages[-1]["content"]
        assert "intended place target (offset applied): (0.577, 0.358, 0.010)" in feedback
        assert "nearest movable object to that point (xy): 0.009 m" in feedback
        # The model is told the env flag uses its own ~3 cm marker tolerance.
        assert "marker criterion" in feedback
        system = messages[0]["content"]
        assert "reply success=true even when" in system
        assert "Never turn a stop into a new pick/place" in system

    def test_generic_chinese_nouns_resolve_targets(self) -> None:
        from llm_robot.demo.planner import _find_targets_in_order

        targets = {
            "cube_pos": np.array([0.40, 0.00, 0.02]),
            "goal_pos": np.array([0.50, 0.25, 0.01]),
        }
        colors = {"cube_pos": "white", "goal_pos": "red"}
        assert _find_targets_in_order("把白色方块放到红色小球左边", targets, colors) == [
            "cube_pos",
            "goal_pos",
        ]
        assert _find_targets_in_order("抓住红色小球到空中", targets, colors) == ["goal_pos"]
        # Unknown nouns must not invent targets.
        assert _find_targets_in_order("把东西搬到那边", targets, colors) == []

    def test_refuses_substituting_other_object_for_fixed_marker(self) -> None:
        from llm_robot.demo.planner import (
            DemoPlan,
            DemoPlanStep,
            _enforce_grasp_target,
        )

        targets = {
            "cube_pos": np.array([0.40, 0.00, 0.02]),
            "goal_pos": np.array([0.50, 0.25, 0.01]),
        }
        graspable = {"cube_pos": True, "goal_pos": False}
        colors = {"cube_pos": "white", "goal_pos": "red"}
        substitute = DemoPlan(
            text="pick the nearest graspable cube",
            steps=[DemoPlanStep(type="pick", params={"target": "cube_pos"})],
            source="deepseek",
        )
        refused = _enforce_grasp_target(
            substitute, "抓住红色小球到空中", targets, graspable, colors
        )
        assert [step.type for step in refused.steps] == ["stop"]
        assert "goal_pos" in refused.text and "固定标记" in refused.text
        assert "cube_pos" in refused.error

        # Naming a graspable object explicitly keeps the pick/place plan.
        pick_place = DemoPlan(
            text="pick and place",
            steps=[
                DemoPlanStep(type="pick", params={"target": "cube_pos"}),
                DemoPlanStep(type="place", params={"target": "goal_pos"}),
            ],
            source="deepseek",
        )
        kept = _enforce_grasp_target(
            pick_place, "把白色方块放到红色小球左边", targets, graspable, colors
        )
        assert [step.type for step in kept.steps] == ["pick", "place"]

        # Plans without any pick step (e.g. move to the marker) are untouched.
        reach = DemoPlan(
            text="reach the marker",
            steps=[DemoPlanStep(type="move", params={"x": 0.5, "y": 0.25, "z": 0.01})],
            source="deepseek",
        )
        assert _enforce_grasp_target(
            reach, "抓住红色小球", targets, graspable, colors
        ).steps[0].type == "move"

    def test_beside_instruction_adds_place_offset(self) -> None:
        from llm_robot.demo.planner import RuleBasedDexSuitePlanner, parse_plan_response

        lo, hi = self._bounds()
        targets = {
            "cube_pos": np.array([0.40, 0.00, 0.02]),
            "goal_pos": np.array([0.50, 0.25, 0.01]),
        }
        plan = RuleBasedDexSuitePlanner().plan(
            "pick the cube and place it beside the goal",
            env_name="pick_place",
            tcp=np.array([0.3, 0.0, 0.4]),
            workspace_min=lo,
            workspace_max=hi,
            targets=targets,
            target_graspable={"cube_pos": True, "goal_pos": False},
        )
        assert [step.type for step in plan.steps] == ["pick", "place"]
        offset = plan.steps[1].params.get("offset")
        assert offset is not None and len(offset) == 3
        assert 0.03 <= float(np.linalg.norm(np.asarray(offset)[:2])) <= 0.1

        # Explicit model-provided offsets survive validation and are clamped.
        raw = json.dumps(
            {
                "text": "place beside",
                "steps": [
                    {
                        "type": "place",
                        "params": {"target": "goal_pos", "offset": [-0.06, 0.0, 0.0]},
                    },
                    {
                        "type": "place",
                        "params": {"target": "goal_pos", "offset": [9.0, 0.0, 0.0]},
                    },
                ],
            }
        )
        parsed = parse_plan_response(
            raw,
            workspace_min=lo,
            workspace_max=hi,
            targets=targets,
            target_graspable={"cube_pos": True, "goal_pos": False},
        )
        assert parsed.steps[0].params["offset"] == [-0.06, 0.0, 0.0]
        assert parsed.steps[1].params["offset"][0] == 0.2

    def test_prompt_includes_conversation_history(self) -> None:
        from llm_robot.demo.planner import build_plan_prompt

        lo, hi = self._bounds()
        history = [
            {"role": "user", "content": "Instruction: pick the cube"},
            {"role": "assistant", "content": '{"text": "pick cube", "steps": []}'},
        ]
        messages = build_plan_prompt(
            "now move it higher",
            env_name="pick_place",
            tcp=np.array([0.3, 0.0, 0.4]),
            workspace_min=lo,
            workspace_max=hi,
            targets=self._targets(),
            history=history,
        )
        assert [m["role"] for m in messages] == ["system", "user", "assistant", "user"]
        assert "pick the cube" in messages[1]["content"]
        assert "move it higher" in messages[-1]["content"]


class TestDexSuiteExpert:
    def test_joint_dataset_and_seven_dof_chunk(self) -> None:
        from llm_robot.actions.flow_expert import (
            ExpertConfig,
            _baseline_chunks,
            generate_joint_dataset,
            train_flow_expert,
        )

        lo = np.full(7, -2.8)
        hi = np.full(7, 2.8)
        dataset = generate_joint_dataset(
            7, lo, hi, num_pairs=64, chunk_horizon=4, chunk_dt=0.05, control_dt=0.05
        )
        config = ExpertConfig(joint_dim=7, chunk_horizon=4, chunk_dt=0.05, hidden_dim=32, depth=1)
        assert config.condition_dim == 21
        expert = train_flow_expert(config, dataset, steps=20, batch_size=16, seed=0)
        q = np.zeros(7)
        target = np.full(7, 0.2)
        chunk = expert.sample(q, np.zeros(7), target)
        assert chunk.positions.shape == (4, 7)
        assert np.all(np.isfinite(chunk.positions))
        baseline = _baseline_chunks(q, target, 4)
        assert baseline.shape == (4, 7)


class TestDexSuiteDemo:
    def test_dexsuite_env_switches_and_controls(self) -> None:
        from llm_robot.demo.dexsuite_env import DexSuiteImportError, DexSuiteSim, import_dexsuite

        try:
            import_dexsuite()
        except DexSuiteImportError as exc:
            pytest.skip(str(exc))

        sim = DexSuiteSim("reach", camera_size=48)
        try:
            assert sim.env_name == "reach"
            assert sim.arm_dof == 7
            obs = sim.observe(capture_images=True)
            assert obs.q.shape == (7,)
            assert obs.tcp.shape == (3,)
            assert set(obs.images) >= {"front", "overhead", "wrist"}
            assert all(frame.ndim == 3 and frame.shape[2] == 3 for frame in obs.images.values())
            assert obs.targets
            assert all(value.size == 3 for value in obs.targets.values())
            assert not any("quat" in name for name in obs.targets)
            q_goal = sim.solve_ik(obs.tcp + np.array([0.03, 0.0, 0.0]))
            assert q_goal.shape == (7,)
            obs2, _info = sim.step(sim.action_for(q_goal, 0.0))
            assert obs2.tcp.shape == (3,)
        finally:
            sim.close()

    def test_manipulator_and_gripper_can_be_selected(self) -> None:
        from llm_robot.demo.dexsuite_env import (
            DexSuiteImportError,
            DexSuiteSim,
            grippers_for,
            import_dexsuite,
            list_grippers,
            list_manipulators,
        )

        try:
            import_dexsuite()
        except DexSuiteImportError as exc:
            pytest.skip(str(exc))

        manipulators = list_manipulators()
        assert "franka" in manipulators
        assert "ur5" in manipulators
        assert "so_100" in manipulators
        grippers = list_grippers()
        assert "robotiq" in grippers
        assert "allegro" in grippers
        assert "robotiq" in grippers_for("franka")
        # Integrated arms ship a built-in gripper, so they expose one pseudo-choice
        # instead of a configurable gripper model.
        assert grippers_for("so_100") == ["builtin"]

        # A 6-DoF arm yields 6-D action chunks + one normalized gripper channel.
        sim = DexSuiteSim("reach", manipulator="ur5", gripper="robotiq", camera_size=32)
        try:
            obs = sim.observe()
            assert sim.arm_dof == 6
            assert obs.q.shape == (6,)
            assert int(sim.env._act_dim) == 7
            action = sim.action_for(sim.qpos(), 0.0)
            assert action.shape == (7,)
            q_goal = sim.solve_ik(obs.tcp + np.array([0.02, 0.0, 0.0]))
            assert q_goal.shape == (6,)
            obs2, _info = sim.step(sim.action_for(q_goal, 1.0))
            assert obs2.tcp.shape == (3,)
            assert 0.0 <= sim.gripper_value() <= 1.0
        finally:
            sim.close()

        # An integrated 5-DoF arm packs the gripper into the same entity: IK must
        # still solve (position-only fallback) and actions cover 5 + 1 dims.
        sim = DexSuiteSim("reach", manipulator="so_100", gripper="robotiq", camera_size=32)
        try:
            obs = sim.observe()
            assert sim.arm_dof == 5
            assert int(sim.env._act_dim) == 6
            assert sim.action_for(sim.qpos(), 0.0).shape == (6,)
            q_goal = sim.solve_ik(obs.tcp + np.array([0.02, 0.0, 0.0]))
            assert q_goal.shape == (5,)
            obs2, _info = sim.step(sim.action_for(q_goal, 0.0))
            assert obs2.tcp.shape == (3,)
        finally:
            sim.close()

        # A multi-DoF hand gets a normalized gripper command across all channels.
        sim = DexSuiteSim("reach", manipulator="franka", gripper="allegro", camera_size=32)
        try:
            assert sim.arm_dof == 7
            assert sim.gripper_dof > 1
            obs = sim.observe()
            assert obs.q.shape == (7,)
            action = sim.action_for(sim.qpos(), 1.0)
            assert action.shape == (7 + sim.gripper_dof,)
            assert np.allclose(action[7:], 1.0)
            assert 0.0 <= sim.gripper_value() <= 1.0
            obs2, _info = sim.step(sim.action_for(sim.qpos(), 0.0))
            assert obs2.tcp.shape == (3,)
        finally:
            sim.close()

    def test_controller_runs_offline_plan_with_action_chunks(self) -> None:
        from llm_robot.demo.dexsuite_env import DexSuiteImportError, import_dexsuite

        try:
            import_dexsuite()
        except DexSuiteImportError as exc:
            pytest.skip(str(exc))
        from llm_robot.demo.controller import DemoController

        controller = DemoController("reach", use_deepseek=False, camera_size=48)
        try:
            run = controller.start("move to (0.40, 0.10, 0.35)")
            assert run.plan.source == "rules"
            assert run.plan.steps[0].type == "move"
            for _ in range(600):
                if not controller.tick(control_steps=1):
                    break
            metrics = controller.runner.metrics()
            assert metrics["chunks"] >= 1
            assert metrics["simulation_time_s"] > 0.0
            assert run.completed is True
            snapshot = controller.snapshot()
            assert snapshot["env"] == "reach"
            assert len(snapshot["q"]) == 7
        finally:
            controller.close()

    def test_pick_place_runs_and_moves_the_cube(self) -> None:
        from llm_robot.demo.dexsuite_env import DexSuiteImportError, import_dexsuite

        try:
            import_dexsuite()
        except DexSuiteImportError as exc:
            pytest.skip(str(exc))
        from llm_robot.demo.controller import DemoController

        controller = DemoController("pick_place", use_deepseek=False, camera_size=32)
        try:
            run = controller.start("pick the cube and place it at the goal")
            assert [step.type for step in run.plan.steps] == ["pick", "place"]
            for _ in range(1500):
                if not controller.tick(control_steps=1):
                    break
            assert run.completed is True
            targets = controller.sim.observe().targets
            distance = float(np.linalg.norm(targets["cube_pos"][:2] - targets["goal_pos"][:2]))
            assert distance < 0.08
            assert controller.sim.task_success is True
        finally:
            controller.close()

    def test_grasp_uses_strict_contact_physics(self) -> None:
        from llm_robot.demo.dexsuite_env import DexSuiteImportError, DexSuiteSim, import_dexsuite

        try:
            import_dexsuite()
        except DexSuiteImportError as exc:
            pytest.skip(str(exc))

        sim = DexSuiteSim("pick_place", camera_size=32)
        try:
            # The adapter must not expose any object-teleporting grasp helper.
            assert not hasattr(sim, "_attached")
            assert not hasattr(sim, "_try_attach")
            assert not hasattr(sim, "_sync_attached")
            assert not hasattr(sim, "release_attached")
            assert not hasattr(sim, "attached_offset")

            cube_start = sim.observe().targets["cube_pos"].copy()
            # Park the TCP just above the cube with open fingers, then close the
            # gripper. Nothing is in contact with the block, so pure contact
            # physics must leave it resting on the table; a snap-to-TCP helper
            # would have yanked it up to the TCP.
            hover = cube_start + np.array([0.0, 0.0, 0.09])
            q_hover = sim.solve_ik(hover)
            for _ in range(30):
                obs, _info = sim.step(sim.action_for(q_hover, 0.0))
            before = obs.targets["cube_pos"].copy()
            assert float(np.linalg.norm(before[:2] - cube_start[:2])) < 0.02
            for _ in range(20):
                obs, _info = sim.step(sim.action_for(q_hover, 1.0))
            after = obs.targets["cube_pos"].copy()
            assert float(after[2]) < before[2] + 0.01
            assert float(np.linalg.norm(after - before)) < 0.02
            # Observation-only grasp tracking reports nothing when fingers are empty.
            assert sim.held_object_offset() is None
        finally:
            sim.close()

    def test_targets_report_graspability(self) -> None:
        from llm_robot.demo.dexsuite_env import DexSuiteImportError, DexSuiteSim, import_dexsuite

        try:
            import_dexsuite()
        except DexSuiteImportError as exc:
            pytest.skip(str(exc))

        sim = DexSuiteSim("reach", camera_size=32)
        try:
            # The reach target is a fixed, non-colliding marker sphere.
            obs = sim.observe()
            assert obs.target_graspable
            assert obs.target_graspable.get("target_pos") is False
            assert obs.is_graspable("target_pos") is False
        finally:
            sim.close()

        sim = DexSuiteSim("pick_place", camera_size=32)
        try:
            obs = sim.observe()
            assert obs.is_graspable("cube_pos") is True
            # The goal marker is a point on the table, not a rigid body.
            assert obs.is_graspable("goal_pos") is False
        finally:
            sim.close()

    def test_relative_move_runner_moves_tcp_by_delta(self) -> None:
        from llm_robot.demo.dexsuite_env import DexSuiteImportError, import_dexsuite

        try:
            import_dexsuite()
        except DexSuiteImportError as exc:
            pytest.skip(str(exc))
        from llm_robot.demo.controller import DemoController, DemoRun
        from llm_robot.demo.planner import DemoPlan, DemoPlanStep

        controller = DemoController("reach", use_deepseek=False, camera_size=32)
        try:
            plan = DemoPlan(
                text="nudge up",
                steps=[DemoPlanStep(type="move", params={"relative": True, "dx": 0.0, "dy": 0.0, "dz": 0.05})],
                source="rules",
            )
            controller.runner.plan = plan
            controller.run = DemoRun(instruction="nudge up", plan=plan)
            start_tcp = controller.sim.observe().tcp.copy()
            for _ in range(400):
                if not controller.tick(control_steps=1):
                    break
            end_tcp = controller.sim.observe().tcp
            assert float(end_tcp[2]) > float(start_tcp[2]) + 0.02
            assert controller.runner.step_outcomes[-1].success is True
        finally:
            controller.close()

    def test_pick_on_fixed_marker_aborts_with_feedback(self) -> None:
        from llm_robot.demo.dexsuite_env import DexSuiteImportError, import_dexsuite

        try:
            import_dexsuite()
        except DexSuiteImportError as exc:
            pytest.skip(str(exc))
        from llm_robot.demo.controller import DemoController, DemoRun
        from llm_robot.demo.planner import DemoPlan, DemoPlanStep

        controller = DemoController("reach", use_deepseek=False, camera_size=32)
        try:
            plan = DemoPlan(
                text="pick the marker",
                steps=[DemoPlanStep(type="pick", params={"target": "target_pos"})],
                source="rules",
            )
            controller.runner.plan = plan
            controller.run = DemoRun(instruction="pick the marker", plan=plan)
            for _ in range(100):
                if not controller.tick(control_steps=1):
                    break
            assert controller.runner.completed is True
            assert "fixed marker" in controller.runner.failed_reason
            kinds = [event["kind"] for event in controller.runner.events]
            assert "feedback" in kinds
            assert controller.runner.step_outcomes[0].success is False
            # The runner must also have fed the state back to the planner.
            assert controller.feedback_history
        finally:
            controller.close()

    def test_repeated_pick_failure_aborts_instead_of_thrashing(self) -> None:
        from llm_robot.demo.dexsuite_env import DexSuiteImportError, import_dexsuite

        try:
            import_dexsuite()
        except DexSuiteImportError as exc:
            pytest.skip(str(exc))
        from llm_robot.demo.controller import DemoController, DemoRun
        from llm_robot.demo.planner import DemoPlan, DemoPlanStep
        from llm_robot.demo.runner import _SkillOutcome

        controller = DemoController("pick_place", use_deepseek=False, camera_size=32)
        try:
            plan = DemoPlan(
                text="pick cube",
                steps=[DemoPlanStep(type="pick", params={"target": "cube_pos"})],
                source="rules",
            )
            controller.runner.plan = plan
            controller.run = DemoRun(instruction="pick cube", plan=plan)
            obs = controller.sim.observe()
            cube = [float(v) for v in np.asarray(obs.targets["cube_pos"], dtype=float)[:3]]
            failure = _SkillOutcome(
                type="pick",
                params={"target": "cube_pos"},
                success=False,
                reason="grasp not acquired",
            )
            controller._last_targets = {"cube_pos": list(cube)}
            retry = controller._on_step_finish(plan.steps[0], failure, obs)
            assert retry and retry[0].type == "pick"
            # Second failure, with the cube shoved 5 cm: give up instead of thrashing.
            controller._last_targets = {"cube_pos": [cube[0] - 0.05, cube[1], cube[2]]}
            aborted = controller._on_step_finish(plan.steps[0], failure, obs)
            assert aborted is None
            assert controller.runner.aborted is True
            assert "repeated" in controller.runner.failed_reason
        finally:
            controller.close()

    def test_final_verify_can_request_a_fix(self) -> None:
        from llm_robot.demo.dexsuite_env import DexSuiteImportError, import_dexsuite

        try:
            import_dexsuite()
        except DexSuiteImportError as exc:
            pytest.skip(str(exc))
        from llm_robot.demo.controller import DemoController, DemoRun
        from llm_robot.demo.planner import DemoPlan, DemoPlanStep, FeedbackDecision

        class _VerifyThenAccept:
            name = "probe"

            def __init__(self) -> None:
                self.calls = 0

            def decide_from_feedback(self, *args, **kwargs):
                raise AssertionError("per-step supervision must not be used here")

            def verify_completion(self, *args, **kwargs):
                self.calls += 1
                if self.calls == 1:
                    return FeedbackDecision(
                        success=False,
                        reason="cube is still on the table, lift it",
                        steps=[DemoPlanStep(type="wait", params={"duration_s": 0.2})],
                        source="probe",
                        model="probe-think",
                    )
                return FeedbackDecision(
                    success=True,
                    reason="goal reached",
                    steps=[],
                    source="probe",
                    model="probe-think",
                )

        controller = DemoController("pick_place", use_deepseek=False, camera_size=32)
        try:
            probe = _VerifyThenAccept()
            controller.planner = probe
            controller.runner.planner = probe
            plan = DemoPlan(
                text="wait only",
                steps=[DemoPlanStep(type="wait", params={"duration_s": 0.1})],
                source="probe",
            )
            controller.runner.plan = plan
            controller.run = DemoRun(instruction="pick the cube", plan=plan)
            for _ in range(400):
                if not controller.tick(control_steps=1):
                    break
            # The reasoning model asked for one fix; the injected step ran and
            # the follow-up verification accepted the result.
            assert probe.calls == 2
            assert len(controller.runner.step_outcomes) == 2
            assert controller.replans == 1
            assert controller.runner.aborted is False
            assert any(
                "最终校验" in event["message"] for event in controller.runner.events
            )
        finally:
            controller.close()

    def test_stop_step_ends_turn_without_feedback_loop(self) -> None:
        from llm_robot.demo.dexsuite_env import DexSuiteImportError, import_dexsuite

        try:
            import_dexsuite()
        except DexSuiteImportError as exc:
            pytest.skip(str(exc))
        from llm_robot.demo.controller import DemoController, DemoRun
        from llm_robot.demo.planner import DemoPlan, DemoPlanStep, FeedbackDecision

        class _ProbePlanner:
            name = "probe"

            def __init__(self) -> None:
                self.calls = 0

            def decide_from_feedback(self, *args, **kwargs):
                self.calls += 1
                return FeedbackDecision(
                    success=False, reason="forced failure", steps=[], source="probe"
                )

        controller = DemoController("pick_place", use_deepseek=False, camera_size=32)
        try:
            probe = _ProbePlanner()
            controller.planner = probe
            controller.runner.planner = probe
            plan = DemoPlan(
                text="refuse", steps=[DemoPlanStep(type="stop", params={})], source="probe"
            )
            controller.runner.plan = plan
            controller.run = DemoRun(instruction="grasp the red ball", plan=plan)
            for _ in range(200):
                if not controller.tick(control_steps=1):
                    break
            # A deliberate stop is final: no feedback judgement, no replanned
            # pick/place retries.
            assert probe.calls == 0
            assert controller.replans == 0
            assert controller.runner.aborted is False
            assert len(controller.runner.step_outcomes) == 1
        finally:
            controller.close()

    def test_final_place_beside_goal_is_not_rejudged_as_failure(self) -> None:
        from llm_robot.demo.dexsuite_env import DexSuiteImportError, import_dexsuite

        try:
            import_dexsuite()
        except DexSuiteImportError as exc:
            pytest.skip(str(exc))
        from llm_robot.demo.controller import DemoController, DemoRun
        from llm_robot.demo.planner import DemoPlan, DemoPlanStep, FeedbackDecision

        class _RejectEveryPlace:
            """Mimics DeepSeek insisting the placement failed (task_success False)."""

            name = "probe"

            def __init__(self) -> None:
                self.calls = 0
                self.verify_calls = 0

            def decide_from_feedback(self, *args, **kwargs):
                self.calls += 1
                return FeedbackDecision(
                    success=False,
                    reason="task success is False, retry pick and place",
                    steps=[DemoPlanStep(type="pick", params={"target": "cube_pos"})],
                    source="probe",
                )

            def verify_completion(self, *args, **kwargs):
                self.verify_calls += 1
                return FeedbackDecision(
                    success=False,
                    reason="task success is False, retry pick and place",
                    steps=[DemoPlanStep(type="pick", params={"target": "cube_pos"})],
                    source="probe",
                    model="probe-think",
                )

        controller = DemoController("pick_place", use_deepseek=False, camera_size=32)
        try:
            probe = _RejectEveryPlace()
            controller.planner = probe
            controller.runner.planner = probe
            plan = DemoPlan(
                text="pick then place beside the goal",
                steps=[
                    DemoPlanStep(type="pick", params={"target": "cube_pos"}),
                    DemoPlanStep(
                        type="place",
                        params={"target": "goal_pos", "offset": [-0.06, 0.0, 0.0]},
                    ),
                ],
                source="probe",
            )
            controller.runner.plan = plan
            controller.run = DemoRun(instruction="放 to the left of the goal", plan=plan)
            for _ in range(3000):
                if not controller.tick(control_steps=1):
                    break
            outcomes = [(item.type, item.success) for item in controller.runner.step_outcomes]
            # One pick + one place. The final verification is consulted once, but
            # its "retry pick and place" advice is overridden because the object
            # position is verified by the state.
            assert outcomes == [("pick", True), ("place", True)]
            assert probe.calls == 0
            assert probe.verify_calls == 1
            assert controller.replans == 0
            assert controller.runner.aborted is False
            obs = controller.sim.observe()
            cube = np.asarray(obs.targets["cube_pos"], dtype=float).reshape(3)
            goal = np.asarray(obs.targets["goal_pos"], dtype=float).reshape(3)
            dist = float(np.linalg.norm(cube[:2] - goal[:2]))
            assert 0.04 <= dist <= 0.12  # beside, not overlapping, not far away
        finally:
            controller.close()

    def test_stack_place_rests_on_support_instead_of_dropping(self) -> None:
        from llm_robot.demo.dexsuite_env import DexSuiteImportError, import_dexsuite

        try:
            import_dexsuite()
        except DexSuiteImportError as exc:
            pytest.skip(str(exc))
        from llm_robot.demo.controller import DemoController, DemoRun
        from llm_robot.demo.planner import DemoPlan, DemoPlanStep

        controller = DemoController("stack", use_deepseek=False, camera_size=32)
        try:
            plan = DemoPlan(
                text="pick c and stack it on b",
                steps=[
                    DemoPlanStep(type="pick", params={"target": "cube_c_pos"}),
                    DemoPlanStep(type="place", params={"target": "cube_b_pos"}),
                ],
                source="rules",
            )
            controller.runner.plan = plan
            controller.run = DemoRun(instruction="stack c on b", plan=plan)
            for _ in range(4000):
                if not controller.tick(control_steps=1):
                    break
            outcomes = [(item.type, item.success) for item in controller.runner.step_outcomes]
            assert outcomes == [("pick", True), ("place", True)]
            obs = controller.sim.observe()
            b = np.asarray(obs.targets["cube_b_pos"], dtype=float).reshape(3)
            c = np.asarray(obs.targets["cube_c_pos"], dtype=float).reshape(3)
            # The green cube must rest on top of the blue one (one cube height
            # higher), not be released in the air and fall to the table.
            assert float(c[2]) > float(b[2]) + 0.03
            assert abs(float(c[2]) - (float(b[2]) + 0.05)) <= 0.02
            assert float(np.linalg.norm(c[:2] - b[:2])) <= 0.05
            rest = controller.runner._place_target_pos
            assert rest is not None and float(rest[2]) > 0.05
        finally:
            controller.close()

    def test_grip_on_held_object_counts_as_success(self) -> None:
        from llm_robot.demo.dexsuite_env import DexSuiteImportError, import_dexsuite

        try:
            import_dexsuite()
        except DexSuiteImportError as exc:
            pytest.skip(str(exc))
        from llm_robot.demo.controller import DemoController, DemoRun
        from llm_robot.demo.planner import DemoPlan, DemoPlanStep

        controller = DemoController("pick_place", use_deepseek=False, camera_size=32)
        try:
            plan = DemoPlan(
                text="pick then close",
                steps=[
                    DemoPlanStep(type="pick", params={"target": "cube_pos"}),
                    DemoPlanStep(type="grip", params={"value": 1.0}),
                ],
                source="rules",
            )
            controller.runner.plan = plan
            controller.run = DemoRun(instruction="pick then close", plan=plan)
            for _ in range(2000):
                if not controller.tick(control_steps=1):
                    break
            outcomes = [(item.type, item.success) for item in controller.runner.step_outcomes]
            assert outcomes == [("pick", True), ("grip", True)]
            obs = controller.sim.observe()
            # Closed onto the cube: the gripper stalls well below 1.0 but is closed.
            assert float(obs.gripper) > 0.35
            assert controller.sim.held_object_offset() is not None
        finally:
            controller.close()

    def test_second_turn_pick_skips_when_already_holding(self) -> None:
        from llm_robot.demo.dexsuite_env import DexSuiteImportError, import_dexsuite

        try:
            import_dexsuite()
        except DexSuiteImportError as exc:
            pytest.skip(str(exc))
        from llm_robot.demo.controller import DemoController, DemoRun
        from llm_robot.demo.planner import DemoPlan, DemoPlanStep

        controller = DemoController("pick_place", use_deepseek=False, camera_size=32)
        try:
            plan = DemoPlan(
                text="pick",
                steps=[DemoPlanStep(type="pick", params={"target": "cube_pos"})],
                source="rules",
            )
            controller.runner.plan = plan
            controller.run = DemoRun(instruction="pick", plan=plan)
            for _ in range(1500):
                if not controller.tick(control_steps=1):
                    break
            held_obs = controller.sim.observe()
            held_z = float(held_obs.targets["cube_pos"][2])
            held_grip = float(held_obs.gripper)
            assert controller.sim.held_object_offset() is not None

            # Second turn re-plans a pick of the same cube: it must not open the
            # gripper (which would drop the cube) but skip as already holding.
            controller.start("pick the cube")
            for _ in range(600):
                if not controller.tick(control_steps=1):
                    break
            outcome = controller.runner.step_outcomes[0]
            assert outcome.type == "pick" and outcome.success is True
            assert outcome.reason == "already holding target"
            obs = controller.sim.observe()
            assert float(obs.targets["cube_pos"][2]) > held_z - 0.02
            assert float(obs.gripper) > 0.35
            assert abs(float(obs.gripper) - held_grip) < 0.15
        finally:
            controller.close()

    def test_blocked_move_aborts_instead_of_hanging(self) -> None:
        from llm_robot.demo.dexsuite_env import DexSuiteImportError, import_dexsuite

        try:
            import_dexsuite()
        except DexSuiteImportError as exc:
            pytest.skip(str(exc))
        from llm_robot.demo.controller import DemoController, DemoRun
        from llm_robot.demo.planner import DemoPlan, DemoPlanStep

        controller = DemoController("pick_place", use_deepseek=False, camera_size=32)
        try:
            controller.runner.stall_seconds = 0.3
            controller.runner.max_phase_seconds = 3.0
            plan = DemoPlan(
                text="push into table",
                steps=[DemoPlanStep(type="move", params={"x": 0.40, "y": 0.0, "z": -0.05})],
                source="rules",
            )
            controller.runner.plan = plan
            controller.run = DemoRun(instruction="move into the table", plan=plan)
            for _ in range(400):
                if not controller.tick(control_steps=1):
                    break
            assert controller.runner.completed is True
            assert "blocked" in controller.runner.failed_reason
            assert controller.runner.step_outcomes
            assert controller.runner.step_outcomes[0].success is False
        finally:
            controller.close()

    def test_controller_keeps_multi_turn_conversation(self) -> None:
        from llm_robot.demo.dexsuite_env import DexSuiteImportError, import_dexsuite

        try:
            import_dexsuite()
        except DexSuiteImportError as exc:
            pytest.skip(str(exc))
        from llm_robot.demo.controller import DemoController

        controller = DemoController("reach", use_deepseek=False, camera_size=32)
        try:
            controller.start("move to (0.40, 0.10, 0.35)")
            for _ in range(600):
                if not controller.tick(control_steps=1):
                    break
            controller.start("move to (0.35, 0.05, 0.30)")
            assert controller.turn_count == 2
            users = [m["content"] for m in controller.conversation if m["role"] == "user"]
            assert any("move to (0.40, 0.10, 0.35)" in text for text in users)
            assert any("move to (0.35, 0.05, 0.30)" in text for text in users)
            assert any(m["role"] == "assistant" for m in controller.conversation)
        finally:
            controller.close()

    def test_ability_hand_does_not_fling_scene_objects(self) -> None:
        from llm_robot.demo.dexsuite_env import DexSuiteImportError, DexSuiteSim, import_dexsuite

        try:
            import_dexsuite()
        except DexSuiteImportError as exc:
            pytest.skip(str(exc))

        # URDF <mimic> tags used to be resolved with entity-local indices, which
        # applied phantom forces to the free cube and launched it on the first
        # physics step. The importer now strips mimic tags for such models.
        sim = DexSuiteSim("pick_place", manipulator="franka", gripper="ability", camera_size=32)
        try:
            start = np.asarray(sim.observe().targets["cube_pos"], dtype=float).copy()
            q = sim.qpos()
            for _ in range(5):
                obs, _info = sim.step(sim.action_for(q, 0.0))
            moved = float(np.linalg.norm(np.asarray(obs.targets["cube_pos"], dtype=float) - start))
            assert moved < 0.02
        finally:
            sim.close()

    def test_pick_plan_accounts_for_hand_geometry(self) -> None:
        from llm_robot.demo.dexsuite_env import DexSuiteImportError, DexSuiteSim, import_dexsuite

        try:
            import_dexsuite()
        except DexSuiteImportError as exc:
            pytest.skip(str(exc))
        from llm_robot.demo.planner import DemoPlanStep
        from llm_robot.demo.runner import _phase_plan

        sim = DexSuiteSim("pick_place", manipulator="franka", gripper="ability", camera_size=32)
        try:
            obs = sim.observe()
            below = sim.hand_below_tcp()
            assert below > 0.05
            phases = _phase_plan(
                DemoPlanStep(type="pick", params={"target": "cube_pos"}),
                sim,
                obs.targets,
                obs.tcp,
            )
            approach = phases[0].target_xyz
            grasp = phases[1].target_xyz
            aabb = sim.target_entity_aabb("cube_pos")
            assert aabb is not None
            assert float(approach[2]) >= float(aabb[1][2]) + below + 0.02
            assert abs(float(grasp[2]) - (float(aabb[0][2]) + 0.006 + below)) < 1e-6
        finally:
            sim.close()


