"""End-to-end test of the DeepSeek HTTP path against a local mock chat-completions server."""

from __future__ import annotations

import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest

from llm_robot.actions.flow_expert import ExpertConfig, FlowActionExpert
from llm_robot.benchmarks.suite import load_suite, plan_matches_expectation, run_suite
from llm_robot.config import LLMSettings, RobotSettings
from llm_robot.planning.deepseek_client import DeepSeekClient
from llm_robot.planning.planner import DeepSeekPlanner, RuleBasedPlanner
from llm_robot.robot.sim_arm import SimArm


class _MockHandler(BaseHTTPRequestHandler):
    plans: dict[str, dict] = {}
    requests_seen: list[dict] = []

    def do_POST(self) -> None:  # noqa: N802 - http.server API
        length = int(self.headers.get("Content-Length", "0"))
        body = json.loads(self.rfile.read(length).decode("utf-8"))
        self.__class__.requests_seen.append({"path": self.path, "auth": self.headers.get("Authorization"), "body": body})
        user_content = body["messages"][-1]["content"]
        for key, plan in self.__class__.plans.items():
            if key in user_content:
                content = json.dumps(plan)
                break
        else:
            content = json.dumps({"text": "unknown", "steps": [{"type": "stop", "params": {}}]})
        response = json.dumps({"choices": [{"message": {"content": content}}]}).encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(response)))
        self.end_headers()
        self.wfile.write(response)

    def log_message(self, *args) -> None:  # silence test output
        pass


@pytest.fixture()
def mock_server():
    _MockHandler.plans = {}
    _MockHandler.requests_seen = []
    server = HTTPServer(("127.0.0.1", 0), _MockHandler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield server
    finally:
        server.shutdown()
        server.server_close()


def test_deepseek_end_to_end_through_mock_http(mock_server, tmp_path) -> None:
    port = mock_server.server_address[1]
    suite = load_suite()
    plans = {task["instruction"]: {"text": f"plan for {task['id']}", "steps": task["expect"]} for task in suite["tasks"]}
    _MockHandler.plans = plans

    settings = LLMSettings(
        api_key="sk-mock-key-123456",
        base_url=f"http://127.0.0.1:{port}",
        model="deepseek-chat",
        max_retries=0,
    )
    client = DeepSeekClient(settings)
    planner = DeepSeekPlanner(client, fallback_rule_planner=RuleBasedPlanner())

    arm = SimArm()
    config = ExpertConfig(chunk_horizon=6, chunk_dt=0.05, hidden_dim=64, depth=2)
    dataset_arm = SimArm()
    from llm_robot.actions.flow_expert import generate_reach_dataset, train_flow_expert

    dataset = generate_reach_dataset(dataset_arm, num_pairs=100, seed=1, chunk_horizon=6, chunk_dt=0.05)
    expert = train_flow_expert(config, dataset, steps=200, batch_size=64, seed=0)

    try:
        report = run_suite(
            suite,
            expert=expert,
            planner=planner,
            robot_settings=RobotSettings(chunk_horizon=6, reach_tolerance=0.03),
            seed=0,
        )
    finally:
        client.close()

    assert report.planner_source == "deepseek"
    metrics = report.metrics()
    assert metrics["plan_match"] == metrics["tasks"] == 7
    assert metrics["error_tasks"] == 0
    assert len(_MockHandler.requests_seen) == 7
    first = _MockHandler.requests_seen[0]
    assert first["path"] == "/chat/completions"
    assert first["auth"] == "Bearer sk-mock-key-123456"
    assert first["body"]["model"] == "deepseek-chat"
    assert first["body"]["response_format"] == {"type": "json_object"}
    # Every task produced a matching plan from the model response and ran to completion.
    for task in report.tasks:
        assert task.plan_match is True
        assert task.result is not None
        assert task.result.plan.source == "deepseek"
        assert len(task.result.outcomes) == len(task.expected)