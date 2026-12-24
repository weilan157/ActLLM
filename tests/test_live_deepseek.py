"""With-key live DeepSeek e2e smoke tests (self-skip without credentials).

Mirrors XR Harness's "with-key policy": a keyless mock only proves plumbing;
a keyed run proves the real System-2 planner / supervisor works end-to-end.
Set ``DEEPSEEK_API_KEY`` in the environment or `.env` to run; keyless CI skips.
"""

from __future__ import annotations

import base64
import io
from dataclasses import replace

import numpy as np
import pytest
from PIL import Image

from llm_robot.config import Settings
from llm_robot.agent.deepseek_planner import DexSuitePlanner
from llm_robot.models.deepseek_client import DeepSeekClient

pytestmark = pytest.mark.live_api


def _llm_settings():
    settings = Settings.load().llm
    if not settings.configured:
        pytest.skip("DEEPSEEK_API_KEY is not configured (or LLM_ROBOT_OFFLINE=1)")
    return settings


def test_live_deepseek_connectivity() -> None:
    settings = _llm_settings()
    client = DeepSeekClient(settings)
    try:
        result = client.connectivity_check()
    finally:
        client.close()
    assert result["ok"] is True
    assert str(result["reply"]).strip()
    assert float(result["latency_ms"]) > 0.0


def test_live_deepseek_plan_feedback_and_verify() -> None:
    """Exercise the real System-2 plan + supervisor routes against DeepSeek."""
    settings = _llm_settings()
    planner = DexSuitePlanner(llm_settings=settings, use_deepseek=True)
    tcp = np.array([0.30, 0.00, 0.40])
    workspace_min = np.array([0.15, -0.50, -0.10])
    workspace_max = np.array([0.65, 0.50, 0.60])
    target = np.array([0.45, 0.30, 0.35])
    targets = {"goal_pos": target}
    common = dict(
        env_name="reach",
        workspace_min=workspace_min,
        workspace_max=workspace_max,
        targets=targets,
        target_colors={},
        target_graspable={"goal_pos": False},
        target_sizes={},
    )

    plan = planner.plan("Move to (0.45, 0.30, 0.35).", tcp=tcp, **common)
    assert plan.source == "deepseek", f"live planner fell back: {plan.error}"
    assert plan.model == settings.model
    assert plan.steps, "live DeepSeek planner returned no steps"
    assert plan.steps[0].type in {"move", "home", "stop"}
    step = plan.steps[0]

    decision = planner.decide_from_feedback(
        "Move to (0.45, 0.30, 0.35).",
        last_step=step,
        last_success=True,
        last_reason="",
        tcp=np.array([0.448, 0.301, 0.353]),
        objects=[],
        gripper=0.0,
        task_success=False,
        replan_index=0,
        **common,
    )
    assert decision.source == "deepseek", f"live feedback fell back: {decision.error}"
    assert decision.model == settings.model

    verify = planner.verify_completion(
        "Move to (0.45, 0.30, 0.35).",
        trace=[f"{step.type} {dict(step.params)} -> ok"],
        tcp=np.array([0.448, 0.301, 0.353]),
        objects=[],
        gripper=0.0,
        task_success=False,
        **common,
    )
    assert verify.source == "deepseek", f"live final verification fell back: {verify.error}"
    assert verify.model == settings.model
    assert isinstance(verify.success, bool)


def test_live_deepseek_multimodal_image_input() -> None:
    """The configured DeepSeek endpoint accepts OpenAI-style RGB image content."""
    base = _llm_settings()
    settings = replace(base, thinking=False, supervisor_thinking=False, max_tokens=128)
    buffer = io.BytesIO()
    Image.new("RGB", (64, 64), (255, 0, 0)).save(buffer, format="PNG")
    data_url = "data:image/png;base64," + base64.b64encode(buffer.getvalue()).decode("ascii")
    client = DeepSeekClient(settings)
    try:
        reply = client.complete(
            [
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": "What is the dominant color of this image? Reply with one English color word."},
                        {"type": "image_url", "image_url": {"url": data_url, "detail": "low"}},
                    ],
                }
            ],
        )
    finally:
        client.close()
    assert "red" in str(reply).lower(), f"multimodal reply did not identify red: {reply!r}"
