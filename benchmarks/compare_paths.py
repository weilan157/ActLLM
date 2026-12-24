"""Compare the three DeepSeek-to-continuous-action paths on the same standard suite."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

from llm_robot.actions.flow_expert import ExpertConfig, evaluate_expert, generate_reach_dataset, train_flow_expert
from llm_robot.actions.tokenizer import DiscreteActionTokenizer, estimate_autoregressive_latency
from llm_robot.config import RobotSettings
from llm_robot.robot.sim_arm import SimArm

OUT = Path("artifacts/path_comparison.json")


def run_comparison(seed: int = 0) -> dict[str, Any]:
    settings = RobotSettings()
    arm = SimArm(control_dt=settings.control_dt)
    config = ExpertConfig(
        chunk_horizon=settings.chunk_horizon,
        chunk_dt=settings.chunk_dt,
        flow_steps=settings.flow_steps,
    )
    dataset = generate_reach_dataset(
        arm,
        num_pairs=1200,
        seed=seed,
        chunk_horizon=config.chunk_horizon,
        chunk_dt=config.chunk_dt,
    )
    expert = train_flow_expert(config, dataset, steps=1500, seed=seed)
    expert_metrics = evaluate_expert(expert, dataset, num_samples=128, seed=seed)

    tokenizer = DiscreteActionTokenizer(
        joint_dim=settings.joint_dim,
        bins=256,
        low=float(arm.JOINT_LOW[0]),
        high=float(arm.JOINT_HIGH[0]),
    )
    quant = tokenizer.quantization_report(dataset["chunks"][0])
    # Observed HTTP round-trip for a small JSON completion is typically ~0.3-1.5 s on the DeepSeek API;
    # token generation speed is bounded by the serving stack (commonly 20-80 tok/s for chat models).
    ar_40 = estimate_autoregressive_latency(
        horizon=settings.chunk_horizon,
        joint_dim=settings.joint_dim,
        tokens_per_second=40.0,
        chunk_duration_s=settings.chunk_duration_s,
    )
    ar_80 = estimate_autoregressive_latency(
        horizon=settings.chunk_horizon,
        joint_dim=settings.joint_dim,
        tokens_per_second=80.0,
        chunk_duration_s=settings.chunk_duration_s,
    )

    payload: dict[str, Any] = {
        "chunk": {
            "horizon": settings.chunk_horizon,
            "dt_s": settings.chunk_dt,
            "duration_s": settings.chunk_duration_s,
            "control_hz": settings.control_hz,
            "chunk_hz": settings.chunk_hz,
        },
        "path1_discrete_tokens": {
            "description": "DeepSeek autoregressively emits per-dimension action tokens",
            "quantization": quant,
            "latency_at_40_tok_per_s": ar_40,
            "latency_at_80_tok_per_s": ar_80,
        },
        "path2_flow_expert": {
            "description": "DeepSeek plans skills; a rectified-flow expert emits continuous chunks",
            "reconstruction": expert_metrics,
            "expert_chunk_inference_ms_note": "measured by the runtime; see suite_report.json",
        },
        "path3_shared_backbone": {
            "description": "Continuous latent actions inside a shared transformer",
            "status": "design-only in this repository; requires end-to-end training of the backbone",
        },
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return payload


if __name__ == "__main__":
    result = run_comparison()
    print(json.dumps(result, indent=2))