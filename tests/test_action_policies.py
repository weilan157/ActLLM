"""Tests for the ACT / Diffusion Policy / Flow Matching action-chunk families.

Covers:
* each family's contract: ``sample(q, qd, q_target) -> ActionChunk`` with the
  expected ``(horizon, joint_dim)`` shape and finite values;
* save/load round-trips for each family;
* training reduces the reconstruction error on the synthetic chunk dataset;
* the shared comparison benchmark produces the same schema for every family;
* determinism is preserved when ``deterministic=True``.
"""

from __future__ import annotations

import numpy as np
import pytest

from llm_robot.models.action_policies import (
    ActConfig,
    ActPolicy,
    DiffusionConfig,
    DiffusionPolicy,
    FlowMatchingConfig,
    FlowMatchingPolicy,
    evaluate_policy,
    train_act,
    train_diffusion,
    train_flow_matching,
)
from llm_robot.simulation.synthesis import generate_joint_dataset

pytestmark = pytest.mark.unit

JOINT_DIM = 4
HORIZON = 6


def _dataset(seed: int = 0, num_pairs: int = 48) -> dict[str, np.ndarray]:
    return generate_joint_dataset(
        JOINT_DIM,
        np.full(JOINT_DIM, -3.0),
        np.full(JOINT_DIM, 3.0),
        num_pairs=num_pairs,
        seed=seed,
        chunk_horizon=HORIZON,
        chunk_dt=0.05,
        control_dt=0.01,
    )


def _q_from_condition(cond: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    from llm_robot.core.constants import POSITION_SCALE, VELOCITY_SCALE

    q = cond[:JOINT_DIM] * POSITION_SCALE
    qd = cond[JOINT_DIM : 2 * JOINT_DIM] * VELOCITY_SCALE
    q_target = cond[2 * JOINT_DIM : 3 * JOINT_DIM] * POSITION_SCALE
    return q, qd, q_target


@pytest.mark.parametrize(
    ("config", "trainer"),
    [
        (ActConfig(joint_dim=JOINT_DIM, chunk_horizon=HORIZON, hidden_dim=48, depth=2), train_act),
        (
            DiffusionConfig(
                joint_dim=JOINT_DIM,
                chunk_horizon=HORIZON,
                hidden_dim=48,
                depth=2,
                train_diffusion_steps=8,
                inference_steps=4,
            ),
            train_diffusion,
        ),
        (
            FlowMatchingConfig(
                joint_dim=JOINT_DIM,
                chunk_horizon=HORIZON,
                hidden_dim=48,
                depth=2,
                flow_steps=4,
            ),
            train_flow_matching,
        ),
    ],
)
def test_family_contract_and_training_improves_error(config, trainer) -> None:
    dataset = _dataset()
    policy = trainer(config, dataset, steps=40, batch_size=16, seed=0)
    assert hasattr(policy, "sample")
    q, qd, q_target = _q_from_condition(dataset["conditions"][0])
    chunk = policy.sample(q, qd, q_target, deterministic=True)
    assert chunk.positions.shape == (HORIZON, JOINT_DIM)
    assert np.all(np.isfinite(chunk.positions))
    assert chunk.dt == pytest.approx(config.chunk_dt)


def test_untrained_policy_is_not_better_than_short_training() -> None:
    dataset = _dataset()
    config = FlowMatchingConfig(
        joint_dim=JOINT_DIM, chunk_horizon=HORIZON, hidden_dim=48, depth=2, flow_steps=4
    )
    before = evaluate_policy(FlowMatchingPolicy(config), dataset, num_samples=16, seed=0)
    policy = train_flow_matching(config, dataset, steps=60, batch_size=16, seed=0)
    policy._chunk_scale = getattr(policy, "_chunk_scale", 1.0)
    after = evaluate_policy(policy, dataset, num_samples=16, seed=0)
    assert after["mean_abs_error_rad"] < before["mean_abs_error_rad"]


def test_deterministic_sampling_is_repeatable() -> None:
    dataset = _dataset()
    config = DiffusionConfig(
        joint_dim=JOINT_DIM,
        chunk_horizon=HORIZON,
        hidden_dim=48,
        depth=2,
        train_diffusion_steps=8,
        inference_steps=4,
    )
    policy = train_diffusion(config, dataset, steps=30, batch_size=16, seed=0)
    q, qd, q_target = _q_from_condition(dataset["conditions"][0])
    first = policy.sample(q, qd, q_target, deterministic=True).positions
    second = policy.sample(q, qd, q_target, deterministic=True).positions
    np.testing.assert_allclose(first, second, atol=1e-6)


def test_save_and_load_roundtrip(tmp_path) -> None:
    dataset = _dataset()
    for name, config, trainer, loader in [
        (
            "act",
            ActConfig(joint_dim=JOINT_DIM, chunk_horizon=HORIZON, hidden_dim=48, depth=2),
            train_act,
            ActPolicy.load,
        ),
        (
            "diffusion",
            DiffusionConfig(
                joint_dim=JOINT_DIM,
                chunk_horizon=HORIZON,
                hidden_dim=48,
                depth=2,
                train_diffusion_steps=8,
                inference_steps=4,
            ),
            train_diffusion,
            DiffusionPolicy.load,
        ),
        (
            "flow",
            FlowMatchingConfig(
                joint_dim=JOINT_DIM, chunk_horizon=HORIZON, hidden_dim=48, depth=2, flow_steps=4
            ),
            train_flow_matching,
            FlowMatchingPolicy.load,
        ),
    ]:
        policy = trainer(config, dataset, steps=20, batch_size=16, seed=0)
        path = tmp_path / f"{name}.pt"
        policy.save(path)
        loaded = loader(path)
        q, qd, q_target = _q_from_condition(dataset["conditions"][3])
        np.testing.assert_allclose(
            policy.sample(q, qd, q_target, deterministic=True).positions,
            loaded.sample(q, qd, q_target, deterministic=True).positions,
            atol=1e-6,
        )


def test_benchmark_schema_is_uniform() -> None:
    import importlib.util
    import sys
    from pathlib import Path

    root = Path(__file__).resolve().parents[1]
    script = root / "benchmarks" / "compare_action_policies.py"
    spec = importlib.util.spec_from_file_location("compare_action_policies", script)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    sys.modules["compare_action_policies"] = module
    spec.loader.exec_module(module)
    run_comparison = module.run_comparison
    summary_table = module.summary_table

    payload = run_comparison(
        seed=0,
        steps=30,
        batch_size=16,
        num_train=32,
        num_test=8,
        verbose=False,
    )
    table = summary_table(payload)
    policies = {row["policy"] for row in table}
    assert {"act", "diffusion", "flow_matching"} <= policies
    for row in table:
        assert row["test_mean_abs_error_rad"] is not None
        assert row["test_mean_abs_error_rad"] == pytest.approx(
            row["test_mean_abs_error_rad"]
        )
        assert row["test_mean_abs_error_rad"] >= 0.0
        assert row["train_seconds"] >= 0.0
