"""Compare ACT, Diffusion Policy and Flow Matching action-chunk policies.

Three System-1 arm policy families are trained on the *same* synthetic
joint-trajectory dataset with the *same* seed and training budget, then
compared on a held-out split:

* reconstruction error of the chunk (mean / max / first row / last row);
* inference latency (per chunk);
* how well one chunk matches the simulator's PD rollout when replayed.

Usage::

    env -u PYTHONPATH uv run python benchmarks/compare_action_policies.py
    env -u PYTHONPATH uv run python benchmarks/compare_action_policies.py --steps 2000

The result is written to ``artifacts/policy_comparison.json``.  The existing
``FlowActionExpert`` residual baseline is also measured for reference so the
three "absolutely trained" families are not compared in a vacuum.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

from llm_robot.core.constants import POSITION_SCALE, VELOCITY_SCALE
from llm_robot.models.action_expert import (
    ExpertConfig,
    FlowActionExpert,
    train_flow_expert,
    evaluate_expert,
)
from llm_robot.models.action_policies import (
    ActConfig,
    DiffusionConfig,
    FlowMatchingConfig,
    evaluate_policy,
    train_act,
    train_diffusion,
    train_flow_matching,
)
from llm_robot.benchmarks.suite import load_suite, run_suite
from llm_robot.config import RobotSettings
from llm_robot.planning.planner import RuleBasedPlanner
from llm_robot.simulation.synthesis import generate_joint_dataset

OUT = Path("artifacts/policy_comparison.json")
JOINT_DIM = 7
CHUNK_HORIZON = 10
CHUNK_DT = 0.05
CONTROL_DT = 0.01


def _split(dataset: dict[str, np.ndarray], seed: int = 0, test_fraction: float = 0.2):
    """Deterministic train/test split of the generated dataset."""
    rng = np.random.default_rng(seed)
    order = rng.permutation(len(dataset["conditions"]))
    cut = int(round(len(order) * (1.0 - float(test_fraction))))
    train_idx, test_idx = order[:cut], order[cut:]
    return (
        {
            "conditions": dataset["conditions"][train_idx],
            "chunks": dataset["chunks"][train_idx],
        },
        {
            "conditions": dataset["conditions"][test_idx],
            "chunks": dataset["chunks"][test_idx],
        },
    )


def _replay_error(policy: Any, test: dict[str, np.ndarray], horizon: int = 3) -> dict[str, float]:
    """One-chunk open-loop replay error against the true chunk's next rows.

    A policy whose chunk is wrong predicts the next joint positions badly even
    if its per-row averages look fine, so the last-row error of the first
    ``horizon`` rows is a proxy for closed-loop tracking.
    """
    errors: list[float] = []
    count = len(test["conditions"])
    for index in range(count):
        cond = test["conditions"][index]
        q = cond[:JOINT_DIM] * POSITION_SCALE
        qd = cond[JOINT_DIM : 2 * JOINT_DIM] * VELOCITY_SCALE
        q_target = cond[2 * JOINT_DIM : 3 * JOINT_DIM] * POSITION_SCALE
        # The new policy families accept deterministic=True; the legacy
        # FlowActionExpert is deterministic by default (stochastic=False).
        try:
            chunk = policy.sample(q, qd, q_target, deterministic=True).positions
        except TypeError:
            chunk = policy.sample(q, qd, q_target).positions
        errors.append(
            float(
                np.mean(
                    np.abs(chunk[:horizon] - np.asarray(test["chunks"][index])[:horizon])
                )
            )
        )
    return {
        "open_loop_prefix_error_rad": float(np.mean(errors)),
        "open_loop_prefix_error_max_rad": float(np.max(errors)),
        "horizon_rows": int(horizon),
    }


def _closed_loop_success(policy: Any, *, seed: int = 0) -> dict[str, Any]:
    """Run the standard 3-DOF suite with this policy as the System-1 expert.

    The standard suite is the repository's own closed-loop acceptance test:
    DeepSeek/rule planner -> action chunks -> 3-DOF plan arm.  Returns the
    number of succeeded tasks and the per-task outcomes.
    """
    settings = RobotSettings()
    suite = load_suite("benchmarks/standard_suite.json")
    planner = RuleBasedPlanner()
    report = run_suite(
        suite,
        expert=policy,
        planner=planner,
        robot_settings=settings,
        strict_plan=False,
        seed=int(seed),
    )
    outcomes = []
    for task in report.tasks:
        result = task.result
        outcomes.append(
            {
                "id": str(task.id),
                "success": bool(result is not None and result.success),
                "error": task.error,
            }
        )
    return {
        "tasks": len(report.tasks),
        "succeeded": sum(1 for item in outcomes if item["success"]),
        "success_rate": (
            float(sum(1 for item in outcomes if item["success"])) / max(len(outcomes), 1)
        ),
        "per_task": outcomes,
    }


def run_comparison(
    *,
    seed: int = 0,
    steps: int = 6000,
    batch_size: int = 64,
    num_train: int = 128,
    num_test: int = 32,
    device: str | None = None,
    verbose: bool = True,
    closed_loop: bool = False,
) -> dict[str, Any]:
    """Train and compare the three policy families on one dataset."""
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(seed)
    full = generate_joint_dataset(
        JOINT_DIM,
        np.full(JOINT_DIM, -3.0),
        np.full(JOINT_DIM, 3.0),
        num_pairs=int(num_train) + int(num_test),
        seed=seed,
        chunk_horizon=CHUNK_HORIZON,
        chunk_dt=CHUNK_DT,
        control_dt=CONTROL_DT,
    )
    train, test = _split(full, seed=seed, test_fraction=num_test / (num_train + num_test))

    lrs = {"act": 1e-2, "diffusion": 3e-3, "flow_matching": 3e-3}
    families = {
        "act": (ActConfig(joint_dim=JOINT_DIM), train_act),
        "diffusion": (DiffusionConfig(joint_dim=JOINT_DIM), train_diffusion),
        "flow_matching": (FlowMatchingConfig(joint_dim=JOINT_DIM), train_flow_matching),
    }
    results: dict[str, Any] = {}
    for name, (config, trainer) in families.items():
        started = time.time()
        policy = trainer(
            config,
            train,
            steps=int(steps),
            batch_size=int(batch_size),
            learning_rate=lrs[name],
            seed=seed,
            device=device,
        )
        train_seconds = time.time() - started
        train_metrics = evaluate_policy(
            policy, train, num_samples=num_train, seed=seed + 1, deterministic=True
        )
        test_metrics = evaluate_policy(
            policy,
            test,
            num_samples=num_test,
            seed=seed + 1,
            deterministic=True,
            timed=True,
        )
        replay = _replay_error(policy, test)
        results[name] = {
            "config": {
                "joint_dim": JOINT_DIM,
                "chunk_horizon": CHUNK_HORIZON,
                "chunk_dt": CHUNK_DT,
                "steps": int(steps),
                "batch_size": int(batch_size),
                "learning_rate": lrs[name],
                **(
                    {
                        "prediction_type": getattr(config, "prediction_type", None),
                        "inference_steps": getattr(config, "inference_steps", None),
                        "flow_steps": getattr(config, "flow_steps", None),
                        "kl_weight": getattr(config, "kl_weight", None),
                    }
                ),
            },
            "train_seconds": round(float(train_seconds), 2),
            "train": train_metrics,
            "test": test_metrics,
            "open_loop": replay,
        }
        if verbose:
            print(
                f"{name:14s} test mae={test_metrics['mean_abs_error_rad']:.4f} "
                f"last_row={test_metrics['last_row_error_rad']:.4f} "
                f"inference_ms={test_metrics['inference_ms_mean']:.2f} "
                f"train_s={train_seconds:.1f}",
                flush=True,
            )

    # Reference: the repository's existing residual FlowActionExpert.
    baseline_config = ExpertConfig(
        joint_dim=JOINT_DIM,
        chunk_horizon=CHUNK_HORIZON,
        chunk_dt=CHUNK_DT,
        hidden_dim=96,
        depth=2,
        flow_steps=6,
    )
    started = time.time()
    baseline = train_flow_expert(
        baseline_config, train, steps=int(steps), batch_size=int(batch_size), seed=seed
    )
    baseline_seconds = time.time() - started
    baseline_metrics = evaluate_expert(baseline, test, num_samples=num_test, seed=seed + 1)
    baseline_replay = _replay_error(baseline, test)
    results["flow_action_expert_residual"] = {
        "config": {
            "joint_dim": JOINT_DIM,
            "chunk_horizon": CHUNK_HORIZON,
            "hidden_dim": 96,
            "depth": 2,
            "flow_steps": 6,
            "steps": int(steps),
        },
        "train_seconds": round(float(baseline_seconds), 2),
        "test": baseline_metrics,
        "open_loop": baseline_replay,
        "note": (
            "residual head over joint-space interpolation (repository default); "
            "reports reconstruction only, no latency timing"
        ),
    }
    if verbose:
        print(
            f"{'flow_expert':14s} test mae={baseline_metrics['mean_abs_error_rad']:.4f}"
            f" train_s={baseline_seconds:.1f}",
            flush=True,
        )

    # ---- residual mode: same families, residual over the interpolation ----
    for name, (config, trainer) in families.items():
        residual_config = config.__class__(**{**config.as_dict(), "residual": True})
        started = time.time()
        policy = trainer(
            residual_config,
            train,
            steps=int(steps),
            batch_size=int(batch_size),
            learning_rate=lrs[name],
            seed=seed,
            device=device,
        )
        train_seconds = time.time() - started
        test_metrics = evaluate_policy(
            policy,
            test,
            num_samples=num_test,
            seed=seed + 1,
            deterministic=True,
            timed=True,
        )
        results[f"{name}_residual"] = {
            "config": {"residual": True, "steps": int(steps), "learning_rate": lrs[name]},
            "train_seconds": round(float(train_seconds), 2),
            "test": test_metrics,
            "open_loop": _replay_error(policy, test),
        }
        if verbose:
            print(
                f"{name + '_residual':22s} test mae={test_metrics['mean_abs_error_rad']:.4f} "
                f"inference_ms={test_metrics['inference_ms_mean']:.2f}",
                flush=True,
            )

    if closed_loop:
        # The standard suite is a 3-DOF planar-arm acceptance test: train each
        # family on the matching 3-DOF dataset, then measure closed-loop
        # success rate through planner -> chunk executor -> arm.
        settings = RobotSettings()
        settings.control_dt  # noqa: B018  (validate settings)
        loop_dataset = generate_joint_dataset(
            3,
            np.full(3, -2.6),
            np.full(3, 2.6),
            num_pairs=400,
            seed=seed,
            chunk_horizon=CHUNK_HORIZON,
            chunk_dt=CHUNK_DT,
            control_dt=settings.control_dt,
        )
        closed_loop_results: dict[str, Any] = {}
        for name, (config, trainer) in families.items():
            for residual in (False, True):
                loop_config = config.__class__(
                    **{
                        **config.as_dict(),
                        "joint_dim": 3,
                        "residual": residual,
                    }
                )
                policy = trainer(
                    loop_config,
                    loop_dataset,
                    steps=int(steps),
                    batch_size=int(batch_size),
                    learning_rate=lrs[name],
                    seed=seed,
                    device=device,
                )
                key = name + ("_residual" if residual else "")
                closed_loop_results[key] = _closed_loop_success(policy, seed=seed)
        # Reference interpolation baseline (no learned policy).
        from llm_robot.models.action_types import ActionChunk

        class _InterpPolicy:
            def sample(self, q, qd, q_target, generator=None, skill="reach", **kw):
                horizon = CHUNK_HORIZON
                fractions = np.linspace(1.0 / horizon, 1.0, horizon)[:, None]
                positions = np.asarray(q)[None, :] + fractions * (
                    np.asarray(q_target)[None, :] - np.asarray(q)[None, :]
                )
                return ActionChunk(positions=positions, dt=CHUNK_DT, skill=skill)

        closed_loop_results["interpolation_baseline"] = _closed_loop_success(
            _InterpPolicy(), seed=seed
        )
        # Reference: the repository's residual FlowActionExpert on the 3-DOF arm.
        baseline_loop = train_flow_expert(
            ExpertConfig(
                joint_dim=3,
                chunk_horizon=CHUNK_HORIZON,
                chunk_dt=CHUNK_DT,
                hidden_dim=96,
                depth=2,
                flow_steps=6,
            ),
            loop_dataset,
            steps=int(steps),
            batch_size=int(batch_size),
            seed=seed,
        )
        closed_loop_results["flow_action_expert_residual"] = _closed_loop_success(
            baseline_loop, seed=seed
        )
        payload_closed_loop = closed_loop_results
    else:
        payload_closed_loop = None

    payload = {
        "dataset": {
            "source": "llm_robot.simulation.synthesis.generate_joint_dataset",
            "joint_dim": JOINT_DIM,
            "chunk_horizon": CHUNK_HORIZON,
            "chunk_dt_s": CHUNK_DT,
            "control_dt_s": CONTROL_DT,
            "num_train": int(num_train),
            "num_test": int(num_test),
            "seed": int(seed),
        },
        "training": {
            "steps": int(steps),
            "batch_size": int(batch_size),
            "device": device,
            "seed": int(seed),
            "learning_rates": lrs,
        },
        "policies": results,
        **({"closed_loop": payload_closed_loop} if payload_closed_loop is not None else {}),
    }
    return payload


def summary_table(payload: dict[str, Any]) -> list[dict[str, Any]]:
    """Flatten the comparison into rows for quick human/JSON inspection."""
    rows = []
    closed_loop = payload.get("closed_loop") or {}
    for name, entry in payload["policies"].items():
        test = entry.get("test", {})
        loop_entry = closed_loop.get(name) or closed_loop.get(
            name.replace("_residual", "")
        )
        rows.append(
            {
                "policy": name,
                "test_mean_abs_error_rad": test.get("mean_abs_error_rad"),
                "test_last_row_error_rad": test.get("last_row_error_rad"),
                "test_first_row_error_rad": test.get("first_row_error_rad"),
                "inference_ms_mean": test.get("inference_ms_mean"),
                "inference_ms_p95": test.get("inference_ms_p95"),
                "open_loop_prefix_error_rad": entry.get("open_loop", {}).get(
                    "open_loop_prefix_error_rad"
                ),
                "train_seconds": entry.get("train_seconds"),
                "closed_loop_success_rate": (
                    None
                    if not isinstance(loop_entry, dict)
                    else loop_entry.get("success_rate")
                ),
            }
        )
    if closed_loop:
        for name, entry in closed_loop.items():
            if any(row["policy"] == name for row in rows):
                continue
            rows.append(
                {
                    "policy": name,
                    "closed_loop_success_rate": (
                        entry.get("success_rate") if isinstance(entry, dict) else None
                    ),
                }
            )
    return rows


def main(argv: list[str] | None = None) -> dict[str, Any]:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--steps", type=int, default=6000)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--num-train", type=int, default=128)
    parser.add_argument("--num-test", type=int, default=32)
    parser.add_argument("--device", default=None)
    parser.add_argument("--out", default=str(OUT))
    parser.add_argument(
        "--closed-loop",
        action="store_true",
        help="also run the 3-DOF standard suite (planner -> chunks -> arm) per policy",
    )
    args = parser.parse_args(argv)

    payload = run_comparison(
        seed=args.seed,
        steps=args.steps,
        batch_size=args.batch_size,
        num_train=args.num_train,
        num_test=args.num_test,
        device=args.device,
        closed_loop=bool(args.closed_loop),
    )
    payload["summary"] = summary_table(payload)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(json.dumps(payload["summary"], indent=2))
    return payload


if __name__ == "__main__":
    main()
