"""Reproducible experiment ledger and model-comparison reports.

The review asked for a unified experiment record (robot config, environment,
dataset version, model checkpoint, seed, task definition, execution trace,
success metrics, failure analysis) and a fair ACT / Diffusion / Flow comparison
on the same data and evaluation protocol.

This module provides the record schema plus a small aggregator that can compare
several runs (e.g. deterministic residual vs flow sampler, or two checkpoints)
on the same task set, reporting Success Rate, inference latency, chunk
consistency, generalization (per-scenario), recovery rate and failure reasons.

Pure Python/NumPy: no torch/torch/simulator import.
"""

from __future__ import annotations

import json
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable, Mapping, Optional

import numpy as np


@dataclass
class ExperimentRecord:
    """One reproducible run: configuration + results + failure analysis."""

    experiment_id: str
    created_at: str
    instruction: str
    task_id: str = ""
    env_name: str = ""
    manipulator: str = ""
    gripper: str = ""
    dataset_version: str = ""
    checkpoint: str = ""
    model_variant: str = ""  # e.g. "deterministic_residual" | "flow_matching" | "act" | "diffusion"
    seed: int = 0
    success: bool = False
    failure_reason: str = ""
    duration_s: float = 0.0
    inference_latency_ms: float = 0.0
    chunk_consistency: float = 0.0
    recovery_rate: float = 0.0
    metrics: dict[str, Any] = field(default_factory=dict)
    trace: list[dict[str, Any]] = field(default_factory=list)
    extra: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "experiment_id": self.experiment_id,
            "created_at": self.created_at,
            "task": {
                "instruction": self.instruction,
                "task_id": self.task_id,
                "env": self.env_name,
            },
            "robot": {"manipulator": self.manipulator, "gripper": self.gripper},
            "dataset_version": self.dataset_version,
            "checkpoint": self.checkpoint,
            "model_variant": self.model_variant,
            "seed": int(self.seed),
            "result": {
                "success": bool(self.success),
                "failure_reason": self.failure_reason,
                "duration_s": float(self.duration_s),
                "inference_latency_ms": float(self.inference_latency_ms),
                "chunk_consistency": float(self.chunk_consistency),
                "recovery_rate": float(self.recovery_rate),
                "metrics": dict(self.metrics),
            },
            "trace": list(self.trace),
            "extra": dict(self.extra),
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> "ExperimentRecord":
        task = payload.get("task") or {}
        robot = payload.get("robot") or {}
        result = payload.get("result") or {}
        return cls(
            experiment_id=str(payload.get("experiment_id") or uuid.uuid4().hex[:12]),
            created_at=str(payload.get("created_at") or ""),
            instruction=str(task.get("instruction", "")),
            task_id=str(task.get("task_id", "")),
            env_name=str(task.get("env", "")),
            manipulator=str(robot.get("manipulator", "")),
            gripper=str(robot.get("gripper", "")),
            dataset_version=str(payload.get("dataset_version", "")),
            checkpoint=str(payload.get("checkpoint", "")),
            model_variant=str(payload.get("model_variant", "")),
            seed=int(payload.get("seed", 0) or 0),
            success=bool(result.get("success", False)),
            failure_reason=str(result.get("failure_reason", "")),
            duration_s=float(result.get("duration_s", 0.0) or 0.0),
            inference_latency_ms=float(result.get("inference_latency_ms", 0.0) or 0.0),
            chunk_consistency=float(result.get("chunk_consistency", 0.0) or 0.0),
            recovery_rate=float(result.get("recovery_rate", 0.0) or 0.0),
            metrics=dict(result.get("metrics") or {}),
            trace=list(payload.get("trace") or []),
            extra=dict(payload.get("extra") or {}),
        )

    def save(self, path: str | Path) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.to_dict(), indent=2, ensure_ascii=False), encoding="utf-8")
        return path

    @classmethod
    def load(cls, path: str | Path) -> "ExperimentRecord":
        return cls.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))


def new_experiment(
    instruction: str,
    *,
    env_name: str = "",
    manipulator: str = "",
    gripper: str = "",
    task_id: str = "",
    seed: int = 0,
    model_variant: str = "",
    checkpoint: str = "",
    dataset_version: str = "",
) -> ExperimentRecord:
    """Create a record with a fresh id and UTC timestamp."""
    created = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    return ExperimentRecord(
        experiment_id=uuid.uuid4().hex[:12],
        created_at=created,
        instruction=str(instruction),
        task_id=str(task_id),
        env_name=str(env_name),
        manipulator=str(manipulator),
        gripper=str(gripper),
        dataset_version=str(dataset_version),
        checkpoint=str(checkpoint),
        model_variant=str(model_variant),
        seed=int(seed),
    )


@dataclass
class VariantSummary:
    """Aggregated metrics for one model variant over an experiment set."""

    variant: str
    runs: int = 0
    successes: int = 0
    mean_latency_ms: float = 0.0
    mean_chunk_consistency: float = 0.0
    mean_recovery_rate: float = 0.0
    failure_reasons: dict[str, int] = field(default_factory=dict)
    per_task: dict[str, dict[str, Any]] = field(default_factory=dict)

    @property
    def success_rate(self) -> float:
        return self.successes / self.runs if self.runs else 0.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "variant": self.variant,
            "runs": self.runs,
            "successes": self.successes,
            "success_rate": self.success_rate,
            "mean_latency_ms": self.mean_latency_ms,
            "mean_chunk_consistency": self.mean_chunk_consistency,
            "mean_recovery_rate": self.mean_recovery_rate,
            "failure_reasons": dict(self.failure_reasons),
            "per_task": dict(self.per_task),
        }


def summarize_variants(records: Iterable[ExperimentRecord]) -> dict[str, VariantSummary]:
    """Group records by ``model_variant`` and compute comparable metrics."""
    groups: dict[str, list[ExperimentRecord]] = {}
    for record in records:
        groups.setdefault(record.model_variant or "unknown", []).append(record)
    out: dict[str, VariantSummary] = {}
    for variant, items in groups.items():
        failures: dict[str, int] = {}
        for item in items:
            if not item.success:
                key = item.failure_reason or "unknown"
                failures[key] = failures.get(key, 0) + 1
        per_task: dict[str, dict[str, Any]] = {}
        for task_id in sorted({item.task_id or item.instruction for item in items}):
            task_items = [item for item in items if (item.task_id or item.instruction) == task_id]
            ok = sum(1 for item in task_items if item.success)
            per_task[task_id] = {"runs": len(task_items), "success_rate": ok / len(task_items)}
        out[variant] = VariantSummary(
            variant=variant,
            runs=len(items),
            successes=sum(1 for item in items if item.success),
            mean_latency_ms=float(np.mean([item.inference_latency_ms for item in items])) if items else 0.0,
            mean_chunk_consistency=float(np.mean([item.chunk_consistency for item in items])) if items else 0.0,
            mean_recovery_rate=float(np.mean([item.recovery_rate for item in items])) if items else 0.0,
            failure_reasons=dict(sorted(failures.items())),
            per_task=per_task,
        )
    return out


def compare_variants(records: Iterable[ExperimentRecord]) -> dict[str, Any]:
    """Fair-comparison table across model variants (same records in, table out)."""
    summaries = summarize_variants(records)
    return {
        "variants": {name: summary.to_dict() for name, summary in summaries.items()},
        "ranking_by_success_rate": [
            name
            for name, _ in sorted(
                summaries.items(), key=lambda kv: (-kv[1].success_rate, kv[1].mean_latency_ms)
            )
        ],
    }


def chunk_consistency(previous: Any, current: Any) -> float:
    """Normalized smoothness between two chunks (1.0 = identical overlap).

    Both chunks are ``(K, D)`` arrays.  The overlapping prefix/suffix is
    compared; a smaller mean absolute difference gives a score closer to 1.
    """
    a = np.asarray(previous, dtype=float)
    b = np.asarray(current, dtype=float)
    if a.ndim != 2 or b.ndim != 2 or a.shape[1] != b.shape[1]:
        raise ValueError("chunks must share (K, D) shape apart from horizon")
    overlap = min(a.shape[0], b.shape[0])
    if overlap == 0:
        return 0.0
    # Compare the tail of a with the head of b, where continuity lives.
    diff = np.mean(np.abs(a[-overlap:] - b[:overlap]))
    return float(np.exp(-diff))


__all__ = [
    "ExperimentRecord",
    "VariantSummary",
    "chunk_consistency",
    "compare_variants",
    "new_experiment",
    "summarize_variants",
]
