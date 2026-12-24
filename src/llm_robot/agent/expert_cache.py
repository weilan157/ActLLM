"""Persistent cache and factory for the small demo System-1 joint expert.

The factory lives in the agent layer because it composes robot geometry + data
generation + model training; the model itself (models.action_expert) stays
independent of any simulator.

Training the demo expert only takes a fraction of a second, but rebuilding it
on every environment switch (and every test) is wasted work.  The cache key
captures every input that affects the trained weights: robot geometry,
control rate, network shape and training seed.  A corrupt or incompatible
cache never breaks a launch; it is simply retrained and replaced atomically.
"""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from typing import Any, Optional

from ..models.action_expert import (
    ExpertConfig,
    FlowActionExpert,
    train_flow_expert,
)
from ..simulation.synthesis import generate_joint_dataset

CACHE_SCHEMA = 1
DEMO_HIDDEN_DIM = 96
DEMO_DEPTH = 2
DEMO_FLOW_STEPS = 6
DEMO_DATASET_PAIRS = 160
DEMO_TRAIN_STEPS = 120
DEMO_BATCH_SIZE = 64
DEMO_SEED = 0


def expert_cache_dir() -> Path:
    """Directory for cached experts; overridable for tests and portable installs."""
    override = os.environ.get("LLM_ROBOT_EXPERT_CACHE", "").strip()
    if override:
        return Path(override).expanduser()
    cache_root = os.environ.get("LLM_ROBOT_CACHE_DIR", "").strip()
    if cache_root:
        return Path(cache_root).expanduser() / "experts"
    return Path.home() / ".cache" / "llm_robot" / "experts"


def demo_expert_payload(sim: Any) -> dict[str, Any]:
    """Return the complete, deterministic recipe used to build a demo expert."""
    low = [round(float(value), 8) for value in sim.joint_low]
    high = [round(float(value), 8) for value in sim.joint_high]
    return {
        "schema": CACHE_SCHEMA,
        "joint_dim": int(sim.arm_dof),
        "joint_low": low,
        "joint_high": high,
        "control_dt": round(float(sim.control_dt), 8),
        "chunk_horizon": 10,
        "chunk_dt": 0.05,
        "hidden_dim": DEMO_HIDDEN_DIM,
        "depth": DEMO_DEPTH,
        "flow_steps": DEMO_FLOW_STEPS,
        "residual_scale": 1.0,
        "dataset": {
            "num_pairs": DEMO_DATASET_PAIRS,
            "seed": DEMO_SEED,
            "control_dt": round(float(sim.control_dt), 8),
            "kp": 225.0,
            "kd": 30.0,
            "max_joint_speed": 4.0,
            "min_target_distance": 0.35,
            "near_fraction": 0.25,
            "near_radius": 0.15,
        },
        "train": {"steps": DEMO_TRAIN_STEPS, "batch_size": DEMO_BATCH_SIZE, "seed": DEMO_SEED},
    }


def demo_expert_cache_key(sim: Any) -> str:
    payload = demo_expert_payload(sim)
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:16]


def demo_expert_cache_path(sim: Any) -> Path:
    return expert_cache_dir() / f"demo_joint_{int(sim.arm_dof)}dof_{demo_expert_cache_key(sim)}.pt"


def build_demo_expert(sim: Any) -> FlowActionExpert:
    """Train a small joint action expert sized to the active robot."""
    config = ExpertConfig(
        joint_dim=int(sim.arm_dof),
        chunk_horizon=10,
        chunk_dt=0.05,
        hidden_dim=DEMO_HIDDEN_DIM,
        depth=DEMO_DEPTH,
        flow_steps=DEMO_FLOW_STEPS,
    )
    dataset = generate_joint_dataset(
        config.joint_dim,
        sim.joint_low,
        sim.joint_high,
        num_pairs=DEMO_DATASET_PAIRS,
        seed=DEMO_SEED,
        chunk_horizon=config.chunk_horizon,
        chunk_dt=config.chunk_dt,
        control_dt=sim.control_dt,
    )
    return train_flow_expert(
        config,
        dataset,
        steps=DEMO_TRAIN_STEPS,
        batch_size=DEMO_BATCH_SIZE,
        seed=DEMO_SEED,
    )


def _matches_expected_recipe(expert: FlowActionExpert, sim: Any) -> bool:
    config = expert.config
    return bool(
        int(config.joint_dim) == int(sim.arm_dof)
        and int(config.chunk_horizon) == 10
        and abs(float(config.chunk_dt) - 0.05) < 1e-9
        and int(config.hidden_dim) == DEMO_HIDDEN_DIM
        and int(config.depth) == DEMO_DEPTH
        and int(config.flow_steps) == DEMO_FLOW_STEPS
    )


def _try_load(path: Path, sim: Any) -> Optional[FlowActionExpert]:
    try:
        if not path.is_file():
            return None
        expert = FlowActionExpert.load(path)
        return expert if _matches_expected_recipe(expert, sim) else None
    except Exception:
        return None


def _save_atomic(expert: FlowActionExpert, path: Path) -> bool:
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_name(path.name + f".{os.getpid()}.tmp")
        expert.save(tmp)
        os.replace(tmp, path)
        return True
    except Exception:
        try:
            tmp.unlink(missing_ok=True)
        except Exception:
            pass
        return False


def load_or_build_demo_expert(
    sim: Any,
    model_path: Optional[str] = None,
    *,
    use_cache: bool = True,
    cache_dir: Optional[str | Path] = None,
) -> FlowActionExpert:
    """Load a matching checkpoint, else a cached demo expert, else train one.

    ``model_path`` remains the highest-priority source (legacy CLI semantics).
    If it cannot be loaded, a deterministic per-robot cache is tried before
    training.  Any failure in cache I/O falls back to training and never blocks
    a launch.
    """
    if model_path:
        candidate = _try_load(Path(model_path), sim)
        if candidate is not None:
            return candidate
        # A caller-specified but missing/corrupt checkpoint should still allow
        # the demo to start; fall through to the shared cache / fresh build.

    if use_cache:
        cache_path = (
            Path(cache_dir).expanduser() / f"demo_joint_{int(sim.arm_dof)}dof_{demo_expert_cache_key(sim)}.pt"
            if cache_dir is not None
            else demo_expert_cache_path(sim)
        )
        cached = _try_load(cache_path, sim)
        if cached is not None:
            return cached
    else:
        cache_path = None

    expert = build_demo_expert(sim)
    if use_cache and cache_path is not None:
        _save_atomic(expert, cache_path)
    return expert
