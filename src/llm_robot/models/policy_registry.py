"""Registry of System-1 policies (arm trajectory vs dexterous hand).

The review called out that a single 7-D joint model cannot represent a
dexterous hand.  This registry makes the separation explicit: each policy
declares its own observation contract and action space, and nothing forces the
arm and hand to share a ``joint_dim``.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Optional

import numpy as np


@dataclass(frozen=True)
class PolicySpec:
    """Static description of one System-1 policy."""

    name: str
    role: str  # "arm_trajectory" | "hand_manipulation" | "arm_policy"
    observation_keys: tuple[str, ...]
    action_dim: int
    description: str = ""
    factory: Optional[Callable[[Any], Any]] = None
    metadata: dict[str, Any] = field(default_factory=dict)


class PolicyRegistry:
    """Name -> PolicySpec lookup with explicit role filtering."""

    def __init__(self) -> None:
        self._specs: dict[str, PolicySpec] = {}

    def register(self, spec: PolicySpec) -> None:
        if spec.role not in ("arm_trajectory", "hand_manipulation", "arm_policy"):
            raise ValueError(f"unsupported policy role {spec.role!r}")
        if spec.name in self._specs:
            raise ValueError(f"policy {spec.name!r} is already registered")
        if int(spec.action_dim) == 0 or int(spec.action_dim) < -1:
            raise ValueError("action_dim must be >= 1, or -1 when it depends on config")
        if not spec.observation_keys:
            raise ValueError("observation_keys must not be empty")
        self._specs[spec.name] = spec

    def get(self, name: str) -> PolicySpec:
        try:
            return self._specs[str(name)]
        except KeyError as exc:
            raise KeyError(f"policy {name!r} is not registered; available: {sorted(self._specs)}") from exc

    def names(self, *, role: Optional[str] = None) -> list[str]:
        if role is None:
            return sorted(self._specs)
        return sorted(name for name, spec in self._specs.items() if spec.role == role)

    def build(self, name: str, **kwargs: Any) -> Any:
        spec = self.get(name)
        if spec.factory is None:
            raise RuntimeError(f"policy {name!r} has no factory registered")
        return spec.factory(**kwargs)

    def describe(self) -> list[dict[str, Any]]:
        return [
            {
                "name": spec.name,
                "role": spec.role,
                "observation_keys": list(spec.observation_keys),
                "action_dim": int(spec.action_dim),
                "description": spec.description,
            }
            for spec in self._specs.values()
        ]


def default_policy_registry() -> PolicyRegistry:
    """Registry populated with the built-in arm trajectory expert."""
    registry = PolicyRegistry()

    def _build_arm(variant: str = "joint_residual_deterministic", **kwargs: Any) -> Any:
        from .trajectory_expert import build_trajectory_expert

        return build_trajectory_expert(variant, **kwargs)

    registry.register(
        PolicySpec(
            name="joint_residual_deterministic",
            role="arm_trajectory",
            observation_keys=("q", "qd", "q_target"),
            action_dim=-1,
            description="Single-pass joint residual expert (demo executor default)",
            factory=lambda **kwargs: _build_arm("joint_residual_deterministic", **kwargs),
            metadata={"horizon_aware": True, "deterministic": True},
        )
    )
    registry.register(
        PolicySpec(
            name="joint_residual_flow",
            role="arm_trajectory",
            observation_keys=("q", "qd", "q_target"),
            action_dim=-1,
            description="Rectified-flow stochastic joint chunk sampler",
            factory=lambda **kwargs: _build_arm("joint_residual_flow", **kwargs),
            metadata={"horizon_aware": True, "deterministic": False},
        )
    )

    # The three compared "absolute chunk" policy families (same interface as
    # FlowActionExpert: sample(q, qd, q_target) -> ActionChunk).
    def _build_policy_family(family: str, **kwargs: Any) -> Any:
        from .action_policies import (
            ActPolicy,
            DiffusionPolicy,
            FlowMatchingPolicy,
        )

        if family == "act":
            return ActPolicy(**kwargs)
        if family == "diffusion":
            return DiffusionPolicy(**kwargs)
        if family == "flow_matching":
            return FlowMatchingPolicy(**kwargs)
        raise KeyError(family)

    registry.register(
        PolicySpec(
            name="act_policy",
            role="arm_policy",
            observation_keys=("q", "qd", "q_target"),
            action_dim=-1,
            description="ACT (CVAE action-chunking) absolute chunk policy",
            factory=lambda **kwargs: _build_policy_family("act", **kwargs),
            metadata={"horizon_aware": True, "deterministic": True},
        )
    )
    registry.register(
        PolicySpec(
            name="diffusion_policy",
            role="arm_policy",
            observation_keys=("q", "qd", "q_target"),
            action_dim=-1,
            description="Diffusion Policy (DDPM train / DDIM sample) chunk policy",
            factory=lambda **kwargs: _build_policy_family("diffusion", **kwargs),
            metadata={"horizon_aware": True, "deterministic": True},
        )
    )
    registry.register(
        PolicySpec(
            name="flow_matching_policy",
            role="arm_policy",
            observation_keys=("q", "qd", "q_target"),
            action_dim=-1,
            description="Flow Matching (rectified flow) chunk policy",
            factory=lambda **kwargs: _build_policy_family("flow_matching", **kwargs),
            metadata={"horizon_aware": True, "deterministic": True},
        )
    )
    return registry


def action_chunk_shape(chunk: Any) -> tuple[int, int]:
    """Return ``(horizon, dim)`` of an ActionChunk-like object."""
    positions = np.asarray(getattr(chunk, "positions", chunk), dtype=float)
    if positions.ndim != 2:
        raise ValueError(f"action chunk must be 2-D, got shape {positions.shape}")
    return int(positions.shape[0]), int(positions.shape[1])
