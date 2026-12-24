"""Path 2: a continuous action expert with a deterministic residual head and a flow sampler.

The expert maps (q, qd, q_target) to a joint-position chunk over a fixed horizon.
A deterministic residual head minimizes MSE against the simulated dynamics, which is
the right mode for precise single-arm control; the rectified-flow branch remains
available for stochastic/diverse chunk sampling.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Optional

import numpy as np
import torch
import torch.nn as nn

from ..actions.types import ActionChunk
from ..robot.sim_arm import SimArm

POSITION_SCALE = 2.6
VELOCITY_SCALE = 4.0


@dataclass
class ExpertConfig:
    joint_dim: int = 3
    chunk_horizon: int = 10
    chunk_dt: float = 0.05
    condition_dim: Optional[int] = None
    hidden_dim: int = 160
    depth: int = 3
    flow_steps: int = 8
    residual_scale: float = 1.0

    def __post_init__(self) -> None:
        if self.condition_dim is None:
            self.condition_dim = 3 * int(self.joint_dim)
        elif int(self.condition_dim) != 3 * int(self.joint_dim):
            raise ValueError(
                f"condition_dim={self.condition_dim} must equal 3 * joint_dim={3 * int(self.joint_dim)}"
            )


def _sinusoidal_embedding(t: torch.Tensor, dim: int) -> torch.Tensor:
    half = dim // 2
    freqs = torch.exp(torch.arange(half, dtype=t.dtype) * (-np.log(10000.0) / max(half - 1, 1)))
    args = t[:, None] * freqs[None, :]
    return torch.cat([torch.sin(args), torch.cos(args)], dim=-1)


def _baseline_chunks(q: np.ndarray, q_target: np.ndarray, horizon: int) -> np.ndarray:
    """Straight-line joint-space interpolation from q to q_target over the chunk horizon."""
    q = np.asarray(q, dtype=float).reshape(-1)
    q_target = np.asarray(q_target, dtype=float).reshape(-1)
    fractions = np.linspace(1.0 / horizon, 1.0, horizon)[:, None]
    return q[None, :] + fractions * (q_target - q)[None, :]


class _ActionNet(nn.Module):
    def __init__(self, config: ExpertConfig) -> None:
        super().__init__()
        self.config = config
        action_dim = config.chunk_horizon * config.joint_dim
        time_dim = 32
        hidden = config.hidden_dim
        self.time_dim = time_dim
        layers: list[nn.Module] = [
            nn.Linear(config.condition_dim + time_dim, hidden),
            nn.SiLU(),
        ]
        for _ in range(max(config.depth - 1, 0)):
            layers.extend([nn.Linear(hidden, hidden), nn.SiLU()])
        layers.append(nn.Linear(hidden, action_dim))
        self.deterministic_net = nn.Sequential(*layers)

        flow_layers: list[nn.Module] = [
            nn.Linear(action_dim + config.condition_dim + time_dim, hidden),
            nn.SiLU(),
        ]
        for _ in range(max(config.depth - 1, 0)):
            flow_layers.extend([nn.Linear(hidden, hidden), nn.SiLU()])
        flow_layers.append(nn.Linear(hidden, action_dim))
        self.flow_net = nn.Sequential(*flow_layers)

    def predict_residual(self, condition: torch.Tensor) -> torch.Tensor:
        zero_time = torch.zeros((condition.shape[0], self.time_dim), dtype=condition.dtype)
        return self.deterministic_net(torch.cat([condition, zero_time], dim=-1))

    def flow_velocity(self, x_t: torch.Tensor, t: torch.Tensor, condition: torch.Tensor) -> torch.Tensor:
        t_embed = _sinusoidal_embedding(t, self.time_dim)
        return self.flow_net(torch.cat([x_t, condition, t_embed], dim=-1))


class FlowActionExpert:
    """System-1 action expert: single forward pass produces a smooth joint-position chunk."""

    def __init__(self, config: ExpertConfig | None = None, net: Optional[nn.Module] = None) -> None:
        self.config = config or ExpertConfig()
        self.net = net if net is not None else _ActionNet(self.config)
        self.net.eval()

    @property
    def action_dim(self) -> int:
        return self.config.chunk_horizon * self.config.joint_dim

    def _condition(self, q: np.ndarray, qd: np.ndarray, q_target: np.ndarray) -> np.ndarray:
        cond = np.concatenate(
            [
                np.asarray(q, dtype=float).reshape(-1) / POSITION_SCALE,
                np.asarray(qd, dtype=float).reshape(-1) / VELOCITY_SCALE,
                np.asarray(q_target, dtype=float).reshape(-1) / POSITION_SCALE,
            ]
        )
        if cond.shape[0] != self.config.condition_dim:
            raise ValueError(f"condition vector has dim {cond.shape[0]}, expected {self.config.condition_dim}")
        return cond.astype(np.float32)

    @torch.no_grad()
    def sample(
        self,
        q: np.ndarray,
        qd: np.ndarray,
        q_target: np.ndarray,
        steps: Optional[int] = None,
        generator: Optional[torch.Generator] = None,
        skill: str = "reach",
        stochastic: bool = False,
    ) -> ActionChunk:
        cond = torch.from_numpy(self._condition(q, qd, q_target))[None, :]
        baseline = _baseline_chunks(q, q_target, self.config.chunk_horizon)
        if not stochastic:
            residual = self.net.predict_residual(cond).numpy().reshape(self.config.chunk_horizon, self.config.joint_dim)
            residual = residual * self.config.residual_scale
        else:
            steps = self.config.flow_steps if steps is None else int(steps)
            if steps < 1:
                raise ValueError("steps must be >= 1")
            x = torch.randn((1, self.action_dim), generator=generator)
            dt = 1.0 / steps
            for step in range(steps):
                t = torch.full((1,), step * dt)
                x = x + dt * self.net.flow_velocity(x, t, cond)
            residual = x.numpy().reshape(self.config.chunk_horizon, self.config.joint_dim) * self.config.residual_scale
        return ActionChunk(positions=baseline + residual, dt=self.config.chunk_dt, skill=skill)

    def save(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save({"config": asdict(self.config), "state_dict": self.net.state_dict()}, path)

    @classmethod
    def load(cls, path: str | Path) -> "FlowActionExpert":
        payload = torch.load(Path(path), map_location="cpu", weights_only=True)
        config = ExpertConfig(**payload["config"])
        net = _ActionNet(config)
        net.load_state_dict(payload["state_dict"])
        expert = cls(config=config, net=net)
        expert.net.eval()
        return expert


def _rollout_chunk(
    arm: SimArm,
    q: np.ndarray,
    qd: np.ndarray,
    q_target: np.ndarray,
    horizon: int,
    chunk_dt: float,
) -> np.ndarray:
    arm.reset(q=q, gripper=0.0)
    arm.qd = np.asarray(qd, dtype=float).copy()
    ticks_per_chunk = int(round(chunk_dt / arm.control_dt))
    if ticks_per_chunk < 1:
        raise ValueError("chunk_dt must be a multiple of control_dt")
    samples = []
    for _ in range(horizon):
        for _ in range(ticks_per_chunk):
            arm.step(q_target)
        samples.append(arm.q.copy())
    return np.asarray(samples, dtype=float)


def generate_reach_dataset(
    arm: SimArm,
    num_pairs: int = 800,
    seed: int = 0,
    chunk_horizon: int = 10,
    chunk_dt: float = 0.05,
    min_target_distance: float = 0.35,
) -> dict[str, np.ndarray]:
    """Generate (current state, IK target) -> joint trajectory chunk pairs."""
    rng = np.random.default_rng(seed)
    conds, chunks = [], []
    attempts = 0
    max_attempts = num_pairs * 20
    while len(chunks) < num_pairs and attempts < max_attempts:
        attempts += 1
        q = rng.uniform(-1.2, 1.2, size=3)
        qd = rng.uniform(-0.5, 0.5, size=3)
        q_target = rng.uniform(-1.5, 1.5, size=3)
        if float(np.linalg.norm(q_target - q)) < min_target_distance:
            continue
        chunk = _rollout_chunk(arm, q, qd, q_target, chunk_horizon, chunk_dt)
        if not np.all(np.abs(chunk) <= 2.6):
            continue
        conds.append(
            np.concatenate([q / POSITION_SCALE, qd / VELOCITY_SCALE, q_target / POSITION_SCALE])
        )
        chunks.append(chunk)
    if len(chunks) < num_pairs:
        raise RuntimeError(f"only generated {len(chunks)}/{num_pairs} usable training pairs")
    return {
        "conditions": np.asarray(conds, dtype=np.float32),
        "chunks": np.asarray(chunks, dtype=np.float32),
    }


def _rollout_joint_chunk(
    q: np.ndarray,
    qd: np.ndarray,
    q_target: np.ndarray,
    *,
    horizon: int,
    chunk_dt: float,
    control_dt: float,
    kp: float,
    kd: float,
    max_joint_speed: float,
    joint_low: np.ndarray,
    joint_high: np.ndarray,
) -> np.ndarray:
    """Simulate a PD joint-position controller and return the chunk of joint positions."""
    ticks_per_chunk = int(round(chunk_dt / control_dt))
    if ticks_per_chunk < 1:
        raise ValueError("chunk_dt must be a multiple of control_dt")
    q_state = np.asarray(q, dtype=float).reshape(-1).copy()
    v_state = np.asarray(qd, dtype=float).reshape(-1).copy()
    target = np.asarray(q_target, dtype=float).reshape(-1)
    samples = []
    for _ in range(horizon):
        for _ in range(ticks_per_chunk):
            qdd = kp * (target - q_state) - kd * v_state
            v_state = np.clip(v_state + qdd * control_dt, -max_joint_speed, max_joint_speed)
            q_state = np.clip(q_state + v_state * control_dt, joint_low, joint_high)
        samples.append(q_state.copy())
    return np.asarray(samples, dtype=float)


def generate_joint_dataset(
    joint_dim: int,
    joint_low: np.ndarray,
    joint_high: np.ndarray,
    num_pairs: int = 800,
    seed: int = 0,
    chunk_horizon: int = 10,
    chunk_dt: float = 0.05,
    control_dt: float = 0.01,
    kp: float = 225.0,
    kd: float = 30.0,
    max_joint_speed: float = 4.0,
    min_target_distance: float = 0.35,
    near_fraction: float = 0.25,
    near_radius: float = 0.15,
) -> dict[str, np.ndarray]:
    """Generate joint-state -> joint trajectory chunks for an arbitrary DoF robot."""
    low = np.asarray(joint_low, dtype=float).reshape(-1)
    high = np.asarray(joint_high, dtype=float).reshape(-1)
    if low.size != joint_dim or high.size != joint_dim:
        raise ValueError(f"joint limits must have dim {joint_dim}")
    rng = np.random.default_rng(seed)
    conds, chunks = [], []
    attempts = 0
    max_attempts = num_pairs * 20
    while len(chunks) < num_pairs and attempts < max_attempts:
        attempts += 1
        q = rng.uniform(low * 0.45, high * 0.45)
        qd = rng.uniform(-0.5, 0.5, size=joint_dim)
        if rng.random() < near_fraction:
            q_target = np.clip(q + rng.uniform(-near_radius, near_radius, size=joint_dim), low * 0.65, high * 0.65)
        else:
            q_target = rng.uniform(low * 0.65, high * 0.65)
            if float(np.linalg.norm(q_target - q)) < min_target_distance:
                continue
        chunk = _rollout_joint_chunk(
            q,
            qd,
            q_target,
            horizon=chunk_horizon,
            chunk_dt=chunk_dt,
            control_dt=control_dt,
            kp=kp,
            kd=kd,
            max_joint_speed=max_joint_speed,
            joint_low=low,
            joint_high=high,
        )
        conds.append(
            np.concatenate([q / POSITION_SCALE, qd / VELOCITY_SCALE, q_target / POSITION_SCALE])
        )
        chunks.append(chunk)
    if len(chunks) < num_pairs:
        raise RuntimeError(f"only generated {len(chunks)}/{num_pairs} usable training pairs")
    return {
        "conditions": np.asarray(conds, dtype=np.float32),
        "chunks": np.asarray(chunks, dtype=np.float32),
    }


def _residual_targets(conditions: np.ndarray, chunks: np.ndarray, config: ExpertConfig) -> np.ndarray:
    residuals = []
    joint_dim = int(config.joint_dim)
    for cond, chunk in zip(conditions, chunks):
        q = cond[:joint_dim] * POSITION_SCALE
        q_target = cond[2 * joint_dim : 3 * joint_dim] * POSITION_SCALE
        baseline = _baseline_chunks(q, q_target, config.chunk_horizon)
        residuals.append(np.asarray(chunk, dtype=float) - baseline)
    return np.asarray(residuals, dtype=np.float32)


def train_flow_expert(
    config: ExpertConfig,
    dataset: dict[str, np.ndarray],
    steps: int = 1500,
    batch_size: int = 128,
    learning_rate: float = 3e-3,
    seed: int = 0,
    verbose: bool = False,
) -> FlowActionExpert:
    """Train the deterministic residual head and the optional flow sampler."""
    torch.manual_seed(seed)
    residuals = _residual_targets(dataset["conditions"], dataset["chunks"], config)
    scale = float(max(np.max(np.abs(residuals)), 1e-3))
    config.residual_scale = scale

    net = _ActionNet(config)
    optimizer = torch.optim.Adam(net.parameters(), lr=learning_rate)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(steps, 1))
    conditions = torch.from_numpy(dataset["conditions"])
    targets = torch.from_numpy(residuals / scale).reshape(len(residuals), -1)
    rng = torch.Generator().manual_seed(seed)
    n = len(conditions)
    net.train()
    for step in range(steps):
        idx = torch.randint(0, n, (batch_size,), generator=rng)
        x1 = targets[idx]
        condition_batch = conditions[idx]

        deterministic_pred = net.predict_residual(condition_batch)
        deterministic_loss = torch.nn.functional.mse_loss(deterministic_pred, x1)

        x0 = torch.randn((batch_size, targets.shape[1]), generator=rng)
        t = torch.rand((batch_size,), generator=rng)
        x_t = (1.0 - t[:, None]) * x0 + t[:, None] * x1
        flow_pred = net.flow_velocity(x_t, t, condition_batch)
        flow_loss = torch.nn.functional.mse_loss(flow_pred, x1 - x0)

        loss = deterministic_loss + 0.1 * flow_loss
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        scheduler.step()
        if verbose and (step + 1) % 250 == 0:
            print(
                f"step {step + 1}/{steps} det_loss={deterministic_loss.item():.5f} "
                f"flow_loss={flow_loss.item():.5f}"
            )
    net.eval()
    return FlowActionExpert(config=config, net=net)


def evaluate_expert(
    expert: FlowActionExpert,
    dataset: dict[str, np.ndarray],
    num_samples: int = 64,
    seed: int = 0,
    steps: Optional[int] = None,
    stochastic: bool = False,
) -> dict[str, float]:
    """Measure reconstruction error against ground-truth chunks."""
    rng = torch.Generator().manual_seed(seed)
    errors = []
    joint_dim = int(expert.config.joint_dim)
    count = min(num_samples, len(dataset["conditions"]))
    for i in range(count):
        cond = dataset["conditions"][i]
        q = cond[:joint_dim] * POSITION_SCALE
        qd = cond[joint_dim : 2 * joint_dim] * VELOCITY_SCALE
        q_target = cond[2 * joint_dim : 3 * joint_dim] * POSITION_SCALE
        chunk = expert.sample(q, qd, q_target, steps=steps, generator=rng, stochastic=stochastic)
        errors.append(chunk.positions - dataset["chunks"][i])
    stacked = np.abs(np.asarray(errors))
    return {
        "mean_abs_error_rad": float(stacked.mean()),
        "max_abs_error_rad": float(stacked.max()),
        "samples_evaluated": float(count),
    }