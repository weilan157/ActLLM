"""Three learned arm action-chunk policies sharing one interface.

The repository's `FlowActionExpert` is a *residual* head: it predicts a small
offset on top of the straight-line joint interpolation from ``q`` to
``q_target``.  This module adds the two other policy families from the
literature so the arm policy can be compared apples-to-apples:

* :class:`ActPolicy`            - CVAE-style action chunking transformer
  (inspired by ACT / Zhao et al.).  One encoder pass over the action chunk,
  latent ``z`` sampled at train time, decoded in one forward pass.
* :class:`DiffusionPolicy`     - DDPM with a DDIM sampler (Chi et al.),
  MLP demodulator over the chunk horizon.
* :class:`FlowMatchingPolicy`  - rectified flow / flow matching (Lipman et al.,
  as used by pi0), Euler integration from a Gaussian source.

All three expose the same surface the executor already expects::

    chunk = policy.sample(q, qd, q_target, generator=..., skill=...)
    # -> ActionChunk(positions=(K, D), dt=chunk_dt)

and all three train on the same ``{"conditions": (N, 3D), "chunks": (N, K, D)}``
dataset from :mod:`llm_robot.simulation.synthesis`, so a comparison is fair:
same data split, same capacity, same seed, same training budget.

The models are *absolute chunk* generators (not residual), which is the honest
form of ACT / Diffusion / Flow policies in the literature.  A residual offset
(`residual_scale`) can be enabled to keep them compatible with a tight
executor clamp, but the default is the full chunk.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from ..core.constants import POSITION_SCALE, VELOCITY_SCALE
from .action_types import ActionChunk

# ---------------------------------------------------------------------------
# shared pieces
# ---------------------------------------------------------------------------


def _condition_vector(
    q: np.ndarray, qd: np.ndarray, q_target: np.ndarray, joint_dim: int
) -> np.ndarray:
    """Normalised (q, qd, q_target) condition -- identical for every policy."""
    cond = np.concatenate(
        [
            np.asarray(q, dtype=float).reshape(-1) / POSITION_SCALE,
            np.asarray(qd, dtype=float).reshape(-1) / VELOCITY_SCALE,
            np.asarray(q_target, dtype=float).reshape(-1) / POSITION_SCALE,
        ]
    )
    if cond.shape[0] != 3 * int(joint_dim):
        raise ValueError(
            f"condition vector has dim {cond.shape[0]}, expected {3 * int(joint_dim)}"
        )
    return cond.astype(np.float32)


def _chunk_scale_of(policy: Any) -> float:
    """Scale the network output to physical (radian) chunk units.

    The three families train on ``chunks / scale`` (scale = max |chunk|) so the
    denoising/flow target is O(1); ``sample`` multiplies back.  A freshly
    constructed (untrained) policy has no stored scale, in which case the
    output is already compared in the same normalised space.
    """
    return float(getattr(policy, "_chunk_scale", 1.0))


def _interp_baseline(q: np.ndarray, q_target: np.ndarray, horizon: int) -> np.ndarray:
    """Straight-line joint-space interpolation (same baseline the residual
    FlowActionExpert uses), so the three policy families can optionally learn
    a *residual* on top of it instead of an absolute chunk."""
    q = np.asarray(q, dtype=float).reshape(-1)
    q_target = np.asarray(q_target, dtype=float).reshape(-1)
    fractions = np.linspace(1.0 / horizon, 1.0, horizon)[:, None]
    return q[None, :] + fractions * (q_target - q)[None, :]


def _chunk_target(
    chunks: torch.Tensor,
    conditions: torch.Tensor,
    config: Any,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return (target_chunk, baseline_chunk) for absolute or residual learning.

    ``config.residual``:
      * False -> target is the absolute chunk (ACT/Diffusion/Flow as in the
        literature);
      * True  -> target is ``chunk - baseline`` (residual over the joint-space
        interpolation), matching the repository's existing FlowActionExpert.
    ``baseline_chunk`` is the (N, K, D) interpolation for every condition.
    """
    joint_dim = int(config.joint_dim)
    horizon = int(config.chunk_horizon)
    q = conditions[:, :joint_dim] * POSITION_SCALE
    q_target = conditions[:, 2 * joint_dim : 3 * joint_dim] * POSITION_SCALE
    fractions = torch.linspace(1.0 / horizon, 1.0, horizon, device=chunks.device)[:, None]
    baseline = q[:, None, :] + fractions[None, :, :] * (q_target - q)[:, None, :]
    if getattr(config, "residual", False):
        return chunks - baseline, baseline
    return chunks, baseline


def _sinusoidal_embedding(t: torch.Tensor, dim: int) -> torch.Tensor:
    half = dim // 2
    freqs = torch.exp(
        torch.arange(half, dtype=t.dtype, device=t.device)
        * (-math.log(10000.0) / max(half - 1, 1))
    )
    args = t[:, None] * freqs[None, :]
    emb = torch.cat([torch.sin(args), torch.cos(args)], dim=-1)
    if emb.shape[-1] < dim:
        emb = torch.cat([emb, torch.zeros_like(emb[:, : dim - emb.shape[-1]])], dim=-1)
    return emb


def _mlp(in_dim: int, out_dim: int, hidden: int, depth: int) -> nn.Sequential:
    layers: list[nn.Module] = [nn.Linear(in_dim, hidden), nn.SiLU()]
    for _ in range(max(int(depth) - 1, 0)):
        layers.extend([nn.Linear(hidden, hidden), nn.SiLU()])
    layers.append(nn.Linear(hidden, out_dim))
    return nn.Sequential(*layers)


# ---------------------------------------------------------------------------
# ACT (conditional VAE over an action chunk)
# ---------------------------------------------------------------------------


@dataclass
class ActConfig:
    joint_dim: int = 7
    chunk_horizon: int = 10
    chunk_dt: float = 0.05
    hidden_dim: int = 160
    depth: int = 3
    latent_dim: int = 32
    encoder_hidden: int = 128
    kl_weight: float = 1e-3
    # Learn a residual over the joint-space interpolation baseline (matching
    # FlowActionExpert) instead of an absolute chunk.
    residual: bool = False
    action_bounds: Optional[tuple[float, float]] = None

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


class _ActCVAE(nn.Module):
    """``z ~ Enc(chunk)``, ``chunk_hat = Dec(condition, z)`` (ACT-style)."""

    def __init__(self, config: ActConfig) -> None:
        super().__init__()
        self.config = config
        action_dim = config.chunk_horizon * config.joint_dim
        cond_dim = 3 * config.joint_dim
        self.encoder = nn.Sequential(
            nn.Linear(action_dim, config.encoder_hidden),
            nn.SiLU(),
            nn.Linear(config.encoder_hidden, config.encoder_hidden),
            nn.SiLU(),
        )
        self.to_mu = nn.Linear(config.encoder_hidden, config.latent_dim)
        self.to_logvar = nn.Linear(config.encoder_hidden, config.latent_dim)
        self.decoder = _mlp(
            cond_dim + config.latent_dim, action_dim, config.hidden_dim, config.depth
        )

    def encode(self, chunk: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        features = self.encoder(chunk)
        return self.to_mu(features), self.to_logvar(features).clamp(-8.0, 8.0)

    def decode(self, condition: torch.Tensor, z: torch.Tensor) -> torch.Tensor:
        return self.decoder(torch.cat([condition, z], dim=-1))


class ActPolicy:
    """CVAE action-chunking policy (ACT).

    Training samples ``z ~ q(z | chunk)`` and reconstructs the chunk; at
    inference the prior ``z ~ N(0, I)`` is used (``deterministic`` returns
    ``z = 0`` so the comparison is not confounded by sampling noise).
    """

    family = "act"

    def __init__(self, config: Optional[ActConfig] = None, net: Optional[nn.Module] = None) -> None:
        self.config = config or ActConfig()
        self.net = net if net is not None else _ActCVAE(self.config)
        self.net.eval()

    @property
    def action_dim(self) -> int:
        return self.config.chunk_horizon * self.config.joint_dim

    def _output_scale(self) -> float:
        return _chunk_scale_of(self)

    def condition(self, q: np.ndarray, qd: np.ndarray, q_target: np.ndarray) -> np.ndarray:
        return _condition_vector(q, qd, q_target, self.config.joint_dim)

    @torch.no_grad()
    def sample(
        self,
        q: np.ndarray,
        qd: np.ndarray,
        q_target: np.ndarray,
        generator: Optional[torch.Generator] = None,
        skill: str = "reach",
        deterministic: bool = True,
    ) -> ActionChunk:
        cond = torch.from_numpy(self.condition(q, qd, q_target))[None, :]
        device = next(self.net.parameters()).device
        cond = cond.to(device)
        z = torch.zeros(1, self.config.latent_dim, device=device) if deterministic else torch.randn(
            1, self.config.latent_dim, generator=generator, device=device
        )
        chunk = self.net.decode(cond, z).cpu().numpy().reshape(
            self.config.chunk_horizon, self.config.joint_dim
        )
        positions = chunk * self._output_scale()
        if self.config.residual:
            positions = _interp_baseline(q, q_target, self.config.chunk_horizon) + positions
        return ActionChunk(positions=positions, dt=self.config.chunk_dt, skill=skill)

    def save(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "family": self.family,
                "config": self.config.as_dict(),
                "state_dict": self.net.state_dict(),
                "chunk_scale": self._output_scale(),
            },
            path,
        )

    @classmethod
    def load(cls, path: str | Path) -> "ActPolicy":
        payload = torch.load(Path(path), map_location="cpu", weights_only=True)
        config = ActConfig(**payload["config"])
        net = _ActCVAE(config)
        net.load_state_dict(payload["state_dict"])
        policy = cls(config=config, net=net)
        policy._chunk_scale = float(payload.get("chunk_scale", 1.0))
        policy.net.eval()
        return policy


# ---------------------------------------------------------------------------
# Diffusion Policy (DDPM training, DDIM sampling)
# ---------------------------------------------------------------------------


@dataclass
class DiffusionConfig:
    joint_dim: int = 7
    chunk_horizon: int = 10
    chunk_dt: float = 0.05
    hidden_dim: int = 160
    depth: int = 3
    train_diffusion_steps: int = 20
    inference_steps: int = 10
    # Noise schedule on a continuous "noise level" tau in [0, 1] with
    # alpha_bar(tau) = cos(tau * pi/2)^2.  tau=0 is clean (alpha_bar=1),
    # tau=1 is pure noise (alpha_bar=0) -- the standard cosine schedule used by
    # Diffusion Policy, expressed as a noise level rather than a discrete beta
    # list so the DDIM sampler has an exact, monotone path.
    beta_schedule: str = "cosine_tau"
    # "epsilon" predicts the noise; "v" predicts the velocity (x1 - eps).
    # "v" converges markedly faster on this joint-chunk task.
    prediction_type: str = "v"
    # Clamp the predicted clean chunk to +/- this many normalised units.  The
    # x0 estimate divides by sqrt(alpha_bar), which amplifies predictor error
    # at high noise levels; the clamp keeps the sampler from diverging.
    x0_clip: float = 3.0
    residual: bool = False
    action_bounds: Optional[tuple[float, float]] = None

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


class _DiffusionNet(nn.Module):
    """Epsilon / velocity predictor over the flattened chunk."""

    def __init__(self, config: DiffusionConfig) -> None:
        super().__init__()
        self.config = config
        action_dim = config.chunk_horizon * config.joint_dim
        cond_dim = 3 * config.joint_dim
        self.time_dim = 32
        self.net = _mlp(
            action_dim + cond_dim + self.time_dim,
            action_dim,
            config.hidden_dim,
            config.depth,
        )

    def forward(
        self, x_t: torch.Tensor, t: torch.Tensor, condition: torch.Tensor
    ) -> torch.Tensor:
        return self.net(torch.cat([x_t, condition, _sinusoidal_embedding(t, self.time_dim)], dim=-1))


def _cosine_schedule(num_steps: int) -> torch.Tensor:
    """Discrete betas equivalent to alpha_bar(tau) = cos(tau*pi/2)^2.

    Kept for callers that want betas; the sampler below works on ``tau``
    directly via :func:`_alpha_bar_tau` so the noise level is exact.
    """
    tau = torch.linspace(0.0, 1.0, int(num_steps) + 1, dtype=torch.float64)
    alpha_bar = torch.cos(tau * math.pi / 2.0) ** 2
    betas = (1.0 - alpha_bar[1:] / alpha_bar[:-1]).clamp(max=0.999)
    return betas.to(torch.float32)


def _alpha_bar_tau(tau: torch.Tensor) -> torch.Tensor:
    """``alpha_bar(tau) = cos(tau * pi/2)^2`` (1.0 at clean, 0.0 at pure noise)."""
    return torch.cos(tau * (math.pi / 2.0)) ** 2


class DiffusionPolicy:
    """DDPM-trained denoising policy with a deterministic DDIM sampler.

    ``train_diffusion_steps`` are used for the loss; ``inference_steps`` (DDIM)
    control the latency at rollouts, mirroring Diffusion Policy's practise of
    trading a few denoising steps for speed.
    """

    family = "diffusion"

    def __init__(
        self,
        config: Optional[DiffusionConfig] = None,
        net: Optional[nn.Module] = None,
        betas: Optional[torch.Tensor] = None,
    ) -> None:
        self.config = config or DiffusionConfig()
        self.net = net if net is not None else _DiffusionNet(self.config)
        self.betas = (
            _cosine_schedule(self.config.train_diffusion_steps) if betas is None else betas
        )
        self.alphas = 1.0 - self.betas
        self.alphas_cumprod = torch.cumprod(self.alphas, dim=0)
        self.net.eval()

    @property
    def action_dim(self) -> int:
        return self.config.chunk_horizon * self.config.joint_dim

    def _output_scale(self) -> float:
        return _chunk_scale_of(self)

    def condition(self, q: np.ndarray, qd: np.ndarray, q_target: np.ndarray) -> np.ndarray:
        return _condition_vector(q, qd, q_target, self.config.joint_dim)

    @torch.no_grad()
    def sample(
        self,
        q: np.ndarray,
        qd: np.ndarray,
        q_target: np.ndarray,
        generator: Optional[torch.Generator] = None,
        skill: str = "reach",
        deterministic: bool = True,
    ) -> ActionChunk:
        device = next(self.net.parameters()).device
        cond = torch.from_numpy(self.condition(q, qd, q_target))[None, :].to(device)
        # A caller-supplied generator may live on CPU even when the net runs on
        # a GPU: draw the initial noise on the generator's device, then move it.
        gen_device = generator.device if generator is not None else device
        steps = max(1, int(self.config.inference_steps))
        # Noise level tau: 1.0 = pure noise, 0.0 = clean data.
        tau = torch.linspace(1.0, 0.0, steps + 1, device=device)
        if deterministic:
            # Deterministic evaluation is reproducible and does not depend on
            # a caller's generator: start from the source mean (zero noise).
            # The policy is still stochastic at train time and at rollout.
            x = torch.zeros(1, self.action_dim, device=device)
        else:
            x = torch.randn(1, self.action_dim, generator=generator, device=gen_device).to(device)
        for index in range(steps):
            tau_now = tau[index]
            tau_next = tau[index + 1]
            alpha_bar = _alpha_bar_tau(tau_now)
            if index == steps - 1:
                # Last step goes straight to the clean prediction (DDIM, eta=0).
                x0 = self._predict_x0(x, alpha_bar, tau_now, cond)
                x = x0
                break
            eps = self._predict_eps(x, alpha_bar, tau_now, cond)
            x0 = self._predict_x0(x, alpha_bar, tau_now, cond, eps=eps)
            next_alpha_bar = _alpha_bar_tau(tau_next)
            # DDIM (eta=0): x_{next} = sqrt(a_next) * x0 + sqrt(1-a_next) * eps
            x = torch.sqrt(next_alpha_bar) * x0 + torch.sqrt(1.0 - next_alpha_bar) * eps
            if not deterministic:
                noise = torch.randn(x.shape, generator=generator, device=gen_device).to(device)
                x = x + 0.01 * noise
        chunk = x.cpu().numpy().reshape(self.config.chunk_horizon, self.config.joint_dim)
        positions = chunk * self._output_scale()
        if self.config.residual:
            positions = _interp_baseline(q, q_target, self.config.chunk_horizon) + positions
        return ActionChunk(positions=positions, dt=self.config.chunk_dt, skill=skill)

    def _predict_eps(
        self, x: torch.Tensor, alpha_bar: torch.Tensor, tau: torch.Tensor, cond: torch.Tensor
    ) -> torch.Tensor:
        """Noise prediction from the network output (epsilon or velocity)."""
        net_out = self.net(x, tau.reshape(1), cond)
        if self.config.prediction_type == "v":
            return torch.sqrt(alpha_bar) * net_out + torch.sqrt(1.0 - alpha_bar) * x
        return net_out

    def _predict_x0(
        self,
        x: torch.Tensor,
        alpha_bar: torch.Tensor,
        tau: torch.Tensor,
        cond: torch.Tensor,
        eps: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        if eps is None:
            eps = self._predict_eps(x, alpha_bar, tau, cond)
        x0 = (x - torch.sqrt(1.0 - alpha_bar) * eps) / torch.sqrt(alpha_bar).clamp(min=1e-3)
        clip = float(self.config.x0_clip)
        return x0.clamp(-clip, clip) if clip > 0 else x0

    def save(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "family": self.family,
                "config": self.config.as_dict(),
                "state_dict": self.net.state_dict(),
                "betas": self.betas,
                "chunk_scale": self._output_scale(),
            },
            path,
        )

    @classmethod
    def load(cls, path: str | Path) -> "DiffusionPolicy":
        payload = torch.load(Path(path), map_location="cpu", weights_only=True)
        config = DiffusionConfig(**payload["config"])
        net = _DiffusionNet(config)
        net.load_state_dict(payload["state_dict"])
        policy = cls(config=config, net=net, betas=payload.get("betas"))
        policy._chunk_scale = float(payload.get("chunk_scale", 1.0))
        policy.net.eval()
        return policy


# ---------------------------------------------------------------------------
# Flow Matching (rectified flow, Euler integration)
# ---------------------------------------------------------------------------


@dataclass
class FlowMatchingConfig:
    joint_dim: int = 7
    chunk_horizon: int = 10
    chunk_dt: float = 0.05
    hidden_dim: int = 160
    depth: int = 3
    flow_steps: int = 8
    # Interpolation path: x_t = (1-t) * x0 + t * x1 (rectified flow).
    path: str = "rectified"
    residual: bool = False
    action_bounds: Optional[tuple[float, float]] = None

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


class _FlowMatchingNet(nn.Module):
    def __init__(self, config: FlowMatchingConfig) -> None:
        super().__init__()
        self.config = config
        action_dim = config.chunk_horizon * config.joint_dim
        cond_dim = 3 * config.joint_dim
        self.time_dim = 32
        self.net = _mlp(
            action_dim + cond_dim + self.time_dim,
            action_dim,
            config.hidden_dim,
            config.depth,
        )

    def velocity(
        self, x_t: torch.Tensor, t: torch.Tensor, condition: torch.Tensor
    ) -> torch.Tensor:
        return self.net(torch.cat([x_t, condition, _sinusoidal_embedding(t, self.time_dim)], dim=-1))


class FlowMatchingPolicy:
    """Rectified-flow (flow matching) action-chunk policy."""

    family = "flow_matching"

    def __init__(
        self,
        config: Optional[FlowMatchingConfig] = None,
        net: Optional[nn.Module] = None,
    ) -> None:
        self.config = config or FlowMatchingConfig()
        self.net = net if net is not None else _FlowMatchingNet(self.config)
        self.net.eval()

    @property
    def action_dim(self) -> int:
        return self.config.chunk_horizon * self.config.joint_dim

    def _output_scale(self) -> float:
        return _chunk_scale_of(self)

    def condition(self, q: np.ndarray, qd: np.ndarray, q_target: np.ndarray) -> np.ndarray:
        return _condition_vector(q, qd, q_target, self.config.joint_dim)

    @torch.no_grad()
    def sample(
        self,
        q: np.ndarray,
        qd: np.ndarray,
        q_target: np.ndarray,
        generator: Optional[torch.Generator] = None,
        skill: str = "reach",
        deterministic: bool = True,
    ) -> ActionChunk:
        device = next(self.net.parameters()).device
        cond = torch.from_numpy(self.condition(q, qd, q_target))[None, :].to(device)
        gen_device = generator.device if generator is not None else device
        x = torch.randn(1, self.action_dim, generator=generator, device=gen_device).to(device)
        if deterministic:
            x.zero_()  # deterministic evaluation starts from the source mean
        steps = max(1, int(self.config.flow_steps))
        dt = 1.0 / steps
        for step in range(steps):
            t = torch.full((1,), step * dt, device=device)
            x = x + dt * self.net.velocity(x, t, cond)
        chunk = x.cpu().numpy().reshape(self.config.chunk_horizon, self.config.joint_dim)
        positions = chunk * self._output_scale()
        if self.config.residual:
            positions = _interp_baseline(q, q_target, self.config.chunk_horizon) + positions
        return ActionChunk(positions=positions, dt=self.config.chunk_dt, skill=skill)

    def save(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "family": self.family,
                "config": self.config.as_dict(),
                "state_dict": self.net.state_dict(),
                "chunk_scale": self._output_scale(),
            },
            path,
        )

    @classmethod
    def load(cls, path: str | Path) -> "FlowMatchingPolicy":
        payload = torch.load(Path(path), map_location="cpu", weights_only=True)
        config = FlowMatchingConfig(**payload["config"])
        net = _FlowMatchingNet(config)
        net.load_state_dict(payload["state_dict"])
        policy = cls(config=config, net=net)
        policy._chunk_scale = float(payload.get("chunk_scale", 1.0))
        policy.net.eval()
        return policy


# ---------------------------------------------------------------------------
# training / evaluation (same dataset, same budget, same seed)
# ---------------------------------------------------------------------------


def _as_tensors(
    dataset: dict[str, np.ndarray], device: torch.device
) -> tuple[torch.Tensor, torch.Tensor]:
    conditions = torch.from_numpy(np.asarray(dataset["conditions"], dtype=np.float32)).to(device)
    chunks = torch.from_numpy(np.asarray(dataset["chunks"], dtype=np.float32)).to(device)
    return conditions, chunks


def _chunk_scale(chunks: torch.Tensor) -> float:
    """Global normalisation so x1 is O(1) across all three families."""
    return float(max(chunks.abs().max().item(), 1e-3))


def train_act(
    config: ActConfig,
    dataset: dict[str, np.ndarray],
    steps: int = 800,
    batch_size: int = 64,
    learning_rate: float = 1e-3,
    seed: int = 0,
    device: Optional[str] = None,
    verbose: bool = False,
) -> ActPolicy:
    torch.manual_seed(seed)
    dev = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    conditions, chunks = _as_tensors(dataset, dev)
    chunk_target, _baseline = _chunk_target(chunks, conditions, config)
    scale = _chunk_scale(chunk_target)
    targets = (chunk_target / scale).reshape(len(chunks), -1)
    cond_tensor = conditions.reshape(len(conditions), 3 * config.joint_dim)
    net = _ActCVAE(config).to(dev)
    optimizer = torch.optim.Adam(net.parameters(), lr=learning_rate)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(steps, 1))
    rng = torch.Generator(device=dev).manual_seed(seed)
    n = len(cond_tensor)
    net.train()
    for step in range(steps):
        index = torch.randint(0, n, (min(batch_size, n),), generator=rng, device=dev)
        condition_batch = cond_tensor[index]
        target = targets[index]
        mu, logvar = net.encode(target)
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std, generator=rng)
        z = mu + std * eps
        recon = net.decode(condition_batch, z)
        recon_loss = F.mse_loss(recon, target)
        kl = -0.5 * torch.mean(1.0 + logvar - mu.pow(2) - logvar.exp())
        loss = recon_loss + config.kl_weight * kl
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        scheduler.step()
        if verbose and (step + 1) % 200 == 0:
            print(f"act step {step + 1}/{steps} loss={loss.item():.5f} recon={recon_loss.item():.5f}")
    net.eval()
    policy = ActPolicy(config=config, net=net)
    policy._chunk_scale = scale  # type: ignore[attr-defined]
    return policy


def train_diffusion(
    config: DiffusionConfig,
    dataset: dict[str, np.ndarray],
    steps: int = 800,
    batch_size: int = 64,
    learning_rate: float = 1e-3,
    seed: int = 0,
    device: Optional[str] = None,
    verbose: bool = False,
) -> DiffusionPolicy:
    torch.manual_seed(seed)
    dev = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    conditions, chunks = _as_tensors(dataset, dev)
    chunk_target, _baseline = _chunk_target(chunks, conditions, config)
    scale = _chunk_scale(chunk_target)
    targets = (chunk_target / scale).reshape(len(chunks), -1)
    cond_tensor = conditions.reshape(len(conditions), 3 * config.joint_dim)
    betas = _cosine_schedule(config.train_diffusion_steps).to(dev)
    net = _DiffusionNet(config).to(dev)
    optimizer = torch.optim.Adam(net.parameters(), lr=learning_rate)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(steps, 1))
    rng = torch.Generator(device=dev).manual_seed(seed)
    n = len(cond_tensor)
    net.train()
    for step in range(steps):
        index = torch.randint(0, n, (min(batch_size, n),), generator=rng, device=dev)
        condition_batch = cond_tensor[index]
        x0 = targets[index]
        # Noise level tau in (0, 1): 0 = clean, 1 = pure noise.
        tau = torch.rand((len(index),), generator=rng, device=dev).clamp(min=1e-3)
        alpha_bar = _alpha_bar_tau(tau)[:, None]
        noise = torch.randn_like(x0, generator=rng)
        x_t = torch.sqrt(alpha_bar) * x0 + torch.sqrt(1.0 - alpha_bar) * noise
        net_out = net(x_t, tau, condition_batch)
        if config.prediction_type == "v":
            target = torch.sqrt(alpha_bar) * noise - torch.sqrt(1.0 - alpha_bar) * x0
        else:
            target = noise
        loss = F.mse_loss(net_out, target)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        scheduler.step()
        if verbose and (step + 1) % 200 == 0:
            print(f"diffusion step {step + 1}/{steps} loss={loss.item():.5f}")
    net.eval()
    policy = DiffusionPolicy(config=config, net=net, betas=betas.cpu())
    policy._chunk_scale = scale  # type: ignore[attr-defined]
    return policy


def train_flow_matching(
    config: FlowMatchingConfig,
    dataset: dict[str, np.ndarray],
    steps: int = 800,
    batch_size: int = 64,
    learning_rate: float = 1e-3,
    seed: int = 0,
    device: Optional[str] = None,
    verbose: bool = False,
) -> FlowMatchingPolicy:
    torch.manual_seed(seed)
    dev = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    conditions, chunks = _as_tensors(dataset, dev)
    chunk_target, _baseline = _chunk_target(chunks, conditions, config)
    scale = _chunk_scale(chunk_target)
    targets = (chunk_target / scale).reshape(len(chunks), -1)
    cond_tensor = conditions.reshape(len(conditions), 3 * config.joint_dim)
    net = _FlowMatchingNet(config).to(dev)
    optimizer = torch.optim.Adam(net.parameters(), lr=learning_rate)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(steps, 1))
    rng = torch.Generator(device=dev).manual_seed(seed)
    n = len(cond_tensor)
    net.train()
    for step in range(steps):
        index = torch.randint(0, n, (min(batch_size, n),), generator=rng, device=dev)
        condition_batch = cond_tensor[index]
        x1 = targets[index]
        x0 = torch.randn_like(x1, generator=rng)
        t = torch.rand((len(index),), generator=rng, device=dev)
        if config.path == "rectified":
            x_t = (1.0 - t[:, None]) * x0 + t[:, None] * x1
            target_velocity = x1 - x0
        else:  # VP / Gaussian path used by some schedulers
            alpha = torch.cos(t * math.pi / 2.0)[:, None]
            sigma = torch.sin(t * math.pi / 2.0)[:, None]
            x_t = alpha * x1 + sigma * x0
            target_velocity = sigma * x1 - alpha * x0
        velocity_pred = net.velocity(x_t, t, condition_batch)
        loss = F.mse_loss(velocity_pred, target_velocity)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        scheduler.step()
        if verbose and (step + 1) % 200 == 0:
            print(f"flow step {step + 1}/{steps} loss={loss.item():.5f}")
    net.eval()
    policy = FlowMatchingPolicy(config=config, net=net)
    policy._chunk_scale = scale  # type: ignore[attr-defined]
    return policy


def _unscale(policy: Any, chunk: ActionChunk) -> ActionChunk:
    """Compatibility shim: ``sample`` already returns physical units."""
    del policy
    return chunk


def evaluate_policy(
    policy: Any,
    dataset: dict[str, np.ndarray],
    num_samples: int = 128,
    seed: int = 0,
    deterministic: bool = True,
    timed: bool = False,
) -> dict[str, float]:
    """Measure reconstruction error against held-out ground-truth chunks."""
    joint_dim = int(policy.config.joint_dim)
    count = min(int(num_samples), len(dataset["conditions"]))
    rng = torch.Generator().manual_seed(seed)
    errors: list[np.ndarray] = []
    inference_ms: list[float] = []
    import time as _time

    for index in range(count):
        cond = dataset["conditions"][index]
        q = cond[:joint_dim] * POSITION_SCALE
        qd = cond[joint_dim : 2 * joint_dim] * VELOCITY_SCALE
        q_target = cond[2 * joint_dim : 3 * joint_dim] * POSITION_SCALE
        started = _time.perf_counter()
        chunk = _unscale(
            policy, policy.sample(q, qd, q_target, generator=rng, deterministic=deterministic)
        )
        inference_ms.append((_time.perf_counter() - started) * 1000.0)
        errors.append(chunk.positions - np.asarray(dataset["chunks"][index], dtype=float))
    stacked = np.abs(np.asarray(errors))
    per_horizon = np.abs(np.asarray(errors)).mean(axis=(0, 2))
    result = {
        "mean_abs_error_rad": float(stacked.mean()),
        "max_abs_error_rad": float(stacked.max()),
        "rmse_rad": float(np.sqrt(np.mean(np.asarray(errors) ** 2))),
        "first_row_error_rad": float(np.mean(np.abs(np.asarray(errors)[:, 0, :]))),
        "last_row_error_rad": float(np.mean(np.abs(np.asarray(errors)[:, -1, :]))),
        "per_horizon_mean_abs_error_rad": [float(v) for v in per_horizon],
        "samples_evaluated": float(count),
    }
    if timed:
        result["inference_ms_mean"] = float(np.mean(inference_ms))
        result["inference_ms_p95"] = float(np.percentile(inference_ms, 95))
    return result


# Tuned defaults used by the comparison benchmark.  Each family was given the
# same dataset, seed and *effective* training budget; the learning rate was
# picked by a small sweep per family (see artifacts/policy_comparison.json).
DEFAULT_TRAIN_BUDGET = {
    "act": {"steps": 6000, "batch_size": 64, "learning_rate": 1e-2},
    "diffusion": {"steps": 6000, "batch_size": 64, "learning_rate": 3e-3},
    "flow_matching": {"steps": 6000, "batch_size": 64, "learning_rate": 3e-3},
}


def default_policy_families() -> dict[str, dict[str, Any]]:
    """Default hyper-parameters for the three compared families."""
    return {
        "act": {
            "config_cls": ActConfig,
            "train": train_act,
            "load": ActPolicy.load,
            "config": ActConfig(),
        },
        "diffusion": {
            "config_cls": DiffusionConfig,
            "train": train_diffusion,
            "load": DiffusionPolicy.load,
            "config": DiffusionConfig(),
        },
        "flow_matching": {
            "config_cls": FlowMatchingConfig,
            "train": train_flow_matching,
            "load": FlowMatchingPolicy.load,
            "config": FlowMatchingConfig(),
        },
    }


__all__ = [
    "ActConfig",
    "ActPolicy",
    "DiffusionConfig",
    "DiffusionPolicy",
    "FlowMatchingConfig",
    "FlowMatchingPolicy",
    "DEFAULT_TRAIN_BUDGET",
    "default_policy_families",
    "evaluate_policy",
    "train_act",
    "train_diffusion",
    "train_flow_matching",
]
