"""Path 1: discretize continuous joint targets into per-dimension action tokens."""

from __future__ import annotations

import numpy as np


class DiscreteActionTokenizer:
    """Uniform per-dimension bin quantization with a 256-bin default vocabulary."""

    def __init__(
        self,
        joint_dim: int = 3,
        bins: int = 256,
        low: float = -2.6,
        high: float = 2.6,
        vocab_offset: int = 1000,
    ) -> None:
        if bins < 2:
            raise ValueError("bins must be >= 2")
        if high <= low:
            raise ValueError("high must be greater than low")
        self.joint_dim = int(joint_dim)
        self.bins = int(bins)
        self.low = float(low)
        self.high = float(high)
        self.vocab_offset = int(vocab_offset)

    def encode_positions(self, positions: np.ndarray) -> np.ndarray:
        arr = np.asarray(positions, dtype=float)
        if arr.shape[-1] != self.joint_dim:
            raise ValueError(f"expected last dim {self.joint_dim}, got {arr.shape}")
        scaled = (arr - self.low) / (self.high - self.low) * (self.bins - 1)
        return np.clip(np.rint(scaled), 0, self.bins - 1).astype(np.int64)

    def decode_positions(self, tokens: np.ndarray, horizon: int | None = None) -> np.ndarray:
        arr = np.asarray(tokens, dtype=np.int64)
        if horizon is not None:
            arr = arr.reshape(horizon, self.joint_dim)
        elif arr.ndim == 1:
            if arr.size % self.joint_dim != 0:
                raise ValueError("token count must be divisible by joint_dim")
            arr = arr.reshape(-1, self.joint_dim)
        return self.low + arr.astype(float) / (self.bins - 1) * (self.high - self.low)

    def encode_text_tokens(self, positions: np.ndarray) -> list[int]:
        """Map positions to vocabulary ids that a text model could emit as tokens."""
        return (self.encode_positions(positions).reshape(-1) + self.vocab_offset).tolist()

    def decode_text_tokens(self, token_ids: list[int] | np.ndarray, horizon: int) -> np.ndarray:
        arr = np.asarray(token_ids, dtype=np.int64).reshape(-1) - self.vocab_offset
        if np.any(arr < 0) or np.any(arr >= self.bins):
            raise ValueError("token ids fall outside the configured action vocabulary")
        return self.decode_positions(arr, horizon=horizon)

    def quantization_report(self, positions: np.ndarray) -> dict:
        arr = np.asarray(positions, dtype=float)
        reconstructed = self.decode_positions(self.encode_positions(arr), horizon=arr.shape[0] if arr.ndim == 2 else None)
        error = reconstructed - arr
        return {
            "bins": self.bins,
            "tokens_per_chunk": int(arr.size),
            "max_abs_error_rad": float(np.max(np.abs(error))),
            "mean_abs_error_rad": float(np.mean(np.abs(error))),
            "bin_width_rad": float((self.high - self.low) / (self.bins - 1)),
        }


def estimate_autoregressive_latency(
    horizon: int,
    joint_dim: int,
    tokens_per_second: float = 40.0,
    chunk_duration_s: float = 0.5,
) -> dict:
    """Compute whether token-by-token generation can keep up with a chunk horizon."""
    tokens = int(horizon) * int(joint_dim)
    latency_s = tokens / float(tokens_per_second)
    return {
        "tokens_per_chunk": tokens,
        "tokens_per_second": float(tokens_per_second),
        "estimated_latency_s": latency_s,
        "chunk_duration_s": float(chunk_duration_s),
        "real_time_capable": latency_s <= float(chunk_duration_s),
        "latency_to_horizon_ratio": latency_s / float(chunk_duration_s),
    }