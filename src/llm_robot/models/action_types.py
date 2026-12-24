"""Core action-chunk data structure."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


@dataclass
class ActionChunk:
    """A chunk of absolute joint-position targets over a fixed horizon."""

    positions: np.ndarray
    dt: float
    skill: str = ""
    inference_ms: float = 0.0
    metadata: dict = field(default_factory=dict)

    def __post_init__(self) -> None:
        arr = np.asarray(self.positions, dtype=float)
        if arr.ndim != 2:
            raise ValueError(f"ActionChunk.positions must be (K, D), got shape {arr.shape}")
        if self.dt <= 0:
            raise ValueError("ActionChunk.dt must be positive")
        self.positions = arr

    @property
    def horizon(self) -> int:
        return int(self.positions.shape[0])

    @property
    def dim(self) -> int:
        return int(self.positions.shape[1])

    @property
    def duration_s(self) -> float:
        return self.horizon * self.dt