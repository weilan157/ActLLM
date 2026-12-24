"""Statistics for LeRobot-aligned datasets.

LeRobot stores ``min``, ``max``, ``mean``, ``std`` and ``count`` per feature
(per dimension for vector features); the current upstream implementation also
adds approximate quantiles.  This layer intentionally emits the five base
statistics only: they are the fields present in every v3 dataset, including
datasets converted from v2.1, and are sufficient for normalizing observations
and actions.

* ``std`` is the population standard deviation (``ddof=0``), matching
  ``numpy.std`` / LeRobot's ``compute_stats``.
* ``count`` is a one-element integer array.
* Per-episode statistics are aggregated with the parallel weighted-variance
  formula (same semantics as ``lerobot.datasets.compute_stats.aggregate_stats``).
"""

from __future__ import annotations

from typing import Any, Mapping, Sequence

import numpy as np

from .schema import STAT_KEYS, is_scalar_feature, numpy_dtype


def _count_scalar(count: Any) -> int:
    arr = np.asarray(count).reshape(-1)
    if arr.size != 1:
        raise ValueError(f"stats count must contain one element, got shape {np.asarray(count).shape}")
    return int(arr[0])


def compute_feature_stats(values: np.ndarray) -> dict[str, np.ndarray]:
    """Compute ``min/max/mean/std/count`` for an array of shape ``(L, *feature_shape)``."""
    arr = np.asarray(values)
    if arr.ndim == 0 or arr.shape[0] < 1:
        raise ValueError("cannot compute stats for an empty feature array")
    n = int(arr.shape[0])
    flat = arr.reshape(n, -1).astype(np.float64, copy=False)
    if flat.shape[1] == 0:
        raise ValueError("cannot compute stats for zero-width features")
    return {
        "min": np.min(flat, axis=0),
        "max": np.max(flat, axis=0),
        "mean": np.mean(flat, axis=0, dtype=np.float64),
        "std": np.std(flat, axis=0, dtype=np.float64, ddof=0),
        "count": np.asarray([n], dtype=np.int64),
    }


def compute_episode_stats(
    episode_columns: Mapping[str, Any],
    features: Mapping[str, Mapping[str, Any]],
) -> dict[str, dict[str, np.ndarray]]:
    """Compute per-feature stats for one episode.

    ``episode_columns`` maps *every* numeric feature key to an array of shape
    ``(L,)`` (for scalar features, e.g. timestamp) or ``(L, *feature_shape)``.
    """
    lengths: set[int] = set()
    stats: dict[str, dict[str, np.ndarray]] = {}
    for key, spec in features.items():
        if key not in episode_columns:
            raise ValueError(f"episode data is missing feature {key!r}")
        dtype = numpy_dtype(str(spec["dtype"]))
        shape = tuple(int(dim) for dim in spec["shape"])
        arr = np.asarray(episode_columns[key], dtype=dtype)
        if arr.ndim == 0:
            raise ValueError(f"feature {key!r} episode data must be at least 1-D, got scalar")
        if is_scalar_feature(spec):
            if arr.shape == (arr.shape[0],):
                arr = arr.reshape(arr.shape[0], 1)
            elif arr.shape != (arr.shape[0], 1):
                raise ValueError(
                    f"scalar feature {key!r} data must have shape (L,) or (L,1), got {arr.shape}"
                )
        elif arr.shape[1:] != shape:
            raise ValueError(
                f"feature {key!r} episode data has trailing shape {arr.shape[1:]}, expected {shape}"
            )
        lengths.add(int(arr.shape[0]))
        stats[key] = compute_feature_stats(arr)
    if len(lengths) != 1:
        raise ValueError(f"features have inconsistent frame counts: {sorted(lengths)}")
    return stats


def aggregate_stats(
    stats_list: Sequence[Mapping[str, Mapping[str, Any]]],
) -> dict[str, dict[str, np.ndarray]]:
    """Aggregate per-episode stats across episodes using weighted mean/variance."""
    if not stats_list:
        return {}
    keys = sorted({key for stats in stats_list for key in stats})
    aggregated: dict[str, dict[str, np.ndarray]] = {}
    for key in keys:
        per_ep = [stats[key] for stats in stats_list if key in stats]
        if not per_ep:
            continue
        counts = np.stack([_count_scalar(item["count"]) for item in per_ep]).astype(np.float64)
        total = int(counts.sum())
        if total <= 0:
            continue
        means = np.stack([np.asarray(item["mean"], dtype=np.float64) for item in per_ep])
        variances = np.stack([np.asarray(item["std"], dtype=np.float64) ** 2 for item in per_ep])
        # counts shape (E,) -> (E, 1, ...) so it broadcasts over stat dimensions.
        while counts.ndim < means.ndim:
            counts = counts[..., None]
        total_mean = (means * counts).sum(axis=0) / total
        delta = means - total_mean
        total_variance = ((variances + delta**2) * counts).sum(axis=0) / total
        aggregated[key] = {
            "min": np.min(np.stack([np.asarray(item["min"], dtype=np.float64) for item in per_ep]), axis=0),
            "max": np.max(np.stack([np.asarray(item["max"], dtype=np.float64) for item in per_ep]), axis=0),
            "mean": total_mean,
            "std": np.sqrt(np.maximum(total_variance, 0.0)),
            "count": np.asarray([total], dtype=np.int64),
        }
    return aggregated


def stats_to_jsonable(stats: Mapping[str, Mapping[str, Any]]) -> dict[str, dict[str, Any]]:
    """Convert stats arrays to JSON-serializable nested lists of plain numbers."""
    out: dict[str, dict[str, Any]] = {}
    for key in sorted(stats):
        item = stats[key]
        out[key] = {}
        for stat in STAT_KEYS:
            if stat not in item:
                continue
            arr = np.asarray(item[stat])
            out[key][stat] = arr.tolist()
    return out


__all__ = [
    "compute_feature_stats",
    "compute_episode_stats",
    "aggregate_stats",
    "stats_to_jsonable",
]
