"""Compare original full-frame encoding with Astra-style paired SSIM compression.

The new strategy is the algorithm inferred by the LMMs-Lab article
"GPT-6.3 Astra 如何压缩视频？" (https://www.lmms-lab.com/posts/openai-visual-token-compression/,
2026-12-17).  It is a *visual-token* compression rule for frame sequences, not
an MP4/H.264 bitstream codec.  It was inferred from token counts of 126 API
calls, so this module is an independent implementation of the article's
hypothesis, not an OpenAI specification.

Algorithm (``astra``)
---------------------
For an RGB video, process frames from left to right.  Two adjacent frames may
form a pair only if they have identical width and height and ``compression > 0``.

1. Pad right/bottom edges with zero pixels to a 32x32 grid; N blocks per frame.
2. For blocks in row-major order, compute RGB SSIM (8-bit values, population
   variance/covariance) and D = 1 - mean(SSIM_R, SSIM_G, SSIM_B).
3. The second frame keeps blocks with D > threshold plus the top-left and
   bottom-right blocks (deduplicated).  Let m be the kept count.
4. If m < N, the pair is encoded as [full first frame, partial second frame];
   the saved visual tokens are T(N) - T(m), where T(m) = floor(1.2 * m).
   Advance two frames.  Otherwise emit only the first frame as full and
   compare the second with the third (greedy left-to-right pairing).
5. A leftover frame, or any frame whose dimensions differ from the next, is
   emitted as a full frame.

The original/baseline strategy (``original``) emits every frame as full
(equivalent to the article's compression=0); it is retained for A/B comparison.

Token numbers are the article's inferred visual-token model, not API billing.
For reconstruction/quality comparison, dropped blocks are copied from the
paired first frame; this is a deliberate visualization of what the token
compression keeps or loses.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Mapping, Optional, Sequence

import numpy as np

BLOCK_SIZE = 32
DEFAULT_COMPRESSION = 0.05
STRATEGY_ORIGINAL = "original"
STRATEGY_ASTRA = "astra"
STRATEGY_COMPARE = "compare"
STRATEGIES = (STRATEGY_ORIGINAL, STRATEGY_ASTRA)
TOKEN_MODEL = "T(m) = floor(6*m/5) = floor(1.2*m) per frame; full frame = T(N)"

# SSIM constants from the article: 8-bit values, C1=(0.01*255)^2, C2=(0.03*255)^2.
_SSIM_C1 = (0.01 * 255.0) ** 2
_SSIM_C2 = (0.03 * 255.0) ** 2

_STRATEGY_ALIASES = {
    "original": STRATEGY_ORIGINAL,
    "full": STRATEGY_ORIGINAL,
    "none": STRATEGY_ORIGINAL,
    "off": STRATEGY_ORIGINAL,
    "baseline": STRATEGY_ORIGINAL,
    "astra": STRATEGY_ASTRA,
    "astra_pair_ssim": STRATEGY_ASTRA,
    "openai": STRATEGY_ASTRA,
    "pair_ssim": STRATEGY_ASTRA,
}


class VideoCompressionError(ValueError):
    """Raised for invalid frames, strategies, thresholds or plans."""


@dataclass(frozen=True)
class BlockGrid:
    """32px block grid over an HxW RGB frame (edge blocks zero-padded)."""

    height: int
    width: int
    block_size: int = BLOCK_SIZE

    def __post_init__(self) -> None:
        if self.height < 1 or self.width < 1:
            raise VideoCompressionError(f"frame dimensions must be positive, got {self.height}x{self.width}")
        if self.block_size < 1:
            raise VideoCompressionError(f"block_size must be positive, got {self.block_size}")

    @property
    def rows(self) -> int:
        return (self.height + self.block_size - 1) // self.block_size

    @property
    def cols(self) -> int:
        return (self.width + self.block_size - 1) // self.block_size

    @property
    def total_blocks(self) -> int:
        return self.rows * self.cols

    @property
    def padded_height(self) -> int:
        return self.rows * self.block_size

    @property
    def padded_width(self) -> int:
        return self.cols * self.block_size


@dataclass(frozen=True)
class FramePlan:
    """One frame's token plan: full frame or a delta against a full reference."""

    frame_index: int
    mode: str  # "full" | "delta"
    grid: BlockGrid
    reference_index: Optional[int]
    kept_blocks: tuple[int, ...]
    tokens: int
    baseline_tokens: int
    saved_tokens: int

    @property
    def kept_count(self) -> int:
        return len(self.kept_blocks)

    @property
    def kept_fraction(self) -> float:
        return self.kept_count / self.grid.total_blocks

    def to_dict(self) -> dict[str, Any]:
        data: dict[str, Any] = {
            "frame_index": self.frame_index,
            "mode": self.mode,
            "reference_index": self.reference_index,
            "grid": {
                "rows": self.grid.rows,
                "cols": self.grid.cols,
                "block_size": self.grid.block_size,
                "total_blocks": self.grid.total_blocks,
            },
            "kept_block_count": self.kept_count,
            "tokens": self.tokens,
            "baseline_tokens": self.baseline_tokens,
            "saved_tokens": self.saved_tokens,
        }
        if self.mode == "delta":
            data["kept_blocks"] = list(self.kept_blocks)
        return data


@dataclass(frozen=True)
class CompressionResult:
    """Deterministic token plan for a frame sequence."""

    strategy: str
    compression: float
    block_size: int
    frame_shapes: tuple[tuple[int, int], ...]
    frames: tuple[FramePlan, ...]
    total_tokens: int
    baseline_tokens: int
    saved_tokens: int
    pair_count: int
    compression_ratio: float

    @property
    def frame_count(self) -> int:
        return len(self.frames)

    def to_dict(self) -> dict[str, Any]:
        return {
            "strategy": self.strategy,
            "compression": self.compression,
            "block_size": self.block_size,
            "frame_count": self.frame_count,
            "frame_shapes": [list(shape) for shape in self.frame_shapes],
            "pair_count": self.pair_count,
            "total_tokens": self.total_tokens,
            "baseline_tokens": self.baseline_tokens,
            "saved_tokens": self.saved_tokens,
            "compression_ratio": self.compression_ratio,
            "token_model": TOKEN_MODEL,
            "frames": [frame.to_dict() for frame in self.frames],
        }


def normalize_strategy(strategy: str) -> str:
    """Resolve strategy aliases; only ``original`` and ``astra`` are encoders."""
    key = str(strategy).strip().lower()
    if key == STRATEGY_COMPARE:
        raise VideoCompressionError("'compare' is a report mode, not an encoder strategy")
    try:
        return _STRATEGY_ALIASES[key]
    except KeyError as exc:
        raise VideoCompressionError(
            f"unknown strategy {strategy!r}; choose {STRATEGY_ORIGINAL!r} or {STRATEGY_ASTRA!r}"
        ) from exc


def tokens_for_blocks(m: int, *, block_size: int = BLOCK_SIZE) -> int:
    """Article's inferred visual-token model: T(m) = floor(1.2*m).

    The 1.2 token-per-block calibration is specific to 32x32 blocks.  Other
    block sizes are allowed for experiments but are not article-calibrated.
    """
    if isinstance(m, bool) or int(m) != m or int(m) < 0:
        raise VideoCompressionError(f"block count must be a nonnegative integer, got {m!r}")
    if block_size != BLOCK_SIZE:
        # Keep the same formula but make callers aware it is uncalibrated.
        pass
    return (6 * int(m)) // 5


def _coerce_frame(frame: Any, *, index: int = 0) -> np.ndarray:
    arr = np.asarray(frame)
    if arr.ndim != 3 or arr.shape[2] != 3:
        raise VideoCompressionError(
            f"frame {index} must be HxWx3 RGB, got shape {arr.shape}"
        )
    if arr.shape[0] < 1 or arr.shape[1] < 1:
        raise VideoCompressionError(f"frame {index} has empty spatial dimensions {arr.shape[:2]}")
    if arr.dtype != np.uint8:
        raise VideoCompressionError(f"frame {index} must be uint8 (8-bit RGB), got {arr.dtype}")
    return np.ascontiguousarray(arr)


def _coerce_frames(frames: Iterable[Any]) -> list[np.ndarray]:
    if isinstance(frames, np.ndarray):
        if frames.ndim == 4:
            raw = list(frames)
        elif frames.ndim == 3:
            raw = [frames]
        else:
            raise VideoCompressionError(f"frame array must be NxHxWx3 or HxWx3, got shape {frames.shape}")
    else:
        raw = list(frames)
    if not raw:
        raise VideoCompressionError("at least one frame is required")
    return [_coerce_frame(frame, index=index) for index, frame in enumerate(raw)]


def _validate_compression(compression: float) -> float:
    try:
        q = float(compression)
    except (TypeError, ValueError) as exc:
        raise VideoCompressionError(f"compression must be a number in [0, 1], got {compression!r}") from exc
    if not math.isfinite(q) or q < 0.0 or q > 1.0:
        raise VideoCompressionError(f"compression must be finite and in [0, 1], got {compression!r}")
    return q


def _to_blocks(frame: np.ndarray, grid: BlockGrid) -> np.ndarray:
    """Return blocks in row-major order: (N, block, block, 3) uint8."""
    b = grid.block_size
    padded = np.zeros((grid.padded_height, grid.padded_width, 3), dtype=np.uint8)
    padded[: grid.height, : grid.width, :] = frame
    return (
        padded.reshape(grid.rows, b, grid.cols, b, 3)
        .transpose(0, 2, 1, 3, 4)
        .reshape(grid.total_blocks, b, b, 3)
    )


def _from_blocks(blocks: np.ndarray, grid: BlockGrid) -> np.ndarray:
    b = grid.block_size
    padded = (
        blocks.reshape(grid.rows, grid.cols, b, b, 3)
        .transpose(0, 2, 1, 3, 4)
        .reshape(grid.padded_height, grid.padded_width, 3)
    )
    return np.ascontiguousarray(padded[: grid.height, : grid.width, :])


def block_dissimilarity(frame_a: Any, frame_b: Any) -> np.ndarray:
    """D = 1 - mean RGB SSIM for every 32x32 block (article's block test).

    SSIM uses 8-bit values, population variance/covariance, and the constants
    (0.01*255)^2 and (0.03*255)^2.  The two frames must have the same shape.
    """
    a = _coerce_frame(frame_a, index=0)
    b = _coerce_frame(frame_b, index=1)
    if a.shape != b.shape:
        raise VideoCompressionError(
            f"block_dissimilarity requires equal frame sizes, got {a.shape} vs {b.shape}"
        )
    grid = BlockGrid(a.shape[0], a.shape[1])
    x = _to_blocks(a, grid).astype(np.float64)
    y = _to_blocks(b, grid).astype(np.float64)
    mu_x = x.mean(axis=(1, 2), keepdims=True)
    mu_y = y.mean(axis=(1, 2), keepdims=True)
    sigma_x = ((x - mu_x) ** 2).mean(axis=(1, 2), keepdims=True)
    sigma_y = ((y - mu_y) ** 2).mean(axis=(1, 2), keepdims=True)
    sigma_xy = ((x - mu_x) * (y - mu_y)).mean(axis=(1, 2), keepdims=True)
    numerator = (2.0 * mu_x * mu_y + _SSIM_C1) * (2.0 * sigma_xy + _SSIM_C2)
    denominator = (mu_x**2 + mu_y**2 + _SSIM_C1) * (sigma_x + sigma_y + _SSIM_C2)
    ssim = numerator / denominator
    return 1.0 - ssim.mean(axis=(1, 2, 3))


def _keep_blocks(dissimilarity: np.ndarray, threshold: float) -> tuple[int, ...]:
    n = int(dissimilarity.size)
    keep = {0, n - 1}
    keep.update(int(index) for index in np.nonzero(dissimilarity > threshold)[0])
    return tuple(sorted(keep))


def _full_plan(index: int, grid: BlockGrid) -> FramePlan:
    n = grid.total_blocks
    tokens = tokens_for_blocks(n)
    return FramePlan(
        frame_index=index,
        mode="full",
        grid=grid,
        reference_index=None,
        kept_blocks=tuple(range(n)),
        tokens=tokens,
        baseline_tokens=tokens,
        saved_tokens=0,
    )


def encode_frames(
    frames: Iterable[Any],
    *,
    strategy: str = STRATEGY_ASTRA,
    compression: float = DEFAULT_COMPRESSION,
) -> CompressionResult:
    """Encode a frame sequence into full/delta visual-token plans.

    ``original`` keeps every frame full (compression=0 baseline) and is
    retained for A/B comparison.  ``astra`` implements the paired, 32px-block
    RGB-SSIM strategy from the LMMs-Lab article.
    """
    resolved = normalize_strategy(strategy)
    q = _validate_compression(compression)
    arrays = _coerce_frames(frames)
    grids = [BlockGrid(frame.shape[0], frame.shape[1]) for frame in arrays]
    plans: list[FramePlan] = []
    pair_count = 0

    if resolved == STRATEGY_ORIGINAL:
        plans = [_full_plan(index, grids[index]) for index in range(len(arrays))]
        effective_q = 0.0
    else:
        effective_q = q
        index = 0
        while index < len(arrays):
            can_try_pair = (
                effective_q > 0.0
                and index + 1 < len(arrays)
                and arrays[index].shape == arrays[index + 1].shape
            )
            if can_try_pair:
                grid = grids[index]
                dissimilarity = block_dissimilarity(arrays[index], arrays[index + 1])
                kept = _keep_blocks(dissimilarity, effective_q)
                if len(kept) < grid.total_blocks:
                    first_plan = _full_plan(index, grid)
                    second_tokens = tokens_for_blocks(len(kept))
                    plans.append(first_plan)
                    plans.append(
                        FramePlan(
                            frame_index=index + 1,
                            mode="delta",
                            grid=grid,
                            reference_index=index,
                            kept_blocks=kept,
                            tokens=second_tokens,
                            baseline_tokens=first_plan.baseline_tokens,
                            saved_tokens=first_plan.baseline_tokens - second_tokens,
                        )
                    )
                    pair_count += 1
                    index += 2
                    continue
            plans.append(_full_plan(index, grids[index]))
            index += 1

    total_tokens = sum(plan.tokens for plan in plans)
    baseline_tokens = sum(plan.baseline_tokens for plan in plans)
    saved_tokens = baseline_tokens - total_tokens
    if saved_tokens != sum(plan.saved_tokens for plan in plans):
        raise VideoCompressionError("internal token accounting inconsistency")
    ratio = (baseline_tokens / total_tokens) if total_tokens else 1.0
    return CompressionResult(
        strategy=resolved,
        compression=effective_q,
        block_size=BLOCK_SIZE,
        frame_shapes=tuple((grid.height, grid.width) for grid in grids),
        frames=tuple(plans),
        total_tokens=total_tokens,
        baseline_tokens=baseline_tokens,
        saved_tokens=saved_tokens,
        pair_count=pair_count,
        compression_ratio=ratio,
    )


def reconstruct_frames(frames: Iterable[Any], result: CompressionResult) -> list[np.ndarray]:
    """Decode a plan for quality inspection.

    Full frames are exact copies.  For a delta frame, kept blocks come from the
    current frame and all other blocks from the paired full reference frame
    (the article's compression only transmits the kept second-frame blocks).
    """
    if not isinstance(result, CompressionResult):
        raise VideoCompressionError(f"expected CompressionResult, got {type(result).__name__}")
    arrays = _coerce_frames(frames)
    if len(arrays) != result.frame_count:
        raise VideoCompressionError(
            f"plan has {result.frame_count} frames, got {len(arrays)} input frames"
        )
    reconstructed: list[np.ndarray] = []
    for index, plan in enumerate(result.frames):
        frame = arrays[index]
        if tuple(frame.shape[:2]) != result.frame_shapes[index]:
            raise VideoCompressionError(f"frame {index} shape does not match plan")
        if plan.frame_index != index:
            raise VideoCompressionError(f"plan frame index {plan.frame_index} is out of order")
        if plan.mode == "full":
            reconstructed.append(frame.copy())
            continue
        if plan.mode != "delta":
            raise VideoCompressionError(f"unknown frame mode {plan.mode!r}")
        reference = plan.reference_index
        if reference is None or reference < 0 or reference >= len(reconstructed):
            raise VideoCompressionError(f"frame {index} has invalid reference {reference!r}")
        if result.frames[reference].mode != "full":
            raise VideoCompressionError(f"frame {index} must reference a full frame")
        grid = plan.grid
        if (grid.height, grid.width) != frame.shape[:2]:
            raise VideoCompressionError(f"frame {index} grid does not match frame shape")
        ref_blocks = _to_blocks(reconstructed[reference], grid).copy()
        current_blocks = _to_blocks(frame, grid)
        if len(plan.kept_blocks) > grid.total_blocks:
            raise VideoCompressionError(f"frame {index} keeps more blocks than exist")
        ref_blocks[list(plan.kept_blocks)] = current_blocks[list(plan.kept_blocks)]
        reconstructed.append(_from_blocks(ref_blocks, grid))
    return reconstructed


def quality_metrics(frames: Iterable[Any], reconstructed_frames: Iterable[Any]) -> dict[str, Any]:
    """Pixel reconstruction metrics for the lossy delta visualization."""
    originals = _coerce_frames(frames)
    decoded = _coerce_frames(reconstructed_frames)
    if len(originals) != len(decoded):
        raise VideoCompressionError(
            f"quality_metrics needs equal frame counts, got {len(originals)} vs {len(decoded)}"
        )
    per_frame: list[Optional[float]] = []
    squared_error = 0.0
    absolute_error = 0.0
    max_error = 0.0
    pixel_count = 0
    exact_frames = 0
    for index, (original, candidate) in enumerate(zip(originals, decoded)):
        if original.shape != candidate.shape:
            raise VideoCompressionError(f"frame {index} shape differs: {original.shape} vs {candidate.shape}")
        diff = original.astype(np.float64) - candidate.astype(np.float64)
        mse = float(np.mean(diff * diff))
        if mse == 0.0:
            per_frame.append(None)
            exact_frames += 1
        else:
            per_frame.append(float(10.0 * math.log10((255.0**2) / mse)))
        squared_error += float(np.sum(diff * diff))
        absolute_error += float(np.sum(np.abs(diff)))
        max_error = max(max_error, float(np.max(np.abs(diff))))
        pixel_count += int(diff.size)
    global_mse = squared_error / pixel_count if pixel_count else 0.0
    global_psnr = None if global_mse == 0.0 else float(10.0 * math.log10((255.0**2) / global_mse))
    return {
        "frames": len(originals),
        "exact_frames": exact_frames,
        "mse": global_mse,
        "mean_abs_error": absolute_error / pixel_count if pixel_count else 0.0,
        "max_abs_error": max_error,
        "psnr_db": global_psnr,
        "per_frame_psnr_db": per_frame,
    }


def evaluate_strategy(
    frames: Iterable[Any],
    *,
    strategy: str = STRATEGY_ASTRA,
    compression: float = DEFAULT_COMPRESSION,
) -> dict[str, Any]:
    """Encode, reconstruct and score one strategy (for reports/tests)."""
    arrays = _coerce_frames(frames)
    result = encode_frames(arrays, strategy=strategy, compression=compression)
    reconstructed = reconstruct_frames(arrays, result)
    quality = quality_metrics(arrays, reconstructed)
    return {
        "strategy": result.strategy,
        "compression": result.compression,
        "block_size": result.block_size,
        "frame_count": result.frame_count,
        "pair_count": result.pair_count,
        "total_tokens": result.total_tokens,
        "baseline_tokens": result.baseline_tokens,
        "saved_tokens": result.saved_tokens,
        "compression_ratio": result.compression_ratio,
        "quality": quality,
        "plan": result.to_dict(),
    }


def compare_frames(
    frames: Iterable[Any],
    *,
    compression: float = DEFAULT_COMPRESSION,
) -> dict[str, Any]:
    """Run original and Astra strategies on identical frames and compare."""
    arrays = _coerce_frames(frames)
    q = _validate_compression(compression)
    original = evaluate_strategy(arrays, strategy=STRATEGY_ORIGINAL, compression=0.0)
    astra = evaluate_strategy(arrays, strategy=STRATEGY_ASTRA, compression=q)
    if original["baseline_tokens"] != astra["baseline_tokens"]:
        raise VideoCompressionError("strategies disagree on baseline tokens")
    savings_pct = (
        100.0 * astra["saved_tokens"] / original["baseline_tokens"]
        if original["baseline_tokens"]
        else 0.0
    )
    return {
        "frame_count": len(arrays),
        "frame_shapes": [list(frame.shape[:2]) for frame in arrays],
        "block_size": BLOCK_SIZE,
        "compression": q,
        "token_model": TOKEN_MODEL,
        "strategies": {STRATEGY_ORIGINAL: original, STRATEGY_ASTRA: astra},
        "savings": {
            "tokens": astra["saved_tokens"],
            "percent_of_baseline": savings_pct,
            "ratio": astra["compression_ratio"],
        },
    }


def _format_psnr(value: Optional[float]) -> str:
    return "lossless" if value is None else f"{value:.2f} dB"


def format_comparison(report: Mapping[str, Any]) -> str:
    """Compact A/B table for CLI/benchmark output."""
    shapes = report.get("frame_shapes") or []
    shape_text = (
        f"{len(shapes)} frames; {shapes[0][1]}x{shapes[0][0]} px"
        if shapes and all(shape == shapes[0] for shape in shapes)
        else f"{len(shapes)} frames; mixed sizes"
    )
    lines = [
        f"Visual-token compression A/B  |  {shape_text}  |  block={report['block_size']}px  "
        f"|  threshold={report['compression']:.4g}",
        f"Token model: {report['token_model']}",
        "",
        f"{'Strategy':<12} {'Tokens':>8} {'Baseline':>9} {'Saved':>7} {'Ratio':>7} {'Pairs':>6} "
        f"{'PSNR':>12} {'MAE':>8}",
        "-" * 86,
    ]
    for name in (STRATEGY_ORIGINAL, STRATEGY_ASTRA):
        item = report["strategies"][name]
        quality = item["quality"]
        lines.append(
            f"{name:<12} {item['total_tokens']:>8} {item['baseline_tokens']:>9} "
            f"{item['saved_tokens']:>7} {item['compression_ratio']:>7.3f} {item['pair_count']:>6} "
            f"{_format_psnr(quality['psnr_db']):>12} {quality['mean_abs_error']:>8.3f}"
        )
    lines.append(
        f"Saving (astra vs original): {report['savings']['tokens']} tokens = "
        f"{report['savings']['percent_of_baseline']:.1f}% of baseline; "
        f"ratio {report['savings']['ratio']:.3f}x"
    )
    return "\n".join(lines)


def format_evaluation(evaluation: Mapping[str, Any]) -> str:
    """One-line summary for a single strategy."""
    quality = evaluation["quality"]
    return (
        f"{evaluation['strategy']}: {evaluation['total_tokens']} tokens vs "
        f"{evaluation['baseline_tokens']} baseline (saved {evaluation['saved_tokens']}, "
        f"{evaluation['compression_ratio']:.3f}x); pairs={evaluation['pair_count']}; "
        f"PSNR={_format_psnr(quality['psnr_db'])}; MAE={quality['mean_abs_error']:.3f}"
    )


def synthetic_clip(name: str, *, frames: int = 8, size: Optional[int] = None) -> list[np.ndarray]:
    """Deterministic clips reproducing the article's qualitative experiments."""
    key = str(name).strip().lower()
    if key not in {"static-gray", "moving-square", "aligned-block", "offset-block"}:
        raise VideoCompressionError(
            f"unknown synthetic clip {name!r}; choose static-gray, moving-square, aligned-block, offset-block"
        )
    frames = int(frames)
    if size is None:
        size = 256 if key in {"aligned-block", "offset-block"} else 512
    size = int(size)
    if frames < 1 or size < 1:
        raise VideoCompressionError("frames and size must be positive")
    if key == "static-gray":
        if size < BLOCK_SIZE:
            raise VideoCompressionError("size must be at least one 32px block")
        base = np.full((size, size, 3), 96, dtype=np.uint8)
        return [base.copy() for _ in range(frames)]
    if key == "moving-square":
        if size < 5 * BLOCK_SIZE:
            raise VideoCompressionError("moving-square needs size >= 160 for 8 block-aligned positions")
        base = np.full((size, size, 3), 96, dtype=np.uint8)
        red = np.array([255, 0, 0], dtype=np.uint8)
        y = (size // 2 // BLOCK_SIZE) * BLOCK_SIZE
        clips = []
        for index in range(frames):
            frame = base.copy()
            x = (BLOCK_SIZE * index) % (size - BLOCK_SIZE)
            frame[y : y + BLOCK_SIZE, x : x + BLOCK_SIZE] = red
            clips.append(frame)
        return clips
    # The article's 256x256 gray 96 -> gray 96 + 64x64 gray-132 block test.
    if size != 256:
        raise VideoCompressionError("aligned-block/offset-block reproduce the 256x256 article case; size must be 256")
    base = np.full((256, 256, 3), 96, dtype=np.uint8)
    changed = base.copy()
    offset = 32 if key == "aligned-block" else 33
    changed[offset : offset + 64, offset : offset + 64] = 132
    return [base, changed]


def load_frame_stack(path: str | Path) -> list[np.ndarray]:
    """Load a uint8 RGB frame stack from ``.npy`` (N,H,W,3) or ``.npz``.

    For ``.npz``, the ``frames`` key is preferred; otherwise a single array key
    must be present.
    """
    array_path = Path(path)
    try:
        loaded = np.load(array_path, allow_pickle=False)
    except Exception as exc:
        raise VideoCompressionError(f"cannot load frames from {array_path}: {exc}") from exc
    if isinstance(loaded, np.lib.npyio.NpzFile):
        try:
            if "frames" in loaded.files:
                data = loaded["frames"]
            elif len(loaded.files) == 1:
                data = loaded[loaded.files[0]]
            else:
                raise VideoCompressionError(
                    f"{array_path} has keys {loaded.files}; expected 'frames' or one array"
                )
        finally:
            loaded.close()
    else:
        data = loaded
    data = np.asarray(data)
    if data.ndim != 4:
        raise VideoCompressionError(f"frame stack must be NxHxWx3, got shape {data.shape}")
    return [np.ascontiguousarray(frame) for frame in data]


__all__ = [
    "BLOCK_SIZE",
    "DEFAULT_COMPRESSION",
    "STRATEGY_ORIGINAL",
    "STRATEGY_ASTRA",
    "STRATEGY_COMPARE",
    "STRATEGIES",
    "TOKEN_MODEL",
    "VideoCompressionError",
    "BlockGrid",
    "FramePlan",
    "CompressionResult",
    "normalize_strategy",
    "tokens_for_blocks",
    "block_dissimilarity",
    "encode_frames",
    "reconstruct_frames",
    "quality_metrics",
    "evaluate_strategy",
    "compare_frames",
    "format_comparison",
    "format_evaluation",
    "synthetic_clip",
    "load_frame_stack",
]
