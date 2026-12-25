"""A/B visual-context input: plain full frames vs Astra paired-SSIM frames.

The LMMs-Lab article describes server-side visual-token compression for video
frames: the first frame is full and a later frame is transmitted as only its
changed 32px blocks plus the two corner blocks.  A hosted API such as DeepSeek
does not expose block-level visual tokens, so this module emulates the
*perception* side for an A/B experiment: for each camera the current frame is
reconstructed from the Astra keep set (retained blocks from the current frame,
the rest copied from the previously sent frame), then sent as a normal PNG.

Token accounting follows the article's model T(m) = floor(1.2 * m): the first
frame costs T(N), an Astra delta costs T(m) instead of T(N).  Sent-image PNG
bytes are also recorded because those are what the current API actually bills
for; the two numbers answer different questions.
"""

from __future__ import annotations

import io
from dataclasses import dataclass
from typing import Any, Mapping, Optional, Sequence

import numpy as np

from .video_compression import (
    DEFAULT_COMPRESSION,
    STRATEGY_ASTRA,
    STRATEGY_ORIGINAL,
    CompressionResult,
    encode_frames,
    normalize_strategy,
    quality_metrics,
    reconstruct_frames,
)

VISUAL_MODES = ("original", "astra")


class VisualContextError(ValueError):
    """Invalid visual-context configuration or frame input."""


@dataclass(frozen=True)
class VisualFrameRecord:
    call_index: int
    camera: str
    mode: str  # full | delta
    kept_blocks: tuple[int, ...]
    kept_count: int
    total_blocks: int
    baseline_tokens: int
    sent_tokens: int
    saved_tokens: int
    psnr_db: Optional[float]
    mae: float
    max_abs_error: float
    mse: float
    pixels: int
    png_bytes_original: int
    png_bytes_sent: int
    shape: tuple[int, int]

    def to_dict(self) -> dict[str, Any]:
        return {
            "call_index": self.call_index,
            "camera": self.camera,
            "mode": self.mode,
            "kept_blocks": list(self.kept_blocks),
            "kept_count": self.kept_count,
            "total_blocks": self.total_blocks,
            "kept_fraction": (self.kept_count / self.total_blocks) if self.total_blocks else 0.0,
            "baseline_tokens": self.baseline_tokens,
            "sent_tokens": self.sent_tokens,
            "saved_tokens": self.saved_tokens,
            "psnr_db": self.psnr_db,
            "mean_abs_error": self.mae,
            "max_abs_error": self.max_abs_error,
            "png_bytes_original": self.png_bytes_original,
            "png_bytes_sent": self.png_bytes_sent,
            "shape": list(self.shape),
        }


def _png_bytes(frame: np.ndarray) -> int:
    from PIL import Image

    buffer = io.BytesIO()
    Image.fromarray(np.asarray(frame, dtype=np.uint8)).save(buffer, format="PNG", optimize=True)
    return len(buffer.getvalue())


class VisualContextCompressor:
    """Per-camera temporal Astra compressor for real-robot LLM observations.

    Call ``process(images)`` once per LLM request.  In ``astra`` mode the first
    frame of a camera is full; every later frame is encoded against the last
    frame the model actually saw (the reconstruction), matching published
    context rather than hidden ground truth between calls.
    """

    def __init__(self, mode: str = "original", compression: float = DEFAULT_COMPRESSION) -> None:
        key = str(mode).strip().lower()
        if key not in VISUAL_MODES:
            raise VisualContextError(f"visual mode must be one of {VISUAL_MODES}, got {mode!r}")
        q = float(compression)
        if not (0.0 <= q <= 1.0) or not np.isfinite(q):
            raise VisualContextError(f"compression must be in [0, 1], got {compression!r}")
        self.mode = key
        self.compression = q
        self.last_frames: dict[str, np.ndarray] = {}
        self.records: list[VisualFrameRecord] = []
        self.call_index = 0
        self.call_summaries: list[dict[str, Any]] = []

    def reset(self) -> None:
        self.last_frames.clear()
        self.records.clear()
        self.call_summaries.clear()
        self.call_index = 0

    def process(
        self, images: Mapping[str, Any]
    ) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
        """Return (frames to send to the LLM, per-call compression metadata)."""
        if not images:
            return {}, {"call_index": self.call_index, "mode": self.mode, "records": []}
        self.call_index += 1
        call_records: list[VisualFrameRecord] = []
        sent: dict[str, np.ndarray] = {}
        for name, raw in images.items():
            frame = np.ascontiguousarray(np.asarray(raw, dtype=np.uint8))
            if frame.ndim != 3 or frame.shape[2] != 3:
                raise VisualContextError(f"camera {name!r} frame must be HxWx3 RGB, got {frame.shape}")
            previous = self.last_frames.get(name)
            if (
                self.mode == STRATEGY_ORIGINAL
                or previous is None
                or previous.shape != frame.shape
            ):
                sent_frame = frame.copy()
                plan_result = encode_frames(
                    [frame], strategy=STRATEGY_ORIGINAL, compression=0.0
                )
                plan = plan_result.frames[0]
                record = self._record(
                    call_records,
                    camera=str(name),
                    mode="full",
                    plan=plan,
                    sent_tokens=plan.tokens,
                    baseline_tokens=plan.tokens,
                    frame=frame,
                    sent_frame=sent_frame,
                    kept_blocks=(),
                )
            else:
                pair_result: CompressionResult = encode_frames(
                    [previous, frame], strategy=STRATEGY_ASTRA, compression=self.compression
                )
                current_plan = pair_result.frames[-1]
                if current_plan.mode == "delta":
                    reconstructed = reconstruct_frames([previous, frame], pair_result)
                    sent_frame = np.ascontiguousarray(reconstructed[-1])
                else:
                    sent_frame = frame.copy()
                record = self._record(
                    call_records,
                    camera=str(name),
                    mode=current_plan.mode,
                    plan=current_plan,
                    sent_tokens=current_plan.tokens,
                    baseline_tokens=current_plan.baseline_tokens,
                    frame=frame,
                    sent_frame=sent_frame,
                    kept_blocks=current_plan.kept_blocks,
                )
            sent[str(name)] = sent_frame
            # The model now has this reconstruction in its context; the next
            # delta must be relative to what it actually saw.
            self.last_frames[str(name)] = sent_frame.copy()
            self.records.append(record)
        summary = self._summarize(call_records)
        summary["call_index"] = self.call_index
        self.call_summaries.append(summary)
        return sent, summary

    def _record(
        self,
        out: list[VisualFrameRecord],
        *,
        camera: str,
        mode: str,
        plan: Any,
        sent_tokens: int,
        baseline_tokens: int,
        frame: np.ndarray,
        sent_frame: np.ndarray,
        kept_blocks: Sequence[int],
    ) -> VisualFrameRecord:
        quality = quality_metrics([frame], [sent_frame])
        record = VisualFrameRecord(
            call_index=self.call_index,
            camera=camera,
            mode=mode,
            kept_blocks=tuple(int(v) for v in kept_blocks),
            kept_count=len(kept_blocks),
            total_blocks=int(plan.grid.total_blocks),
            baseline_tokens=int(baseline_tokens),
            sent_tokens=int(sent_tokens),
            saved_tokens=int(baseline_tokens) - int(sent_tokens),
            psnr_db=quality.get("psnr_db"),
            mae=float(quality.get("mean_abs_error", 0.0)),
            max_abs_error=float(quality.get("max_abs_error", 0.0)),
            mse=float(quality.get("mse", 0.0)),
            pixels=int(frame.shape[0] * frame.shape[1]),
            png_bytes_original=_png_bytes(frame),
            png_bytes_sent=_png_bytes(sent_frame),
            shape=(int(frame.shape[0]), int(frame.shape[1])),
        )
        out.append(record)
        return record

    @staticmethod
    def _summarize(records: Sequence[VisualFrameRecord]) -> dict[str, Any]:
        baseline = sum(r.baseline_tokens for r in records)
        sent = sum(r.sent_tokens for r in records)
        pixels = sum(r.pixels for r in records)
        mse = (
            sum(r.mse * r.pixels for r in records) / pixels
            if pixels
            else 0.0
        )
        mae = (
            sum(r.mae * r.pixels for r in records) / pixels
            if pixels
            else 0.0
        )
        psnr = None if mse <= 0.0 else float(10.0 * np.log10((255.0**2) / mse))
        png_original = sum(r.png_bytes_original for r in records)
        png_sent = sum(r.png_bytes_sent for r in records)
        by_camera: dict[str, dict[str, Any]] = {}
        for camera in sorted({r.camera for r in records}):
            subset = [r for r in records if r.camera == camera]
            sub_base = sum(r.baseline_tokens for r in subset)
            sub_sent = sum(r.sent_tokens for r in subset)
            by_camera[camera] = {
                "frames": len(subset),
                "delta_frames": sum(1 for r in subset if r.mode == "delta"),
                "baseline_tokens": sub_base,
                "sent_tokens": sub_sent,
                "saved_tokens": sub_base - sub_sent,
                "savings_pct": (100.0 * (sub_base - sub_sent) / sub_base) if sub_base else 0.0,
            }
        return {
            "mode": "astra" if any(r.mode == "delta" for r in records) else "full",
            "frames": len(records),
            "delta_frames": sum(1 for r in records if r.mode == "delta"),
            "full_frames": sum(1 for r in records if r.mode == "full"),
            "baseline_tokens": baseline,
            "sent_tokens": sent,
            "saved_tokens": baseline - sent,
            "savings_pct": (100.0 * (baseline - sent) / baseline) if baseline else 0.0,
            "compression_ratio": (baseline / sent) if sent else 1.0,
            "psnr_db": psnr,
            "mean_abs_error": mae,
            "max_abs_error": max((r.max_abs_error for r in records), default=0.0),
            "png_bytes_original": png_original,
            "png_bytes_sent": png_sent,
            "png_bytes_saved_pct": (
                100.0 * (png_original - png_sent) / png_original if png_original else 0.0
            ),
            "by_camera": by_camera,
            "records": [r.to_dict() for r in records],
        }

    def summary(self) -> dict[str, Any]:
        aggregate = self._summarize(self.records)
        aggregate["requested_mode"] = self.mode
        aggregate["compression_threshold"] = self.compression
        aggregate["calls"] = self.call_summaries
        aggregate["note"] = (
            "Token counts use the LMMs-Lab article model T(m)=floor(1.2m). "
            "DeepSeek's chat API has no server-side block/token cache, so the compressed "
            "frame is sent as a normal PNG; inspect png_bytes_* and API usage for actual cost."
        )
        return aggregate


__all__ = [
    "VISUAL_MODES",
    "VisualContextCompressor",
    "VisualContextError",
    "VisualFrameRecord",
]
