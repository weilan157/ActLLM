"""A/B visual-context input: full frames vs Astra paired-SSIM reconstruction."""

from __future__ import annotations

import numpy as np
import pytest

from llm_robot.vision import (
    VisualContextCompressor,
    VisualContextError,
    synthetic_clip,
)

pytestmark = pytest.mark.unit


def test_original_mode_sends_identical_frames_and_zero_savings() -> None:
    clip = synthetic_clip("aligned-block")
    vc = VisualContextCompressor(mode="original")
    sent_1, call_1 = vc.process({"front": clip[0]})
    sent_2, call_2 = vc.process({"front": clip[1]})
    assert np.array_equal(sent_1["front"], clip[0])
    assert np.array_equal(sent_2["front"], clip[1])
    assert call_1["delta_frames"] == 0 and call_2["delta_frames"] == 0
    summary = vc.summary()
    assert summary["baseline_tokens"] == summary["sent_tokens"]
    assert summary["saved_tokens"] == 0 and summary["savings_pct"] == 0.0
    assert summary["png_bytes_original"] == summary["png_bytes_sent"]
    assert summary["frames"] == 2 and summary["calls"][0]["call_index"] == 1


def test_astra_first_frame_full_then_delta_against_last_sent() -> None:
    clip = synthetic_clip("aligned-block")
    vc = VisualContextCompressor(mode="astra", compression=0.05)
    sent_1, call_1 = vc.process({"wrist": clip[0]})
    assert np.array_equal(sent_1["wrist"], clip[0])
    assert call_1["delta_frames"] == 0
    assert call_1["saved_tokens"] == 0
    first_ref = vc.last_frames["wrist"]

    sent_2, call_2 = vc.process({"wrist": clip[1]})
    assert np.array_equal(first_ref, clip[0])
    assert call_2["delta_frames"] == 1
    assert call_2["full_frames"] == 0
    assert call_2["saved_tokens"] > 0
    # Call-level: current frame costs T(m) instead of T(N) (the reference was
    # already in context). Session-level: both frames' 2*T(N) baseline applies.
    assert call_2["baseline_tokens"] == 76 and call_2["sent_tokens"] == 2
    assert call_2["savings_pct"] == pytest.approx(97.37, abs=0.2)
    assert call_2["psnr_db"] is not None
    assert call_2["saved_tokens"] == call_2["baseline_tokens"] - call_2["sent_tokens"]
    # The reference for the next call must be the reconstruction the model saw.
    assert np.array_equal(vc.last_frames["wrist"], sent_2["wrist"])
    assert not np.array_equal(sent_2["wrist"], clip[1])

    summary = vc.summary()
    assert summary["delta_frames"] == 1 and summary["full_frames"] == 1
    assert summary["baseline_tokens"] > summary["sent_tokens"]
    assert summary["saved_tokens"] == summary["baseline_tokens"] - summary["sent_tokens"]
    assert summary["savings_pct"] == pytest.approx(48.68, abs=0.2)
    assert summary["by_camera"]["wrist"]["frames"] == 2
    assert summary["note"]
    assert summary["calls"][1]["records"][0]["kept_blocks"]


def test_astra_aligned_block_is_dropped_but_offset_block_is_retained() -> None:
    """Reproduce the article's central finding with deterministic pixels."""
    aligned = synthetic_clip("aligned-block")
    offset = synthetic_clip("offset-block")

    vc_aligned = VisualContextCompressor(mode="astra", compression=0.05)
    vc_aligned.process({"front": aligned[0]})
    sent_aligned, call_aligned = vc_aligned.process({"front": aligned[1]})
    # aligned square (32..96) belongs to blocks whose SSIM change is below 0.05
    # -> only corners are kept and the changed block is reconstructed from frame 0.
    assert call_aligned["records"][0]["kept_count"] == 2
    square_aligned = sent_aligned["front"][40:88, 40:88].astype(float)
    assert square_aligned.mean() == pytest.approx(96.0, abs=0.5)
    assert float(square_aligned.max()) < 110

    vc_offset = VisualContextCompressor(mode="astra", compression=0.05)
    vc_offset.process({"front": offset[0]})
    sent_offset, call_offset = vc_offset.process({"front": offset[1]})
    assert call_offset["records"][0]["kept_count"] == 9
    square_offset = sent_offset["front"][40:88, 40:88].astype(float)
    assert square_offset.mean() > 115.0
    # The 96->132 centre block is just below the 0.05 SSIM threshold (D=0.0486),
    # so the offset square keeps its boundary ring but loses its centre; that is
    # exactly the article's D(96,132)=0.04864 vs D(96,133)=0.05087 boundary.
    assert int(sent_offset["front"][65, 65, 0]) == 96
    assert call_aligned["saved_tokens"] > call_offset["saved_tokens"]


def test_astra_multiple_cameras_and_summary_are_consistent() -> None:
    move = synthetic_clip("moving-square")
    vc = VisualContextCompressor(mode="astra", compression=0.05)
    first, _ = vc.process({"front": move[0], "wrist": move[0]})
    assert set(first) == {"front", "wrist"}
    second, call = vc.process({"front": move[1], "wrist": move[1]})
    assert call["frames"] == 2 and call["delta_frames"] == 2
    assert set(second) == {"front", "wrist"}
    summary = vc.summary()
    assert summary["frames"] == 4
    assert set(summary["by_camera"]) == {"front", "wrist"}
    for camera in ("front", "wrist"):
        assert summary["by_camera"][camera]["saved_tokens"] > 0
    assert summary["saved_tokens"] == sum(
        summary["by_camera"][camera]["saved_tokens"] for camera in ("front", "wrist")
    )


def test_reset_restarts_reference_and_invalid_configuration_is_rejected() -> None:
    clip = synthetic_clip("moving-square")[:2]
    vc = VisualContextCompressor(mode="astra")
    vc.process({"front": clip[0]})
    vc.process({"front": clip[1]})
    assert len(vc.records) == 2
    vc.reset()
    assert vc.records == [] and vc.last_frames == {}
    _, call = vc.process({"front": clip[0]})
    assert call["delta_frames"] == 0 and call["saved_tokens"] == 0
    with pytest.raises(VisualContextError, match="visual mode"):
        VisualContextCompressor(mode="zip")
    with pytest.raises(VisualContextError, match="compression"):
        VisualContextCompressor(mode="astra", compression=2.0)
