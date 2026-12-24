"""Astra paired-SSIM visual-token compression vs original full-frame baseline.

Tests reproduce the numerical cases reported in LMMs-Lab's article:
- flat gray 96 -> 132 has D=0.04864 (below 0.05), 96 -> 133 has D=0.05087;
- eight identical 512x512 frames save 1,220 visual tokens (4 pairs x 305);
- a grid-aligned 64x64 block changing 96->132 leaves only corners (m=2),
  while a one-pixel offset keeps 9 blocks (m=9), i.e. 8 fewer tokens saved.
"""

from __future__ import annotations

import json

import numpy as np
import pytest

from llm_robot.cli import main
from llm_robot.vision import video_compression as vc

pytestmark = pytest.mark.unit


def _gray(value: int, size: int = 256) -> np.ndarray:
    return np.full((size, size, 3), value, dtype=np.uint8)


def _blocks_frame(values: list[int]) -> np.ndarray:
    """64x64 RGB frame made of four 32x32 solid blocks in row-major order."""
    frame = np.empty((64, 64, 3), dtype=np.uint8)
    for index, value in enumerate(values):
        row, col = divmod(index, 2)
        frame[row * 32 : (row + 1) * 32, col * 32 : (col + 1) * 32] = value
    return frame


class TestTokenModelAndBlockMetric:
    def test_tokens_for_blocks_exact_integer_formula(self) -> None:
        assert vc.tokens_for_blocks(0) == 0
        assert vc.tokens_for_blocks(2) == 2
        assert vc.tokens_for_blocks(4) == 4
        assert vc.tokens_for_blocks(5) == 6
        assert vc.tokens_for_blocks(9) == 10
        assert vc.tokens_for_blocks(64) == 76
        assert vc.tokens_for_blocks(256) == 307
        for bad in (-1, 1.5, True):
            with pytest.raises(vc.VideoCompressionError):
                vc.tokens_for_blocks(bad)  # type: ignore[arg-type]

    def test_flat_gray_ssim_matches_article_numbers(self) -> None:
        a = _gray(96, 32)
        assert vc.block_dissimilarity(a, _gray(132, 32))[0] == pytest.approx(0.048636777, abs=1e-9)
        assert vc.block_dissimilarity(a, _gray(133, 32))[0] == pytest.approx(0.050870441, abs=1e-9)
        # RGB is compared per channel and averaged; channels differ so D changes.
        colour = np.zeros((32, 32, 3), dtype=np.uint8)
        colour[..., 0] = 255
        assert vc.block_dissimilarity(a, colour)[0] > 0.2

    def test_grid_covers_edge_blocks_and_pads_with_zero(self) -> None:
        grid = vc.BlockGrid(33, 65)
        assert (grid.rows, grid.cols, grid.total_blocks) == (2, 3, 6)
        assert (grid.padded_height, grid.padded_width) == (64, 96)

    def test_threshold_is_strictly_greater_than_and_corners_always_kept(self) -> None:
        # 96 -> 132 flat: all four changed blocks have D just below 0.05.
        below = vc.encode_frames([_gray(96), _gray(132)], strategy="astra", compression=0.05)
        assert [plan.mode for plan in below.frames] == ["full", "delta"]
        delta = below.frames[1]
        assert delta.kept_blocks == (0, 63)  # 8x8 grid: only top-left and bottom-right
        assert below.saved_tokens == 74

        # Same example with a threshold below D retains every block -> no saving.
        above = vc.encode_frames([_gray(96), _gray(132)], strategy="astra", compression=0.0486)
        assert [plan.mode for plan in above.frames] == ["full", "full"]
        assert above.saved_tokens == 0

        # 96 -> 133: D=0.05087 > 0.05, all blocks update -> no pair.
        light = vc.encode_frames([_gray(96), _gray(133)], strategy="astra", compression=0.05)
        assert [plan.mode for plan in light.frames] == ["full", "full"]
        assert light.saved_tokens == 0

        # Identical flat frames: all blocks unchanged, but both diagonal corners stay.
        same = vc.encode_frames([_gray(96), _gray(96)], strategy="astra", compression=0.05)
        assert [plan.mode for plan in same.frames] == ["full", "delta"]
        assert same.frames[1].kept_blocks == (0, 63)

    def test_compression_zero_and_original_strategy_are_full_frames(self) -> None:
        frames = [_gray(96), _gray(96), _gray(96), _gray(96)]
        original = vc.encode_frames(frames, strategy="original")
        astra_zero = vc.encode_frames(frames, strategy="astra", compression=0.0)
        for result in (original, astra_zero):
            assert all(plan.mode == "full" for plan in result.frames)
            assert result.pair_count == 0 and result.saved_tokens == 0
            assert result.total_tokens == result.baseline_tokens
            assert result.compression_ratio == 1.0
        assert astra_zero.compression == 0.0
        assert vc.normalize_strategy("full") == "original"
        assert vc.normalize_strategy("astra_pair_ssim") == "astra"
        with pytest.raises(vc.VideoCompressionError):
            vc.encode_frames(frames, strategy="compare")
        with pytest.raises(vc.VideoCompressionError):
            vc.encode_frames(frames, strategy="definitely-not-a-codec")


class TestGreedyPairingAndPlans:
    def test_static_gray_8x512_matches_article_savings(self) -> None:
        frames = vc.synthetic_clip("static-gray")
        report = vc.compare_frames(frames)
        astra = report["strategies"]["astra"]
        original = report["strategies"]["original"]

        assert report["block_size"] == 32
        assert report["frame_count"] == 8
        assert astra["pair_count"] == 4
        assert [plan["mode"] for plan in astra["plan"]["frames"]] == ["full", "delta"] * 4
        assert [plan["kept_block_count"] for plan in astra["plan"]["frames"]] == [256, 2] * 4
        assert astra["saved_tokens"] == 1220  # article: four pairs x 305
        assert astra["total_tokens"] == 1236
        assert astra["baseline_tokens"] == 2456
        assert astra["compression_ratio"] == pytest.approx(2456 / 1236)
        assert report["savings"]["tokens"] == 1220
        assert report["savings"]["percent_of_baseline"] == pytest.approx(49.674, abs=0.01)

        assert original["total_tokens"] == original["baseline_tokens"] == 2456
        assert original["saved_tokens"] == 0 and original["quality"]["psnr_db"] is None
        # Identical frames: all reconstructed blocks remain exact.
        assert astra["quality"]["psnr_db"] is None
        assert astra["quality"]["exact_frames"] == 8

    def test_aligned_vs_offset_block_limitation(self) -> None:
        aligned = vc.compare_frames(vc.synthetic_clip("aligned-block"))
        offset = vc.compare_frames(vc.synthetic_clip("offset-block"))
        a = aligned["strategies"]["astra"]
        o = offset["strategies"]["astra"]
        assert [plan["mode"] for plan in a["plan"]["frames"]] == ["full", "delta"]
        assert [plan["mode"] for plan in o["plan"]["frames"]] == ["full", "delta"]
        assert a["plan"]["frames"][1]["kept_block_count"] == 2  # only the two corners
        assert o["plan"]["frames"][1]["kept_block_count"] == 9  # outline appears -> 7 + 2 corners
        assert a["saved_tokens"] == 74
        assert o["saved_tokens"] == 66
        assert a["saved_tokens"] - o["saved_tokens"] == 8  # article: 8 token difference
        assert aligned["strategies"]["original"]["total_tokens"] == 152

        # The aligned block (96 -> 132) is completely missed; offset block is partially rebuilt.
        a_recon = vc.reconstruct_frames(vc.synthetic_clip("aligned-block"), vc.encode_frames(vc.synthetic_clip("aligned-block")))
        o_recon = vc.reconstruct_frames(vc.synthetic_clip("offset-block"), vc.encode_frames(vc.synthetic_clip("offset-block")))
        # (40, 40) lies in the off-grid edge block that carries the visible outline.
        assert tuple(a_recon[1][40, 40]) == (96, 96, 96)
        assert tuple(o_recon[1][40, 40]) == (132, 132, 132)
        assert a["quality"]["mean_abs_error"] > o["quality"]["mean_abs_error"]
        assert a["quality"]["per_frame_psnr_db"][1] == pytest.approx(29.045953, abs=1e-5)
        assert o["quality"]["per_frame_psnr_db"][1] == pytest.approx(35.062314, abs=1e-5)

    def test_greedy_pairs_first_saving_pair_even_if_later_pair_is_better(self) -> None:
        # F0->F1 differs in block 2 only (m=3): saves 1 token. F1==F2 would save 2,
        # but greedy pairing takes F0-F1 and leaves F2 full (article ABBA-style test).
        f0 = _blocks_frame([96, 200, 96, 96])
        f1 = _blocks_frame([96, 200, 200, 96])
        f2 = f1.copy()
        result = vc.encode_frames([f0, f1, f2], strategy="astra")
        assert [(p.mode, p.kept_count) for p in result.frames] == [("full", 4), ("delta", 3), ("full", 4)]
        assert result.pair_count == 1
        assert result.saved_tokens == 1
        assert (result.total_tokens, result.baseline_tokens) == (11, 12)

    def test_no_saving_advances_one_frame_then_pairs_next(self) -> None:
        f0 = _gray(96, 64)
        f1 = _gray(200, 64)  # all 4 blocks differ above threshold -> cannot pair
        f2 = f1.copy()
        result = vc.encode_frames([f0, f1, f2], strategy="astra")
        assert [p.mode for p in result.frames] == ["full", "full", "delta"]
        assert result.frames[2].reference_index == 1
        assert result.frames[2].kept_blocks == (0, 3)
        assert result.pair_count == 1 and result.saved_tokens == 2
        assert (result.total_tokens, result.baseline_tokens) == (10, 12)

    def test_size_mismatch_is_never_paired(self) -> None:
        f0 = np.full((64, 96, 3), 96, dtype=np.uint8)  # 64x96 -> N=6
        f1 = _gray(96, 64)  # 64x64 -> N=4
        f2 = f1.copy()
        result = vc.encode_frames([f0, f1, f2], strategy="astra")
        assert [(p.mode, p.grid.total_blocks) for p in result.frames] == [("full", 6), ("full", 4), ("delta", 4)]
        assert result.frames[2].reference_index == 1
        assert result.baseline_tokens == 7 + 4 + 4
        assert result.saved_tokens == 2
        assert result.frame_shapes == ((64, 96), (64, 64), (64, 64))

    def test_plan_invariants_across_all_synthetic_clips(self) -> None:
        for clip in ("static-gray", "moving-square", "aligned-block", "offset-block"):
            frames = vc.synthetic_clip(clip)
            result = vc.encode_frames(frames, strategy="astra")
            assert result.frame_count == len(frames) == len(result.frames)
            assert [p.frame_index for p in result.frames] == list(range(len(frames)))
            for index, plan in enumerate(result.frames):
                assert plan.baseline_tokens == vc.tokens_for_blocks(plan.grid.total_blocks)
                assert plan.tokens == vc.tokens_for_blocks(plan.kept_count)
                assert plan.saved_tokens == plan.baseline_tokens - plan.tokens
                if plan.mode == "full":
                    assert plan.reference_index is None
                    assert plan.kept_blocks == tuple(range(plan.grid.total_blocks))
                else:
                    assert plan.reference_index == index - 1
                    assert result.frames[index - 1].mode == "full"
                    assert 0 in plan.kept_blocks and plan.grid.total_blocks - 1 in plan.kept_blocks
                    assert plan.kept_count < plan.grid.total_blocks
            assert result.total_tokens == sum(p.tokens for p in result.frames)
            assert result.saved_tokens == sum(p.saved_tokens for p in result.frames)
            assert result.total_tokens + result.saved_tokens == result.baseline_tokens
            assert result.pair_count == sum(1 for p in result.frames if p.mode == "delta")

    def test_reconstruction_copies_kept_blocks_and_drops_others(self) -> None:
        # Threshold 0.9: block 1's 96->200 change is below the cut, so it is dropped.
        f0 = _blocks_frame([96, 96, 96, 96])
        f1 = _blocks_frame([96, 200, 96, 96])
        result = vc.encode_frames([f0, f1], strategy="astra", compression=0.9)
        delta = result.frames[1]
        assert delta.mode == "delta" and delta.kept_blocks == (0, 3)
        reconstructed = vc.reconstruct_frames([f0, f1], result)
        assert np.array_equal(reconstructed[0], f0)
        # Kept corners from frame 1 equal the reference (unchanged); dropped block reverts to 96.
        assert np.array_equal(reconstructed[1], f0)
        assert reconstructed[1][0, 32, 0] == 96

        # With default threshold block 1 is kept, so the change survives.
        default = vc.encode_frames([f0, f1], strategy="astra")
        assert 1 in default.frames[1].kept_blocks
        wire = vc.reconstruct_frames([f0, f1], default)
        assert tuple(wire[1][16, 48]) == (200, 200, 200)

    def test_reconstruct_and_quality_validation(self) -> None:
        frames = vc.synthetic_clip("aligned-block")
        result = vc.encode_frames(frames, strategy="astra")
        with pytest.raises(vc.VideoCompressionError):
            vc.reconstruct_frames(frames[:1], result)
        with pytest.raises(vc.VideoCompressionError):
            vc.quality_metrics(frames, frames[:1])
        with pytest.raises(vc.VideoCompressionError):
            vc.quality_metrics(frames, [frames[0], np.zeros((10, 10, 3), dtype=np.uint8)])


class TestReportsValidationAndCli:
    def test_compare_report_and_json_roundtrip(self) -> None:
        report = vc.compare_frames(vc.synthetic_clip("aligned-block"))
        data = json.loads(json.dumps(report))  # no NaN/Infinity; lossless is None
        assert set(data["strategies"]) == {"original", "astra"}
        assert data["strategies"]["original"]["saved_tokens"] == 0
        assert data["strategies"]["original"]["quality"]["psnr_db"] is None
        assert data["strategies"]["astra"]["quality"]["psnr_db"] > 0
        assert data["savings"]["tokens"] == 74
        text = vc.format_comparison(report)
        assert "original" in text and "astra" in text and "lossless" in text
        assert "74 tokens" in text
        one = vc.evaluate_strategy(vc.synthetic_clip("aligned-block"), strategy="original")
        assert "original:" in vc.format_evaluation(one)

    def test_input_validation(self) -> None:
        with pytest.raises(vc.VideoCompressionError):
            vc.encode_frames([])
        with pytest.raises(vc.VideoCompressionError):
            vc.encode_frames([np.zeros((64, 64), dtype=np.uint8)])
        with pytest.raises(vc.VideoCompressionError):
            vc.encode_frames([np.zeros((64, 64, 4), dtype=np.uint8)])
        with pytest.raises(vc.VideoCompressionError):
            vc.encode_frames([np.zeros((64, 64, 3), dtype=np.float32)])
        for q in (-0.01, 1.01, float("nan")):
            with pytest.raises(vc.VideoCompressionError):
                vc.encode_frames([_gray(96, 64)], compression=q)
        with pytest.raises(vc.VideoCompressionError):
            vc.synthetic_clip("no-such-clip")
        with pytest.raises(vc.VideoCompressionError):
            vc.synthetic_clip("aligned-block", size=512)

    def test_synthetic_clip_shapes_and_article_geometry(self) -> None:
        assert [f.shape for f in vc.synthetic_clip("static-gray", frames=3, size=96)] == [(96, 96, 3)] * 3
        assert [f.shape for f in vc.synthetic_clip("aligned-block")] == [(256, 256, 3)] * 2
        assert [f.shape for f in vc.synthetic_clip("offset-block")] == [(256, 256, 3)] * 2
        # Offset block touches exactly nine 32px blocks; aligned touches four with D<0.05.
        aligned = vc.synthetic_clip("aligned-block")
        offset = vc.synthetic_clip("offset-block")
        d_aligned = vc.block_dissimilarity(aligned[0], aligned[1])
        d_offset = vc.block_dissimilarity(offset[0], offset[1])
        assert int(np.sum(d_aligned > 0.05)) == 0
        assert int(np.sum(d_offset > 0.05)) == 7
        moving = vc.synthetic_clip("moving-square", frames=8)
        assert all(not np.array_equal(moving[0], frame) for frame in moving[1:])

    def test_load_frame_stack_npz_and_npy(self, tmp_path) -> None:
        frames = np.stack(vc.synthetic_clip("aligned-block"))
        npz = tmp_path / "frames.npz"
        np.savez(npz, frames=frames)
        loaded = vc.load_frame_stack(npz)
        assert len(loaded) == 2 and np.array_equal(loaded[0], frames[0])
        npy = tmp_path / "frames.npy"
        np.save(npy, frames)
        assert len(vc.load_frame_stack(npy)) == 2
        bad = tmp_path / "bad.npz"
        np.savez(bad, other=frames, extra=frames[0])
        with pytest.raises(vc.VideoCompressionError):
            vc.load_frame_stack(bad)
        flat = tmp_path / "flat.npy"
        np.save(flat, frames[0])
        with pytest.raises(vc.VideoCompressionError):
            vc.load_frame_stack(flat)

    def test_cli_video_compress_compare_and_single(self, tmp_path, capsys) -> None:
        out = tmp_path / "report.json"
        assert main(["video-compress", "--clip", "aligned-block", "--out", str(out)]) == 0
        stdout = capsys.readouterr().out
        assert "Visual-token compression A/B" in stdout
        assert "original" in stdout and "astra" in stdout
        assert "74 tokens" in stdout
        report = json.loads(out.read_text(encoding="utf-8"))
        assert report["strategies"]["astra"]["saved_tokens"] == 74
        assert report["frame_count"] == 2
        assert main(["video-compress", "--strategy", "original", "--clip", "static-gray", "--out", str(out)]) == 0
        line = capsys.readouterr().out
        assert "original:" in line and "lossless" in line
        report = json.loads(out.read_text(encoding="utf-8"))
        assert report["strategy"] == "original" and report["saved_tokens"] == 0

        npz = tmp_path / "clip.npz"
        np.savez(npz, frames=np.stack(vc.synthetic_clip("offset-block")))
        assert main(["video-compress", "--frames", str(npz), "--strategy", "astra", "--out", str(out)]) == 0
        stdout = capsys.readouterr().out
        assert "astra:" in stdout and "66" in stdout
        report = json.loads(out.read_text(encoding="utf-8"))
        assert report["strategy"] == "astra" and report["saved_tokens"] == 66
