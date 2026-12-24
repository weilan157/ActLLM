"""A/B benchmark: original full-frame encoding vs Astra paired-SSIM compression.

Runs deterministic clips that reproduce the LMMs-Lab article's cases and,
optionally, captures real DexSuite camera frames for a robot-relevant clip.

Usage:
    python benchmarks/video_compression_bench.py
    python benchmarks/video_compression_bench.py --dexsuite --dexsuite-env reach
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from llm_robot.vision.video_compression import (  # noqa: E402
    BLOCK_SIZE,
    DEFAULT_COMPRESSION,
    TOKEN_MODEL,
    VideoCompressionError,
    compare_frames,
    format_comparison,
    synthetic_clip,
)

SYNTHETIC_CLIPS = ("static-gray", "moving-square", "aligned-block", "offset-block")


def capture_dexsuite_frames(
    *,
    env_name: str = "reach",
    frames: int = 8,
    camera: str = "front",
    camera_size: int = 160,
    seed: int = 0,
) -> tuple[list[np.ndarray], dict[str, Any]]:
    """Capture real front-camera frames while applying small joint excursions."""
    from llm_robot.simulation.dexsuite.adapter import DexSuiteSim

    sim = DexSuiteSim(
        env_name=env_name,
        manipulator="franka",
        gripper="robotiq",
        seed=seed,
        camera_size=camera_size,
    )
    try:
        obs = sim.reset(seed=seed)
        q0 = np.asarray(obs.q, dtype=float).copy()
        q_low = np.asarray(sim.joint_low, dtype=float)
        q_high = np.asarray(sim.joint_high, dtype=float)
        clips: list[np.ndarray] = []
        for index in range(int(frames)):
            images = sim.capture_images()
            if camera not in images:
                raise VideoCompressionError(
                    f"camera {camera!r} not found; available: {sorted(images)}"
                )
            arr = np.asarray(images[camera])
            if arr.ndim != 3 or arr.shape[2] < 3:
                raise VideoCompressionError(f"camera {camera!r} returned shape {arr.shape}")
            clips.append(np.ascontiguousarray(arr[..., :3], dtype=np.uint8))
            if index + 1 < int(frames):
                phase = (index + 1) * 0.55
                delta = 0.025 * np.sin(phase + 0.8 * np.arange(len(q0)))
                q_target = np.clip(q0 + delta, q_low, q_high)
                obs, _info = sim.step(sim.action_for(q_target, 0.0))
        info = {
            "env": env_name,
            "manipulator": "franka",
            "gripper": "robotiq",
            "camera": camera,
            "camera_size": int(camera_size),
            "seed": int(seed),
            "frames": len(clips),
            "description": "real DexSuite front-camera frames with small sinusoidal joint excursions",
        }
        return clips, info
    finally:
        try:
            sim.close()
        except Exception:
            pass


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", default=str(ROOT / "artifacts" / "video_compression" / "benchmark.json"))
    parser.add_argument("--compression", type=float, default=DEFAULT_COMPRESSION)
    parser.add_argument("--dexsuite", action="store_true", help="also capture and benchmark real DexSuite frames")
    parser.add_argument("--dexsuite-env", default="reach")
    parser.add_argument("--dexsuite-frames", type=int, default=8)
    parser.add_argument("--dexsuite-camera", default="front")
    parser.add_argument("--dexsuite-size", type=int, default=160)
    parser.add_argument("--save-frames", default=None, help="optional .npz path for captured DexSuite frames")
    args = parser.parse_args(argv)

    report: dict[str, Any] = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "algorithm": "Astra paired-SSIM visual-token compression (article-inferred) vs original full frames",
        "source_url": "https://www.lmms-lab.com/posts/openai-visual-token-compression/",
        "block_size": BLOCK_SIZE,
        "compression_threshold": args.compression,
        "token_model": TOKEN_MODEL,
        "clips": {},
        "dexsuite": None,
    }
    started = time.perf_counter()
    for clip in SYNTHETIC_CLIPS:
        frames = synthetic_clip(clip)
        clip_started = time.perf_counter()
        result = compare_frames(frames, compression=args.compression)
        elapsed_ms = (time.perf_counter() - clip_started) * 1000.0
        report["clips"][clip] = {"elapsed_ms": elapsed_ms, "report": result}
        print(f"\n=== synthetic clip: {clip} ===")
        print(format_comparison(result))

    if args.dexsuite:
        print("\nCapturing real DexSuite frames (this loads Genesis/DexSuite) ...")
        frames, info = capture_dexsuite_frames(
            env_name=args.dexsuite_env,
            frames=args.dexsuite_frames,
            camera=args.dexsuite_camera,
            camera_size=args.dexsuite_size,
        )
        clip_started = time.perf_counter()
        result = compare_frames(frames, compression=args.compression)
        elapsed_ms = (time.perf_counter() - clip_started) * 1000.0
        save_path = Path(args.save_frames) if args.save_frames else (
            Path(args.out).parent / f"dexsuite_{args.dexsuite_env}_{args.dexsuite_camera}_frames.npz"
        )
        save_path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(save_path, frames=np.stack(frames))
        info["frames_npz"] = str(save_path)
        report["dexsuite"] = {
            "info": info,
            "elapsed_ms": elapsed_ms,
            "report": result,
        }
        print("\n=== real DexSuite capture ===")
        print(format_comparison(result))

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    total_s = time.perf_counter() - started
    print(f"\nwrote {out_path} in {total_s:.1f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
