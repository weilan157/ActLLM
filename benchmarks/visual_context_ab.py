"""A/B experiment: full visual context vs Astra paired-SSIM reconstruction.

Two experiments, both using the real DeepSeek multimodal API:

1. ``qa`` — controlled second-frame questions on synthetic article clips and
   real DexSuite reach frames.  Sends [reference frame, current frame] for
   original and [reference frame, Astra-reconstructed current frame] for astra.
   This measures whether the paired-block compression loses the signal a VLM
   needs (e.g. the aligned 96->132 block is reconstructed away).
2. ``robot`` — end-to-end ``DemoController`` runs in original vs astra visual
   modes on reach and pick_place (real alignment gate / feedback / reflection).
   Records task outcome, replans, article-model visual tokens, reconstruction
   quality, PNG bytes, and actual DeepSeek ``usage`` (including image tokens).

Run:  python benchmarks/visual_context_ab.py --skip-robot   # QA only
      python benchmarks/visual_context_ab.py               # both
"""

from __future__ import annotations

import argparse
import base64
import io
import json
import re
import sys
import time
from dataclasses import replace
from datetime import datetime
from pathlib import Path
from typing import Any, Mapping, Optional, Sequence

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from llm_robot.config import Settings  # noqa: E402
from llm_robot.agent.orchestrator import DemoController  # noqa: E402
from llm_robot.models.deepseek_client import DeepSeekClient  # noqa: E402
from llm_robot.vision import (  # noqa: E402
    encode_frames,
    load_frame_stack,
    quality_metrics,
    reconstruct_frames,
    synthetic_clip,
)

OUT_DIR = ROOT / "artifacts" / "visual_context_ab"
REACH_FRAMES = ROOT / "artifacts" / "video_compression" / "dexsuite_reach_front_frames.npz"
ROBOT_TASKS = {
    "reach": "Move the TCP to the red target marker.",
    "pick_place": "Pick up the white cube and place it on the red goal marker.",
}


def _data_url(frame: np.ndarray) -> str:
    from PIL import Image

    buf = io.BytesIO()
    Image.fromarray(np.asarray(frame, dtype=np.uint8)).save(buf, format="PNG", optimize=True)
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


def _parse_json(raw: str) -> dict[str, Any]:
    text = (raw or "").strip()
    try:
        value = json.loads(text)
    except json.JSONDecodeError:
        match = re.search(r"\{.*\}", text, flags=re.S)
        if not match:
            return {}
        try:
            value = json.loads(match.group(0))
        except json.JSONDecodeError:
            return {}
    return value if isinstance(value, dict) else {}


def _as_tri_state(value: Any) -> Optional[bool]:
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        return bool(value)
    text = str(value or "").strip().lower()
    if text in {"yes", "true", "present", "1"}:
        return True
    if text in {"no", "false", "absent", "none", "0"}:
        return False
    return None


def _center(value: Any) -> Optional[list[float]]:
    if isinstance(value, Mapping):
        try:
            return [float(value["u"]), float(value["v"])]
        except (KeyError, TypeError, ValueError):
            try:
                return [float(value["x"]), float(value["y"])]
            except (KeyError, TypeError, ValueError):
                return None
    if isinstance(value, (list, tuple)) and len(value) == 2:
        try:
            return [float(value[0]), float(value[1])]
        except (TypeError, ValueError):
            return None
    return None


def _distance(a: Optional[Sequence[float]], b: Optional[Sequence[float]]) -> Optional[float]:
    if a is None or b is None:
        return None
    return float(np.linalg.norm(np.asarray(a, dtype=float) - np.asarray(b, dtype=float)))


def _recording_client_factory(instances: list[DeepSeekClient]):
    class RecordingDeepSeekClient(DeepSeekClient):
        def __init__(self, settings, http_client=None):
            super().__init__(settings, http_client=http_client)
            instances.append(self)

    return lambda settings: RecordingDeepSeekClient(settings)


def _sum_usage(instances: Sequence[DeepSeekClient]) -> dict[str, Any]:
    totals: dict[str, float] = {}
    seen: list[dict[str, Any]] = []
    for client in instances:
        usage = getattr(client, "last_usage", None) or {}
        if not isinstance(usage, dict) or not usage:
            continue
        seen.append(dict(usage))
        for key, value in usage.items():
            if isinstance(value, (int, float)) and not isinstance(value, bool):
                totals[key] = totals.get(key, 0) + value
    return {"totals": totals, "responses": seen, "responses_with_usage": len(seen)}


def ask_vlm(
    settings: Settings,
    *,
    frames: Sequence[tuple[str, np.ndarray]],
    question: str,
) -> dict[str, Any]:
    """One real DeepSeek multimodal call with labelled images; returns parsed JSON + usage."""
    client_settings = replace(
        settings.llm,
        thinking=False,
        max_tokens=max(int(settings.llm.max_tokens), 2048),
    )
    content: list[dict[str, Any]] = [{"type": "text", "text": question}]
    for label, frame in frames:
        content.append({"type": "text", "text": label})
        content.append(
            {"type": "image_url", "image_url": {"url": _data_url(frame), "detail": "high"}}
        )
    messages = [
        {
            "role": "system",
            "content": (
                "You are a precise visual inspection assistant. Read the attached images carefully. "
                "Return ONLY a JSON object; do not guess if the signal is not visible."
            ),
        },
        {"role": "user", "content": content},
    ]
    client = DeepSeekClient(client_settings)
    started = time.perf_counter()
    try:
        raw = client.complete(messages, json_mode=True)
        parsed = _parse_json(raw)
        return {
            "raw": raw,
            "parsed": parsed,
            "usage": dict(getattr(client, "last_usage", {}) or {}),
            "latency_s": round(time.perf_counter() - started, 2),
        }
    finally:
        client.close()


def _article_tokens(frames: Sequence[np.ndarray], *, compression: float) -> dict[str, Any]:
    original = encode_frames(frames, strategy="original")
    astra = encode_frames(frames, strategy="astra", compression=compression)
    return {
        "baseline_tokens": int(original.total_tokens),
        "astra_tokens": int(astra.total_tokens),
        "saved_tokens": int(original.total_tokens - astra.total_tokens),
        "savings_pct": (
            round(100.0 * astra.saved_tokens / original.total_tokens, 2)
            if original.total_tokens
            else 0.0
        ),
    }


def _qa_cases(compression: float) -> list[dict[str, Any]]:
    cases: list[dict[str, Any]] = []
    for key, truth_center in (("aligned-block", [64.0, 64.0]), ("offset-block", [65.0, 65.0])):
        frames = synthetic_clip(key)
        ref, current = frames[0], frames[1]
        astra = encode_frames([ref, current], strategy="astra", compression=compression)
        reconstructed = reconstruct_frames([ref, current], astra)[-1]
        cases.append(
            {
                "name": key,
                "frames": [ref, current],
                "original_candidate": current,
                "astra_candidate": reconstructed,
                "tokens": _article_tokens([ref, current], compression=compression),
                "candidate_psnr_db": quality_metrics([current], [reconstructed])["psnr_db"],
                "question": (
                    "Frame 1 is a reference; Frame 2 is the current image. Both are 256x256. "
                    "Frame 2 may contain a lighter-gray 64x64 square (gray value about 132) on a "
                    "uniform medium-gray background (about 96). Looking ONLY at Frame 2, answer: "
                    "is a lighter-gray square present? If yes, return its approximate centre pixel "
                    "[u,v] in Frame 2 (origin top-left). If no, set center to null. If you cannot "
                    "tell, set present to \"uncertain\". Return JSON: "
                    '{"present": true|false|"uncertain", "center": [u,v] or null, "confidence": 0..1, "reason": "..."}'
                ),
                "truth": {"present": True, "center": truth_center, "center_tol_px": 12.0},
                "signal": "subtle gray square (36 gray levels brighter)",
            }
        )
    frames = synthetic_clip("moving-square")
    ref, current = frames[0], frames[1]
    astra = encode_frames([ref, current], strategy="astra", compression=compression)
    reconstructed = reconstruct_frames([ref, current], astra)[-1]
    cases.append(
        {
            "name": "moving-square",
            "frames": [ref, current],
            "original_candidate": current,
            "astra_candidate": reconstructed,
            "tokens": _article_tokens([ref, current], compression=compression),
            "candidate_psnr_db": quality_metrics([current], [reconstructed])["psnr_db"],
            "question": (
                "Frame 1 is a reference; Frame 2 is the current image (512x512). "
                "A red 32x32 square exists somewhere on the gray background. Looking ONLY at Frame 2, "
                "where is the red square? Return its approximate centre pixel [u,v] in Frame 2. "
                "Return JSON: "
                '{"present": true|false|"uncertain", "center": [u,v] or null, "confidence": 0..1, "reason": "..."}'
            ),
            "truth": {"present": True, "center": [48.0, 272.0], "center_tol_px": 12.0},
            "signal": "red square moves right by one 32px block",
        }
    )
    if REACH_FRAMES.exists():
        reach = load_frame_stack(REACH_FRAMES)
        ref, current = reach[0], reach[3]
        astra = encode_frames([ref, current], strategy="astra", compression=compression)
        reconstructed = reconstruct_frames([ref, current], astra)[-1]
        red = (current[:, :, 0] > 160) & (current[:, :, 1] < 90) & (current[:, :, 2] < 90)
        ys, xs = np.where(red)
        truth_center = [float(xs.mean()), float(ys.mean())] if len(xs) else None
        cases.append(
            {
                "name": "dexsuite-reach-front",
                "frames": [ref, current],
                "original_candidate": current,
                "astra_candidate": reconstructed,
                "tokens": _article_tokens([ref, current], compression=compression),
                "candidate_psnr_db": quality_metrics([current], [reconstructed])["psnr_db"],
                "question": (
                    "Frame 1 is a reference; Frame 2 is a 160x160 real robot-camera image. "
                    "A red target marker is on the tabletop; the robot arm may also move. "
                    "Looking ONLY at Frame 2, is the red target marker visible? If yes, return its "
                    "approximate centre pixel [u,v] in Frame 2. Return JSON: "
                    '{"present": true|false|"uncertain", "center": [u,v] or null, "confidence": 0..1, "reason": "..."}'
                ),
                "truth": {"present": True, "center": truth_center, "center_tol_px": 10.0},
                "signal": "real DexSuite reach front camera; small static red target, arm moves",
            }
        )
    return cases


def run_qa(settings: Settings, *, compression: float, out_dir: Path) -> dict[str, Any]:
    results: list[dict[str, Any]] = []
    for case in _qa_cases(compression):
        print(f"\n=== QA {case['name']} ===", flush=True)
        row = {
            "name": case["name"],
            "question": case["question"],
            "truth": case["truth"],
            "signal": case["signal"],
            "tokens_article_model": case["tokens"],
            "modes": {},
        }
        for mode, candidate in (
            ("original", case["original_candidate"]),
            ("astra", case["astra_candidate"]),
        ):
            answer = ask_vlm(
                settings,
                frames=[("Frame 1 (reference)", case["frames"][0]), ("Frame 2 (current)", candidate)],
                question=case["question"],
            )
            parsed = answer["parsed"]
            present = _as_tri_state(parsed.get("present"))
            center = _center(parsed.get("center"))
            truth = case["truth"]
            err = _distance(center, truth.get("center")) if present else None
            tol = float(truth.get("center_tol_px", 12.0))
            correct = (
                present is bool(truth["present"])
                and (not truth["present"] or (err is not None and err <= tol))
            )
            row["modes"][mode] = {
                "answer": parsed,
                "present": present,
                "center": center,
                "center_error_px": err,
                "correct": bool(correct),
                "raw": answer["raw"],
                "usage": answer["usage"],
                "latency_s": answer["latency_s"],
                "png_bytes_sent": len(_data_url(candidate)),
            }
            print(
                f"  {mode}: present={present} center={center} err={err} correct={correct} "
                f"latency={answer['latency_s']}s",
                flush=True,
            )
        orig = row["modes"]["original"]
        ast = row["modes"]["astra"]
        row["difference"] = {
            "present_changed": orig["present"] != ast["present"],
            "answer_correct_original": orig["correct"],
            "answer_correct_astra": ast["correct"],
            "correctness_changed": orig["correct"] != ast["correct"],
            "center_distance_original_vs_astra_px": _distance(orig["center"], ast["center"]),
            "candidate_psnr_db": case.get("candidate_psnr_db"),
        }
        results.append(row)
    summary = {
        "cases": len(results),
        "original_correct": sum(1 for r in results if r["modes"]["original"]["correct"]),
        "astra_correct": sum(1 for r in results if r["modes"]["astra"]["correct"]),
        "present_changed_cases": [r["name"] for r in results if r["difference"]["present_changed"]],
        "correctness_changed_cases": [
            r["name"] for r in results if r["difference"]["correctness_changed"]
        ],
    }
    return {"summary": summary, "cases": results}


def _robot_one(env: str, instruction: str, mode: str, settings: Settings, seed: int = 0) -> dict[str, Any]:
    clients: list[DeepSeekClient] = []
    started = time.perf_counter()
    controller = DemoController(
        env,
        llm_settings=settings.llm,
        use_deepseek=True,
        camera_size=240,
        seed=seed,
        llm_client_factory=_recording_client_factory(clients),
        visual_mode=mode,
    )
    record: dict[str, Any] = {"env": env, "mode": mode, "instruction": instruction, "seed": seed}
    try:
        run = controller.start(instruction)
        ticks = 0
        while controller.tick(1) and ticks < 6000:
            ticks += 1
        record.update(
            {
                "completed": bool(controller.runner.completed),
                "ticks": ticks,
                "replans": int(controller.replans),
                "metrics": controller.runner.metrics(),
                "elapsed_s": round(time.perf_counter() - started, 2),
                "plan": run.plan.to_dict(),
                "events": list(run.events),
                "alignment_history": list(controller.runner.alignment_history),
                "lessons": list(controller.lessons),
                "visual_compression": controller.visual_summary(),
                "deepseek_usage": _sum_usage(clients),
            }
        )
    except Exception as exc:
        record["error"] = f"{type(exc).__name__}: {exc}"
        record["elapsed_s"] = round(time.perf_counter() - started, 2)
    finally:
        try:
            controller.close()
        except Exception:
            pass
    return record


def run_robot(settings: Settings, *, envs: Sequence[str], out_dir: Path) -> dict[str, Any]:
    results: dict[str, Any] = {}
    for env in envs:
        instruction = ROBOT_TASKS[env]
        results[env] = {}
        for mode in ("original", "astra"):
            print(f"\n=== ROBOT {env} / {mode} ===", flush=True)
            record = _robot_one(env, instruction, mode, settings)
            results[env][mode] = record
            if "error" in record:
                print(f"  ERROR: {record['error']} ({record['elapsed_s']}s)", flush=True)
                continue
            metrics = record["metrics"]
            vis = record["visual_compression"]
            usage = record["deepseek_usage"]["totals"]
            print(
                f"  task_success={metrics.get('task_success')} verified={metrics.get('verified_success')} "
                f"steps={metrics.get('steps')} replans={record['replans']} elapsed={record['elapsed_s']}s",
                flush=True,
            )
            print(
                f"  visual: baseline={vis['baseline_tokens']} sent={vis['sent_tokens']} "
                f"saved={vis['saved_tokens']} ({vis['savings_pct']}%) delta_frames={vis['delta_frames']} "
                f"psnr={vis['psnr_db']} png={vis['png_bytes_sent']}/{vis['png_bytes_original']}",
                flush=True,
            )
            print(f"  api usage totals: {usage}", flush=True)
            out_dir.mkdir(parents=True, exist_ok=True)
            (out_dir / f"robot_{env}_{mode}.json").write_text(
                json.dumps(record, ensure_ascii=False, indent=2, default=str) + "\n", encoding="utf-8"
            )
    return results


def main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", default=str(OUT_DIR / "results.json"))
    parser.add_argument("--compression", type=float, default=0.05)
    parser.add_argument("--skip-qa", action="store_true")
    parser.add_argument("--skip-robot", action="store_true")
    parser.add_argument("--envs", nargs="*", default=["reach", "pick_place"], choices=sorted(ROBOT_TASKS))
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args(argv)
    settings = Settings.load()
    if not settings.llm.configured:
        print("error: no configured DeepSeek endpoint/key", file=sys.stderr)
        return 2
    out_path = Path(args.out)
    out_dir = out_path.parent
    out_dir.mkdir(parents=True, exist_ok=True)
    result: dict[str, Any] = {
        "generated_at": datetime.now().astimezone().isoformat(),
        "source_url": "https://www.lmms-lab.com/posts/openai-visual-token-compression/",
        "compression_threshold": args.compression,
        "model": settings.llm.model,
        "note": (
            "Astra is a server-side visual-token rule; DeepSeek's chat API has no block token "
            "cache, so astra mode sends a lossy reconstructed PNG (kept blocks current, rest from "
            "the last sent frame). Article token counts use T(m)=floor(1.2m); actual API usage "
            "and PNG bytes are recorded separately."
        ),
        "qa": None,
        "robot": None,
    }
    if not args.skip_qa:
        result["qa"] = run_qa(settings, compression=args.compression, out_dir=out_dir)
    if not args.skip_robot:
        result["robot"] = run_robot(settings, envs=args.envs, out_dir=out_dir)
    out_path.write_text(json.dumps(result, ensure_ascii=False, indent=2, default=str) + "\n", encoding="utf-8")
    print(f"\nWrote {out_path}")
    if result.get("qa"):
        print("QA summary:", result["qa"]["summary"])
    if result.get("robot"):
        for env, modes in result["robot"].items():
            for mode, rec in modes.items():
                if "error" in rec:
                    print(f"ROBOT {env}/{mode}: ERROR {rec['error']}")
                else:
                    m = rec["metrics"]
                    print(
                        f"ROBOT {env}/{mode}: task={m.get('task_success')} verified={m.get('verified_success')} "
                        f"steps={m.get('steps')} replans={rec['replans']}"
                    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
