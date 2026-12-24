"""Run the real-robot multimodal agent across all 11 DexSuite environments.

One trial per environment by default.  Results include plan, every step's
pixels/grounded targets, execution events, vision verdicts and the simulator's
independent task_success.  Used to compare skill/prompt revisions.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
import traceback
from datetime import datetime
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from llm_robot.config import Settings  # noqa: E402
from llm_robot.agent.orchestrator import DemoController  # noqa: E402

# One representative instruction per environment; these are the tasks the
# simulator's own success criteria evaluate (no target names/coords given).
TASKS: list[dict[str, str]] = [
    {"env": "reach", "instruction": "Move the TCP to the red target marker."},
    {"env": "pick_place", "instruction": "Pick up the white cube and place it on the red goal marker."},
    {"env": "push", "instruction": "Push the white cube across the table to the red goal marker without lifting it off the table."},
    {"env": "lift", "instruction": "Pick up the cube and lift it up to the target marker above it."},
    {"env": "stack", "instruction": "Stack the blue cube on the red cube, then stack the green cube on top of the blue cube."},
    {"env": "pick_place_mug", "instruction": "Pick up the mug and place it inside the dish rack."},
    {"env": "pick_place_fruit", "instruction": "Place both the apple and the lemon into the bowl."},
    {"env": "pick_place_pan", "instruction": "Move the frying pan off the stove and place it on the kitchen mat."},
    {"env": "drill_to_point", "instruction": "Pick up the power drill and align its tip with the target marker on the wall."},
    {"env": "tool_hang", "instruction": "Pick up the wrench and hang it on the hook frame."},
    {"env": "make_coffee", "instruction": "Place the mug onto the tray of the coffee machine."},
]


def _jsonable(value: Any) -> Any:
    try:
        import numpy as np

        if isinstance(value, np.ndarray):
            return value.tolist()
        if isinstance(value, np.generic):
            return value.item()
    except Exception:
        pass
    if isinstance(value, dict):
        return {str(k): _jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(v) for v in value]
    return value


def run_one(
    env: str,
    instruction: str,
    *,
    settings: Settings,
    camera_size: int,
    max_ticks: int,
    seed: int = 0,
    out_dir: Path,
    max_replans: int = 3,
) -> dict[str, Any]:
    started = time.perf_counter()
    record: dict[str, Any] = {
        "env": env,
        "instruction": instruction,
        "seed": seed,
        "camera_size_requested": camera_size,
    }
    controller: DemoController | None = None
    try:
        controller = DemoController(
            env,
            llm_settings=settings.llm,
            use_deepseek=True,
            camera_size=camera_size,
            seed=seed,
            max_replans=max_replans,
        )
        record["llm_input_mode"] = "robot" if controller.real_mode_active else "legacy/oracle"
        record["camera_size_effective"] = int(controller.camera_size)
        run = controller.start(instruction)
        record["plan"] = run.plan.to_dict()
        ticks = 0
        while controller.tick(1) and ticks < max_ticks:
            ticks += 1
        record.update(
            {
                "completed": bool(controller.runner.completed),
                "running_after_budget": bool(controller.is_running()),
                "ticks": ticks,
                "replans": int(controller.replans),
                "failed_reason": controller.runner.failed_reason,
                "metrics": controller.runner.metrics(),
                "events": list(run.events),
                "outcomes": [
                    {"type": o.type, "success": o.success, "reason": o.reason, "params": _jsonable(o.params)}
                    for o in controller.runner.step_outcomes
                ],
                "final_tcp": controller.sim.tcp_position().tolist(),
                "final_gripper": float(controller.sim.gripper_value()),
                "final_targets": {
                    str(k): v.tolist() for k, v in (controller.sim.observe().targets or {}).items()
                },
                "sim_task_success": bool(controller.sim.task_success),
                "feedback_decisions": [
                    h["decision"] for h in controller.feedback_history if "decision" in h
                ],
            }
        )
        record["elapsed_s"] = round(time.perf_counter() - started, 2)
        return record
    except Exception as exc:
        record["error"] = f"{type(exc).__name__}: {exc}"
        record["traceback"] = traceback.format_exc()[-4000:]
        record["elapsed_s"] = round(time.perf_counter() - started, 2)
        return record
    finally:
        if controller is not None:
            try:
                controller.close()
            except Exception:
                pass


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--only", nargs="*", default=None, help="restrict to these env names")
    parser.add_argument("--tag", default="latest", help="subdirectory name under --out-dir")
    parser.add_argument("--out-dir", default=str(ROOT / "artifacts" / "all_envs"))
    parser.add_argument("--camera-size", type=int, default=240)
    parser.add_argument("--max-ticks", type=int, default=2500)
    parser.add_argument("--max-replans", type=int, default=3)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args(argv)

    settings = Settings.load()
    if not settings.llm.configured:
        print("error: no configured DeepSeek endpoint/key", file=sys.stderr)
        return 2
    tasks = TASKS
    if args.only:
        wanted = set(args.only)
        tasks = [task for task in tasks if task["env"] in wanted]
        missing = wanted - {task["env"] for task in tasks}
        if missing:
            print(f"error: unknown envs {sorted(missing)}", file=sys.stderr)
            return 2
    out_dir = Path(args.out_dir) / args.tag
    out_dir.mkdir(parents=True, exist_ok=True)
    result_path = out_dir / "results.json"
    state: dict[str, Any] = {
        "started_at": datetime.now().astimezone().isoformat(),
        "models": {"plan": settings.llm.model, "thinking": bool(settings.llm.thinking)},
        "tasks": {},
    }
    for task in tasks:
        env = task["env"]
        print(f"\n=== {env} ===\nInstruction: {task['instruction']}", flush=True)
        record = run_one(
            env,
            task["instruction"],
            settings=settings,
            camera_size=args.camera_size,
            max_ticks=args.max_ticks,
            seed=args.seed,
            out_dir=out_dir,
            max_replans=args.max_replans,
        )
        state["tasks"][env] = record
        result_path.write_text(json.dumps(state, ensure_ascii=False, indent=2, default=str) + "\n", encoding="utf-8")
        if "error" in record:
            print(f"  ERROR: {record['error']} ({record['elapsed_s']}s)", flush=True)
        else:
            metrics = record["metrics"]
            print(
                f"  sim_task_success={record['sim_task_success']} verified={metrics.get('verified_success')} "
                f"steps={metrics.get('steps')} replans={record['replans']} ticks={record['ticks']} "
                f"elapsed={record['elapsed_s']}s",
                flush=True,
            )
            print(f"  plan: {record['plan'].get('text', '')}", flush=True)
            for step in record["plan"].get("steps", []):
                print(f"    {step.get('type')} {step.get('params')}", flush=True)
    state["finished_at"] = datetime.now().astimezone().isoformat()
    result_path.write_text(json.dumps(state, ensure_ascii=False, indent=2, default=str) + "\n", encoding="utf-8")
    print(f"\nWrote {result_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
