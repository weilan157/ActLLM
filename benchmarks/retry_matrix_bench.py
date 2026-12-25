"""Retry-with-reflection benchmark across DexSuite environments and robot arms.

Each (environment, manipulator) combination runs one instruction; a failed
attempt is reflected on, the scene is reset to the same seed with learned
skills/memory preserved, and the instruction is retried up to ``--retries``
times (default: LLM_ROBOT_MAX_RETRIES or 50; total attempts = retries + 1).

Two modes:
  * default: real multimodal DeepSeek agent, complex tasks including stacking;
    success is judged by the simulator's independent ``task_success`` while the
    LLM only ever receives real observations (plus a binary "not achieved" retry
    signal when evaluation disagrees with a VLM success verdict).
  * ``--compat-only``: no LLM/API; builds every environment/arm combination,
    captures all cameras and reads calibrations to screen compatibility.

Examples:
  python benchmarks/retry_matrix_bench.py --compat-only --envs all --manipulators all
  python benchmarks/retry_matrix_bench.py --envs stack --manipulators all --retries 5
  python benchmarks/retry_matrix_bench.py --envs all --manipulators franka --retries 3
  python benchmarks/retry_matrix_bench.py --envs stack --manipulators franka --retries 50
"""

from __future__ import annotations

import argparse
import json
import sys
import time
import traceback
from datetime import datetime
from pathlib import Path
from typing import Any, Optional, Sequence

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))
if str(ROOT / "benchmarks") not in sys.path:
    sys.path.insert(0, str(ROOT / "benchmarks"))

from llm_robot.agent.orchestrator import DemoController  # noqa: E402
from llm_robot.agent.retry_runner import (  # noqa: E402
    resolve_max_retries,
    run_with_retries,
)
from llm_robot.config import Settings  # noqa: E402
from llm_robot.simulation.dexsuite import (  # noqa: E402
    grippers_for,
    list_environments,
    list_manipulators,
)
from real_robot_envs import TASKS  # noqa: E402

TASK_BY_ENV = {item["env"]: item["instruction"] for item in TASKS}
_STACK_INSTRUCTION = (
    "Stack the blue cube on the red cube, then stack the green cube on top of the blue cube. "
    "Work step by step and reflect after any failed attempt."
)
if "stack" in TASK_BY_ENV:
    TASK_BY_ENV["stack"] = _STACK_INSTRUCTION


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


def _selection(values: Optional[Sequence[str]], all_values: Sequence[str], label: str) -> list[str]:
    if not values:
        return list(all_values)
    out: list[str] = []
    for raw in values:
        key = str(raw).strip().lower()
        if key == "all":
            for item in all_values:
                if item not in out:
                    out.append(item)
            continue
        if key not in all_values:
            raise SystemExit(f"unknown {label} {raw!r}; choose from {list(all_values)} or 'all'")
        if key not in out:
            out.append(key)
    return out


def _gripper_for(arm: str, override: Optional[str] = None) -> str:
    if override:
        return str(override)
    options = grippers_for(arm)
    return options[0] if options else "robotiq"


def _compat_one(env: str, arm: str, gripper: str, camera_size: int, seed: int) -> dict[str, Any]:
    from llm_robot.simulation.dexsuite import DexSuiteSim

    started = time.perf_counter()
    record: dict[str, Any] = {
        "env": env,
        "manipulator": arm,
        "gripper": gripper,
        "mode": "compat",
    }
    sim = None
    try:
        sim = DexSuiteSim(
            env_name=env,
            manipulator=arm,
            gripper=gripper,
            seed=seed,
            camera_size=camera_size,
        )
        obs = sim.reset(seed=seed)
        sim.observe(capture_images=True)
        cals = sim.camera_calibrations()
        record.update(
            {
                "ok": True,
                "images": sorted(sim.images),
                "image_shapes": {
                    str(name): list(frame.shape) for name, frame in sim.images.items()
                },
                "calibrations": sorted(cals),
                "arm_dof": int(sim.arm_dof),
                "tcp": [float(v) for v in obs.tcp],
                "workspace_min": [float(v) for v in sim.workspace_min],
                "workspace_max": [float(v) for v in sim.workspace_max],
            }
        )
    except Exception as exc:
        record.update(
            {
                "ok": False,
                "error": f"{type(exc).__name__}: {exc}",
                "traceback": traceback.format_exc()[-2000:],
            }
        )
    finally:
        record["elapsed_s"] = round(time.perf_counter() - started, 2)
        if sim is not None:
            try:
                sim.close()
            except Exception:
                pass
    return record


def _run_combo(
    env: str,
    arm: str,
    gripper: str,
    *,
    settings: Settings,
    retries: int,
    success_criterion: str,
    max_ticks: int,
    max_replans: int,
    camera_size: int,
    seed: int,
    verbose: bool,
) -> dict[str, Any]:
    instruction = TASK_BY_ENV[env]
    started = time.perf_counter()
    controller: Optional[DemoController] = None
    record: dict[str, Any] = {
        "env": env,
        "manipulator": arm,
        "gripper": gripper,
        "instruction": instruction,
        "seed": seed,
        "max_retries": retries,
        "success_criterion": success_criterion,
    }
    try:
        controller = DemoController(
            env,
            llm_settings=settings.llm,
            use_deepseek=True,
            manipulator=arm,
            gripper=gripper,
            camera_size=camera_size,
            seed=seed,
            max_replans=max_replans,
        )
        record["real_mode_active"] = bool(controller.real_mode_active)
        record["execution_mode"] = str(getattr(controller.execution_mode, "value", controller.execution_mode))
        record["camera_size_effective"] = int(controller.camera_size)

        def _on_attempt(attempt: dict[str, Any]) -> None:
            if verbose:
                new_ref = [f"{r.get('skill')}:{r.get('action', '')[:80]}" for r in attempt.get("new_refinements", [])]
                print(
                    f"    attempt {attempt['attempt']}: task={attempt.get('task_success')} "
                    f"verified={attempt.get('verified_success')} steps={attempt.get('metrics', {}).get('steps')} "
                    f"replans={attempt.get('replans')} elapsed={attempt.get('elapsed_s')}s "
                    f"new_refinements={new_ref[:2]}",
                    flush=True,
                )

        outcome = run_with_retries(
            controller,
            instruction,
            max_retries=retries,
            success_criterion=success_criterion,
            max_ticks=max_ticks,
            reset_seed=seed,
            on_attempt=_on_attempt,
        )
        record.update(outcome.to_dict())
        record.update(
            {
                "skill_refinements": _jsonable(list(controller.skill_refinements)),
                "lessons": list(controller.lessons),
                "skill_memory": _jsonable(list(controller.skill_memory)),
                "failure_memory_summary": _jsonable(controller.failure_memory_summary()),
                "scene_memory_summary": _jsonable(controller.scene_memory_summary()),
                "visual_compression": _jsonable(controller.visual_summary()),
            }
        )
        record["final_task_success"] = bool(controller.sim.task_success)
        record["final_verified_success"] = controller.runner.verified_success is True
    except Exception as exc:
        record.update(
            {
                "success": False,
                "attempts_used": 0,
                "error": f"{type(exc).__name__}: {exc}",
                "traceback": traceback.format_exc()[-3000:],
            }
        )
    finally:
        record["elapsed_s"] = round(time.perf_counter() - started, 2)
        if controller is not None:
            try:
                controller.close()
            except Exception:
                pass
    return record


def main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--envs", nargs="*", default=["all"], help="environment names or 'all'")
    parser.add_argument(
        "--manipulators",
        nargs="*",
        default=["franka"],
        help="manipulator names or 'all' (16 arms); default franka",
    )
    parser.add_argument("--gripper", default=None, help="optional gripper override (default: first compatible for arm)")
    parser.add_argument("--retries", type=int, default=None, help="task retries after first attempt; default env LLM_ROBOT_MAX_RETRIES or 50")
    parser.add_argument(
        "--success-criterion",
        choices=["task_success", "verified"],
        default="task_success",
        help="task_success = simulator evaluation (benchmark, default); verified = VLM final verdict",
    )
    parser.add_argument("--max-ticks", type=int, default=6000)
    parser.add_argument("--max-replans", type=int, default=3)
    parser.add_argument("--camera-size", type=int, default=240)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--compat-only", action="store_true", help="screen all env/arm combinations without LLM/API")
    parser.add_argument("--out-dir", default=str(ROOT / "artifacts" / "retry_matrix"))
    parser.add_argument("--tag", default="")
    parser.add_argument("--resume", action="store_true", help="resume an existing results.json, skipping completed keys")
    parser.add_argument("--stop-after", type=int, default=0, help="optional cap on new combos processed in this invocation")
    args = parser.parse_args(argv)

    all_envs = list(list_environments())
    all_arms = list(list_manipulators())
    envs = _selection(args.envs, all_envs, "environment")
    arms = _selection(args.manipulators, all_arms, "manipulator")
    retries = resolve_max_retries(args.retries)
    out_dir = Path(args.out_dir) / (args.tag or datetime.now().strftime("%Y%m%d_%H%M%S"))
    out_dir.mkdir(parents=True, exist_ok=True)
    result_path = out_dir / ("compat.json" if args.compat_only else "results.json")
    state: dict[str, Any] = {
        "started_at": datetime.now().astimezone().isoformat(),
        "mode": "compat" if args.compat_only else "real_llm_retry",
        "max_retries": retries,
        "total_attempt_allowance": retries + 1,
        "success_criterion": args.success_criterion,
        "envs": envs,
        "manipulators": arms,
        "task_instructions": {env: TASK_BY_ENV[env] for env in envs},
        "results": {},
    }
    if args.resume and result_path.exists():
        try:
            old = json.loads(result_path.read_text(encoding="utf-8"))
            state["results"] = dict(old.get("results", {}))
            state["started_at"] = old.get("started_at", state["started_at"])
        except Exception:
            pass
    settings: Optional[Settings] = None
    if not args.compat_only:
        settings = Settings.load()
        if not settings.llm.configured:
            print("error: no configured DeepSeek endpoint/key for real retry matrix", file=sys.stderr)
            return 2
    print(
        f"matrix: {len(envs)} envs x {len(arms)} arms = {len(envs) * len(arms)} combos; "
        f"mode={state['mode']} retries={retries} (attempts<= {retries + 1}) criterion={args.success_criterion}"
    )
    processed = 0
    for env in envs:
        for arm in arms:
            key = f"{env}::{arm}"
            if key in state["results"]:
                continue
            if args.stop_after and processed >= args.stop_after:
                break
            gripper = _gripper_for(arm, args.gripper)
            print(f"\n=== {env} / {arm}+{gripper} ===", flush=True)
            if args.compat_only:
                record = _compat_one(env, arm, gripper, args.camera_size, args.seed)
            else:
                assert settings is not None
                record = _run_combo(
                    env,
                    arm,
                    gripper,
                    settings=settings,
                    retries=retries,
                    success_criterion=args.success_criterion,
                    max_ticks=args.max_ticks,
                    max_replans=args.max_replans,
                    camera_size=args.camera_size,
                    seed=args.seed,
                    verbose=True,
                )
            state["results"][key] = _jsonable(record)
            processed += 1
            if args.compat_only:
                print(
                    f"  compat ok={record.get('ok')} images={record.get('images')} "
                    f"elapsed={record.get('elapsed_s')}s"
                    + (f" error={record.get('error')}" if record.get("error") else ""),
                    flush=True,
                )
            else:
                print(
                    f"  success={record.get('success')} attempts={record.get('attempts_used')} "
                    f"success_attempt={record.get('success_on_attempt')} "
                    f"failure_then_success={record.get('failure_then_success')} "
                    f"reflection_helped={record.get('reflection_helped')} "
                    f"final_task={record.get('final_task_success')} elapsed={record.get('elapsed_s')}s",
                    flush=True,
                )
                if record.get("success") and record.get("failure_then_success"):
                    for att in record.get("attempts", []):
                        refs = att.get("new_refinements") or []
                        if refs:
                            print(
                                f"    learned: {[(r.get('skill'), r.get('trigger'), r.get('action')) for r in refs[:2]]}",
                                flush=True,
                            )
            result_path.write_text(
                json.dumps(state, ensure_ascii=False, indent=2, default=str) + "\n",
                encoding="utf-8",
            )
        if args.stop_after and processed >= args.stop_after:
            break
    state["finished_at"] = datetime.now().astimezone().isoformat()
    result_path.write_text(json.dumps(state, ensure_ascii=False, indent=2, default=str) + "\n", encoding="utf-8")
    print(f"\nWrote {result_path}")
    if args.compat_only:
        ok = sum(1 for r in state["results"].values() if r.get("ok"))
        print(f"compat: {ok}/{len(state['results'])} ok")
    else:
        done = list(state["results"].values())
        succ = [r for r in done if r.get("success")]
        after = [r for r in succ if r.get("failure_then_success")]
        helped = [r for r in succ if r.get("reflection_helped")]
        print(f"real matrix: {len(succ)}/{len(done)} combos succeeded")
        print(f"  failure_then_success={len(after)} reflection_helped={len(helped)}")
        for r in after:
            print(
                f"  {r['env']}::{r['manipulator']} attempts={r.get('attempts_used')} "
                f"attempts_to_success={r.get('success_on_attempt')}"
            )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
