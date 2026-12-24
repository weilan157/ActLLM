"""Command-line entry points for training, API testing, benchmarks and reports."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Optional

from .actions.flow_expert import (
    ExpertConfig,
    FlowActionExpert,
    evaluate_expert,
    generate_reach_dataset,
    train_flow_expert,
)
from .benchmarks.suite import format_suite_report, load_suite, run_suite
from .config import Settings
from .execution.runtime import RobotRuntime
from .planning.deepseek_client import DeepSeekClient
from .planning.planner import DeepSeekPlanner, RuleBasedPlanner
from .robot.sim_arm import SimArm

DEFAULT_MODEL_PATH = Path("artifacts/flow_expert.pt")


def _expert_config_from_args(args: argparse.Namespace, settings: Settings) -> ExpertConfig:
    return ExpertConfig(
        joint_dim=settings.robot.joint_dim,
        chunk_horizon=settings.robot.chunk_horizon,
        chunk_dt=settings.robot.chunk_dt,
        flow_steps=args.flow_steps if getattr(args, "flow_steps", None) else settings.robot.flow_steps,
    )


def cmd_train_expert(args: argparse.Namespace) -> int:
    settings = Settings.load()
    config = _expert_config_from_args(args, settings)
    arm = SimArm(control_dt=settings.robot.control_dt)
    print(f"Generating {args.dataset_size} training pairs (horizon={config.chunk_horizon}, dt={config.chunk_dt})...")
    dataset = generate_reach_dataset(
        arm,
        num_pairs=args.dataset_size,
        seed=args.seed,
        chunk_horizon=config.chunk_horizon,
        chunk_dt=config.chunk_dt,
    )
    print(f"Training flow expert for {args.steps} steps...")
    expert = train_flow_expert(
        config, dataset, steps=args.steps, batch_size=args.batch_size, learning_rate=args.lr, seed=args.seed, verbose=True
    )
    metrics = evaluate_expert(expert, dataset, num_samples=128, seed=args.seed)
    out = Path(args.out)
    expert.save(out)
    print(f"Saved expert to {out}")
    print(json.dumps(metrics, indent=2))
    return 0


def _load_or_train_expert(args: argparse.Namespace, settings: Settings) -> FlowActionExpert:
    path = Path(args.model)
    if path.exists():
        return FlowActionExpert.load(path)
    print(f"No expert at {path}; training a small default one first...")
    config = _expert_config_from_args(args, settings)
    arm = SimArm(control_dt=settings.robot.control_dt)
    dataset = generate_reach_dataset(
        arm, num_pairs=args.dataset_size, seed=0, chunk_horizon=config.chunk_horizon, chunk_dt=config.chunk_dt
    )
    expert = train_flow_expert(config, dataset, steps=args.steps, seed=0, verbose=False)
    expert.save(path)
    print(f"Saved expert to {path}")
    return expert


def _build_planner(args: argparse.Namespace, settings: Settings) -> tuple[object, bool]:
    mode = args.mode
    if mode == "offline":
        return RuleBasedPlanner(), False
    if mode == "deepseek":
        if not settings.llm.configured:
            raise SystemExit(
                "DeepSeek mode requires DEEPSEEK_API_KEY (set it in the environment or .env). "
                "Use --mode offline for the rule-based planner."
            )
        client = DeepSeekClient(settings.llm)
        planner = DeepSeekPlanner(client, fallback_rule_planner=RuleBasedPlanner())
        return planner, True
    if mode == "auto":
        if settings.llm.configured:
            return DeepSeekPlanner(DeepSeekClient(settings.llm), fallback_rule_planner=RuleBasedPlanner()), True
        print("No DEEPSEEK_API_KEY found; falling back to offline rule-based planner.")
        return RuleBasedPlanner(), False
    raise SystemExit(f"unknown mode: {mode}")


def cmd_test_api(args: argparse.Namespace) -> int:
    settings = Settings.load()
    if not settings.llm.api_key.strip():
        print("DEEPSEEK_API_KEY is not configured.", file=sys.stderr)
        return 2
    print(f"Testing DeepSeek API: url={settings.llm.chat_completions_url} model={settings.llm.model} key={settings.llm.masked_key()}")
    plan_mode = "on" if settings.llm.thinking else "off"
    sup = settings.llm.supervisor
    sup_mode = "on" if sup.thinking else "off"
    print(
        f"Thinking mode: plan/verify={plan_mode} "
        f"(effort={settings.llm.reasoning_effort or '-'}) · supervision={sup_mode}"
        + (f" · supervisor model={sup.model}" if sup.model != settings.llm.model else "")
    )
    client = DeepSeekClient(settings.llm)
    try:
        result = client.connectivity_check()
    except Exception as exc:
        print(f"API check failed: {exc}", file=sys.stderr)
        return 1
    finally:
        client.close()
    print(json.dumps(result, indent=2))
    if settings.llm.tiered:
        supervisor = DeepSeekClient(settings.llm.supervisor)
        try:
            sup_result = supervisor.connectivity_check()
        except Exception as exc:
            print(f"Supervisor (thinking off) check failed: {exc}", file=sys.stderr)
            return 1
        finally:
            supervisor.close()
        print(json.dumps(sup_result, indent=2))
    return 0


def cmd_suite(args: argparse.Namespace) -> int:
    settings = Settings.load()
    expert = _load_or_train_expert(args, settings)
    planner, _ = _build_planner(args, settings)
    suite = load_suite(args.suite)
    print(f"Running suite '{suite.get('name')}' with {len(suite['tasks'])} tasks...")

    def progress(record) -> None:
        if record.result is not None:
            status = "PASS" if record.result.success else "FAIL"
            print(
                f"  [{status}] {record.id}: steps={len(record.result.outcomes)}, "
                f"sim={record.result.simulation_time_s:.2f}s, plan_match={record.plan_match}"
            )
        else:
            print(f"  [ERROR] {record.id}: {record.error}")

    report = run_suite(
        suite,
        expert=expert,
        planner=planner,
        robot_settings=settings.robot,
        strict_plan=not args.no_strict_plan,
        realtime=args.realtime,
        seed=args.seed,
        progress=progress,
    )
    print("\n" + format_suite_report(report))
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(report.to_dict(), indent=2), encoding="utf-8")
        print(f"\nWrote report to {args.out}")
    return 0 if all(task.error is None for task in report.tasks) else 1


def cmd_run(args: argparse.Namespace) -> int:
    settings = Settings.load()
    expert = _load_or_train_expert(args, settings)
    planner, _ = _build_planner(args, settings)
    arm = SimArm(control_dt=settings.robot.control_dt)
    runtime = RobotRuntime(
        arm=arm,
        expert=expert,
        planner=planner,
        robot_settings=settings.robot,
        seed=args.seed,
        realtime=args.realtime,
    )
    try:
        result = runtime.run(args.instruction)
    finally:
        runtime.close()
    print(f"Instruction: {args.instruction}")
    print(f"Plan ({result.plan.source}): {result.plan.text}")
    for step in result.plan.steps:
        print(f"  - {step.type} {step.params}")
    for outcome in result.outcomes:
        print(
            f"  outcome: {outcome.step['type']} success={outcome.success} "
            f"duration={outcome.duration_s:.2f}s chunks={outcome.chunks_used}"
        )
    metrics = result.metrics()
    print(json.dumps(metrics, indent=2, ensure_ascii=False))
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(result.to_dict(), indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"Wrote result to {args.out}")
    return 0 if result.success else 1


def cmd_report(args: argparse.Namespace) -> int:
    from .reporting import format_report_table

    report_path = Path(args.report)
    if not report_path.exists():
        print(f"report not found: {report_path}", file=sys.stderr)
        return 2
    print(format_report_table(report_path))
    return 0


def cmd_rde(args: argparse.Namespace) -> int:
    from .benchmarks.rde import format_rde_report, rde_tasks, to_suite_dict, SCENES

    settings = Settings.load()
    scene = args.scene
    if scene is not None and scene not in SCENES:
        print(f"unknown RDE scene {scene!r}; choose from {', '.join(SCENES)}", file=sys.stderr)
        return 2
    scene_filter = None if scene in (None, "all") else scene
    orders = [int(order) for order in args.orders] if args.orders else None
    tasks = rde_tasks(scene=scene_filter, orders=orders)
    if args.limit:
        tasks = tasks[: args.limit]
    if not tasks:
        print("no RDE subtasks matched the filter", file=sys.stderr)
        return 2
    suite = to_suite_dict(tasks)
    expert = _load_or_train_expert(args, settings)
    planner, _ = _build_planner(args, settings)
    print(f"Running Robot Daily Exam: {len(tasks)} public RDE subtasks (scene={scene_filter or 'all'})...")

    def progress(record) -> None:
        rde = record.rde or {}
        if record.result is not None:
            status = "PASS" if record.result.success else "FAIL"
            print(
                f"  [{status}] {record.id} ({rde.get('kind', '')}): "
                f"steps={len(record.result.outcomes)}, sim={record.result.simulation_time_s:.2f}s"
            )
        else:
            print(f"  [ERROR] {record.id}: {record.error}")

    report = run_suite(
        suite,
        expert=expert,
        planner=planner,
        robot_settings=settings.robot,
        strict_plan=not args.no_strict_plan,
        realtime=args.realtime,
        seed=args.seed,
        progress=progress,
        limit=args.limit,
    )
    print()
    print(format_suite_report(report))
    print()
    print(format_rde_report(report.to_dict()))
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report.to_dict(), indent=2), encoding="utf-8")
    print(f"\nWrote RDE report to {out_path}")
    return 0 if all(task.error is None for task in report.tasks) else 1


def cmd_demo(args: argparse.Namespace) -> int:
    from .demo.app import run_demo

    run_demo(
        env_name=args.env,
        mode=args.mode,
        model=args.model,
        manipulator=args.manipulator,
        gripper=args.gripper,
    )
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="llm-robot", description="DeepSeek System-2 planner + System-1 action expert")
    sub = parser.add_subparsers(dest="command", required=True)

    def add_common(p: argparse.ArgumentParser) -> None:
        p.add_argument("--mode", choices=["auto", "offline", "deepseek"], default="auto")
        p.add_argument("--model", default=str(DEFAULT_MODEL_PATH))
        p.add_argument("--flow-steps", type=int, default=None)
        p.add_argument("--seed", type=int, default=0)
        p.add_argument("--dataset-size", type=int, default=600)
        p.add_argument("--steps", type=int, default=1200)
        p.add_argument("--batch-size", type=int, default=128)
        p.add_argument("--lr", type=float, default=1e-3)
        p.add_argument("--realtime", action="store_true")

    train = sub.add_parser("train-expert", help="generate reach data and train the System-1 flow expert")
    add_common(train)
    train.add_argument("--out", default=str(DEFAULT_MODEL_PATH))
    train.set_defaults(func=cmd_train_expert)

    api = sub.add_parser("test-api", help="validate DeepSeek API connectivity using env configuration")
    api.set_defaults(func=cmd_test_api)

    suite = sub.add_parser("run-suite", help="run the standard planning + execution test suite")
    add_common(suite)
    suite.add_argument("--suite", default=None)
    suite.add_argument("--no-strict-plan", action="store_true")
    suite.add_argument("--out", default="artifacts/suite_report.json")
    suite.set_defaults(func=cmd_suite)

    run = sub.add_parser("run", help="execute a single instruction")
    add_common(run)
    run.add_argument("instruction")
    run.add_argument("--out", default="artifacts/last_run.json")
    run.set_defaults(func=cmd_run)

    rep = sub.add_parser("report", help="print per-task execution table from a report JSON")
    rep.add_argument("report")
    rep.set_defaults(func=cmd_report)

    rde = sub.add_parser("rde", help="run the public Robot Daily Exam (RDE) subtasks")
    add_common(rde)
    rde.add_argument("--scene", default=None, help="RDE scene: home, hospital, library, office, restaurant, supermarket, or all")
    rde.add_argument("--orders", nargs="*", type=int, default=None, help="restrict to given day-1 task orders (1-10)")
    rde.add_argument("--limit", type=int, default=None)
    rde.add_argument("--no-strict-plan", action="store_true")
    rde.add_argument("--out", default="artifacts/suite_report_rde.json")
    rde.set_defaults(func=cmd_rde)

    demo = sub.add_parser("demo", help="launch the PySide6 + DexSuite demo (DeepSeek planning + action chunks)")
    demo.add_argument(
        "--env",
        default=None,
        help="DexSuite environment to start with (default: last used or reach)",
    )
    demo.add_argument(
        "--manipulator",
        default=None,
        help="DexSuite arm model (default: remembered for the env, else franka)",
    )
    demo.add_argument(
        "--gripper",
        default=None,
        help="DexSuite gripper model (default: remembered for the env, else robotiq)",
    )
    demo.add_argument("--mode", choices=["auto", "offline", "deepseek"], default="auto")
    demo.add_argument("--model", default="", help="optional action chunk expert checkpoint path (auto-built when omitted)")
    demo.set_defaults(func=cmd_demo)

    return parser


def main(argv: Optional[list[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())