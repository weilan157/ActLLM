"""Command-line entry points for training, API testing, benchmarks and reports."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Optional

from .config import Settings

DEFAULT_MODEL_PATH = Path("artifacts/flow_expert.pt")


def _expert_config_from_args(args: argparse.Namespace, settings: Settings) -> ExpertConfig:
    from .actions.flow_expert import ExpertConfig

    return ExpertConfig(
        joint_dim=settings.robot.joint_dim,
        chunk_horizon=settings.robot.chunk_horizon,
        chunk_dt=settings.robot.chunk_dt,
        flow_steps=args.flow_steps if getattr(args, "flow_steps", None) else settings.robot.flow_steps,
    )


def cmd_train_expert(args: argparse.Namespace) -> int:
    from .actions.flow_expert import (
        evaluate_expert,
        generate_reach_dataset,
        train_flow_expert,
    )
    from .simulation.planar_arm import SimArm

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
    from .actions.flow_expert import FlowActionExpert, generate_reach_dataset, train_flow_expert
    from .simulation.planar_arm import SimArm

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
    from .models.deepseek_client import DeepSeekClient
    from .planning.planner import DeepSeekPlanner, RuleBasedPlanner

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
    from .models.deepseek_client import DeepSeekClient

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
    from .benchmarks.suite import format_suite_report, load_suite, run_suite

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
    from .execution.runtime import RobotRuntime
    from .simulation.planar_arm import SimArm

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


def cmd_agent_run(args: argparse.Namespace) -> int:
    """Run the DexSuite DemoController (UI/AgentSession's agent path) headlessly."""
    from .agent.orchestrator import DemoController
    from .agent.retry_runner import resolve_max_retries, run_with_retries

    settings = Settings.load()
    if args.mode == "deepseek" and not settings.llm.configured:
        print(
            "error: DeepSeek mode requires DEEPSEEK_API_KEY (or use --mode offline / auto)",
            file=sys.stderr,
        )
        return 2
    use_deepseek = args.mode in ("auto", "deepseek") and bool(settings.llm.configured)
    controller = DemoController(
        env_name=args.env,
        llm_settings=settings.llm,
        use_deepseek=use_deepseek,
        manipulator=args.manipulator,
        gripper=args.gripper,
        camera_size=args.camera_size,
        model_path=args.model or None,
        seed=args.seed,
        max_replans=args.max_replans,
        llm_input_mode=args.llm_input_mode,
        visual_mode=args.visual_mode,
        execution_mode=getattr(args, "execution_mode", None),
    )
    try:
        retries = resolve_max_retries(args.retries)
        criterion = args.success_criterion
        if not controller.real_mode_active:
            # Offline/legacy rule path has no reflection loop; one attempt only.
            retries = 0
            criterion = "task_success"
        outcome = run_with_retries(
            controller,
            args.instruction,
            max_retries=retries,
            success_criterion=criterion,
            max_ticks=int(args.max_ticks),
        )
        last = outcome.attempts[-1] if outcome.attempts else {}
        plan = last.get("plan") or {}
        summary = {
            "instruction": args.instruction,
            "env": args.env,
            "effective_camera_size": int(controller.camera_size),
            "llm_input_mode": "robot" if controller.real_mode_active else "legacy/oracle",
            "execution_mode": getattr(controller.execution_mode, "value", str(controller.execution_mode)),
            "plan": plan,
            "events": last.get("events", []),
            "metrics": last.get("metrics", controller.runner.metrics()),
            "replans": int(last.get("replans", controller.replans) or 0),
            "ticks": int(last.get("ticks", 0) or 0),
            "retry": outcome.to_dict(),
            "skill_refinements": list(controller.skill_refinements),
            "lessons": list(controller.lessons),
        }
        if hasattr(controller, "visual_summary"):
            try:
                summary["visual_compression"] = controller.visual_summary()
            except Exception:
                pass
        print(f"Instruction: {args.instruction}")
        print(f"Plan ({plan.get('source', '')}): {plan.get('text', '')}")
        for step in plan.get("steps", []):
            print(f"  - {step.get('type', '')} {step.get('params', {})}")
        for event in summary["events"]:
            print(f"  [{event.get('kind', '')}] {event.get('message', '')}")
        print(
            f"Attempts: {outcome.attempts_used}/{outcome.max_retries + 1} "
            f"success={outcome.success} reflection_helped={outcome.reflection_helped}"
        )
        for attempt in outcome.attempts:
            print(
                f"  attempt {attempt['attempt']}: task_success={attempt.get('task_success')} "
                f"verified={attempt.get('verified_success')} steps={attempt.get('metrics', {}).get('steps')} "
                f"elapsed={attempt.get('elapsed_s')}s new_refinements={len(attempt.get('new_refinements', []))}"
            )
        print(json.dumps(summary["metrics"], indent=2, ensure_ascii=False))
        if args.out:
            out_path = Path(args.out)
            out_path.parent.mkdir(parents=True, exist_ok=True)
            out_path.write_text(
                json.dumps(summary, indent=2, ensure_ascii=False, default=str) + "\n",
                encoding="utf-8",
            )
            print(f"Wrote result to {args.out}")
        return 0 if outcome.success else 1
    except Exception as exc:
        print(f"error: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 2
    finally:
        controller.close()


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
    from .benchmarks.suite import format_suite_report, run_suite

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


def cmd_dataset_export(args: argparse.Namespace) -> int:
    """Export synthetic System-1 pairs as a LeRobot v3.0-aligned dataset."""
    from .datasets.lerobot import LeRobotDataset, export_pairs, validate_dataset

    kwargs: dict[str, object] = {
        "generator": args.generator,
        "num_pairs": args.num_pairs,
        "seed": args.seed,
        "chunk_horizon": args.chunk_horizon,
        "chunk_dt": args.chunk_dt,
        "control_dt": args.control_dt,
        "fps": args.fps,
        "joint_dim": args.joint_dim,
        "robot_type": args.robot_type,
        "task": args.task,
        "chunks_size": args.chunks_size,
        "data_files_size_in_mb": args.data_files_size_mb,
        "overwrite": args.overwrite,
    }
    out = export_pairs(args.out, **kwargs)
    dataset = LeRobotDataset(out)
    report = validate_dataset(out)
    summary = {
        "dataset": str(out),
        "codebase_version": dataset.info.get("codebase_version"),
        "robot_type": dataset.info.get("robot_type"),
        "fps": dataset.info.get("fps"),
        "episodes": dataset.num_episodes,
        "frames": dataset.total_frames,
        "features": list(dataset.features),
        "tasks": list(dataset.tasks),
        "validation": report.to_dict(),
    }
    dataset.close()
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    print(f"\nWrote LeRobot v3 dataset to {out}")
    return 0 if report.ok else 1


def cmd_dataset_inspect(args: argparse.Namespace) -> int:
    from .datasets.lerobot import LeRobotDataset

    try:
        dataset = LeRobotDataset(args.dataset)
    except Exception as exc:
        print(f"cannot read dataset: {exc}", file=sys.stderr)
        return 2
    summary = {
        "root": str(dataset.root),
        "codebase_version": dataset.info.get("codebase_version"),
        "robot_type": dataset.info.get("robot_type"),
        "fps": dataset.fps,
        "episodes": dataset.num_episodes,
        "frames": dataset.total_frames,
        "tasks": list(dataset.tasks),
        "features": dataset.features,
        "episode_lengths": [int(ep["length"]) for ep in dataset.episodes],
        "stats_features": sorted((dataset.stats or {}).keys()),
    }
    dataset.close()
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return 0


def cmd_dataset_validate(args: argparse.Namespace) -> int:
    from .datasets.lerobot import validate_dataset

    report = validate_dataset(args.dataset, check_stats=not args.no_stats)
    print(json.dumps(report.to_dict(), indent=2, ensure_ascii=False))
    return 0 if report.ok else 1


def cmd_record_demo(args: argparse.Namespace) -> int:
    """Execute a DexSuite instruction and save its trajectory in LeRobot v3 format."""
    from .datasets.lerobot import record_demo_episode

    result = record_demo_episode(
        args.out,
        args.instruction,
        env_name=args.env,
        manipulator=args.manipulator,
        gripper=args.gripper,
        mode=args.mode,
        model_path=args.model or None,
        camera_size=args.camera_size,
        seed=args.seed,
        fps=args.fps,
        overwrite=args.overwrite,
        max_ticks=args.max_ticks,
    )
    summary = {
        "dataset": str(result.path),
        "episode_index": result.episode_index,
        "frames": result.frames,
        "success": result.success,
        "plan_source": result.plan_source,
        "metrics": result.metrics,
        "validation": result.validation.to_dict() if result.validation else None,
    }
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return 0 if (result.success and (result.validation is None or result.validation.ok)) else 1


def cmd_robodojo(args: argparse.Namespace) -> int:
    """RoboDojo protocol tools and strict readiness audit (stdlib-only)."""
    from .benchmarks import robodojo

    subcommand = getattr(args, "robodojo_command", None)
    rules = robodojo.load_task_rules(args.rules)
    if subcommand == "protocol":
        overview = robodojo.build_protocol_overview(rules=rules)
        print(f"RoboDojo protocol: {overview['tasks']} tasks | dimensions {overview['dimension_counts']}")
        print(
            f"Public rubric tiers: {overview['rubric_complete_tasks']}/42 complete; "
            f"fallback: {', '.join(overview['rubric_fallback_tasks'])}"
        )
        for profile, stats in overview["episode_profiles"].items():
            print(
                f"{profile}: {stats['total']} episodes; seeds={stats['by_seed']}; "
                f"layouts={stats['by_layout']}; tasks={stats['tasks']}; "
                f"episodes/task={stats['episodes_per_task']}"
            )
        return 0
    if subcommand == "audit":
        report = robodojo.build_readiness_audit(rules=rules)
        if args.out:
            out_path = Path(args.out)
            out_path.parent.mkdir(parents=True, exist_ok=True)
            out_path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        print(robodojo.format_readiness_audit(report))
        return 0
    if subcommand == "score":
        try:
            raw = json.loads(Path(args.results).read_text(encoding="utf-8"))
        except Exception as exc:
            print(f"error: cannot read results JSON: {exc}", file=sys.stderr)
            return 2
        records = raw.get("episodes") if isinstance(raw, dict) else raw
        try:
            summary = robodojo.summarize_results(records, profile=args.profile, rules=rules)
        except robodojo.RoboDojoProtocolError as exc:
            print(f"error: {exc}", file=sys.stderr)
            return 2
        print(robodojo.format_summary(summary))
        if args.out:
            out_path = Path(args.out)
            out_path.parent.mkdir(parents=True, exist_ok=True)
            out_path.write_text(
                json.dumps(summary.to_dict(), ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
            )
        return 0
    print("error: missing robodojo subcommand", file=sys.stderr)
    return 2


def cmd_video_compress(args: argparse.Namespace) -> int:
    """Compare the original full-frame path with Astra-style visual-token compression."""
    from .vision.video_compression import (
        VideoCompressionError,
        compare_frames,
        evaluate_strategy,
        format_comparison,
        format_evaluation,
        load_frame_stack,
        synthetic_clip,
    )

    try:
        frames = (
            load_frame_stack(args.frames)
            if args.frames
            else synthetic_clip(args.clip)
        )
        if args.strategy == "compare":
            report = compare_frames(frames, compression=args.compression)
            print(format_comparison(report))
        else:
            report = evaluate_strategy(frames, strategy=args.strategy, compression=args.compression)
            print(format_evaluation(report))
    except (VideoCompressionError, OSError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    if args.out:
        out_path = Path(args.out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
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

    agent_run = sub.add_parser(
        "agent-run",
        help="run a DexSuite instruction through DemoController/AgentSession's LLM agent (real-robot multimodal input by default)",
    )
    agent_run.add_argument("instruction")
    agent_run.add_argument("--env", default="pick_place", help="DexSuite environment (default: pick_place)")
    agent_run.add_argument("--manipulator", default="franka")
    agent_run.add_argument("--gripper", default="robotiq")
    agent_run.add_argument("--mode", choices=["auto", "offline", "deepseek"], default="auto")
    agent_run.add_argument("--llm-input-mode", choices=["robot", "oracle"], default=None)
    agent_run.add_argument(
        "--execution-mode",
        choices=["llm_ik", "expert", "hybrid"],
        default=None,
        help="System-1 motion mode: llm_ik (default, LLM proposes pose + IK), "
        "expert (learned action expert) or hybrid",
    )
    agent_run.add_argument(
        "--visual-mode",
        choices=["original", "astra"],
        default=None,
        help="LLM image input A/B: original full frames or Astra paired-block reconstruction (default: env LLM_ROBOT_VISUAL_MODE or original)",
    )
    agent_run.add_argument("--model", default="", help="optional action expert checkpoint")
    agent_run.add_argument("--camera-size", type=int, default=160)
    agent_run.add_argument("--seed", type=int, default=0)
    agent_run.add_argument("--max-ticks", type=int, default=4000)
    agent_run.add_argument("--max-replans", type=int, default=3, help="step-level replans within one attempt (default 3)")
    agent_run.add_argument(
        "--retries",
        type=int,
        default=None,
        help="task retries after the first failed attempt; default LLM_ROBOT_MAX_RETRIES or 50 (total attempts = retries + 1)",
    )
    agent_run.add_argument(
        "--success-criterion",
        choices=["verified", "task_success"],
        default="verified",
        help="verified = real-robot visual final verdict (default); task_success = simulator evaluation for benchmarks only",
    )
    agent_run.add_argument("--out", default="artifacts/agent_run.json")
    agent_run.set_defaults(func=cmd_agent_run)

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

    dataset = sub.add_parser("dataset", help="LeRobot v3.0-aligned dataset tools (export / inspect / validate)")
    dataset_sub = dataset.add_subparsers(dest="dataset_command", required=True)

    export = dataset_sub.add_parser("export", help="export synthetic System-1 pairs as a LeRobot v3.0 dataset")
    export.add_argument("--out", required=True, help="new dataset root directory")
    export.add_argument("--generator", choices=["reach", "joint"], default="reach")
    export.add_argument("--num-pairs", type=int, default=64)
    export.add_argument("--seed", type=int, default=0)
    export.add_argument("--chunk-horizon", type=int, default=None)
    export.add_argument("--chunk-dt", type=float, default=None)
    export.add_argument("--control-dt", type=float, default=None)
    export.add_argument("--fps", type=int, default=None)
    export.add_argument("--joint-dim", type=int, default=None, help="only for generator=joint")
    export.add_argument("--robot-type", default=None)
    export.add_argument("--task", default=None)
    export.add_argument("--chunks-size", type=int, default=1000)
    export.add_argument("--data-files-size-mb", type=int, default=100)
    export.add_argument("--overwrite", action="store_true")
    export.set_defaults(func=cmd_dataset_export)

    inspect = dataset_sub.add_parser("inspect", help="print metadata and feature summary for a local dataset")
    inspect.add_argument("dataset")
    inspect.set_defaults(func=cmd_dataset_inspect)

    validate = dataset_sub.add_parser("validate", help="validate structure, frames, indices and statistics")
    validate.add_argument("dataset")
    validate.add_argument("--no-stats", action="store_true", help="skip recomputing statistics")
    validate.set_defaults(func=cmd_dataset_validate)

    record = sub.add_parser(
        "record-demo",
        help="run one DexSuite instruction and record its state/action trajectory as a LeRobot v3 dataset",
    )
    record.add_argument("--out", required=True, help="new dataset root directory")
    record.add_argument("--instruction", required=True)
    record.add_argument("--env", default="reach")
    record.add_argument("--manipulator", default="franka")
    record.add_argument("--gripper", default="robotiq")
    record.add_argument("--mode", choices=["auto", "offline", "deepseek"], default="auto")
    record.add_argument("--model", default="", help="optional action expert checkpoint")
    record.add_argument("--camera-size", type=int, default=160)
    record.add_argument("--seed", type=int, default=0)
    record.add_argument("--fps", type=int, default=20)
    record.add_argument("--max-ticks", type=int, default=4000)
    record.add_argument("--overwrite", action="store_true")
    record.set_defaults(func=cmd_record_demo)

    robodojo_parser = sub.add_parser(
        "robodojo",
        help="RoboDojo / XR Harness protocol overview, strict gap audit and episode-result scoring",
    )
    robodojo_sub = robodojo_parser.add_subparsers(dest="robodojo_command", required=True)

    rd_protocol = robodojo_sub.add_parser("protocol", help="show the 42-task catalog and 252/6300 episode schedules")
    rd_protocol.add_argument("--rules", default=None, help="override RoboDojo public rules JSON")
    rd_protocol.set_defaults(func=cmd_robodojo)

    rd_audit = robodojo_sub.add_parser("audit", help="strict, evidence-backed RoboDojo readiness/gap audit")
    rd_audit.add_argument("--rules", default=None, help="override RoboDojo public rules JSON")
    rd_audit.add_argument("--out", default=None, help="write the audit JSON to this path")
    rd_audit.set_defaults(func=cmd_robodojo)

    rd_score = robodojo_sub.add_parser(
        "score", help="strictly validate a complete result JSON and compute SR / partial Score"
    )
    rd_score.add_argument("results", help="JSON list or {'episodes': [...]} of per-episode results")
    rd_score.add_argument(
        "--profile",
        choices=["xr_harness_252", "official_full_6300"],
        default="xr_harness_252",
    )
    rd_score.add_argument("--rules", default=None, help="override RoboDojo public rules JSON")
    rd_score.add_argument("--out", default=None, help="write the aggregated summary JSON here")
    rd_score.set_defaults(func=cmd_robodojo)

    video = sub.add_parser(
        "video-compress",
        help="A/B compare original full-frame encoding with Astra paired-SSIM visual-token compression",
    )
    video.add_argument(
        "--strategy",
        choices=["compare", "original", "astra"],
        default="compare",
        help="compare both strategies (default), or report just one",
    )
    video.add_argument(
        "--clip",
        choices=["static-gray", "moving-square", "aligned-block", "offset-block"],
        default="static-gray",
        help="built-in synthetic clip when --frames is not given",
    )
    video.add_argument(
        "--frames",
        default=None,
        help="optional .npy/.npz RGB uint8 frame stack NxHxWx3; overrides --clip",
    )
    video.add_argument("--compression", type=float, default=0.05, help="Astra SSIM dissimilarity threshold")
    video.add_argument("--out", default=None, help="write the comparison/evaluation JSON to this path")
    video.set_defaults(func=cmd_video_compress)

    return parser


def main(argv: Optional[list[str]] = None) -> int:
    # DexSuite prints emoji; keep legacy Windows consoles from crashing before
    # a command's own logging setup runs.
    for stream in (sys.stdout, sys.stderr):
        encoding = str(getattr(stream, "encoding", "") or "").lower().replace("-", "")
        if encoding and encoding != "utf8":
            try:
                stream.reconfigure(errors="replace")
            except Exception:
                pass
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
