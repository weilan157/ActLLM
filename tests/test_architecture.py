"""Architecture guardrails: layer boundaries, lightweight imports and facades."""

from __future__ import annotations

import ast
import os
import subprocess
import sys
from pathlib import Path

import pytest

pytestmark = pytest.mark.unit

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src" / "llm_robot"


def _run_python(code: str) -> subprocess.CompletedProcess[str]:
    env = os.environ.copy()
    env["PYTHONUTF8"] = "1"
    env.setdefault("QT_QPA_PLATFORM", "offscreen")
    return subprocess.run(
        [sys.executable, "-c", code],
        cwd=ROOT,
        env=env,
        capture_output=True,
        text=True,
        timeout=120,
    )


@pytest.mark.parametrize(
    ("module", "forbidden"),
    [
        ("llm_robot.demo", ["torch", "PySide6", "dexsuite", "genesis"]),
        ("llm_robot.actions.types", ["torch", "PySide6", "dexsuite", "genesis"]),
        ("llm_robot.models", ["torch", "PySide6", "dexsuite", "genesis"]),
        ("llm_robot.models.action_policies", ["PySide6", "dexsuite", "genesis"]),
        ("llm_robot.agent", ["torch", "PySide6", "dexsuite", "genesis", "llm_robot.demo"]),
        ("llm_robot.agent.session", ["torch", "PySide6", "dexsuite", "genesis", "llm_robot.demo"]),
        ("llm_robot.simulation", ["torch", "PySide6", "dexsuite", "genesis"]),
        ("llm_robot.simulation.dexsuite.catalog", ["torch", "PySide6", "dexsuite", "genesis"]),
        ("llm_robot.ui.window", ["torch", "dexsuite", "genesis"]),
        ("llm_robot.datasets.lerobot", ["torch", "PySide6", "dexsuite", "genesis"]),
        ("llm_robot.cli", ["torch", "PySide6", "dexsuite", "genesis"]),
        ("llm_robot.vision", ["torch", "PySide6", "dexsuite", "genesis"]),
        ("llm_robot.perception", ["torch", "PySide6", "dexsuite", "genesis", "llm_robot.simulation"]),
        ("llm_robot.core.robot_backend", ["torch", "PySide6", "dexsuite", "genesis"]),
        # The safety layer is System 0: deterministic, never a model call and
        # never a simulator import.
        ("llm_robot.safety", ["torch", "PySide6", "dexsuite", "genesis"]),
        ("llm_robot.agent.skill_memory", ["torch", "PySide6", "dexsuite", "genesis"]),
        # XR-Harness-style System-1 runtime: capabilities / Watcher / Monitor /
        # Scene Memory are pure data + NumPy, never model or simulator imports.
        ("llm_robot.runtime", ["torch", "PySide6", "dexsuite", "genesis"]),
        ("llm_robot.runtime.capabilities", ["torch", "PySide6", "dexsuite", "genesis"]),
        ("llm_robot.runtime.verifier", ["torch", "PySide6", "dexsuite", "genesis"]),
        ("llm_robot.runtime.monitor", ["torch", "PySide6", "dexsuite", "genesis"]),
        ("llm_robot.runtime.scene_memory", ["torch", "PySide6", "dexsuite", "genesis"]),
        # The alignment-gate decision layer is pure logic (NumPy + safety
        # types), split out of the executor's 340-line gate method.
        ("llm_robot.runtime.alignment", ["torch", "PySide6", "dexsuite", "genesis"]),
        # Motion policies are pure NumPy proposal types (no torch/simulator);
        # the executor imports the concrete policies lazily when building one.
        ("llm_robot.motion_policy.base", ["torch", "PySide6", "dexsuite", "genesis"]),
        ("llm_robot.agent.depth_grounding", ["torch", "PySide6", "dexsuite", "genesis"]),
    ],
)
def test_lightweight_import_boundaries(module: str, forbidden: list[str]) -> None:
    """Importing a facade/type/UI module must not bootstrap heavy runtimes."""
    code = (
        f"import {module}, sys\n"
        f"bad = [name for name in {forbidden!r} if name in sys.modules]\n"
        "assert not bad, f'forbidden imports for %s: {bad}' % " + repr(module) + "\n"
        "print('OK')\n"
    )
    result = _run_python(code)
    assert result.returncode == 0, (
        f"import guard failed for {module}:\nSTDOUT:\n{result.stdout}\nSTDERR:\n{result.stderr}"
    )
    assert "OK" in result.stdout


def _direct_imports(path: Path) -> list[tuple[int, str]]:
    tree = ast.parse(path.read_text(encoding="utf-8-sig"))
    found: list[tuple[int, str]] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom):
            prefix = "." * int(node.level)
            module = node.module or ""
            found.append((node.lineno, prefix + module))
        elif isinstance(node, ast.Import):
            for alias in node.names:
                found.append((node.lineno, alias.name))
    return found


def test_model_layer_has_no_simulator_dependency() -> None:
    for path in (SRC / "models").glob("*.py"):
        name = path.name
        imports = _direct_imports(path)
        offending = [
            (line, mod)
            for line, mod in imports
            if mod.startswith("..simulation")
            or mod.startswith("..demo")
            or mod.startswith("..ui")
            or mod.startswith("..agent")
            or (
                mod == "torch"
                and name not in {"action_expert.py", "action_policies.py"}
            )
        ]
        assert not offending, f"{name} has forbidden model->outer imports: {offending}"
    # Training-data generation is owned by the simulation layer.
    assert "simulation" not in (SRC / "models" / "action_expert.py").read_text(encoding="utf-8-sig")


def test_simulation_layer_does_not_depend_on_agent_or_ui() -> None:
    for path in (SRC / "simulation").rglob("*.py"):
        imports = _direct_imports(path)
        offending = [
            (line, mod)
            for line, mod in imports
            if mod.startswith("..agent")
            or mod.startswith("..demo")
            or mod.startswith("..models")
            or mod.startswith("..ui")
            or mod in {"PySide6", "pyside6", "httpx"}
        ]
        assert not offending, f"{path.relative_to(SRC)} has forbidden simulation imports: {offending}"


def test_ui_window_does_not_own_simulation_or_http() -> None:
    source = (SRC / "ui" / "window.py").read_text(encoding="utf-8-sig")
    for forbidden in (
        "import torch",
        "import httpx",
        "import dexsuite",
        "import genesis",
        "DemoController",
        "FlowActionExpert",
        ".step(",
        "capture_images(",
    ):
        assert forbidden not in source, f"UI window must not contain {forbidden!r}"
    # The only DexSuite import in the view layer is the dependency-free catalog.
    assert "simulation.dexsuite.catalog" in source


def test_legacy_facades_reexport_identical_objects() -> None:
    from llm_robot.actions import flow_expert as old_flow
    from llm_robot.agent import executor
    from llm_robot.agent import orchestrator
    from llm_robot.agent import schemas
    from llm_robot.demo import controller as old_controller
    from llm_robot.demo import dexsuite_env as old_env
    from llm_robot.demo import planner as old_planner
    from llm_robot.demo import runner as old_runner
    from llm_robot.models import action_expert
    from llm_robot.robot import sim_arm as old_plantar
    from llm_robot.simulation import planar_arm
    from llm_robot.simulation.dexsuite import adapter, bootstrap

    assert old_planner.DemoPlan is schemas.DemoPlan
    assert old_planner.DemoPlanStep is schemas.DemoPlanStep
    assert old_planner.FeedbackDecision is schemas.FeedbackDecision
    assert old_planner.DexSuitePlanner is not None
    assert old_planner._find_targets_in_order is not None
    assert old_runner.ActionChunkRunner is executor.ActionChunkRunner
    assert old_runner._phase_plan is executor._phase_plan
    assert old_runner._SkillOutcome is executor._SkillOutcome
    assert old_controller.DemoController is orchestrator.DemoController
    assert old_controller.DemoRun is orchestrator.DemoRun
    assert old_controller.build_demo_expert is orchestrator.build_demo_expert
    assert old_env.DexSuiteSim is adapter.DexSuiteSim
    assert old_env.DexSuiteObservation is adapter.DexSuiteObservation
    assert old_env.import_dexsuite is bootstrap.import_dexsuite
    assert old_flow.FlowActionExpert is action_expert.FlowActionExpert
    assert old_flow._baseline_chunks is action_expert._baseline_chunks
    assert old_flow.generate_reach_dataset is not None
    assert old_plantar.SimArm is planar_arm.SimArm
