"""Boundary and compatibility tests for the modular agent planning layer.

These tests lock the split of ``demo/planner.py`` into ``llm_robot.agent.*``:
the old module path stays a same-object re-export shim, agent modules never
import the demo package (or heavy simulation dependencies), and the pure
planning/target/prompt/parser helpers keep their behaviour.
"""

from __future__ import annotations

import ast
import hashlib
import inspect
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

pytestmark = pytest.mark.unit

from llm_robot.agent import (
    deepseek_planner,
    llm,
    parsers,
    policies,
    prompts,
    real_parser,
    real_prompts,
    rule_planner,
    schemas,
    supervisor,
    targets,
    validation,
)
from llm_robot.agent.deepseek_planner import DexSuitePlanner
from llm_robot.agent.rule_planner import RuleBasedDexSuitePlanner
from llm_robot.agent.schemas import DemoPlan, DemoPlanStep, FeedbackDecision

ROOT = Path(__file__).resolve().parents[1]
AGENT_DIR = ROOT / "src" / "llm_robot" / "agent"

_AGENT_MODULES = {
    "schemas": schemas,
    "targets": targets,
    "policies": policies,
    "prompts": prompts,
    "real_prompts": real_prompts,
    "real_parser": real_parser,
    "validation": validation,
    "parsers": parsers,
    "rule_planner": rule_planner,
    "llm": llm,
    "supervisor": supervisor,
    "deepseek_planner": deepseek_planner,
}

# (canonical module, attribute name) pairs that must be re-exported unchanged
# from ``llm_robot.demo.planner``.
_SHIM_OBJECTS = [
    ("schemas", "DemoPlanStep"),
    ("schemas", "DemoPlan"),
    ("schemas", "FeedbackDecision"),
    ("schemas", "ALLOWED_STEP_TYPES"),
    ("schemas", "MAX_PLAN_STEPS"),
    ("targets", "TARGET_ALIASES"),
    ("targets", "GENERIC_TARGET_WORDS"),
    ("targets", "COLOR_LABELS_ZH"),
    ("targets", "COLOR_TARGET_HINTS"),
    ("targets", "COLOR_WORDS"),
    ("targets", "_position_targets"),
    ("targets", "COORD_RE"),
    ("targets", "_resolve_target_name"),
    ("targets", "_find_target"),
    ("targets", "_find_targets_in_order"),
    ("targets", "_find_pick_and_place_targets"),
    ("targets", "_color_name_map"),
    ("policies", "BESIDE_WORDS"),
    ("policies", "BESIDE_OFFSET_M"),
    ("policies", "_beside_offset"),
    ("policies", "_apply_beside_offsets"),
    ("policies", "_enforce_grasp_target"),
    ("prompts", "DEXSUITE_SYSTEM_PROMPT"),
    ("prompts", "DEXSUITE_FEEDBACK_SUFFIX"),
    ("prompts", "DEXSUITE_VERIFY_SUFFIX"),
    ("prompts", "_available_targets_text"),
    ("prompts", "_history_messages"),
    ("prompts", "build_plan_prompt"),
    ("prompts", "build_feedback_prompt"),
    ("prompts", "build_verify_prompt"),
    ("prompts", "_format_state_feedback"),
    ("validation", "_validate_steps"),
    ("parsers", "_extract_json_object"),
    ("parsers", "parse_plan_response"),
    ("parsers", "parse_feedback_response"),
    ("parsers", "parse_verify_response"),
    ("rule_planner", "RuleBasedDexSuitePlanner"),
    ("deepseek_planner", "DexSuitePlanner"),
    ("deepseek_planner", "plan_dexsuite_instruction"),
]

# Every name that existed at module level in the pre-split planner.py
# (excluding the ``__future__`` pseudo-name).  The shim must not lose any.
_ORIGINAL_TOP_LEVEL_NAMES = [
    "json", "re", "dataclass", "field", "Any", "Callable", "Optional", "Sequence",
    "np", "DeepSeekClient", "LLMSettings",
    "DEXSUITE_SYSTEM_PROMPT", "DEXSUITE_FEEDBACK_SUFFIX", "DEXSUITE_VERIFY_SUFFIX",
    "DemoPlanStep", "DemoPlan", "FeedbackDecision", "ALLOWED_STEP_TYPES",
    "MAX_PLAN_STEPS", "TARGET_ALIASES", "GENERIC_TARGET_WORDS", "COLOR_LABELS_ZH",
    "COLOR_TARGET_HINTS", "COLOR_WORDS", "_position_targets", "BESIDE_WORDS",
    "BESIDE_OFFSET_M", "_beside_offset", "_apply_beside_offsets",
    "_enforce_grasp_target", "_color_name_map", "COORD_RE", "_resolve_target_name",
    "_find_target", "_find_targets_in_order", "_find_pick_and_place_targets",
    "_available_targets_text", "_history_messages", "build_plan_prompt",
    "_extract_json_object", "_validate_steps", "parse_plan_response",
    "build_feedback_prompt", "build_verify_prompt", "_format_state_feedback",
    "parse_feedback_response", "parse_verify_response", "DexSuitePlanner",
    "RuleBasedDexSuitePlanner", "plan_dexsuite_instruction",
]

_EXPECTED_DEMO_ALL = [
    "DexSuiteSim", "DexSuiteObservation", "DexSuiteIKError", "DexSuiteImportError",
    "SINGLE_ARM_ENVS", "list_environments", "list_manipulators", "list_grippers",
    "grippers_for", "DemoPlan", "DemoPlanStep", "FeedbackDecision", "DexSuitePlanner",
    "RuleBasedDexSuitePlanner", "build_plan_prompt", "build_feedback_prompt",
    "parse_plan_response", "parse_feedback_response", "plan_dexsuite_instruction",
    "DemoController", "DemoEvent", "DemoRun", "build_demo_expert", "ActionChunkRunner",
]

_PROMPT_SHA256 = {
    "DEXSUITE_SYSTEM_PROMPT": "9ca0ed6aabf8a3a2df28c13ca567cbc60b6efe3da65782a701911a7709800a4f",
    "DEXSUITE_FEEDBACK_SUFFIX": "964f06b96065c8e21aead78e491fad594cb7156482e81b0ef9deca6266c634d3",
    "DEXSUITE_VERIFY_SUFFIX": "1e169d6e4ef569137cdc2df33e4f610e3952318b0429341986b113f408519b72",
}

# * = keyword-only parameter.  These are the pre-split signatures and must not
# drift while modules are moved.
_EXPECTED_SIGNATURES = {
    "DexSuitePlanner.__init__": ["self", "llm_settings", "use_deepseek", "fallback", "supervisor_settings", "client_factory"],
    "DexSuitePlanner.plan": ["self", "instruction", "*env_name", "*tcp", "*workspace_min", "*workspace_max", "*targets", "*target_colors", "*target_graspable", "*target_sizes", "*history"],
    "DexSuitePlanner.rule_plan": ["self", "instruction", "*env_name", "*tcp", "*workspace_min", "*workspace_max", "*targets", "*target_colors", "*target_graspable"],
    "DexSuitePlanner.decide_from_feedback": ["self", "instruction", "*last_step", "*last_success", "*last_reason", "*env_name", "*tcp", "*workspace_min", "*workspace_max", "*targets", "*target_colors", "*target_graspable", "*objects", "*gripper", "*task_success", "*replan_index", "*place_target", "*target_sizes"],
    "DexSuitePlanner.verify_completion": ["self", "instruction", "*trace", "*env_name", "*tcp", "*workspace_min", "*workspace_max", "*targets", "*target_colors", "*target_graspable", "*target_sizes", "*objects", "*gripper", "*task_success", "*place_target"],
    "DexSuitePlanner._rule_feedback": ["self", "instruction", "*last_step", "*last_success", "*last_reason", "*targets", "*target_graspable", "*replan_index"],
    "RuleBasedDexSuitePlanner.plan": ["self", "instruction", "*env_name", "*tcp", "*workspace_min", "*workspace_max", "*targets", "*target_colors", "*target_graspable"],
    "RuleBasedDexSuitePlanner.decide_from_feedback": ["self", "instruction", "*last_step", "*last_success", "*last_reason", "*targets", "*target_graspable", "*replan_index", "*place_target"],
    "RuleBasedDexSuitePlanner.verify_completion": ["self", "args", "kwargs"],
    "RuleBasedDexSuitePlanner.describe": ["self"],
    "build_plan_prompt": ["instruction", "*env_name", "*tcp", "*workspace_min", "*workspace_max", "*targets", "*target_colors", "*target_graspable", "*target_sizes", "*history"],
    "build_feedback_prompt": ["instruction", "*env_name", "*tcp", "*workspace_min", "*workspace_max", "*targets", "*target_colors", "*target_graspable", "*target_sizes", "*state"],
    "build_verify_prompt": ["instruction", "*env_name", "*tcp", "*workspace_min", "*workspace_max", "*targets", "*target_colors", "*target_graspable", "*target_sizes", "*state", "*trace"],
    "parse_plan_response": ["raw", "*workspace_min", "*workspace_max", "*targets", "*latency_ms", "*source", "*target_colors", "*target_graspable"],
    "parse_feedback_response": ["raw", "*workspace_min", "*workspace_max", "*targets", "*latency_ms", "*source", "*target_colors", "*target_graspable"],
    "parse_verify_response": ["raw", "*workspace_min", "*workspace_max", "*targets", "*latency_ms", "*source", "*target_colors", "*target_graspable", "*model"],
    "_validate_steps": ["steps", "*workspace_min", "*workspace_max", "*targets", "*color_map", "*target_graspable"],
    "_enforce_grasp_target": ["plan", "instruction", "targets", "target_graspable", "color_map"],
    "_find_targets_in_order": ["text", "targets", "color_map"],
    "plan_dexsuite_instruction": ["instruction", "*env_name", "*tcp", "*workspace_min", "*workspace_max", "*targets", "*target_colors", "*target_graspable", "*target_sizes", "*history", "*llm_settings", "*use_deepseek"],
}


def _bounds() -> tuple[np.ndarray, np.ndarray]:
    return np.array([0.15, -0.50, -0.10]), np.array([0.65, 0.50, 0.60])


def _targets() -> dict[str, np.ndarray]:
    return {
        "cube_pos": np.array([0.40, 0.00, 0.02]),
        "goal_pos": np.array([0.50, 0.25, 0.01]),
    }


def _plan_kwargs(instruction: str, **overrides) -> dict:
    lo, hi = _bounds()
    kwargs = {
        "instruction": instruction,
        "env_name": "pick_place",
        "tcp": np.array([0.3, 0.0, 0.4]),
        "workspace_min": lo,
        "workspace_max": hi,
        "targets": _targets(),
    }
    kwargs.update(overrides)
    return kwargs


def _resolve(name: str):
    obj = __import__("llm_robot.demo.planner", fromlist=["*"])
    for part in name.split("."):
        obj = getattr(obj, part)
    return obj


# ---------------------------------------------------------------------------
# 1. Compatibility shim: old import path, same objects, same signatures.
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(("module_name", "attr"), _SHIM_OBJECTS)
def test_planner_shim_reexports_same_objects(module_name: str, attr: str) -> None:
    from llm_robot.demo import planner as shim

    assert getattr(shim, attr) is getattr(_AGENT_MODULES[module_name], attr), (
        f"demo.planner.{attr} must be the canonical {module_name}.{attr} object"
    )


def test_planner_shim_keeps_all_original_top_level_names() -> None:
    from llm_robot.demo import planner as shim

    missing = [name for name in _ORIGINAL_TOP_LEVEL_NAMES if not hasattr(shim, name)]
    assert missing == []


def test_demo_package_exports_are_unchanged() -> None:
    import llm_robot.demo as demo

    assert demo.__all__ == _EXPECTED_DEMO_ALL
    missing = [name for name in _EXPECTED_DEMO_ALL if not hasattr(demo, name)]
    assert missing == []


def test_old_path_signatures_are_preserved() -> None:
    for label, expected in _EXPECTED_SIGNATURES.items():
        fn = _resolve(label)
        actual = []
        for name, param in inspect.signature(fn).parameters.items():
            prefix = "*" if param.kind is inspect.Parameter.KEYWORD_ONLY else ""
            actual.append(prefix + name)
        assert actual == expected, f"{label}: {actual} != {expected}"


def test_old_path_signature_defaults_are_preserved() -> None:
    planner_cls = _resolve("DexSuitePlanner")
    init_params = inspect.signature(planner_cls.__init__).parameters
    assert init_params["use_deepseek"].default is True
    assert init_params["llm_settings"].default is None
    plan_params = inspect.signature(planner_cls.plan).parameters
    for name in ("target_colors", "target_graspable", "target_sizes", "history"):
        assert plan_params[name].default is None
    feedback_params = inspect.signature(planner_cls.decide_from_feedback).parameters
    assert feedback_params["last_success"].default is True
    assert feedback_params["last_reason"].default == ""
    assert feedback_params["gripper"].default == 0.0
    assert feedback_params["replan_index"].default == 0
    assert feedback_params["task_success"].default is False
    parse_params = inspect.signature(_resolve("parse_plan_response")).parameters
    assert parse_params["latency_ms"].default == 0.0
    assert parse_params["source"].default == "deepseek"
    assert inspect.signature(_resolve("parse_verify_response")).parameters["model"].default == ""
    wrapper_params = inspect.signature(_resolve("plan_dexsuite_instruction")).parameters
    assert wrapper_params["use_deepseek"].default is True


# ---------------------------------------------------------------------------
# 2. Import boundaries: agent must stay demo/torch/genesis-free.
# ---------------------------------------------------------------------------


def _absolute_import(node: ast.ImportFrom, package: str) -> str:
    if node.level == 0:
        return node.module or ""
    parts = package.split(".")
    base = parts[: len(parts) - (node.level - 1)]
    module = node.module or ""
    return ".".join(base + ([module] if module else []))


def _agent_imports() -> tuple[dict[str, set[str]], list[tuple[str, str]]]:
    """Return {module_stem: internal_edges} and all (file, absolute_import).

    Only the planner-layer modules owned by this task are scanned; sibling
    modules added to ``agent/`` by parallel work (e.g. ``session.py``) have
    their own boundaries and are intentionally out of scope here.
    """
    owned = set(_AGENT_MODULES) | {"__init__"}
    graph: dict[str, set[str]] = {}
    every: list[tuple[str, str]] = []
    for path in sorted(AGENT_DIR.glob("*.py")):
        stem = path.stem
        if stem not in owned:
            continue
        graph.setdefault(stem, set())
        package = "llm_robot.agent"
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    every.append((path.name, alias.name))
            elif isinstance(node, ast.ImportFrom):
                absolute = _absolute_import(node, package)
                every.append((path.name, absolute))
                if absolute.startswith("llm_robot.agent."):
                    target_stem = absolute[len("llm_robot.agent."):].split(".")[0]
                    if target_stem and target_stem != stem:
                        graph[stem].add(target_stem)
    return graph, every


def test_agent_modules_do_not_import_demo_or_heavy_simulation_stack() -> None:
    graph, imports = _agent_imports()
    forbidden_prefixes = (
        "torch",
        "PySide6",
        "genesis",
        "dexsuite",
        "llm_robot.demo",
        "llm_robot.actions",
        "llm_robot.execution",
        "llm_robot.robot",
    )
    bad = [
        (filename, module)
        for filename, module in imports
        if any(module == prefix or module.startswith(prefix + ".") for prefix in forbidden_prefixes)
    ]
    assert bad == [], f"agent layer must not import demo/heavy deps: {bad}"
    assert all(stem != "demo" for edges in graph.values() for stem in edges)


def test_agent_import_graph_follows_the_intended_dependency_direction() -> None:
    graph, _ = _agent_imports()
    allowed_internal = {
        "schemas": set(),
        "targets": set(),
        "policies": {"schemas", "targets"},
        "prompts": set(),
        "validation": {"schemas", "targets"},
        "parsers": {"schemas", "validation"},
        "rule_planner": {"schemas", "targets", "policies"},
        "llm": set(),
        "supervisor": {"llm", "parsers", "prompts", "schemas", "targets", "rule_planner"},
        "real_prompts": set(),
        # Depth-aware pixel grounding is a leaf helper (numpy only) used by
        # the parser to prefer measured depth over the planar assumption.
        "depth_grounding": set(),
        "real_parser": {"parsers", "schemas", "depth_grounding"},
        "deepseek_planner": {
            "llm", "parsers", "policies", "prompts", "rule_planner",
            "schemas", "supervisor", "targets", "real_parser", "real_prompts",
        },
    }
    for stem, edges in graph.items():
        if stem == "__init__":
            continue
        assert stem in allowed_internal, f"new agent module {stem!r} is not in the boundary map"
        unexpected = edges - allowed_internal[stem]
        assert unexpected == set(), f"{stem} has forbidden agent imports: {unexpected}"

    # No cycles among agent modules.
    visiting: set[str] = set()
    visited: set[str] = set()

    def visit(node: str) -> None:
        assert node not in visiting, f"import cycle through {node}"
        if node in visited:
            return
        visiting.add(node)
        for child in graph.get(node, set()):
            visit(child)
        visiting.remove(node)
        visited.add(node)

    for stem in graph:
        visit(stem)


def test_importing_agent_package_does_not_load_torch_or_demo() -> None:
    probe = (
        "import sys\n"
        "import llm_robot.agent as agent\n"
        "assert 'torch' not in sys.modules, 'torch imported by llm_robot.agent'\n"
        "assert 'llm_robot.demo' not in sys.modules, 'demo imported by llm_robot.agent'\n"
        "assert not any(m == 'genesis' or m.startswith('genesis.') for m in sys.modules)\n"
        "import llm_robot.agent.schemas as schemas\n"
        "import llm_robot.agent.deepseek_planner as dp\n"
        "assert 'torch' not in sys.modules\n"
        "assert 'llm_robot.demo' not in sys.modules\n"
        "print('clean-import')\n"
    )
    env = os.environ.copy()
    src = str(ROOT / "src")
    env["PYTHONPATH"] = src + os.pathsep + env.get("PYTHONPATH", "")
    proc = subprocess.run(
        [sys.executable, "-c", probe],
        cwd=str(ROOT),
        env=env,
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert proc.returncode == 0, proc.stderr
    assert "clean-import" in proc.stdout


# ---------------------------------------------------------------------------
# 3. Prompt text is byte-identical after the split.
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(("name", "digest"), _PROMPT_SHA256.items())
def test_prompt_constants_are_byte_identical(name: str, digest: str) -> None:
    value = getattr(prompts, name)
    assert hashlib.sha256(value.encode("utf-8")).hexdigest() == digest


# ---------------------------------------------------------------------------
# 4. Pure target/policy/validation/parser/prompt helpers.
# ---------------------------------------------------------------------------


def test_target_resolution_stays_ordered_and_colour_aware() -> None:
    targets_map = _targets()
    colors = {"cube_pos": "white", "goal_pos": "red"}
    assert targets._find_targets_in_order("把白色方块放到红色小球左边", targets_map, colors) == [
        "cube_pos",
        "goal_pos",
    ]
    assert targets._find_targets_in_order("抓住红色小球到空中", targets_map, colors) == ["goal_pos"]
    assert targets._find_targets_in_order("把东西搬到那边", targets_map, colors) == []


def test_position_targets_drops_quaternions_and_bad_shapes() -> None:
    filtered = targets._position_targets(
        {
            "cube_pos": np.array([0.4, 0.0, 0.02]),
            "cube_quat": np.array([1.0, 0.0, 0.0, 0.0]),
            "bad": np.array([1.0, 2.0]),
        }
    )
    assert set(filtered) == {"cube_pos"}


def test_validate_steps_clamps_and_rejects_fixed_marker_pick() -> None:
    lo, hi = _bounds()
    targets_map = _targets()
    raw = json.dumps(
        {
            "text": "move and grip",
            "steps": [
                {"type": "move", "params": {"x": 9.0, "y": 0.1, "z": 0.3}},
                {"type": "move", "params": {"relative": True, "dx": 9.0, "dy": 0.0, "dz": 0.0}},
                {"type": "grip", "params": {"value": 3.0}},
            ],
        }
    )
    plan = parsers.parse_plan_response(
        raw, workspace_min=lo, workspace_max=hi, targets=targets_map, latency_ms=5.0
    )
    assert plan.source == "deepseek"
    assert plan.latency_ms == 5.0
    assert plan.steps[0].params == {"x": float(hi[0]), "y": 0.1, "z": 0.3}
    assert plan.steps[1].params == {"relative": True, "dx": 0.6, "dy": 0.0, "dz": 0.0}
    assert plan.steps[2].params["value"] == 1.0

    with pytest.raises(ValueError):
        parsers.parse_plan_response(
            json.dumps({"steps": [{"type": "pick", "params": {"target": "target_pos"}}]}),
            workspace_min=lo,
            workspace_max=hi,
            targets={"target_pos": np.array([0.5, 0.0, 0.16])},
            target_graspable={"target_pos": False},
        )
    with pytest.raises(ValueError):
        parsers.parse_plan_response(
            json.dumps({"steps": [{"type": "launch", "params": {}}]}),
            workspace_min=lo,
            workspace_max=hi,
            targets=targets_map,
        )


def test_json_extraction_and_verify_alignment_parsing() -> None:
    assert parsers._extract_json_object("```json\n{\"a\": 1}\n```") == {"a": 1}
    assert parsers._extract_json_object("prefix {\"a\": 1} suffix") == {"a": 1}
    with pytest.raises(ValueError):
        parsers._extract_json_object("no json here")

    lo, hi = _bounds()
    decision = parsers.parse_verify_response(
        json.dumps({"aligned": True, "success": False, "reason": "ok", "steps": []}),
        workspace_min=lo,
        workspace_max=hi,
        targets=_targets(),
        model="deepseek-reasoner",
    )
    assert decision.success is True
    assert decision.model == "deepseek-reasoner"
    assert decision.reason == "ok"

    feedback = parsers.parse_feedback_response(
        json.dumps(
            {
                "success": False,
                "reason": "cube is still on the table",
                "steps": [
                    {"type": "move", "params": {"relative": True, "dx": 0.0, "dy": 0.0, "dz": -0.02}}
                ],
            }
        ),
        workspace_min=lo,
        workspace_max=hi,
        targets=_targets(),
    )
    assert feedback.success is False
    assert feedback.steps[0].params["relative"] is True


def test_prompt_builders_keep_roles_history_and_state_summary() -> None:
    lo, hi = _bounds()
    history = [
        {"role": "user", "content": "Instruction: pick the cube"},
        {"role": "assistant", "content": '{"text": "pick cube", "steps": []}'},
    ]
    messages = prompts.build_plan_prompt(
        "now move it higher",
        env_name="pick_place",
        tcp=np.array([0.3, 0.0, 0.4]),
        workspace_min=lo,
        workspace_max=hi,
        targets=_targets(),
        history=history,
    )
    assert [m["role"] for m in messages] == ["system", "user", "assistant", "user"]
    assert "pick_place" in messages[0]["content"]
    assert "cube_pos" in messages[0]["content"]
    assert "now move it higher" in messages[-1]["content"]

    feedback_messages = prompts.build_feedback_prompt(
        "place the cube beside the goal",
        env_name="pick_place",
        tcp=np.array([0.577, 0.358, 0.13]),
        workspace_min=lo,
        workspace_max=hi,
        targets=_targets(),
        target_graspable={"cube_pos": True, "goal_pos": False},
        state={
            "last_step": {"type": "place", "params": {"target": "goal_pos"}},
            "last_success": True,
            "tcp": [0.577, 0.358, 0.13],
            "gripper": 0.0,
            "targets": {"cube_pos": [0.574, 0.350, 0.019], "goal_pos": [0.637, 0.358, 0.01]},
            "objects": [[0.574, 0.350, 0.019]],
            "task_success": False,
            "place_target": [0.577, 0.358, 0.01],
        },
    )
    text = feedback_messages[-1]["content"]
    assert "State feedback" in text
    assert "intended place target (offset applied): (0.577, 0.358, 0.010)" in text
    assert "nearest movable object to that point (xy): 0.009 m" in text
    assert "reply success=true even when" in feedback_messages[0]["content"]


def test_policies_apply_beside_offset_and_refuse_fixed_marker_substitution() -> None:
    plan = DemoPlan(
        text="pick the nearest graspable cube",
        steps=[DemoPlanStep(type="pick", params={"target": "cube_pos"})],
        source="deepseek",
    )
    refused = policies._enforce_grasp_target(
        plan,
        "抓住红色小球到空中",
        _targets(),
        {"cube_pos": True, "goal_pos": False},
        {"cube_pos": "white", "goal_pos": "red"},
    )
    assert [step.type for step in refused.steps] == ["stop"]
    assert "goal_pos" in refused.text and "固定标记" in refused.text
    assert "cube_pos" in refused.error

    beside = DemoPlan(
        text="place beside",
        steps=[
            DemoPlanStep(
                type="place", params={"target": "goal_pos", "offset": [-0.06, 0.0, 0.0]}
            )
        ],
    )
    unchanged = policies._apply_beside_offsets(beside, "place it beside the goal", _targets())
    assert unchanged is beside
    assert unchanged.steps[0].params["offset"] == [-0.06, 0.0, 0.0]

    plain = DemoPlan(text="place", steps=[DemoPlanStep(type="place", params={"target": "goal_pos"})])
    out = policies._apply_beside_offsets(plain, "place it beside the goal", _targets())
    assert out is plain
    offset = out.steps[0].params["offset"]
    assert len(offset) == 3
    assert 0.03 <= float(np.linalg.norm(np.asarray(offset)[:2])) <= 0.1


def test_rule_planner_and_feedback_are_unchanged() -> None:
    planner = RuleBasedDexSuitePlanner()
    plan = planner.plan(
        "pick the cube and place it at the goal",
        env_name="pick_place",
        tcp=np.array([0.3, 0.0, 0.4]),
        workspace_min=_bounds()[0],
        workspace_max=_bounds()[1],
        targets=_targets(),
    )
    assert [step.type for step in plan.steps] == ["pick", "place"]
    assert plan.steps[0].params["target"] == "cube_pos"
    assert plan.steps[1].params["target"] == "goal_pos"
    assert plan.source == "rules"

    pick = DemoPlanStep(type="pick", params={"target": "cube_pos"})
    retry = planner.decide_from_feedback(
        "pick the cube",
        last_step=pick,
        last_success=False,
        last_reason="grasp not acquired",
        targets=_targets(),
        target_graspable={"cube_pos": True, "goal_pos": False},
        replan_index=0,
    )
    assert [step.type for step in retry.steps] == ["pick"]
    assert retry.success is False

    marker = planner.decide_from_feedback(
        "grab the red ball",
        last_step=DemoPlanStep(type="pick", params={"target": "goal_pos"}),
        last_success=False,
        targets=_targets(),
        target_graspable={"cube_pos": True, "goal_pos": False},
        replan_index=0,
    )
    assert marker.steps == []
    assert "fixed marker" in marker.reason

    assert planner.verify_completion().success is True
    assert planner.describe()


# ---------------------------------------------------------------------------
# 5. LLMStage / supervisor / DexSuitePlanner facade behaviour.
# ---------------------------------------------------------------------------


def test_llm_stage_owns_tier_settings_and_timed_json_call() -> None:
    from llm_robot.config import LLMSettings

    settings = LLMSettings(
        api_key="test-key",
        model="deepseek-flash",
        thinking=True,
        supervisor_thinking=False,
    )
    seen: list = []

    class _Client:
        def __init__(self, client_settings) -> None:
            self.settings = client_settings
            seen.append(("init", client_settings))

        def complete(self, messages, json_mode: bool = False) -> str:
            seen.append(("complete", messages, json_mode))
            return '{"ok": true}'

        def close(self) -> None:  # pragma: no cover - caller closes
            seen.append(("close",))

    stage = llm.LLMStage(settings, client_factory=_Client)
    assert stage.ready is True
    assert stage.name == "deepseek"
    assert stage.supervisor_settings == settings.supervisor
    assert stage.supervisor_settings.thinking is False

    client = stage.client(settings)
    raw, latency_ms = stage.complete_json(client, [{"role": "user", "content": "hi"}])
    assert raw == '{"ok": true}'
    assert latency_ms >= 0.0
    assert seen[0] == ("init", settings)
    assert seen[1] == ("complete", [{"role": "user", "content": "hi"}], True)

    explicit_supervisor = LLMSettings(api_key="k", model="cheap", thinking=False)
    stage2 = llm.LLMStage(settings, supervisor_settings=explicit_supervisor)
    assert stage2.supervisor_settings is explicit_supervisor

    offline = llm.LLMStage(None, use_deepseek=False)
    assert offline.ready is False
    assert offline.name == "rules"
    assert offline.supervisor_settings is None


def test_deepseek_planner_routes_tiers_through_fake_client() -> None:
    from llm_robot.config import LLMSettings

    lo, hi = _bounds()
    calls: list[tuple[str, bool, bool]] = []
    closes: list[bool] = []
    replies = {
        True: [
            json.dumps(
                {
                    "text": "pick the cube",
                    "steps": [{"type": "pick", "params": {"target": "cube_pos"}}],
                }
            ),
            json.dumps({"aligned": True, "reason": "cube is lifted", "steps": []}),
        ],
        False: [json.dumps({"success": False, "reason": "grasp slipped", "steps": []})],
    }

    class _FakeClient:
        def __init__(self, client_settings) -> None:
            self.settings = client_settings

        def complete(self, messages, json_mode: bool = False) -> str:
            calls.append((self.settings.model, self.settings.thinking, json_mode))
            return replies[self.settings.thinking].pop(0)

        def close(self) -> None:
            closes.append(True)

    settings = LLMSettings(
        api_key="test-key",
        model="deepseek-flash",
        thinking=True,
        supervisor_thinking=False,
    )
    planner = DexSuitePlanner(
        llm_settings=settings,
        use_deepseek=True,
        client_factory=_FakeClient,
    )
    plan = planner.plan(
        "pick the cube",
        env_name="pick_place",
        tcp=np.array([0.3, 0.0, 0.4]),
        workspace_min=lo,
        workspace_max=hi,
        targets=_targets(),
        target_graspable={"cube_pos": True, "goal_pos": False},
    )
    assert plan.source == "deepseek"
    assert plan.model == "deepseek-flash"
    assert plan.thinking is True
    assert [step.type for step in plan.steps] == ["pick"]

    decision = planner.decide_from_feedback(
        "pick the cube",
        last_step=DemoPlanStep(type="pick", params={"target": "cube_pos"}),
        last_success=False,
        last_reason="grasp not acquired",
        env_name="pick_place",
        tcp=np.array([0.3, 0.0, 0.4]),
        workspace_min=lo,
        workspace_max=hi,
        targets=_targets(),
    )
    assert decision.source == "deepseek"
    assert decision.model == "deepseek-flash"
    assert decision.thinking is False

    verdict = planner.verify_completion(
        "pick the cube",
        trace=["pick {'target': 'cube_pos'} -> ok"],
        env_name="pick_place",
        tcp=np.array([0.3, 0.0, 0.4]),
        workspace_min=lo,
        workspace_max=hi,
        targets=_targets(),
        target_graspable={"cube_pos": True, "goal_pos": False},
    )
    assert verdict.success is True
    assert verdict.model == "deepseek-flash"
    assert verdict.thinking is True
    assert calls == [
        ("deepseek-flash", True, True),
        ("deepseek-flash", False, True),
        ("deepseek-flash", True, True),
    ]
    assert closes == [True, True, True]
    assert planner.supervisor_settings == settings.supervisor


def test_deepseek_planner_falls_back_to_rules_on_client_error() -> None:
    from llm_robot.config import LLMSettings

    created: list = []

    class _BoomClient:
        def __init__(self, client_settings) -> None:
            self.settings = client_settings
            self.closed = False
            created.append(self)

        def complete(self, messages, json_mode: bool = False) -> str:
            raise RuntimeError("network down")

        def close(self) -> None:
            self.closed = True

    planner = DexSuitePlanner(
        llm_settings=LLMSettings(api_key="test-key", model="deepseek-flash"),
        use_deepseek=True,
        client_factory=_BoomClient,
    )
    plan = planner.plan(**_plan_kwargs("pick the cube and place it at the goal"))
    assert plan.source == "rules(fallback)"
    assert "DeepSeek 调用失败，已回退规则规划" in plan.error
    assert "RuntimeError" in plan.error
    assert [step.type for step in plan.steps] == ["pick", "place"]
    assert created and created[0].closed is True
    assert planner.fallback is not None

    verdict = planner.verify_completion(**_plan_kwargs("pick the cube"))
    assert verdict.success is True
    assert verdict.source == "rules(fallback)"
    assert "DeepSeek 最终校验失败" in verdict.error
    assert len(created) == 2 and created[1].closed is True


def test_deepseek_planner_offline_uses_rule_plan_with_reason() -> None:
    planner = DexSuitePlanner(use_deepseek=False)
    plan = planner.plan(**_plan_kwargs("pick the cube and place it at the goal"))
    assert plan.source == "rules"
    assert "当前为离线模式，使用规则规划" in plan.error
    assert [step.type for step in plan.steps] == ["pick", "place"]

    wrapped = deepseek_planner.plan_dexsuite_instruction(
        **_plan_kwargs("stop"), use_deepseek=False
    )
    assert [step.type for step in wrapped.steps] == ["stop"]
    assert wrapped.source == "rules"


def test_supervisor_fallback_reuses_the_same_rule_planner_instance() -> None:
    from llm_robot.config import LLMSettings

    class _BoomClient:
        def __init__(self, client_settings) -> None:
            pass

        def complete(self, messages, json_mode: bool = False) -> str:
            raise RuntimeError("down")

        def close(self) -> None:
            pass

    planner = DexSuitePlanner(
        llm_settings=LLMSettings(api_key="test-key", model="deepseek-flash"),
        client_factory=_BoomClient,
    )
    assert planner.fallback is None
    planner.plan(**_plan_kwargs("pick the cube"))
    fallback = planner.fallback
    assert isinstance(fallback, RuleBasedDexSuitePlanner)
    decision = planner.decide_from_feedback(
        "pick the cube",
        last_step=DemoPlanStep(type="pick", params={"target": "cube_pos"}),
        last_success=False,
        targets=_targets(),
        target_graspable={"cube_pos": True, "goal_pos": False},
        replan_index=0,
    )
    assert decision.source in ("rules", "rules(fallback)")
    assert planner.fallback is fallback
    assert [step.type for step in decision.steps] == ["pick"]
