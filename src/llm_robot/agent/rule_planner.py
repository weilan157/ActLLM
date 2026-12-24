"""Deterministic offline planner for DexSuite tasks."""

from __future__ import annotations

from typing import Any, Optional

import numpy as np

from .policies import _apply_beside_offsets, _enforce_grasp_target
from .schemas import MAX_PLAN_STEPS, DemoPlan, DemoPlanStep, FeedbackDecision
from .targets import COORD_RE, _color_name_map, _find_pick_and_place_targets, _position_targets


class RuleBasedDexSuitePlanner:
    """Deterministic offline planner for DexSuite tasks."""

    name = "rules"

    def plan(
        self,
        instruction: str,
        *,
        env_name: str,
        tcp: np.ndarray,
        workspace_min: np.ndarray,
        workspace_max: np.ndarray,
        targets: dict[str, np.ndarray],
        target_colors: Optional[dict[str, str]] = None,
        target_graspable: Optional[dict[str, bool]] = None,
    ) -> DemoPlan:
        targets = _position_targets(targets)
        lowered = instruction.lower()
        steps: list[DemoPlanStep] = []
        color_map = target_colors or {} if target_colors is not None else _color_name_map(targets)

        if any(
            word in lowered
            for word in ("stop", "halt", "abort", "emergency", "停止", "停下", "停住", "急停", "停手", "别动")
        ):
            return DemoPlan(
                text="Stop immediately.",
                steps=[DemoPlanStep(type="stop", params={}, description="stop")],
                source="rules",
            )

        if any(word in lowered for word in ("home", "rest", "reset", "回原点")):
            steps.append(DemoPlanStep(type="home", params={}, description="move to home"))

        coordinate = COORD_RE.search(instruction)
        if coordinate:
            xyz = [float(coordinate.group(1)), float(coordinate.group(2)), float(coordinate.group(3))]
            steps.append(DemoPlanStep(type="move", params={"x": xyz[0], "y": xyz[1], "z": xyz[2]}, description="move"))
        else:
            pick_target, place_target = _find_pick_and_place_targets(
                instruction, targets, color_map
            )
            if pick_target is None and place_target is None and not steps:
                first = next(iter(targets), None)
                if first is not None:
                    pick_target = first
                    place_target = first
            elif pick_target is not None and place_target is not None and pick_target == place_target:
                # "pick X and place at X" — use a distinct target for placement when available.
                alternatives = [name for name in targets if name != pick_target]
                if alternatives:
                    place_target = alternatives[0]
            non_graspable = (
                target_graspable is not None
                and pick_target is not None
                and target_graspable.get(pick_target) is False
            )
            if non_graspable:
                # The resolved target is a fixed marker (e.g. the `reach` target
                # sphere): reaching it is possible, grasping it is not. Emit a
                # reach (move) to the marker instead of an impossible pick.
                vec = np.asarray(targets[pick_target], dtype=float).reshape(-1)[:3]
                steps.append(
                    DemoPlanStep(
                        type="move",
                        params={"x": float(vec[0]), "y": float(vec[1]), "z": float(vec[2])},
                        description=f"reach {pick_target} (fixed marker, not graspable)",
                    )
                )
                if any(word in lowered for word in ("grasp", "grab", "close", "抓", "抓取", "合上", "握")):
                    steps.append(
                        DemoPlanStep(type="grip", params={"value": 1.0}, description="close gripper")
                    )
                if any(word in lowered for word in ("hover", "lift", "up", "空中", "悬停", "抬起")):
                    steps.append(
                        DemoPlanStep(
                            type="move",
                            params={"relative": True, "dx": 0.0, "dy": 0.0, "dz": 0.1},
                            description="lift up",
                        )
                    )
                pick_target = None
                place_target = None
            if pick_target is not None:
                steps.append(DemoPlanStep(type="pick", params={"target": pick_target}, description=f"pick {pick_target}"))
            if place_target is not None:
                steps.append(DemoPlanStep(type="place", params={"target": place_target}, description=f"place at {place_target}"))
            if pick_target is None and place_target is None and not steps:
                steps.append(DemoPlanStep(type="wait", params={"duration_s": 0.5}, description="wait"))

        if any(word in lowered for word in ("open", "release", "松开")):
            steps.append(DemoPlanStep(type="grip", params={"value": 0.0}, description="open gripper"))
        if any(word in lowered for word in ("close", "grasp", "grab", "合上")):
            steps.append(DemoPlanStep(type="grip", params={"value": 1.0}, description="close gripper"))
        if not steps:
            steps.append(DemoPlanStep(type="wait", params={"duration_s": 0.5}, description="wait"))

        summary = "Rule plan: " + ", ".join(
            f"{step.type}({step.params.get('target', step.params.get('value', step.params))})" for step in steps
        )
        plan = DemoPlan(text=summary, steps=steps[:MAX_PLAN_STEPS], source="rules")
        plan = _apply_beside_offsets(plan, instruction, targets)
        return _enforce_grasp_target(plan, instruction, targets, target_graspable, color_map)

    def decide_from_feedback(
        self,
        instruction: str,
        *,
        last_step: Optional[DemoPlanStep] = None,
        last_success: bool = True,
        last_reason: str = "",
        targets: Optional[dict[str, np.ndarray]] = None,
        target_graspable: Optional[dict[str, bool]] = None,
        replan_index: int = 0,
        place_target: Optional[list[float]] = None,
    ) -> "FeedbackDecision":
        """Deterministic state feedback decision used when DeepSeek is off."""
        del place_target  # only used to enrich the DeepSeek prompt
        if last_success or last_step is None:
            return FeedbackDecision(success=bool(last_success), reason=last_reason, steps=[], source="rules")
        step_type = last_step.type
        params = dict(last_step.params)
        if step_type == "pick":
            target = str(params.get("target", ""))
            if target_graspable is not None and target_graspable.get(target) is False:
                return FeedbackDecision(
                    success=False,
                    reason=f"{target} is a fixed marker, it cannot be grasped",
                    steps=[],
                    source="rules",
                )
            if replan_index < 1:
                retry = DemoPlanStep(type="pick", params=params, description=f"retry pick {target}")
                return FeedbackDecision(
                    success=False,
                    reason=f"grasp of {target} not acquired, retrying once",
                    steps=[retry],
                    source="rules",
                )
            return FeedbackDecision(
                success=False,
                reason=f"grasp of {target} still failed after retry",
                steps=[],
                source="rules",
            )
        if step_type == "place" and replan_index < 1:
            retry = DemoPlanStep(type="place", params=params, description="retry place")
            return FeedbackDecision(
                success=False,
                reason="placement not reached, retrying once",
                steps=[retry],
                source="rules",
            )
        return FeedbackDecision(
            success=False,
            reason=last_reason or f"{step_type} step failed",
            steps=[],
            source="rules",
        )

    def verify_completion(self, *args: Any, **kwargs: Any) -> "FeedbackDecision":
        """No reasoning model offline: trust the executor's per-step verdicts."""
        del args, kwargs
        return FeedbackDecision(
            success=True,
            reason="rules: accepted executor outcome",
            steps=[],
            source="rules",
        )

    def describe(self) -> str:
        return "规则规划器"
