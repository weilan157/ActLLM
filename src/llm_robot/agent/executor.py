"""Action-chunk runner for the DexSuite demo: DeepSeek plan + flow action expert.

Every demo control tick asks the System-1 expert (`FlowActionExpert`) for a
continuous joint-position chunk for the current skill phase, then replays the
chunk through the DexSuite joint-position controller.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Optional

import numpy as np
import torch

from ..models.action_expert import FlowActionExpert, _baseline_chunks
from ..simulation.dexsuite import DexSuiteIKError, DexSuiteSim
from .schemas import DemoPlan, DemoPlanStep

# Rate limit applied to every joint command (rad/s) to keep chunks smooth.
MAX_COMMAND_RATE_RAD_S = 4.0
# Grasp depth below the cube centre: the Robotiq pads sit slightly below the TCP
# so a pure-physics grip needs the TCP at/under the block centre to get a hold.
# Real-robot slow-alignment mode uses a slightly deeper grip (-0.012) so the
# held cube survives hovering/micro-alignment; the legacy/oracle execution path
# keeps the original -0.010 behaviour for backward compatibility.
GRASP_DEPTH_OFFSET = -0.010
REAL_GRASP_DEPTH_OFFSET = -0.012
# Bound on the residual the demo action expert may add over the joint-space
# interpolation baseline. The demo expert is trained on a small synthetic set, so
# its residual is clamped tightly: this keeps contact-rich grasp/place phases
# from oscillating while the expert still shapes the chunk.
MAX_RESIDUAL_RAD = 0.005
# A move phase only counts as complete once joint velocities settle below this.
SETTLE_VELOCITY_RAD_S = 0.2
# Push skill geometry: start behind the object, push through its centre line,
# and overshoot the goal slightly so the object's own deceleration still lands
# inside the target region.  These are mechanism-level constants, not object
# state from the simulator.
PUSH_STANDOFF_M = 0.060
# A closed parallel jaw contacts the cube's near face, so the cube centre ends
# up about this far ahead of the TCP.  Stop the TCP that far before the goal
# centre instead of overshooting; verified empirically on the push env.
PUSH_STOP_OFFSET_M = 0.028
PUSH_RETREAT_M = 0.090


@dataclass
class _Phase:
    name: str
    kind: str  # "move" | "grip" | "wait" | "stop"
    target_xyz: Optional[np.ndarray] = None
    q_reference: Optional[np.ndarray] = None
    gripper: Optional[float] = None
    duration_s: float = 0.0
    tolerance: float = 0.02
    # Cartesian waypoints (including the final target) for straight-line moves.
    waypoints: list[np.ndarray] = field(default_factory=list)
    # Playback speed multiplier for move phases.  Values < 1 are used for the
    # slow pre-release alignment approach/descent; the runner both rate-limits
    # and holds each action-chunk row proportionally longer.
    speed_scale: float = 1.0


@dataclass
class _SkillOutcome:
    type: str
    params: dict[str, Any]
    success: bool
    duration_s: float = 0.0
    chunks_used: int = 0
    reason: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "type": self.type,
            "params": dict(self.params),
            "success": self.success,
            "duration_s": round(self.duration_s, 3),
            "chunks_used": self.chunks_used,
            "reason": self.reason,
        }


def _resolve_target(name: str, targets: dict[str, np.ndarray]) -> Optional[np.ndarray]:
    if not targets:
        return None
    if name in targets:
        return np.asarray(targets[name], dtype=float).reshape(-1)[:3]
    lowered = str(name).lower()
    if not lowered:
        return None
    for key, value in targets.items():
        key_l = key.lower()
        if lowered in key_l or key_l in lowered:
            return np.asarray(value, dtype=float).reshape(-1)[:3]
    return None


def _cartesian_waypoints(start: np.ndarray, end: np.ndarray, steps: int = 4) -> list[np.ndarray]:
    """Linearly spaced Cartesian waypoints from start to end (excluding start)."""
    start = np.asarray(start, dtype=float).reshape(3)
    end = np.asarray(end, dtype=float).reshape(3)
    points = [start + (end - start) * ((index + 1) / steps) for index in range(steps)]
    points[-1] = end.copy()
    return points


def _release_tcp_target(
    sim: DexSuiteSim,
    name: str,
    target: np.ndarray,
    offset_xy: Optional[np.ndarray] = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute (TCP target, expected resting centre) for releasing a held block.

    The height comes from geometry, never from a fixed constant: the support
    surface under the drop point (top of another movable body, else the table)
    plus half the held block's height. The block is therefore released right at
    contact instead of being dropped from the air. Only the horizontal part of
    `offset_xy` moves the drop point; a vertical offset is ignored.
    """
    target = np.asarray(target, dtype=float).reshape(3)
    offset = sim.held_object_offset()
    if offset is None:
        offset = np.array([0.0, 0.0, 0.0], dtype=float)
    held_height: Optional[float] = None
    if hasattr(sim, "held_object_height"):
        held_height = sim.held_object_height()
    half = 0.025 if held_height is None else max(0.004, float(held_height) / 2.0)
    xy = target[:2].copy()
    if offset_xy is not None:
        xy = xy + np.asarray(offset_xy, dtype=float).reshape(-1)[:2]
    support_z = 0.0
    if hasattr(sim, "support_surface_z"):
        support_z = float(sim.support_surface_z(xy))
    # 2 mm clearance: the fingers open just above contact so the block settles
    # instead of being squashed into the support.
    rest = np.array([float(xy[0]), float(xy[1]), support_z + half + 0.002], dtype=float)
    return rest - np.asarray(offset, dtype=float).reshape(3), rest


def _place_offset_xy(step: DemoPlanStep) -> np.ndarray:
    """Horizontal part of a place step's `offset` (vertical part is ignored)."""
    offset = step.params.get("offset")
    if offset is None:
        return np.zeros(2, dtype=float)
    try:
        off = np.asarray(offset, dtype=float).reshape(-1)
    except Exception:
        return np.zeros(2, dtype=float)
    if off.size < 2:
        return np.zeros(2, dtype=float)
    return np.array([float(off[0]), float(off[1])], dtype=float)


def _phase_plan(
    step: DemoPlanStep,
    sim: DexSuiteSim,
    targets: dict[str, np.ndarray],
    tcp: Optional[np.ndarray] = None,
    *,
    slow_place: bool = False,
    grasp_depth_offset: Optional[float] = None,
) -> list[_Phase]:
    """Expand one plan step into concrete motion and gripper phases."""
    if step.type == "move":
        params = step.params
        if params.get("relative"):
            base = np.asarray(
                sim.tcp_position() if tcp is None else tcp, dtype=float
            ).reshape(3)
            delta = np.array(
                [float(params.get("dx", 0.0)), float(params.get("dy", 0.0)), float(params.get("dz", 0.0))],
                dtype=float,
            )
            xyz = np.clip(base + delta, sim.workspace_min[:3], sim.workspace_max[:3])
        else:
            xyz = np.array(
                [float(params["x"]), float(params["y"]), float(params.get("z", 0.2))],
                dtype=float,
            )
        return [_Phase("move", "move", target_xyz=xyz, tolerance=0.02)]

    if step.type in ("pick", "place"):
        name = str(step.params.get("target", ""))
        explicit = step.params.get("target_xyz")
        if explicit is not None:
            try:
                target = np.asarray(explicit, dtype=float).reshape(3)
            except (TypeError, ValueError):
                target = None
        else:
            target = _resolve_target(name, targets)
        if target is None:
            return []
        target = np.asarray(target, dtype=float).reshape(3).copy()
        dz = float(step.params.get("approach_dz", 0.10))
        # Some hands (e.g. Ability) reach well below the TCP: keep this
        # clearance so approaching/descending never drives the fingers into the
        # table.
        hand_below = float(getattr(sim, "hand_below_tcp", lambda: 0.0)())
        approach = target.copy()
        approach[2] = float(target[2]) + dz
        if step.type == "pick":
            # Vision-grounded steps carry explicit target_xyz.  Never consult
            # simulator target AABBs for them: only camera/calibration-derived
            # information is allowed in the real-robot path.
            aabb = (
                sim.target_entity_aabb(name)
                if explicit is None and hasattr(sim, "target_entity_aabb")
                else None
            )
            if aabb is not None:
                obj_bottom = float(aabb[0][2])
                obj_top = float(aabb[1][2])
            else:
                obj_bottom = float(target[2]) - 0.025
                obj_top = float(target[2]) + 0.025
            # Raise the hover point so the fingers clear the object top.
            approach[2] = max(float(target[2]) + dz, obj_top + hand_below + 0.03)
            grasp = target.copy()
            if hand_below > 0.0:
                # Put the finger tips just above the table: the fingers then
                # straddle the object body.
                grasp[2] = obj_bottom + 0.006 + hand_below
            else:
                # Pure-physics grip: place the TCP slightly below the block
                # centre so the pads close on the block body.
                grasp[2] = float(target[2]) + (
                    GRASP_DEPTH_OFFSET if grasp_depth_offset is None else float(grasp_depth_offset)
                )
            approach[2] = max(approach[2], float(grasp[2]) + 0.03)
            return [
                _Phase("approach", "move", target_xyz=approach, gripper=0.0, tolerance=0.03),
                _Phase(
                    "descend",
                    "move",
                    target_xyz=grasp,
                    gripper=0.0,
                    tolerance=0.015,
                    waypoints=_cartesian_waypoints(approach, grasp, steps=4),
                ),
                _Phase("close", "grip", gripper=1.0, duration_s=0.3),
                _Phase("lift", "move", target_xyz=approach, gripper=1.0, tolerance=0.03),
            ]
        place_tcp, rest_center = _release_tcp_target(
            sim, name, target, _place_offset_xy(step) if step.type == "place" else None
        )
        if not slow_place:
            # Legacy offline/oracle place: fast carry/descend/open/retreat.
            approach = place_tcp.copy()
            approach[2] = float(place_tcp[2]) + max(dz, hand_below + 0.02)
            return [
                _Phase("carry", "move", target_xyz=approach, gripper=1.0, tolerance=0.03),
                _Phase(
                    "descend",
                    "move",
                    target_xyz=place_tcp,
                    gripper=1.0,
                    tolerance=0.015,
                    waypoints=_cartesian_waypoints(approach, place_tcp, steps=4),
                ),
                _Phase("open", "grip", gripper=0.0, duration_s=0.3),
                _Phase("retreat", "move", target_xyz=approach, gripper=0.0, tolerance=0.03),
            ]
        # Fast carry to the pre-release hover, where the visual alignment gate
        # runs (slow micro-corrections only).  Most of the vertical travel is
        # done quickly; only the last ~1.2 cm is a slow final descent, so the
        # held object does not slide out during a long slow transport, while
        # the edge alignment and final put-down remain gentle and supervised.
        hover = place_tcp.copy()
        hover[2] = float(place_tcp[2]) + max(0.050, hand_below + 0.030)
        approach = hover.copy()
        near = place_tcp.copy()
        near[2] = float(place_tcp[2]) + max(0.012, hand_below + 0.008)
        return [
            _Phase("carry", "move", target_xyz=hover, gripper=1.0, tolerance=0.015),
            _Phase(
                "pre_descend",
                "move",
                target_xyz=near,
                gripper=1.0,
                tolerance=0.008,
                waypoints=_cartesian_waypoints(hover, near, steps=4),
                speed_scale=0.80,
            ),
            _Phase(
                "descend",
                "move",
                target_xyz=place_tcp,
                gripper=1.0,
                tolerance=0.006,
                waypoints=_cartesian_waypoints(near, place_tcp, steps=4),
                speed_scale=0.35,
            ),
            _Phase("settle", "wait", duration_s=0.35),
            _Phase("open", "grip", gripper=0.0, duration_s=0.35),
            _Phase("release_settle", "wait", duration_s=0.45),
            _Phase("retreat", "move", target_xyz=hover, gripper=0.0, tolerance=0.03, speed_scale=0.7),
        ]

    if step.type == "home":
        return [_Phase("home", "move", q_reference=sim.home_q.copy(), tolerance=0.08)]

    if step.type == "push":
        try:
            target = np.asarray(step.params["target_xyz"], dtype=float).reshape(3)
            goal = np.asarray(step.params["goal_xyz"], dtype=float).reshape(3)
        except (KeyError, TypeError, ValueError):
            return []
        direction = goal[:2] - target[:2]
        distance = float(np.linalg.norm(direction))
        if distance < 0.01 or not np.all(np.isfinite(direction)):
            return []
        unit = direction / distance
        # Keep the contact point slightly below the object centre; a closed
        # parallel gripper then pushes the object instead of lifting it.
        push_z = float(target[2]) - 0.005
        approach_xy = target[:2] - unit * PUSH_STANDOFF_M
        end_xy = goal[:2] - unit * PUSH_STOP_OFFSET_M
        safe_z = max(push_z + PUSH_RETREAT_M, 0.10)
        above = np.array([approach_xy[0], approach_xy[1], safe_z], dtype=float)
        contact = np.array([approach_xy[0], approach_xy[1], push_z], dtype=float)
        end = np.array([end_xy[0], end_xy[1], push_z], dtype=float)
        retreat = np.array([end[0], end[1], safe_z], dtype=float)
        return [
            _Phase("push_approach", "move", target_xyz=above, gripper=1.0, tolerance=0.03),
            _Phase(
                "push_descend",
                "move",
                target_xyz=contact,
                gripper=1.0,
                tolerance=0.02,
                waypoints=_cartesian_waypoints(above, contact, steps=3),
            ),
            _Phase(
                "push_contact",
                "move",
                target_xyz=end,
                gripper=1.0,
                tolerance=0.015,
                waypoints=_cartesian_waypoints(contact, end, steps=6),
            ),
            _Phase(
                "push_retreat",
                "move",
                target_xyz=retreat,
                gripper=1.0,
                tolerance=0.03,
                waypoints=_cartesian_waypoints(end, retreat, steps=3),
            ),
        ]

    if step.type == "grip":
        value = float(np.clip(float(step.params.get("value", 0.0)), 0.0, 1.0))
        return [_Phase("grip", "grip", gripper=value, duration_s=0.2)]

    if step.type == "wait":
        return [_Phase("wait", "wait", duration_s=float(step.params.get("duration_s", 0.5)))]

    if step.type == "stop":
        return [_Phase("stop", "stop")]

    return []


class ActionChunkRunner:
    """Runs a demo plan with System-1 action chunks on a DexSuite environment."""

    def __init__(
        self,
        sim: DexSuiteSim,
        expert: FlowActionExpert,
        planner: Any,
        *,
        chunk_horizon: int = 10,
        chunk_dt: float = 0.05,
        control_dt: Optional[float] = None,
        max_chunks: int = 600,
        seed: int = 0,
        record_events: bool = True,
        on_event=None,
        on_step_finish=None,
        on_align_check=None,
        on_transition=None,
        stall_seconds: float = 1.2,
        max_phase_seconds: float = 15.0,
        max_align_corrections: int = 2,
        max_align_raises: int = 2,
        slow_place: bool = False,
    ) -> None:
        self.sim = sim
        self.expert = expert
        self.planner = planner
        self.chunk_horizon = int(chunk_horizon)
        self.chunk_dt = float(chunk_dt)
        self.control_dt = float(control_dt) if control_dt is not None else float(sim.control_dt)
        self.max_chunks = int(max_chunks)
        self.seed = int(seed)
        self.record_events = record_events
        self.on_event = on_event
        # Called when a plan step ends: (step, outcome, obs) -> optional corrective steps.
        self.on_step_finish = on_step_finish
        # Called after the slow hover approach and before the slow descent:
        # (step, obs, attempt) -> AlignmentDecision | None.  None skips the gate
        # (offline/legacy path); a non-aligned verdict either inserts a slow
        # micro-correction or aborts the place without opening the gripper.
        self.on_align_check = on_align_check
        self.max_align_corrections = max(0, int(max_align_corrections))
        self.max_align_raises = max(0, int(max_align_raises))
        # Real-robot mode: slow hover alignment gate, gentle final descent,
        # deeper grasp and grip-slip guards.  The legacy offline/oracle path
        # keeps its original fast place phases for compatibility.
        self.slow_place = bool(slow_place)
        # Optional data-recording seam: called before every simulated transition
        # with (pre_step_obs, transition_dict).  Kept dependency-free so the
        # executor does not need to know about datasets/LeRobot.
        self.on_transition = on_transition
        # A move phase that makes no progress for `stall_seconds`, or exceeds
        # `max_phase_seconds`, is treated as blocked instead of looping forever.
        self.stall_seconds = float(stall_seconds)
        self.max_phase_seconds = float(max_phase_seconds)

        self.plan: Optional[DemoPlan] = None
        self.events: list[dict[str, Any]] = []
        self.completed = False
        self.aborted = False
        self.failed_reason = ""
        # Set by the controller's real-robot final visual verification.  None
        # keeps the legacy "all skills succeeded" metric.
        self.verified_success: Optional[bool] = None
        self.chunk_count = 0
        self.step_outcomes: list[_SkillOutcome] = []
        self.sim_time = 0.0
        self._step_index = 0
        self._phases: list[_Phase] = []
        self._phase_index = 0
        self._current_phase: Optional[_Phase] = None
        self._current_step: Optional[DemoPlanStep] = None
        self._phase_time = 0.0
        self._step_start_time = 0.0
        self._step_phase_chunks = 0
        self._was_reachable = True
        self._waypoint_index = 0
        self._waypoint_complete = False
        self._generator = torch.Generator().manual_seed(self.seed)
        self._buffer: Optional[np.ndarray] = None
        self._cursor = 0
        self._q_ref = self.sim.qpos()
        self._grip_target = self.sim.gripper_value()
        self._last_command = self.sim.qpos()
        self._resolved_move_xyz: Optional[np.ndarray] = None
        self._pick_target_pos: Optional[np.ndarray] = None
        self._place_target_pos: Optional[np.ndarray] = None
        self._phase_stall_time = 0.0
        self._phase_progress_tcp: Optional[np.ndarray] = None
        self._slow_hold = 0
        self.alignment_history: list[dict[str, Any]] = []
        self._log("init", f"DexSuite 环境 {self.sim.env_name} 已就绪")

    # ---- events and lifecycle -----------------------------------------
    def _log(self, kind: str, message: str) -> None:
        event = {"t": round(self.sim_time, 3), "kind": kind, "message": message}
        if self.record_events:
            self.events.append(event)
        if self.on_event is not None:
            self.on_event(event)

    def log(self, kind: str, message: str) -> None:
        """Public event log entry (used by the controller's feedback loop)."""
        self._log(kind, message)

    def start(
        self,
        instruction: str,
        history: Optional[list[dict[str, str]]] = None,
        *,
        plan: Optional[DemoPlan] = None,
    ) -> DemoPlan:
        """Reset execution state and begin a plan.

        ``plan`` lets the controller supply a plan built from real-robot
        multimodal inputs; when omitted the legacy planner path is invoked.
        """
        obs = self.sim.observe()
        if plan is None:
            self.plan = self.planner.plan(
                instruction,
                env_name=self.sim.env_name,
                tcp=obs.tcp,
                workspace_min=self.sim.workspace_min,
                workspace_max=self.sim.workspace_max,
                targets=obs.targets,
                target_colors=obs.target_colors,
                target_graspable=getattr(obs, "target_graspable", None),
                target_sizes=getattr(obs, "target_sizes", None),
                history=history,
            )
        else:
            self.plan = plan
        self.events = []
        self.step_outcomes = []
        self.completed = False
        self.aborted = False
        self.failed_reason = ""
        self.verified_success = None
        self.chunk_count = 0
        self.sim_time = 0.0
        self._step_index = 0
        self._phases = []
        self._phase_index = 0
        self._current_phase = None
        self._current_step = None
        self._phase_time = 0.0
        self._step_phase_chunks = 0
        self._buffer = None
        self._cursor = 0
        self._waypoint_index = 0
        self._waypoint_complete = False
        self._generator = torch.Generator().manual_seed(self.seed)
        self.alignment_history = []
        self._slow_hold = 0
        self._q_ref = self.sim.qpos()
        self._grip_target = self.sim.gripper_value()
        self._last_command = self.sim.qpos()
        self._phase_stall_time = 0.0
        self._phase_progress_tcp = None
        self._log(
            "plan",
            f"规划 [{self.plan.source}] {self.plan.text} ({len(self.plan.steps)} steps)",
        )
        return self.plan

    def is_running(self) -> bool:
        return self.plan is not None and not self.completed and not self.aborted

    # ---- phase management ----------------------------------------------
    def _begin_step(self, step: DemoPlanStep, obs: Any) -> bool:
        self._current_step = step
        if (
            self.slow_place
            and step.type == "place"
            and float(getattr(obs, "gripper", 0.0)) >= 0.90
        ):
            # Real gripper state says the fingers are fully closed with no
            # object between them.  Never carry/descend/release an empty hand;
            # let the visual feedback loop re-pick from fresh images.
            self._log(
                "warn",
                f"place 前夹爪已全闭（closedness={float(obs.gripper):.2f}）：未夹住物体，跳过释放并重规划",
            )
            self._current_step = None
            self._phases = []
            self._step_index += 1
            self._notify_step_finish(
                step,
                _SkillOutcome(
                    type=step.type,
                    params=step.params,
                    success=False,
                    duration_s=0.0,
                    reason="gripper fully closed before place: object not held",
                ),
                obs,
            )
            return False
        # A pick on a fixed marker (e.g. the `reach` target sphere) can never
        # succeed physically: reject it before moving and let the feedback loop
        # re-plan.
        if step.type == "pick":
            name = str(step.params.get("target", ""))
            explicit_target = step.params.get("target_xyz")
            graspable = getattr(obs, "target_graspable", None) or {}
            if explicit_target is None and graspable.get(name) is False:
                self._log("warn", f"{name} 是固定标记（不可抓取），拒绝 pick")
                self._current_step = None
                self._phases = []
                self._step_index += 1
                self._notify_step_finish(
                    step,
                    _SkillOutcome(
                        type=step.type,
                        params=step.params,
                        success=False,
                        duration_s=0.0,
                        reason=f"{name} is a fixed marker, not graspable",
                    ),
                    obs,
                )
                return False
            # Already holding this object (e.g. carried over from a previous
            # turn): picking again would open the gripper and drop it.
            target_vec = (
                np.asarray(explicit_target, dtype=float).reshape(-1)[:3]
                if explicit_target is not None
                else _resolve_target(name, obs.targets)
            )
            tracked = self.sim.tracked_object_position()
            if (
                explicit_target is None
                and
                target_vec is not None
                and tracked is not None
                and self.sim.held_object_offset() is not None
                and float(
                    np.linalg.norm(
                        np.asarray(target_vec, dtype=float).reshape(-1)[:3]
                        - np.asarray(tracked, dtype=float).reshape(-1)[:3]
                    )
                )
                <= 0.05
            ):
                self._log("skill", f"{name} 已在夹爪中，跳过 pick")
                self._current_step = None
                self._phases = []
                self._step_index += 1
                self._notify_step_finish(
                    step,
                    _SkillOutcome(
                        type=step.type,
                        params=step.params,
                        success=True,
                        duration_s=0.0,
                        reason="already holding target",
                    ),
                    obs,
                )
                return False
        self._phases = _phase_plan(
            step,
            self.sim,
            obs.targets,
            getattr(obs, "tcp", None),
            slow_place=self.slow_place,
            grasp_depth_offset=(
                REAL_GRASP_DEPTH_OFFSET if self.slow_place else GRASP_DEPTH_OFFSET
            ),
        )
        self._phase_index = 0
        self._step_start_time = obs.time
        self._step_phase_chunks = 0
        self._was_reachable = True
        self._resolved_move_xyz = None
        self._pick_target_pos = None
        self._place_target_pos = None
        if step.type == "move":
            for phase in self._phases:
                if phase.target_xyz is not None:
                    self._resolved_move_xyz = np.asarray(phase.target_xyz, dtype=float).reshape(3)
                    break
        elif step.type == "pick":
            explicit_target = step.params.get("target_xyz")
            resolved = (
                np.asarray(explicit_target, dtype=float).reshape(-1)[:3]
                if explicit_target is not None
                else _resolve_target(step.params.get("target", ""), obs.targets)
            )
            if resolved is not None:
                self._pick_target_pos = np.asarray(resolved, dtype=float).reshape(3).copy()
        elif step.type == "place":
            name = str(step.params.get("target", ""))
            explicit_target = step.params.get("target_xyz")
            resolved = (
                np.asarray(explicit_target, dtype=float).reshape(-1)[:3]
                if explicit_target is not None
                else _resolve_target(name, obs.targets)
            )
            if resolved is not None:
                _tcp, rest = _release_tcp_target(
                    self.sim, name, resolved, _place_offset_xy(step)
                )
                self._place_target_pos = np.asarray(rest, dtype=float).reshape(3).copy()
        if not self._phases:
            self._log("warn", f"{step.type} 目标无法解析，跳过")
            self._current_step = None
            self._step_index += 1
            self._notify_step_finish(
                step,
                _SkillOutcome(
                    type=step.type,
                    params=step.params,
                    success=False,
                    duration_s=0.0,
                    reason="unresolved target",
                ),
                obs,
            )
            return False
        self._log("skill", f"执行 {step.type} {step.params}")
        return self._begin_phase(obs)

    def _begin_phase(self, obs: Any) -> bool:
        if self._phase_index >= len(self._phases):
            return False
        phase = self._phases[self._phase_index]
        self._current_phase = phase
        self._phase_time = 0.0
        self._phase_stall_time = 0.0
        self._phase_progress_tcp = np.asarray(obs.tcp, dtype=float).reshape(3).copy()
        self._slow_hold = 0
        self._buffer = None
        self._cursor = 0
        self._waypoint_index = 0
        self._waypoint_complete = False
        if phase.gripper is not None:
            self._grip_target = float(np.clip(phase.gripper, 0.0, 1.0))
        if phase.kind == "move":
            ik_target = None
            if phase.q_reference is not None:
                self._q_ref = np.asarray(phase.q_reference, dtype=float).copy()
            elif phase.waypoints:
                ik_target = np.asarray(phase.waypoints[0], dtype=float).reshape(3)
            elif phase.target_xyz is not None:
                ik_target = np.asarray(phase.target_xyz, dtype=float).reshape(3)
            else:
                self._q_ref = obs.q.copy()
            if ik_target is not None:
                try:
                    self._q_ref = self.sim.solve_ik(ik_target, q_init=obs.q)
                except DexSuiteIKError:
                    self._log("warn", f"IK 不可达 {np.round(ik_target, 3).tolist()}，终止该技能")
                    self._abort_step(self._current_step, "unreachable target", obs)
                    return False
        else:
            self._q_ref = obs.q.copy()
        if (
            self.slow_place
            and
            phase.name == "settle"
            and self._current_step is not None
            and self._current_step.type == "place"
            and float(getattr(obs, "gripper", 0.0)) >= 0.90
        ):
            self._log(
                "warn",
                f"下降过程中物体滑脱（closedness={float(obs.gripper):.2f}），保持闭合、不释放并重规划",
            )
            self._abort_step(
                self._current_step,
                "object slipped during slow descent (gripper fully closed)",
                obs,
            )
            return False
        if phase.kind == "stop":
            self._q_ref = obs.q.copy()
            self._grip_target = obs.gripper
        return True

    def _abort_step(self, step: Optional[DemoPlanStep], reason: str, obs: Any) -> None:
        """End the current step as failed (keeps the runner out of a dead loop)."""
        self._current_step = None
        self._phases = []
        self._current_phase = None
        self._buffer = None
        self._cursor = 0
        self._was_reachable = False
        if step is None:
            return
        self._step_index += 1
        self._notify_step_finish(
            step,
            _SkillOutcome(
                type=step.type,
                params=step.params,
                success=False,
                duration_s=max(0.0, float(obs.time) - self._step_start_time),
                chunks_used=self._step_phase_chunks,
                reason=reason,
            ),
            obs,
        )

    def _handle_stall(self, phase: _Phase, obs: Any) -> None:
        """React when a move phase stops making progress (blocked or unreachable)."""
        if phase.name in ("align_correct", "align_raise"):
            # A micro-correction is only a few millimetres; the generic 1 cm
            # progress threshold would otherwise abort it before it settles.
            # Hand control back to the alignment gate, which judges the new pose.
            self._log(
                "align",
                f"对齐调整稳定（TCP={np.round(obs.tcp, 3).tolist()}），交由对齐门复核",
            )
            self._finish_phase(obs)
            return
        self._log(
            "warn",
            f"阶段 {phase.name} 受阻（TCP={np.round(obs.tcp, 3).tolist()}），停止推进",
        )
        if phase.name in ("descend", "pre_descend"):
            # Blocked while descending onto the object/table: continue with the
            # next phase (close/open) from where the gripper actually is.
            self._finish_phase(obs)
            return
        self._abort_step(self._current_step, "arm blocked before reaching target", obs)

    def _advance_waypoint(self, obs: Any) -> None:
        phase = self._current_phase
        if phase is None or not phase.waypoints:
            return
        if self._waypoint_index + 1 >= len(phase.waypoints):
            self._waypoint_complete = True
            return
        self._waypoint_index += 1
        next_point = np.asarray(phase.waypoints[self._waypoint_index], dtype=float).reshape(3)
        try:
            self._q_ref = self.sim.solve_ik(next_point, q_init=obs.q)
        except DexSuiteIKError as exc:
            self._log("warn", f"路点 IK 不可达 {np.round(next_point, 3).tolist()}: {exc}")
        self._buffer = None
        self._cursor = 0
        self._waypoint_complete = False

    def _current_waypoint_target(self) -> Optional[np.ndarray]:
        phase = self._current_phase
        if phase is None:
            return None
        if phase.waypoints:
            if self._waypoint_complete:
                return np.asarray(phase.waypoints[-1], dtype=float).reshape(3)
            return np.asarray(phase.waypoints[self._waypoint_index], dtype=float).reshape(3)
        return phase.target_xyz

    def _notify_step_finish(self, step: DemoPlanStep, outcome: _SkillOutcome, obs: Any) -> None:
        """Record a finished step and let the controller inject corrective steps."""
        self.step_outcomes.append(outcome)
        if self.on_step_finish is None:
            return
        extra = self.on_step_finish(step, outcome, obs)
        if extra and self.plan is not None:
            steps = [item for item in extra if isinstance(item, DemoPlanStep)]
            if steps:
                self.plan.steps[self._step_index : self._step_index] = steps

    def _finish_phase(self, obs: Any) -> None:
        finished = (
            self._phases[self._phase_index]
            if self._phase_index < len(self._phases)
            else None
        )
        self._phase_index += 1
        self._current_phase = None
        self._buffer = None
        self._cursor = 0
        self._slow_hold = 0
        if (
            finished is not None
            and finished.name in ("carry", "align_correct", "align_raise")
            and self._phase_index < len(self._phases)
            and self._phases[self._phase_index].name == "pre_descend"
        ):
            if not self._run_alignment_gate(obs):
                return
        if self._phase_index < len(self._phases):
            self._begin_phase(obs)
            return
        step = self._current_step
        self._current_step = None
        self._phases = []
        self._step_index += 1
        if step is not None:
            success = self._step_succeeded(step, obs)
            self._notify_step_finish(
                step,
                _SkillOutcome(
                    type=step.type,
                    params=step.params,
                    success=success,
                    duration_s=obs.time - self._step_start_time,
                    chunks_used=self._step_phase_chunks,
                    reason="" if success else self._step_failure_reason(step),
                ),
                obs,
            )

    def _run_alignment_gate(self, obs: Any) -> bool:
        """Confirm alignment at the hover pose before any slow descent/release.

        Returns True when the gate passes (or no gate is configured) and the
        descent may continue.  A non-aligned verdict applies at most
        ``max_align_corrections`` slow micro-moves; if still not aligned, the
        place is aborted WITHOUT opening the gripper so the outer feedback loop
        can re-plan from the fresh image while still holding the object.
        """
        step = self._current_step
        if (
            not self.slow_place
            or step is None
            or step.type != "place"
            or self.on_align_check is None
        ):
            return True
        if float(getattr(obs, "gripper", 0.0)) >= 0.90:
            self._log(
                "warn",
                f"对齐门检测到夹爪全闭（closedness={float(obs.gripper):.2f}）：物体已滑脱，不释放并重规划",
            )
            self._abort_step(
                step,
                "gripper fully closed at alignment gate: object not held",
                obs,
            )
            return False
        step_index = int(self._step_index)
        previous = [
            dict(item)
            for item in self.alignment_history
            if int(item.get("step_index", -1)) == step_index
        ]
        attempt = len(previous) + 1
        try:
            raw = self.on_align_check(step, obs, attempt)
        except Exception as exc:
            raw = {
                "aligned": False,
                "corrections": [0.0, 0.0, 0.0],
                "reason": f"alignment callback error: {type(exc).__name__}: {exc}",
                "source": "rules(fallback)",
            }
        if raw is None:
            return True
        if isinstance(raw, dict):
            aligned = bool(raw.get("aligned", False))
            raw_corr = raw.get("corrections", [0.0, 0.0, 0.0])
            reason = str(raw.get("reason", ""))
            source = str(raw.get("source", ""))
            evidence = str(raw.get("evidence", ""))
            model = str(raw.get("model", ""))
            try:
                confidence = float(raw.get("confidence", 0.0) or 0.0)
            except (TypeError, ValueError):
                confidence = 0.0
        else:
            aligned = bool(getattr(raw, "aligned", False))
            raw_corr = getattr(raw, "corrections", [0.0, 0.0, 0.0])
            reason = str(getattr(raw, "reason", ""))
            source = str(getattr(raw, "source", ""))
            evidence = str(getattr(raw, "evidence", ""))
            model = str(getattr(raw, "model", ""))
            try:
                confidence = float(getattr(raw, "confidence", 0.0) or 0.0)
            except (TypeError, ValueError):
                confidence = 0.0
        try:
            corr = np.asarray(raw_corr, dtype=float).reshape(-1)
        except (TypeError, ValueError):
            corr = np.zeros(3, dtype=float)
        if corr.size < 3:
            corr = np.pad(corr, (0, 3 - corr.size))
        corr = np.clip(corr[:3], -0.05, 0.05)
        corr[2] = 0.0
        if aligned:
            corr = np.zeros(3, dtype=float)
        record = {
            "step_index": step_index,
            "attempt": attempt,
            "aligned": aligned,
            "corrections": [float(v) for v in corr],
            "tcp": [float(v) for v in np.asarray(obs.tcp, dtype=float).reshape(3)],
            "reason": reason,
            "confidence": float(np.clip(confidence, 0.0, 1.0)),
            "evidence": evidence,
            "source": source,
            "model": model,
        }
        self.alignment_history.append(record)
        extra = ""
        if not aligned and float(np.linalg.norm(corr)) >= 1e-4:
            extra = f" · 请求修正 Δ={np.round(corr, 4).tolist()} m"
        self._log(
            "align",
            f"对齐确认 #{attempt}（预放置悬停）: "
            + ("通过" if aligned else "未通过")
            + (f" · {reason}" if reason else "")
            + extra,
        )
        corrections_used = sum(
            1 for item in previous if item.get("applied") and not item.get("raise")
        )
        raises_used = sum(1 for item in previous if item.get("raise"))
        if aligned:
            record["applied"] = False
            self._log("align", "对齐已确认：慢速下降 → 稳定 → 松开")
            return True
        current_tcp = np.asarray(obs.tcp, dtype=float).reshape(3)
        need_raise = float(np.linalg.norm(corr)) < 1e-4 or (
            corrections_used >= self.max_align_corrections
        )
        if need_raise and raises_used < self.max_align_raises:
            # Occluded/low-hover case: the held cube or fingers hide the target
            # top face. Lift the hover by 4 cm so the target's edges become
            # visible, then ask the alignment supervisor again.
            raise_target = current_tcp + np.array([0.0, 0.0, 0.04], dtype=float)
            raise_target = np.clip(
                raise_target, self.sim.workspace_min[:3], self.sim.workspace_max[:3]
            )
            if float(np.linalg.norm(raise_target - current_tcp)) >= 0.005:
                record["applied"] = True
                record["raise"] = True
                self._phases.insert(
                    self._phase_index,
                    _Phase(
                        "align_raise",
                        "move",
                        target_xyz=raise_target,
                        gripper=1.0,
                        tolerance=0.006,
                        waypoints=_cartesian_waypoints(current_tcp, raise_target, steps=3),
                        speed_scale=0.60,
                    ),
                )
                self._log(
                    "align",
                    f"对齐视野不足，抬升悬停 4cm 复看: TCP={np.round(current_tcp, 3).tolist()} → "
                    f"{np.round(raise_target, 3).tolist()}",
                )
                return True
        if need_raise:
            self._log(
                "warn",
                f"对齐未确认（{reason or '无可用修正'}），保持夹爪闭合、不释放并重规划",
            )
            self._abort_step(
                step,
                f"alignment not confirmed: {reason or 'supervisor rejected without correction'}",
                obs,
            )
            return False

        target = current_tcp + corr
        target = np.clip(target, self.sim.workspace_min[:3], self.sim.workspace_max[:3])
        # Shift every remaining phase (slow descent, retreat) by the same delta so
        # the eventually released pose is corrected, not just the hover pose.
        for phase in self._phases[self._phase_index:]:
            if phase.target_xyz is not None:
                phase.target_xyz = np.asarray(phase.target_xyz, dtype=float) + corr
            if phase.waypoints:
                phase.waypoints = [
                    np.asarray(w, dtype=float) + corr for w in phase.waypoints
                ]
        if self._place_target_pos is not None:
            self._place_target_pos = np.asarray(self._place_target_pos, dtype=float) + corr
        self._phases.insert(
            self._phase_index,
            _Phase(
                "align_correct",
                "move",
                target_xyz=target,
                gripper=1.0,
                tolerance=0.006,
                waypoints=_cartesian_waypoints(current_tcp, target, steps=4),
                speed_scale=0.60,
            ),
        )
        record["applied"] = True
        self._log(
            "align",
            f"慢速微调: TCP={np.round(current_tcp, 3).tolist()} → {np.round(target, 3).tolist()}",
        )
        return True

    def _step_failure_reason(self, step: DemoPlanStep) -> str:
        if not self._was_reachable:
            return "unreachable target"
        if step.type == "pick":
            return "grasp not acquired (object did not lift with the gripper)"
        if step.type == "place":
            return "object did not reach the placement target"
        if step.type == "push":
            return "object did not reach the push goal"
        if step.type == "move":
            return "TCP did not reach the move target"
        return f"{step.type} step failed"

    def _step_succeeded(self, step: DemoPlanStep, obs: Any) -> bool:
        if not self._was_reachable:
            return False
        if step.type == "move":
            target = self._resolved_move_xyz
            if target is None:
                return False
            return float(np.linalg.norm(obs.tcp - target)) <= 0.04
        if step.type == "pick":
            # Verified from state: the target object must have moved up with the
            # closed gripper, not just "we sent a pick command".
            if self._pick_target_pos is None:
                return False
            pos = self.sim.tracked_object_position()
            if pos is None:
                pos = self.sim.last_grasped_position()
            if pos is None:
                return False
            return float(pos[2]) > float(self._pick_target_pos[2]) + 0.01
        if step.type == "place":
            target = self._place_target_pos
            if target is None:
                name = str(step.params.get("target", ""))
                resolved = _resolve_target(name, obs.targets)
                if resolved is None:
                    return False
                _tcp, target = _release_tcp_target(
                    self.sim, name, resolved, _place_offset_xy(step)
                )
            pos = self.sim.last_grasped_position()
            if pos is None:
                return False
            delta = np.asarray(pos, dtype=float).reshape(3) - np.asarray(target, dtype=float).reshape(3)
            # Horizontal accuracy plus the resting height: an object dropped
            # next to the stack (or off it) must not count as placed.
            return float(np.linalg.norm(delta[:2])) <= 0.08 and abs(float(delta[2])) <= 0.035
        if step.type == "push":
            try:
                goal = np.asarray(step.params["goal_xyz"], dtype=float).reshape(3)
            except (KeyError, TypeError, ValueError):
                return False
            positions = self.sim.movable_object_positions()
            if not positions:
                return False
            nearest = min(
                float(np.linalg.norm(np.asarray(pos, dtype=float).reshape(-1)[:2] - goal[:2]))
                for pos in positions
            )
            return nearest <= 0.04
        if step.type == "home":
            return float(np.max(np.abs(obs.q - self.sim.home_q))) <= 0.10
        if step.type == "grip":
            value = float(step.params.get("value", 0.0))
            if abs(obs.gripper - value) <= 0.10:
                return True
            # Grippers stall well before the commanded limit when they close on
            # an object (robotiq on a cube reads ~0.57), and multi-DoF hands
            # saturate early: accept a gripper that is clearly in the requested
            # state instead of demanding the exact target.
            if value >= 0.5:
                return float(obs.gripper) >= 0.35
            return float(obs.gripper) <= 0.65
        if step.type in ("wait", "stop"):
            return True
        return False

    # ---- control tick ---------------------------------------------------
    def _acquire_chunk(self, obs: Any, skill: str) -> None:
        chunk = self.expert.sample(
            obs.q,
            obs.qd,
            self._q_ref,
            generator=self._generator,
            skill=skill,
        )
        positions = np.asarray(chunk.positions, dtype=float).copy()
        baseline = _baseline_chunks(obs.q, self._q_ref, positions.shape[0])
        # Keep the expert's chunk but clamp its residual around the joint-space
        # interpolation so under-trained heads cannot pull the arm off target.
        residual = np.clip(positions - baseline, -MAX_RESIDUAL_RAD, MAX_RESIDUAL_RAD)
        chunk_playback = baseline + residual
        # Settle exactly on the IK target at the end of each chunk so the
        # closed loop converges instead of orbiting the goal.
        chunk_playback[-1] = np.asarray(self._q_ref, dtype=float)
        self._buffer = chunk_playback
        self._cursor = 0
        self._slow_hold = 0
        self.chunk_count += 1
        self._step_phase_chunks += 1

    def _phase_complete(self, phase: _Phase, obs: Any) -> bool:
        if phase.kind == "move":
            if float(np.max(np.abs(obs.qd))) > SETTLE_VELOCITY_RAD_S:
                return False
            if phase.waypoints:
                if not self._waypoint_complete:
                    return False
                final = np.asarray(phase.waypoints[-1], dtype=float).reshape(3)
                return float(np.linalg.norm(obs.tcp - final)) <= phase.tolerance
            if phase.q_reference is not None:
                return float(np.max(np.abs(obs.q - phase.q_reference))) <= phase.tolerance
            if phase.target_xyz is not None:
                return float(np.linalg.norm(obs.tcp - phase.target_xyz)) <= phase.tolerance
            return True
        if phase.kind == "grip":
            # Closing on an object stalls the fingers before the fully closed
            # position (obs.gripper hovers around 0.6-0.7), so do not wait for
            # the raw target: stop as soon as the fingers had time to seat.
            reached = abs(obs.gripper - self._grip_target) <= 0.08
            seated = self._phase_time >= (0.5 if self._grip_target > 0.5 else 1.0)
            return reached or seated
        if phase.kind == "wait":
            return self._phase_time >= phase.duration_s
        if phase.kind == "stop":
            return float(np.max(np.abs(obs.qd))) <= 0.05 or self._phase_time >= 0.5
        return True

    def _blend(
        self, previous: np.ndarray, target: np.ndarray, rate_scale: float = 1.0
    ) -> np.ndarray:
        delta = np.asarray(target, dtype=float).reshape(-1) - previous
        scale = max(0.15, min(1.0, float(rate_scale)))
        max_step = MAX_COMMAND_RATE_RAD_S * self.control_dt * scale
        if float(np.max(np.abs(delta))) > max_step:
            delta = np.clip(delta, -max_step, max_step)
        return np.clip(previous + delta, self.sim.joint_low, self.sim.joint_high)

    def tick(self, control_steps: int = 1) -> bool:
        """Advance the simulation by `control_steps` control ticks; keep running returns True."""
        if self.completed or self.aborted or self.plan is None:
            return False
        for _ in range(max(1, int(control_steps))):
            if not self._tick_once():
                break
        return not self.completed and not self.aborted

    def _tick_once(self) -> bool:
        assert self.plan is not None
        if self.aborted:
            return False
        obs = self.sim.observe()
        if self._current_phase is None and self._current_step is None:
            if self._step_index >= len(self.plan.steps):
                self.completed = True
                self._log("done", "全部技能执行完成")
                return False
            step = self.plan.steps[self._step_index]
            self._begin_step(step, obs)
            if self._current_phase is None and self._current_step is not None:
                # Skill had no concrete phases (unreachable or unresolved target).
                if self._step_index >= len(self.plan.steps):
                    self.completed = True
                    self._log("done", "全部技能执行完成")
                    return False
                return True

        phase = self._current_phase
        if phase is None:
            return True

        if phase.kind in ("grip", "wait", "stop"):
            # Hold the pose where the gripper operates: no new chunks, no drift
            # while the fingers close/open on the object.
            row = np.asarray(self._q_ref, dtype=float)
        else:
            # Stop re-acquiring chunks once a move phase is inside the reaching
            # tolerance: the last chunk row already sits on the IK target and the
            # rate limiter can finish the remaining few millimetres smoothly.
            waypoint_target = self._current_waypoint_target()
            near_goal = False
            if self._buffer is not None and self._cursor >= len(self._buffer):
                if waypoint_target is not None:
                    near_goal = float(np.linalg.norm(obs.tcp - waypoint_target)) <= max(phase.tolerance * 2.0, 0.04)
                elif phase.q_reference is not None:
                    near_goal = float(np.max(np.abs(obs.q - phase.q_reference))) <= max(phase.tolerance * 2.0, 0.06)
            if near_goal:
                row = np.asarray(self._q_ref, dtype=float)
                self._slow_hold = 0
            else:
                if self._buffer is None or self._cursor >= len(self._buffer):
                    self._acquire_chunk(obs, phase.name)
                    self._slow_hold = 0
                assert self._buffer is not None
                scale = max(0.15, min(1.0, float(getattr(phase, "speed_scale", 1.0))))
                if scale < 0.999:
                    # Slow phases hold each action-chunk row proportionally
                    # longer in addition to the lower rate limit.  This makes
                    # the final approach/descent visibly gentle instead of
                    # merely capping joint speed inside a fast chunk.
                    hold = max(1, int(round(1.0 / scale)))
                    if self._slow_hold > 0:
                        last_index = max(0, min(self._cursor - 1, len(self._buffer) - 1))
                        row = self._buffer[last_index]
                        self._slow_hold -= 1
                    else:
                        row = self._buffer[self._cursor]
                        self._cursor += 1
                        self._slow_hold = hold - 1
                else:
                    row = self._buffer[self._cursor]
                    self._cursor += 1
        scale = max(0.15, min(1.0, float(getattr(phase, "speed_scale", 1.0))))
        self._last_command = self._blend(self._last_command, row, rate_scale=scale)
        gripper_cmd = self._grip_target if phase.kind != "stop" else obs.gripper
        action = self.sim.action_for(self._last_command, gripper_cmd)
        if self.on_transition is not None:
            try:
                self.on_transition(
                    obs,
                    {
                        "action": np.concatenate(
                            [
                                np.asarray(self._last_command, dtype=float).reshape(-1),
                                [float(gripper_cmd)],
                            ]
                        ).astype(np.float32),
                        "q_target": np.asarray(self._q_ref, dtype=float).reshape(-1).copy(),
                        "step": self._current_step,
                        "phase": phase.name,
                    },
                )
            except Exception as exc:  # recording must never break control
                self._log("warn", f"轨迹记录失败: {exc}")
        obs, _info = self.sim.step(action)
        self.sim_time = obs.time
        self._phase_time += self.control_dt

        # Track progress so a blocked/slow phase cannot hang forever.
        if phase.kind == "move":
            # Slow alignment phases move only a few millimetres per control
            # window; scale the progress threshold and stall timeout instead
            # of mistaking an intentional gentle descent for a blocked arm.
            speed = max(0.2, min(1.0, float(getattr(phase, "speed_scale", 1.0))))
            progress_tol = min(0.01, max(0.002, 0.01 * speed))
            progress_ref = self._phase_progress_tcp
            if progress_ref is not None and float(np.linalg.norm(obs.tcp - progress_ref)) > progress_tol:
                self._phase_progress_tcp = np.asarray(obs.tcp, dtype=float).reshape(3).copy()
                self._phase_stall_time = 0.0
            else:
                self._phase_stall_time += self.control_dt

        if phase.kind == "move" and phase.waypoints and not self._waypoint_complete:
            waypoint_target = self._current_waypoint_target()
            if waypoint_target is not None:
                if (
                    float(np.linalg.norm(obs.tcp - waypoint_target)) <= max(phase.tolerance, 0.015)
                    and float(np.max(np.abs(obs.qd))) <= SETTLE_VELOCITY_RAD_S
                ):
                    self._advance_waypoint(obs)

        if self._phase_complete(phase, obs):
            self._finish_phase(obs)
        elif phase.kind == "move" and (
            self._phase_stall_time
            >= self.stall_seconds / max(0.2, min(1.0, float(getattr(phase, "speed_scale", 1.0))))
            or self._phase_time >= self.max_phase_seconds
        ):
            self._handle_stall(phase, obs)
        if self.aborted:
            return False
        if self._current_phase is None and self._current_step is None:
            if self._step_index >= len(self.plan.steps):
                self.completed = True
                self._log("done", "全部技能执行完成")
                return False
        if self.chunk_count > self.max_chunks:
            self.completed = True
            self.failed_reason = "max chunks exceeded"
            self._log("error", self.failed_reason)
            return False
        return True

    # ---- reporting -------------------------------------------------------
    def metrics(self) -> dict[str, Any]:
        succeeded = sum(1 for outcome in self.step_outcomes if outcome.success)
        legacy_success = bool(self.step_outcomes) and succeeded == len(self.step_outcomes)
        verified = getattr(self, "verified_success", None)
        return {
            "success": legacy_success if verified is None else bool(verified),
            "verified_success": verified,
            "steps": len(self.step_outcomes),
            "steps_succeeded": succeeded,
            "chunks": self.chunk_count,
            "simulation_time_s": float(self.sim_time),
            "env": self.sim.env_name,
            "plan_source": self.plan.source if self.plan is not None else "",
            "task_success": bool(self.sim.task_success),
        }
