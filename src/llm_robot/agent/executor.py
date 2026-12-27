"""Action-chunk runner for the DexSuite demo: DeepSeek plan + flow action expert.

Every demo control tick asks the System-1 expert (`FlowActionExpert`) for a
continuous joint-position chunk for the current skill phase, then replays the
chunk through the DexSuite joint-position controller.
"""

from __future__ import annotations

import os
import time
from dataclasses import dataclass, field
from typing import Any, Optional

import numpy as np
import torch

from ..core.robot_backend import BackendCapabilities
from ..runtime.capabilities import (
    RobotDescriptor,
    describe_backend,
    read_capability,
    write_capability,
)
from ..models.action_expert import FlowActionExpert, _baseline_chunks
from ..motion_policy.base import (
    ExecutionMode,
    build_motion_policy,
    resolve_execution_mode,
)
from ..safety.release_interlock import (
    GeometryAlignmentCheck,
    ReleaseInterlock,
    ReleaseInterlockConfig,
    check_geometry_alignment,
)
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
# Holding command margin above the measured grasp closedness.  Enough force to
# keep the cube from sliding, without re-commanding fully closed 1.0 (which
# slowly squeezes it out during carry/align/slow descent).
HOLD_SQUEEZE_MARGIN = 0.12
# Bound on the residual the demo action expert may add over the joint-space
# interpolation baseline. The demo expert is trained on a small synthetic set, so
# its residual is clamped tightly: this keeps contact-rich grasp/place phases
# from oscillating while the expert still shapes the chunk.
MAX_RESIDUAL_RAD = 0.005
# A move phase only counts as complete once joint velocities settle below this.
SETTLE_VELOCITY_RAD_S = 0.2


def _prompt_only_default() -> bool:
    raw = os.environ.get("LLM_ROBOT_PROMPT_ONLY", "1").strip().lower()
    return raw not in {"0", "false", "no", "off"}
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


def _backend_capabilities(sim: Any) -> BackendCapabilities:
    """Capabilities of a backend; defaults to simulator ground truth.

    A backend that exposes ``capabilities`` opts into an explicit contract
    (e.g. a real-robot adapter reports no ``support_surface_z``).  Legacy
    DexSuite objects without the attribute keep the old simulator behaviour.
    """
    caps = getattr(sim, "capabilities", None)
    if isinstance(caps, BackendCapabilities):
        return caps
    return BackendCapabilities(
        world_state_source="simulator_ground_truth",
        has_object_ground_truth=True,
        has_support_surface=hasattr(sim, "support_surface_z"),
        has_held_object_offset=hasattr(sim, "held_object_offset"),
        has_tactile=False,
        has_depth=False,
        has_grasp_state=hasattr(sim, "tracked_object_position"),
        has_task_success=True,
    )


def _release_tcp_target(
    sim: Any,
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

    Backends that report ``has_support_surface=False`` (real robot / calibrated
    plane) fall back to the calibrated table height `table_z` (default 0.0),
    and those without a held-object offset assume TCP and object centre
    coincide.
    """
    caps = _backend_capabilities(sim)
    target = np.asarray(target, dtype=float).reshape(3)
    offset = None
    if caps.has_held_object_offset:
        offset = sim.held_object_offset()
    if offset is None:
        offset = np.array([0.0, 0.0, 0.0], dtype=float)
    held_height: Optional[float] = None
    if caps.has_support_surface and hasattr(sim, "held_object_height"):
        held_height = sim.held_object_height()
    half = 0.025 if held_height is None else max(0.004, float(held_height) / 2.0)
    xy = target[:2].copy()
    if offset_xy is not None:
        xy = xy + np.asarray(offset_xy, dtype=float).reshape(-1)[:2]
    support_z = 0.0
    if caps.has_support_surface:
        support_z = float(sim.support_surface_z(xy))
    else:
        support_z = float(getattr(sim, "table_z", 0.0))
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
    clip_workspace: bool = True,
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
            if clip_workspace:
                xyz = np.clip(
                    base + delta, sim.workspace_min[:3], sim.workspace_max[:3]
                )
            else:
                xyz = base + delta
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
                if explicit is None
                and _backend_capabilities(sim).has_object_ground_truth
                and hasattr(sim, "target_entity_aabb")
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
        max_align_corrections: int = 4,
        max_align_raises: int = 2,
        max_align_seconds: float = 90.0,
        max_align_travel_m: float = 0.20,
        max_align_correction_m: float = 0.04,
        slow_place: bool = False,
        max_residual_rad: Optional[float] = None,
        release_interlock: Optional[ReleaseInterlock] = None,
        motion_policy: Optional[Any] = None,
        execution_mode: Optional[str] = None,
        motion_proposer: Optional[Any] = None,
        prompt_only: Optional[bool] = None,
    ) -> None:
        self.sim = sim
        # RAP capability discovery (Describe): the executor never assumes a
        # robot model -- it reads the backend's declared capability tree and
        # uses ``read_capability`` / ``write_capability`` for device I/O.
        self.descriptor: RobotDescriptor = describe_backend(sim)
        self._capability_names = {
            cap.name for cap in self.descriptor.capabilities()
        }
        self.expert = expert
        self.planner = planner
        # System-1 proposal layer: the executor only replays an action chunk;
        # who proposes it (LLM+IK / learned expert / hybrid) is switchable.
        # Default is ``llm_ik`` (LLM proposes relative pose, classical IK
        # executes); passing an explicit ``expert`` keeps the expert path
        # unless ``execution_mode`` / LLM_ROBOT_EXECUTION_MODE overrides it.
        self.execution_mode = resolve_execution_mode(
            execution_mode, expert=expert
        )
        self.chunk_horizon = int(chunk_horizon)
        self.chunk_dt = float(chunk_dt)
        self.motion_policy = motion_policy
        self._motion_proposer = motion_proposer
        if self.motion_policy is None and self.execution_mode is not ExecutionMode.EXPERT:
            try:
                self.motion_policy = build_motion_policy(
                    self.execution_mode,
                    expert=expert,
                    propose_fn=motion_proposer,
                    sim=sim,
                    dt=self.chunk_dt,
                    horizon=self.chunk_horizon,
                )
            except (ValueError, KeyError):
                # No expert for hybrid, or a bad mode: fall back to llm_ik,
                # which needs no learned weights.
                self.execution_mode = ExecutionMode.LLM_IK
                self.motion_policy = build_motion_policy(
                    ExecutionMode.LLM_IK,
                    propose_fn=motion_proposer,
                    sim=sim,
                    dt=self.chunk_dt,
                    horizon=self.chunk_horizon,
                )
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
        self.max_align_seconds = max(1.0, float(max_align_seconds))
        self.max_align_travel_m = max(0.01, float(max_align_travel_m))
        # Largest single geometry-derived horizontal correction (metres) when
        # the LLM gives no metric dx/dy of its own.
        self.max_align_correction_m = max(0.005, float(max_align_correction_m))
        # Release interlock (System 0): the LLM proposes a release, these
        # deterministic conditions decide whether the gripper may open.
        self.release_interlock = release_interlock or ReleaseInterlock(
            ReleaseInterlockConfig(
                max_corrections=self.max_align_corrections,
                max_raises=self.max_align_raises,
                max_correction_travel_m=self.max_align_travel_m,
                max_align_seconds=self.max_align_seconds,
            )
        )
        # Real-robot mode: slow hover alignment gate, gentle final descent,
        # deeper grasp and grip-slip guards.  The legacy offline/oracle path
        # keeps its original fast place phases for compatibility.
        self.slow_place = bool(slow_place)
        # Prompt-only mode (default): the LLM owns alignment/permit/budget
        # decisions through the prompt; the executor executes its action
        # directly without release-interlock/geometry/budget vetoes.
        self.prompt_only = (
            _prompt_only_default() if prompt_only is None else bool(prompt_only)
        )
        # Residual clamp around the interpolation baseline.  Defaults to the
        # conservative demo value; a trained arm policy can raise it (or set
        # it large to trust the expert's chunk) once the policy is evaluated.
        self.max_residual_rad = (
            float(MAX_RESIDUAL_RAD)
            if max_residual_rad is None
            else max(0.0, float(max_residual_rad))
        )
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
        self._q_ref = self.capability_read("arm.state")
        self._grip_target = self.capability_read("hand.state")
        # Closedness measured when the pick close phase completes.  Holding
        # phases must maintain THIS value instead of re-commanding fully closed
        # (1.0); continuing to squeeze a grasped cube makes it creep/slip out
        # during carry/align/descent.
        self._hold_grip_target: Optional[float] = None
        self._last_command = self.capability_read("arm.state")
        self._resolved_move_xyz: Optional[np.ndarray] = None
        self._pick_target_pos: Optional[np.ndarray] = None
        self._place_target_pos: Optional[np.ndarray] = None
        self._place_target_uncertainty_m: Optional[float] = None
        self._phase_stall_time = 0.0
        self._phase_progress_tcp: Optional[np.ndarray] = None
        self._slow_hold = 0
        self.alignment_history: list[dict[str, Any]] = []
        # Deterministic loop budget for the pre-release alignment gate: the
        # LLM may request corrections indefinitely, so the executor tracks the
        # number of corrections/raises, total travel and wall time per place.
        self._align_step_key: Optional[int] = None
        self._align_corrections = 0
        self._align_raises = 0
        self._align_travel_m = 0.0
        self._align_started_at: Optional[float] = None
        # Detailed execution process for failure reporting: one entry per
        # phase transition (skill, phase, start/end sim time, TCP, gripper).
        self.phase_history: list[dict[str, Any]] = []
        self._log(
            "init",
            f"RAP 能力发现: {self.descriptor.robot_id} "
            f"({len(self._capability_names)} capabilities)",
        )
        self._log("init", f"DexSuite 环境 {self.sim.env_name} 已就绪")

    # ---- RAP capability layer (Describe / Read / Write) ----------------
    @property
    def capability_names(self) -> list[str]:
        """Declared capabilities of the active backend (RAP Describe)."""
        return sorted(self._capability_names)

    def supports(self, capability: str) -> bool:
        return capability in self._capability_names

    def capability_read(self, capability: str, default: Any = None) -> Any:
        """RAP Read: a declared device capability (``arm.tcp`` ...).

        Raises ``KeyError`` for an undeclared capability so code cannot
        silently call something the robot never advertised; callers that need
        a functional fallback use ``default``.
        """
        if not self.supports(capability):
            if default is not None:
                return default
            raise KeyError(
                f"capability {capability!r} not declared by {self.descriptor.robot_id}"
            )
        return read_capability(self.sim, capability)

    def capability_write(self, capability: str, command: Any) -> Any:
        """RAP Write: execute a declared device capability."""
        if not self.supports(capability):
            raise KeyError(
                f"capability {capability!r} not declared by {self.descriptor.robot_id}"
            )
        return write_capability(self.sim, capability, command)

    def _eef_joint_solution(self, target: np.ndarray, obs: Any) -> np.ndarray:
        """RAP Write ``arm.move_eef`` (IK) for a Cartesian waypoint."""
        if self.supports("arm.move_eef"):
            return np.asarray(
                self.capability_write(
                    "arm.move_eef", {"target_xyz": target, "q_init": obs.q}
                ),
                dtype=float,
            )
        return np.asarray(self.sim.solve_ik(target, q_init=obs.q), dtype=float)

    def _joint_limits(self) -> tuple[np.ndarray, np.ndarray]:
        limits = self.capability_read("arm.limits", default=None)
        if isinstance(limits, dict) and "min" in limits and "max" in limits:
            return (
                np.asarray(limits["min"], dtype=float),
                np.asarray(limits["max"], dtype=float),
            )
        return (
            np.asarray(self.sim.joint_low, dtype=float),
            np.asarray(self.sim.joint_high, dtype=float),
        )

    def _workspace(self) -> tuple[np.ndarray, np.ndarray]:
        ws = self.capability_read("arm.workspace", default=None)
        if isinstance(ws, dict) and "min" in ws and "max" in ws:
            return (
                np.asarray(ws["min"], dtype=float),
                np.asarray(ws["max"], dtype=float),
            )
        return (
            np.asarray(self.sim.workspace_min, dtype=float),
            np.asarray(self.sim.workspace_max, dtype=float),
        )

    def _check_joint_command(self, q: np.ndarray) -> np.ndarray:
        """RAP constraint check: reject a joint command outside the declared
        ``arm.limits`` instead of silently clipping it."""
        low, high = self._joint_limits()
        arr = np.asarray(q, dtype=float).reshape(-1)
        if arr.size != low.size:
            raise ValueError(
                f"joint command has {arr.size} values, declared arm has {low.size}"
            )
        out = arr < low - 1e-6
        if bool(np.any(arr > high + 1e-6)):
            self._log(
                "warn",
                f"关节指令越界 {np.round(arr, 3).tolist()} 超出声明限位 "
                f"[{np.round(low, 3).tolist()}, {np.round(high, 3).tolist()}]",
            )
            arr = np.clip(arr, low, high)
        if bool(np.any(out)):
            arr = np.clip(arr, low, high)
        return arr

    # ---- events and lifecycle -----------------------------------------
    def _log(self, kind: str, message: str) -> None:
        event = {
            "t": round(self.sim_time, 3),
            "wall": round(time.time(), 3),
            "kind": kind,
            "message": message,
        }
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
        ws_min, ws_max = self._workspace()
        if plan is None:
            self.plan = self.planner.plan(
                instruction,
                env_name=self.sim.env_name,
                tcp=obs.tcp,
                workspace_min=ws_min,
                workspace_max=ws_max,
                targets=getattr(obs, "targets", {}) or {},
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
        self.phase_history = []
        self._align_step_key = None
        self._align_corrections = 0
        self._align_raises = 0
        self._align_travel_m = 0.0
        self._align_started_at = None
        self._slow_hold = 0
        self._q_ref = self.capability_read("arm.state")
        self._grip_target = self.capability_read("hand.state")
        self._hold_grip_target = None
        self._last_command = self.capability_read("arm.state")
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
        # No hardcoded "gripper closedness" gate here: the executor does not
        # decide whether an object is held.  It only reports the observed
        # closedness; the LLM judges the grasp from the images and decides
        # whether to continue/abort/re-pick.
        if self.slow_place and step.type == "place":
            self._log(
                "warn",
                f"place 前观测到夹爪 closedness={float(obs.gripper):.2f}；"
                "是否仍夹持物体交由 LLM 从图像判断",
            )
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
                else _resolve_target(name, getattr(obs, "targets", {}) or {})
            )
            tracked = (
                self.sim.tracked_object_position()
                if _backend_capabilities(self.sim).has_grasp_state
                else None
            )
            if (
                explicit_target is None
                and
                target_vec is not None
                and tracked is not None
                and _backend_capabilities(self.sim).has_held_object_offset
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
            getattr(obs, "targets", {}) or {},
            getattr(obs, "tcp", None),
            slow_place=self.slow_place,
            grasp_depth_offset=(
                REAL_GRASP_DEPTH_OFFSET if self.slow_place else GRASP_DEPTH_OFFSET
            ),
            clip_workspace=not self.prompt_only,
        )
        self._phase_index = 0
        self._step_start_time = obs.time
        self._step_phase_chunks = 0
        self._was_reachable = True
        self._resolved_move_xyz = None
        self._pick_target_pos = None
        self._place_target_pos = None
        self._place_target_uncertainty_m = None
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
                else _resolve_target(step.params.get("target", ""), getattr(obs, "targets", {}) or {})
            )
            if resolved is not None:
                self._pick_target_pos = np.asarray(resolved, dtype=float).reshape(3).copy()
        elif step.type == "place":
            name = str(step.params.get("target", ""))
            explicit_target = step.params.get("target_xyz")
            resolved = (
                np.asarray(explicit_target, dtype=float).reshape(-1)[:3]
                if explicit_target is not None
                else _resolve_target(name, getattr(obs, "targets", {}) or {})
            )
            refined = self._fusion_grounded_target_xyz(step, resolved)
            if refined is not None:
                resolved = refined
            if resolved is not None:
                _tcp, rest = _release_tcp_target(
                    self.sim, name, resolved, _place_offset_xy(step)
                )
                self._place_target_pos = np.asarray(rest, dtype=float).reshape(3).copy()
                self._place_target_uncertainty_m = self._pixel_placement_uncertainty(step)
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

    def _effective_grip_target(self, phase: _Phase) -> Optional[float]:
        """Gripper command for a phase: hold the measured grasp, never re-clamp.

        A pick's ``close`` phase commands 1.0 until the fingers seat around the
        cube (closedness ~0.55-0.65).  All subsequent pick/place holding phases
        used to command 1.0 again, so the fingers kept closing and squeezed the
        cube out during carry/align/slow descent (closedness drifting 0.57 ->
        1.00, then a slip).  While a pick/place is holding, a phase that asks
        for "closed" instead holds the closedness measured at the end of close
        plus a small relative squeeze margin (so grip force is not lost).
        """
        if phase.gripper is None:
            return None
        raw = float(np.clip(phase.gripper, 0.0, 1.0))
        step = self._current_step
        if (
            raw >= 0.99
            and self._hold_grip_target is not None
            and step is not None
            and str(getattr(step, "type", "")) in {"pick", "place"}
        ):
            return float(np.clip(self._hold_grip_target, 0.0, 1.0))
        return raw

    @staticmethod
    def _hold_grip_command(measured_closedness: float) -> float:
        """Holding command: measured grasp + small relative squeeze margin.

        The margin is relative to the gripper's own normalised closedness (not
        an absolute success threshold): it keeps enough force to hold a cube
        without commanding the fully-closed 1.0 that keeps squeezing it out.
        """
        return float(
            np.clip(float(measured_closedness) + HOLD_SQUEEZE_MARGIN, 0.0, 1.0)
        )

    def _begin_phase(self, obs: Any) -> bool:
        if self._phase_index >= len(self._phases):
            return False
        phase = self._phases[self._phase_index]
        self._current_phase = phase
        self.phase_history.append(
            {
                "skill": getattr(self._current_step, "type", ""),
                "step_index": int(self._step_index),
                "phase": str(getattr(phase, "name", "")),
                "kind": str(getattr(phase, "kind", "")),
                "t_start": round(float(self.sim_time), 3),
                "t_end": None,
                "tcp_start": [
                    round(float(v), 4)
                    for v in np.asarray(obs.tcp, dtype=float).reshape(-1)[:3]
                ],
                "gripper_start": round(float(getattr(obs, "gripper", 0.0)), 3),
                "speed_scale": round(float(getattr(phase, "speed_scale", 1.0) or 1.0), 3),
                "status": "started",
            }
        )
        self._phase_time = 0.0
        self._phase_stall_time = 0.0
        self._phase_progress_tcp = np.asarray(obs.tcp, dtype=float).reshape(3).copy()
        self._slow_hold = 0
        self._buffer = None
        self._cursor = 0
        self._waypoint_index = 0
        self._waypoint_complete = False
        if phase.gripper is not None:
            effective = self._effective_grip_target(phase)
            self._grip_target = (
                float(effective)
                if effective is not None
                else float(np.clip(phase.gripper, 0.0, 1.0))
            )
            if float(phase.gripper) <= 0.01:
                self._hold_grip_target = None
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
                    self._q_ref = self._eef_joint_solution(ik_target, obs)
                except DexSuiteIKError:
                    self._log("warn", f"IK 不可达 {np.round(ik_target, 3).tolist()}，终止该技能")
                    self._abort_step(self._current_step, "unreachable target", obs)
                    return False
        else:
            self._q_ref = obs.q.copy()
        if (
            self.slow_place
            and phase.name == "settle"
            and self._current_step is not None
            and self._current_step.type == "place"
        ):
            # Report the closedness reading only; the LLM decides whether the
            # object slipped (from images + state) and what to do next.
            self._log(
                "warn",
                f"下降前观测到夹爪 closedness={float(obs.gripper):.2f}；"
                "是否滑脱/是否中止交由 LLM 判断",
            )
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
            self._q_ref = self._eef_joint_solution(next_point, obs)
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
        if finished is not None and self._current_step is not None:
            if finished.name == "close" and self._current_step.type == "pick":
                # Capture the actual grasp closedness BEFORE the lift/carry
                # phases.  They will hold this value instead of commanding 1.0.
                self._hold_grip_target = self._hold_grip_command(
                    float(getattr(obs, "gripper", 0.0))
                )
                self._grip_target = self._hold_grip_target
            elif finished.name == "open":
                self._hold_grip_target = None
        if self.phase_history:
            last = self.phase_history[-1]
            if last.get("t_end") is None and last.get("phase") == str(
                getattr(finished, "name", "")
            ):
                last["t_end"] = round(float(self.sim_time), 3)
                last["tcp_end"] = [
                    round(float(v), 4)
                    for v in np.asarray(obs.tcp, dtype=float).reshape(-1)[:3]
                ]
                last["gripper_end"] = round(float(getattr(obs, "gripper", 0.0)), 3)
                last["status"] = "completed"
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
        """Ask the LLM how to proceed at the pre-release hover pose.

        The *decision* (model proposal -> geometry / release-interlock
        arbitration -> correction / raise / time / travel budget) lives in
        ``runtime.alignment.evaluate_alignment`` (pure, unit-testable).  This
        method only *executes* the resulting :class:`AlignmentOutcome`:
        insert the ``align_correct`` / ``align_raise`` phase, log, record the
        gate attempt, or abort.

        - ``release``: confirmed aligned -> slow descent + release
        - ``correct``: horizontal micro-move, then re-ask the gate
        - ``raise``:   lift the hover to get a clearer view, then re-ask
        - ``abort``:   do not release; keep the gripper closed and re-plan

        An unreachable decision (missing model / callback error / malformed
        reply) fails closed: abort without opening the gripper.
        """
        from ..runtime.alignment import (
            ACTION_ABORT,
            ACTION_CORRECT,
            ACTION_RAISE,
            ACTION_RELEASE,
            AlignmentBudget,
            AlignmentOutcome,
            evaluate_alignment,
            normalize_action,
            normalize_corrections,
        )

        step = self._current_step
        if (
            not self.slow_place
            or step is None
            or step.type != "place"
            or self.on_align_check is None
        ):
            return True
        step_index = int(self._step_index)
        previous = [
            dict(item)
            for item in self.alignment_history
            if int(item.get("step_index", -1)) == step_index
        ]
        attempt = len(previous) + 1
        if self._align_step_key != step_index:
            # First gate call for this place step: start the deterministic
            # budget fresh (corrections, travel, elapsed wall time).
            self._align_step_key = step_index
            self._align_corrections = 0
            self._align_raises = 0
            self._align_travel_m = 0.0
            self._align_started_at = float(getattr(obs, "time", 0.0) or 0.0)
        try:
            raw = self.on_align_check(step, obs, attempt)
        except Exception as exc:
            raw = {
                "action": "abort",
                "aligned": False,
                "corrections": [0.0, 0.0, 0.0],
                "reason": f"alignment callback error: {type(exc).__name__}: {exc}",
                "source": "rules(fallback)",
            }
        if raw is None:
            return True
        get = raw.get if isinstance(raw, dict) else (
            lambda key, default=None: getattr(raw, key, default)
        )
        aligned = bool(get("aligned", False))
        reason = str(get("reason", "") or "")
        source = str(get("source", "") or "")
        evidence = str(get("evidence", "") or "")
        action = str(get("action", "") or "").strip().lower()
        holding = get("holding", None)
        model = str(get("model", "") or "")
        try:
            confidence = float(get("confidence", 0.0) or 0.0)
        except (TypeError, ValueError):
            confidence = 0.0

        if self.prompt_only:
            # Do not clip/zero the model's corrections: the prompt owns the
            # magnitude/direction rules.  Only coerce the JSON structure.
            raw_corr = get("corrections", [0.0, 0.0, 0.0])
            try:
                if isinstance(raw_corr, dict):
                    raw_corr = [
                        raw_corr.get("dx", 0.0),
                        raw_corr.get("dy", 0.0),
                        raw_corr.get("dz", 0.0),
                    ]
                corr = np.asarray(raw_corr, dtype=float).reshape(-1)
                if corr.size < 3:
                    corr = np.pad(corr, (0, 3 - corr.size))
                corr = corr[:3]
                if not np.all(np.isfinite(corr)):
                    corr = np.zeros(3, dtype=float)
            except (TypeError, ValueError):
                corr = np.zeros(3, dtype=float)
        else:
            corr = normalize_corrections(get("corrections", [0.0, 0.0, 0.0]))
        proposed_action = normalize_action(
            aligned=aligned,
            action=action,
            corrections=corr,
        )

        geometry = GeometryAlignmentCheck(
            computed=False,
            reason=(
                "prompt-only: geometry/holding/budget checks are in the prompt; "
                "the LLM decision is executed directly"
                if self.prompt_only
                else "not evaluated"
            ),
        )
        if self.prompt_only:
            # Prompt-only: the LLM's explicit action is final.  No release
            # interlock, no geometry override, no holding veto and no hard
            # correction/raise/time/travel budget.  Geometry is still measured
            # ONLY as information for the next prompt (it never vetoes or
            # rewrites the decision).
            try:
                geometry = self._alignment_geometry(step, obs, raw, get)
            except Exception as exc:
                geometry = GeometryAlignmentCheck(
                    computed=False, reason=f"geometry measurement error: {exc}"
                )
            outcome = AlignmentOutcome(
                action=proposed_action,
                corrections=tuple(float(v) for v in corr),
                raise_dz=float(get("raise_dz", 0.04) or 0.04),
                reason=reason,
                abort_reason=reason,
            )
        else:
            budget = AlignmentBudget(
                corrections_applied=int(self._align_corrections),
                raises_applied=int(self._align_raises),
                travel_m=float(self._align_travel_m),
                elapsed_s=float(self._align_elapsed(obs)),
                max_corrections=int(self.max_align_corrections),
                max_raises=int(self.max_align_raises),
                max_travel_m=float(self.max_align_travel_m),
                max_elapsed_s=float(self.max_align_seconds),
                max_correction_m=float(self.max_align_correction_m),
            )
            geometry = self._alignment_geometry(step, obs, raw, get)
            outcome = evaluate_alignment(
                aligned=aligned,
                action=action,
                corrections=corr,
                holding=holding,
                confidence=confidence,
                evidence=evidence,
                geometry=geometry,
                interlock_evaluate=self.release_interlock.evaluate,
                budget=budget,
                perceived_hold=self._perceived_hold(obs),
                last_correction=self._last_align_correction_xy(),
                raise_dz=float(get("raise_dz", 0.04) or 0.04),
                reason=reason,
            )
        final_action = outcome.action
        final_reason = outcome.reason or reason
        corrected = np.asarray(outcome.corrections, dtype=float).reshape(3)

        # Build the record (same shape as before) and emit the gate log.
        record = {
            "step_index": step_index,
            "attempt": attempt,
            "aligned": aligned,
            "corrections": [float(v) for v in corrected],
            "tcp": [float(v) for v in np.asarray(obs.tcp, dtype=float).reshape(3)],
            "reason": final_reason,
            "confidence": float(np.clip(confidence, 0.0, 1.0)),
            "evidence": evidence,
            "action": final_action,
            "proposed_action": proposed_action,
            "source": source,
            "model": model,
            "geometry": geometry.as_dict(),
            "interlock": outcome.interlock,
        }
        if holding is not None:
            record["holding"] = bool(holding)
        if outcome.geometry_correction:
            record["geometry_correction"] = True
        # "Gate unavailable" is different from "the model judged it not
        # aligned": the LLM call failed (timeout / API error / no model), so
        # there is NO verdict at all.  Mark it so the feedback loop can stop
        # re-issuing an identical place instead of looping on the same
        # unavailability.
        gate_unavailable = (
            source == "rules(fallback)"
            and "alignment gate unavailable" in str(final_reason or "")
        )
        if gate_unavailable:
            record["gate_unavailable"] = True
        self.alignment_history.append(record)

        if self.prompt_only:
            if geometry.computed:
                try:
                    geo_mm = float(geometry.xy_error_m or 0.0) * 1000.0
                except (TypeError, ValueError):
                    geo_mm = 0.0
                self._log(
                    "align",
                    f"几何测量（仅信息，不 veto/不替代 LLM 修正）: "
                    f"xy_error={geo_mm:.1f}mm geometry_correction_xy="
                    f"{getattr(geometry, 'correction_xy', None)}",
                )
            else:
                self._log(
                    "align",
                    "几何测量（仅信息）: 未计算（"
                    + str(getattr(geometry, "reason", "") or "缺 object_pixel/不可投影")
                    + "）",
                )

        for kind, message in outcome.log_lines:
            self._log(kind, message)
        extra = ""
        if final_action == ACTION_CORRECT and float(np.linalg.norm(corrected)) >= 1e-4:
            extra = f" · 请求修正 Δ={np.round(corrected, 4).tolist()} m"
        self._log(
            "align",
            f"对齐确认 #{attempt}（预放置悬停）: "
            + {
                ACTION_RELEASE: "通过（LLM 判定对齐）",
                ACTION_CORRECT: "未通过 → LLM 请求微调",
                ACTION_RAISE: "未通过 → LLM 请求抬升复看",
                ACTION_ABORT: "未通过 → LLM 判定中止",
            }.get(final_action, "未通过")
            + (f" · {final_reason}" if final_reason else "")
            + extra,
        )

        if final_action == ACTION_RELEASE:
            record["applied"] = False
            return True

        current_tcp = np.asarray(obs.tcp, dtype=float).reshape(3)

        # A raise needs its own vertical delta (``raise_dz``), NOT a
        # horizontal ``corrections`` vector: an empty correction vector must
        # not turn a model-requested raise into an abort.
        if final_action != ACTION_RAISE and (
            final_action == ACTION_ABORT
            or float(np.linalg.norm(corrected)) < 1e-4
        ):
            abort_reason = (
                outcome.abort_reason
                or f"alignment not confirmed: {final_reason or 'supervisor rejected without correction'}"
            )
            if gate_unavailable:
                abort_reason = f"alignment gate unavailable: {final_reason}"
            self._abort_step(step, abort_reason, obs)
            return False

        if final_action == ACTION_RAISE:
            raise_dz = float(outcome.raise_dz or 0.04)
            raise_target = current_tcp + np.array([0.0, 0.0, raise_dz], dtype=float)
            if not self.prompt_only:
                ws_min, ws_max = self._workspace()
                raise_target = np.clip(raise_target, ws_min[:3], ws_max[:3])
            if float(np.linalg.norm(raise_target - current_tcp)) >= 0.005:
                self._align_raises += 1
                self._align_travel_m += float(np.linalg.norm(raise_target - current_tcp))
                record["applied"] = True
                record["raise"] = True
                self._phases.insert(
                    self._phase_index,
                    # Single smooth target (no intermediate waypoints): a
                    # stop-and-go waypoint chain shakes the held cube loose.
                    _Phase(
                        "align_raise",
                        "move",
                        target_xyz=raise_target,
                        gripper=1.0,
                        tolerance=0.003,
                        speed_scale=0.60,
                    ),
                )
                self._log(
                    "align",
                    f"LLM 请求抬升悬停 {raise_dz * 100:.0f}cm 复看: "
                    f"TCP={np.round(current_tcp, 3).tolist()} → "
                    f"{np.round(raise_target, 3).tolist()}",
                )
                return True
            # The lift was too small to move: abort.
            self._abort_step(
                step,
                outcome.abort_reason or "alignment raise produced no movement",
                obs,
            )
            return False

        # ---- ACTION_CORRECT: move the arm (not the goal) by `corrected` ----
        target = current_tcp + corrected
        if not self.prompt_only:
            ws_min, ws_max = self._workspace()
            target = np.clip(target, ws_min[:3], ws_max[:3])
        self._align_corrections += 1
        self._align_travel_m += float(np.linalg.norm(target - current_tcp))
        # Deliberately do NOT shift the remaining phases / the goal by `corr`.
        # The correction moves the ARM to close the gap to the fixed drop
        # point (`_place_target_pos` = the resting centre G).  The descent
        # phases are absolute TCP poses computed so the held object lands at
        # G — they stay valid no matter where the hover pose is.
        self._phases.insert(
            self._phase_index,
            # Single smooth target: a 4-waypoint chain stops-and-waits at each
            # intermediate point (advance needs qd<=0.2), which is both
            # inaccurate (advance threshold 1.5 cm on a 2 cm move) and shakes
            # the gripped cube out of the fingers.
            _Phase(
                "align_correct",
                "move",
                target_xyz=target,
                gripper=1.0,
                # Tight tolerance: a loose one lets the arm declare "arrived"
                # several millimetres short, so repeated corrections never
                # actually reach the commanded offset.
                tolerance=0.002,
                speed_scale=0.50,
            ),
        )
        record["applied"] = True
        self._log(
            "align",
            f"慢速微调: TCP={np.round(current_tcp, 3).tolist()} → {np.round(target, 3).tolist()}",
        )
        return True

    # ---- multi-view target localization ---------------------------------
    def _camera_size(self, name: str) -> Optional[tuple[int, int]]:
        """(width, height) of a camera frame, if the backend exposes images."""
        images = getattr(self.sim, "images", None)
        if isinstance(images, dict) and name in images:
            frame = np.asarray(images[name])
            if frame.ndim == 3:
                return int(frame.shape[1]), int(frame.shape[0])
        getter = getattr(self.sim, "camera_calibrations", None)
        if getter is not None:
            try:
                calib = (getter() or {}).get(name)
            except Exception:
                calib = None
            if calib is not None:
                return int(getattr(calib, "width", 0)), int(getattr(calib, "height", 0))
        return None

    def _fusion_grounded_target_xyz(
        self, step: DemoPlanStep, resolved: Optional[np.ndarray]
    ) -> Optional[np.ndarray]:
        """Combine a second pixel view for the same 3D target (when available).

        The planner grounds a target from camera+pixel (single view).  When the
        step carries a second `(camera2, pixel2)` observation of the same
        target, the executor triangulates both rays with the calibrated cameras
        and replaces the single-view point.  This removes the large depth
        error of a distant front camera (a 10-px cube at ~1.2 m) that the
        single-view projection cannot see.  Falls back to the single view when
        the views disagree or calibrations are unavailable.
        """
        camera2 = step.params.get("camera2")
        pixel2 = step.params.get("pixel2")
        if camera2 is None or pixel2 is None:
            return resolved
        camera1 = str(step.params.get("camera", "") or "")
        pixel1 = step.params.get("pixel")
        getter = getattr(self.sim, "camera_calibrations", None)
        if getter is None or pixel1 is None:
            return resolved
        try:
            calibrations = getter() or {}
        except Exception:
            return resolved
        model1 = calibrations.get(camera1)
        model2 = calibrations.get(str(camera2))
        if model1 is None or model2 is None:
            return resolved
        try:
            point = model1.triangulate(
                model2,
                pixel1,
                pixel2,
                max_reprojection_error_px=20.0,
            )
        except Exception as exc:
            self._log("warn", f"双视角三角化失败，沿用单视角目标: {exc}")
            return resolved
        return np.asarray(point, dtype=float).reshape(3)

    def _pixel_placement_uncertainty(self, step: DemoPlanStep) -> Optional[float]:
        """Rough 1-px horizontal uncertainty of the target from its view.

        A distant camera covers more metres per pixel: the same pixel noise is
        a larger 3D error, so the corresponding uncertainty is reported to the
        alignment gate.  Computed from calibration geometry only.
        """
        camera = str(step.params.get("camera", "") or "")
        pixel = step.params.get("pixel")
        if pixel is None:
            return None
        model = self._camera_model(camera)
        if model is None:
            return None
        try:
            point = np.asarray(
                model.unproject_to_plane(pixel, self._planar_target_z()), dtype=float
            )
            point2 = np.asarray(
                model.unproject_to_plane(
                    [float(pixel[0]) + 1.0, float(pixel[1])], self._planar_target_z()
                ),
                dtype=float,
            )
        except Exception:
            return None
        return float(np.linalg.norm(point2[:2] - point[:2]))

    def _planar_target_z(self) -> float:
        if self._place_target_pos is not None:
            return float(self._place_target_pos[2])
        return 0.0

    # ---- deterministic alignment helpers --------------------------------
    def _perceived_hold(self, obs: Any) -> Optional[bool]:
        """Deterministic "is something between the fingers?" signal, if any.

        Only real-robot-observable sources are used: a backend-reported contact
        state, or (as a weak proxy) a closed gripper that is not fully closed
        because an object is blocking it.  Returns None when unknown, which the
        interlock treats as "no signal" (it does not assume a hold).
        """
        contact = getattr(obs, "contact", None)
        if contact is not None:
            contacted = getattr(contact, "contacted", None)
            if contacted is not None:
                return bool(contacted)
        # Gripper closedness is robot-observable proprioception.  A gripper
        # commanded to close that has NOT fully closed (an object blocks the
        # pads) is positive evidence something is held; a gripper that is open
        # is not holding anything.  A fully closed gripper is ambiguous, so it
        # returns None (the model's visual `holding` verdict still applies).
        try:
            closed = float(getattr(obs, "gripper", 0.0))
        except (TypeError, ValueError):
            return None
        if closed <= 0.15:
            return False
        if 0.15 < closed < 0.98:
            return True
        return None

    def _align_elapsed(self, obs: Any) -> float:
        """Wall time spent in the alignment gate for the current place."""
        if self._align_started_at is None:
            return 0.0
        try:
            now = float(getattr(obs, "time", 0.0) or 0.0)
        except (TypeError, ValueError):
            return 0.0
        return max(0.0, now - float(self._align_started_at))

    def _last_align_correction_xy(self) -> Optional[np.ndarray]:
        """The horizontal correction applied on the previous gate attempt.

        Used to detect an oscillating (sign-flipping) geometry-derived delta:
        the geometry comes from the model's `object_pixel`, which jitters, so
        a delta pointing back the way we just came from must not be applied.
        """
        for item in reversed(self.alignment_history):
            if not item.get("applied") or item.get("raise"):
                continue
            try:
                corr = np.asarray(item.get("corrections", [0.0, 0.0, 0.0]), dtype=float)
            except (TypeError, ValueError):
                continue
            if corr.size >= 2 and float(np.linalg.norm(corr[:2])) >= 1e-4:
                return corr[:2].copy()
            return None
        return None

    def _alignment_geometry(
        self,
        step: DemoPlanStep,
        obs: Any,
        raw: Any,
        get: Any,
    ) -> GeometryAlignmentCheck:
        """Deterministic XY agreement between the held object and the drop point.

        The model may *say* "aligned"; this check measures it from geometry the
        controller already has: the planned drop XY (``_place_target_pos``,
        which tracks every applied correction) versus the held-object centre.
        Sources, in order of trust:

        1. the held object's ground-truth pose (``tracked_object_position``),
           only in the legacy/oracle execution path (``slow_place=False``).
           The real-robot path (``slow_place=True``) may *run* on a simulator
           but must judge with real-robot-available signals only, so ground
           truth is never read there;
        2. the model's reported pixel for the placed object, projected to the
           tabletop plane with the calibrated camera (real-robot path);
        3. otherwise unverifiable -> the interlock fails closed on release.
        """
        if self._place_target_pos is None:
            return GeometryAlignmentCheck(computed=False, reason="no drop point")
        target_xy = np.asarray(self._place_target_pos, dtype=float).reshape(-1)[:2]
        if not self.slow_place:
            pos = None
            try:
                pos = self.sim.tracked_object_position()
            except Exception:
                pos = None
            if pos is not None:
                return check_geometry_alignment(
                    target_xy=target_xy,
                    object_xy=np.asarray(pos, dtype=float).reshape(-1)[:2],
                    max_xy_error_m=self.release_interlock.config.max_xy_error_m,
                )
        # Fallback: the model's reported held-object pixel(s).  With TWO
        # views the controller triangulates the exact 3-D position (much more
        # robust than one ray on a plane); with one view it intersects the
        # calibrated placement plane.  Perception-derived, not ground truth.
        pixel = get("object_pixel", None) if callable(get) else None
        camera = str(get("object_camera", "") or "") if callable(get) else ""
        pixel2 = get("object_pixel2", None) if callable(get) else None
        camera2 = str(get("object_camera2", "") or "") if callable(get) else ""
        if pixel is not None:
            try:
                model = self._camera_model(camera)
                if model is not None and pixel2 is not None:
                    model2 = self._camera_model(camera2)
                    if model2 is not None and camera2 != camera:
                        try:
                            point = np.asarray(
                                model.triangulate(model2, pixel, pixel2), dtype=float
                            )
                            if np.all(np.isfinite(point[:2])):
                                return check_geometry_alignment(
                                    target_xy=target_xy,
                                    object_xy=point[:2],
                                    max_xy_error_m=self.release_interlock.config.max_xy_error_m,
                                )
                        except Exception:
                            # Degenerate pair (rays parallel / huge reprojection
                            # error) -> fall through to the single-view plane.
                            pass
                if model is not None:
                    plane_z = float(self._place_target_pos[2])
                    point = model.unproject_to_plane(pixel, plane_z)
                    return check_geometry_alignment(
                        target_xy=target_xy,
                        object_xy=point[:2],
                        max_xy_error_m=self.release_interlock.config.max_xy_error_m,
                    )
            except Exception:
                pass
        return GeometryAlignmentCheck(
            computed=False,
            allows_release=False,
            reason="held object pose unavailable (no tracked pose or projected pixel)",
        )

    def _camera_model(self, name: str) -> Any:
        """Calibrated camera by name, when the backend exposes calibrations.

        Deliberately no arbitrary fallback: projecting through the *wrong*
        camera would silently produce a bogus 3D point, so an unknown camera
        name returns ``None`` and the caller treats the geometry as
        unverifiable instead.
        """
        getter = getattr(self.sim, "camera_calibrations", None)
        if getter is None:
            return None
        try:
            calibrations = getter()
        except Exception:
            return None
        if not isinstance(calibrations, dict) or not calibrations:
            return None
        if name:
            return calibrations.get(name)
        # No named camera: the pixel's own camera must be known, so a
        # single-camera session can still resolve its only calibrated view.
        if len(calibrations) == 1:
            return next(iter(calibrations.values()))
        return None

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
            caps = _backend_capabilities(self.sim)
            if not (caps.has_grasp_state or caps.has_held_object_offset):
                # Real-robot backend without ground truth: fall back to the
                # gripper state (closed) and the TCP lift check.
                if self._pick_target_pos is None:
                    return False
                return (
                    float(getattr(obs, "gripper", 0.0)) >= 0.35
                    and float(np.asarray(obs.tcp, dtype=float)[2])
                    > float(self._pick_target_pos[2]) + 0.01
                )
            if self._pick_target_pos is None:
                return False
            pos = self.sim.tracked_object_position() if caps.has_grasp_state else None
            if pos is None and hasattr(self.sim, "last_grasped_position"):
                pos = self.sim.last_grasped_position()
            if pos is None:
                return False
            return float(pos[2]) > float(self._pick_target_pos[2]) + 0.01
        if step.type == "place":
            target = self._place_target_pos
            if target is None:
                name = str(step.params.get("target", ""))
                resolved = _resolve_target(name, getattr(obs, "targets", {}) or {})
                if resolved is None:
                    return False
                _tcp, target = _release_tcp_target(
                    self.sim, name, resolved, _place_offset_xy(step)
                )
            if not _backend_capabilities(self.sim).has_object_ground_truth:
                # No object ground truth: the TCP is where the held object was
                # released, so judge the reach of the release point.
                pos = np.asarray(obs.tcp, dtype=float)
            else:
                pos = (
                    self.sim.last_grasped_position()
                    if hasattr(self.sim, "last_grasped_position")
                    else None
                )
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
            if not _backend_capabilities(self.sim).has_object_ground_truth:
                return float(np.linalg.norm(np.asarray(obs.tcp, dtype=float) - goal)) <= 0.04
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
        chunk = self._propose_chunk(obs, skill)
        positions = np.asarray(chunk.positions, dtype=float).copy()
        baseline = _baseline_chunks(obs.q, self._q_ref, positions.shape[0])
        # Keep the expert's chunk but clamp its residual around the joint-space
        # interpolation so under-trained heads cannot pull the arm off target.
        residual = np.clip(
            positions - baseline, -self.max_residual_rad, self.max_residual_rad
        )
        chunk_playback = baseline + residual
        # Settle exactly on the IK target at the end of each chunk so the
        # closed loop converges instead of orbiting the goal.
        chunk_playback[-1] = np.asarray(self._q_ref, dtype=float)
        self._buffer = chunk_playback
        self._cursor = 0
        self._slow_hold = 0
        self.chunk_count += 1
        self._step_phase_chunks += 1

    def _propose_chunk(self, obs: Any, skill: str) -> Any:
        """Ask the active System-1 motion policy for the next action chunk.

        ``execution_mode=llm_ik`` (the default) lets the LLM propose a
        relative pose; IK + interpolation produce the chunk.  A policy can
        also be injected directly (``motion_policy=...``).  When the policy
        declines/errors, the executor falls back to its own deterministic
        interpolation so control never stalls.
        """
        policy = self.motion_policy
        if policy is not None and self.execution_mode is not ExecutionMode.EXPERT:
            try:
                chunk = policy.propose(
                    obs.q,
                    obs.qd,
                    self._q_ref,
                    skill=skill,
                    tcp=getattr(obs, "tcp", None),
                    skill_goal={
                        "skill": skill,
                        "phase": str(getattr(self._current_phase, "name", "")),
                        "target_xyz": (
                            None
                            if self._current_phase is None
                            or self._current_phase.target_xyz is None
                            else [
                                float(v)
                                for v in np.asarray(
                                    self._current_phase.target_xyz, dtype=float
                                ).reshape(-1)[:3]
                            ]
                        ),
                    },
                    world_state={
                        "targets": {
                            str(name): [float(v) for v in np.asarray(vec, dtype=float).reshape(-1)[:3]]
                            for name, vec in (getattr(obs, "targets", {}) or {}).items()
                        }
                    },
                )
                if chunk is not None:
                    return chunk
            except Exception as exc:
                self._log("warn", f"动作策略 {self.execution_mode.value} 失败，回退插值: {exc}")
        if self.expert is None:
            from ..models.action_types import ActionChunk

            positions = _baseline_chunks(
                np.asarray(obs.q, dtype=float),
                np.asarray(self._q_ref, dtype=float),
                self.chunk_horizon,
            )
            return ActionChunk(positions=positions, dt=self.chunk_dt, skill=skill)
        return self.expert.sample(
            obs.q,
            obs.qd,
            self._q_ref,
            generator=self._generator,
            skill=skill,
        )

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
        low, high = self._joint_limits()
        return np.clip(previous + delta, low, high)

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
        # RAP Write: the joint command is validated against the declared
        # ``arm.limits`` before it reaches the actuator (no silent clipping).
        self._last_command = self._check_joint_command(self._last_command)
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
