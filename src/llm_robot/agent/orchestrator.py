"""Task orchestration for the DexSuite demo: planning, action chunks and events."""

from __future__ import annotations

import json
import os
import copy
from dataclasses import dataclass, field
from typing import Any, Mapping, Optional

import numpy as np

from ..models.action_expert import FlowActionExpert
from ..core.real_robot import CameraCalibration, RobotGeometry, RobotObservation
from ..motion_policy.base import ExecutionMode, resolve_execution_mode
from ..safety.release_interlock import ReleaseInterlock
from .skill_memory import build_failure_sample, summarize_failure_samples
from .expert_cache import build_demo_expert, load_or_build_demo_expert
from ..config import LLMSettings
from ..vision.visual_context import VisualContextCompressor
from ..simulation.dexsuite import (
    DexSuiteSim,
    grippers_for,
    list_environments,
    list_grippers,
    list_manipulators,
)
from .deepseek_planner import DexSuitePlanner, plan_dexsuite_instruction
from .executor import ActionChunkRunner
from .schemas import DemoPlan, DemoPlanStep


@dataclass
class DemoEvent:
    t: float
    kind: str
    message: str

    def to_dict(self) -> dict[str, Any]:
        return {"t": round(self.t, 3), "kind": self.kind, "message": self.message}


@dataclass
class DemoRun:
    instruction: str
    plan: DemoPlan
    events: list[dict[str, Any]] = field(default_factory=list)
    completed: bool = False
    failed_reason: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "instruction": self.instruction,
            "plan": self.plan.to_dict(),
            "events": list(self.events),
            "completed": self.completed,
            "failed_reason": self.failed_reason,
        }


class DemoController:
    """Owns the active DexSuite simulation, planner and action chunk runner."""

    def __init__(
        self,
        env_name: str = "reach",
        *,
        llm_settings: Optional[LLMSettings] = None,
        use_deepseek: bool = True,
        manipulator: str = "franka",
        gripper: str = "robotiq",
        camera_size: int = 160,
        expert: Optional[FlowActionExpert] = None,
        model_path: Optional[str] = None,
        seed: int = 0,
        max_replans: int = 3,
        llm_input_mode: Optional[str] = None,
        llm_client_factory: Optional[Any] = None,
        visual_mode: Optional[str] = None,
        visual_compression_threshold: Optional[float] = None,
        backend: Optional[Any] = None,
        max_residual_rad: Optional[float] = None,
        execution_mode: Optional[str] = None,
    ) -> None:
        self.manipulator = str(manipulator)
        # System-1 mode: "llm_ik" (default: LLM proposes relative pose, IK
        # executes), "expert" (learned action expert) or "hybrid".  The env
        # var LLM_ROBOT_EXECUTION_MODE overrides when no explicit value is
        # given; an explicit ``expert`` argument keeps the expert path.
        self.execution_mode = resolve_execution_mode(
            execution_mode, expert=expert
        )
        self.gripper = str(gripper)
        self.camera_size = int(camera_size)
        self.seed = int(seed)
        self.llm_settings = llm_settings
        self.use_deepseek = bool(use_deepseek)
        # Backward compatibility: the offline/oracle path used the learned
        # expert before System-1 execution modes were introduced.  Keep that
        # behavior when no explicit mode or env override is requested; the
        # real multimodal path still defaults to llm_ik.
        if (
            not self.use_deepseek
            and execution_mode is None
            and not os.environ.get("LLM_ROBOT_EXECUTION_MODE", "").strip()
        ):
            self.execution_mode = ExecutionMode.EXPERT
        self.model_path = model_path
        self.max_replans = int(max_replans)
        raw_mode = (
            llm_input_mode
            if llm_input_mode is not None
            else os.environ.get("LLM_ROBOT_INPUT_MODE", "robot")
        )
        mode = str(raw_mode).strip().lower()
        if mode not in {"robot", "oracle"}:
            raise ValueError("llm_input_mode must be 'robot' or 'oracle'")
        self.llm_input_mode = mode
        self.robot_geometry = RobotGeometry.from_env()
        self.llm_client_factory = llm_client_factory
        requested_visual = (
            visual_mode
            if visual_mode is not None
            else os.environ.get("LLM_ROBOT_VISUAL_MODE", "original")
        )
        threshold_raw = (
            visual_compression_threshold
            if visual_compression_threshold is not None
            else os.environ.get("LLM_ROBOT_VISUAL_COMPRESSION_THRESHOLD", "0.05")
        )
        try:
            visual_threshold = float(threshold_raw)
        except (TypeError, ValueError) as exc:
            raise ValueError("LLM_ROBOT_VISUAL_COMPRESSION_THRESHOLD must be numeric") from exc
        # A/B control: original = full current frames; astra = pair each camera
        # frame with the last frame the model saw and send the Astra reconstruction.
        self.visual_context = VisualContextCompressor(
            mode=str(requested_visual), compression=visual_threshold
        )
        self.last_visual_stats: dict[str, Any] = {}
        # The multimodal planner needs enough pixels for reliable grounding;
        # UI default 160px is too coarse (1.7px error ~= 2.4 cm on the goal).
        # Keep the legacy oracle/offline path at the requested camera size.
        if mode == "robot" and bool(use_deepseek) and llm_settings is not None and llm_settings.configured:
            min_vision_px = int(os.environ.get("LLM_ROBOT_MIN_CAMERA_SIZE", "240") or "0")
            self.camera_size = max(self.camera_size, min_vision_px)
        self.replans = 0
        self.feedback_history: list[dict[str, Any]] = []
        # Cross-round execution memory: real-observation lessons injected into
        # the multi-turn conversation for later rounds (cleared on reset).
        self.lessons: list[str] = []
        # LLM-distilled reusable skill rules (trigger -> check -> action):
        # collected after every round (success or failure) and injected into
        # later plans/rounds.
        self.skill_refinements: list[dict[str, Any]] = []
        # LLM-owned convergence/speed playbook from the latest reflection.
        # The controller stores and renders whatever the LLM decided; it does
        # not score, filter or promote recipes itself.
        self.playbook: dict[str, Any] = {}
        self.max_outcome_history = 8
        self.transfer_source = ""
        self.common_skills: list[dict[str, Any]] = []
        self.abstract_principles: list[dict[str, Any]] = []
        self.embodiment_profile: dict[str, Any] = {}
        # Scene-specific spatial anchors recorded by the LLM (same seed only;
        # NEVER exported for cross-embodiment transfer).
        self.spatial_memory: list[dict[str, Any]] = []
        self.spatial_memory_seed: Optional[int] = None
        # Exact actions that failed in the previous round of this scene; the
        # planner must re-ground instead of repeating them verbatim.
        self.avoid_actions: list[dict[str, Any]] = []
        # Previous-round multi-view frames actually sent to the model (round
        # start plan views + round end observation views).  Re-attached as
        # clearly-labelled HISTORICAL input to the next plan so the LLM can
        # compare multi-view geometry across rounds.  Never used as current
        # state and never exported/transferred.
        self.previous_round_images: dict[str, Any] = {}
        self.previous_round_seed: Optional[int] = None
        self._current_round_start_images: dict[str, Any] = {}
        # Structured failure samples (Skill Memory): failure class, camera,
        # uncertainty, recovery — selectable by policy, not prose only.
        self.skill_memory: list[dict[str, Any]] = []
        # XR-Harness-inspired System-1 runtime: a Watcher (skill outcome
        # verification from physical evidence), a Monitor (scene change over
        # time) and a structured Scene Memory (searchable task experience).
        from ..runtime import SceneMemory, SceneMonitor, SkillVerifier

        self.skill_verifier = SkillVerifier()
        self.scene_monitor = SceneMonitor()
        self.scene_memory = SceneMemory()
        self.round_history: list[dict[str, Any]] = []
        self.max_lessons = 6
        self._round_active = False
        self._reflection_done = True
        self._instruction = ""
        # Multi-turn conversation kept across instructions (cleared on reset).
        self.conversation: list[dict[str, str]] = []
        self.turn_count = 0
        self.max_history_messages = 16
        # Feedback bookkeeping: stop retrying when a failing grasp keeps pushing
        # the object away instead of burning every replan on it.
        self._consecutive_failures = 0
        # Consecutive alignment-gate timeouts during one round (stop looping).
        self._gate_unavailable_count = 0
        self._last_targets: dict[str, list[float]] = {}
        # Backend seam: injection of a RobotBackend replaces the DexSuite
        # simulator entirely (e.g. a ROS 2 hardware adapter or the dummy
        # hardware-shaped backend used by tests).  The default remains DexSuite.
        if backend is not None:
            self.sim = backend
        else:
            self.sim = DexSuiteSim(
                env_name=env_name,
                manipulator=self.manipulator,
                gripper=self.gripper,
                seed=self.seed,
                camera_size=self.camera_size,
            )
        arm_dof = int(getattr(self.sim, "arm_dof", 0) or 0)
        self.expert = expert if expert is not None else None
        if self.expert is not None and int(getattr(self.expert.config, "joint_dim", -1)) != arm_dof:
            self.expert = None
        # ``llm_ik`` (the default) needs no learned expert: the LLM proposes a
        # relative pose and classical IK + rate-limited interpolation executes.
        # In ``expert``/``hybrid`` modes the expert is built (cached demo
        # expert or a neutral one for a hardware-shaped backend).
        if self.expert is None and self.execution_mode is ExecutionMode.LLM_IK:
            self.expert = None
        elif self.expert is None:
            if hasattr(self.sim, "capabilities") and not getattr(
                self.sim.capabilities, "world_state_source", ""
            ) == "simulator_ground_truth":
                # Hardware-shaped backend: no DexSuite dynamics to synthesize
                # training data from, so build a small neutral expert from the
                # known arm size rather than importing simulation synthesis.
                from ..models.action_expert import ExpertConfig

                self.expert = FlowActionExpert(ExpertConfig(joint_dim=max(1, arm_dof)))
            else:
                self.expert = load_or_build_demo_expert(self.sim, model_path)
        self.planner = DexSuitePlanner(
            llm_settings=llm_settings,
            use_deepseek=use_deepseek,
            fallback=None,
            client_factory=llm_client_factory,
        )
        # Deterministic release interlock (System 0): the LLM proposes a
        # release, these bounded budgets + geometry checks permit or veto it.
        self.release_interlock = ReleaseInterlock.from_env()
        self.max_align_corrections = int(self.release_interlock.config.max_corrections)
        self.max_align_raises = int(self.release_interlock.config.max_raises)
        expert_config = getattr(self.expert, "config", None)
        self.runner = ActionChunkRunner(
            self.sim,
            self.expert,
            self.planner,
            chunk_horizon=int(getattr(expert_config, "chunk_horizon", 10)),
            chunk_dt=float(getattr(expert_config, "chunk_dt", 0.05)),
            control_dt=self.sim.control_dt,
            seed=self.seed,
            on_step_finish=self._on_step_finish,
            on_align_check=self._align_check_real,
            max_align_corrections=self.max_align_corrections,
            max_align_raises=self.max_align_raises,
            max_align_seconds=float(self.release_interlock.config.max_align_seconds),
            max_align_travel_m=float(
                self.release_interlock.config.max_correction_travel_m
            ),
            slow_place=bool(self.real_mode_active),
            max_residual_rad=max_residual_rad,
            release_interlock=self.release_interlock,
            execution_mode=self.execution_mode.value,
            motion_proposer=self._motion_proposal,
        )
        self.run: Optional[DemoRun] = None

    @property
    def real_mode_active(self) -> bool:
        """Use the multimodal real-robot input path only when a model is configured."""
        return self.llm_input_mode == "robot" and bool(
            getattr(self.planner, "deepseek_ready", False)
        )

    @property
    def env_name(self) -> str:
        return self.sim.env_name

    def available_envs(self) -> list[str]:
        return list_environments()

    def available_manipulators(self) -> list[str]:
        return list_manipulators()

    def available_grippers(self) -> list[str]:
        return grippers_for(self.manipulator) or list_grippers()

    def _trim_conversation(self) -> None:
        limit = int(self.max_history_messages)
        if len(self.conversation) > limit:
            self.conversation = self.conversation[-limit:]

    def onboard_embodiment(self, instruction: str = "") -> dict[str, Any]:
        """Run a pre-action target-specific visual calibration (no motion).

        This profile is measured on THIS arm/gripper/camera set and is never
        exported or transferred from another robot.  It is used as a target
        prior by planning/reflection; the LLM remains free to override it.
        """
        if not self.real_mode_active:
            return {}
        try:
            obs = self.sim.observe(capture_images=True)
            robot_obs = self._robot_observation(obs, capture_images=False)
            embodiment_name = (
                f"{getattr(self.sim, 'manipulator', '')}"
                f"+{getattr(self.sim, 'gripper', '')}"
            )
            profile = self.planner.onboard_real(
                str(instruction or self._instruction or ""),
                observation=robot_obs,
                workspace_min=self.sim.workspace_min,
                workspace_max=self.sim.workspace_max,
                embodiment_name=embodiment_name,
            )
            if isinstance(profile, dict) and profile:
                self.embodiment_profile = dict(profile)
                self.runner.log(
                    "onboard",
                    "目标校准: "
                    f"pick视图={profile.get('recommended_pick_views', [])} "
                    f"place视图={profile.get('recommended_place_views', [])} "
                    f"风险={profile.get('risks', [])}",
                )
            return dict(self.embodiment_profile)
        except Exception as exc:
            try:
                self.runner.log(
                    "warn",
                    f"目标 onboarding/校准失败（继续用当前图像规划）: "
                    f"{type(exc).__name__}: {exc}",
                )
            except Exception:
                pass
            return {}

    def start(self, instruction: str) -> DemoRun:
        self._instruction = str(instruction)
        self.replans = 0
        self.feedback_history = []
        self._consecutive_failures = 0
        self._gate_unavailable_count = 0
        # RAP Discover: audit the device capabilities once per round and
        # surface anything the executor depends on that the robot never
        # declared (never guess silently).
        audit = self.capability_audit()
        if audit.get("missing_required"):
            self.runner.log(
                "warn",
                f"RAP 能力缺口: {', '.join(sorted(audit['missing_required'].keys()))}"
                f" 未被 {audit.get('robot_id', '?')} 声明",
            )
        history = list(self.conversation)
        if self.real_mode_active:
            plan = self._plan_from_real_inputs(instruction, history)
            plan = self.runner.start(instruction, history=history, plan=plan)
            if self.previous_round_images:
                prev = self.previous_round_images
                start_names = list((prev.get("start") or {}).keys())
                end_names = list((prev.get("end") or {}).keys())
                self.runner.log(
                    "plan",
                    "上一轮多视角历史图像已附入本轮 plan 输入："
                    f"round {prev.get('round')} start={start_names} "
                    f"end={end_names}（仅作历史对照，当前图优先）",
                )
        else:
            plan = self.runner.start(instruction, history=history)
            obs_now = self.sim.observe()
            self._last_targets = {
                name: [float(x) for x in np.asarray(vec, dtype=float).reshape(-1)[:3]]
                for name, vec in (obs_now.targets or {}).items()
            }
        self.turn_count += 1
        # Remember the turn so follow-up instructions (“手往前一点”) have context.
        self.conversation.append({"role": "user", "content": f"Instruction: {instruction}"})
        self.conversation.append(
            {"role": "assistant", "content": json.dumps(plan.to_dict(), ensure_ascii=False)}
        )
        self._trim_conversation()
        self.run = DemoRun(instruction=instruction, plan=plan)
        self.run.events = list(self.runner.events)
        self._round_active = True
        self._reflection_done = False
        return self.run

    # ---- real-robot multimodal input path --------------------------------
    def _robot_observation(self, obs: Any, *, capture_images: bool = True) -> RobotObservation:
        """Build the real-robot observation contract (images + proprioception only)."""
        if capture_images:
            obs = self.sim.observe(capture_images=True)
        images = dict(getattr(self.sim, "images", {}) or {})
        allowed = tuple(getattr(self.sim, "camera_names", ()) or images.keys())
        frames = {
            str(name): np.ascontiguousarray(frame)
            for name, frame in images.items()
            if name in allowed
        }
        if self.visual_context is not None and frames:
            frames, visual_stats = self.visual_context.process(frames)
            self.last_visual_stats = visual_stats
        # Optional metric depth maps (metres), if the backend renders them.
        depth_images = {
            str(name): np.ascontiguousarray(np.asarray(frame, dtype=np.float32))
            for name, frame in (getattr(self.sim, "depth_images", {}) or {}).items()
            if name in allowed
        } or None
        # Workspace comes from the declared capability (RAP read) when the
        # runner exposes it; fall back to the backend attribute only if the
        # device never declared one.
        ws = None
        capability_read = getattr(self.runner, "capability_read", None)
        if callable(capability_read):
            ws = capability_read("arm.workspace", default=None)
        if isinstance(ws, dict) and "min" in ws and "max" in ws:
            workspace_min = np.asarray(ws["min"], dtype=float)
            workspace_max = np.asarray(ws["max"], dtype=float)
        else:
            workspace_min = self.sim.workspace_min
            workspace_max = self.sim.workspace_max
        return RobotObservation(
            images=frames,
            q=obs.q,
            qd=obs.qd,
            gripper=float(obs.gripper),
            tcp=obs.tcp,
            tcp_quat=getattr(obs, "tcp_quat", None),
            time=float(obs.time),
            workspace_min=workspace_min,
            workspace_max=workspace_max,
            depth_images=depth_images,
            joint_torque=getattr(obs, "joint_torque", None),
            hand_contact_force_world=getattr(obs, "hand_contact_force_world", None),
            hand_contact_force_norm_n=getattr(obs, "hand_contact_force_norm_n", None),
            hand_contact_link_count=getattr(obs, "hand_contact_link_count", None),
            arm_contact_force_norm_n=getattr(obs, "arm_contact_force_norm_n", None),
        )

    def _remember_round_images(self, final_robot_obs: RobotObservation) -> None:
        """Store the multi-view frames that this round sent to the model.

        ``start`` is the processed plan observation of this round; ``end`` is
        the processed observation sent to the round reflection.  These frames
        are attached to the next round's plan prompt only as labelled historical
        context (never as the current state and never exported).
        """
        end_frames = {
            str(name): np.array(frame, copy=True)
            for name, frame in (final_robot_obs.images or {}).items()
            if hasattr(frame, "shape")
        }
        start_frames = {
            str(name): np.array(frame, copy=True)
            for name, frame in (self._current_round_start_images or {}).items()
            if hasattr(frame, "shape")
        }
        if not start_frames and not end_frames:
            return
        self.previous_round_images = {
            "round": int(self.turn_count),
            "start": start_frames,
            "end": end_frames,
        }
        self.previous_round_seed = int(self.seed)

    def visual_summary(self) -> dict[str, Any]:
        """A/B visual-context accounting for this controller session."""
        return self.visual_context.summary()

    def export_memory(self) -> dict[str, Any]:
        """Export LLM-authored semantic memory for transfer to another embodiment."""
        return {
            "version": 1,
            "source": f"{getattr(self.sim, 'env_name', '')}/{self.manipulator}+{self.gripper}",
            "instruction": str(getattr(self, "_instruction", "") or ""),
            "playbook": copy.deepcopy(self.playbook),
            "common_skills": copy.deepcopy(self.common_skills),
            "abstract_principles": copy.deepcopy(self.abstract_principles),
            "skill_refinements": copy.deepcopy(self.skill_refinements),
            "lessons": list(self.lessons),
        }

    def import_memory(
        self, memory: Mapping[str, Any], *, source: str = ""
    ) -> dict[str, int]:
        """Seed target controller with semantic memory only (no coords/targets)."""
        if not isinstance(memory, Mapping):
            raise ValueError("memory must be a mapping")
        playbook = memory.get("playbook")
        if isinstance(playbook, Mapping) and playbook:
            self.playbook = copy.deepcopy(dict(playbook))
        rules = memory.get("skill_refinements") or []
        if isinstance(rules, (list, tuple)):
            self.skill_refinements = [
                copy.deepcopy(dict(item))
                for item in rules
                if isinstance(item, Mapping)
            ][-int(self.max_lessons):]
        common = memory.get("common_skills") or []
        if isinstance(common, (list, tuple)):
            self.common_skills = [
                copy.deepcopy(dict(item))
                for item in common
                if isinstance(item, Mapping)
            ][-5:]
        principles = memory.get("abstract_principles") or []
        if isinstance(principles, (list, tuple)):
            self.abstract_principles = [
                copy.deepcopy(dict(item))
                for item in principles
                if isinstance(item, Mapping)
            ][-6:]
        lessons = memory.get("lessons") or []
        if isinstance(lessons, (list, tuple)):
            self.lessons = [str(item) for item in lessons][-int(self.max_lessons):]
        self.transfer_source = str(
            source or memory.get("source") or "another robot/gripper"
        )
        return {
            "playbook": len(self.playbook),
            "common_skills": len(self.common_skills),
            "abstract_principles": len(self.abstract_principles),
            "skill_refinements": len(self.skill_refinements),
            "lessons": len(self.lessons),
        }

    def _plan_from_real_inputs(self, instruction: str, history: list[dict[str, str]]) -> DemoPlan:
        obs = self.sim.observe(capture_images=True)
        robot_obs = self._robot_observation(obs, capture_images=False)
        self._current_round_start_images = {
            str(name): np.array(frame, copy=True)
            for name, frame in (robot_obs.images or {}).items()
            if hasattr(frame, "shape")
        }
        calibrations = self.sim.camera_calibrations()
        # LLM owns recipe selection, convergence and speed optimization.  Give
        # it the full recent rules, its own prior playbook, and a compact
        # outcome ledger (steps/replans/align corrections/sim time).
        refinements = list(self.skill_refinements)
        outcome_ledger = self._outcome_ledger()
        plan_history = list(history)
        if self.transfer_source:
            refinements.append(
                {
                    "skill": "transfer",
                    "trigger": f"semantic memory transferred from {self.transfer_source}",
                    "check": "this robot arm/gripper may differ from the source; re-read current images and state",
                    "action": "treat the transferred playbook/rules as hypotheses only; re-ground current pixels and adapt; never reuse old coordinates",
                }
            )
        # Scene Memory guidance: which camera worked before for a similar
        # task/object.  Passed as a hint only (guidance_only=True) — the LLM
        # still decides how to look; coordinates are never injected.
        guidance = self._scene_memory_guidance()
        if isinstance(guidance, dict) and guidance.get("camera"):
            refinements.append(
                {
                    "skill": "scene_memory",
                    "trigger": f"任务={str(self._instruction or '')[:60]}",
                    "check": "历史场景记忆（仅提示，可忽略）",
                    "action": f"历史上 {guidance.get('camera')} 视角成功率更高"
                    f"（置信度 {guidance.get('confidence', 0):.2f}，"
                    f"样本 {guidance.get('counts', [])}）",
                    "guidance_only": True,
                }
            )
        plan = self.planner.plan_real(
            instruction,
            observation=robot_obs,
            calibrations=calibrations,
            geometry=self.robot_geometry,
            workspace_min=self.sim.workspace_min,
            workspace_max=self.sim.workspace_max,
            history=plan_history,
            skill_refinements=refinements,
            playbook=dict(self.playbook) if self.playbook else None,
            outcome_ledger=outcome_ledger,
            common_skills=list(self.common_skills),
            abstract_principles=list(self.abstract_principles),
            embodiment_profile=dict(self.embodiment_profile) if self.embodiment_profile else None,
            spatial_memory=list(self.spatial_memory),
            avoid_actions=list(self.avoid_actions),
            previous_round_images=self.previous_round_images,
        )
        return plan

    def _motion_proposal(self, context: dict[str, Any]) -> Optional[dict[str, Any]]:
        """LLM motion proposal for ``llm_ik`` (mode A) at a skill phase boundary.

        Only called in real-robot mode when a model is configured; otherwise
        ``None`` makes the executor use its deterministic IK interpolation.
        The model is asked for a *relative TCP pose* for the current phase
        (never a 100 Hz joint command).  Any failure returns ``None`` so the
        deterministic baseline keeps running.
        """
        if not self.real_mode_active:
            return None
        propose = getattr(self.planner, "propose_motion_real", None)
        if propose is None:
            return None
        # Only call at the start of a move phase (the executor supplies the
        # phase name); other phases (grip/wait) interpolate to their own
        # target without an LLM round-trip.
        skill_goal = context.get("skill_goal") or {}
        phase = str(skill_goal.get("phase", "") or "")
        if phase and phase not in {
            "carry", "approach", "descend", "pre_descend", "retreat", "move",
            "align_correct", "align_raise", "lift",
        }:
            return None
        obs = self.sim.observe(capture_images=True)
        robot_obs = self._robot_observation(obs, capture_images=False)
        try:
            decision = propose(
                instruction=self._instruction,
                observation=robot_obs,
                calibrations=self.sim.camera_calibrations(),
                geometry=self.robot_geometry,
                workspace_min=self.sim.workspace_min,
                workspace_max=self.sim.workspace_max,
                skill=str(context.get("skill", "") or ""),
                phase=phase,
                tcp=context.get("tcp"),
                q=context.get("q"),
                qd=context.get("qd"),
                q_target=context.get("q_target"),
                trace=self._real_plan_trace(),
                history=list(self.conversation),
            )
        except Exception as exc:
            self.runner.log(
                "warn", f"LLM 动作提议失败，回退 IK 插值: {type(exc).__name__}: {exc}"
            )
            return None
        if decision is None:
            return None
        payload = decision.to_dict() if hasattr(decision, "to_dict") else decision
        if not isinstance(payload, dict):
            return None
        self.feedback_history.append(
            {
                "motion_proposal": {
                    "skill": str(context.get("skill", "") or ""),
                    "phase": phase,
                    "decision": payload,
                }
            }
        )
        return payload

    def _align_check_real(self, step: Any, obs: Any, attempt: int = 1) -> Optional[Any]:
        """Visual alignment gate callback used by the executor at the hover pose."""
        if not self.real_mode_active:
            return None
        robot_obs = self._robot_observation(obs, capture_images=True)
        calibrations = self.sim.camera_calibrations()
        # Monitor during the hover/align phase: the object is expected to be
        # held while the LLM judges alignment; a slip here is surfaced to the
        # model as evidence rather than silently ignored.
        self._monitor_scene(obs, expected_holding=True)
        decision = self.planner.check_alignment_real(
            self._instruction,
            observation=robot_obs,
            calibrations=calibrations,
            geometry=self.robot_geometry,
            workspace_min=self.sim.workspace_min,
            workspace_max=self.sim.workspace_max,
            step=step,
            trace=self._real_plan_trace(),
            history=list(self.conversation),
            attempt=int(attempt),
            # The LLM may still choose its own action, but the executor's
            # release interlock enforces bounded budgets (corrections, raises,
            # total travel, elapsed time) so it can never correct forever.
            max_attempts=int(self.max_align_corrections),
            previous_attempts=[dict(item) for item in self.runner.alignment_history[-8:]],
        )
        payload = decision.to_dict() if hasattr(decision, "to_dict") else dict(decision)
        self.feedback_history.append(
            {
                "alignment_gate": {
                    "step": {
                        "type": getattr(step, "type", ""),
                        "params": dict(getattr(step, "params", {}) or {}),
                    },
                    "attempt": int(attempt),
                    "decision": payload,
                }
            }
        )
        return decision

    def _supervisor_stats(self) -> dict[str, dict[str, int]]:
        """Per-skill visual-confirmation counts from this and earlier rounds."""
        stats: dict[str, dict[str, int]] = {}
        for entry in self.feedback_history:
            step = entry.get("step")
            if not isinstance(step, dict) or "supervisor_decision" not in entry:
                continue
            kind = str(step.get("type", "unknown"))
            bucket = stats.setdefault(kind, {"total": 0, "confirmed": 0})
            bucket["total"] += 1
            if bool(entry["supervisor_decision"].get("success")):
                bucket["confirmed"] += 1
        return stats

    @staticmethod
    def _real_state_summary(observation: RobotObservation) -> str:
        tcp = observation.tcp
        qd_max = float(np.max(np.abs(observation.qd))) if observation.qd.size else 0.0
        return (
            f"TCP=({tcp[0]:.3f},{tcp[1]:.3f},{tcp[2]:.3f}) "
            f"gripper={observation.gripper:.2f} qd_max={qd_max:.2f}"
        )

    @staticmethod
    def _real_step_reason(step: Any, outcome: Any) -> str:
        """Keep only robot-observable fault reasons for pick/place feedback."""
        if outcome.success:
            return ""
        reason = str(outcome.reason or "")
        if step.type in ("pick", "place", "push"):
            hard_prefixes = ("unreachable", "IK", "arm blocked", "max chunks", "budget")
            if reason.startswith(hard_prefixes) or "blocked" in reason:
                return reason
            # "grasp not acquired" / "object did not reach" are simulator object
            # checks; the real-robot path must judge these from fresh images.
            return ""
        return reason

    def _real_plan_trace(self) -> list[str]:
        lines: list[str] = []
        for item in self.runner.step_outcomes:
            if item.type in ("pick", "place", "push"):
                status = "executed; physical result must be judged from the images"
            else:
                status = "ok" if item.success else f"failed ({item.reason or 'unknown'})"
            # A pick that ended without a grasp is most likely a few-pixel click
            # error: a single-view ray-plane intersection magnifies a 5 px click
            # error to ~7 cm.  Tell the planner to re-ground with TWO views so
            # the controller can triangulate the exact 3-D centre.
            if item.type == "pick" and not item.success:
                params = dict(getattr(item, "params", {}) or {})
                if not (params.get("camera2") and params.get("pixel2") is not None):
                    status += (
                        " [single-view pick: a small click error becomes a large "
                        "position error - retry with camera2/pixel2 from a second "
                        "view of the same object so the controller triangulates]"
                    )
            lines.append(f"{item.type} {dict(item.params)} -> {status}")
        for index, record in enumerate(self.runner.alignment_history, 1):
            attempt = record.get("attempt", "?")
            reason = record.get("reason", "")
            if record.get("aligned"):
                status = f"aligned=true (attempt {attempt}); slow descent authorized"
            elif record.get("applied"):
                status = (
                    f"aligned=false (attempt {attempt}); slow correction "
                    f"{record.get('corrections')} applied; object STILL HELD, NOT released"
                )
            else:
                status = (
                    f"aligned=false (attempt {attempt}); no correction applied; place aborted; "
                    "object STILL HELD, NOT released"
                )
            # Make the arbitration outcome visible to the model: a release that
            # the deterministic interlock vetoed is logged as such, so future
            # plans/diagnostics see why the gripper stayed shut.
            interlock = record.get("interlock")
            if isinstance(interlock, dict) and interlock.get("allow") is False:
                status += (
                    " [release VETOED by safety interlock: "
                    + "; ".join(str(v) for v in interlock.get("vetoes", []))
                    + "]"
                )
            lines.append(f"alignment gate #{index}: {status}" + (f" ({reason})" if reason else ""))
        return lines

    def _record_skill_refinement(
        self, decision: Any, *, source: str = "step"
    ) -> None:
        """Store an LLM-distilled skill rule (trigger -> check -> action).

        Rules come from two places: per-step feedback/verify responses
        (``source="step"``) and the mandatory end-of-round reflection
        (``source="reflection"``).  The same skill is updated rather than
        duplicated so one round leaves one authoritative rule per skill.
        ``decision`` may be a ``FeedbackDecision`` or the ``refined_skill``
        dict itself.
        """
        refinement = (
            decision
            if isinstance(decision, dict)
            else getattr(decision, "skill_refinement", None)
        )
        if not isinstance(refinement, dict) or not any(
            str(v).strip() for v in refinement.values()
        ):
            return
        record = {
            "round": int(self.turn_count),
            "step_index": int(self.runner._step_index),
            "source": source,
            **{k: str(refinement.get(k, "")).strip() for k in ("skill", "trigger", "check", "action")},
        }
        skill = record["skill"]
        if skill:
            existing = [
                item
                for item in self.skill_refinements
                if str(item.get("skill", "")) == skill
                and int(item.get("round", -1)) == int(self.turn_count)
            ]
            if existing:
                # Same skill refined again within this round: keep the latest
                # (e.g. reflection supersedes the step-level guess).
                self.skill_refinements = [
                    item for item in self.skill_refinements if item not in existing
                ]
        self.skill_refinements.append(record)
        self.skill_refinements = self.skill_refinements[-int(self.max_lessons):]
        parts = [f"精炼技能[{record['skill'] or '?'}]"]
        if record["trigger"]:
            parts.append(f"触发: {record['trigger']}")
        if record["check"]:
            parts.append(f"检查: {record['check']}")
        if record["action"]:
            parts.append(f"改进: {record['action']}")
        self.runner.log("learn", " · ".join(parts))

    def _outcome_ledger(self) -> list[dict[str, Any]]:
        """Compact robot-observable history for LLM-owned convergence decisions.

        This is information only: no recipe is selected, filtered or promoted
        here.  The LLM sees each recent round's outcome, speed metrics,
        lesson and refined skill, then decides its own playbook.
        """
        entries: list[dict[str, Any]] = []
        for item in self.round_history[-int(self.max_outcome_history):]:
            if not isinstance(item, dict):
                continue
            reflection = item.get("reflection")
            if not isinstance(reflection, dict):
                reflection = {}
            refined = reflection.get("refined_skill")
            action = ""
            if isinstance(refined, dict):
                action = str(refined.get("action", "") or "").strip()
            verified = item.get("verified_success")
            outcome = str(reflection.get("outcome", "") or "").strip()
            if not outcome:
                outcome = "success" if verified is True else "not_success"
            entries.append(
                {
                    "round": item.get("round"),
                    "outcome": outcome,
                    "verified_success": verified,
                    "steps": item.get("steps"),
                    "replans": item.get("replans"),
                    "alignment_checks": item.get("alignment_checks"),
                    "alignment_corrections": item.get("alignment_corrections"),
                    "simulation_time_s": item.get("simulation_time_s"),
                    "monitor_alerts": len(item.get("monitor_alerts") or []),
                    "clean_success": item.get("clean_success"),
                    "lesson": str(reflection.get("lesson", "") or "")[:300],
                    "refined_action": action[:300],
                }
            )
        return entries

    def _failed_action_entries(self) -> list[dict[str, Any]]:
        """Exact failed pick/place/push/move actions of this round.

        Only actions judged failed (motion failure or visual supervisor
        rejection) are included; a successful pick inside an otherwise failed
        round stays reusable.
        """
        entries: dict[str, dict[str, Any]] = {}

        def _add(step_type: str, params: dict[str, Any]) -> None:
            if step_type not in {"pick", "place", "push", "move"}:
                return
            entry: dict[str, Any] = {"type": step_type}
            if params.get("target_xyz") is not None:
                try:
                    arr = np.asarray(params["target_xyz"], dtype=float).reshape(-1)
                    if arr.size >= 3 and np.all(np.isfinite(arr[:3])):
                        entry["target_xyz"] = [round(float(v), 4) for v in arr[:3]]
                except (TypeError, ValueError):
                    pass
            elif params.get("relative") and any(k in params for k in ("dx", "dy", "dz")):
                entry["relative"] = True
                for k in ("dx", "dy", "dz"):
                    entry[k] = round(float(params.get(k, 0.0) or 0.0), 4)
            elif all(k in params for k in ("x", "y", "z")):
                for k in ("x", "y", "z"):
                    entry[k] = round(float(params.get(k, 0.0) or 0.0), 4)
            for k in ("camera", "camera2"):
                if params.get(k):
                    entry[k] = str(params[k])
            for k in ("pixel", "pixel2"):
                if params.get(k) is not None:
                    try:
                        arr = np.asarray(params[k], dtype=float).reshape(-1)
                        if arr.size >= 2:
                            entry[k] = [round(float(v), 2) for v in arr[:2]]
                    except (TypeError, ValueError):
                        pass
            if any(k in entry for k in ("target_xyz", "relative", "x")):
                entries[json.dumps(entry, sort_keys=True, ensure_ascii=False)] = entry

        for item in self.feedback_history:
            step = item.get("step") if isinstance(item, dict) else None
            if not isinstance(step, dict):
                continue
            failed = False
            decision = item.get("supervisor_decision")
            if isinstance(decision, dict) and decision.get("success") is False:
                failed = True
            if item.get("robot_execution_success") is False:
                failed = True
            if failed:
                _add(str(step.get("type", "")), dict(step.get("params", {}) or {}))
        for outcome in self.runner.step_outcomes:
            if bool(getattr(outcome, "success", False)):
                continue
            _add(
                str(getattr(outcome, "type", "")),
                dict(getattr(outcome, "params", {}) or {}),
            )
        return list(entries.values())[-8:]

    @staticmethod
    def _step_failed_for_llm(step: Any, outcome: Any) -> bool:
        """True when this step's execution should be reported to the LLM as a
        failure with its detailed process."""
        if bool(getattr(outcome, "success", False)):
            return False
        reason = str(getattr(outcome, "reason", "") or "").lower()
        if reason:
            return True
        # A contact skill can end without a motion fault yet still be judged a
        # failure by the vision supervisor later.
        return str(getattr(step, "type", "")) in {"pick", "place", "push"}

    def _record_failure_samples(
        self, alignments: list[dict[str, Any]], *, verified: Optional[bool]
    ) -> None:
        """Store structured failure samples (Skill Memory) for this round."""
        samples: list[dict[str, Any]] = []
        for step_number, outcome in enumerate(self.runner.step_outcomes):
            if bool(getattr(outcome, "success", False)):
                continue
            step_type = str(getattr(outcome, "type", ""))
            params = dict(getattr(outcome, "params", {}) or {})
            gates = [
                dict(item)
                for item in alignments
                if int(item.get("step_index", -1)) == step_number
            ]
            last_gate = gates[-1] if gates else {}
            holding = last_gate.get("holding")
            uncertainty = None
            geometry = last_gate.get("geometry")
            if isinstance(geometry, dict) and geometry.get("xy_error_m") is not None:
                uncertainty = geometry.get("xy_error_m")
            samples.append(
                build_failure_sample(
                    skill=step_type,
                    reason=str(getattr(outcome, "reason", "") or ""),
                    target_camera=str(params.get("camera", "") or ""),
                    target_pixel=params.get("pixel"),
                    target_pixel_width=params.get("pixel_width"),
                    target_pose_uncertainty=uncertainty,
                    alignment_gates=gates,
                    holding=holding,
                    physical_result=(
                        "verified_failed" if verified is False else ""
                    ),
                )
            )
        if verified is False and not samples:
            # The skills "succeeded" from the motion layer but the final visual
            # verdict says the goal was not reached: record the observation-only
            # failure so the policy can still be selected next round.
            last_params = (
                dict(self.runner.plan.steps[-1].params)
                if self.runner.plan is not None and self.runner.plan.steps
                else {}
            )
            samples.append(
                build_failure_sample(
                    skill=str(
                        self.runner.plan.steps[-1].type
                        if self.runner.plan is not None and self.runner.plan.steps
                        else "unknown"
                    ),
                    reason="final visual verification failed",
                    target_camera=str(last_params.get("camera", "") or ""),
                    target_pixel=last_params.get("pixel"),
                    alignment_gates=list(alignments),
                    physical_result="verified_failed",
                )
            )
        for sample in samples:
            sample.setdefault("round", int(self.turn_count))
            self.skill_memory.append(sample)
        if len(self.skill_memory) > 200:
            self.skill_memory = self.skill_memory[-200:]

    def failure_memory_summary(self) -> dict[str, Any]:
        """Failure-class counts for the recorded structured skill memory."""
        return summarize_failure_samples(self.skill_memory)

    # ---- System-1 runtime surface (XR-Harness-inspired) --------------------
    def describe_robot(self) -> dict[str, Any]:
        """RAP-style capability discovery of the active backend (System 0).

        Returns the device tree (arm/hand/camera/sensor), their declared
        capabilities (units/frames/constraints), and the capability index.
        Agent code should consult this instead of assuming a robot model.
        """
        runner = getattr(self, "runner", None)
        desc = getattr(runner, "descriptor", None)
        if desc is not None:
            return desc.as_dict()
        from ..runtime import describe_backend

        return describe_backend(self.sim).as_dict()

    def robot_capabilities(self) -> list[str]:
        """Flat list of declared capability names (e.g. ``arm.move_eef``)."""
        runner = getattr(self, "runner", None)
        desc = getattr(runner, "descriptor", None)
        if desc is not None:
            return [cap.name for cap in desc.capabilities()]
        from ..runtime import describe_backend

        return [cap.name for cap in describe_backend(self.sim).capabilities()]

    def capability_audit(self) -> dict[str, Any]:
        """RAP capability audit: what the backend declared vs what the
        executor actually needs to execute a skill.

        ``missing_required`` lists capabilities the executor depends on that
        the device never declared -- surfaced instead of silently falling
        back to simulator-only methods (the XR-Harness "no silent guess"
        boundary).
        """
        declared = set(self.robot_capabilities())
        required = {
            "arm.state": "read",
            "arm.tcp": "read",
            "arm.move_eef": "write",
            "hand.state": "read",
            "hand.move_joints": "write",
            "camera.rgb": "read",
        }
        return {
            "robot_id": str(self.describe_robot().get("robot_id", "")),
            "declared": sorted(declared),
            "missing_required": {
                name: kind for name, kind in required.items() if name not in declared
            },
            "supports_depth": "camera.depth" in declared,
            "declared_count": len(declared),
        }

    def scene_memory_summary(self) -> dict[str, Any]:
        """Summary of the structured scene-memory experience store."""
        return self.scene_memory.summary()

    def scene_monitor_summary(self) -> dict[str, Any]:
        """Summary of the scene monitor's observed change events."""
        return self.scene_monitor.summary()

    # ---- runtime evidence (Watcher / Monitor / Scene Memory) ------------
    def _scene_evidence(self, obs: Any) -> dict[str, Any]:
        """Collect robot-observable scene evidence for the runtime modules.

        Only exposes what the backend actually provides (no hard-coded
        simulator assumptions): object positions from the declared ground-truth
        / tracked interfaces, gripper closedness, and whether a held object is
        currently known.  On a hardware backend without object state this is
        mostly empty and the verifier returns ``UNKNOWN`` instead of guessing.
        """
        caps = getattr(self.sim, "capabilities", None)
        has_gt = bool(getattr(caps, "has_object_ground_truth", True)) if caps is not None else True
        positions: dict[str, list[float]] = {}
        try:
            targets = getattr(obs, "targets", {}) or {}
            for name, vec in targets.items():
                arr = np.asarray(vec, dtype=float).reshape(-1)
                if arr.size >= 3 and np.all(np.isfinite(arr[:3])):
                    positions[str(name)] = [float(v) for v in arr[:3]]
        except Exception:
            positions = {}
        try:
            if has_gt and hasattr(self.sim, "tracked_object_position"):
                tracked = self.sim.tracked_object_position()
                if tracked is not None:
                    positions["__held_object__"] = [
                        float(v) for v in np.asarray(tracked, dtype=float).reshape(-1)[:3]
                    ]
        except Exception:
            pass
        held = None
        try:
            if has_gt and hasattr(self.sim, "held_object_offset"):
                held = self.sim.held_object_offset() is not None
        except Exception:
            held = None
        return {
            "positions": positions,
            "gripper": float(getattr(obs, "gripper", 0.0)),
            "holding": held,
        }

    def _watch_step(self, step: Any, obs: Any, robot_obs: Any) -> dict[str, Any]:
        """Watcher (SkillVerifier): verify the skill outcome from physical evidence.

        Returns a JSON-able report that is recorded in ``feedback_history`` and
        appended to the LLM feedback.  Never decides safety; the LLM still owns
        the success/failure judgement and the release interlock owns permitting
        a gripper open.
        """
        evidence = self._scene_evidence(obs)
        step_type = str(getattr(step, "type", ""))
        params = dict(getattr(step, "params", {}) or {})
        try:
            if step_type == "place":
                target_xyz = params.get("target_xyz")
                obj_xyz = evidence["positions"].get("__held_object__") or params.get("label_object_xyz")
                target_size = None
                sizes = getattr(obs, "target_sizes", {}) or {}
                for name, size in sizes.items():
                    if str(name) in str(params.get("label", "")) or str(name) in str(params.get("target", "")):
                        target_size = size
                        break
                placement = self.skill_verifier.verify_place(
                    object_xyz=obj_xyz,
                    target_xyz=target_xyz,
                    target_size_m=target_size,
                    gripper=evidence["gripper"],
                    was_moved_after_retreat=None,
                )
                report = {
                    "skill": step_type,
                    "verdict": "pass" if placement.success else "fail",
                    "layer": 3,
                    "evidence": "3-D support height + release",
                    "placement": placement.as_dict(),
                }
            elif step_type == "pick":
                lifted = None
                tracked = evidence["positions"].get("__held_object__")
                target_xyz = params.get("target_xyz")
                if tracked is not None and target_xyz is not None:
                    lifted = bool(float(tracked[2]) > float(target_xyz[2]) + 0.01)
                report_obj = self.skill_verifier.verify_pick(
                    gripper=evidence["gripper"],
                    object_lifted=lifted,
                    object_in_hand=evidence["holding"],
                )
                report = {
                    "skill": step_type,
                    "verdict": report_obj.verdict.value,
                    "layer": report_obj.layer,
                    "evidence": report_obj.evidence,
                    "reasons": list(report_obj.reasons),
                }
            else:
                report = {
                    "skill": step_type,
                    "verdict": "unknown",
                    "layer": 1,
                    "evidence": "no physical verifier for this skill type",
                }
        except Exception as exc:
            report = {
                "skill": step_type,
                "verdict": "unknown",
                "layer": 1,
                "error": f"{type(exc).__name__}: {exc}",
            }
        self.feedback_history.append({"watcher": report})
        return report

    def _monitor_scene(self, obs: Any, *, expected_holding: bool = False) -> list[dict[str, Any]]:
        """Monitor (SceneMonitor): watch positions/gripper over time for slips/drops."""
        evidence = self._scene_evidence(obs)
        try:
            events = self.scene_monitor.observe(
                positions=evidence["positions"],
                gripper=evidence["gripper"],
                holding=evidence["holding"],
                expected_holding=expected_holding,
            )
        except Exception as exc:
            self.runner.log("warn", f"场景监控失败: {type(exc).__name__}: {exc}")
            return []
        payloads = [event.as_dict() for event in events]
        if payloads:
            # Strip simulator ground-truth identifiers before showing the
            # events to the LLM: only the change kind and magnitude are
            # observable evidence, never `cube_pos` etc.
            safe = [
                {
                    "kind": p.get("kind", ""),
                    "magnitude_m": p.get("magnitude_m"),
                    "detail": (
                        "held object" if str(p.get("label", "")) == "__held_object__"
                        else "scene object"
                    ),
                }
                for p in payloads
            ]
            self.feedback_history.append({"monitor": safe})
            self.runner.log(
                "warn",
                "场景监控: " + "; ".join(f"{p['kind']}({p['detail']})" for p in safe),
            )
            return safe
        return []

    def _remember_scene(self, reflection: dict[str, Any], *, verified: Optional[bool]) -> None:
        """Scene Memory: record this round as a structured, searchable experience."""
        plan = self.runner.plan
        steps = list(getattr(plan, "steps", []) or []) if plan is not None else []
        first = steps[0] if steps else None
        last = steps[-1] if steps else None
        params0 = dict(getattr(first, "params", {}) or {}) if first is not None else {}
        paramsl = dict(getattr(last, "params", {}) or {}) if last is not None else {}
        outcome = "success" if verified is True else ("failed" if verified is False else "partial")
        failure_samples = [
            dict(item) for item in self.skill_memory
            if int(item.get("round", -1)) == int(self.turn_count)
        ]
        failure_type = ""
        if failure_samples:
            failure_type = str(failure_samples[-1].get("failure_type", ""))
        skill = str(getattr(last, "type", "") or "")
        camera = str(paramsl.get("camera", "") or params0.get("camera", "") or "")
        target = str(paramsl.get("label", "") or "")
        obj = str(params0.get("label", "") or "")
        try:
            self.scene_memory.record(
                task=self._instruction[:120],
                object=obj,
                target=target,
                camera=camera,
                target_pixel_width=self._pixel_width(obs_snapshot=None, params=paramsl),
                outcome=outcome,
                failure_type=failure_type,
                recovery_camera=str(reflection.get("recovery_camera", "") or ""),
                recovery_outcome=str(reflection.get("recovery_outcome", "") or ""),
                device=str(getattr(self.sim, "manipulator", "")),
                skill=skill,
                vision_agrees_physics=verified,
                notes=str(reflection.get("lesson", ""))[:300],
            )
        except Exception as exc:
            self.runner.log("warn", f"场景记忆写入失败: {type(exc).__name__}: {exc}")

    @staticmethod
    def _pixel_width(obs_snapshot: Any, params: dict[str, Any]) -> Optional[float]:
        """Optional target pixel width recorded with an experience entry."""
        width = params.get("pixel_width")
        if width is None:
            return None
        try:
            return float(width)
        except (TypeError, ValueError):
            return None

    def _scene_memory_guidance(self) -> dict[str, Any]:
        """Guidance-only camera hint from past experiences (never coordinates)."""
        try:
            return self.scene_memory.recommend_camera(task=self._instruction[:120])
        except Exception:
            return {}

    def _failure_process(self) -> dict[str, Any]:
        """Collect the detailed execution process for every failed skill.

        Only robot-observable data is included (phases, times, TCP/gripper
        values, alignment verdicts, slip/blocked warnings, step reasons); never
        simulator target coordinates or task-success flags.
        """
        alignments = [dict(item) for item in self.runner.alignment_history]
        phase_history = [
            dict(item)
            for item in getattr(self.runner, "phase_history", [])
        ]
        warning_events = [
            dict(event)
            for event in self.runner.events
            if str(event.get("kind", "")) in {"warn", "error", "align", "replan"}
        ]
        failures: list[dict[str, Any]] = []
        for step_number, outcome in enumerate(self.runner.step_outcomes):
            step_type = str(getattr(outcome, "type", ""))
            success = bool(getattr(outcome, "success", False))
            reason = str(getattr(outcome, "reason", "") or "")
            params = dict(getattr(outcome, "params", {}) or {})
            # Contact skills (pick/place/push) can finish "successfully" from
            # the motion layer while the physical effect is judged later by the
            # vision supervisor; they become failures only via an explicit
            # abort/slip reason or a failed visual confirmation.
            if success:
                continue
            phases = [
                item
                for item in phase_history
                if int(item.get("step_index", -1)) == step_number
            ]
            gates = [
                item
                for item in alignments
                if int(item.get("step_index", -1)) == step_number
            ]
            warnings = [
                str(event.get("message", ""))
                for event in warning_events
                if step_type and step_type in str(event.get("message", ""))
            ]
            failures.append(
                {
                    "step_index": step_number,
                    "step": {"type": step_type, "params": params},
                    "outcome_reason": reason,
                    "duration_s": round(float(getattr(outcome, "duration_s", 0.0) or 0.0), 3),
                    "chunks_used": int(getattr(outcome, "chunks_used", 0) or 0),
                    "phases": phases,
                    "alignment_gates": gates,
                    "warnings": warnings,
                }
            )
        return {
            "failures": failures,
            "events": warning_events[-20:],
            "alignment_history": alignments,
            "phase_history": phase_history[-40:],
            # Watcher / Monitor evidence collected this round (physical
            # verification + scene-change events), for the LLM to see.
            "watcher": [
                dict(item["watcher"])
                for item in self.feedback_history
                if isinstance(item, dict) and isinstance(item.get("watcher"), dict)
            ][-12:],
            "monitor": [
                list(item["monitor"])
                for item in self.feedback_history
                if isinstance(item, dict) and item.get("monitor")
            ][-12:],
        }

    def _reflect_after_round(
        self,
        *,
        forced_failure: bool = False,
        external_note: str = "",
        force: bool = False,
    ) -> None:
        """Post-round reflection -> compact cross-round memory in the conversation."""
        if (self._reflection_done and not force) or not self.real_mode_active:
            self._reflection_done = True
            return
        self._reflection_done = True
        try:
            obs = self.sim.observe(capture_images=True)
            robot_obs = self._robot_observation(obs, capture_images=False)
            self._remember_round_images(robot_obs)
            verified = False if forced_failure else self.runner.verified_success
            stats = self._supervisor_stats()
            metrics = self.runner.metrics()
            round_replans = int(self.replans)
            round_steps = int(metrics.get("steps", 0) or 0)
            round_sim_time = round(float(metrics.get("simulation_time_s", 0.0) or 0.0), 2)
            alignments = [dict(item) for item in self.runner.alignment_history]
            corrections = [
                item
                for item in alignments
                if not item.get("aligned")
                and any(abs(float(v)) > 1e-4 for v in item.get("corrections", []))
            ]
            confirmed_gate = any(bool(item.get("aligned")) for item in alignments)
            monitor_alerts = [
                str(event.get("message", ""))
                for event in self.runner.events
                if any(
                    marker in str(event.get("message", ""))
                    for marker in (
                        "held_object_slipped",
                        "gripper_empty_while_holding",
                        "object_disappeared",
                    )
                )
            ]
            clean_success = bool(
                verified is True and not forced_failure and not monitor_alerts
            )
            stat_text = (
                "; ".join(
                    f"{kind}: {value['confirmed']}/{value['total']} confirmed"
                    for kind, value in sorted(stats.items())
                )
                or "no visual step confirmations yet"
            )
            summary = (
                f"Round {self.turn_count} instruction: {self._instruction!r}. "
                f"Visual final verdict: "
                f"{'aligned' if verified is True else 'not aligned' if verified is False else 'unknown (aborted before final verdict)'}. "
                f"Completed: {bool(self.runner.completed)}; aborted: {bool(self.runner.aborted)}; "
                f"failed_reason: {self.runner.failed_reason or 'none'}. "
                f"Skill confirmations: {stat_text}. "
                f"Alignment gates: {len(alignments)} checks, {len(corrections)} correction request(s), "
                f"final confirmed={bool(confirmed_gate)}. "
                f"Metrics: steps={round_steps}, replans={round_replans}, "
                f"simulation_time_s={round_sim_time:.2f}. "
                f"Executed steps: {[outcome.type for outcome in self.runner.step_outcomes]}."
            )
            if forced_failure:
                summary += (
                    " EXTERNAL COMPLETION CHECK: NOT achieved (binary retry signal only; "
                    "no simulator state or object coordinates were provided)."
                )
            if monitor_alerts:
                summary += (
                    " RELIABILITY WARNING: monitor recorded "
                    + ", ".join(sorted({a[:120] for a in monitor_alerts})[:4])
                    + " during this round."
                )
                if verified is True:
                    summary += (
                        " The final visual verdict is aligned, but the object slipped/"
                        "was not held during the round: treat this as a LUCKY/PARTIAL "
                        "recovery, not a clean execution; do NOT speed_optimize as if "
                        "the recipe were clean."
                    )
            reflection = self.planner.reflect_real(
                self._instruction,
                observation=robot_obs,
                workspace_min=self.sim.workspace_min,
                workspace_max=self.sim.workspace_max,
                trace=self._real_plan_trace(),
                history=list(self.conversation),
                summary=summary,
                alignment_history=alignments,
                failure_process=self._failure_process() or None,
                external_note=external_note,
                playbook=dict(self.playbook) if self.playbook else None,
                outcome_ledger=self._outcome_ledger(),
                common_skills=list(self.common_skills),
                abstract_principles=list(self.abstract_principles),
                embodiment_profile=dict(self.embodiment_profile) if self.embodiment_profile else None,
                spatial_memory=list(self.spatial_memory),
            )
            lesson = str(reflection.get("lesson", "")).strip()
            next_time = str(reflection.get("next_time", "")).strip()
            refined = reflection.get("refined_skill") or {}
            playbook = reflection.get("playbook") if isinstance(reflection.get("playbook"), dict) else {}
            common_skills = (
                reflection.get("common_skills")
                if isinstance(reflection.get("common_skills"), list)
                else []
            )
            if common_skills:
                self.common_skills = [
                    dict(item) for item in common_skills if isinstance(item, dict)
                ][-5:]
            abstract_principles = (
                reflection.get("abstract_principles")
                if isinstance(reflection.get("abstract_principles"), list)
                else []
            )
            if abstract_principles:
                self.abstract_principles = [
                    dict(item)
                    for item in abstract_principles
                    if isinstance(item, dict)
                ][-6:]
            spatial_updates = reflection.get("spatial_memory")
            if isinstance(spatial_updates, list) and spatial_updates:
                merged: dict[tuple[str, str], dict[str, Any]] = {
                    (str(item.get("kind", "")), str(item.get("object", ""))): dict(item)
                    for item in self.spatial_memory
                    if isinstance(item, dict)
                }
                for item in spatial_updates:
                    if not isinstance(item, dict):
                        continue
                    key = (str(item.get("kind", "")), str(item.get("object", "")))
                    merged[key] = dict(item)
                self.spatial_memory = list(merged.values())[-10:]
                if self.spatial_memory:
                    self.spatial_memory_seed = self.seed
            # Remember the exact actions of a failed round so the next planner
            # must re-ground instead of repeating them verbatim.  A successful
            # round clears the avoid list; only actions judged failed are
            # recorded (a successful pick inside a failed round stays reusable).
            if verified is True and not forced_failure:
                self.avoid_actions = []
            else:
                self.avoid_actions = self._failed_action_entries()
            if playbook:
                self.playbook = dict(playbook)
            if isinstance(refined, dict) and any(
                str(v).strip() for v in refined.values()
            ):
                # End-of-round reflection is the authoritative per-round rule;
                # replace any same-skill step-level guess recorded earlier.
                self._record_skill_refinement(refined, source="reflection")
            self.round_history.append(
                {
                    "round": self.turn_count,
                    "instruction": self._instruction,
                    "verified_success": verified,
                    "completed": bool(self.runner.completed),
                    "failed_reason": self.runner.failed_reason,
                    "skill_stats": stats,
                    "alignment_checks": len(alignments),
                    "alignment_corrections": len(corrections),
                    "steps": round_steps,
                    "replans": round_replans,
                    "simulation_time_s": round_sim_time,
                    "playbook": dict(playbook) if playbook else {},
                    "common_skills": copy.deepcopy(self.common_skills),
                    "abstract_principles": copy.deepcopy(self.abstract_principles),
                    "embodiment_profile": copy.deepcopy(self.embodiment_profile),
                    "monitor_alerts": monitor_alerts,
                    "clean_success": clean_success,
                    "spatial_memory": copy.deepcopy(self.spatial_memory),
                    "avoid_actions": copy.deepcopy(self.avoid_actions),
                    "external_completion_check": bool(forced_failure),
                    "reflection": reflection,
                }
            )
            if lesson and lesson not in self.lessons:
                self.lessons.append(lesson)
                self.lessons = self.lessons[-int(self.max_lessons):]
            # Structured skill memory: record one sample per failed skill so
            # later rounds can select a recovery policy by failure class
            # instead of replaying prose only.
            self._record_failure_samples(alignments, verified=verified)
            # Scene Memory: persist this round's (task, object, target,
            # outcome, failure class, recovery) so later rounds can query
            # which camera/approach tends to work.  Guidance only.
            try:
                self._remember_scene(reflection, verified=verified)
            except Exception as exc:
                self.runner.log("warn", f"场景记忆写入失败: {type(exc).__name__}: {exc}")
            review = {
                "round": self.turn_count,
                "outcome": reflection.get("outcome", "partial"),
                "verified_success": verified,
                "scene_memory": self.scene_memory_summary(),
                "failed_reason": self.runner.failed_reason,
                "skill_stats": stats,
                "alignment_checks": len(alignments),
                "alignment_corrections": len(corrections),
                "steps": round_steps,
                "replans": round_replans,
                "simulation_time_s": round_sim_time,
                "external_completion_check": bool(forced_failure),
                "monitor_alerts": monitor_alerts,
                "clean_success": clean_success,
                "lesson": lesson,
                "next_time": next_time,
                "skill_tips": reflection.get("skill_tips", {}),
                "refined_skill": refined if isinstance(refined, dict) else {},
                "playbook": dict(playbook) if playbook else {},
                "common_skills": copy.deepcopy(self.common_skills),
                "abstract_principles": copy.deepcopy(self.abstract_principles),
                "spatial_memory": copy.deepcopy(self.spatial_memory),
            }
            self.conversation.append(
                {
                    "role": "user",
                    "content": "Session review of the previous round (real observations; use it to improve the next plan): "
                    + json.dumps(review, ensure_ascii=False),
                }
            )
            self.conversation.append(
                {
                    "role": "assistant",
                    "content": "Lesson for future rounds: "
                    + (lesson or "no new lesson")
                    + (f" Next time: {next_time}" if next_time else "")
                    + (
                        " Refined skill rule: "
                        + json.dumps(refined, ensure_ascii=False)
                        if isinstance(refined, dict) and refined
                        else ""
                    )
                    + (
                        " LLM playbook: " + json.dumps(playbook, ensure_ascii=False)
                        if playbook
                        else ""
                    )
                    + (
                        " Common skills: "
                        + json.dumps(self.common_skills, ensure_ascii=False)
                        if self.common_skills
                        else ""
                    )
                    + (
                        " Abstract principles: "
                        + json.dumps(self.abstract_principles, ensure_ascii=False)
                        if self.abstract_principles
                        else ""
                    ),
                }
            )
            self._trim_conversation()
            if playbook:
                decision = str(playbook.get("decision", "") or "unspecified")
                recipe = str(playbook.get("recipe", "") or "").strip()
                speed_goal = str(playbook.get("speed_goal", "") or "").strip()
                parts = [f"LLM playbook 决策[{decision}]"]
                if recipe:
                    parts.append(f"方案: {recipe[:180]}")
                if speed_goal:
                    parts.append(f"速度目标: {speed_goal[:120]}")
                if playbook.get("reason"):
                    parts.append(f"依据: {str(playbook['reason'])[:160]}")
                self.runner.log("learn", " · ".join(parts))
            if self.common_skills:
                common_parts = []
                for item in self.common_skills[-5:]:
                    common_parts.append(
                        f"[{item.get('skill') or '?'}] {str(item.get('action', ''))[:140]}"
                    )
                self.runner.log(
                    "learn",
                    f"公共可迁移技能（{len(self.common_skills)} 条）: "
                    + " | ".join(common_parts),
                )
            if self.abstract_principles:
                principle_parts = [
                    str(item.get("principle", "") or "")[:160]
                    for item in self.abstract_principles[-6:]
                    if str(item.get("principle", "") or "").strip()
                ]
                self.runner.log(
                    "learn",
                    f"抽象任务原则（{len(self.abstract_principles)} 条）: "
                    + " | ".join(principle_parts),
                )
            if self.spatial_memory:
                spatial_parts = []
                for item in self.spatial_memory[-8:]:
                    coords = item.get("target_xyz")
                    spatial_parts.append(
                        f"[{item.get('kind', '?')}:{item.get('object', '?')}] "
                        + (f"target_xyz={coords} " if coords is not None else "")
                        + f"conf={item.get('confidence', '?')}"
                    )
                self.runner.log(
                    "learn",
                    f"空间记忆（{len(self.spatial_memory)} 条，仅当前场景/seed）: "
                    + " | ".join(spatial_parts),
                )
            if lesson or next_time or refined:
                parts = [f"经验沉淀: {lesson}" if lesson else ""]
                if next_time:
                    parts.append(f"下次改进: {next_time}")
                if isinstance(refined, dict) and refined.get("action"):
                    parts.append(
                        f"精炼技能[{refined.get('skill') or '?'}]: {refined.get('action')}"
                    )
                self.runner.log("learn", " · ".join(part for part in parts if part))
        except Exception as exc:
            self.runner.log("warn", f"经验反思失败: {type(exc).__name__}: {exc}")

    def reflect_external_failure(self, note: str = "") -> dict[str, Any]:
        """Force a failure-focused reflection after a binary external retry signal.

        The benchmark retry loop uses the simulator's task-success only as a
        hidden evaluation gate.  It passes *only* "not achieved yet" to this
        method — no object coordinates, target names, simulator flags or
        distances.  Real-robot operation can use the same hook when a human or
        an independent verifier says "not done, try again".
        """
        if not self.real_mode_active:
            return {}
        before = len(self.round_history)
        self._reflection_done = False
        self._reflect_after_round(
            forced_failure=True,
            external_note=str(note or "The instruction has not been achieved yet."),
            force=True,
        )
        if len(self.round_history) > before:
            return dict(self.round_history[-1].get("reflection", {}) or {})
        return {}

    def _final_verify_real(
        self,
        observation: RobotObservation,
        calibrations: dict[str, CameraCalibration],
        *,
        failure_process: Optional[dict[str, Any]] = None,
        deterministic_evidence: Optional[dict[str, Any]] = None,
    ) -> Any:
        return self.planner.verify_completion_real(
            self._instruction,
            observation=observation,
            calibrations=calibrations,
            geometry=self.robot_geometry,
            workspace_min=self.sim.workspace_min,
            workspace_max=self.sim.workspace_max,
            trace=self._real_plan_trace(),
            history=list(self.conversation),
            failure_process=failure_process,
            deterministic_evidence=deterministic_evidence,
        )

    @staticmethod
    def _final_verify_conflicts(
        step: Any,
        outcome: Any,
        watcher: Optional[dict[str, Any]],
        monitor_events: Optional[Sequence[dict[str, Any]]],
    ) -> list[str]:
        """Deterministic evidence that contradicts a final VLM 'aligned'.

        A step can be visually mistaken for a stack when the cubes overlap in a
        close-up wrist view (e.g. the red cube slipped and fell behind the blue
        cube on the tabletop).  The final pick/place/push ``outcome.success`` is
        the reliable executor-side 3-D placement check (the UI shows it as
        ``steps_succeeded/steps``); if it is false, the visual verifier must not
        declare task success on its own.  Watcher=fail is only supporting
        evidence (verify_place can false-fail when target_xyz z is a base pixel),
        and step-end held_object_slipped is a normal-release artifact, so neither
        is used as a standalone veto.  ``gripper_empty_while_holding`` (empty
        fully-closed gripper before release) remains a direct slip signal.
        """
        conflicts: list[str] = []
        step_type = str(getattr(step, "type", ""))
        if step_type in {"pick", "place", "push"}:
            if not bool(getattr(outcome, "success", False)):
                reason = str(getattr(outcome, "reason", "") or "no reason")
                conflicts.append(f"{step_type} step outcome_success=false ({reason[:160]})")
        for event in monitor_events or []:
            if not isinstance(event, dict):
                continue
            kind = str(event.get("kind", "") or "")
            # ``held_object_slipped`` is emitted by SceneMonitor at the end of
            # a normal place release unless expected_holding is cleared; it is
            # NOT proof of a slip.  Only an empty fully-closed gripper while
            # actually holding is a deterministic slip signal.  Watcher=fail
            # is supporting evidence only (verify_place can false-fail when
            # target_xyz z is a base pixel rather than the top-face height).
            if kind == "gripper_empty_while_holding":
                detail = str(event.get("detail", "") or "")
                conflicts.append(f"monitor {kind}" + (f" ({detail[:140]})" if detail else ""))
        # Keep order but avoid duplicate lines from repeated samples.
        return list(dict.fromkeys(conflicts))

    def _on_step_finish_real(self, step: Any, outcome: Any, obs: Any) -> Optional[list[Any]]:
        """Real-robot feedback loop: fresh images + state, no oracle targets/success."""
        plan = self.runner.plan
        if plan is None:
            return None
        robot_obs = self._robot_observation(obs, capture_images=True)
        calibrations = self.sim.camera_calibrations()
        contact = step.type in ("pick", "place", "push")
        reported_success: Optional[bool] = None if contact else bool(outcome.success)
        reason = self._real_step_reason(step, outcome)
        state_line = f"状态反馈: {self._real_state_summary(robot_obs)} · {step.type} "
        # Surface the latest alignment-gate arbitration so the model knows why
        # the gripper stayed closed (never silently absorbed).
        recent_gates = [
            item
            for item in self.runner.alignment_history
            if int(item.get("step_index", -1))
            == int(getattr(self.runner, "_step_index", 0)) - 1
        ]
        if recent_gates:
            last_gate = recent_gates[-1]
            interlock = last_gate.get("interlock")
            if isinstance(interlock, dict):
                state_line += (
                    f" · 对齐仲裁={'允许' if interlock.get('allow') else '拒绝'}"
                    f"({'; '.join(str(v) for v in interlock.get('vetoes', [])) or '通过'})"
                )
        if contact:
            state_line += "执行结束（接触结果以图像为准）"
        else:
            state_line += "完成" if outcome.success else "未完成"
            if reason:
                state_line += f" ({reason})"
        # Watcher (SkillVerifier): physical evidence, independent of the
        # controller's "command finished" receipt.  Reported to the LLM as
        # extra context; it never replaces the model's own judgement.
        watcher = self._watch_step(step, obs, robot_obs)
        state_line += f" · Watcher={watcher.get('verdict', 'unknown')}"
        # Monitor (SceneMonitor): slip/drop/move changes since the last sample.
        # At step completion a place has already opened/released the object;
        # expecting it to still be held here would flag every normal release
        # as held_object_slipped.  Slip detection while holding happens at the
        # alignment-gate samples (check_alignment_real, expected_holding=True).
        monitor_events = self._monitor_scene(obs, expected_holding=False)
        if monitor_events:
            kinds = ", ".join(str(e.get("kind", "")) for e in monitor_events)
            state_line += f" · Monitor=[{kinds}]"
        self.feedback_history.append(
            {
                "step": {"type": step.type, "params": dict(step.params)},
                "robot_execution_success": reported_success,
                "hard_reason": reason,
                "state": robot_obs.state_dict(),
                "watcher": watcher,
                "monitor": monitor_events,
            }
        )
        is_last = self.runner._step_index >= len(plan.steps)
        if step.type == "stop":
            note = str(getattr(plan, "text", "") or "").strip()
            self.runner.log(
                "feedback",
                state_line + (" · 规划器给出 stop" + (f"（{note}）" if note else "")),
            )
            return None
        # Gate-unavailable guard: when the LLM call behind the alignment gate
        # fails (timeout / API error) the place is aborted *before release*.
        # The gripper stays closed and the object is still held, so a replan
        # that re-issues an identical place would just hit the same outage
        # again and burn the whole replan budget.  After two such aborts in a
        # row, stop and report instead of looping.
        if step.type == "place" and not outcome.success:
            gate_record = next(
                (
                    item
                    for item in reversed(self.runner.alignment_history)
                    if int(item.get("step_index", -1))
                    == int(getattr(self.runner, "_step_index", 0)) - 1
                ),
                None,
            )
            if isinstance(gate_record, dict) and gate_record.get("gate_unavailable"):
                self._gate_unavailable_count = int(
                    getattr(self, "_gate_unavailable_count", 0)
                ) + 1
                self.runner.log(
                    "warn",
                    f"对齐门不可用（{gate_record.get('reason', '') or 'unknown'}）"
                    f"第 {self._gate_unavailable_count} 次，夹爪保持闭合、物体仍在夹爪中；"
                    "不重复发起同一 place",
                )
                if self._gate_unavailable_count >= 2:
                    self.runner.log(
                        "feedback",
                        state_line
                        + f" · 对齐门连续 {self._gate_unavailable_count} 次不可用，"
                        "停止重试并报告（物体仍夹持，未松开）",
                    )
                    self._abort(
                        "alignment gate unavailable "
                        f"({self._gate_unavailable_count} times); "
                        "gripper kept closed, object still held"
                    )
                    return None
        # Every failed step sends its DETAILED execution process to the LLM.
        # A failed intermediate step always carries it; the final visual
        # verification also receives the accumulated process when any skill
        # aborted, so the model can explain why the goal was not reached.
        current_process = self._failure_process() or {}
        failure_process = None
        if self._step_failed_for_llm(step, outcome) or (
            bool(is_last) and current_process.get("failures")
        ):
            failure_process = current_process or None
        final_check = bool(is_last)
        if final_check:
            metrics_now = self.runner.metrics()
            deterministic_evidence = {
                "last_skill": {
                    "type": str(getattr(step, "type", "")),
                    "outcome_success": bool(getattr(outcome, "success", False)),
                    "outcome_reason": str(getattr(outcome, "reason", "") or "")[:240],
                },
                "watcher": {
                    "verdict": str(watcher.get("verdict", "unknown")),
                    "evidence": str(watcher.get("evidence", "") or "")[:240],
                },
                "monitor_events": [
                    {
                        "kind": str(item.get("kind", "")),
                        "detail": str(item.get("detail", "") or "")[:160],
                    }
                    for item in (monitor_events or [])
                    if isinstance(item, dict)
                ],
                "steps_succeeded": int(metrics_now.get("steps_succeeded", 0) or 0),
                "steps": int(metrics_now.get("steps", 0) or 0),
            }
            decision = self._final_verify_real(
                robot_obs,
                calibrations,
                failure_process=failure_process,
                deterministic_evidence=deterministic_evidence,
            )
            conflicts = self._final_verify_conflicts(
                step, outcome, watcher, monitor_events
            )
            # If the simulator's independent task-success flag already confirms
            # the final goal state (e.g. scripted tests where step-level target
            # approximations fail but the stack is physically achieved), do not
            # let a step-outcome mismatch veto the VLM success.  On real-robot
            # backends without such a flag, and in the user's false-positive
            # case (sim task_success=False), the deterministic conflict stands.
            sim_confirms = bool(getattr(self.sim, "task_success", False))
            if bool(decision.success) and conflicts and not sim_confirms:
                original_reason = str(decision.reason or "")
                decision.success = False
                decision.reason = (
                    "DETERMINISTIC FINAL VERIFY OVERRIDE: the visual verifier said "
                    "aligned, but deterministic evidence says the final placement is "
                    "not a clean success ("
                    + "; ".join(conflicts)
                    + "). "
                    + (f"VLM reason: {original_reason}" if original_reason else "")
                )
                self.runner.log(
                    "warn",
                    "最终校验裁决: VLM=一致，但确定性证据冲突 → 判未完成（lucky/partial），"
                    "进入失败反思/重试: " + "; ".join(conflicts),
                )
                if not self.runner.failed_reason:
                    self.runner.failed_reason = (
                        "deterministic final verification rejected VLM success: "
                        + "; ".join(conflicts)
                    )
            elif bool(decision.success):
                self.runner.log(
                    "learn",
                    "最终校验裁决: 思考模式 VLM=一致，且确定性证据无冲突"
                    "（step/Watcher/monitor）",
                )
        else:
            remaining = list(plan.steps[self.runner._step_index:])
            decision = self.planner.decide_from_feedback_real(
                self._instruction,
                observation=robot_obs,
                calibrations=calibrations,
                geometry=self.robot_geometry,
                workspace_min=self.sim.workspace_min,
                workspace_max=self.sim.workspace_max,
                last_step=step,
                last_success=reported_success,
                last_reason=reason,
                trace=self._real_plan_trace(),
                remaining_steps=remaining,
                history=list(self.conversation),
                failure_process=failure_process,
            )
        if final_check:
            self.runner.verified_success = bool(decision.success)
        self.feedback_history.append({"decision": decision.to_dict()})
        for item in reversed(self.feedback_history):
            if "step" in item and "supervisor_decision" not in item:
                item["supervisor_decision"] = decision.to_dict()
                break
        self._record_skill_refinement(decision)
        self.conversation.append({"role": "user", "content": f"State feedback: {state_line}"})
        self.conversation.append(
            {"role": "assistant", "content": json.dumps(decision.to_dict(), ensure_ascii=False)}
        )
        self._trim_conversation()
        verdict = (
            ("一致" if decision.success else "未完成")
            if final_check
            else ("成功" if decision.success else "失败")
        )
        tag = str(decision.source)
        if getattr(decision, "model", ""):
            mode = "思考" if getattr(decision, "thinking", False) else "不思考"
            tag = f"{tag}/{decision.model}·{mode}"
        stage = "最终校验" if final_check else "判定"
        self.runner.log(
            "feedback",
            f"{state_line} → {stage}[{tag}]: {verdict}"
            + (f" ({decision.reason})" if decision.reason else ""),
        )
        if decision.steps:
            if self.replans >= self.max_replans:
                self.runner.log(
                    "feedback", state_line + f" · 已达最大重规划次数 {self.max_replans}"
                )
                if final_check and not decision.success:
                    self.runner.failed_reason = decision.reason or "final verification failed"
                return None
            self.replans += 1
            self.runner.log(
                "replan",
                "修正步骤: " + ", ".join(f"{s.type} {s.params}" for s in decision.steps),
            )
            return list(decision.steps)
        if final_check:
            if not decision.success:
                self.runner.failed_reason = decision.reason or "final verification failed"
                self.runner.log("error", f"最终校验与任务目标不一致: {decision.reason}")
            return None
        if decision.success:
            return None
        self.replans += 1
        self.runner.verified_success = False
        self._abort(decision.reason or reason or "step failed")
        return None

    def _state_snapshot(self, obs: Any) -> dict[str, Any]:
        """NumPy-friendly observation summary fed back to the planner."""
        caps = getattr(self.sim, "capabilities", None)
        has_gt = bool(getattr(caps, "has_object_ground_truth", True)) if caps is not None else True
        try:
            held = (
                self.sim.held_object_offset() is not None
                if hasattr(self.sim, "held_object_offset") and has_gt
                else False
            )
        except Exception:
            held = False
        return {
            "env": self.sim.env_name,
            "tcp": [round(float(v), 4) for v in np.asarray(obs.tcp, dtype=float).reshape(-1)[:3]],
            "gripper": round(float(obs.gripper), 3),
            "targets": {
                name: [round(float(x), 4) for x in np.asarray(vec, dtype=float).reshape(-1)[:3]]
                for name, vec in (getattr(obs, "targets", {}) or {}).items()
            },
            "target_graspable": dict(getattr(obs, "target_graspable", {}) or {}),
            "target_sizes": {
                str(name): [round(float(v), 4) for v in np.asarray(size, dtype=float).reshape(-1)[:3]]
                for name, size in (getattr(obs, "target_sizes", {}) or {}).items()
            },
            "objects": [
                [round(float(x), 4) for x in pos[:3]]
                for pos in (
                    self.sim.movable_object_positions()
                    if hasattr(self.sim, "movable_object_positions") and has_gt
                    else []
                )
            ],
            "task_success": bool(getattr(self.sim, "task_success", False)),
            "held": held,
        }

    def _abort(self, reason: str) -> None:
        self.runner.aborted = True
        self.runner.completed = True
        self.runner.failed_reason = str(reason)
        self.runner.log("error", f"任务终止: {reason}")

    def _place_target_list(self, step: Any) -> Optional[list[float]]:
        """Intended drop point (offset applied) for the place step in flight."""
        if getattr(step, "type", "") != "place":
            return None
        target = getattr(self.runner, "_place_target_pos", None)
        if target is None:
            return None
        return [float(v) for v in np.asarray(target, dtype=float).reshape(-1)[:3]]

    def _place_verified(self, snapshot: dict[str, Any], place_target: list[float]) -> bool:
        """True when a movable object really rests at the intended drop point.

        The height matters as much as the horizontal position: an object that
        was released above a stack and rolled off to the table must not be
        accepted as placed on top of it.
        """
        target = np.asarray(place_target, dtype=float).reshape(-1)[:3]
        for pos in snapshot.get("objects") or []:
            try:
                p = np.asarray(pos, dtype=float).reshape(-1)[:3]
            except Exception:
                continue
            if float(np.linalg.norm(p[:2] - target[:2])) <= 0.08 and abs(
                float(p[2]) - float(target[2])
            ) <= 0.030:
                return True
        return False

    def _on_step_finish(self, step: Any, outcome: Any, obs: Any) -> Optional[list[Any]]:
        """Agent-style state feedback: verify one step and ask the planner to judge/correct."""
        if self.real_mode_active:
            return self._on_step_finish_real(step, outcome, obs)
        plan = self.runner.plan
        if plan is None:
            return None
        snapshot = self._state_snapshot(obs)
        self.feedback_history.append(
            {
                "step": {"type": step.type, "params": dict(step.params)},
                "success": bool(outcome.success),
                "reason": str(outcome.reason),
                "state": snapshot,
            }
        )
        # How far the targets moved since the previous feedback (a failed grasp
        # that shoves the object is a strong signal to stop retrying).
        displacements = {
            name: float(np.linalg.norm(np.asarray(pos, dtype=float) - np.asarray(prev, dtype=float)))
            for name, pos in snapshot["targets"].items()
            if (prev := self._last_targets.get(name)) is not None
        }
        self._last_targets = {name: list(pos) for name, pos in snapshot["targets"].items()}
        moved_name = max(displacements, key=displacements.get) if displacements else ""
        moved = displacements.get(moved_name, 0.0) if moved_name else 0.0
        self._consecutive_failures = 0 if outcome.success else self._consecutive_failures + 1
        state_line = (
            f"状态反馈: TCP=({snapshot['tcp'][0]:.3f},{snapshot['tcp'][1]:.3f},{snapshot['tcp'][2]:.3f}) "
            f"gripper={snapshot['gripper']:.2f} · {step.type} {'✓' if outcome.success else '✗'}"
            + (f" ({outcome.reason})" if outcome.reason else "")
            + (f" · 物体位移 {moved_name}={moved:.3f}m" if moved >= 0.005 else "")
        )
        is_last = self.runner._step_index >= len(plan.steps)
        # A deliberate stop is the planner's verdict (e.g. "the red ball is a fixed
        # marker, it cannot be grasped"): end the turn instead of feeding it back
        # and letting the model talk itself into a pick/place retry loop.
        if step.type == "stop":
            note = ""
            plan_text = str(getattr(self.runner.plan, "text", "") or "").strip()
            if plan_text:
                note = f"（{plan_text}）"
            self.runner.log(
                "feedback",
                state_line + f" · 规划器给出 stop{note}，本轮结束",
            )
            return None
        place_target = self._place_target_list(step)
        place_ok = bool(
            outcome.success
            and is_last
            and step.type == "place"
            and place_target is not None
            and self._place_verified(snapshot, place_target)
        )
        if place_ok:
            self.runner.log(
                "feedback",
                state_line + " · 物体已落在预期放置点附近，判定完成",
            )
        if not outcome.success and self._consecutive_failures >= 2 and moved >= 0.02:
            self.runner.log("feedback", state_line + " · 连续失败且物体被推移，终止重试")
            self._abort(
                f"repeated {step.type} failure: the object is being pushed away "
                f"({moved_name} moved {moved:.3f} m)"
            )
            return None
        if outcome.success and not is_last:
            self.runner.log("feedback", state_line)
            return None
        if not outcome.success and self.replans >= self.max_replans:
            self.runner.log("feedback", state_line + f" · 已达最大重规划次数 {self.max_replans}")
            self._abort(outcome.reason or "step failed")
            return None
        # Tiered models: the per-step supervision loop runs on the cheap
        # non-thinking model; the final check re-enables the reasoning model
        # (see DexSuitePlanner.verify_completion).
        final_check = bool(outcome.success and is_last)
        if final_check and hasattr(self.planner, "verify_completion"):
            decision = self._final_verify(obs, snapshot, place_target)
        else:
            decision = self.planner.decide_from_feedback(
                self._instruction,
                last_step=step,
                last_success=bool(outcome.success),
                last_reason=str(outcome.reason),
                env_name=self.sim.env_name,
                tcp=obs.tcp,
                workspace_min=self.sim.workspace_min,
                workspace_max=self.sim.workspace_max,
                targets=getattr(obs, "targets", {}) or {},
                target_colors=getattr(obs, "target_colors", None),
                target_graspable=getattr(obs, "target_graspable", None),
                objects=snapshot["objects"],
                gripper=float(obs.gripper),
                task_success=bool(self.sim.task_success),
                replan_index=self.replans,
                place_target=place_target,
                target_sizes=getattr(obs, "target_sizes", None),
            )
        self.feedback_history.append({"decision": decision.to_dict()})
        self.conversation.append({"role": "user", "content": f"State feedback: {state_line}"})
        self.conversation.append(
            {"role": "assistant", "content": json.dumps(decision.to_dict(), ensure_ascii=False)}
        )
        self._trim_conversation()
        verdict = "一致" if decision.success else "未完成"
        tag = str(decision.source)
        if getattr(decision, "model", ""):
            mode = "思考" if getattr(decision, "thinking", False) else "不思考"
            tag = f"{tag}/{decision.model}·{mode}"
        stage = "最终校验" if final_check else "判定"
        self.runner.log(
            "feedback",
            f"{state_line} → {stage}[{tag}]: {verdict}"
            + (f" ({decision.reason})" if decision.reason else ""),
        )
        if decision.steps:
            if place_ok:
                # A state-verified placement wins over the model's opinion;
                # re-running pick/place here is what used to loop forever.
                self.runner.log(
                    "feedback",
                    "物体位置已由状态验证，忽略模型的修正建议",
                )
                return None
            if self.replans >= self.max_replans:
                self.runner.log(
                    "feedback",
                    state_line + f" · 已达最大重规划次数 {self.max_replans}",
                )
                if final_check and not decision.success:
                    self.runner.failed_reason = decision.reason or "final verification failed"
                return None
            self.replans += 1
            self.runner.log(
                "replan",
                "修正步骤: " + ", ".join(f"{s.type} {s.params}" for s in decision.steps),
            )
            return list(decision.steps)
        if final_check:
            if not decision.success and not place_ok:
                self.runner.failed_reason = decision.reason or "final verification failed"
                self.runner.log(
                    "error",
                    f"最终校验与任务目标不一致: {decision.reason}",
                )
            return None
        if not outcome.success and not decision.success:
            self.replans += 1
            self._abort(decision.reason or outcome.reason or "step failed")
        return None

    def _plan_trace(self) -> list[str]:
        """Executed plan as plain text lines for the final verification prompt."""
        lines: list[str] = []
        for item in self.runner.step_outcomes:
            status = "ok" if item.success else "failed"
            reason = f" ({item.reason})" if item.reason else ""
            lines.append(f"{item.type} {dict(item.params)} -> {status}{reason}")
        return lines

    def _final_verify(
        self,
        obs: Any,
        snapshot: dict[str, Any],
        place_target: Optional[list[float]],
    ) -> Any:
        """Ask the reasoning model whether the final state matches the goal."""
        return self.planner.verify_completion(
            self._instruction,
            trace=self._plan_trace(),
            env_name=self.sim.env_name,
            tcp=obs.tcp,
            workspace_min=self.sim.workspace_min,
            workspace_max=self.sim.workspace_max,
            targets=getattr(obs, "targets", {}) or {},
            target_colors=getattr(obs, "target_colors", None),
            target_graspable=getattr(obs, "target_graspable", None),
            target_sizes=getattr(obs, "target_sizes", None),
            objects=snapshot["objects"],
            gripper=float(obs.gripper),
            task_success=bool(self.sim.task_success),
            place_target=place_target,
        )

    def tick(self, control_steps: int = 1) -> bool:
        was_active = bool(self._round_active)
        running = self.runner.tick(control_steps=control_steps)
        if self.run is not None:
            self.run.events = list(self.runner.events)
            self.run.completed = self.runner.completed
            self.run.failed_reason = self.runner.failed_reason
        if was_active and not running and not self._reflection_done:
            self._reflect_after_round()
            if self.run is not None:
                self.run.events = list(self.runner.events)
                self.run.completed = self.runner.completed
                self.run.failed_reason = self.runner.failed_reason
        return running

    def is_running(self) -> bool:
        return self.runner.is_running()

    def reset(self, seed: Optional[int] = None, *, keep_memory: bool = False) -> None:
        """Reset the episode (optionally preserving cross-attempt learning).

        ``keep_memory=True`` resets the scene and per-round execution state
        while preserving lessons, refined skills, structured skill memory,
        scene memory and the multi-turn conversation.  It is used by the
        reflection retry loop: a failed attempt is reflected, the scene is
        reset to the same seed, and the next attempt plans with what was
        learned.  Normal reset/UI env switching keeps the historic behaviour.
        """
        saved: dict[str, Any] = {}
        if keep_memory:
            for name in (
                "lessons",
                "skill_refinements",
                "skill_memory",
                "round_history",
                "conversation",
                "playbook",
                "common_skills",
                "abstract_principles",
                "embodiment_profile",
                "spatial_memory",
                "spatial_memory_seed",
                "avoid_actions",
                "previous_round_images",
                "previous_round_seed",
                "transfer_source",
            ):
                saved[name] = copy.deepcopy(getattr(self, name))
            saved["turn_count"] = int(self.turn_count)
        target_seed = self.seed if seed is None else seed
        self.sim.reset(seed=target_seed)
        self.runner.plan = None
        self.runner.completed = False
        self.runner.aborted = False
        self.replans = 0
        self.feedback_history = []
        self.lessons = []
        self.skill_refinements = []
        self.playbook = {}
        self.common_skills = []
        self.abstract_principles = []
        self.embodiment_profile = {}
        self.spatial_memory = []
        self.spatial_memory_seed = None
        self.avoid_actions = []
        self.previous_round_images = {}
        self.previous_round_seed = None
        self._current_round_start_images = {}
        self.transfer_source = ""
        self.round_history = []
        self._round_active = False
        self._reflection_done = True
        self.conversation = []
        self.turn_count = 0
        self.runner.events = []
        self.runner.step_outcomes = []
        self.runner.sim_time = 0.0
        self.runner._step_index = 0
        self.runner._current_step = None
        self.runner._current_phase = None
        self.runner._buffer = None
        self.runner._cursor = 0
        self.runner.verified_success = None
        self.visual_context.reset()
        self.last_visual_stats = {}
        self.run = None
        self.runner.alignment_history = []
        self.runner.phase_history = []
        if keep_memory:
            for name, value in saved.items():
                setattr(self, name, value)
            if (
                self.spatial_memory_seed is not None
                and int(self.spatial_memory_seed) != int(target_seed)
            ):
                # A different seed is a different scene: spatial anchors are
                # invalid, while general skills/lessons still transfer.
                self.spatial_memory = []
                self.avoid_actions = []
            if (
                self.previous_round_seed is not None
                and int(self.previous_round_seed) != int(target_seed)
            ):
                # Previous-round images belong to the old scene/seed as well.
                self.previous_round_images = {}
                self.previous_round_seed = None
            self.spatial_memory_seed = target_seed
            self._trim_conversation()

    def close(self) -> None:
        self.sim.close()

    def snapshot(self) -> dict[str, Any]:
        obs = self.sim.observe(capture_images=True)
        return {
            "env": self.sim.env_name,
            "manipulator": self.sim.manipulator,
            "gripper": self.gripper,
            "tcp": obs.tcp.tolist(),
            "q": obs.q.tolist(),
            "gripper": float(obs.gripper),
            "time": float(obs.time),
            "task_success": bool(self.sim.task_success),
            "targets": {name: np.asarray(value, dtype=float).reshape(-1)[:3].tolist() for name, value in (getattr(obs, "targets", {}) or {}).items() if np.asarray(value).size >= 3},
        }
