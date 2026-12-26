"""Tests for the XR-Harness-inspired System-1 runtime modules.

Covers the four borrowed ideas:

* RAP-style capability discovery  (``runtime.capabilities``)
* Watcher / SkillVerifier         (``runtime.verifier``)
* Monitor / SceneMonitor          (``runtime.monitor``)
* Scene Memory                    (``runtime.scene_memory``)
"""

from __future__ import annotations

import numpy as np
import pytest


# ---------------------------------------------------------------------------
# RAP-style capability discovery
# ---------------------------------------------------------------------------


class _FakeBackend:
    env_name = "fake_arm"
    control_dt = 0.02
    workspace_min = np.array([-1.0, -1.0, 0.0])
    workspace_max = np.array([1.0, 1.0, 1.0])

    class capabilities:  # noqa: N801 - mimics the dataclass attribute
        world_state_source = "vision"
        has_depth = True
        has_tactile = False
        has_grasp_state = False

    def qpos(self):
        return np.zeros(7)

    def gripper_value(self):
        return 0.4

    def solve_ik(self, target, *, q_init=None, orientation="hold"):
        return np.asarray(target, dtype=float)

    def observe(self, capture_images: bool = False):
        return _Obs()


class _Obs:
    images = {"front": np.zeros((4, 4, 3), dtype=np.uint8)}
    depth_images = {"front": np.ones((4, 4), dtype=np.float32)}


@pytest.mark.unit
class TestCapabilityDiscovery:
    def test_describe_backend_builds_device_tree(self) -> None:
        from llm_robot.runtime.capabilities import describe_backend

        desc = describe_backend(_FakeBackend())
        assert desc.robot_id == "fake_arm"
        assert desc.supports("arm.move_eef")
        assert desc.supports("hand.move_joints")
        assert desc.supports("camera.depth")  # has_depth=True
        assert not desc.supports("sensor.contact")  # no tactile / grasp state
        kinds = sorted(dev.kind for dev in desc.devices)
        assert kinds == ["arm", "camera", "hand"]
        # The descriptor is JSON-friendly.
        import json

        payload = json.loads(json.dumps(desc.as_dict()))
        assert payload["robot_id"] == "fake_arm"

    def test_describe_uses_an_explicit_describe_method(self) -> None:
        from llm_robot.runtime.capabilities import RobotDescriptor, describe_backend

        class _Custom(_FakeBackend):
            def describe(self):
                return RobotDescriptor(robot_id="custom", devices=())

        desc = describe_backend(_Custom())
        assert desc.robot_id == "custom"
        assert not desc.supports("arm.move_eef")  # respects the declaration

    def test_read_and_write_capability(self) -> None:
        from llm_robot.runtime.capabilities import read_capability, write_capability

        backend = _FakeBackend()
        assert np.allclose(read_capability(backend, "arm.state"), np.zeros(7))
        assert read_capability(backend, "hand.state") == 0.4
        images = read_capability(backend, "camera.rgb")
        assert "front" in images
        depth = read_capability(backend, "camera.depth")
        assert "front" in depth
        q = write_capability(backend, "arm.move_eef", {"target_xyz": [0.1, 0.2, 0.3]})
        assert np.allclose(q, [0.1, 0.2, 0.3])
        with pytest.raises(KeyError):
            read_capability(backend, "arm.teleport")

    def test_legacy_describe_is_merged_not_mistaken_for_rap(self) -> None:
        """DexSuite's free-form ``describe()`` must not yield an empty tree."""
        from llm_robot.runtime.capabilities import describe_backend

        class _Legacy(_FakeBackend):
            arm_dof = 7
            joint_low = np.full(7, -2.5)
            joint_high = np.full(7, 2.5)
            camera_names = ("front", "wrist")
            manipulator = "franka"
            gripper = "robotiq"

            def describe(self):
                # Legacy introspection: no ``devices`` key, so it is NOT a RAP
                # descriptor and must be merged into the derived tree.
                return {
                    "env": "reach",
                    "manipulator": self.manipulator,
                    "gripper": self.gripper,
                    "arm_dof": 7,
                    "cameras": list(self.camera_names),
                    "workspace_min": [-1, -1, 0],
                    "workspace_max": [1, 1, 1],
                }

        desc = describe_backend(_Legacy())
        assert desc.robot_id == "reach"
        assert desc.supports("arm.move_eef")
        arm = desc.device("arm")
        assert arm is not None and arm.attributes["dof"] == 7
        assert desc.device("camera").attributes["cameras"] == ["front", "wrist"]
        # Declared read capabilities are answerable by the backend.
        from llm_robot.runtime.capabilities import read_capability

        lim = read_capability(_Legacy(), "arm.limits")
        assert lim["min"][0] == pytest.approx(-2.5)
        ws = read_capability(_Legacy(), "arm.workspace")
        assert ws["max"][2] == pytest.approx(1.0)

    def test_undeclared_read_capability_is_not_silently_answered(self) -> None:
        """``_FakeBackend`` has no joint limits: don't declare then fail."""
        from llm_robot.runtime.capabilities import describe_backend

        desc = describe_backend(_FakeBackend())
        assert not desc.supports("arm.limits")

    def test_write_eef_forwards_q_init_and_orientation(self) -> None:
        from llm_robot.runtime.capabilities import write_capability

        seen: dict[str, object] = {}

        class _Recording(_FakeBackend):
            def solve_ik(self, target, *, q_init=None, orientation="hold"):
                seen.update(q_init=q_init, orientation=orientation)
                return np.asarray(target, dtype=float)

        q_init = np.arange(7, dtype=float)
        write_capability(
            _Recording(),
            "arm.move_eef",
            {"target_xyz": [0.1, 0.2, 0.3], "q_init": q_init, "orientation": "down"},
        )
        assert np.array_equal(seen["q_init"], q_init)
        assert seen["orientation"] == "down"


# ---------------------------------------------------------------------------
# Watcher / SkillVerifier
# ---------------------------------------------------------------------------


@pytest.mark.unit
class TestSkillVerifier:
    def test_place_success_needs_height_and_release(self) -> None:
        from llm_robot.runtime.verifier import verify_place

        # object rests one 5 cm cube height above the support's centre
        ok = verify_place(
            object_xyz=[0.50, 0.00, 0.075],
            target_xyz=[0.50, 0.00, 0.025],
            target_size_m=[0.05, 0.05, 0.05],
            gripper=0.0,
        )
        assert ok.success is True
        assert ok.object_on_target_support and ok.object_is_stable and ok.gripper_released

        # Same XY but the object is at table height (not stacked): must fail
        # even though the 2-D pixel centre looks right.
        not_stacked = verify_place(
            object_xyz=[0.50, 0.00, 0.025],
            target_xyz=[0.50, 0.00, 0.025],
            target_size_m=[0.05, 0.05, 0.05],
            gripper=0.0,
        )
        assert not_stacked.success is False
        assert not not_stacked.object_on_target_support

        # Still gripping -> not a completed place.
        still_held = verify_place(
            object_xyz=[0.50, 0.00, 0.075],
            target_xyz=[0.50, 0.00, 0.025],
            target_size_m=[0.05, 0.05, 0.05],
            gripper=0.6,
        )
        assert still_held.success is False

    def test_place_requires_current_evidence(self) -> None:
        from llm_robot.runtime.verifier import verify_place

        missing = verify_place(object_xyz=None, target_xyz=[0.5, 0.0, 0.025])
        assert missing.success is False
        assert any("unavailable" in r for r in missing.reasons)

    def test_pick_verifier_flags_empty_grasp(self) -> None:
        from llm_robot.runtime.verifier import SkillVerifier, VerificationVerdict

        verifier = SkillVerifier()
        ok = verifier.verify_pick(gripper=0.55, object_lifted=True, object_in_hand=True)
        assert ok.verdict is VerificationVerdict.PASS
        empty = verifier.verify_pick(gripper=1.0, object_lifted=False, object_in_hand=False)
        assert empty.verdict is VerificationVerdict.FAIL
        assert any("empty air" in r for r in empty.reasons)
        unknown = verifier.verify_pick(gripper=None, object_lifted=None)
        assert unknown.verdict is VerificationVerdict.UNKNOWN


# ---------------------------------------------------------------------------
# Monitor / SceneMonitor
# ---------------------------------------------------------------------------


@pytest.mark.unit
class TestSceneMonitor:
    def test_detects_uncommanded_movement_and_slip(self) -> None:
        from llm_robot.runtime.monitor import MonitorEventKind, SceneMonitor

        monitor = SceneMonitor()
        monitor.observe(positions={"red": [0.4, 0.0, 0.025], "blue": [0.5, 0.0, 0.025]}, gripper=0.6)
        events = monitor.observe(
            positions={"red": [0.4, 0.0, 0.025], "blue": [0.5, 0.0, 0.025]}, gripper=0.6
        )
        assert events == []

        # The blue cube jumps 5 cm and the gripper fully closes while holding.
        events = monitor.observe(
            positions={"red": [0.4, 0.0, 0.025], "blue": [0.55, 0.0, 0.025]},
            gripper=1.0,
            expected_holding=True,
        )
        kinds = {event.kind for event in events}
        assert MonitorEventKind.OBJECT_MOVED in kinds
        assert MonitorEventKind.GRIPPER_EMPTY_WHILE_HOLDING in kinds
        moved = next(e for e in events if e.kind is MonitorEventKind.OBJECT_MOVED)
        assert moved.magnitude_m == pytest.approx(0.05, abs=0.005)

    def test_disappearance_and_summary(self) -> None:
        from llm_robot.runtime.monitor import MonitorEventKind, SceneMonitor

        monitor = SceneMonitor()
        monitor.observe(positions={"red": [0.4, 0.0, 0.025], "blue": [0.5, 0.0, 0.025]})
        # An empty/None sample is "no observation", not "everything vanished".
        monitor.observe(positions={})
        assert monitor.events == []
        # "blue" now missing from the sample -> disappeared; "green" is new.
        events = monitor.observe(positions={"red": [0.4, 0.0, 0.025], "green": [0.3, 0.0, 0.025]})
        kinds = {e.kind for e in events}
        assert MonitorEventKind.OBJECT_DISAPPEARED in kinds
        assert MonitorEventKind.OBJECT_APPEARED in kinds
        assert monitor.summary()["total"] >= 2


# ---------------------------------------------------------------------------
# Scene Memory
# ---------------------------------------------------------------------------


@pytest.mark.unit
class TestSceneMemory:
    def test_records_are_structured_and_searchable(self) -> None:
        from llm_robot.runtime.scene_memory import SceneMemory

        memory = SceneMemory()
        memory.record(
            task="stack_object",
            object="red_cube",
            target="blue_cube",
            camera="front",
            target_pixel_width=10,
            outcome="failed",
            failure_type="target_localization_error",
            recovery_camera="wrist",
            recovery_outcome="success",
            skill="place",
        )
        memory.record(
            task="stack_object",
            object="red_cube",
            target="blue_cube",
            camera="wrist",
            target_pixel_width=40,
            outcome="success",
            skill="place",
        )
        failed = memory.search(task="stack_object", outcome="failed")
        assert len(failed) == 1
        assert failed[0].failure_type == "target_localization_error"
        assert failed[0].recovery_camera == "wrist"
        assert len(memory.search(camera="wrist")) == 1
        assert memory.summary()["total"] == 2

    def test_recommend_camera_is_guidance_only(self) -> None:
        from llm_robot.runtime.scene_memory import SceneMemory
        from llm_robot.runtime.scene_memory import SceneMemoryEntry

        memory = SceneMemory()
        memory.add(SceneMemoryEntry(task="stack", camera="front", outcome="failed"))
        memory.add(SceneMemoryEntry(task="stack", camera="wrist", outcome="success"))
        memory.add(SceneMemoryEntry(task="stack", camera="wrist", outcome="success"))
        advice = memory.recommend_camera(task="stack")
        assert advice["camera"] == "wrist"
        assert advice["guidance_only"] is True
        assert advice["counts"]["wrist"]["success"] == 2
        # No coordinates are ever returned.
        assert "xyz" not in advice

    def test_json_round_trip(self, tmp_path) -> None:
        from llm_robot.runtime.scene_memory import SceneMemory

        memory = SceneMemory()
        memory.record(task="pick", object="red", camera="wrist", outcome="success")
        path = tmp_path / "scene_memory.json"
        memory.save(path)
        loaded = SceneMemory.load(path)
        assert len(loaded) == 1
        assert loaded.entries()[0].task == "pick"
        assert loaded.entries()[0].camera == "wrist"


@pytest.mark.unit
class TestControllerRuntimeSurface:
    def test_controller_exposes_capability_discovery_and_runtime_modules(self) -> None:
        from llm_robot.agent.orchestrator import DemoController
        from llm_robot.core.robot_backend import DummyRealRobotBackend

        backend = DummyRealRobotBackend(arm_dof=7)
        controller = DemoController(
            "reach",
            use_deepseek=False,
            llm_input_mode="oracle",
            backend=backend,
            camera_size=32,
        )
        try:
            desc = controller.describe_robot()
            assert desc["robot_id"]
            assert "devices" in desc and desc["devices"]
            caps = controller.robot_capabilities()
            assert "arm.move_eef" in caps
            assert "hand.move_joints" in caps
            # Watcher / Monitor / Scene Memory are live on the controller.
            assert controller.scene_memory_summary()["total"] == 0
            assert controller.scene_monitor_summary()["total"] == 0
            controller.scene_memory.record(
                task="stack_object", object="red_cube", camera="wrist", outcome="success"
            )
            assert controller.scene_memory_summary()["total"] == 1
        finally:
            controller.close()


# ---------------------------------------------------------------------------
# Alignment decision layer (Cerebellum / pure logic)
# ---------------------------------------------------------------------------


@pytest.mark.unit
class TestAlignmentDecision:
    def _geometry(self, xy_error: float = 0.02):
        from llm_robot.safety.release_interlock import check_geometry_alignment

        # object at x=0.48, target at x=0.50 -> correction +0.02 in x
        return check_geometry_alignment(
            target_xy=np.array([0.50, 0.0]),
            object_xy=np.array([0.50 - xy_error, 0.0]),
            max_xy_error_m=0.015,
        )

    def _interlock(self):
        from llm_robot.safety.release_interlock import ReleaseInterlock

        return ReleaseInterlock()

    def test_normalize_corrections_clips_and_zeroes_dz(self) -> None:
        from llm_robot.runtime.alignment import normalize_corrections

        corr = normalize_corrections({"dx": 0.2, "dy": -0.2, "dz": 0.9})
        assert corr[0] == pytest.approx(0.05)
        assert corr[1] == pytest.approx(-0.05)
        assert corr[2] == 0.0
        assert np.allclose(normalize_corrections([0.01, 0.02, 0.0]), [0.01, 0.02, 0.0])
        assert np.allclose(normalize_corrections("junk"), [0.0, 0.0, 0.0])

    def test_evaluate_alignment_release_blocked_by_geometry(self) -> None:
        from llm_robot.runtime.alignment import AlignmentBudget, evaluate_alignment

        interlock = self._interlock()
        outcome = evaluate_alignment(
            aligned=True,
            action="release",
            corrections=np.zeros(3),
            holding=True,
            confidence=0.9,
            evidence="looks centred",
            geometry=self._geometry(0.02),  # 20 mm > 15 mm -> not allowed
            interlock_evaluate=interlock.evaluate,
            budget=AlignmentBudget(),
            perceived_hold=True,
        )
        # A geometry-failing release is vetoed, and since the geometry knows
        # the exact offset (20 mm vs 15 mm gate) it turns into a correction
        # instead of an abort -> replan that re-issues the same place.
        assert outcome.action == "correct"
        assert outcome.vetoed is True
        assert outcome.geometry_correction is True
        assert np.asarray(outcome.corrections)[0] == pytest.approx(0.02, abs=0.003)

    def test_evaluate_alignment_correct_uses_geometry_when_model_gives_zero(self) -> None:
        from llm_robot.runtime.alignment import AlignmentBudget, evaluate_alignment

        interlock = self._interlock()
        outcome = evaluate_alignment(
            aligned=False,
            action="correct",
            corrections=np.zeros(3),
            holding=True,
            confidence=0.7,
            evidence="off",
            geometry=self._geometry(0.02),
            interlock_evaluate=interlock.evaluate,
            budget=AlignmentBudget(),
            perceived_hold=True,
        )
        assert outcome.action == "correct"
        assert outcome.geometry_correction is True
        assert np.asarray(outcome.corrections)[0] == pytest.approx(0.02, abs=0.003)
        # Even when the model proposes a speculative visual delta in the
        # opposite direction, the measured geometry residual wins (the UI log
        # showed sign-flipping wrist "peek" nudges).
        overridden = evaluate_alignment(
            aligned=False,
            action="correct",
            corrections=np.array([0.0, -0.02, 0.0]),
            holding=True,
            confidence=0.7,
            evidence="peek says -y",
            geometry=self._geometry(0.02),
            interlock_evaluate=interlock.evaluate,
            budget=AlignmentBudget(),
            perceived_hold=True,
        )
        assert overridden.action == "correct"
        assert overridden.geometry_correction is True
        assert np.asarray(overridden.corrections)[0] == pytest.approx(0.02, abs=0.003)
        assert np.asarray(overridden.corrections)[1] == pytest.approx(0.0, abs=1e-6)

    def test_evaluate_alignment_rejects_oscillating_geometry(self) -> None:
        from llm_robot.runtime.alignment import AlignmentBudget, evaluate_alignment

        interlock = self._interlock()
        # geometry says +0.02 in x, but we just corrected -0.02 -> oscillating
        outcome = evaluate_alignment(
            aligned=False,
            action="correct",
            corrections=np.zeros(3),
            holding=True,
            confidence=0.7,
            evidence="off",
            geometry=self._geometry(0.02),
            interlock_evaluate=interlock.evaluate,
            budget=AlignmentBudget(),
            perceived_hold=True,
            last_correction=[-0.02, 0.0],
        )
        assert outcome.action == "abort"
        assert outcome.oscillation_rejected is True
        # A nonzero model correction must not bypass the oscillation breaker.
        chained = evaluate_alignment(
            aligned=False,
            action="correct",
            corrections=np.array([0.02, 0.0, 0.0]),
            holding=True,
            confidence=0.7,
            evidence="try again",
            geometry=self._geometry(0.02),
            interlock_evaluate=interlock.evaluate,
            budget=AlignmentBudget(),
            perceived_hold=True,
            last_correction=[-0.02, 0.0],
        )
        assert chained.action == "abort"
        assert chained.oscillation_rejected is True
        # A small reversed residual (10 mm) is an overshoot, not a dangerous
        # oscillation: allow it to converge instead of aborting the placement.
        small_overshoot = evaluate_alignment(
            aligned=False,
            action="correct",
            corrections=np.zeros(3),
            holding=True,
            confidence=0.7,
            evidence="slightly past centre",
            geometry=self._geometry(0.01),
            interlock_evaluate=interlock.evaluate,
            budget=AlignmentBudget(),
            perceived_hold=True,
            last_correction=[-0.02, 0.0],
        )
        assert small_overshoot.action == "correct"
        assert small_overshoot.oscillation_rejected is False
        assert np.asarray(small_overshoot.corrections)[0] == pytest.approx(0.01, abs=0.003)
        # A small reverse residual that does NOT improve is still a stall:
        # bypassing the old direction-only abort must not let 12mm→13mm→13mm
        # loops burn the whole correction budget.
        stalled = evaluate_alignment(
            aligned=False,
            action="correct",
            corrections=np.zeros(3),
            holding=True,
            confidence=0.7,
            evidence="no progress",
            geometry=self._geometry(0.01),
            interlock_evaluate=interlock.evaluate,
            budget=AlignmentBudget(),
            perceived_hold=True,
            last_correction=[-0.02, 0.0],
            last_xy_error_m=0.01,
        )
        assert stalled.action == "abort"
        assert "did not shrink" in stalled.abort_reason
        # Residual growth after a correction (21.6→29.4mm in the UI log) also
        # aborts immediately instead of chaining a third nudge.
        grew = evaluate_alignment(
            aligned=False,
            action="correct",
            corrections=np.zeros(3),
            holding=True,
            confidence=0.7,
            evidence="grew",
            geometry=self._geometry(0.025),
            interlock_evaluate=interlock.evaluate,
            budget=AlignmentBudget(),
            perceived_hold=True,
            last_correction=[0.02, 0.0],
            last_xy_error_m=0.02,
        )
        assert grew.action == "abort"
        assert "did not shrink" in grew.abort_reason

    def test_evaluate_alignment_budget_exhaustion(self) -> None:
        from llm_robot.runtime.alignment import AlignmentBudget, evaluate_alignment

        interlock = self._interlock()
        outcome = evaluate_alignment(
            aligned=False,
            action="correct",
            corrections=np.array([0.01, 0.0, 0.0]),
            holding=True,
            confidence=0.7,
            evidence="off",
            geometry=self._geometry(0.0),
            interlock_evaluate=interlock.evaluate,
            budget=AlignmentBudget(corrections_applied=4, max_corrections=4),
            perceived_hold=True,
        )
        assert outcome.action == "abort"
        assert outcome.budget_exhausted == "corrections"


# ---------------------------------------------------------------------------
# Orchestrator wiring: Watcher / Monitor / Scene Memory in the real loop
# ---------------------------------------------------------------------------


class _WiringObs:
    """Minimal robot observation (no simulator) for wiring tests."""

    def __init__(self, *, gripper: float = 0.9, held: tuple[float, float, float] = (0.5, 0.0, 0.2)):
        self.images = {"front": np.zeros((4, 4, 3), dtype=np.uint8)}
        self.depth_images = {"front": np.ones((4, 4), dtype=np.float32)}
        self.targets = {"goal": np.array([0.5, 0.0, 0.0])}
        self.tcp = np.array([0.5, 0.0, 0.1])
        self.gripper = gripper
        self.q = np.zeros(7)
        self.qd = np.zeros(7)
        self.time = 0.0
        self.state_dict = lambda: {"tcp": self.tcp.tolist(), "gripper": self.gripper}
        self._held = np.array(held)

    def tracked(self):
        return self._held


class _WiringStep:
    def __init__(self, kind: str, params: dict | None = None):
        self.type = kind
        self.params = params or {}


class _WiringSim:
    def __init__(self):
        self.held_xyz = np.array([0.5, 0.0, 0.2])

    def close(self):
        return None

    class capabilities:
        has_object_ground_truth = True
        has_depth = True

    def tracked_object_position(self):
        return self.held_xyz

    def held_object_offset(self):
        return np.array([0.0, 0.0, 0.1])


@pytest.mark.unit
class TestOrchestratorRuntimeWiring:
    def _controller(self):
        from llm_robot.agent.orchestrator import DemoController
        from llm_robot.core.robot_backend import DummyRealRobotBackend

        return DemoController(
            "reach",
            use_deepseek=False,
            llm_input_mode="oracle",
            backend=DummyRealRobotBackend(arm_dof=7),
            camera_size=32,
        )

    def test_watch_step_records_watcher_in_feedback_history(self) -> None:
        controller = self._controller()
        try:
            controller.sim = _WiringSim()  # type: ignore[assignment]
            obs = _WiringObs()
            report = controller._watch_step(
                _WiringStep("pick", {"label": "cube"}), obs, obs
            )
            assert report["skill"] == "pick"
            assert report["verdict"] in {"pass", "fail", "unknown"}
            assert any(
                isinstance(item, dict) and isinstance(item.get("watcher"), dict)
                for item in controller.feedback_history
            )
        finally:
            controller.close()

    def test_monitor_scene_emits_slip_event_and_sanitizes_labels(self) -> None:
        controller = self._controller()
        try:
            sim = _WiringSim()
            controller.sim = sim  # type: ignore[assignment]
            obs1 = _WiringObs(held=(0.5, 0.0, 0.2))
            obs2 = _WiringObs(held=(0.5, 0.0, 0.15))  # dropped 5 cm
            controller._monitor_scene(obs1, expected_holding=True)
            sim.held_xyz = np.array([0.5, 0.0, 0.15])
            events = controller._monitor_scene(obs2, expected_holding=True)
            assert events, "expected a slip/drop event after the held object fell"
            kinds = {e["kind"] for e in events}
            assert any(k in kinds for k in ("held_object_slipped", "object_moved"))
            # No ground-truth identifier leaks to the LLM-facing payload.
            assert all("__held_object__" not in str(e) for e in events)
        finally:
            controller.close()

    def test_remember_scene_increments_scene_memory_total(self) -> None:
        controller = self._controller()
        try:
            controller.runner.plan = type(
                "P",
                (),
                {
                    "steps": [
                        _WiringStep("pick", {"label": "cube", "camera": "wrist"}),
                        _WiringStep(
                            "place",
                            {"label": "goal", "camera": "wrist", "target_xyz": [0.5, 0.0, 0.0]},
                        ),
                    ]
                },
            )()
            controller._remember_scene({"outcome": "success", "lesson": "pixel good"}, verified=True)
            summary = controller.scene_memory_summary()
            assert summary["total"] >= 1
        finally:
            controller.close()


# ---------------------------------------------------------------------------
# RAP wiring: executor + orchestrator actually use Describe / Read / Write
# ---------------------------------------------------------------------------


@pytest.mark.unit
class TestRapWiring:
    def _controller(self):
        from llm_robot.agent.orchestrator import DemoController
        from llm_robot.core.robot_backend import DummyRealRobotBackend

        return DemoController(
            "reach",
            use_deepseek=False,
            llm_input_mode="oracle",
            backend=DummyRealRobotBackend(arm_dof=7),
            camera_size=32,
        )

    def test_executor_descriptor_drives_read_and_write(self) -> None:
        controller = self._controller()
        try:
            runner = controller.runner
            assert runner.descriptor.robot_id
            assert "arm.state" in runner.capability_names
            assert "arm.move_eef" in runner.capability_names
            assert runner.supports("arm.move_eef")
            # Read: state comes from the declared capability.
            assert runner.capability_read("arm.state").shape == (7,)
            assert float(runner.capability_read("hand.state")) == pytest.approx(0.0)
            # Write: eef IK goes through the declared capability.
            q = runner.capability_write(
                "arm.move_eef", {"target_xyz": [0.1, 0.2, 0.3]}
            )
            assert np.asarray(q).shape == (7,)
            # Undeclared capability is refused (no silent guessing).
            with pytest.raises(KeyError):
                runner.capability_read("arm.teleport")
        finally:
            controller.close()

    def test_orchestrator_capability_audit_reports_declared_tree(self) -> None:
        controller = self._controller()
        try:
            audit = controller.capability_audit()
            assert audit["declared_count"] >= 6
            assert audit["missing_required"] == {}
            assert "arm.move_eef" in audit["declared"]
            # describe_robot reflects the same descriptor as the runner.
            assert controller.describe_robot()["device_count"] == len(
                controller.describe_robot()["devices"]
            )
        finally:
            controller.close()

    def test_joint_command_outside_declared_limits_is_rejected_not_silent(self) -> None:
        controller = self._controller()
        try:
            runner = controller.runner
            low = np.asarray(runner.capability_read("arm.limits")["min"], dtype=float)
            high = np.asarray(runner.capability_read("arm.limits")["max"], dtype=float)
            bad = high + 10.0
            checked = runner._check_joint_command(bad)
            assert np.all(checked <= high + 1e-6)
            # Unknown-size command is an error, not a blind clip.
            with pytest.raises(ValueError):
                runner._check_joint_command(np.zeros(len(low) + 1))
        finally:
            controller.close()
