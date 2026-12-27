"""Deterministic safety layer + structured skill memory (System 0 / Skill Memory).

Covers:
- ``ReleaseInterlock``: a vetoed release (no hold / low confidence / bad
  geometry / exhausted budget) never opens the gripper;
- ``check_geometry_alignment``: XY error comparison, fail-closed when missing;
- ``skill_memory``: failure classification + sample construction;
- executor wiring: ``holding=false`` aborts, and the alignment loop is bounded.
"""

from __future__ import annotations

import numpy as np
import pytest

from llm_robot.agent.skill_memory import (
    FAILURE_ALIGNMENT_NOT_CONVERGED,
    FAILURE_GRASP_LOST,
    FAILURE_OBJECT_SLIPPED,
    FAILURE_TARGET_OCCLUDED,
    build_failure_sample,
    classify_failure,
    summarize_failure_samples,
)
from llm_robot.safety.release_interlock import (
    GeometryAlignmentCheck,
    ReleaseInterlock,
    ReleaseInterlockConfig,
    check_geometry_alignment,
)


@pytest.mark.unit
class TestGeometryAlignment:
    def test_aligned_and_misaligned(self) -> None:
        ok = check_geometry_alignment(
            target_xy=np.array([0.5, 0.0]), object_xy=np.array([0.503, 0.002])
        )
        assert ok.computed is True and ok.allows_release is True
        assert ok.xy_error_m == pytest.approx(0.003606, abs=1e-5)

        bad = check_geometry_alignment(
            target_xy=np.array([0.504, 0.006]), object_xy=np.array([0.583, 0.016])
        )
        # The real-world failure case: 7.9 cm off is never "aligned".
        assert bad.computed is True and bad.allows_release is False
        assert bad.xy_error_m == pytest.approx(0.0793, abs=1e-3)

    def test_missing_geometry_fails_closed(self) -> None:
        result = check_geometry_alignment(target_xy=None, object_xy=np.zeros(2))
        assert result.computed is False
        assert result.allows_release is False

        nan = check_geometry_alignment(
            target_xy=np.array([np.nan, 0.0]), object_xy=np.zeros(2)
        )
        assert nan.computed is False and nan.allows_release is False


@pytest.mark.unit
class TestReleaseInterlock:
    def _good_geometry(self) -> GeometryAlignmentCheck:
        return GeometryAlignmentCheck(
            computed=True, allows_release=True, xy_error_m=0.004, reason="ok"
        )

    def test_permitted_when_all_checks_pass(self) -> None:
        arb = ReleaseInterlock().evaluate(
            action="release",
            holding=True,
            confidence=0.9,
            geometry=self._good_geometry(),
            evidence="held cube centred over the blue cube",
        )
        assert arb.allow is True and arb.vetoes == ()

    def test_non_release_actions_are_never_gated(self) -> None:
        for action in ("correct", "raise", "abort"):
            arb = ReleaseInterlock().evaluate(
                action=action, holding=False, confidence=0.0, geometry=None
            )
            assert arb.allow is True
            assert arb.checks["gated"] is False

    def test_holding_false_blocks_release(self) -> None:
        arb = ReleaseInterlock().evaluate(
            action="release",
            holding=False,
            confidence=0.95,
            geometry=self._good_geometry(),
            evidence="gripper empty",
        )
        assert arb.allow is False
        assert any("not held" in v for v in arb.vetoes)

    def test_geometry_failure_blocks_release(self) -> None:
        bad = GeometryAlignmentCheck(
            computed=True, allows_release=False, xy_error_m=0.079, reason="too far"
        )
        arb = ReleaseInterlock().evaluate(
            action="release",
            holding=True,
            confidence=0.95,
            geometry=bad,
            evidence="looks close",
        )
        assert arb.allow is False
        assert any("geometry check failed" in v for v in arb.vetoes)

    def test_unverifiable_geometry_requires_confident_evidence(self) -> None:
        interlock = ReleaseInterlock()
        no_evidence = interlock.evaluate(
            action="release",
            holding=True,
            confidence=0.95,
            geometry=GeometryAlignmentCheck(computed=False, reason="no geometry"),
            evidence="",
        )
        assert no_evidence.allow is False
        assert any("no visual evidence" in v for v in no_evidence.vetoes)

        low_conf = interlock.evaluate(
            action="release",
            holding=True,
            confidence=0.2,
            geometry=GeometryAlignmentCheck(computed=False, reason="no geometry"),
            evidence="edges roughly match",
        )
        assert low_conf.allow is False
        assert any("unconfirmed" in v for v in low_conf.vetoes)

        confident = interlock.evaluate(
            action="release",
            holding=True,
            confidence=0.9,
            geometry=GeometryAlignmentCheck(computed=False, reason="no geometry"),
            evidence="wrist view shows matching centres",
        )
        assert confident.allow is True

    def test_budgets_bound_an_endless_alignment_loop(self) -> None:
        config = ReleaseInterlockConfig(
            max_corrections=2,
            max_raises=1,
            max_correction_travel_m=0.05,
            max_align_seconds=10.0,
        )
        interlock = ReleaseInterlock(config)
        arb = interlock.evaluate(
            action="release",
            holding=True,
            confidence=0.95,
            geometry=self._good_geometry(),
            corrections_applied=5,
            raises_applied=0,
            correction_travel_m=0.01,
            elapsed_s=1.0,
        )
        assert arb.allow is False and any("correction budget" in v for v in arb.vetoes)

        travel = interlock.evaluate(
            action="release",
            holding=True,
            confidence=0.95,
            geometry=self._good_geometry(),
            corrections_applied=1,
            correction_travel_m=0.5,
        )
        assert travel.allow is False and any("travel" in v for v in travel.vetoes)

        slow = interlock.evaluate(
            action="release",
            holding=True,
            confidence=0.95,
            geometry=self._good_geometry(),
            elapsed_s=30.0,
        )
        assert slow.allow is False and any("time" in v for v in slow.vetoes)

    def test_from_env_reads_budget_overrides(self, monkeypatch) -> None:
        monkeypatch.setenv("LLM_ROBOT_MAX_ALIGN_CORRECTIONS", "7")
        monkeypatch.setenv("LLM_ROBOT_RELEASE_MAX_XY_ERROR_M", "0.02")
        interlock = ReleaseInterlock.from_env()
        assert interlock.config.max_corrections == 7
        assert interlock.config.max_xy_error_m == pytest.approx(0.02)


@pytest.mark.unit
class TestSkillMemory:
    def test_failure_classification(self) -> None:
        assert classify_failure(skill="place", reason="object slipped") == FAILURE_OBJECT_SLIPPED
        assert classify_failure(skill="place", reason="target occluded by arm") == FAILURE_TARGET_OCCLUDED
        assert classify_failure(skill="place", holding=False) == FAILURE_GRASP_LOST
        assert (
            classify_failure(skill="place", reason="alignment correction budget exhausted")
            == FAILURE_ALIGNMENT_NOT_CONVERGED
        )

    def test_sample_carries_the_recovery_policy(self) -> None:
        sample = build_failure_sample(
            skill="place",
            reason="budget exhausted",
            target_camera="front",
            target_pixel=[120.5, 80.25],
            target_pixel_width=10.0,
            target_pose_uncertainty=0.04,
            holding=True,
            physical_result="released_beside_target",
        )
        assert sample["failure_type"] == FAILURE_ALIGNMENT_NOT_CONVERGED
        assert sample["target_camera"] == "front"
        assert sample["target_pixel"] == [120.5, 80.25]
        assert sample["target_pixel_width"] == pytest.approx(10.0)
        assert sample["target_pose_uncertainty"] == pytest.approx(0.04)
        assert sample["recovery"]["action"] == "replan"
        assert sample["holding"] is True

    def test_summary_counts_per_skill(self) -> None:
        samples = [
            build_failure_sample(skill="place", reason="object slipped"),
            build_failure_sample(skill="place", reason="object slipped"),
            build_failure_sample(skill="pick", holding=False),
        ]
        summary = summarize_failure_samples(samples)
        assert summary["total"] == 3
        assert summary["by_skill"]["place"][FAILURE_OBJECT_SLIPPED] == 2
        assert summary["by_skill"]["pick"][FAILURE_GRASP_LOST] == 1


class _FakeAlignObs:
    """Minimal observation the alignment gate reads (no simulator)."""

    def __init__(self, tcp, gripper=0.6, t=0.0):
        self.tcp = np.asarray(tcp, dtype=float)
        self.gripper = float(gripper)
        self.time = float(t)
        self.q = np.zeros(7)
        self.qd = np.zeros(7)
        self.targets = {}
        self.target_colors = {}
        self.target_graspable = {}


class _FakeAlignSim:
    """Hardware-shaped backend: no ground truth, calibrated placeholder."""

    env_name = "fake"
    workspace_min = np.array([-1.0, -1.0, 0.0])
    workspace_max = np.array([1.0, 1.0, 1.0])
    control_dt = 0.02
    joint_low = np.full(7, -3.0)
    joint_high = np.full(7, 3.0)

    def __init__(self):
        self.userdata = {}
        # A single calibrated camera looking along +z from the origin, so a
        # pixel maps to a deterministic tabletop point (used by the geometry
        # check in the alignment gate).
        from llm_robot.core.real_robot import CameraCalibration

        k = np.array([[200.0, 0.0, 120.0], [0.0, 200.0, 120.0], [0.0, 0.0, 1.0]])
        # Camera up at z=1 looking down (-z): R = diag(1,-1,-1), t = (0,0,1).
        E = np.eye(4)
        E[:3, :3] = np.diag([1.0, -1.0, -1.0])
        E[:3, 3] = [0.0, 0.0, 1.0]

        def _look_at(eye, target, up=(0.0, 0.0, 1.0)):
            f = np.asarray(target, float) - np.asarray(eye, float)
            f /= np.linalg.norm(f)
            r = np.cross(f, np.asarray(up, float))
            r /= np.linalg.norm(r)
            u = np.cross(r, f)
            rot = np.vstack([r, -u, f])
            out = np.eye(4)
            out[:3, :3] = rot
            out[:3, 3] = -rot @ np.asarray(eye, float)
            return out

        front = _look_at([0.5, -0.6, 0.4], [0.48, 0.0, 0.05])
        self._calibrations = {
            "wrist": CameraCalibration("wrist", 240, 240, k, E),
            "front": CameraCalibration("front", 240, 240, k, front),
        }

    def camera_calibrations(self):
        return self._calibrations

    def reset(self):
        self.userdata.clear()

    def observe(self, capture_images: bool = False):
        return _FakeAlignObs([0.5, 0.0, 0.1])

    def qpos(self):
        return np.zeros(7)

    def gripper_value(self):
        return 0.6

    def action_for(self, q, gripper):
        return np.concatenate([np.asarray(q, dtype=float), [float(gripper)]])

    def step(self, action):
        return self.observe(), {}

    def solve_ik(self, target, q_init=None, orientation="hold"):
        return np.zeros(7)


@pytest.mark.unit
class TestAlignmentGateBehavior:
    """Executor-level: the LLM proposes, the interlock disposes."""

    def _runner(self, *, align_check, **kwargs):
        from llm_robot.agent.executor import ActionChunkRunner
        from llm_robot.agent.schemas import DemoPlan

        sim = _FakeAlignSim()
        runner = ActionChunkRunner(
            sim,
            None,
            None,
            on_align_check=align_check,
            slow_place=True,
            **kwargs,
        )
        runner.plan = DemoPlan(text="place", steps=[])
        runner._place_target_pos = np.array([0.5, 0.0, 0.05])
        runner._current_step = _FakeStep()
        runner._step_index = 0
        return sim, runner

    def test_holding_false_aborts_even_if_model_says_release(self) -> None:
        calls = {"n": 0}

        def align_check(step, obs, attempt):
            calls["n"] += 1
            return {
                "aligned": True,
                "action": "release",
                "holding": False,
                "confidence": 0.95,
                "evidence": "gripper empty",
            }

        _, runner = self._runner(align_check=align_check)
        obs = _FakeAlignObs([0.5, 0.0, 0.08])
        assert runner._run_alignment_gate(obs) is False
        assert calls["n"] == 1
        record = runner.alignment_history[-1]
        assert record["action"] == "abort"
        assert record["proposed_action"] == "release"
        assert record["holding"] is False
        # Place step was aborted without opening the gripper.
        assert runner.step_outcomes[-1].success is False
        assert "alignment not confirmed" in runner.step_outcomes[-1].reason

    def test_prompt_only_executes_llm_release_without_interlock(self) -> None:
        """LLM_ROBOT_PROMPT_ONLY=1: no holding/confidence/geometry veto."""

        def align_check(step, obs, attempt):
            return {
                "aligned": True,
                "action": "release",
                "holding": False,
                "confidence": 0.1,
                "evidence": "LLM says release",
            }

        _, runner = self._runner(align_check=align_check, prompt_only=True)
        assert runner._run_alignment_gate(_FakeAlignObs([0.5, 0.0, 0.08])) is True
        record = runner.alignment_history[-1]
        assert record["action"] == "release"
        assert record["interlock"] is None
        assert record["geometry"]["computed"] is False
        assert record["holding"] is False

    def test_prompt_only_applies_unclamped_correction_without_budget(self) -> None:
        """No ±0.05 m / dz=0 / correction-budget hard rules in prompt-only mode."""

        def align_check(step, obs, attempt):
            return {
                "aligned": False,
                "action": "correct",
                "holding": True,
                "corrections": {"dx": 0.12, "dy": -0.08, "dz": 0.01},
                "confidence": 0.4,
                "evidence": "LLM asks for large + slight vertical correction",
                "object_pixel": [221.05, 120.0],
                "object_camera": "wrist",
            }

        _, runner = self._runner(
            align_check=align_check,
            prompt_only=True,
            max_align_corrections=0,
            max_align_travel_m=0.01,
        )
        obs = _FakeAlignObs([0.5, 0.0, 0.08])
        assert runner._run_alignment_gate(obs) is True
        record = runner.alignment_history[-1]
        assert record["action"] == "correct"
        assert record["interlock"] is None
        # Geometry is measured as prompt information only; it does not veto or
        # replace the LLM's (unclamped) correction.
        assert record["geometry"]["computed"] is True
        assert record["geometry"]["correction_xy"] is not None
        assert record["corrections"] == pytest.approx([0.12, -0.08, 0.01])
        assert runner._align_corrections == 1
        assert runner.step_outcomes == []

    def test_align_previous_attempts_are_scoped_to_current_place_step(self) -> None:
        """A fresh place must not see the previous place's 'budget spent' history."""
        from types import SimpleNamespace

        from llm_robot.agent.orchestrator import DemoController

        history = [
            {"step_index": 3, "action": "abort", "reason": "old place budget spent"},
            {"step_index": 7, "action": "correct", "reason": "fresh place #1"},
            {"step_index": 7, "action": "correct", "reason": "fresh place #2"},
        ]
        fake = SimpleNamespace(
            runner=SimpleNamespace(_step_index=7, alignment_history=history)
        )
        attempts = DemoController._align_previous_attempts(fake)
        assert [item["step_index"] for item in attempts] == [7, 7]
        assert all("old place" not in item["reason"] for item in attempts)

    def test_low_confidence_release_is_vetoed(self) -> None:
        def align_check(step, obs, attempt):
            return {
                "aligned": True,
                "action": "release",
                "holding": True,
                "confidence": 0.2,
                "evidence": "edges maybe match",
            }

        _, runner = self._runner(align_check=align_check)
        assert runner._run_alignment_gate(_FakeAlignObs([0.5, 0.0, 0.08])) is False
        record = runner.alignment_history[-1]
        assert record["interlock"]["allow"] is False
        assert any("unconfirmed" in v or "no visual evidence" in v
                   for v in record["interlock"]["vetoes"])

    def test_release_allowed_when_geometry_and_evidence_support_it(self) -> None:
        def align_check(step, obs, attempt):
            return {
                "aligned": True,
                "action": "release",
                "holding": True,
                "confidence": 0.92,
                "evidence": "wrist view shows the held cube centred over the target",
            }

        _, runner = self._runner(align_check=align_check)
        assert runner._run_alignment_gate(_FakeAlignObs([0.5, 0.0, 0.08])) is True
        record = runner.alignment_history[-1]
        assert record["action"] == "release"
        assert record["interlock"]["allow"] is True

    def test_correction_loop_is_bounded(self) -> None:
        def align_check(step, obs, attempt):
            return {
                "aligned": False,
                "action": "correct",
                "holding": True,
                "corrections": {"dx": 0.004, "dy": 0.0, "dz": 0.0},
                "confidence": 0.4,
                "evidence": "still short",
            }

        _, runner = self._runner(align_check=align_check, max_align_corrections=2)
        obs = _FakeAlignObs([0.5, 0.0, 0.08])
        for index in range(3):
            obs.time = float(index * 0.5)
            if not runner._run_alignment_gate(obs):
                break
        corrections = [r for r in runner.alignment_history if r.get("applied")]
        assert len(corrections) == 2
        assert runner.step_outcomes[-1].success is False
        assert "budget" in runner.step_outcomes[-1].reason

    def test_geometry_correction_when_llm_gives_no_metric_delta(self) -> None:
        """LLM says 'not aligned' but no dx/dy -> use the geometry difference.

        The repeating symptom: the model rejects the drop, reports the held
        object's pixel, but does not invent a metric correction; the gate then
        aborted into an identical replan.  The deterministic layer now turns
        the object pixel into a bounded horizontal correction.
        """
        # Object pixel [221.05, 120] -> XY [0.48, 0.0]; target is [0.5, 0.0].
        def align_check(step, obs, attempt):
            return {
                "aligned": False,
                "action": "correct",
                "holding": True,
                "corrections": {"dx": 0.0, "dy": 0.0, "dz": 0.0},
                "confidence": 0.7,
                "evidence": "wrist view: the held cube is left of the blue cube",
                "object_pixel": [221.05, 120.0],
                "object_camera": "wrist",
            }

        _, runner = self._runner(align_check=align_check)
        obs = _FakeAlignObs([0.5, 0.0, 0.08])
        assert runner._run_alignment_gate(obs) is True
        record = runner.alignment_history[-1]
        assert record.get("geometry_correction") is True
        correction = np.asarray(record["corrections"], dtype=float)
        # The geometry difference is target_x - object_x = +0.02 m in x.
        assert correction[0] == pytest.approx(0.02, abs=0.002)
        assert abs(correction[1]) < 1e-6
        assert correction[2] == 0.0
        assert runner._align_corrections == 1

    def test_correction_moves_the_arm_not_the_goal(self) -> None:
        """A correction must close the gap against a FIXED drop point.

        The old behaviour shifted `_place_target_pos` (and the descent phases)
        by the same delta as the arm, so the relative misalignment never
        changed: the gate kept rejecting the same overhang and every "+2 cm"
        overshot.  Now the goal stays put and only the arm moves.
        """
        # Object pixel -> XY [0.48, 0.0]; target [0.5, 0.0].
        def align_check(step, obs, attempt):
            return {
                "aligned": False,
                "action": "correct",
                "holding": True,
                "corrections": {"dx": 0.0, "dy": 0.0, "dz": 0.0},
                "confidence": 0.7,
                "evidence": "held cube left of target",
                "object_pixel": [221.05, 120.0],
                "object_camera": "wrist",
            }

        from llm_robot.agent.executor import _Phase

        _, runner = self._runner(align_check=align_check)
        runner._phases = [
            _Phase("pre_descend", "move", target_xyz=np.array([0.5, 0.0, 0.08])),
            _Phase("descend", "move", target_xyz=np.array([0.5, 0.0, 0.05])),
        ]
        runner._phase_index = 0
        before = runner._place_target_pos.copy()
        assert runner._run_alignment_gate(_FakeAlignObs([0.5, 0.0, 0.08])) is True
        # Goal unchanged; the arm is moved by the geometry difference instead.
        assert np.allclose(runner._place_target_pos, before)
        record = runner.alignment_history[-1]
        assert np.asarray(record["corrections"])[0] == pytest.approx(0.02, abs=0.002)
        # The descent phases keep their absolute (goal-derived) targets
        # (the inserted align_correct shifts the indexes by one).
        descend = next(p for p in runner._phases if p.name == "descend")
        assert np.allclose(descend.target_xyz, [0.5, 0.0, 0.05])

    def test_geometry_overrides_llm_guessed_metric_correction(self) -> None:
        """The measured geometry residual overrides the LLM's visual guess.

        UI logs (2026-12-26) showed repeated ±y end-effector nudges because the
        wrist "peek direction" flipped sign between attempts.  Geometry is
        derived from the same scene/support check used by the release
        interlock, so when the model asks to correct and a non-oscillating
        geometry residual exists, the controller applies that measured delta
        (bounded) instead of the speculative visual guess.  The LLM still owns
        the release/correct/raise/abort decision.
        """
        # Object at pixel [221.05, 120] -> XY [0.48, 0.0]; target [0.5, 0.0].
        def align_check(step, obs, attempt):
            return {
                "aligned": False,
                "action": "correct",
                "holding": True,
                "corrections": {"dx": 0.05, "dy": 0.0, "dz": 0.0},
                "confidence": 0.7,
                "evidence": "held cube left of target",
                "object_pixel": [221.05, 120.0],
                "object_camera": "wrist",
            }

        _, runner = self._runner(align_check=align_check)
        assert runner._run_alignment_gate(_FakeAlignObs([0.5, 0.0, 0.08])) is True
        record = runner.alignment_history[-1]
        # The measured geometry residual (+0.02 m) overrides the LLM's +0.05 m
        # visual guess; the decision (action=correct) is still the LLM's.
        assert record.get("geometry_correction") is True
        correction = np.asarray(record["corrections"], dtype=float)
        assert correction[0] == pytest.approx(0.02, abs=3e-3)

    def test_oscillating_geometry_delta_is_rejected(self) -> None:
        """A geometry delta that reverses the last correction is not applied.

        The geometry comes from the model's object_pixel, which jitters; in
        the stacking log its sign flipped between attempts.  When geometry is
        the fallback (LLM gave no metric delta), a candidate pointing back the
        way we just came from must be dropped rather than ping-ponged.
        """
        def align_check(step, obs, attempt):
            return {
                "aligned": False,
                "action": "correct",
                "holding": True,
                "corrections": {"dx": 0.0, "dy": 0.0, "dz": 0.0},
                "confidence": 0.7,
                "evidence": "still offset",
                # pixel -> XY 0.48 (left of target 0.5) => delta +0.02 in x
                "object_pixel": [221.05, 120.0],
                "object_camera": "wrist",
            }

        _, runner = self._runner(align_check=align_check)
        obs = _FakeAlignObs([0.5, 0.0, 0.08])
        # First call: geometry fallback applies +0.02 in x.
        assert runner._run_alignment_gate(obs) is True
        first = runner.alignment_history[-1]
        assert first.get("geometry_correction") is True
        assert float(first["corrections"][0]) == pytest.approx(0.02, abs=0.002)
        # Pretend the next geometry delta is the reverse (x = -0.02): a pixel
        # on the *right* of the target now.
        def flipped_align_check(step, obs, attempt):
            # pixel [226.9, 120] -> XY ~0.52 > target
            return {
                "aligned": False,
                "action": "correct",
                "holding": True,
                "corrections": {"dx": 0.0, "dy": 0.0, "dz": 0.0},
                "confidence": 0.7,
                "evidence": "still offset",
                "object_pixel": [226.9, 120.0],
                "object_camera": "wrist",
            }

        runner.on_align_check = flipped_align_check
        assert runner._run_alignment_gate(obs) is False
        assert runner.step_outcomes[-1].success is False

    def test_two_view_object_pixels_triangulate_the_held_object(self) -> None:
        """With a second view the geometry check triangulates (not one plane).

        The held object is at XY [0.48, 0].  A wrist pixel with an 8 px error
        makes the single-view plane projection land at XY 0.518 (a large,
        wrong-side error); adding the front-view pixel lets the controller
        triangulate to XY ~0.494, much closer to truth.
        """
        from llm_robot.agent.schemas import DemoPlanStep

        _, runner = self._runner(align_check=lambda *a: None)
        # Build the pixel pair from the fake sim's calibrations.
        target_true = np.array([0.48, 0.0, 0.05])
        wrist = runner.sim._calibrations["wrist"]
        front = runner.sim._calibrations["front"]
        p1 = wrist.project(target_true)
        p2 = front.project(target_true)
        pixel1 = [p1[0] + 8.0, p1[1]]  # 8 px click error in the wrist view
        step = DemoPlanStep(
            type="place", params={"target": "blue cube", "target_xyz": [0.5, 0.0, 0.05]}
        )
        # Single view only.
        single = runner._alignment_geometry(
            step,
            _FakeAlignObs([0.5, 0.0, 0.08]),
            None,
            lambda key, default=None: {
                "object_pixel": pixel1,
                "object_camera": "wrist",
            }.get(key, default),
        )
        # Both views.
        both = runner._alignment_geometry(
            step,
            _FakeAlignObs([0.5, 0.0, 0.08]),
            None,
            lambda key, default=None: {
                "object_pixel": pixel1,
                "object_camera": "wrist",
                "object_pixel2": list(p2),
                "object_camera2": "front",
            }.get(key, default),
        )
        assert single.computed and both.computed
        assert both.correction_xy is not None and single.correction_xy is not None
        # Triangulated correction is on the correct side and much smaller.
        assert both.correction_xy[0] > 0.0
        assert abs(both.correction_xy[0]) < abs(single.correction_xy[0])

    def test_object_pixel_is_parsed_into_the_alignment_decision(self) -> None:
        from llm_robot.agent.real_parser import parse_real_align_response

        raw = (
            '{"aligned": false, "action": "correct", "holding": true, '
            '"corrections": {"dx": 0.0, "dy": 0.0, "dz": 0.0}, '
            '"confidence": 0.6, "evidence": "offset", '
            '"object_pixel": [221.0, 120.0], "object_camera": "wrist"}'
        )
        decision = parse_real_align_response(raw)
        assert decision.object_pixel == pytest.approx([221.0, 120.0])
        assert decision.object_camera == "wrist"
        # A malformed pixel pair is dropped, not fatal.
        bad = parse_real_align_response(
            '{"aligned": false, "action": "abort", "object_pixel": "nope", '
            '"object_camera": "wrist"}'
        )
        assert bad.object_pixel is None
        assert bad.object_camera == ""

    def test_gate_unavailable_is_marked_and_aborts_without_release(self) -> None:
        """A DeepSeek timeout in the alignment gate is NOT a model verdict.

        The gripper must stay closed (no release) and the record must be
        marked `gate_unavailable` so the feedback loop stops re-issuing an
        identical place instead of looping on the same outage.
        """

        def align_check(step, obs, attempt):
            return {
                "aligned": False,
                "action": "",
                "corrections": [0.0, 0.0, 0.0],
                "confidence": 0.0,
                "reason": "alignment gate unavailable: DeepSeekAPIError: timeout",
                "source": "rules(fallback)",
            }

        _, runner = self._runner(align_check=align_check)
        assert runner._run_alignment_gate(_FakeAlignObs([0.5, 0.0, 0.08])) is False
        record = runner.alignment_history[-1]
        assert record.get("gate_unavailable") is True
        assert record["action"] == "abort"
        outcome = runner.step_outcomes[-1]
        assert outcome.success is False
        assert "alignment gate unavailable" in outcome.reason


class _FakeStep:
    type = "place"
    params = {"target": "goal", "target_xyz": [0.5, 0.0, 0.05]}
