"""Real-robot-aligned multimodal LLM input: images + proprioception, no oracle.

Covers:
- camera projection/unprojection and calibrated tabletop geometry;
- RobotObservation containing only real-robot-observable state;
- multimodal prompt content (images, q/qd/gripper/TCP, no target/object/task flags);
- deterministic pixel -> robot-frame grounding and validation;
- planner/supervisor methods with a scripted multimodal client;
- DexSuite calibration extraction and a scripted end-to-end real-mode controller.
"""

from __future__ import annotations

import base64
import json
from dataclasses import replace

import numpy as np
import pytest

from llm_robot.agent.deepseek_planner import DexSuitePlanner
from llm_robot.agent.real_parser import (
    parse_real_align_response,
    parse_real_feedback_response,
    parse_real_plan_response,
    parse_real_reflection_response,
    parse_real_verify_response,
    validate_real_steps,
)
from llm_robot.agent.real_prompts import (
    build_real_align_messages,
    build_real_feedback_messages,
    build_real_plan_messages,
    build_real_reflect_messages,
    build_real_verify_messages,
    format_failure_process,
    format_skill_refinements,
)
from llm_robot.config import LLMSettings
from llm_robot.core.real_robot import (
    CameraCalibration,
    RealRobotObservationError,
    RobotGeometry,
    RobotObservation,
)

def _K() -> np.ndarray:
    return np.array([[100.0, 0.0, 120.0], [0.0, 100.0, 120.0], [0.0, 0.0, 1.0]])


def _calibrations() -> dict[str, CameraCalibration]:
    """Two synthetic cameras: both at the origin looking +z, same pinhole K."""
    return {
        "front": CameraCalibration("front", 240, 240, _K(), np.eye(4)),
        "wrist": CameraCalibration("wrist", 240, 240, _K(), np.eye(4)),
        "overhead": CameraCalibration("overhead", 240, 240, _K(), np.eye(4)),
    }


def _geometry() -> RobotGeometry:
    # synthetic table plane z=0.5 m; pick centre 2.5 cm above it.
    return RobotGeometry(table_z=0.5, pick_center_height=0.025, place_height=0.0)


def _stereo_calibrations() -> dict[str, CameraCalibration]:
    """Front at origin and wrist translated +0.5 m in y; both look along +z."""
    second = np.eye(4)
    second[:3, 3] = [0.0, -0.5, 0.0]
    return {
        "front": CameraCalibration("front", 240, 240, _K(), np.eye(4)),
        "wrist": CameraCalibration("wrist", 240, 240, _K(), second),
    }


def _observation() -> RobotObservation:
    return RobotObservation(
        images={
            "front": np.full((240, 240, 3), (20, 40, 60), dtype=np.uint8),
            "overhead": np.full((240, 240, 3), (70, 80, 90), dtype=np.uint8),
            "wrist": np.full((240, 240, 3), (120, 130, 140), dtype=np.uint8),
        },
        q=np.array([0.0, 0.1, -0.2, 0.3, 0.4, -0.5, 0.6]),
        qd=np.array([0.01, 0.02, -0.01, 0.0, 0.03, -0.02, 0.0]),
        gripper=0.0,
        tcp=np.array([0.30, 0.02, 0.40]),
        tcp_quat=np.array([0.0, 0.0, 0.0, 1.0]),
        time=1.5,
        workspace_min=np.array([-1.0, -1.0, 0.0]),
        workspace_max=np.array([1.0, 1.0, 2.0]),
    )


def _settings(**overrides) -> LLMSettings:
    base = LLMSettings(
        api_key="test-key-not-real",
        base_url="http://127.0.0.1:9",
        model="fake-vl",
        thinking=False,
        supervisor_thinking=False,
        max_tokens=512,
        max_retries=0,
        timeout_s=2.0,
        offline=False,
    )
    return replace(base, **overrides)


class ScriptedClient:
    """Multimodal fake used to exercise the real-robot planner/controller paths."""

    def __init__(
        self,
        plan: dict | None = None,
        feedback: dict | None = None,
        verify: dict | None = None,
        alignment: dict | list[dict] | None = None,
        reflection: dict | None = None,
    ):
        self.plan = plan or {
            "text": "Pick the cube and place it at the goal.",
            "steps": [
                {"type": "pick", "params": {"label": "cube", "camera": "wrist", "pixel": [120, 207]}},
                {"type": "place", "params": {"label": "goal", "camera": "wrist", "pixel": [39, 149]}},
            ],
        }
        self.feedback = feedback or {"success": True, "reason": "skill succeeded in images", "steps": []}
        self.verify = verify or {"aligned": True, "reason": "goal visible in images", "steps": []}
        self.alignment = alignment or {
            "aligned": True,
            "corrections": {"dx": 0.0, "dy": 0.0, "dz": 0.0},
            "reason": "held object is centred over the target",
            "confidence": 0.95,
            "evidence": "wrist view shows matching edges",
        }
        self.reflection = reflection or {
            "outcome": "success",
            "lesson": "front view located the cube well; keep the offset near one cube width.",
            "next_time": "confirm edges at hover before releasing",
            "skill_tips": {"place": "use ~0.05 m offset for touching cube edges"},
        }
        self.calls: list[list[dict]] = []
        self.closed = 0
        self.alignment_calls = 0

    @staticmethod
    def _system(messages: list[dict]) -> str:
        first = messages[0].get("content") if messages else ""
        return str(first)

    def complete(self, messages: list[dict], json_mode: bool = False, **kwargs) -> str:
        self.calls.append(messages)
        system = self._system(messages)
        if "ALIGNMENT GATE" in system:
            index = min(self.alignment_calls, len(self.alignment) - 1) if isinstance(self.alignment, list) else 0
            self.alignment_calls += 1
            return json.dumps(self.alignment[index] if isinstance(self.alignment, list) else self.alignment)
        if "ROUND REFLECTION" in system:
            return json.dumps(self.reflection)
        if "FINAL verification" in system:
            return json.dumps(self.verify)
        if "MOST RECENT SKILL" in system:
            return json.dumps(self.feedback)
        return json.dumps(self.plan)

    def close(self) -> None:
        self.closed += 1


def _user_parts(messages: list[dict]) -> list[dict]:
    return messages[-1]["content"]  # type: ignore[return-value]


def _joined_text(messages: list[dict]) -> str:
    texts: list[str] = []
    for message in messages:
        content = message.get("content")
        if isinstance(content, str):
            texts.append(content)
        elif isinstance(content, list):
            texts.extend(str(part.get("text", "")) for part in content if part.get("type") == "text")
    return "\n".join(texts)


@pytest.mark.unit
class TestCameraGeometry:
    def test_project_unproject_roundtrip(self) -> None:
        calib = _calibrations()["wrist"]
        point = np.array([0.1, 0.2, 0.5])
        u, v = calib.project(point)
        assert (u, v) == pytest.approx((140.0, 160.0))
        back = calib.unproject_to_plane([u, v], 0.5)
        assert back == pytest.approx(point)
        # A pixel ray intersects the pick plane (0.525) at the expected point.
        pick_point = np.array([0.1, 0.2, 0.525])
        u2, v2 = calib.project(pick_point)
        assert calib.unproject_to_plane([u2, v2], 0.525) == pytest.approx(pick_point)
        assert calib.camera_center == pytest.approx([0.0, 0.0, 0.0])

    def test_invalid_pixels_and_points_rejected(self) -> None:
        calib = _calibrations()["wrist"]
        for bad in ([-1, 10], [240, 10], [10, 240], [float("nan"), 10]):
            with pytest.raises(RealRobotObservationError):
                calib.unproject_to_plane(bad, 0.5)
        with pytest.raises(RealRobotObservationError):
            calib.unproject_to_plane([120, 120], float("nan"))
        # Camera at origin looking +z: z<0 is behind the camera.
        with pytest.raises(RealRobotObservationError):
            calib.project([0.0, 0.0, -1.0])
        with pytest.raises(RealRobotObservationError):
            CameraCalibration("x", 10, 10, _K(), np.zeros((4, 4)))

    def test_robot_geometry_env_override(self, monkeypatch) -> None:
        for key in ("LLM_ROBOT_TABLE_Z_M", "LLM_ROBOT_PICK_CENTER_Z_M", "LLM_ROBOT_PLACE_HEIGHT_M"):
            monkeypatch.delenv(key, raising=False)
        default = RobotGeometry.from_env()
        assert default.pick_plane_z == pytest.approx(0.025)
        assert default.place_plane_z == pytest.approx(0.0)
        monkeypatch.setenv("LLM_ROBOT_TABLE_Z_M", "0.75")
        monkeypatch.setenv("LLM_ROBOT_PICK_CENTER_Z_M", "0.03")
        monkeypatch.setenv("LLM_ROBOT_PLACE_HEIGHT_M", "0.01")
        custom = RobotGeometry.from_env()
        assert custom.pick_plane_z == pytest.approx(0.78)
        assert custom.place_plane_z == pytest.approx(0.76)
        monkeypatch.setenv("LLM_ROBOT_TABLE_Z_M", "not-a-number")
        with pytest.raises(RealRobotObservationError):
            RobotGeometry.from_env()

    def test_two_view_triangulation_and_bad_correspondence(self) -> None:
        cals = _stereo_calibrations()
        point = np.array([0.10, 0.20, 0.75])
        front_px = cals["front"].project(point)
        wrist_px = cals["wrist"].project(point)
        assert cals["front"].triangulate(cals["wrist"], front_px, wrist_px) == pytest.approx(point, abs=1e-9)
        # A second pixel pointing at a different 3-D point must be rejected.
        with pytest.raises(RealRobotObservationError, match="disagree|not visible|behind"):
            cals["front"].triangulate(cals["wrist"], front_px, [220.0, 220.0])
        # Same camera twice gives parallel rays -> not triangulable.
        with pytest.raises(RealRobotObservationError):
            cals["front"].triangulate(cals["front"], front_px, front_px)


@pytest.mark.unit
class TestRobotObservation:
    def test_state_contains_only_real_robot_fields(self) -> None:
        obs = _observation()
        state = obs.state_dict()
        assert set(state) == {
            "q_rad",
            "qd_rad_s",
            "gripper_closedness",
            "tcp_xyz_m",
            "time_s",
            "cameras",
            "workspace_safety_bounds_m",
            "tcp_quat_xyzw",
        }
        forbidden = {"targets", "objects", "target_sizes", "target_graspable", "task_success", "held"}
        assert not forbidden.intersection(state)
        obs.assert_no_oracle_fields()
        assert state["q_rad"] == pytest.approx([0.0, 0.1, -0.2, 0.3, 0.4, -0.5, 0.6])
        assert state["cameras"]["front"] == {"height": 240, "width": 240}

    def test_observation_validation(self) -> None:
        obs = _observation()
        kwargs = dict(
            images=dict(obs.images),
            q=obs.q,
            qd=obs.qd,
            gripper=obs.gripper,
            tcp=obs.tcp,
            time=obs.time,
            workspace_min=obs.workspace_min,
            workspace_max=obs.workspace_max,
        )
        with pytest.raises(RealRobotObservationError):
            RobotObservation(**{**kwargs, "images": {}})
        with pytest.raises(RealRobotObservationError):
            RobotObservation(**{**kwargs, "images": {"front": np.zeros((10, 10), dtype=np.uint8)}})
        with pytest.raises(RealRobotObservationError):
            RobotObservation(**{**kwargs, "images": {"front": np.zeros((10, 10, 3), dtype=np.float32)}})
        with pytest.raises(RealRobotObservationError):
            RobotObservation(**{**kwargs, "gripper": 1.2})
        with pytest.raises(RealRobotObservationError):
            RobotObservation(**{**kwargs, "qd": np.zeros(3)})
        with pytest.raises(RealRobotObservationError):
            RobotObservation(**{**kwargs, "tcp": np.zeros(2)})
        with pytest.raises(RealRobotObservationError):
            RobotObservation(**{**kwargs, "workspace_min": None})


@pytest.mark.unit
class TestRealPrompts:
    def test_plan_prompt_has_images_and_joint_state_but_no_oracle(self) -> None:
        messages = build_real_plan_messages(
            "pick the cube and place it at the goal",
            observation=_observation(),
            workspace_min=np.array([-1.0, -1.0, 0.0]),
            workspace_max=np.array([1.0, 1.0, 2.0]),
        )
        assert messages[0]["role"] == "system"
        assert "real single-arm robot" in messages[0]["content"]
        content = _user_parts(messages)
        image_parts = [part for part in content if part.get("type") == "image_url"]
        assert len(image_parts) == 3
        for part in image_parts:
            url = part["image_url"]["url"]
            assert url.startswith("data:image/png;base64,")
            assert base64.b64decode(url.split(",", 1)[1]).startswith(b"\x89PNG")
        text = _joined_text(messages)
        for needle in (
            "q (joint positions, rad)",
            "qd (joint velocities, rad/s)",
            "gripper closedness",
            "TCP position",
            "elapsed time",
            "workspace safety bounds",
            "pick the cube and place it at the goal",
            "Camera image: wrist",
        ):
            assert needle in text
        for forbidden in (
            "cube_pos",
            "goal_pos",
            "target_graspable",
            "target_sizes",
            "task_success",
            "DexSuite",
            "env_name",
            "0.356",
            "target_graspable",
        ):
            assert forbidden not in text
        for skill_hint in ("push", "camera2", "pixel2", "EMPTY grasp"):
            assert skill_hint in text
        assert "Instruction:" in text
        # Previous-round multi-view frames are attached as labelled historical
        # context after the CURRENT views; no view name or target is hardcoded.
        obs = _observation()
        previous = {
            "round": 7,
            "start": {name: np.array(frame, copy=True) for name, frame in obs.images.items()},
            "end": {name: np.array(frame, copy=True) for name, frame in obs.images.items()},
        }
        with_previous = build_real_plan_messages(
            "pick the cube and place it at the goal",
            observation=obs,
            workspace_min=np.array([-1.0, -1.0, 0.0]),
            workspace_max=np.array([1.0, 1.0, 2.0]),
            previous_round_images=previous,
        )
        prev_content = _user_parts(with_previous)
        prev_images = [part for part in prev_content if part.get("type") == "image_url"]
        assert len(prev_images) == len(image_parts) * 3
        prev_text = _joined_text(with_previous)
        assert "PREVIOUS ROUND MULTI-VIEW IMAGES from round 7" in prev_text
        assert "start of the previous round" in prev_text
        assert "end of the previous round" in prev_text
        assert prev_text.count("PREVIOUS ROUND camera image:") == len(image_parts) * 2
        assert "HISTORICAL CONTEXT ONLY, NOT THE CURRENT STATE" in prev_text
        assert prev_text.index("Camera image: wrist") < prev_text.index(
            "PREVIOUS ROUND MULTI-VIEW IMAGES from round 7"
        )

    def test_history_is_included_without_images(self) -> None:
        history = [
            {"role": "user", "content": "Instruction: move a bit"},
            {"role": "assistant", "content": '{"text":"ok","steps":[]}'},
        ]
        messages = build_real_plan_messages(
            "move a bit more",
            observation=_observation(),
            workspace_min=np.array([-1.0, -1.0, 0.0]),
            workspace_max=np.array([1.0, 1.0, 2.0]),
            history=history,
        )
        assert [m["role"] for m in messages] == ["system", "user", "assistant", "user"]
        assert messages[1]["content"] == "Instruction: move a bit"

    def test_feedback_and_verify_prompts_use_fresh_images(self) -> None:
        step = type("Step", (), {"type": "pick", "params": {"label": "cube", "camera": "wrist", "pixel": [120, 207]}})()
        feedback = build_real_feedback_messages(
            "pick the cube and place it at the goal",
            observation=_observation(),
            workspace_min=np.array([-1.0, -1.0, 0.0]),
            workspace_max=np.array([1.0, 1.0, 2.0]),
            last_step=step,
            last_success=None,
            trace=["pick -> executed; physical result must be judged from the images"],
        )
        assert "FINAL verification" not in feedback[0]["content"]
        assert "MOST RECENT SKILL" in feedback[0]["content"]
        text = _joined_text(feedback)
        assert "NOT verified" in text and "pick the cube" in text and "cube_pos" not in text
        assert len([p for p in _user_parts(feedback) if p.get("type") == "image_url"]) == 3

        verify = build_real_verify_messages(
            "pick the cube and place it at the goal",
            observation=_observation(),
            workspace_min=np.array([-1.0, -1.0, 0.0]),
            workspace_max=np.array([1.0, 1.0, 2.0]),
            trace=["pick -> executed; physical result must be judged from the images"],
        )
        assert "FINAL verification" in verify[0]["content"]
        vtext = _joined_text(verify)
        assert "Executed skills" in vtext and "task_success" not in vtext
        assert len([p for p in _user_parts(verify) if p.get("type") == "image_url"]) == 3
        evidence = {
            "last_skill": {
                "type": "place",
                "outcome_success": False,
                "outcome_reason": "object landed behind the target",
            },
            "watcher": {"verdict": "fail", "evidence": "3-D support height + release"},
            "monitor_events": [
                {"kind": "held_object_slipped", "detail": "object left the gripper"},
                {"kind": "object_moved", "detail": "moved 7.0 cm"},
            ],
            "steps_succeeded": 1,
            "steps": 2,
        }
        verify_with_evidence = build_real_verify_messages(
            "pick the cube and place it at the goal",
            observation=_observation(),
            workspace_min=np.array([-1.0, -1.0, 0.0]),
            workspace_max=np.array([1.0, 1.0, 2.0]),
            trace=["place -> executed; physical result must be judged from the images"],
            deterministic_evidence=evidence,
        )
        etext = _joined_text(verify_with_evidence)
        assert "DETERMINISTIC EXECUTION EVIDENCE" in etext
        assert "Watcher verdict: fail" in etext
        assert "held_object_slipped" in etext
        assert "steps_succeeded=1/2" in etext
        assert "LUCKY/PARTIAL" in etext and "return aligned=false" in etext
        assert "BOTH cubes' top faces are visible" in etext
        assert "task_success" not in etext
        # Prompt-only learning discipline: execution feedback and final
        # verification must NOT ask for (or record) long-term experience.
        # All distillation is in the end-of-round reflection.
        for prompt in (feedback, verify, verify_with_evidence):
            text = _joined_text(prompt)
            assert "Do NOT distil" in text
            assert '"skill_refinement"' not in prompt[0]["content"]

        # Wiring: verify_completion_real must use the thinking verify settings
        # even when the base robot planner setting is thinking=False.
        captured_settings: list[LLMSettings] = []

        class VerifyClient:
            def complete(self, messages, json_mode=False, **kwargs):
                return json.dumps({"aligned": True, "reason": "supported", "steps": []})

            def close(self):
                pass

        def verify_factory(settings):
            captured_settings.append(settings)
            return VerifyClient()

        verify_planner = DexSuitePlanner(
            llm_settings=_settings(thinking=False),
            use_deepseek=True,
            client_factory=verify_factory,
        )
        decision = verify_planner.verify_completion_real(
            "pick the cube and place it at the goal",
            observation=_observation(),
            calibrations=_calibrations(),
            geometry=_geometry(),
            workspace_min=np.array([-1.0, -1.0, 0.0]),
            workspace_max=np.array([1.0, 1.0, 2.0]),
            trace=["place -> executed"],
            deterministic_evidence=evidence,
        )
        assert decision.success is True
        assert decision.thinking is True
        assert captured_settings and captured_settings[0].thinking is True

    def test_alignment_and_reflection_prompts_use_current_images_no_oracle(self) -> None:
        from llm_robot.agent.schemas import DemoPlanStep

        obs = _observation()
        step = DemoPlanStep(
            type="place",
            params={
                "label": "blue cube",
                "camera": "wrist",
                "pixel": [100, 100],
                "target_xyz": [0.4, 0.2, 0.5],
                "offset": [0.0, 0.05],
            },
        )
        align = build_real_align_messages(
            "place the red cube beside the green cube",
            observation=obs,
            workspace_min=np.array([-1.0, -1.0, 0.0]),
            workspace_max=np.array([1.0, 1.0, 2.0]),
            step=step,
            attempt=2,
            max_attempts=3,
            previous_attempts=[{"aligned": False, "corrections": [0.0, -0.01, 0.0], "reason": "gap"}],
        )
        align_text = _joined_text(align)
        assert "ALIGNMENT GATE" in align_text
        # LLM owns the decision: no numeric attempt cap is advertised.
        assert "no attempt cap" in align_text.lower()
        assert "release" in align_text and "abort" in align_text
        assert "gap" in align_text
        assert "task_success" not in align_text and "cube_pos" not in align_text
        assert len([p for p in _user_parts(align) if p.get("type") == "image_url"]) == 3

        reflect = build_real_reflect_messages(
            "place the red cube beside the green cube",
            observation=obs,
            workspace_min=np.array([-1.0, -1.0, 0.0]),
            workspace_max=np.array([1.0, 1.0, 2.0]),
            summary="Round 2: visual final verdict: not aligned.",
            alignment_history=[{"attempt": 1, "aligned": False, "corrections": [0.0, -0.01, 0.0], "reason": "gap"}],
        )
        reflect_text = _joined_text(reflect)
        assert "ROUND REFLECTION" in reflect_text
        assert "real observations" in reflect_text.lower()
        assert "task_success" not in reflect_text and "cube_pos" not in reflect_text
        assert len([p for p in _user_parts(reflect) if p.get("type") == "image_url"]) == 3


@pytest.mark.unit
class TestGroundingAndParsing:
    def test_pick_and_place_pixels_are_grounded_to_table_planes(self) -> None:
        cal = _calibrations()["wrist"]
        pick_point = np.array([0.1, 0.2, 0.525])
        place_point = np.array([0.2, -0.1, 0.5])
        pick_pixel = list(cal.project(pick_point))
        place_pixel = list(cal.project(place_point))
        raw = json.dumps(
            {
                "text": "pick and place",
                "steps": [
                    {"type": "pick", "params": {"label": "cube", "camera": "wrist", "pixel": pick_pixel}},
                    {
                        "type": "place",
                        "params": {
                            "label": "goal",
                            "camera": "wrist",
                            "pixel": place_pixel,
                            "offset": [-0.06, 0.0],
                        },
                    },
                ],
            }
        )
        plan = parse_real_plan_response(
            raw,
            calibrations=_calibrations(),
            geometry=_geometry(),
            workspace_min=np.array([-1.0, -1.0, 0.0]),
            workspace_max=np.array([1.0, 1.0, 2.0]),
            source="deepseek",
        )
        assert plan.source == "deepseek"
        assert [step.type for step in plan.steps] == ["pick", "place"]
        pick = plan.steps[0].params
        place = plan.steps[1].params
        assert pick["label"] == "cube" and pick["camera"] == "wrist"
        assert pick["target_xyz"] == pytest.approx(pick_point.tolist(), abs=1e-9)
        assert place["target_xyz"] == pytest.approx(place_point.tolist(), abs=1e-9)
        assert place["offset"] == [-0.06, 0.0]
        # The target pixel is preserved for audit; no oracle target name exists.
        assert pick["pixel"] == pytest.approx(pick_pixel)
        assert "target" not in pick

    def test_explicit_target_xyz_and_move_are_accepted(self) -> None:
        raw = json.dumps(
            {
                "text": "explicit",
                "steps": [
                    {"type": "move", "params": {"x": 0.45, "y": 0.30, "z": 0.35}},
                    {"type": "pick", "params": {"label": "cube", "target_xyz": [0.1, 0.2, 0.525]}},
                    {"type": "place", "params": {"label": "goal", "target_xyz": [0.2, -0.1, 0.5]}},
                ],
            }
        )
        plan = parse_real_plan_response(
            raw,
            calibrations=_calibrations(),
            geometry=_geometry(),
            workspace_min=np.array([-1.0, -1.0, 0.0]),
            workspace_max=np.array([1.0, 1.0, 2.0]),
        )
        assert plan.steps[0].params == {"x": 0.45, "y": 0.3, "z": 0.35}
        assert plan.steps[1].params["target_xyz"] == pytest.approx([0.1, 0.2, 0.525])
        assert plan.steps[2].params["target_xyz"] == pytest.approx([0.2, -0.1, 0.5])

    def test_two_view_move_triangulates_raised_point(self) -> None:
        cals = _stereo_calibrations()
        target = np.array([0.10, 0.20, 0.75])
        raw = json.dumps(
            {
                "text": "reach raised marker",
                "steps": [
                    {
                        "type": "move",
                        "params": {
                            "camera": "front",
                            "pixel": list(cals["front"].project(target)),
                            "camera2": "wrist",
                            "pixel2": list(cals["wrist"].project(target)),
                        },
                    }
                ],
            }
        )
        plan = parse_real_plan_response(
            raw,
            calibrations=cals,
            geometry=_geometry(),
            workspace_min=np.array([-1.0, -1.0, 0.0]),
            workspace_max=np.array([1.0, 1.0, 2.0]),
        )
        step = plan.steps[0]
        assert step.type == "move"
        assert [step.params[key] for key in ("x", "y", "z")] == pytest.approx(target.tolist(), abs=1e-9)
        assert step.params["camera"] == "front" and step.params["camera2"] == "wrist"
        # A single view for a move point is rejected unless an explicit plane is given.
        single = json.dumps(
            {
                "text": "single view",
                "steps": [
                    {
                        "type": "move",
                        "params": {"camera": "front", "pixel": list(cals["front"].project(target))},
                    }
                ],
            }
        )
        with pytest.raises(ValueError, match="TWO camera views"):
            parse_real_plan_response(
                single,
                calibrations=cals,
                geometry=_geometry(),
                workspace_min=np.array([-1.0, -1.0, 0.0]),
                workspace_max=np.array([1.0, 1.0, 2.0]),
            )

    def test_two_view_pick_triangulates_and_keeps_second_view(self) -> None:
        """A pick with camera2/pixel2 triangulates the exact 3-D centre.

        Triangulation is far more robust to a click error than a single-view
        ray-plane intersection (5 px -> ~1 cm vs ~7 cm), so the two-view form
        is what the prompts steer the planner towards.
        """
        cals = _stereo_calibrations()
        target = np.array([0.10, 0.20, 0.75])
        raw = json.dumps(
            {
                "text": "pick the cube",
                "steps": [
                    {
                        "type": "pick",
                        "params": {
                            "label": "cube",
                            "camera": "front",
                            "pixel": list(cals["front"].project(target)),
                            "camera2": "wrist",
                            "pixel2": list(cals["wrist"].project(target)),
                        },
                    }
                ],
            }
        )
        plan = parse_real_plan_response(
            raw,
            calibrations=cals,
            geometry=_geometry(),
            workspace_min=np.array([-1.0, -1.0, 0.0]),
            workspace_max=np.array([1.0, 1.0, 2.0]),
        )
        step = plan.steps[0]
        assert step.type == "pick"
        assert step.params["target_xyz"] == pytest.approx(target.tolist(), abs=1e-6)
        assert step.params["camera2"] == "wrist"
        assert step.params["pixel2"] == pytest.approx(list(cals["wrist"].project(target)))

    def test_push_parser_grounds_object_and_goal(self) -> None:
        cals = _calibrations()
        cube_point = np.array([0.10, 0.20, 0.525])
        goal_point = np.array([0.10, -0.10, 0.5])
        cube_px = cals["front"].project(cube_point)
        goal_px = cals["wrist"].project(goal_point)
        raw = json.dumps(
            {
                "text": "push the cube to the goal",
                "steps": [
                    {
                        "type": "push",
                        "params": {
                            "label": "cube",
                            "camera": "front",
                            "pixel": list(cube_px),
                            "goal_camera": "wrist",
                            "goal_pixel": list(goal_px),
                        },
                    }
                ],
            }
        )
        plan = parse_real_plan_response(
            raw,
            calibrations=cals,
            geometry=_geometry(),
            workspace_min=np.array([-1.0, -1.0, 0.0]),
            workspace_max=np.array([1.0, 1.0, 2.0]),
        )
        params = plan.steps[0].params
        assert plan.steps[0].type == "push"
        assert params["target_xyz"] == pytest.approx(cube_point.tolist(), abs=1e-9)
        assert params["goal_xyz"] == pytest.approx(goal_point.tolist(), abs=1e-9)
        assert params["camera"] == "front" and params["goal_camera"] == "wrist"
        assert params["label"] == "cube"

        # A push whose object and goal pixels ground to the same point is rejected.
        same = json.dumps(
            {
                "text": "bad push",
                "steps": [
                    {
                        "type": "push",
                        "params": {
                            "label": "cube",
                            "camera": "front",
                            "pixel": [120.0, 120.0],
                            "goal_camera": "wrist",
                            "goal_pixel": [120.0, 120.0],
                        },
                    }
                ],
            }
        )
        with pytest.raises(ValueError, match="too close"):
            parse_real_plan_response(
                same,
                calibrations=cals,
                geometry=_geometry(),
                workspace_min=np.array([-1.0, -1.0, 0.0]),
                workspace_max=np.array([1.0, 1.0, 2.0]),
            )

        missing_goal = json.dumps(
            {
                "text": "no goal",
                "steps": [
                    {
                        "type": "push",
                        "params": {"label": "cube", "camera": "front", "pixel": list(cube_px)},
                    }
                ],
            }
        )
        with pytest.raises(ValueError, match="goal_camera|goal_pixel"):
            parse_real_plan_response(
                missing_goal,
                calibrations=cals,
                geometry=_geometry(),
                workspace_min=np.array([-1.0, -1.0, 0.0]),
                workspace_max=np.array([1.0, 1.0, 2.0]),
            )

    def test_push_phase_plan_pushes_with_closed_gripper(self) -> None:
        from llm_robot.agent.executor import _phase_plan
        from llm_robot.agent.schemas import DemoPlanStep

        step = DemoPlanStep(
            type="push",
            params={
                "label": "cube",
                "target_xyz": [0.4, 0.05, 0.525],
                "goal_xyz": [0.4, -0.10, 0.5],
            },
        )
        phases = _phase_plan(step, None, {}, None)  # type: ignore[arg-type]
        assert [p.name for p in phases] == [
            "push_approach",
            "push_descend",
            "push_contact",
            "push_retreat",
        ]
        assert all(p.kind == "move" for p in phases)
        assert all(p.gripper == 1.0 for p in phases)
        # The approach is behind the object opposite the goal; contact is at the object.
        assert phases[0].target_xyz[1] > step.params["target_xyz"][1]
        assert phases[1].target_xyz[:2] == pytest.approx([0.4, 0.11])
        # The TCP stops before the goal centre because the cube sits ahead of it.
        assert phases[2].target_xyz[1] == pytest.approx(-0.072)
        assert phases[2].target_xyz[2] < phases[0].target_xyz[2]

    def test_place_phase_plan_has_slow_alignment_and_settle_stages(self) -> None:
        from llm_robot.agent.executor import _phase_plan
        from llm_robot.agent.schemas import DemoPlanStep

        class FakePlaceSim:
            workspace_min = np.array([-0.5, -0.5, 0.0])
            workspace_max = np.array([0.5, 0.5, 1.0])

            def tcp_position(self):
                return np.array([0.3, 0.0, 0.3])

            def hand_below_tcp(self):
                return 0.0

            def held_object_offset(self):
                return None

            def held_object_height(self):
                return 0.05

            def support_surface_z(self, xy):
                return 0.5

        step = DemoPlanStep(
            type="place",
            params={"target_xyz": [0.4, 0.2, 0.525], "offset": [0.0, 0.05]},
        )
        phases = _phase_plan(
            step,
            FakePlaceSim(),
            {},
            np.array([0.3, 0.0, 0.3]),
            slow_place=True,
            grasp_depth_offset=-0.012,
        )  # type: ignore[arg-type]
        assert [p.name for p in phases] == [
            "carry",
            "pre_descend",
            "descend",
            "settle",
            "open",
            "release_settle",
            "retreat",
        ]
        assert phases[0].speed_scale == 1.0
        assert phases[1].speed_scale == pytest.approx(0.80)
        assert phases[2].speed_scale == pytest.approx(0.35)
        assert phases[1].target_xyz[2] > phases[2].target_xyz[2]
        assert phases[2].target_xyz == pytest.approx([0.4, 0.25, 0.527], abs=1e-9)
        assert phases[2].waypoints[-1] == pytest.approx(phases[2].target_xyz)
        assert phases[2].gripper == 1.0 and phases[4].gripper == 0.0
        assert phases[3].duration_s > 0 and phases[5].duration_s > 0
        # Holding phases must hold the measured grasp closedness (~0.57), not
        # re-command 1.0 and keep squeezing the cube out during carry/descent.
        from llm_robot.agent.executor import ActionChunkRunner, _Phase

        holder = type("H", (), {})()
        holder._hold_grip_target = 0.57
        holder._current_step = type("S", (), {"type": "place"})()
        assert ActionChunkRunner._effective_grip_target(
            holder, _Phase("descend", "move", gripper=1.0)
        ) == pytest.approx(0.57)
        assert ActionChunkRunner._hold_grip_command(0.57) == pytest.approx(0.69)
        holder._current_step = type("S", (), {"type": "push"})()
        assert ActionChunkRunner._effective_grip_target(
            holder, _Phase("push_contact", "move", gripper=1.0)
        ) == pytest.approx(1.0)
        holder._hold_grip_target = None
        assert ActionChunkRunner._effective_grip_target(
            holder, _Phase("open", "grip", gripper=0.0)
        ) == pytest.approx(0.0)

    def test_alignment_parser_fails_closed_and_clamps_corrections(self) -> None:
        decision = parse_real_align_response(
            json.dumps(
                {
                    "aligned": False,
                    "corrections": {"dx": 0.01, "dy": -0.02, "dz": 0.5},
                    "reason": "cube is 1 cm short in y",
                    "confidence": 3.0,
                    "evidence": "visible gap on the near edge",
                }
            )
        )
        assert decision.aligned is False
        assert decision.corrections == pytest.approx([0.01, -0.02, 0.0])
        assert decision.confidence == 1.0
        assert "short" in decision.reason and "gap" in decision.evidence
        # A confirmed alignment never moves the robot, even if the model emits noise.
        confirmed = parse_real_align_response(
            json.dumps({"aligned": True, "corrections": {"dx": 0.02, "dy": 0.02, "dz": 0.0}})
        )
        assert confirmed.aligned is True and confirmed.corrections == [0.0, 0.0, 0.0]
        with pytest.raises(ValueError, match="corrections"):
            parse_real_align_response(json.dumps({"aligned": True, "corrections": "not-a-vector"}))

    def test_reflection_parser_returns_compact_lesson(self) -> None:
        reflection = parse_real_reflection_response(
            json.dumps(
                {
                    "outcome": "weird",
                    "lesson": "  use the front view for the red cube  ",
                    "next_time": "  offset 0.05 for touching edges  ",
                    "skill_tips": {"place": " align at hover first ", "pick": "", "bogus": 123},
                }
            )
        )
        assert reflection["outcome"] == "partial"
        assert reflection["lesson"] == "use the front view for the red cube"
        assert reflection["next_time"] == "offset 0.05 for touching edges"
        assert reflection["skill_tips"] == {"place": "align at hover first"}

    def test_oracle_target_names_without_pixels_are_rejected(self) -> None:
        raw = json.dumps(
            {
                "text": "cheat with simulator names",
                "steps": [
                    {"type": "pick", "params": {"target": "cube_pos"}},
                    {"type": "place", "params": {"target": "goal_pos"}},
                ],
            }
        )
        with pytest.raises(ValueError, match="calibrated 'camera' \\+ 'pixel'"):
            parse_real_plan_response(
                raw,
                calibrations=_calibrations(),
                geometry=_geometry(),
                workspace_min=np.array([-1.0, -1.0, 0.0]),
                workspace_max=np.array([1.0, 1.0, 2.0]),
            )

    def test_bad_camera_pixel_and_workspace_are_rejected(self) -> None:
        lo, hi = np.array([-1.0, -1.0, 0.0]), np.array([1.0, 1.0, 2.0])
        cases = [
            {"type": "pick", "params": {"label": "cube", "camera": "no_such_cam", "pixel": [10, 10]}},
            {"type": "pick", "params": {"label": "cube", "camera": "wrist", "pixel": [240, 10]}},
            {"type": "pick", "params": {"label": "cube", "camera": "wrist", "pixel": [10]}},
            {"type": "pick", "params": {"label": "cube", "target_xyz": [9.0, 0.0, 0.5]}},
        ]
        for step in cases:
            with pytest.raises(ValueError):
                validate_real_steps([step], calibrations=_calibrations(), geometry=_geometry(), workspace_min=lo, workspace_max=hi)

    def test_feedback_and_verify_parse_and_ground_corrective_steps(self) -> None:
        cal = _calibrations()["wrist"]
        point = np.array([0.1, 0.2, 0.525])
        pixel = list(cal.project(point))
        raw = json.dumps(
            {
                "success": False,
                "reason": "cube is not held",
                "steps": [{"type": "pick", "params": {"label": "cube", "camera": "wrist", "pixel": pixel}}],
            }
        )
        decision = parse_real_feedback_response(
            raw,
            calibrations=_calibrations(),
            geometry=_geometry(),
            workspace_min=np.array([-1.0, -1.0, 0.0]),
            workspace_max=np.array([1.0, 1.0, 2.0]),
        )
        assert decision.success is False and len(decision.steps) == 1
        assert decision.steps[0].params["target_xyz"] == pytest.approx(point.tolist(), abs=1e-9)

        aligned = parse_real_verify_response(
            json.dumps({"aligned": True, "reason": "cube on goal", "steps": []}),
            calibrations=_calibrations(),
            geometry=_geometry(),
            workspace_min=np.array([-1.0, -1.0, 0.0]),
            workspace_max=np.array([1.0, 1.0, 2.0]),
            model="fake-vl",
        )
        assert aligned.success is True and aligned.model == "fake-vl"
        not_aligned = parse_real_verify_response(
            json.dumps({"aligned": False, "reason": "missed", "steps": [{"type": "move", "params": {"relative": True, "dx": 0.02}}]}),
            calibrations=_calibrations(),
            geometry=_geometry(),
            workspace_min=np.array([-1.0, -1.0, 0.0]),
            workspace_max=np.array([1.0, 1.0, 2.0]),
        )
        assert not_aligned.success is False
        assert not_aligned.steps[0].params["dx"] == pytest.approx(0.02)

    def test_step_limits_and_unsupported_types(self) -> None:
        lo, hi = np.array([-1.0, -1.0, 0.0]), np.array([1.0, 1.0, 2.0])
        with pytest.raises(ValueError, match="maximum"):
            validate_real_steps(
                [{"type": "wait", "params": {"duration_s": 0.1}}] * 11,
                calibrations=_calibrations(), geometry=_geometry(), workspace_min=lo, workspace_max=hi,
            )
        with pytest.raises(ValueError, match="unsupported"):
            validate_real_steps(
                [{"type": "teleport", "params": {}}],
                calibrations=_calibrations(), geometry=_geometry(), workspace_min=lo, workspace_max=hi,
            )


@pytest.mark.unit
class TestRealPlannerMethods:
    def test_robot_settings_default_to_non_thinking_with_budget(self, monkeypatch) -> None:
        planner = DexSuitePlanner(llm_settings=_settings(thinking=True), use_deepseek=True)
        monkeypatch.delenv("LLM_ROBOT_THINKING", raising=False)
        settings = planner._robot_llm_settings()
        assert settings.thinking is False
        assert settings.max_tokens >= 4096
        monkeypatch.setenv("LLM_ROBOT_THINKING", "1")
        assert planner._robot_llm_settings().thinking is True

    def test_alignment_gate_runs_in_thinking_mode_by_default(self, monkeypatch) -> None:
        """Alignment correction is spatial reasoning -> thinking ON by default."""
        planner = DexSuitePlanner(llm_settings=_settings(thinking=True), use_deepseek=True)
        monkeypatch.delenv("LLM_ROBOT_ALIGN_THINKING", raising=False)
        align = planner._robot_align_llm_settings()
        assert align.thinking is True
        assert align.max_tokens >= 4096
        monkeypatch.setenv("LLM_ROBOT_ALIGN_THINKING", "0")
        assert planner._robot_align_llm_settings().thinking is False
        # Final success adjudication is also 3-D reasoning: thinking ON by
        # default, with a longer timeout; env can explicitly disable it.
        monkeypatch.delenv("LLM_ROBOT_VERIFY_THINKING", raising=False)
        monkeypatch.delenv("LLM_ROBOT_VERIFY_TIMEOUT_S", raising=False)
        verify = planner._robot_verify_llm_settings()
        assert verify.thinking is True
        assert verify.max_tokens >= 4096
        assert verify.timeout_s >= 60.0
        monkeypatch.setenv("LLM_ROBOT_VERIFY_THINKING", "0")
        assert planner._robot_verify_llm_settings().thinking is False
        # Per-step supervision thinking is a separate UI-selectable switch;
        # absent env it follows the existing supervisor tier (off by default).
        monkeypatch.delenv("LLM_ROBOT_FEEDBACK_THINKING", raising=False)
        monkeypatch.delenv("LLM_ROBOT_FEEDBACK_TIMEOUT_S", raising=False)
        assert planner._robot_feedback_llm_settings().thinking is False
        monkeypatch.setenv("LLM_ROBOT_FEEDBACK_THINKING", "1")
        feedback = planner._robot_feedback_llm_settings()
        assert feedback.thinking is True
        assert feedback.max_tokens >= 4096
        assert feedback.timeout_s >= 60.0
        # Thinking plan/reflection and alignment gate also get >=60s (previous
        # 30s timers caused transport timeouts in thinking mode).
        monkeypatch.setenv("LLM_ROBOT_THINKING", "1")
        monkeypatch.delenv("LLM_ROBOT_THINKING_TIMEOUT_S", raising=False)
        assert planner._robot_llm_settings().timeout_s >= 60.0
        monkeypatch.setenv("LLM_ROBOT_ALIGN_THINKING", "1")
        monkeypatch.delenv("LLM_ROBOT_ALIGN_TIMEOUT_S", raising=False)
        assert planner._robot_align_llm_settings().timeout_s >= 60.0

    def test_alignment_gate_has_a_bounded_timeout(self, monkeypatch) -> None:
        """The gate runs synchronously inside the control loop: a hung
        endpoint must not freeze the UI for the generic 30s x 3 budget.
        Non-thinking keeps the old tight cap (20s default); thinking mode gets
        a >=60s timeout so a reasoning reply is not cut off (the UI process
        thinking toggle enables it)."""
        planner = DexSuitePlanner(
            llm_settings=_settings(thinking=True, timeout_s=30.0), use_deepseek=True
        )
        monkeypatch.setenv("LLM_ROBOT_ALIGN_THINKING", "0")
        monkeypatch.delenv("LLM_ROBOT_ALIGN_TIMEOUT_S", raising=False)
        monkeypatch.delenv("LLM_ROBOT_ALIGN_MAX_RETRIES", raising=False)
        align = planner._robot_align_llm_settings()
        assert align.timeout_s <= 20.0
        assert align.max_retries == 0
        monkeypatch.setenv("LLM_ROBOT_ALIGN_TIMEOUT_S", "8")
        monkeypatch.setenv("LLM_ROBOT_ALIGN_MAX_RETRIES", "1")
        tuned = planner._robot_align_llm_settings()
        assert tuned.timeout_s == pytest.approx(8.0)
        assert tuned.max_retries == 1
        monkeypatch.setenv("LLM_ROBOT_ALIGN_THINKING", "1")
        monkeypatch.delenv("LLM_ROBOT_ALIGN_TIMEOUT_S", raising=False)
        thinking_align = planner._robot_align_llm_settings()
        assert thinking_align.timeout_s >= 60.0
        # If thinking alignment returns empty content / times out, retry once
        # non-thinking so the gate gets a verdict instead of becoming
        # unavailable twice and aborting the place.
        monkeypatch.setenv("LLM_ROBOT_ALIGN_MAX_RETRIES", "0")
        attempts: list[LLMSettings] = []

        class AlignClient:
            def complete(self, messages, json_mode=False, **kwargs):
                return json.dumps(
                    {
                        "aligned": True,
                        "action": "release",
                        "holding": True,
                        "corrections": {"dx": 0.0, "dy": 0.0, "dz": 0.0},
                        "confidence": 0.9,
                        "evidence": "centred",
                        "reason": "aligned",
                    }
                )

            def close(self):
                pass

        def align_factory(settings):
            attempts.append(settings)
            if len(attempts) == 1:
                raise RuntimeError("empty LLM content (thinking budget)")
            return AlignClient()

        align_planner = DexSuitePlanner(
            llm_settings=_settings(thinking=False),
            use_deepseek=True,
            client_factory=align_factory,
        )
        align_step = type(
            "S", (), {"type": "place", "params": {"label": "blue cube", "target_xyz": [0.62, 0.10, 0.05]}}
        )()
        decision = align_planner.check_alignment_real(
            "stack",
            observation=_observation(),
            calibrations=_calibrations(),
            geometry=_geometry(),
            workspace_min=np.array([-1.0, -1.0, 0.0]),
            workspace_max=np.array([1.0, 1.0, 2.0]),
            step=align_step,
            trace=["place -> hover"],
            attempt=1,
        )
        assert decision.aligned is True
        assert len(attempts) == 2
        assert attempts[0].thinking is True and attempts[1].thinking is False
        assert getattr(decision, "fallback_reason", "")

    def test_plan_real_repairs_rejected_single_view_plan(self, monkeypatch) -> None:
        cals = _stereo_calibrations()
        target = np.array([0.10, 0.20, 0.75])
        single = {
            "text": "bad single view",
            "steps": [
                {"type": "move", "params": {"camera": "front", "pixel": list(cals["front"].project(target))}}
            ],
        }
        good = {
            "text": "repaired two-view plan",
            "steps": [
                {
                    "type": "move",
                    "params": {
                        "camera": "front",
                        "pixel": list(cals["front"].project(target)),
                        "camera2": "wrist",
                        "pixel2": list(cals["wrist"].project(target)),
                    },
                }
            ],
        }

        class RepairClient:
            def __init__(self):
                self.calls: list[list[dict]] = []

            def complete(self, messages, json_mode=False, **kwargs):
                self.calls.append(messages)
                return json.dumps(single if len(self.calls) == 1 else good)

            def close(self):
                pass

        client = RepairClient()
        planner = DexSuitePlanner(
            llm_settings=_settings(),
            use_deepseek=True,
            client_factory=lambda settings: client,
        )
        plan = planner.plan_real(
            "reach the raised marker",
            observation=_observation(),
            calibrations=cals,
            geometry=_geometry(),
            workspace_min=np.array([-1.0, -1.0, 0.0]),
            workspace_max=np.array([1.0, 1.0, 2.0]),
        )
        assert len(client.calls) == 2
        assert "failed deterministic validation" in client.calls[1][-1]["content"]
        assert "TWO camera views" in client.calls[1][-1]["content"]
        assert plan.steps[0].params["z"] == pytest.approx(0.75)

        # Failed-action avoidance is PROMPT-ONLY: the prior failed action is
        # shown as guidance, but no deterministic validation rejects or
        # rewrites a repeated plan, and no extra repair call is made.
        class RepeatClient:
            def __init__(self):
                self.calls: list[list[dict]] = []

            def complete(self, messages, json_mode=False, **kwargs):
                self.calls.append(messages)
                return json.dumps(good)

            def close(self):
                pass

        repeat = RepeatClient()
        planner2 = DexSuitePlanner(
            llm_settings=_settings(),
            use_deepseek=True,
            client_factory=lambda settings: repeat,
        )
        fallback_plan = planner2.plan_real(
            "reach the raised marker",
            observation=_observation(),
            calibrations=cals,
            geometry=_geometry(),
            workspace_min=np.array([-1.0, -1.0, 0.0]),
            workspace_max=np.array([1.0, 1.0, 2.0]),
            avoid_actions=[
                {
                    "type": "move",
                    "camera": "front",
                    "pixel": list(cals["front"].project(target)),
                    "camera2": "wrist",
                    "pixel2": list(cals["wrist"].project(target)),
                }
            ],
        )
        assert len(repeat.calls) == 1
        prompt_text = _joined_text(repeat.calls[0])
        assert "FAILED ACTIONS TO AVOID" in prompt_text
        assert "guidance only, not a hard filter" in prompt_text
        assert fallback_plan.steps[0].params["z"] == pytest.approx(0.75)

        # Feedback/verify corrective steps that violate the workspace are
        # repaired with the LLM (prompt-only), not turned into a rules-fallback
        # task termination.  First reply has an out-of-workspace move; the
        # repair message contains the validation error; second reply is valid.
        class RepairFeedbackClient:
            def __init__(self):
                self.calls: list[list[dict]] = []

            def complete(self, messages, json_mode=False, **kwargs):
                self.calls.append(messages)
                if len(self.calls) == 1:
                    return json.dumps(
                        {
                            "success": False,
                            "reason": "object slipped outside workspace",
                            "steps": [
                                {
                                    "type": "pick",
                                    "params": {
                                        "label": "red cube",
                                        "target_xyz": [0.6945, 0.1006, 0.0175],
                                        "camera": "wrist",
                                        "pixel": [100.0, 100.0],
                                    },
                                }
                            ],
                        }
                    )
                return json.dumps(
                    {
                        "success": False,
                        "reason": "object is outside the reachable workspace; no valid correction",
                        "steps": [],
                    }
                )

            def close(self):
                pass

        fb_client = RepairFeedbackClient()
        fb_planner = DexSuitePlanner(
            llm_settings=_settings(),
            use_deepseek=True,
            client_factory=lambda settings: fb_client,
        )
        last_step = type("Step", (), {"type": "place", "params": {}})()
        fb_decision = fb_planner.decide_from_feedback_real(
            "pick the cube and place it at the goal",
            observation=_observation(),
            calibrations=_calibrations(),
            geometry=_geometry(),
            workspace_min=np.array([-1.0, -1.0, 0.0]),
            workspace_max=np.array([0.65, 1.0, 2.0]),
            last_step=last_step,
            last_success=False,
            trace=["place -> executed"],
        )
        assert len(fb_client.calls) == 2
        repair_text = _joined_text(fb_client.calls[1])
        assert "failed validation" in repair_text
        assert "workspace" in repair_text
        assert fb_decision.success is False and fb_decision.steps == []
        assert fb_decision.source == "deepseek"

        # Prompt-only mode (default): no workspace rejection/clipping and no
        # repair round for an out-of-workspace target — the LLM prompt owns the
        # bounds.  Plan and feedback each accept the target in ONE call.
        monkeypatch.setenv("LLM_ROBOT_PROMPT_ONLY", "1")

        class PromptOnlyClient:
            def __init__(self, payload):
                self.payload = payload
                self.calls: list[list[dict]] = []

            def complete(self, messages, json_mode=False, **kwargs):
                self.calls.append(messages)
                return json.dumps(self.payload)

            def close(self):
                pass

        oob_pick = {
            "type": "pick",
            "params": {
                "label": "red cube",
                "target_xyz": [0.6945, 0.1006, 0.0175],
                "camera": "wrist",
                "pixel": [100.0, 100.0],
            },
        }
        plan_client = PromptOnlyClient(
            {"text": "pick red cube (LLM self-checked)", "steps": [oob_pick]}
        )
        prompt_only_planner = DexSuitePlanner(
            llm_settings=_settings(),
            use_deepseek=True,
            client_factory=lambda settings: plan_client,
        )
        prompt_plan = prompt_only_planner.plan_real(
            "pick the red cube",
            observation=_observation(),
            calibrations=cals,
            geometry=_geometry(),
            workspace_min=np.array([-1.0, -1.0, 0.0]),
            workspace_max=np.array([0.65, 1.0, 2.0]),
        )
        assert len(plan_client.calls) == 1
        assert prompt_plan.steps[0].params["target_xyz"][0] == pytest.approx(0.6945)
        plan_prompt = _joined_text(plan_client.calls[0])
        assert "PROMPT-ONLY MODE" in plan_prompt
        assert "DOES NOT HARD-VALIDATE" in plan_prompt

        fb_oob_client = PromptOnlyClient(
            {
                "success": False,
                "reason": "LLM self-checked: no reachable correction",
                "steps": [oob_pick],
            }
        )
        fb_oob_planner = DexSuitePlanner(
            llm_settings=_settings(),
            use_deepseek=True,
            client_factory=lambda settings: fb_oob_client,
        )
        fb_oob = fb_oob_planner.decide_from_feedback_real(
            "pick the red cube",
            observation=_observation(),
            calibrations=_calibrations(),
            geometry=_geometry(),
            workspace_min=np.array([-1.0, -1.0, 0.0]),
            workspace_max=np.array([0.65, 1.0, 2.0]),
            last_step=last_step,
            last_success=False,
            trace=["pick -> failed"],
        )
        assert len(fb_oob_client.calls) == 1
        assert fb_oob.steps[0].params["target_xyz"][0] == pytest.approx(0.6945)
        fb_prompt = _joined_text(fb_oob_client.calls[0])
        assert "PROMPT-ONLY MODE" in fb_prompt
        assert "does not reject, clip, repair or veto" in fb_prompt

    def test_plan_real_sends_images_and_returns_grounded_plan(self) -> None:
        fake = ScriptedClient()
        planner = DexSuitePlanner(
            llm_settings=_settings(),
            use_deepseek=True,
            client_factory=lambda settings: fake,
        )
        cal = _calibrations()["wrist"]
        obs_for_previous = _observation()
        previous = {
            "round": 4,
            "start": {
                name: np.array(frame, copy=True)
                for name, frame in obs_for_previous.images.items()
            },
            "end": {
                name: np.array(frame, copy=True)
                for name, frame in obs_for_previous.images.items()
            },
        }
        plan = planner.plan_real(
            "pick the cube and place it at the goal",
            observation=_observation(),
            calibrations=_calibrations(),
            geometry=_geometry(),
            workspace_min=np.array([-1.0, -1.0, 0.0]),
            workspace_max=np.array([1.0, 1.0, 2.0]),
            previous_round_images=previous,
        )
        assert plan.source == "deepseek" and plan.model == "fake-vl"
        assert [step.type for step in plan.steps] == ["pick", "place"]
        assert plan.steps[0].params["target_xyz"][2] == pytest.approx(0.525)
        assert plan.steps[1].params["target_xyz"][2] == pytest.approx(0.5)
        assert fake.closed == 1
        messages = fake.calls[0]
        assert "cube_pos" not in _joined_text(messages)
        assert "task_success" not in _joined_text(messages)
        assert len([p for p in _user_parts(messages) if p.get("type") == "image_url"]) == 9
        assert "PREVIOUS ROUND MULTI-VIEW IMAGES from round 4" in _joined_text(messages)
        # The scripted pixels ground to points on the calibrated planes.
        pixel = plan.steps[0].params["pixel"]
        expected = cal.unproject_to_plane(pixel, 0.525)
        assert plan.steps[0].params["target_xyz"] == pytest.approx(expected.tolist(), abs=1e-9)

    def test_plan_real_without_configured_key_raises(self) -> None:
        planner = DexSuitePlanner(llm_settings=_settings(api_key=""), use_deepseek=True)
        with pytest.raises(RuntimeError, match="requires a configured DeepSeek"):
            planner.plan_real(
                "pick the cube",
                observation=_observation(),
                calibrations=_calibrations(),
                geometry=_geometry(),
                workspace_min=np.array([-1.0, -1.0, 0.0]),
                workspace_max=np.array([1.0, 1.0, 2.0]),
            )

    def test_feedback_and_verify_real_use_fresh_images_and_never_oracle_fallback(self) -> None:
        fake = ScriptedClient(
            feedback={
                "success": False,
                "reason": "cube not in gripper",
                "steps": [{"type": "pick", "params": {"label": "cube", "camera": "wrist", "pixel": [120, 207]}}],
            },
            verify={"aligned": True, "reason": "cube on goal", "steps": []},
        )
        planner = DexSuitePlanner(
            llm_settings=_settings(),
            use_deepseek=True,
            client_factory=lambda settings: fake,
        )
        feedback = planner.decide_from_feedback_real(
            "pick the cube and place it at the goal",
            observation=_observation(),
            calibrations=_calibrations(),
            geometry=_geometry(),
            workspace_min=np.array([-1.0, -1.0, 0.0]),
            workspace_max=np.array([1.0, 1.0, 2.0]),
            last_success=None,
        )
        assert feedback.success is False and feedback.steps[0].type == "pick"
        assert len([p for p in _user_parts(fake.calls[0]) if p.get("type") == "image_url"]) == 3
        assert "NOT verified" in _joined_text(fake.calls[0])
        verify = planner.verify_completion_real(
            "pick the cube and place it at the goal",
            observation=_observation(),
            calibrations=_calibrations(),
            geometry=_geometry(),
            workspace_min=np.array([-1.0, -1.0, 0.0]),
            workspace_max=np.array([1.0, 1.0, 2.0]),
        )
        assert verify.success is True
        assert "FINAL verification" in _joined_text(fake.calls[-1])
        assert "task_success" not in _joined_text(fake.calls[-1])

    def test_real_feedback_and_verify_fail_conservative_on_bad_response(self) -> None:
        class BadClient:
            def complete(self, messages, json_mode=False, **kwargs):
                return "not json at all"

            def close(self):
                pass

        planner = DexSuitePlanner(
            llm_settings=_settings(),
            use_deepseek=True,
            client_factory=lambda settings: BadClient(),
        )
        fb = planner.decide_from_feedback_real(
            "pick",
            observation=_observation(),
            calibrations=_calibrations(),
            geometry=_geometry(),
            workspace_min=np.array([-1.0, -1.0, 0.0]),
            workspace_max=np.array([1.0, 1.0, 2.0]),
        )
        assert fb.success is False and fb.steps == [] and fb.source == "rules(fallback)"
        ver = planner.verify_completion_real(
            "pick",
            observation=_observation(),
            calibrations=_calibrations(),
            geometry=_geometry(),
            workspace_min=np.array([-1.0, -1.0, 0.0]),
            workspace_max=np.array([1.0, 1.0, 2.0]),
        )
        assert ver.success is False and ver.steps == []


@pytest.mark.integration
def test_dexsuite_camera_calibrations_and_wrist_updates() -> None:
    """Real DexSuite calibration matches target projections; wrist pose follows the arm."""
    from llm_robot.simulation.dexsuite.adapter import DexSuiteSim

    sim = DexSuiteSim(env_name="pick_place", seed=0, camera_size=160)
    try:
        obs = sim.reset(seed=0)
        sim.capture_images()
        calibrations = sim.camera_calibrations()
        assert set(calibrations) == {"front", "overhead", "wrist"}
        truth = {k: np.asarray(v, dtype=float) for k, v in obs.targets.items()}
        before_center = calibrations["wrist"].camera_center.copy()
        for camera in ("front", "overhead", "wrist"):
            calib = calibrations[camera]
            assert (calib.width, calib.height) == (160, 160)
            for target in truth.values():
                u, v = calib.project(target)
                assert 0 <= u < 160 and 0 <= v < 160
                back = calib.unproject_to_plane([u, v], float(target[2]))
                assert back == pytest.approx(target, abs=1e-6)

        # A wrist calibration must follow the arm rather than stay at reset pose.
        q0 = np.asarray(obs.q, dtype=float).copy()
        for k in range(3):
            q = np.clip(q0 + 0.12 * np.array([1, -1, 0, 0, 0, 0, 0]) * (k + 1), sim.joint_low, sim.joint_high)
            obs, _ = sim.step(sim.action_for(q, 0.0))
        sim.capture_images()
        after = sim.camera_calibrations()["wrist"]
        assert np.linalg.norm(after.camera_center - before_center) > 0.01
        u, v = after.project(truth["goal_pos"])
        assert 0 <= u < 160 and 0 <= v < 160
        assert after.unproject_to_plane([u, v], float(truth["goal_pos"][2])) == pytest.approx(
            truth["goal_pos"], abs=1e-6
        )

        # Real observation built from DexSuite has no oracle fields.
        from llm_robot.core.real_robot import RobotObservation

        robot_obs = RobotObservation(
            images=dict(sim.images),
            q=obs.q,
            qd=obs.qd,
            gripper=float(obs.gripper),
            tcp=obs.tcp,
            tcp_quat=obs.tcp_quat,
            time=float(obs.time),
            workspace_min=sim.workspace_min,
            workspace_max=sim.workspace_max,
        )
        robot_obs.assert_no_oracle_fields()
        assert "cube_pos" not in json.dumps(robot_obs.state_dict())
        assert "goal_pos" not in json.dumps(robot_obs.state_dict())
    finally:
        sim.close()


@pytest.mark.integration
def test_real_mode_controller_with_scripted_vision_client() -> None:
    """Full real-mode controller flow (images -> grounded plan -> final verify) without network."""
    from llm_robot.agent.orchestrator import DemoController

    scripted = ScriptedClient(
        alignment=[
            {
                "aligned": False,
                "corrections": {"dx": 0.003, "dy": 0.0, "dz": 0.0},
                "reason": "held cube is slightly short of the target centre",
                "confidence": 0.8,
                "evidence": "near edges are not yet aligned",
            },
            {
                "aligned": True,
                "corrections": {"dx": 0.0, "dy": 0.0, "dz": 0.0},
                "reason": "edges are aligned after the slow correction",
                "confidence": 0.95,
                "evidence": "wrist and front views show matched centres",
            },
        ]
    )
    controller = DemoController(
        "pick_place",
        llm_settings=_settings(),
        use_deepseek=True,
        camera_size=240,
        seed=0,
        llm_client_factory=lambda settings: scripted,
    )
    try:
        assert controller.real_mode_active is True
        run = controller.start("pick the cube and place it at the goal")
        assert run.plan.source == "deepseek"
        assert [step.type for step in run.plan.steps] == ["pick", "place"]
        assert all("target_xyz" in step.params for step in run.plan.steps)
        assert "camera" in run.plan.steps[0].params and "pixel" in run.plan.steps[0].params
        ticks = 0
        while controller.tick(1) and ticks < 4000:
            ticks += 1
        metrics = controller.runner.metrics()
        assert controller.runner.completed is True
        assert controller.runner.failed_reason == ""
        assert metrics["verified_success"] is True
        assert metrics["success"] is True
        assert controller.sim.task_success is True
        assert controller.replans == 0
        assert len(scripted.calls) >= 5
        # Initial plan request carries images + state, never oracle targets.
        first_text = _joined_text(scripted.calls[0])
        assert "cube_pos" not in first_text and "task_success" not in first_text
        assert len([p for p in _user_parts(scripted.calls[0]) if p.get("type") == "image_url"]) == 3
        # The place skill must pass a visual alignment gate before releasing;
        # the first verdict requests a slow correction, the second confirms it.
        assert scripted.alignment_calls == 2
        assert len(controller.runner.alignment_history) == 2
        assert controller.runner.alignment_history[0]["aligned"] is False
        assert controller.runner.alignment_history[0]["corrections"] == pytest.approx([0.003, 0.0, 0.0])
        assert controller.runner.alignment_history[1]["aligned"] is True
        assert any(event["kind"] == "align" for event in run.events)
        assert any("请求修正" in event["message"] for event in run.events if event["kind"] == "align")
        # Final verification is a fresh-image call (the round reflection comes after it).
        final_calls = [call for call in scripted.calls if "FINAL verification" in _joined_text(call)]
        assert final_calls
        assert "task_success" not in _joined_text(final_calls[-1])
        # The post-round reflection is stored as real-observation lesson memory.
        assert controller.lessons
        assert "front view located the cube well" in controller.lessons[-1]
        assert any(event["kind"] == "learn" for event in run.events)
        assert any("Session review of the previous round" in item.get("content", "") for item in controller.conversation)
        final_decisions = [h["decision"] for h in controller.feedback_history if "decision" in h]
        assert final_decisions and final_decisions[-1]["success"] is True
        assert all("new target" not in event["message"] for event in run.events)
    finally:
        controller.close()


def test_failed_step_reports_detailed_process_and_skill_refinement() -> None:
    """A failed place (alignment gate never confirms) must send the DETAILED
    process to the LLM and store the LLM's skill refinement."""
    from llm_robot.agent.orchestrator import DemoController

    scripted = ScriptedClient(
        alignment={
            "aligned": False,
            "corrections": {"dx": 0.0, "dy": 0.0, "dz": 0.0},
            "reason": "green cube fully occluded by the held cube",
            "confidence": 0.4,
            "evidence": "overhead blocked by arm; no horizontal error visible",
        },
        # Pick must be confirmed so the plan proceeds to the place step,
        # whose alignment gate is what fails in this scenario.
        feedback={"success": True, "reason": "cube is held in the images", "steps": []},
        verify={
            "aligned": False,
            "reason": "green cube was never released",
            "steps": [],
        },
        reflection={
            "outcome": "failure",
            "lesson": "occlusion aborted the place; change the view next time",
            "next_time": "change the view first",
            "refined_skill": {
                "skill": "place",
                "trigger": "occlusion aborts the alignment gate",
                "check": "all views blocked at hover",
                "action": "do not repeat the same place; change the view first",
            },
        },
    )
    controller = DemoController(
        "pick_place",
        llm_settings=_settings(),
        use_deepseek=True,
        camera_size=240,
        seed=0,
        max_replans=0,
        llm_client_factory=lambda settings: scripted,
    )
    try:
        run = controller.start("pick the cube and place it at the goal")
        ticks = 0
        while controller.tick(1) and ticks < 4000:
            ticks += 1
        # The alignment gate aborted the place without releasing; the failure
        # path delivered the detailed phase/gate process to the feedback call.
        assert controller.runner.aborted or controller.runner.failed_reason
        feedback_calls = [
            call for call in scripted.calls if "MOST RECENT SKILL" in _joined_text(call)
        ]
        verify_calls = [
            call for call in scripted.calls if "FINAL verification" in _joined_text(call)
        ]
        reflection_calls = [
            call for call in scripted.calls if "ROUND REFLECTION" in _joined_text(call)
        ]
        assert verify_calls or reflection_calls
        detail = "\n".join(
            _joined_text(call) for call in feedback_calls + verify_calls + reflection_calls
        )
        assert (
            "DETAILED EXECUTION PROCESS" in detail
            or "DETAILED FAILURE EXECUTION PROCESS" in detail
        )
        # Alignment-gate verdicts (the occluded reason) are in the process.
        assert "green cube fully occluded" in detail
        # Phases executed before the abort are part of the report.
        assert "carry" in detail
        # No simulator-only success flag or ground-truth object list leaks
        # into the prompts (the planned target_xyz is planner context, not GT).
        assert "task_success" not in detail
        assert "cube_pos" not in detail
        # Prompt-only learning: no skill_refinement is requested or recorded
        # during execution; the end-of-round reflection is the only place that
        # distils experience into skill_refinements.
        assert "Do NOT distil" in _joined_text(feedback_calls[0])
        assert '"skill_refinement"' not in feedback_calls[0][0]["content"]
        assert '"skill_refinement"' not in verify_calls[0][0]["content"]
        assert controller.skill_refinements
        assert controller.skill_refinements[-1]["skill"] == "place"
        assert "occlusion" in controller.skill_refinements[-1]["trigger"].lower()
        assert controller.skill_refinements[-1]["source"] == "reflection"
        assert any(
            "refined_skill" in item.get("content", "")
            for item in controller.conversation
        )
    finally:
        controller.close()

    # Second scenario: final verdict is LLM-owned (prompt-only evidence).  The
    # VLM receives deterministic step/Watcher/monitor evidence and says
    # aligned; the controller must NOT hard-override it.  (The prompt itself
    # instructs the model to weigh that evidence.)
    scripted_false_positive = ScriptedClient(
        alignment={
            "aligned": False,
            "corrections": {"dx": 0.0, "dy": 0.0, "dz": 0.0},
            "reason": "target top face occluded; place aborted",
            "confidence": 0.4,
            "evidence": "wrist view ambiguous",
        },
        feedback={"success": True, "reason": "cube is held in the images", "steps": []},
        verify={
            "aligned": True,
            "reason": "looks stacked in the close-up view",
            "steps": [],
        },
    )
    controller2 = DemoController(
        "pick_place",
        llm_settings=_settings(),
        use_deepseek=True,
        camera_size=240,
        seed=0,
        max_replans=0,
        llm_client_factory=lambda settings: scripted_false_positive,
    )
    try:
        run2 = controller2.start("pick the cube and place it at the goal")
        ticks = 0
        while controller2.tick(1) and ticks < 4000:
            ticks += 1
        assert controller2.runner.verified_success is True
        assert "DETERMINISTIC FINAL VERIFY OVERRIDE" not in controller2.runner.failed_reason
        assert not any(
            "最终校验裁决" in event.get("message", "")
            for event in controller2.runner.events
        )
        verify_calls2 = [
            call
            for call in scripted_false_positive.calls
            if "FINAL verification" in _joined_text(call)
        ]
        assert verify_calls2
        verify_text2 = _joined_text(verify_calls2[-1])
        assert "DETERMINISTIC EXECUTION EVIDENCE" in verify_text2
        assert "outcome_success=False" in verify_text2
        assert "return aligned=false" in verify_text2
    finally:
        controller2.close()



def _failure_process_sample() -> dict:
    return {
        "failures": [
            {
                "step_index": 1,
                "step": {
                    "type": "place",
                    "params": {"label": "green cube", "camera": "wrist", "pixel": [110, 140]},
                },
                "outcome_reason": "object slipped during slow descent (gripper fully closed)",
                "duration_s": 6.2,
                "chunks_used": 30,
                "phases": [
                    {
                        "skill": "place",
                        "step_index": 1,
                        "phase": "carry",
                        "kind": "move",
                        "t_start": 3.0,
                        "t_end": 5.0,
                        "tcp_start": [0.6, 0.1, 0.2],
                        "tcp_end": [0.67, 0.12, 0.09],
                        "gripper_start": 0.57,
                        "gripper_end": 0.57,
                        "status": "completed",
                    },
                    {
                        "skill": "place",
                        "step_index": 1,
                        "phase": "settle",
                        "kind": "wait",
                        "t_start": 5.0,
                        "t_end": 5.6,
                        "tcp_start": [0.67, 0.12, 0.09],
                        "tcp_end": [0.67, 0.12, 0.09],
                        "gripper_start": 0.57,
                        "gripper_end": 0.90,
                        "status": "completed",
                    },
                ],
                "alignment_gates": [
                    {
                        "step_index": 1,
                        "attempt": 1,
                        "aligned": False,
                        "corrections": [0.0, 0.0, 0.0],
                        "applied": True,
                        "raise": True,
                        "reason": "target occluded by held cube",
                    }
                ],
                "warnings": ["下降过程中物体滑脱（closedness=0.90），保持闭合、不释放并重规划"],
            }
        ],
        "events": [
            {"t": 5.6, "kind": "warn", "message": "下降过程中物体滑脱（closedness=0.90）"},
        ],
    }


def test_failure_process_is_rendered_with_phases_and_gates() -> None:
    text = format_failure_process(_failure_process_sample())
    assert "DETAILED EXECUTION PROCESS" not in text  # helper returns the body
    assert "## Failure #1" in text
    assert "place" in text and "object slipped" in text
    assert "carry" in text and "settle" in text
    assert "0.57 -> 0.9" in text
    assert "aligned=False" in text and "target occluded" in text
    assert "closedness=0.90" in text
    # Never leak hidden state keys through the formatter.
    assert "target_xyz" not in text and "task_success" not in text
    assert format_failure_process(None) == "" and format_failure_process({}) == ""


def test_skill_refinement_is_rendered_for_future_plans() -> None:
    text = format_skill_refinements(
        [
            {
                "skill": "place",
                "trigger": "target occluded at hover",
                "check": "held cube masks the target top face",
                "action": "shift the view horizontally before aligning",
            }
        ]
    )
    assert "[place]" in text and "when:" in text and "do:" in text
    assert format_skill_refinements([]) == ""


def test_feedback_and_reflect_prompts_include_detailed_failure_process() -> None:
    step = type(
        "Step",
        (),
        {"type": "place", "params": {"label": "green cube", "camera": "wrist", "pixel": [110, 140]}},
    )()
    process = _failure_process_sample()
    feedback = build_real_feedback_messages(
        "place the green cube",
        observation=_observation(),
        workspace_min=np.array([-1.0, -1.0, 0.0]),
        workspace_max=np.array([1.0, 1.0, 2.0]),
        last_step=step,
        last_success=None,
        trace=["place -> aborted"],
        failure_process=process,
    )
    ftext = _joined_text(feedback)
    assert "DETAILED EXECUTION PROCESS" in ftext
    assert "object slipped during slow descent" in ftext
    assert "carry" in ftext and "settle" in ftext
    assert "target occluded by held cube" in ftext
    assert "Do NOT distil" in feedback[0]["content"]
    assert '"skill_refinement"' not in feedback[0]["content"]
    assert "task_success" not in ftext and "cube_pos" not in ftext

    reflect = build_real_reflect_messages(
        "place the green cube",
        observation=_observation(),
        workspace_min=np.array([-1.0, -1.0, 0.0]),
        workspace_max=np.array([1.0, 1.0, 2.0]),
        summary="Round 1: failed",
        failure_process=process,
    )
    rtext = _joined_text(reflect)
    assert "DETAILED FAILURE EXECUTION PROCESS" in rtext
    assert "## Failure #1" in rtext
    assert "refined_skill" in reflect[0]["content"]
    assert "task_success" not in rtext


def test_parsers_accept_skill_refinement_and_refined_skill() -> None:
    feedback = parse_real_feedback_response(
        json.dumps(
            {
                "success": False,
                "reason": "slipped during descent",
                "steps": [],
                "skill_refinement": {
                    "skill": "place",
                    "trigger": "closedness jumps to 0.90",
                    "check": "wrist view shows empty gripper",
                    "action": "re-pick before placing again",
                },
            }
        ),
        calibrations=_calibrations(),
        geometry=_geometry(),
        workspace_min=np.array([-1.0, -1.0, 0.0]),
        workspace_max=np.array([1.0, 1.0, 2.0]),
    )
    assert feedback.skill_refinement["skill"] == "place"
    assert feedback.skill_refinement["action"] == "re-pick before placing again"
    assert feedback.to_dict()["skill_refinement"]["trigger"]

    reflection = parse_real_reflection_response(
        json.dumps(
            {
                "outcome": "failure",
                "lesson": "occlusion at hover needs a view change",
                "next_time": "shift horizontally before alignment",
                "refined_skill": {
                    "skill": "place",
                    "trigger": "target occluded at hover",
                    "check": "worst edges hidden",
                    "action": "move 3 cm sideways then re-align",
                },
            }
        )
    )
    assert reflection["refined_skill"]["skill"] == "place"
    assert reflection["refined_skill"]["action"] == "move 3 cm sideways then re-align"


def test_every_round_reflects_and_refines_skill_even_on_success() -> None:
    """Each instruction round (success included) must reflect and distil a
    refined_skill; the next round's plan prompt must carry that rule."""
    from llm_robot.agent.orchestrator import DemoController

    scripted = ScriptedClient(
        reflection={
            "outcome": "success",
            "lesson": "front view located cube; keep offset one cube width",
            "next_time": "same offset next time",
            "skill_tips": {"place": "hover alignment passed first try"},
            "refined_skill": {
                "skill": "place",
                "trigger": "cube on table",
                "check": "wrist view shows cube centred",
                "action": "approach from wrist view and keep 0.05m offset",
            },
            "playbook": {
                "decision": "speed_optimize",
                "recipe": "wrist+front pick, then high-hover placement",
                "active_skills": [
                    {
                        "skill": "place",
                        "trigger": "cube held over target",
                        "check": "held cube centred; closedness 0.5-0.65",
                        "action": "hover high and apply one small correction",
                    }
                ],
                "speed_goal": "fewer replans and alignment corrections",
                "reason": "round 1 succeeded; reuse it and reduce corrections",
            },
            "common_skills": [
                {
                    "skill": "pick",
                    "trigger": "cube visible in wrist and front views",
                    "check": "cube between pads; closedness mid-range",
                    "action": "re-read current cube centre and verify the grasp before lifting",
                    "why_general": "uses only current images and gripper state; works on any arm/gripper",
                }
            ],
            "abstract_principles": [
                {
                    "principle": "on a new arm/gripper first establish fresh grounding and a consistent camera pair, never force the source pair",
                    "why_general": "depends only on current visibility and reprojection consistency",
                }
            ],
            "spatial_memory": [
                {
                    "kind": "grasp",
                    "object": "cube",
                    "target_xyz": [0.45, 0.0, 0.03],
                    "camera": "wrist",
                    "pixel": [50.0, 60.0],
                    "confidence": 0.8,
                    "evidence": "pick confirmed + lift",
                }
            ],
        },
    )
    controller = DemoController(
        "pick_place",
        llm_settings=_settings(),
        use_deepseek=True,
        camera_size=240,
        seed=0,
        llm_client_factory=lambda settings: scripted,
    )
    try:
        for round_index in range(2):
            controller.start("pick the cube and place it at the goal")
            ticks = 0
            while controller.tick(1) and ticks < 4000:
                ticks += 1
            assert controller.runner.metrics()["success"] is True
            reflection_calls = [
                call for call in scripted.calls if "ROUND REFLECTION" in _joined_text(call)
            ]
            assert len(reflection_calls) == round_index + 1
            # The reflection prompt itself now requires a refined_skill on
            # every round, success included.
            assert "MUST produce one refined_skill" in reflection_calls[-1][0]["content"]
            assert "playbook" in reflection_calls[-1][0]["content"]
            assert controller.skill_refinements
            assert controller.skill_refinements[-1]["skill"] == "place"
            assert "0.05m offset" in controller.skill_refinements[-1]["action"]
        # Round 2's plan prompt carries the rule distilled after round 1.
        assert any(
            "Learned skill refinements" in _joined_text(call)
            and "0.05m offset" in _joined_text(call)
            for call in scripted.calls
        )
        assert any("refined_skill" in item.get("content", "") for item in controller.conversation)
        # The LLM's own playbook/convergence decision is stored verbatim; the
        # next plan sees it plus the outcome ledger, never a hardcoded selection.
        assert controller.playbook["decision"] == "speed_optimize"
        assert "high-hover placement" in controller.playbook["recipe"]
        assert controller.common_skills and controller.common_skills[0]["skill"] == "pick"
        assert controller.abstract_principles
        assert "consistent camera pair" in controller.abstract_principles[0]["principle"]
        assert controller.spatial_memory
        assert controller.spatial_memory[0]["kind"] == "grasp"
        assert controller.spatial_memory[0]["target_xyz"] == [0.45, 0.0, 0.03]
        assert any(
            "YOUR LLM-AUTHORED PLAYBOOK" in _joined_text(call)
            and "speed_optimize" in _joined_text(call)
            and "YOUR OUTCOME LEDGER" in _joined_text(call)
            and "PORTABLE COMMON SKILL LIBRARY" in _joined_text(call)
            and "works on any arm/gripper" in _joined_text(call)
            and "ABSTRACT TASK PRINCIPLES" in _joined_text(call)
            and "consistent camera pair" in _joined_text(call)
            and "SPATIAL MEMORY for THIS reset scene/seed" in _joined_text(call)
            and "target_xyz=[0.450, 0.000, 0.030]" in _joined_text(call)
            and "steps=" in _joined_text(call)
            for call in scripted.calls
        )
        assert any("playbook" in item.get("content", "") for item in controller.conversation)
        # Round 2's plan must carry the multi-view frames actually sent in
        # round 1 (start + end) as labelled historical images, after the
        # CURRENT views. No view/object/target is hardcoded by the prompt.
        plan_calls = [
            call
            for call in scripted.calls
            if "Convergence and speed are YOUR decision" in _joined_text(call)
        ]
        assert len(plan_calls) >= 2
        first_images = [
            p for p in _user_parts(plan_calls[0]) if p.get("type") == "image_url"
        ]
        second_images = [
            p for p in _user_parts(plan_calls[1]) if p.get("type") == "image_url"
        ]
        assert len(second_images) == len(first_images) * 3
        second_text = _joined_text(plan_calls[1])
        assert "PREVIOUS ROUND MULTI-VIEW IMAGES from round 1" in second_text
        assert "start of the previous round" in second_text
        assert "end of the previous round" in second_text
        assert "PREVIOUS ROUND camera image:" in second_text
        assert "HISTORICAL CONTEXT ONLY, NOT THE CURRENT STATE" in second_text
        assert controller.previous_round_images["round"] == 2
        assert controller.previous_round_images["start"]
        assert controller.previous_round_images["end"]
        # A retry reset must clear the scene/episode but preserve learned rules.
        saved_refinements = [dict(item) for item in controller.skill_refinements]
        saved_lessons = list(controller.lessons)
        saved_conversation = list(controller.conversation)
        saved_playbook = dict(controller.playbook)
        saved_common = [dict(item) for item in controller.common_skills]
        saved_abstract = [dict(item) for item in controller.abstract_principles]
        saved_spatial = [dict(item) for item in controller.spatial_memory]
        saved_previous_round = controller.previous_round_images["round"]
        saved_turns = controller.turn_count
        controller.reset(keep_memory=True)
        assert controller.skill_refinements == saved_refinements
        assert controller.lessons == saved_lessons
        assert controller.conversation == saved_conversation
        assert controller.playbook == saved_playbook
        assert controller.common_skills == saved_common
        assert controller.abstract_principles == saved_abstract
        assert controller.spatial_memory == saved_spatial
        assert controller.previous_round_images["round"] == saved_previous_round
        assert controller.previous_round_images["start"]
        assert controller.turn_count == saved_turns
        assert controller.runner.plan is None and controller.runner.verified_success is None
        controller.reset(keep_memory=True, seed=123)
        assert controller.previous_round_images == {}
        assert controller.spatial_memory == []
    finally:
        controller.close()


def test_alignment_decision_fields_are_llm_owned() -> None:
    """The LLM returns the explicit action/holding decision; the controller
    executes it without any hardcoded closedness or attempt limits."""
    raised = parse_real_align_response(
        json.dumps(
            {
                "aligned": False,
                "action": "raise",
                "holding": True,
                "raise_dz": 0.05,
                "corrections": {"dx": 0.0, "dy": 0.0, "dz": 0.0},
                "reason": "target occluded at hover",
            }
        )
    )
    assert raised.action == "raise" and raised.holding is True
    assert raised.to_dict()["action"] == "raise"
    assert raised.to_dict()["holding"] is True

    aborted = parse_real_align_response(
        json.dumps(
            {
                "aligned": False,
                "action": "abort",
                "holding": False,
                "reason": "wrist view shows empty fingers",
            }
        )
    )
    assert aborted.action == "abort" and aborted.holding is False

    # aligned=True but the model explicitly says abort -> never release.
    guard = parse_real_align_response(
        json.dumps({"aligned": True, "action": "abort", "holding": False})
    )
    assert guard.aligned is False and guard.action == "abort"

    # Unknown action is ignored; the executor derives it from aligned/corr.
    unknown = parse_real_align_response(json.dumps({"aligned": False, "action": "shrug"}))
    assert unknown.action == ""


def test_llm_raise_then_release_decision_is_executed() -> None:
    """A model-requested raise is honoured and the subsequent release proceeds."""
    from llm_robot.agent.orchestrator import DemoController

    scripted = ScriptedClient(
        alignment=[
            {
                "aligned": False,
                "action": "raise",
                "raise_dz": 0.05,
                "holding": True,
                "corrections": {"dx": 0.0, "dy": 0.0, "dz": 0.0},
                "reason": "target occluded, raise for a clearer view",
                "confidence": 0.5,
                "evidence": "occluded",
            },
            {
                "aligned": True,
                "action": "release",
                "holding": True,
                "corrections": {"dx": 0.0, "dy": 0.0, "dz": 0.0},
                "reason": "aligned after raise",
                "confidence": 0.9,
                "evidence": "edges aligned",
            },
        ]
    )
    controller = DemoController(
        "pick_place",
        llm_settings=_settings(),
        use_deepseek=True,
        camera_size=240,
        seed=0,
        llm_client_factory=lambda settings: scripted,
    )
    try:
        controller.start("pick the cube and place it at the goal")
        ticks = 0
        while controller.tick(1) and ticks < 4000:
            ticks += 1
        assert [h.get("action") for h in controller.runner.alignment_history] == [
            "raise",
            "release",
        ]
        assert controller.runner.alignment_history[0].get("raise") is True
        assert controller.runner.metrics()["success"] is True
    finally:
        controller.close()


def test_llm_abort_decision_keeps_gripper_closed_and_replans() -> None:
    """If the model says holding=false / abort, the executor never releases."""
    from llm_robot.agent.orchestrator import DemoController

    scripted = ScriptedClient(
        alignment={
            "aligned": False,
            "action": "abort",
            "holding": False,
            "corrections": {"dx": 0.0, "dy": 0.0, "dz": 0.0},
            "reason": "gripper empty, cube on the table",
            "confidence": 0.9,
            "evidence": "wrist view empty",
        },
        feedback={"success": True, "reason": "cube held in images", "steps": []},
        verify={"aligned": False, "reason": "cube not placed", "steps": []},
    )
    controller = DemoController(
        "pick_place",
        llm_settings=_settings(),
        use_deepseek=True,
        camera_size=240,
        seed=0,
        max_replans=0,
        llm_client_factory=lambda settings: scripted,
    )
    try:
        controller.start("pick the cube and place it at the goal")
        ticks = 0
        while controller.tick(1) and ticks < 4000:
            ticks += 1
        assert [h.get("action") for h in controller.runner.alignment_history] == ["abort"]
        assert controller.runner.alignment_history[0].get("holding") is False
        # Nothing was released: the place step was aborted before "open".
        assert controller.runner.metrics().get("success") is False
        assert any(
            "不释放" in event["message"] or "abort" in event["message"].lower()
            for event in controller.runner.events
            if event.get("kind") in {"align", "warn"}
        )
    finally:
        controller.close()
