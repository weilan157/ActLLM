"""Motion policy abstraction (LLM + IK default) and depth-map support.

Covers:
* the three ``ExecutionMode`` values and the mode resolver (explicit expert /
  env override / explicit value);
* ``LlmMotionPolicy``: relative TCP pose and absolute base pose proposals are
  converted to a Cartesian target -> IK -> interpolated chunk; a proposal is
  clamped to ``max_step_m``; a missing/failing proposer falls back to the
  deterministic interpolation;
* ``ExpertMotionPolicy`` wraps an action expert; ``HybridMotionPolicy`` keeps
  the LLM target as the settled pose with a bounded expert residual;
* depth-aware pixel grounding: ``unproject_pixel_with_depth`` beats the planar
  assumption when a depth map is present, and ``validate_real_steps`` accepts
  depth maps to ground a pixel;
* ``RobotObservation`` accepts metric depth maps and reports them in state.
"""

from __future__ import annotations

import numpy as np
import pytest

from llm_robot.motion_policy import (
    ExecutionMode,
    build_motion_policy,
    default_execution_mode,
    resolve_execution_mode,
)
from llm_robot.motion_policy.base import (
    MotionCommand,
    interpolate_joint_chunk,
    yaw_of_quat_wxyz,
)

pytestmark = pytest.mark.unit


class _FakeSim:
    """Trivial backend: IK maps the target directly to a 3-vector."""

    workspace_min = np.array([-1.0, -1.0, 0.0])
    workspace_max = np.array([1.0, 1.0, 1.0])
    joint_low = np.full(3, -2.6)
    joint_high = np.full(3, 2.6)

    def __init__(self, tcp=(0.3, 0.0, 0.3), quat=(0.0, 0.0, 0.0, 1.0)):
        self._tcp = np.asarray(tcp, dtype=float)
        self._quat = np.asarray(quat, dtype=float)

    def tcp_position(self):
        return self._tcp.copy()

    def tcp_quat(self):
        return self._quat.copy()

    def solve_ik(self, target, q_init=None):
        return np.asarray(target, dtype=float).reshape(3)


# ---------------------------------------------------------------------------
# execution modes
# ---------------------------------------------------------------------------
def test_execution_mode_parse_and_env_resolution(monkeypatch) -> None:
    assert ExecutionMode.parse("llm_ik") is ExecutionMode.LLM_IK
    assert ExecutionMode.parse("hybrid") is ExecutionMode.HYBRID
    assert ExecutionMode.parse("expert") is ExecutionMode.EXPERT
    with pytest.raises(ValueError):
        ExecutionMode.parse("bogus")

    monkeypatch.delenv("LLM_ROBOT_EXECUTION_MODE", raising=False)
    # No explicit mode and no expert -> default llm_ik.
    assert resolve_execution_mode(None, expert=None) is ExecutionMode.LLM_IK
    # An explicit expert keeps the expert path.
    assert resolve_execution_mode(None, expert=object()) is ExecutionMode.EXPERT
    # Env override wins over the default and the expert hint.
    monkeypatch.setenv("LLM_ROBOT_EXECUTION_MODE", "expert")
    assert resolve_execution_mode(None, expert=None) is ExecutionMode.EXPERT
    monkeypatch.setenv("LLM_ROBOT_EXECUTION_MODE", "nonsense")
    assert default_execution_mode() is ExecutionMode.LLM_IK


def test_build_motion_policy_modes() -> None:
    llm = build_motion_policy(ExecutionMode.LLM_IK, sim=_FakeSim())
    assert type(llm).__name__ == "LlmMotionPolicy"
    expert = object()
    built_expert = build_motion_policy(ExecutionMode.EXPERT, expert=expert)
    assert type(built_expert).__name__ == "ExpertMotionPolicy"
    hybrid = build_motion_policy(ExecutionMode.HYBRID, expert=expert, sim=_FakeSim())
    assert type(hybrid).__name__ == "HybridMotionPolicy"
    with pytest.raises(ValueError):
        build_motion_policy(ExecutionMode.EXPERT, expert=None)


# ---------------------------------------------------------------------------
# LlmMotionPolicy: relative TCP pose / absolute base pose -> IK chunk
# ---------------------------------------------------------------------------
def test_llm_policy_relative_tcp_pose_is_converted_to_a_cartesian_target() -> None:
    from llm_robot.motion_policy import LlmMotionPolicy

    def proposer(context):
        assert context["skill"] == "place_on"
        return {
            "skill": "place_on",
            "reference_frame": "tcp",
            "motion": {
                "type": "relative_pose",
                "translation_m": [0.0, 0.0, -0.02],
                "rotation_rpy_rad": [0.0, 0.0, 0.0],
            },
            "gripper": {"command": "hold"},
            "termination": {"condition": "contact_or_target_reached"},
        }

    policy = LlmMotionPolicy(propose_fn=proposer, sim=_FakeSim(), dt=0.05, horizon=10)
    chunk = policy.propose(
        np.zeros(3), np.zeros(3), np.zeros(3), skill="place_on"
    )
    # 3 cm above the base (tcp z=0.3), lowering 2 cm -> 0.28.
    np.testing.assert_allclose(chunk.positions[-1], [0.3, 0.0, 0.28], atol=1e-9)
    assert chunk.metadata["proposal_applied"] is True
    assert chunk.metadata["policy"] == "llm_ik"
    assert chunk.metadata["command"]["frame"] == "tcp"
    np.testing.assert_allclose(
        chunk.positions, interpolate_joint_chunk(np.zeros(3), chunk.positions[-1], 10)
    )


def test_llm_policy_absolute_base_target_and_step_clamping() -> None:
    from llm_robot.motion_policy import LlmMotionPolicy

    def proposer(ctx):
        return {"motion": {"target_xyz": [0.4, 0.1, 0.5]}}

    policy = LlmMotionPolicy(propose_fn=proposer, sim=_FakeSim())
    chunk = policy.propose(np.zeros(3), np.zeros(3), np.zeros(3))
    np.testing.assert_allclose(chunk.positions[-1], [0.4, 0.1, 0.5], atol=1e-9)

    # A huge relative jump is clamped to max_step_m (norm), never a big jump.
    def big_proposer(ctx):
        return {"motion": {"translation_m": [0.5, 0.0, 0.0]}}

    clamped = LlmMotionPolicy(propose_fn=big_proposer, sim=_FakeSim(), max_step_m=0.02)
    out = clamped.propose(np.zeros(3), np.zeros(3), np.zeros(3))
    np.testing.assert_allclose(out.positions[-1], [0.32, 0.0, 0.3], atol=1e-9)


def test_llm_policy_falls_back_when_proposer_fails_or_returns_none() -> None:
    from llm_robot.motion_policy import LlmMotionPolicy

    target = np.array([0.1, 0.2, 0.3])

    def boom(ctx):
        raise RuntimeError("api timeout")

    policy = LlmMotionPolicy(propose_fn=boom, sim=_FakeSim())
    chunk = policy.propose(np.zeros(3), np.zeros(3), target)
    np.testing.assert_allclose(chunk.positions[-1], target, atol=1e-9)
    assert chunk.metadata["proposal_applied"] is False
    # The failure was recorded (no silent swallow).
    assert policy.proposals and "error" in policy.proposals[-1]

    empty = LlmMotionPolicy(propose_fn=lambda ctx: None, sim=_FakeSim())
    out = empty.propose(np.zeros(3), np.zeros(3), target)
    np.testing.assert_allclose(out.positions[-1], target, atol=1e-9)


def test_llm_policy_uses_tcp_orientation_for_tcp_frame_delta() -> None:
    from llm_robot.motion_policy import LlmMotionPolicy

    # WXYZ convention: (w=0, z=1) is a 180-degree yaw about z, so +x in the
    # TCP frame becomes -x in the base frame.
    quat = np.array([0.0, 0.0, 0.0, 1.0])
    assert abs(abs(yaw_of_quat_wxyz(quat)) - np.pi) < 1e-6

    def proposer(ctx):
        return {"reference_frame": "tcp", "motion": {"translation_m": [0.01, 0.0, 0.0]}}

    policy = LlmMotionPolicy(propose_fn=proposer, sim=_FakeSim(tcp=(0.3, 0.0, 0.3), quat=quat))
    chunk = policy.propose(np.zeros(3), np.zeros(3), np.zeros(3))
    # +x in the TCP frame (rotated 180 deg) -> -x in the base frame.
    np.testing.assert_allclose(chunk.positions[-1], [0.29, 0.0, 0.3], atol=1e-9)


# ---------------------------------------------------------------------------
# Expert / Hybrid wrappers
# ---------------------------------------------------------------------------
class _FixedExpert:
    """Predicts a constant residual (0.01 per joint) over the target chunk."""

    def sample(self, q, qd, q_target, **kwargs):
        from llm_robot.models.action_types import ActionChunk

        horizon = 10
        base = interpolate_joint_chunk(q, q_target, horizon)
        return ActionChunk(positions=base + 0.01, dt=0.05, metadata={"expert": "fixed"})


def test_expert_and_hybrid_policies() -> None:
    from llm_robot.motion_policy import ExpertMotionPolicy, HybridMotionPolicy

    q = np.zeros(3)
    target = np.array([0.1, 0.0, 0.0])
    expert_chunk = ExpertMotionPolicy(expert=_FixedExpert()).propose(
        q, q, target, skill="reach"
    )
    assert expert_chunk.positions.shape == (10, 3)
    assert expert_chunk.metadata["policy"] == "expert"

    def proposer(ctx):
        return {"motion": {"target_xyz": [0.2, 0.0, 0.0]}}

    hybrid = HybridMotionPolicy(
        propose_fn=proposer, expert=_FixedExpert(), sim=_FakeSim(), residual_scale=0.5
    )
    chunk = hybrid.propose(q, q, target, skill="reach")
    # Settled pose stays on the LLM target (anchor), residual only shapes the
    # trajectory.
    np.testing.assert_allclose(chunk.positions[-1], [0.2, 0.0, 0.0], atol=1e-9)
    assert chunk.metadata["policy"] == "hybrid"
    assert chunk.metadata["residual_scale"] == pytest.approx(0.5)
    # Interior rows differ from the pure interpolation by the bounded residual.
    pure = interpolate_joint_chunk(q, np.array([0.2, 0.0, 0.0]), 10)
    assert float(np.abs(chunk.positions[:-1] - pure[:-1]).max()) > 1e-6
    assert float(np.abs(chunk.positions[:-1] - pure[:-1]).max()) <= 0.005 + 1e-9


# ---------------------------------------------------------------------------
# Depth: unprojection + grounding + observation contract
# ---------------------------------------------------------------------------
def _calibration():
    from llm_robot.core.real_robot import CameraCalibration

    k = np.array([[120.0, 0.0, 120.0], [0.0, 120.0, 120.0], [0.0, 0.0, 1.0]])
    # Camera at the origin looking along +z.
    return CameraCalibration("front", 240, 240, k, np.eye(4))


def test_depth_unprojection_differs_from_plane_and_is_used_when_available() -> None:
    from llm_robot.agent.depth_grounding import (
        depth_at_pixel,
        unproject_pixel_with_depth,
    )

    calibration = _calibration()
    # A point 0.75 m in front, far above the calibrated table plane (0.5 m).
    true_point = np.array([0.1, 0.1, 0.75])
    u, v = calibration.project(true_point)
    depth = np.full((240, 240), 0.75, dtype=np.float32)
    assert depth_at_pixel(depth, [u, v]) == pytest.approx(0.75, abs=1e-6)
    recovered = unproject_pixel_with_depth(calibration, [u, v], depth)
    np.testing.assert_allclose(recovered, true_point, atol=1e-6)
    # The planar assumption gives a different (wrong) Z.
    planar = calibration.unproject_to_plane([u, v], 0.5)
    assert planar[2] == pytest.approx(0.5)
    assert abs(float(planar[2] - recovered[2])) > 0.2


def test_depth_grounding_in_validate_real_steps() -> None:
    from llm_robot.agent.real_parser import validate_real_steps
    from llm_robot.core.real_robot import RobotGeometry

    calibration = _calibration()
    geometry = RobotGeometry(table_z=0.0, pick_center_height=0.025, place_height=0.0)
    point = np.array([0.1, 0.05, 0.75])
    u, v = calibration.project(point)
    steps = [
        {
            "type": "pick",
            "params": {"label": "cube", "camera": "front", "pixel": [u, v]},
        }
    ]
    kwargs = dict(
        calibrations={"front": calibration},
        geometry=geometry,
        workspace_min=np.array([-1.0, -1.0, 0.0]),
        workspace_max=np.array([1.0, 1.0, 2.0]),
    )
    planar = validate_real_steps(steps, **kwargs)
    planar_xyz = np.asarray(planar[0].params["target_xyz"], dtype=float)
    assert planar_xyz[2] == pytest.approx(0.025, abs=1e-6)

    # A flat depth map has no depth discontinuity, so there is no foreground
    # blob to refine: the grounded target must equal the planar result.
    flat = validate_real_steps(
        steps, depth_images={"front": np.full((240, 240), 0.75, dtype=np.float32)}, **kwargs
    )
    flat_xyz = np.asarray(flat[0].params["target_xyz"], dtype=float)
    assert float(np.linalg.norm(flat_xyz - planar_xyz)) < 1e-9

    # A depth jump around the object (a raised cube on a deeper table) gives a
    # foreground blob whose centroid pixel is re-projected onto the pick
    # plane.  Depth is used to refine the *pixel*, not to replace the
    # ray-plane intersection (re-using the surface depth's XY shifts the
    # grasp point outwards along the ray - the empty-air pick bug).
    depth = np.full((240, 240), 1.5, dtype=np.float32)
    h, w = depth.shape
    row, col = int(round(v)), int(round(u))
    depth[row - 6 : row + 7, col - 6 : col + 7] = 0.75
    refined = validate_real_steps(steps, depth_images={"front": depth}, **kwargs)
    refined_xyz = np.asarray(refined[0].params["target_xyz"], dtype=float)
    assert refined_xyz[0] == pytest.approx(planar_xyz[0], abs=0.01)
    assert refined_xyz[1] == pytest.approx(planar_xyz[1], abs=0.01)
    assert refined_xyz[2] == pytest.approx(0.025, abs=1e-6)


def test_robot_observation_carries_metric_depth_and_reports_it() -> None:
    from llm_robot.core.real_robot import RobotObservation

    depth = np.full((16, 16), 0.5, dtype=np.float32)
    obs = RobotObservation(
        images={"front": np.zeros((16, 16, 3), dtype=np.uint8)},
        q=np.zeros(7),
        qd=np.zeros(7),
        gripper=0.0,
        tcp=np.zeros(3),
        depth_images={"front": depth},
    )
    assert obs.depth_images["front"].shape == (16, 16)
    state = obs.state_dict()
    assert state["depth_cameras"]["front"]["width"] == 16
    assert state["depth_cameras"]["front"]["max_m"] == pytest.approx(0.5)
    # The oracle-field guard still holds with depth attached.
    obs.assert_no_oracle_fields()


def test_robot_observation_rejects_malformed_depth() -> None:
    from llm_robot.core.real_robot import RobotObservation, RealRobotObservationError

    with pytest.raises(RealRobotObservationError):
        RobotObservation(
            images={"front": np.zeros((16, 16, 3), dtype=np.uint8)},
            q=np.zeros(7),
            qd=np.zeros(7),
            gripper=0.0,
            tcp=np.zeros(3),
            depth_images={"front": np.zeros((16,), dtype=np.float32)},
        )


def test_depth_text_is_reported_in_prompt_state() -> None:
    from llm_robot.agent.real_prompts import build_real_plan_messages
    from llm_robot.core.real_robot import (
        CameraCalibration,
        RobotGeometry,
        RobotObservation,
    )

    calibration = _calibration()
    observation = RobotObservation(
        images={"front": np.zeros((16, 16, 3), dtype=np.uint8)},
        q=np.zeros(7),
        qd=np.zeros(7),
        gripper=0.0,
        tcp=np.zeros(3),
        depth_images={"front": np.full((16, 16), 0.5, dtype=np.float32)},
    )
    messages = build_real_plan_messages(
        "pick the cube",
        observation=observation,
        workspace_min=np.array([-1.0, -1.0, 0.0]),
        workspace_max=np.array([1.0, 1.0, 2.0]),
    )
    text = "\n".join(
        str(part.get("text", ""))
        for part in messages[-1]["content"]
        if isinstance(part, dict)
    )
    assert "metric depth maps" in text
    assert "front" in text
    assert "0.500" in text
