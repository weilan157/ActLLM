"""Tests for the review-driven architecture improvements.

Covers:
* RobotBackend capability seam + hardware-shaped backend execution;
* perception layer (CameraModel / depth unprojection / fusion / scene graph);
* trajectory-expert naming/registry + hand-policy contract;
* multimodal LeRobot side-car (images/tactile/metadata);
* reproducible experiment ledger and variant comparison.
"""

from __future__ import annotations

import numpy as np
import pytest

pytestmark = pytest.mark.unit


# ---------------------------------------------------------------------------
# Robot backend seam / hardware-shaped backend
# ---------------------------------------------------------------------------
def test_dummy_backend_satisfies_protocol_and_capabilities() -> None:
    from llm_robot.core.robot_backend import (
        BackendCapabilities,
        DummyRealRobotBackend,
        RobotBackend,
    )

    backend = DummyRealRobotBackend(arm_dof=7)
    assert isinstance(backend, RobotBackend)
    caps = backend.capabilities
    assert isinstance(caps, BackendCapabilities)
    assert caps.world_state_source == "perception"
    assert caps.has_object_ground_truth is False
    assert caps.has_support_surface is False
    # Backend must provide the executor-facing contract.
    assert backend.workspace_min.shape == (3,)
    assert backend.joint_low.shape == (7,)
    assert backend.home_q.shape == (7,)
    obs = backend.observe()
    assert obs.q.shape == (7,)
    assert obs.images and "front" in obs.images


def test_release_target_falls_back_to_calibrated_table_on_hardware_backend() -> None:
    from llm_robot.agent.executor import _release_tcp_target
    from llm_robot.core.robot_backend import DummyRealRobotBackend

    backend = DummyRealRobotBackend(arm_dof=7, table_z=0.0)
    tcp, rest = _release_tcp_target(
        backend, "cube", np.array([0.4, 0.1, 0.02]), np.array([0.01, 0.0])
    )
    # No held-object offset -> TCP == rest; height = table + half height + 2mm.
    np.testing.assert_allclose(tcp, [0.41, 0.1, 0.027], atol=1e-6)
    np.testing.assert_allclose(rest, [0.41, 0.1, 0.027], atol=1e-6)


def test_controller_runs_move_on_hardware_shaped_backend() -> None:
    from llm_robot.agent.orchestrator import DemoController, DemoRun
    from llm_robot.agent.schemas import DemoPlan, DemoPlanStep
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
        plan = DemoPlan(
            text="move",
            steps=[DemoPlanStep(type="move", params={"x": 0.4, "y": 0.1, "z": 0.3})],
            source="rules",
        )
        controller.runner.plan = plan
        controller.run = DemoRun(instruction="move", plan=plan)
        for _ in range(400):
            if not controller.tick(1):
                break
        outcomes = [(item.type, item.success) for item in controller.runner.step_outcomes]
        assert outcomes == [("move", True)]
        np.testing.assert_allclose(backend.tcp_position(), [0.4, 0.1, 0.3], atol=1e-6)
    finally:
        controller.close()


# ---------------------------------------------------------------------------
# Perception layer
# ---------------------------------------------------------------------------
def test_camera_depth_unprojection_and_uncertainty() -> None:
    from llm_robot.perception import CameraModel

    k = np.array([[200.0, 0.0, 120.0], [0.0, 200.0, 120.0], [0.0, 0.0, 1.0]])
    e = np.eye(4)
    e[2, 3] = 1.0  # camera 1 m above the origin looking down
    camera = CameraModel("front", 240, 240, k, e)
    point = camera.unproject([120, 120], depth_m=1.0)
    assert point.source == "depth"
    np.testing.assert_allclose(point.point, [0.0, 0.0, 0.0], atol=1e-9)
    assert 0.0 < point.uncertainty_m < 0.2
    plane = camera.unproject([120, 120], plane_z=0.0)
    assert plane.source == "plane"
    np.testing.assert_allclose(plane.point, [0.0, 0.0, 0.0], atol=1e-9)
    ray = camera.unproject([120, 120])
    assert ray.source == "ray" and np.isinf(ray.uncertainty_m)


def test_camera_manager_ground_pixel_prefers_depth_then_plane() -> None:
    from llm_robot.perception import CameraManager, CameraModel

    k = np.array([[200.0, 0.0, 120.0], [0.0, 200.0, 120.0], [0.0, 0.0, 1.0]])
    e = np.eye(4)
    e[2, 3] = 1.0
    manager = CameraManager({"front": CameraModel("front", 240, 240, k, e)})
    depth = np.full((240, 240), 0.5)
    res = manager.ground_pixel("front", [120, 120], depth_image=depth, plane_z=0.0)
    assert res.source == "depth"
    # Pixel 120,120 is the principal ray: origin (0,0,1) + 0.5 * (0,0,-1) = z 0.5? The camera
    # extrinsics here place the camera at (0,0,-1) looking along +z, so depth 0.5 lands at
    # z = -0.5; the important contract is that depth is preferred over plane_z.
    np.testing.assert_allclose(res.point, [0.0, 0.0, -0.5], atol=1e-9)
    res2 = manager.ground_pixel("front", [120, 120], plane_z=0.0)
    assert res2.source == "plane"


def test_depth_fusion_and_scene_graph() -> None:
    from llm_robot.perception import (
        ObjectState,
        PoseSE3,
        SceneGraph,
        fuse_points,
    )

    cloud_a = np.array([[0.0, 0.0, 0.0], [0.001, 0.0, 0.0]])
    cloud_b = np.array([[0.002, 0.0, 0.0], [1.0, 1.0, 1.0]])
    fused = fuse_points([cloud_a, cloud_b], voxel_size=0.01)
    assert fused.shape == (2, 3)

    cube = ObjectState(
        "cube", "cube", PoseSE3.from_xyzw([0.4, 0.0, 0.025], [0, 0, 0, 1]),
        dimensions=[0.05, 0.05, 0.05],
    )
    top = ObjectState(
        "top", "cube", PoseSE3.from_xyzw([0.4, 0.0, 0.075], [0, 0, 0, 1]),
        dimensions=[0.05, 0.05, 0.05],
    )
    graph = SceneGraph([cube, top])
    assert graph.nearest([0.4, 0.0, 0.0]) is cube
    relations = {(e.source, e.target, e.relation) for e in graph.relations()}
    assert ("top", "cube", "on_top_of") in relations


# ---------------------------------------------------------------------------
# Trajectory expert naming / registry / hand policy
# ---------------------------------------------------------------------------
def test_trajectory_expert_reports_residual_and_registry_lists_it() -> None:
    from llm_robot.models.policy_registry import default_policy_registry
    from llm_robot.models.trajectory_expert import build_trajectory_expert

    expert = build_trajectory_expert("joint_residual_deterministic")
    chunk = expert.sample(np.zeros(3), np.zeros(3), np.full(3, 0.1))
    assert chunk.positions.shape == (10, 3)
    assert chunk.metadata["expert"] == "joint_residual_deterministic"
    assert "position_error_rad" in chunk.metadata
    flow = expert.sample(np.zeros(3), np.zeros(3), np.full(3, 0.1), stochastic=True)
    assert flow.metadata["expert"] == "joint_residual_flow"

    registry = default_policy_registry()
    names = registry.names(role="arm_trajectory")
    assert "joint_residual_deterministic" in names and "joint_residual_flow" in names


def test_pinch_grasp_policy_handles_contact_and_slip() -> None:
    from llm_robot.models.hand_policy import HandObservation, PinchGraspPolicy

    policy = PinchGraspPolicy([0.0, 0.0], [1.0, 1.0], closing_rate=0.5)
    close = policy.observe(HandObservation([0.2, 0.2], [0.0, 0.0], [0.0, 0.0]))
    assert close.phase == "closing"
    assert np.allclose(close.positions[0], [0.7, 0.7])
    hold = policy.observe(HandObservation([0.2, 0.2], [0.0, 0.0], [0.0, 1.0]))
    assert hold.phase == "holding" and hold.grasp_force is not None
    slip = policy.observe(HandObservation([0.2, 0.2], [0.0, 0.0], [0.0, 0.0]))
    assert slip.phase == "slipping"


# ---------------------------------------------------------------------------
# Multimodal LeRobot side-car
# ---------------------------------------------------------------------------
def test_multimodal_store_roundtrip_and_validation(tmp_path) -> None:
    from llm_robot.datasets.lerobot import (
        LeRobotDatasetWriter,
        MultimodalDatasetStore,
        MultimodalEpisode,
        TrajectoryRecorder,
        validate_dataset,
    )

    root = tmp_path / "ds"
    writer = LeRobotDatasetWriter(root, arm_dof=3, task="pick cube")
    store = MultimodalDatasetStore(root)
    recorder = TrajectoryRecorder(
        writer=writer,
        arm_dof=3,
        task="pick cube",
        multimodal=store,
        instruction="pick cube",
    )
    from types import SimpleNamespace

    for i in range(2):
        obs = SimpleNamespace(
            q=np.zeros(3), qd=np.zeros(3), gripper=0.1 * i,
            images={"front": np.full((4, 4, 3), i * 50, dtype=np.uint8)},
            time=0.05 * i,
        )
        recorder.on_transition(obs, {"action": np.zeros(4), "q_target": np.zeros(3)})
    recorder.finish(success=True)
    writer.finalize()

    assert validate_dataset(root).ok
    assert store.list_episodes() == [0]
    meta = store.episode_metadata(0)
    assert meta["instruction"] == "pick cube" and meta["success"] is True
    assert meta["cameras"] == ["front"] and meta["frame_count"] == 2
    assert len(meta["frame_files"]["front"]) == 2
    for rel in meta["frame_files"]["front"]:
        assert (root / rel).exists()
    assert store.validate() == []


def test_multimodal_episode_metadata_and_tactile(tmp_path) -> None:
    from llm_robot.datasets.lerobot import MultimodalDatasetStore, MultimodalEpisode

    store = MultimodalDatasetStore(tmp_path / "ds")
    episode = MultimodalEpisode(0, "grasp", "grasp")
    for i in range(3):
        episode.add_frame(
            images={"wrist": np.zeros((2, 2, 3), dtype=np.uint8)},
            tactile=[0.1 * i, 0.2],
            contact=[i >= 1, 0],
        )
    store.write_episode(episode)
    tactile = store.load_tactile(0)
    assert tactile is not None and tactile.shape == (3, 2)
    assert store.validate() == []


# ---------------------------------------------------------------------------
# Experiment ledger / fair comparison
# ---------------------------------------------------------------------------
def test_experiment_records_and_variant_comparison(tmp_path) -> None:
    from llm_robot.benchmarks import (
        ExperimentRecord,
        chunk_consistency,
        compare_variants,
        new_experiment,
    )

    records = []
    for variant, success in (("flow_matching", True), ("flow_matching", True), ("act", False)):
        rec = new_experiment(
            "pick cube and place at goal",
            env_name="pick_place",
            manipulator="franka",
            gripper="robotiq",
            task_id="pick_place",
            model_variant=variant,
            seed=0,
        )
        rec.success = success
        rec.failure_reason = "" if success else "grasp slipped"
        rec.inference_latency_ms = 2.0 if variant == "flow_matching" else 1.0
        rec.save(tmp_path / f"{rec.experiment_id}.json")
        loaded = ExperimentRecord.load(tmp_path / f"{rec.experiment_id}.json")
        assert loaded.experiment_id == rec.experiment_id
        records.append(loaded)
    table = compare_variants(records)
    flow = table["variants"]["flow_matching"]
    act = table["variants"]["act"]
    assert flow["success_rate"] == 1.0 and act["success_rate"] == 0.0
    assert act["failure_reasons"] == {"grasp slipped": 1}
    assert table["ranking_by_success_rate"][0] == "flow_matching"
    assert chunk_consistency(np.zeros((3, 2)), np.zeros((3, 2))) == pytest.approx(1.0)
