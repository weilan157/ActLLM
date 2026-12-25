"""Record DexSuite demo transitions into a LeRobot v3.0 dataset.

The executor's ``on_transition`` callback is intentionally a pure seam: this
module consumes the pre-step observation and the canonical command, converts
them to the standard dictionary layout, and writes Parquet shards.  Recording
is tabular (state/action) by default; pass a ``multimodal`` store to also save
camera frames, tactile/contact traces and task metadata into the side-car
``multimodal/`` directory (see ``multimodal.py``).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping, Optional

import numpy as np

from .adapter import frame_from_parts
from .multimodal import MultimodalDatasetStore, MultimodalEpisode
from .schema import build_schema
from .validate import ValidationReport, validate_dataset
from .writer import LeRobotDatasetWriter


@dataclass
class TrajectoryRecorder:
    """Accumulate transitions from one controller turn into a writer episode."""

    writer: LeRobotDatasetWriter
    arm_dof: int
    task: str
    frames: list[dict[str, np.ndarray]] = field(default_factory=list)
    multimodal: Optional[MultimodalDatasetStore] = None
    images: Optional[Mapping[str, np.ndarray]] = None
    instruction: str = ""
    robot_config: dict[str, Any] = field(default_factory=dict)
    _episode: Optional[MultimodalEpisode] = None

    def on_transition(self, obs: Any, transition: dict[str, Any]) -> None:
        action = np.asarray(transition["action"], dtype=np.float32).reshape(-1)
        d = int(self.arm_dof)
        if action.size != d + 1:
            raise ValueError(f"canonical action must be {d + 1}-D, got {action.size}")
        q_target = np.asarray(transition["q_target"], dtype=np.float32).reshape(-1)
        frame = frame_from_parts(
            q=obs.q,
            qd=obs.qd,
            q_target=q_target,
            joint_target=action[:d],
            gripper_closedness=float(obs.gripper),
            gripper_target=float(action[d]),
        )
        if self.multimodal is not None:
            if self._episode is None:
                self._episode = MultimodalEpisode(
                    episode_index=int(self.writer.num_episodes),
                    instruction=self.instruction or self.task,
                    task=self.task,
                    robot_config=dict(self.robot_config),
                )
            images = self.images if self.images is not None else getattr(obs, "images", None)
            tactile = getattr(obs, "tactile", None)
            contact = getattr(obs, "contact", None)
            object_pose = getattr(obs, "object_pose", None)
            if object_pose is None and getattr(obs, "targets", None):
                # Use the first target as a stand-in object pose if available.
                first = next(iter(obs.targets.values()), None)
                if first is not None:
                    vec = np.asarray(first, dtype=float).reshape(-1)[:3]
                    if vec.size == 3:
                        object_pose = np.concatenate([vec, [0.0, 0.0, 0.0, 1.0]])
            self._episode.add_frame(
                images=images,
                time_s=float(getattr(obs, "time", len(self.frames) * 0.05)),
                tactile=tactile,
                contact=contact,
                object_pose=object_pose,
            )
        self.frames.append(frame)

    def finish(self, *, task: Optional[str] = None, success: bool = False, failure_reason: str = "") -> int:
        """Flush collected frames as one episode; returns its episode index."""
        if not self.frames:
            raise ValueError("no transitions were recorded; cannot write an empty episode")
        index = self.writer.add_episode(self.frames, task=task or self.task)
        if self.multimodal is not None and self._episode is not None:
            self._episode.episode_index = int(index)
            self._episode.task = task or self.task
            self._episode.success = bool(success)
            self._episode.failure_reason = str(failure_reason)
            self.multimodal.write_episode(self._episode)
            self._episode = None
        self.frames.clear()
        return index


@dataclass
class RecordedDemo:
    """Summary returned by :func:`record_demo_episode`."""

    path: Path
    episode_index: int
    frames: int
    success: bool
    metrics: dict[str, Any]
    validation: Optional[ValidationReport] = None
    plan_source: str = ""
    instruction: str = ""


def record_demo_episode(
    out: str | Path,
    instruction: str,
    *,
    env_name: str = "reach",
    manipulator: str = "franka",
    gripper: str = "robotiq",
    mode: str = "offline",
    model_path: Optional[str] = None,
    camera_size: int = 160,
    seed: int = 0,
    fps: int = 20,
    overwrite: bool = False,
    max_ticks: int = 4000,
    task: Optional[str] = None,
    include_images: bool = False,
    image_cameras: Optional[tuple[str, ...]] = None,
) -> RecordedDemo:
    """Execute one DexSuite instruction and write its trajectory as a v3 episode.

    The environment/agent is constructed lazily (imports PyTorch/DexSuite only
    on demand).  The returned dataset contains canonical ``observation.state``,
    ``observation.q_target`` and absolute ``action`` rows at the simulator's
    control rate (20 Hz by default).  With ``include_images=True``, camera frames
    and episode metadata (instruction, success) are also stored in the
    ``multimodal/`` side-car directory.
    """
    # Lazy imports keep ``import llm_robot.datasets.lerobot`` lightweight.
    from ...agent.orchestrator import DemoController
    from ...config import Settings

    instructions = str(instruction).strip()
    if not instructions:
        raise ValueError("instruction must not be empty")
    task_text = str(task or instructions)

    settings = Settings.load()
    use_deepseek = mode in ("auto", "deepseek") and bool(settings.llm.configured)
    controller = DemoController(
        env_name=env_name,
        llm_settings=settings.llm,
        use_deepseek=use_deepseek,
        manipulator=manipulator,
        gripper=gripper,
        camera_size=camera_size,
        model_path=model_path,
        seed=seed,
    )
    writer: Optional[LeRobotDatasetWriter] = None
    try:
        arm_dof = int(controller.sim.arm_dof)
        robot_type = f"dexsuite_{manipulator}_{gripper}"
        writer = LeRobotDatasetWriter(
            Path(out),
            schema=build_schema(arm_dof, fps=int(fps), robot_type=robot_type, include_q_target=True),
            task=task_text,
            overwrite=bool(overwrite),
        )
        multimodal = None
        if include_images:
            from .multimodal import MultimodalDatasetStore

            multimodal = MultimodalDatasetStore(out, overwrite=False)
        recorder = TrajectoryRecorder(
            writer=writer,
            arm_dof=arm_dof,
            task=task_text,
            multimodal=multimodal,
            instruction=instructions,
            robot_config={"env": env_name, "manipulator": manipulator, "gripper": gripper},
        )
        if include_images:
            # Capture a fresh camera frame on every transition so the side-car
            # holds the visual observation the policy must see.
            camera_names = tuple(image_cameras or getattr(controller.sim, "camera_names", ()) or ())
            original_on_transition = recorder.on_transition

            def _on_transition(obs: Any, transition: dict[str, Any]) -> None:
                try:
                    images = controller.sim.capture_images() if hasattr(controller.sim, "capture_images") else None
                except Exception:
                    images = None
                if camera_names and images:
                    images = {name: frame for name, frame in images.items() if name in camera_names}
                recorder.images = images
                original_on_transition(obs, transition)

            controller.runner.on_transition = _on_transition
        else:
            controller.runner.on_transition = recorder.on_transition
        run = controller.start(instructions)
        for _ in range(max(1, int(max_ticks))):
            if not controller.tick(control_steps=1):
                break
        metrics = dict(controller.runner.metrics())
        num_frames = len(recorder.frames)
        success = bool(metrics.get("success", False))
        failure_reason = str(getattr(controller.runner, "failed_reason", "") or "")
        index = recorder.finish(task=task_text, success=success, failure_reason=failure_reason)
        writer.finalize()
        validation = validate_dataset(out)
        return RecordedDemo(
            path=Path(out),
            episode_index=index,
            frames=num_frames,
            success=success,
            metrics=metrics,
            validation=validation,
            plan_source=str(getattr(run.plan, "source", "")),
            instruction=instructions,
        )
    except Exception:
        if writer is not None:
            try:
                writer.abort()
            except Exception:
                pass
        raise
    finally:
        try:
            controller.close()
        except Exception:
            pass


__all__ = ["TrajectoryRecorder", "RecordedDemo", "record_demo_episode"]
