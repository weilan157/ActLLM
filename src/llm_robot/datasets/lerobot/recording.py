"""Record DexSuite demo transitions into a LeRobot v3.0 dataset.

The executor's ``on_transition`` callback is intentionally a pure seam: this
module consumes the pre-step observation and the canonical command, converts
them to the standard dictionary layout, and writes Parquet shards.  Recording
is tabular (state/action) only; no camera/video encoding is attempted.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional

import numpy as np

from .adapter import frame_from_parts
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
        self.frames.append(frame)

    def finish(self, *, task: Optional[str] = None) -> int:
        """Flush collected frames as one episode; returns its episode index."""
        if not self.frames:
            raise ValueError("no transitions were recorded; cannot write an empty episode")
        index = self.writer.add_episode(self.frames, task=task or self.task)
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
) -> RecordedDemo:
    """Execute one DexSuite instruction and write its trajectory as a v3 episode.

    The environment/agent is constructed lazily (imports PyTorch/DexSuite only
    on demand).  The returned dataset contains canonical ``observation.state``,
    ``observation.q_target`` and absolute ``action`` rows at the simulator's
    control rate (20 Hz by default); images/video are intentionally not written.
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
        recorder = TrajectoryRecorder(writer=writer, arm_dof=arm_dof, task=task_text)
        controller.runner.on_transition = recorder.on_transition
        run = controller.start(instructions)
        for _ in range(max(1, int(max_ticks))):
            if not controller.tick(control_steps=1):
                break
        metrics = dict(controller.runner.metrics())
        num_frames = len(recorder.frames)
        index = recorder.finish(task=task_text)
        writer.finalize()
        validation = validate_dataset(out)
        return RecordedDemo(
            path=Path(out),
            episode_index=index,
            frames=num_frames,
            success=bool(metrics.get("success", False)),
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
