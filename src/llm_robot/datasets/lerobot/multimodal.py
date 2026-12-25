"""Multimodal episode recording: images, tactile data and metadata along with
the canonical state/action rows.

The core LeRobot v3 writer stores numeric 1-D feature columns only.  For a
vision-conditioned policy (System-1 seeing what System-2 sees) an episode must
also carry camera frames, tactile/contact traces, object pose and task
metadata.  This module keeps the numeric canonical rows in the standard
``LeRobotDatasetWriter`` (so existing readers/validation still work) and adds
a side-car ``multimodal/`` directory with:

* ``multimodal/frames/<camera>/000000.png ...`` — PNG-encoded RGB frames
  (one file per sampled frame, deterministic zero-padded names);
* ``multimodal/tactile/episode_XXXX.npy`` — ``(T, N)`` tactile/contact array;
* ``multimodal/episode_XXXX.json`` — per-episode metadata (instruction,
  task, success/failure reason, robot config, timestamps, frame index map);
* ``multimodal/manifest.json`` — aggregate index of recorded episodes.

This is deliberately a small, dependency-light format (Pillow + NumPy) that
can be converted to the full LeRobot video shards later; it makes the dataset
tests and training experiments possible today.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping, Optional, Sequence

import numpy as np

from .schema import FeatureSpec, build_schema

try:  # Pillow is a project dependency; keep a clear error if absent.
    from PIL import Image
except Exception:  # pragma: no cover - optional at import time
    Image = None  # type: ignore[assignment]


MULTIMODAL_DIR = "multimodal"
MANIFEST_NAME = "manifest.json"


class MultimodalStoreError(ValueError):
    """Raised for malformed multimodal recordings."""


@dataclass
class MultimodalEpisode:
    """One episode's multimodal payload (not yet flushed)."""

    episode_index: int
    instruction: str
    task: str
    success: bool = False
    failure_reason: str = ""
    robot_config: dict[str, Any] = field(default_factory=dict)
    frames: dict[str, list[np.ndarray]] = field(default_factory=dict)  # camera -> list of HxWx3 uint8
    frame_times: list[float] = field(default_factory=list)
    tactile: list[np.ndarray] = field(default_factory=list)  # list of (N,) per frame
    contact: list[np.ndarray] = field(default_factory=list)  # list of (N,) bool/float
    object_pose: list[np.ndarray] = field(default_factory=list)  # list of 7-vectors
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if int(self.episode_index) < 0:
            raise MultimodalStoreError("episode_index must be >= 0")
        if not str(self.instruction).strip():
            raise MultimodalStoreError("instruction must not be empty")
        self.episode_index = int(self.episode_index)

    @property
    def frame_count(self) -> int:
        if self.frames:
            return max(len(v) for v in self.frames.values())
        return len(self.frame_times)

    def add_frame(
        self,
        *,
        images: Optional[Mapping[str, np.ndarray]] = None,
        time_s: Optional[float] = None,
        tactile: Optional[Sequence[float]] = None,
        contact: Optional[Sequence[float]] = None,
        object_pose: Optional[Sequence[float]] = None,
    ) -> None:
        for name, frame in (images or {}).items():
            arr = np.asarray(frame)
            if arr.ndim != 3 or arr.shape[2] != 3:
                raise MultimodalStoreError(
                    f"camera {name!r} image must be HxWx3 RGB, got shape {arr.shape}"
                )
            if arr.dtype != np.uint8:
                arr = np.clip(arr, 0, 255).astype(np.uint8)
            self.frames.setdefault(str(name), []).append(np.ascontiguousarray(arr))
        self.frame_times.append(float(time_s) if time_s is not None else float(len(self.frame_times)) * 0.05)
        if tactile is not None:
            self.tactile.append(np.asarray(tactile, dtype=float).reshape(-1))
        if contact is not None:
            self.contact.append((np.asarray(contact, dtype=float).reshape(-1) > 0.5).astype(np.float32))
        if object_pose is not None:
            pose = np.asarray(object_pose, dtype=float).reshape(-1)
            if pose.size != 7:
                raise MultimodalStoreError("object_pose must be a 7-vector [x,y,z,qx,qy,qz,qw]")
            self.object_pose.append(pose)

    def to_metadata(self) -> dict[str, Any]:
        return {
            "episode_index": int(self.episode_index),
            "instruction": self.instruction,
            "task": self.task,
            "success": bool(self.success),
            "failure_reason": self.failure_reason,
            "robot_config": dict(self.robot_config),
            "frame_count": int(self.frame_count),
            "cameras": sorted(self.frames),
            "frame_times": [float(t) for t in self.frame_times],
            "has_tactile": bool(self.tactile),
            "tactile_dim": int(self.tactile[0].size) if self.tactile else 0,
            "has_contact": bool(self.contact),
            "has_object_pose": bool(self.object_pose),
            "metadata": dict(self.metadata),
        }


class MultimodalDatasetStore:
    """Side-car store for camera frames, tactile traces and episode metadata."""

    def __init__(self, root: str | Path, *, overwrite: bool = False) -> None:
        self.root = Path(root)
        if self.root.exists() and overwrite:
            import shutil

            shutil.rmtree(self.root)
        self.multimodal_dir = self.root / MULTIMODAL_DIR
        self.multimodal_dir.mkdir(parents=True, exist_ok=True)
        self._manifest_path = self.multimodal_dir / MANIFEST_NAME
        self._episodes: list[int] = []
        self._load_manifest()

    def _load_manifest(self) -> None:
        if not self._manifest_path.exists():
            return
        try:
            data = json.loads(self._manifest_path.read_text(encoding="utf-8"))
        except Exception as exc:
            raise MultimodalStoreError(f"corrupt manifest: {exc}") from exc
        if isinstance(data, dict) and isinstance(data.get("episodes"), list):
            self._episodes = [int(v) for v in data["episodes"]]

    def _save_manifest(self) -> None:
        payload = {
            "format": "actllm-multimodal-v1",
            "episodes": sorted(set(self._episodes)),
        }
        self._manifest_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    def discard(self) -> None:
        """Remove everything written by this store (used when a recording aborts)."""
        import shutil

        if self.multimodal_dir.exists():
            shutil.rmtree(self.multimodal_dir)
        self._episodes = []

    def write_episode(self, episode: MultimodalEpisode) -> Path:
        if Image is None:  # pragma: no cover
            raise MultimodalStoreError("Pillow is required to store camera frames")
        ep_id = int(episode.episode_index)
        frames_dir = self.multimodal_dir / "frames"
        frame_index: dict[str, list[str]] = {}
        for camera, frames in episode.frames.items():
            cam_dir = frames_dir / camera
            cam_dir.mkdir(parents=True, exist_ok=True)
            names: list[str] = []
            for index, frame in enumerate(frames):
                name = f"ep{ep_id:05d}_f{index:05d}.png"
                path = cam_dir / name
                Image.fromarray(np.asarray(frame, dtype=np.uint8)).save(path, format="PNG")
                names.append(f"{MULTIMODAL_DIR}/frames/{camera}/{name}")
            frame_index[str(camera)] = names

        tactile_path = None
        if episode.tactile:
            tactile_path = self.multimodal_dir / f"tactile_ep{ep_id:05d}.npy"
            np.save(tactile_path, np.stack(episode.tactile, axis=0).astype(np.float32))
        contact_path = None
        if episode.contact:
            contact_path = self.multimodal_dir / f"contact_ep{ep_id:05d}.npy"
            np.save(contact_path, np.stack(episode.contact, axis=0).astype(np.float32))
        pose_path = None
        if episode.object_pose:
            pose_path = self.multimodal_dir / f"object_pose_ep{ep_id:05d}.npy"
            np.save(pose_path, np.stack(episode.object_pose, axis=0).astype(np.float32))

        meta = episode.to_metadata()
        meta["frame_files"] = frame_index
        meta["tactile_file"] = None if tactile_path is None else str(tactile_path.relative_to(self.root))
        meta["contact_file"] = None if contact_path is None else str(contact_path.relative_to(self.root))
        meta["object_pose_file"] = None if pose_path is None else str(pose_path.relative_to(self.root))
        meta_path = self.multimodal_dir / f"episode_{ep_id:05d}.json"
        meta_path.write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
        if ep_id not in self._episodes:
            self._episodes.append(ep_id)
        self._save_manifest()
        return meta_path

    def episode_metadata(self, episode_index: int) -> dict[str, Any]:
        path = self.multimodal_dir / f"episode_{int(episode_index):05d}.json"
        if not path.exists():
            raise MultimodalStoreError(f"episode {episode_index} has no multimodal metadata")
        return json.loads(path.read_text(encoding="utf-8"))

    def list_episodes(self) -> list[int]:
        return sorted(set(self._episodes))

    def load_tactile(self, episode_index: int) -> Optional[np.ndarray]:
        path = self.multimodal_dir / f"tactile_ep{int(episode_index):05d}.npy"
        return np.load(path) if path.exists() else None

    def validate(self) -> list[str]:
        """Return a list of integrity problems (empty when the store is sound)."""
        errors: list[str] = []
        for ep in self.list_episodes():
            meta_path = self.multimodal_dir / f"episode_{ep:05d}.json"
            if not meta_path.exists():
                errors.append(f"episode {ep}: missing metadata file")
                continue
            try:
                meta = json.loads(meta_path.read_text(encoding="utf-8"))
            except Exception as exc:
                errors.append(f"episode {ep}: corrupt metadata ({exc})")
                continue
            for camera, files in (meta.get("frame_files") or {}).items():
                if not files:
                    errors.append(f"episode {ep}: camera {camera} has no frames")
                for rel in files:
                    if not (self.root / rel).exists():
                        errors.append(f"episode {ep}: missing frame {rel}")
            if meta.get("frame_count") != len(meta.get("frame_times", [])):
                errors.append(f"episode {ep}: frame_count does not match frame_times")
            for key in ("tactile_file", "contact_file", "object_pose_file"):
                rel = meta.get(key)
                if rel and not (self.root / rel).exists():
                    errors.append(f"episode {ep}: missing {key} ({rel})")
        return errors


def multimodal_extra_features(
    *,
    tactile_dim: int = 0,
    contact_dim: int = 0,
    include_object_pose: bool = True,
    include_tcp: bool = True,
) -> dict[str, FeatureSpec]:
    """Numeric per-frame features that accompany multimodal episodes.

    ``observation.tactile`` / ``observation.contact`` are zero-width-safe:
    when ``dim == 0`` the feature is omitted.  ``observation.object_pose`` is a
    7-vector (xyz + quaternion) and ``observation.tcp`` a 3-vector.
    """
    features: dict[str, FeatureSpec] = {}
    if int(tactile_dim) > 0:
        features["observation.tactile"] = FeatureSpec(
            "float32", (int(tactile_dim),), tuple(f"t{i}" for i in range(int(tactile_dim)))
        )
    if int(contact_dim) > 0:
        features["observation.contact"] = FeatureSpec(
            "float32", (int(contact_dim),), tuple(f"c{i}" for i in range(int(contact_dim)))
        )
    if include_object_pose:
        features["observation.object_pose"] = FeatureSpec(
            "float32", (7,), ("x", "y", "z", "qx", "qy", "qz", "qw")
        )
    if include_tcp:
        features["observation.tcp"] = FeatureSpec("float32", (3,), ("x", "y", "z"))
    return features


def build_multimodal_schema(
    arm_dof: int,
    *,
    fps: int = 20,
    robot_type: Optional[str] = None,
    tactile_dim: int = 0,
    contact_dim: int = 0,
):
    """Canonical schema plus multimodal numeric side-channels."""
    return build_schema(
        arm_dof,
        fps=fps,
        robot_type=robot_type,
        include_q_target=True,
        extra_features=multimodal_extra_features(
            tactile_dim=tactile_dim, contact_dim=contact_dim
        ),
    )


__all__ = [
    "MULTIMODAL_DIR",
    "MultimodalEpisode",
    "MultimodalDatasetStore",
    "MultimodalStoreError",
    "build_multimodal_schema",
    "multimodal_extra_features",
]
