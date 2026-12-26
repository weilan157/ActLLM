"""DexSuite environment adapter: observations, IK, and joint-level control.

This module owns one switchable single-arm DexSuite environment. Importing
``dexsuite`` itself (and the torch/Genesis compatibility shims) lives in
``bootstrap.py``; pure adapters never have to know about the packaging quirks
of the upstream library.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from typing import Any, Optional

import numpy as np
import torch

from ...core.robot_backend import BackendCapabilities
from .bootstrap import (
    IK_MAX_POS_ERROR,
    DexSuiteIKError,
    _rotate_inv_wxyz,
    _to_numpy,
    _vec,
    import_dexsuite,
)


@dataclass
class DexSuiteObservation:
    """NumPy view of a DexSuite environment observation."""

    q: np.ndarray
    qd: np.ndarray
    tcp: np.ndarray
    tcp_quat: np.ndarray
    eef_pos: np.ndarray
    gripper: float
    time: float
    env_name: str = ""
    images: dict[str, np.ndarray] = field(default_factory=dict)
    # Per-camera metric depth maps (metres, float32 HxW); empty when the
    # backend does not render depth or depth capture was not requested.
    depth_images: dict[str, np.ndarray] = field(default_factory=dict)
    targets: dict[str, np.ndarray] = field(default_factory=dict)
    target_colors: dict[str, str] = field(default_factory=dict)
    # target name -> True when the target is a real movable rigid body (graspable)
    # and False when it is just a fixed marker (e.g. the `reach` target sphere).
    target_graspable: dict[str, bool] = field(default_factory=dict)
    # target name -> (x, y, z) world size of the backing rigid body, graspable
    # targets only (used to plan touching/stacking offsets).
    target_sizes: dict[str, list[float]] = field(default_factory=dict)
    # Proprioceptive/contact sensing exposed to the LLM (never object ground
    # truth): arm+gripper generalized joint forces (N*m) and the net external
    # contact force on the gripper hand links (world frame, N).  Contact
    # fields are sampled lazily in observe() so the 100 Hz control path does
    # not pay for contact queries every step.
    joint_torque: np.ndarray = field(default_factory=lambda: np.zeros(0))
    hand_contact_force_world: np.ndarray = field(default_factory=lambda: np.zeros(3))
    hand_contact_force_norm_n: float = 0.0
    hand_contact_link_count: int = 0
    arm_contact_force_norm_n: float = 0.0

    def is_graspable(self, name: str) -> bool:
        return bool(self.target_graspable.get(str(name), False))

    def target(self, *aliases: str) -> Optional[np.ndarray]:
        """Return the first target vector whose name contains any alias."""
        for name, value in self.targets.items():
            lowered = name.lower()
            if any(alias in lowered for alias in aliases):
                return np.asarray(value, dtype=float).reshape(-1)
        return None


class DexSuiteSim:
    """Single-arm DexSuite environment with absolute joint and gripper control."""

    capabilities = BackendCapabilities(
        world_state_source="simulator_ground_truth",
        has_object_ground_truth=True,
        has_support_surface=True,
        has_held_object_offset=True,
        has_tactile=False,
        has_depth=True,
        has_grasp_state=True,
        has_task_success=True,
        notes="DexSuite simulator: full ground-truth object state for validation",
    )

    def __init__(
        self,
        env_name: str = "reach",
        manipulator: str = "franka",
        gripper: str = "robotiq",
        seed: int = 0,
        camera_size: int = 160,
    ) -> None:
        ds = import_dexsuite()
        from dexsuite.options import (
            ArmOptions,
            CamerasOptions,
            ControllerOptions,
            DynamicCamOptions,
            RobotOptions,
            SimOptions,
            StaticCamOptions,
        )

        self.env_name = str(env_name).lower()
        self.manipulator = str(manipulator)
        self.gripper = str(gripper)
        self.camera_size = int(camera_size)
        self._seed = int(seed)

        arm_options = ArmOptions(
            manipulator=self.manipulator,
            gripper=self.gripper,
            manipulator_controller=ControllerOptions(
                name="joint_position",
                config={"normalized": False, "clip": True},
            ),
            gripper_controller=ControllerOptions(
                name="joint_position",
                config={"normalized": True, "clip": True},
            ),
        )
        size = self.camera_size
        cameras = CamerasOptions(
            static={
                "front": StaticCamOptions(
                    pos=(1.3, 0.0, 0.5),
                    lookat=(0.35, 0.0, 0.25),
                    fov=75.0,
                    res=(size, size),
                ),
                "overhead": StaticCamOptions(
                    pos=(0.38, 0.0, 1.35),
                    lookat=(0.39, 0.0, 0.0),
                    fov=75.0,
                    res=(size, size),
                ),
            },
            dynamic={
                "wrist": DynamicCamOptions(
                    pos_offset=(0.0, 0.14, 0.0),
                    quat_offset=(0.3466353, -0.938, 0.0, 0.0),
                    fov=60.0,
                    res=(size, size),
                )
            },
        )
        try:
            self.env = ds.make(
                self.env_name,
                robot=RobotOptions(type_of_robot="single", single=arm_options),
                cameras=cameras,
                sim=SimOptions(control_hz=20),
            )
        except Exception as exc:
            raise RuntimeError(f"failed to build DexSuite environment {env_name!r}: {exc}") from exc

        self._configure_env()
        self._raw_obs: dict[str, Any] = {}
        self._time = 0.0
        self._task_success = False
        self._tcp_local = np.zeros(3, dtype=float)
        self.images: dict[str, np.ndarray] = {}
        # Per-camera metric depth maps (metres, float32 HxW) rendered alongside
        # the RGB frames.  Empty until capture_images(depth=True) or a depth
        # renderer is available.
        self.depth_images: dict[str, np.ndarray] = {}
        # When True, capture_images() also renders depth maps (costs an extra
        # camera pass per capture).  Toggled at runtime / by env var.
        # Depth capture is ON by default (the environment outputs a metric
        # depth map per camera alongside RGB); set LLM_ROBOT_DEPTH_ENABLED=0 to
        # disable it for speed.
        self.depth_enabled = os.environ.get(
            "LLM_ROBOT_DEPTH_ENABLED", "1"
        ).strip().lower() in {"1", "true", "yes", "on"}
        self.reset(seed=self._seed)

    # ---- setup helpers -------------------------------------------------
    def _configure_env(self) -> None:
        env = self.env
        # Episodes must not auto-reset mid-chunk: freeze success/failure flags.
        env.horizon = None
        self._orig_is_success = env._is_success
        self._orig_is_failure = env._is_failure

        def _never(_obs: Any) -> torch.Tensor:
            return torch.zeros(env.n_envs, dtype=torch.bool, device=env.device)

        env._is_success = _never
        env._is_failure = _never

        # Rendering every control tick is too slow; render explicitly on demand.
        self._render_all = env.camera_sys.render_all
        env.camera_sys.render_all = lambda: {}
        self.camera_names = tuple(env.camera_sys._cams.keys())

        self.robot = env.robot
        self._layout = self.robot._layout
        widths = [segment.width() for segment in self._layout.segments]
        self.arm_dof = int(widths[0])
        self.gripper_dof = int(widths[1]) if len(widths) > 1 else 0
        self.joint_low = np.asarray(env.action_space.low[: self.arm_dof], dtype=float).copy()
        self.joint_high = np.asarray(env.action_space.high[: self.arm_dof], dtype=float).copy()
        self._eef_link = self.robot.arm_ent.links[self.robot._eef_link_idx]
        self.home_q = _vec(self.robot.manip.home_q)[: self.arm_dof].copy()
        self._arm_dofs = list(getattr(self.robot.arm_ctrl, "dofs_idx", range(self.arm_dof)))
        hand_ctrl = getattr(self.robot, "hand_ctrl", None)
        self._gripper_dofs = (
            list(getattr(hand_ctrl, "dofs_idx", [])) if hand_ctrl is not None else []
        )
        self._grip_lo, self._grip_hi = self._gripper_limits()
        self.sim_dt = float(env.sim_dt)
        self.control_dt = float(env.control_dt)
        self.control_hz = int(env.sim_options.control_hz)
        self.workspace_min = _vec(env.world_aabb.min)
        self.workspace_max = _vec(env.world_aabb.max)
        self.device = env.device
        self._movable_entities = self._find_movable_entities()
        self._entity_colors = self._color_map()
        # Object tracked from the last closed-gripper observation. This is a
        # read-only record used to aim placement; it never moves the object.
        self._tracked_object: Optional[Any] = None
        # Target name -> movable entity realising it (None for fixed markers).
        # Built lazily from reset-time positions so a marker never becomes
        # "graspable" just because an object was later carried next to it.
        self._target_entity_map: dict[str, Optional[Any]] = {}
        # Last entity seen between the closed fingers, kept after the gripper
        # opens so placement success can be verified from its resting position.
        self._last_grasped_object: Optional[Any] = None

    # ---- gripper calibration (model-generic) -----------------------------
    def _gripper_model_bounds(self) -> tuple[Optional[np.ndarray], Optional[np.ndarray]]:
        """Open/closed joint configuration of the mounted gripper, when known."""
        model = getattr(self.robot, "gripper", None)
        open_q = getattr(model, "open_q", None)
        closed_q = getattr(model, "closed_q", None)
        if open_q is None or closed_q is None:
            return None, None
        return _vec(open_q), _vec(closed_q)

    def _gripper_limits(self) -> tuple[np.ndarray, np.ndarray]:
        """Joint limits of the gripper's controlled DoFs (used for normalized actions)."""
        n = max(1, int(self.gripper_dof))
        lo = getattr(self._layout.segments[1].ctrl, "_lo_1d", None) if len(self._layout.segments) > 1 else None
        hi = getattr(self._layout.segments[1].ctrl, "_hi_1d", None) if len(self._layout.segments) > 1 else None
        if lo is not None and hi is not None:
            return _vec(lo)[:n], _vec(hi)[:n]
        open_q, closed_q = self._gripper_model_bounds()
        if open_q is not None and closed_q is not None:
            lo = np.minimum(open_q, closed_q)
            hi = np.maximum(open_q, closed_q)
            if lo.size == 1 and n > 1:
                lo, hi = np.full(n, float(lo[0])), np.full(n, float(hi[0]))
            return lo[:n], hi[:n]
        # Unknown model: assume the normalized [-1, 1] action space maps directly.
        return np.full(n, -1.0), np.full(n, 1.0)

    def _gripper_closedness(self, grip_q: np.ndarray) -> float:
        """Map raw gripper joint positions to [0=open, 1=closed] for this model."""
        if grip_q.size == 0:
            return 0.0
        open_q, closed_q = self._gripper_model_bounds()
        if open_q is not None and closed_q is not None:
            span = closed_q - open_q
            usable = np.abs(span) > 1e-6
            if not np.any(usable):
                return 0.0
            ratios = (grip_q[: span.size] - open_q) / np.where(usable, span, 1.0)
            return float(np.clip(np.mean(ratios[usable]), 0.0, 1.0))
        lo, hi = self._grip_lo, self._grip_hi
        span = hi - lo
        usable = np.abs(span) > 1e-6
        if not np.any(usable):
            return 0.0
        size = min(grip_q.size, usable.size)
        ratios = (grip_q[:size] - lo[:size]) / np.where(usable[:size], span[:size], 1.0)
        return float(np.clip(np.mean(ratios[usable[:size]]), 0.0, 1.0))

    # ---- grasp observation (read-only) ----------------------------------
    def _find_movable_entities(self) -> list[Any]:
        """Return free-floating rigid entities (task objects), excluding robot and cameras."""
        robot_ents: list[Any] = [self.robot.arm_ent]
        hand_ent = getattr(self.robot, "hand_ent", None)
        if hand_ent is not None:
            robot_ents.append(hand_ent)
        movable: list[Any] = []
        for ent in self.env.scene.entities:
            if any(ent is r for r in robot_ents):
                continue
            name = str(getattr(ent, "name", "")).lower()
            if "camera" in name or "panda" in name:
                continue
            if int(getattr(ent, "n_dofs", 0)) >= 6 and hasattr(ent, "set_pos"):
                movable.append(ent)
        return movable

    def _entity_color(self, entity: Any) -> Optional[str]:
        """Classify a rigid entity's diffuse color into a coarse color name."""
        try:
            rgb = entity._surface.diffuse_texture.color
            r, g, b = float(rgb[0]), float(rgb[1]), float(rgb[2])
        except Exception:
            return None
        if r >= g and r >= b:
            return "red"
        if b >= r and b >= g:
            return "blue"
        if g >= r and g >= b:
            return "green"
        return None

    def _color_map(self) -> dict[str, str]:
        colors: dict[str, str] = {}
        for attr, value in vars(self.env).items():
            if attr.startswith("_"):
                continue
            if any(value is ent for ent in self._movable_entities):
                color = self._entity_color(value)
                if color is not None:
                    colors[attr] = color
        return colors

    def _track_grasp_state(self, tcp: np.ndarray, gripper_closed: bool) -> None:
        """Remember which object sits between the fingers, purely from observation.

        Physics is never bypassed: the simulation decides whether the fingers
        actually hold the block. This bookkeeping only notes the block that was
        between the fingers when the gripper closed, so the runner can aim the
        placement at the right spot.
        """
        if not gripper_closed:
            self._tracked_object = None
            return
        if self._tracked_object is not None:
            return
        best_ent = None
        best_dist = 0.08
        for ent in self._movable_entities:
            pos = _vec(ent.get_pos())
            # Only consider objects actually between the fingers: close in xy and
            # roughly at finger height.
            dist = float(np.linalg.norm(pos[:2] - tcp[:2]))
            dz = float(pos[2] - tcp[2])
            if dist < best_dist and -0.06 <= dz <= 0.04:
                best_ent, best_dist = ent, dist
        if best_ent is not None:
            self._tracked_object = best_ent
            self._last_grasped_object = best_ent

    def held_object_offset(self) -> Optional[np.ndarray]:
        """Live (object center - TCP) offset of the block the fingers hold.

        Returns None when the previously gripped block is no longer within
        gripping range of the TCP (a failed grasp), so callers fall back to a
        neutral offset instead of aiming at a dropped block.
        """
        if self._tracked_object is None:
            return None
        offset = _vec(self._tracked_object.get_pos()) - self.tcp_position()
        if float(np.linalg.norm(offset)) >= 0.12:
            self._tracked_object = None
            return None
        return np.asarray(offset, dtype=float).copy()

    def tracked_object_position(self) -> Optional[np.ndarray]:
        """Position of the block last seen between the closed fingers."""
        if self._tracked_object is None:
            return None
        return _vec(self._tracked_object.get_pos()).copy()

    def last_grasped_position(self) -> Optional[np.ndarray]:
        """Live position of the object that was last gripped (survives release)."""
        if self._last_grasped_object is None:
            return None
        return _vec(self._last_grasped_object.get_pos()).copy()

    def movable_object_positions(self) -> list[list[float]]:
        """Current positions of every movable rigid body in the scene."""
        return [_vec(ent.get_pos()).tolist() for ent in self._movable_entities]

    def target_entity_position(self, name: str) -> Optional[np.ndarray]:
        """Position of the movable entity backing `name` (None for markers)."""
        ent = self._target_entity_map.get(str(name))
        if ent is None:
            return None
        return _vec(ent.get_pos()).copy()

    def _match_movable_entity(self, position: np.ndarray) -> Optional[Any]:
        """Return the movable rigid body sitting at `position`, if any."""
        vec = np.asarray(position, dtype=float).reshape(-1)[:3]
        best: Optional[Any] = None
        best_dist = 0.06
        for ent in self._movable_entities:
            dist = float(np.linalg.norm(_vec(ent.get_pos())[:3] - vec))
            if dist < best_dist:
                best, best_dist = ent, dist
        return best

    def hand_below_tcp(self) -> float:
        """How far the gripper geometry reaches below the TCP at the current pose.

        Fingers of some hands (e.g. the Ability hand) extend well below the TCP,
        so a grasp must keep this much clearance above the table. Integrated
        robots share one entity for arm and gripper, where that cannot be
        separated, so they report 0.0 and fall back to the fixed grasp depth.
        """
        hand = getattr(self.robot, "hand_ent", None)
        if hand is None or hand is getattr(self.robot, "arm_ent", None):
            return 0.0
        try:
            aabb = np.asarray(hand.get_AABB(), dtype=float).reshape(-1)
            if aabb.size >= 6:
                return max(0.0, float(self.tcp_position()[2]) - float(aabb[2]))
        except Exception:
            pass
        return 0.0

    def target_entity_aabb(self, name: str) -> Optional[tuple[np.ndarray, np.ndarray]]:
        """World AABB (min, max) of the movable entity backing target `name`."""
        ent = self._target_entity_map.get(str(name))
        if ent is None:
            return None
        try:
            aabb = np.asarray(ent.get_AABB(), dtype=float).reshape(-1)
        except Exception:
            return None
        if aabb.size < 6:
            return None
        return aabb[:3].copy(), aabb[3:6].copy()

    def _entity_aabb(self, ent: Any) -> Optional[tuple[np.ndarray, np.ndarray]]:
        if ent is None:
            return None
        try:
            aabb = np.asarray(ent.get_AABB(), dtype=float).reshape(-1)
        except Exception:
            return None
        if aabb.size < 6:
            return None
        return aabb[:3].copy(), aabb[3:6].copy()

    def movable_object_sizes(self) -> list[list[float]]:
        """Axis-aligned sizes (x, y, z) of every movable rigid body in the scene."""
        sizes: list[list[float]] = []
        for ent in self._movable_entities:
            aabb = self._entity_aabb(ent)
            if aabb is None:
                sizes.append([0.0, 0.0, 0.0])
                continue
            sizes.append([float(v) for v in (aabb[1] - aabb[0])])
        return sizes

    def held_object_height(self) -> Optional[float]:
        """Z extent of the body the fingers hold (used for stacking height)."""
        ent = self._tracked_object if self._tracked_object is not None else self._last_grasped_object
        aabb = self._entity_aabb(ent)
        if aabb is None:
            return None
        return float(aabb[1][2] - aabb[0][2])

    def support_surface_z(self, xy: Any, exclude_held: bool = True) -> float:
        """Height of the surface a released object would rest on at `xy`.

        Looks for movable bodies whose footprint contains `xy` (stacking on
        another cube) and returns the highest such top surface. When nothing is
        under that point the table top is estimated from the lowest resting
        body, so flat placements release the object right on the table instead
        of dropping it from a fixed height.
        """
        point = np.asarray(xy, dtype=float).reshape(-1)[:2]
        best: Optional[float] = None
        table_top: Optional[float] = None
        for ent in self._movable_entities:
            if exclude_held and ent is self._tracked_object:
                continue
            aabb = self._entity_aabb(ent)
            if aabb is None:
                continue
            lo, hi = aabb
            if table_top is None or float(lo[2]) < table_top:
                table_top = float(lo[2])
            if (
                float(lo[0]) - 0.005 <= point[0] <= float(hi[0]) + 0.005
                and float(lo[1]) - 0.005 <= point[1] <= float(hi[1]) + 0.005
            ):
                top = float(hi[2])
                if best is None or top > best:
                    best = top
        if best is not None:
            return best
        return float(table_top) if table_top is not None else 0.0

    # ---- lifecycle -----------------------------------------------------
    def reset(self, seed: Optional[int] = None) -> DexSuiteObservation:
        raw, _info = self.env.reset(seed=self._seed if seed is None else int(seed))
        self._raw_obs = raw
        self._time = 0.0
        self._task_success = False
        self._tracked_object = None
        self._last_grasped_object = None
        self._target_entity_map = {}
        self._tcp_local = self._compute_tcp_local(raw)
        return self._convert(raw)

    def capture_images(self, *, with_depth: Optional[bool] = None) -> dict[str, np.ndarray]:
        """Render all configured cameras on demand and cache NumPy frames.

        When ``with_depth`` (or ``self.capture_depth``) is true, the matching
        metric depth maps (metres, float32 HxW) are rendered too and exposed as
        ``self.depth_images``.  A camera that cannot render depth is simply
        omitted (RGB is unaffected).
        """
        raw = self._render_all()
        images: dict[str, np.ndarray] = {}
        depth: dict[str, np.ndarray] = {}
        want_depth = self.depth_enabled if with_depth is None else bool(with_depth)
        for name, entry in raw.items():
            rgb = entry.get("rgb") if isinstance(entry, dict) else entry
            arr = _to_numpy(rgb)
            if arr.ndim == 4:
                arr = arr[0]
            if arr.dtype != np.uint8:
                arr = np.clip(arr, 0, 255).astype(np.uint8)
            images[str(name)] = arr
        self.images = images
        if want_depth:
            depth = self._render_depth()
        self.depth_images = depth
        return images

    def _render_depth(self) -> dict[str, np.ndarray]:
        """Render one metric depth map per camera (metres, float32 HxW)."""
        camera_sys = getattr(self.env, "camera_sys", None)
        raw_cams = getattr(camera_sys, "_cams", None)
        if not raw_cams:
            return {}
        depth: dict[str, np.ndarray] = {}
        for name in getattr(self, "camera_names", ()):
            entry = raw_cams.get(name)
            cam = entry[0] if isinstance(entry, (tuple, list)) else entry
            if cam is None or not hasattr(cam, "render"):
                continue
            try:
                out = cam.render(rgb=False, depth=True)
            except Exception:
                continue
            depth_array = None
            if isinstance(out, tuple) and len(out) >= 2:
                depth_array = out[1]
            elif isinstance(out, dict):
                depth_array = out.get("depth")
            if depth_array is None:
                continue
            arr = _to_numpy(depth_array)
            if arr.ndim == 3:
                arr = arr[..., 0]
            if arr.ndim != 2:
                continue
            depth[str(name)] = np.ascontiguousarray(arr.astype(np.float32))
        return depth

    def render_depth(self) -> dict[str, np.ndarray]:
        """Render (and cache) depth maps only, without re-rendering RGB."""
        self.depth_images = self._render_depth()
        return self.depth_images

    def camera_calibrations(self) -> dict[str, Any]:
        """Return pinhole K and OpenCV-style world-to-camera [R|t] for each RGB camera.

        These are the simulator's calibrated camera parameters in the robot base
        frame, equivalent to a real cell's camera-calibration file.  The planner
        receives only the resulting pixel targets; the matrices are used by the
        deterministic pixel-to-world resolver.  Call after ``capture_images()``
        so a wrist camera's pose is current.
        """
        from ...core.real_robot import CameraCalibration

        camera_sys = getattr(self.env, "camera_sys", None)
        raw_cams = getattr(camera_sys, "_cams", None)
        if not raw_cams:
            raise RuntimeError("DexSuite camera system exposes no cameras for calibration")
        calibrations: dict[str, Any] = {}
        for name in self.camera_names:
            entry = raw_cams.get(name)
            cam = entry[0] if isinstance(entry, (tuple, list)) else entry
            if cam is None:
                raise RuntimeError(f"camera {name!r} is not present in the DexSuite camera system")
            intrinsics = np.asarray(cam.intrinsics, dtype=float).copy()
            # Genesis Camera.transform is OpenGL-style; the same sign flip as
            # Camera.extrinsics gives the OpenCV world->camera mapping.  Read
            # transform fresh so a wrist camera follows the moving gripper.
            transform = np.asarray(cam.transform, dtype=float).copy()
            transform[:3, 1:3] *= -1.0
            world_to_camera = np.linalg.inv(transform)
            width = int(round(2.0 * float(intrinsics[0, 2])))
            height = int(round(2.0 * float(intrinsics[1, 2])))
            calibrations[name] = CameraCalibration(
                name=name,
                width=width,
                height=height,
                intrinsics=intrinsics,
                world_to_camera=world_to_camera,
            )
        return calibrations

    def close(self) -> None:
        close = getattr(self.env, "close", None)
        if callable(close):
            try:
                close()
            except Exception:
                pass

    # ---- state accessors ----------------------------------------------
    def _compute_tcp_local(self, raw: dict[str, Any]) -> np.ndarray:
        manip = raw["state"]["manipulator"]
        eef_pos = _vec(manip["eef_pos"])
        eef_quat = _vec(manip["eef_quat"])
        tcp = _vec(raw["state"]["gripper"]["tcp_pos"])
        return _rotate_inv_wxyz(eef_quat, tcp - eef_pos)[:3]

    def _arm_slice(self, vector: np.ndarray) -> np.ndarray:
        """Pick the arm joints out of a (possibly full-entity) joint vector."""
        vector = np.asarray(vector, dtype=float).reshape(-1)
        if vector.size == self.arm_dof:
            return vector.copy()
        picks = [vector[i] for i in self._arm_dofs if i < vector.size]
        if len(picks) == self.arm_dof:
            return np.asarray(picks, dtype=float)
        return vector[: self.arm_dof].copy()

    def _convert(self, raw: dict[str, Any]) -> DexSuiteObservation:
        state = raw["state"]
        manip = state["manipulator"]
        grip = state["gripper"]
        q = self._arm_slice(_vec(manip["qpos"]))
        qd = self._arm_slice(_vec(manip["qvel"]))
        eef_pos = _vec(manip["eef_pos"])
        tcp = _vec(grip["tcp_pos"])
        tcp_quat = _vec(grip["tcp_quat"])
        grip_q = _vec(grip["qpos"])
        gripper = self._gripper_closedness(grip_q)
        arm_torque = _vec(manip.get("qtorque", []))
        grip_torque = _vec(grip.get("qtorque", []))
        joint_torque = (
            np.concatenate([arm_torque, grip_torque])
            if arm_torque.size or grip_torque.size
            else np.zeros(0)
        )
        targets: dict[str, np.ndarray] = {}
        target_colors: dict[str, str] = {}
        for key, value in (state.get("other") or {}).items():
            name = str(key)
            if name in ("action", "last_action"):
                continue
            vector = _vec(value)
            # Positions only: drop quaternion entries (4-vectors named *_quat) so
            # the planner/rule fallback never treats an orientation as a 3D goal.
            if "quat" in name.lower() or vector.size != 3:
                continue
            targets[name] = vector
            base = name[:-4] if name.lower().endswith("_pos") else name
            color = self._entity_colors.get(base)
            if color is not None:
                target_colors[name] = color
        # Graspability is decided once per target name from reset-time geometry:
        # a target backed by a movable rigid body is graspable, a fixed marker
        # (e.g. the `reach` target sphere / `goal_pos`) is not.
        target_graspable: dict[str, bool] = {}
        target_sizes: dict[str, list[float]] = {}
        for name, vec in targets.items():
            if name not in self._target_entity_map:
                self._target_entity_map[name] = self._match_movable_entity(vec)
            target_graspable[name] = self._target_entity_map[name] is not None
            aabb = self._entity_aabb(self._target_entity_map[name])
            if aabb is not None:
                target_sizes[name] = [float(v) for v in (aabb[1] - aabb[0])]
        try:
            success = _to_numpy(self._orig_is_success(raw)).reshape(-1)
            self._task_success = bool(success[0]) if success.size else False
        except Exception:
            pass
        return DexSuiteObservation(
            q=q.copy(),
            qd=qd.copy(),
            tcp=tcp.copy(),
            tcp_quat=tcp_quat.copy(),
            eef_pos=eef_pos.copy(),
            gripper=gripper,
            time=self._time,
            env_name=self.env_name,
            images=dict(self.images),
            depth_images=dict(self.depth_images),
            targets=targets,
            target_colors=target_colors,
            target_graspable=target_graspable,
            target_sizes=target_sizes,
            joint_torque=joint_torque,
        )

    def _force_torque_snapshot(self) -> dict[str, Any]:
        """Read contact-force sensors from the robot's rigid links."""
        snap: dict[str, Any] = {
            "hand_contact_force_world": np.zeros(3),
            "hand_contact_force_norm_n": 0.0,
            "hand_contact_link_count": 0,
            "arm_contact_force_norm_n": 0.0,
        }
        try:
            hand = getattr(self.robot, "hand_ent", None)
            if hand is not None:
                forces = np.asarray(
                    hand.get_links_net_contact_force(), dtype=float
                ).reshape(-1, 3)
                if forces.size:
                    norms = np.linalg.norm(forces, axis=1)
                    snap["hand_contact_force_world"] = forces.sum(axis=0)
                    snap["hand_contact_force_norm_n"] = float(norms.sum())
                    snap["hand_contact_link_count"] = int(np.sum(norms > 0.01))
        except Exception:
            pass
        try:
            arm = getattr(self.robot, "arm_ent", None)
            if arm is not None:
                forces = np.asarray(
                    arm.get_links_net_contact_force(), dtype=float
                ).reshape(-1, 3)
                if forces.size:
                    snap["arm_contact_force_norm_n"] = float(
                        np.linalg.norm(forces, axis=1).sum()
                    )
        except Exception:
            pass
        return snap

    def observe(
        self, capture_images: bool = False, capture_depth: Optional[bool] = None
    ) -> DexSuiteObservation:
        if capture_images or capture_depth:
            self.capture_images(with_depth=capture_depth)
        elif capture_depth is None and self.depth_enabled and not self.depth_images:
            self.capture_images(with_depth=True)
        obs = self._convert(self._raw_obs)
        for key, value in self._force_torque_snapshot().items():
            setattr(obs, key, value)
        return obs

    def qpos(self) -> np.ndarray:
        return self._arm_slice(_vec(self._raw_obs["state"]["manipulator"]["qpos"]))

    def tcp_position(self) -> np.ndarray:
        return _vec(self._raw_obs["state"]["gripper"]["tcp_pos"]).copy()

    def tcp_quat(self) -> np.ndarray:
        return _vec(self._raw_obs["state"]["gripper"]["tcp_quat"]).copy()

    def gripper_value(self) -> float:
        grip_q = _vec(self._raw_obs["state"]["gripper"]["qpos"])
        return self._gripper_closedness(grip_q)

    @property
    def task_success(self) -> bool:
        return bool(self._task_success)

    # ---- action application -------------------------------------------
    def action_for(self, q: np.ndarray, gripper: float) -> np.ndarray:
        """Build the flat DexSuite action: joint targets + normalized gripper command."""
        q_cmd = np.clip(np.asarray(q, dtype=float).reshape(-1), self.joint_low, self.joint_high)
        g_norm = float(np.clip(2.0 * float(gripper) - 1.0, -1.0, 1.0))
        # The gripper action is normalized for every gripper model, so one value
        # maps onto the whole gripper segment regardless of its DoF count.
        gripper_action = np.full(max(1, int(self.gripper_dof)), g_norm, dtype=float)
        return np.concatenate([q_cmd, gripper_action]).astype(np.float32)

    def step(self, action: np.ndarray) -> tuple[DexSuiteObservation, dict[str, Any]]:
        vec = np.asarray(action, dtype=np.float32).reshape(-1)
        if vec.size != int(self.env._act_dim):
            raise ValueError(f"DexSuite action must be {self.env._act_dim}-D, got {vec.size}")
        raw, _reward, _term, _trunc, info = self.env.step(vec)
        # Pure physics: the simulation owns all contact, friction and grasp
        # behavior. We only *observe* whether an object sits between the closed
        # fingers so later placement steps know what is being carried.
        gripper_norm = float(vec[-1])
        tcp = _vec(raw["state"]["gripper"]["tcp_pos"])
        self._track_grasp_state(tcp, gripper_closed=gripper_norm >= 0.2)
        self._raw_obs = raw
        self._time += self.control_dt
        return self._convert(raw), info

    # ---- inverse kinematics -------------------------------------------
    def solve_ik(
        self,
        target_pos: np.ndarray,
        q_init: Optional[np.ndarray] = None,
        orientation: str = "hold",
        max_samples: int = 25,
    ) -> np.ndarray:
        """Solve IK for the TCP to reach `target_pos`.

        Orientation is held when the arm has enough DoFs for it. Low-DoF arms
        (e.g. the 5-DoF SO-100) cannot satisfy a full pose constraint, so the
        hold request silently falls back to position-only IK.
        """
        if orientation == "hold":
            try:
                return self._solve_ik_once(target_pos, q_init, orientation, max_samples)
            except DexSuiteIKError:
                return self._solve_ik_once(target_pos, q_init, "none", max_samples)
        return self._solve_ik_once(target_pos, q_init, orientation, max_samples)

    def _solve_ik_once(
        self,
        target_pos: np.ndarray,
        q_init: Optional[np.ndarray],
        orientation: Any,
        max_samples: int,
    ) -> np.ndarray:
        target = np.asarray(target_pos, dtype=float).reshape(3)
        q_seed = self.qpos() if q_init is None else np.asarray(q_init, dtype=float).reshape(-1)[: self.arm_dof]
        # Genesis IK expects the full entity qpos. Integrated robots pack the
        # gripper joints into the same entity, so arm-only seeds are too short.
        entity_q = _vec(self._raw_obs["state"]["manipulator"]["qpos"]).copy()
        for k, j in enumerate(self._arm_dofs):
            if k < q_seed.size and j < entity_q.size:
                entity_q[j] = float(q_seed[k])
        kwargs: dict[str, Any] = {
            "link": self._eef_link,
            "pos": torch.as_tensor(target, dtype=torch.float32, device=self.device),
            "local_point": torch.as_tensor(self._tcp_local, dtype=torch.float32, device=self.device),
            "init_qpos": torch.as_tensor(entity_q, dtype=torch.float32, device=self.device),
            "dofs_idx_local": list(self._arm_dofs),
            "respect_joint_limit": True,
            "max_samples": int(max_samples),
            "max_solver_iters": 20,
            "damping": 0.01,
            "pos_tol": 5e-4,
            "max_step_size": 0.5,
            "return_error": True,
        }
        if orientation == "hold":
            kwargs["quat"] = torch.as_tensor(self.tcp_quat(), dtype=torch.float32, device=self.device)
        elif isinstance(orientation, (list, tuple, np.ndarray)):
            quat = np.asarray(orientation, dtype=float).reshape(-1)[:4]
            kwargs["quat"] = torch.as_tensor(quat, dtype=torch.float32, device=self.device)
        else:
            kwargs["rot_mask"] = [False, False, False]
        q_tensor, error = self.robot.arm_ent.inverse_kinematics(**kwargs)
        q_raw = _vec(q_tensor)
        if q_raw.size > self.arm_dof and max(self._arm_dofs, default=-1) < q_raw.size:
            q_sol = np.asarray([q_raw[j] for j in self._arm_dofs], dtype=float)
        else:
            q_sol = q_raw[: self.arm_dof]
        err_vec = _vec(error)
        pos_err = float(np.linalg.norm(err_vec[:3])) if err_vec.size >= 3 else 0.0
        if pos_err > IK_MAX_POS_ERROR:
            raise DexSuiteIKError(f"target {np.round(target, 3).tolist()} unreachable, pos error={pos_err:.4f} m")
        return q_sol

    # ---- introspection -------------------------------------------------
    def describe(self) -> dict[str, Any]:
        return {
            "env": self.env_name,
            "manipulator": self.manipulator,
            "gripper": self.gripper,
            "arm_dof": self.arm_dof,
            "control_hz": self.control_hz,
            "workspace_min": self.workspace_min.tolist(),
            "workspace_max": self.workspace_max.tolist(),
            "cameras": list(self.camera_names),
        }
