"""DexSuite simulation adapter: switchable single-arm environments with joint-level control.

The demo drives every environment at the joint level so the existing System-1
action chunk expert (`FlowActionExpert`) can produce continuous joint chunks.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from typing import Any, Optional

import numpy as np
import torch

# Robot models the demo can drive. All of them are single-arm; the gripper is
# selected separately (see `list_grippers` / `grippers_for`).
SINGLE_ARM_ENVS: tuple[str, ...] = (
    "reach",
    "pick_place",
    "push",
    "lift",
    "stack",
    "pick_place_mug",
    "pick_place_fruit",
    "pick_place_pan",
    "drill_to_point",
    "tool_hang",
    "make_coffee",
)

MANIPULATORS: tuple[str, ...] = (
    "franka",
    "franka_fr3",
    "franka_with_gripper",
    "gen3",
    "gen3_lite",
    "kuka",
    "ur5",
    "ur10",
    "lite6",
    "link6",
    "sawyer",
    "z1",
    "so_100",
    "aloha_tactile",
    "trossen_vx300s",
    "trossen_wx250s",
)

GRIPPERS: tuple[str, ...] = (
    "robotiq",
    "umi",
    "ability",
    "inspire",
    "allegro",
    "allegro_left",
    "allegro_right",
    "shadow",
    "shadow_left",
    "shadow_right",
    "leap",
    "leap_left",
    "leap_right",
    "sharpa",
    "sharpa_left",
    "sharpa_right",
    "schunk",
    "barrett",
    "dclaw",
    "franka_umi_tacticle",
)

IK_MAX_POS_ERROR = 0.05


class DexSuiteImportError(RuntimeError):
    """Raised when DexSuite cannot be imported."""


class DexSuiteIKError(RuntimeError):
    """Raised when DexSuite IK cannot reach a target position."""


def _ensure_torch_jit_script_compat() -> None:
    """torch 2.16 removed torch.jit.script while genesis still decorates with it."""
    if not callable(getattr(torch.jit, "script", None)):

        def _passthrough(fn=None, *args: Any, **kwargs: Any):
            return (lambda f: f) if fn is None else fn

        torch.jit.script = _passthrough  # type: ignore[assignment]


def _warm_up_torch_dynamo() -> None:
    """Import torch.optim/dynamo before Genesis initializes its C runtime.

    On torch 2.16 + genesis 0.4.3, importing triton lazily through
    torch._dynamo after Genesis init segfaults. Touching Adam once up front
    loads the dynamo stack safely.
    """
    try:
        module = torch.nn.Linear(2, 2)
        torch.optim.Adam(module.parameters(), lr=1e-3)
    except Exception:
        pass


_DEVICE_READY = False
_MIMIC_PATCHED = False


def _patch_mimic_urdfs() -> None:
    """Work around Genesis resolving URDF ``<mimic>`` equalities with entity-local
    joint indices, which applies phantom forces to unrelated DoFs: the Ability and
    Inspire hands otherwise fling scene objects away on the very first physics step.

    Every registered model whose URDF declares ``<mimic>`` is pointed at a cached
    copy with those tags removed and mesh paths made absolute.
    """
    global _MIMIC_PATCHED
    if _MIMIC_PATCHED:
        return
    _MIMIC_PATCHED = True
    try:
        import re
        import tempfile

        from dexsuite.core.registry import GRIP_REG, MANIP_REG

        cache_dir = os.path.join(tempfile.gettempdir(), "llm_robot_dexsuite_urdf")
        os.makedirs(cache_dir, exist_ok=True)
        for registry in (GRIP_REG, MANIP_REG):
            for name, cls in list(registry.items()):
                path = getattr(cls, "model_path", None)
                if not path or not str(path).endswith(".urdf"):
                    continue
                try:
                    with open(str(path), "r", encoding="utf-8") as fh:
                        text = fh.read()
                except Exception:
                    continue
                if "<mimic" not in text:
                    continue
                patched = re.sub(r"<mimic[^>]*/>", "", text)
                patched = re.sub(r"<mimic[^>]*>.*?</mimic>", "", patched, flags=re.DOTALL)
                base_dir = os.path.dirname(str(path))

                def _to_abs(match: "re.Match[str]") -> str:
                    ref = match.group(1)
                    if "://" in ref or os.path.isabs(ref):
                        return match.group(0)
                    return 'filename="%s"' % os.path.join(base_dir, ref)

                patched = re.sub(r'filename="([^"]+)"', _to_abs, patched)
                out_path = os.path.join(cache_dir, f"{cls.__name__}_{name}_nomimic.urdf")
                with open(out_path, "w", encoding="utf-8") as fh:
                    fh.write(patched)
                cls.model_path = out_path
    except Exception:
        pass


def import_dexsuite():
    """Import DexSuite lazily with the torch.jit.script compatibility shim."""
    global _DEVICE_READY
    _ensure_torch_jit_script_compat()
    _warm_up_torch_dynamo()
    os.environ.setdefault("DEXSUITE_STATUS", "0")
    os.environ.setdefault("DEXSUITE_SPINNER", "0")
    try:
        import dexsuite as ds
    except Exception as exc:  # pragma: no cover - surfaced at runtime
        raise DexSuiteImportError(f"dexsuite is not available: {exc}") from exc
    if not _DEVICE_READY:
        ds.set_device(os.environ.get("DEXSUITE_DEVICE", "cpu"))
        _DEVICE_READY = True
    _patch_mimic_urdfs()
    return ds


def list_environments() -> list[str]:
    """Return curated single-arm DexSuite environments present in the registry."""
    try:
        ds = import_dexsuite()  # noqa: F841
        from dexsuite.core.registry import ENV_REG
    except Exception:
        return list(SINGLE_ARM_ENVS)
    available = set(ENV_REG)
    return [name for name in SINGLE_ARM_ENVS if name in available]


def list_manipulators() -> list[str]:
    """Return single-arm manipulator model names registered in DexSuite."""
    try:
        ds = import_dexsuite()  # noqa: F841
        from dexsuite.core.components.arm import (
            IntegratedManipulatorModel,
            ModularManipulatorModel,
        )
        from dexsuite.core.registry import MANIP_REG
    except Exception:
        return list(MANIPULATORS)
    single: list[str] = []
    for name, cls in MANIP_REG.items():
        try:
            model = cls()
        except Exception:
            continue
        if isinstance(model, (IntegratedManipulatorModel, ModularManipulatorModel)):
            single.append(name)
    return [name for name in MANIPULATORS if name in set(single)]


def list_grippers() -> list[str]:
    """Return gripper model names registered in DexSuite (fallback: curated list)."""
    try:
        ds = import_dexsuite()  # noqa: F841
        from dexsuite.core.registry import GRIP_REG
    except Exception:
        return list(GRIPPERS)
    available = sorted(GRIP_REG)
    return [name for name in GRIPPERS if name in set(available)]


def grippers_for(manipulator: str) -> list[str]:
    """Return gripper model names the given manipulator can mount."""
    try:
        ds = import_dexsuite()  # noqa: F841
        from dexsuite.core.registry import GRIP_REG, MANIP_REG
    except Exception:
        return list(GRIPPERS)
    cls = MANIP_REG.get(str(manipulator).lower())
    if cls is None:
        return list(GRIPPERS)
    adapters = getattr(cls(), "adapters", None)
    if not adapters:
        # Integrated manipulators ship with a built-in gripper; DexSuite ignores
        # the gripper argument for them, so report a single pseudo-choice.
        return ["builtin"]
    available = set(GRIP_REG)
    return [name for name in GRIPPERS if name in adapters and name in available]


def _to_numpy(value: Any) -> np.ndarray:
    if torch.is_tensor(value):
        return value.detach().cpu().numpy()
    return np.asarray(value)


def _vec(value: Any) -> np.ndarray:
    return np.asarray(_to_numpy(value), dtype=float).reshape(-1)


def _rotate_inv_wxyz(quat: np.ndarray, vec: np.ndarray) -> np.ndarray:
    """Rotate `vec` by the inverse of a WXYZ quaternion."""
    q = np.asarray(quat, dtype=float).reshape(-1)
    if q.size < 4:
        return np.asarray(vec, dtype=float).reshape(3)
    w, x, y, z = (float(v) for v in q[:4])
    u = np.array([-x, -y, -z], dtype=float)
    v = np.asarray(vec, dtype=float).reshape(3)
    return v + 2.0 * np.cross(u, np.cross(u, v) + w * v)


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
    targets: dict[str, np.ndarray] = field(default_factory=dict)
    target_colors: dict[str, str] = field(default_factory=dict)
    # target name -> True when the target is a real movable rigid body (graspable)
    # and False when it is just a fixed marker (e.g. the `reach` target sphere).
    target_graspable: dict[str, bool] = field(default_factory=dict)
    # target name -> (x, y, z) world size of the backing rigid body, graspable
    # targets only (used to plan touching/stacking offsets).
    target_sizes: dict[str, list[float]] = field(default_factory=dict)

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

    def capture_images(self) -> dict[str, np.ndarray]:
        """Render all configured cameras on demand and cache NumPy frames."""
        raw = self._render_all()
        images: dict[str, np.ndarray] = {}
        for name, entry in raw.items():
            rgb = entry.get("rgb") if isinstance(entry, dict) else entry
            arr = _to_numpy(rgb)
            if arr.ndim == 4:
                arr = arr[0]
            if arr.dtype != np.uint8:
                arr = np.clip(arr, 0, 255).astype(np.uint8)
            images[str(name)] = arr
        self.images = images
        return images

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
            targets=targets,
            target_colors=target_colors,
            target_graspable=target_graspable,
            target_sizes=target_sizes,
        )

    def observe(self, capture_images: bool = False) -> DexSuiteObservation:
        if capture_images:
            self.capture_images()
        return self._convert(self._raw_obs)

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