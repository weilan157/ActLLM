"""RAP-style device capability discovery for ``RobotBackend`` (System 0).

XR-Harness's RAP runtime does not let the agent guess what a robot is: the
device *describes* its capabilities (which arms/hands/cameras exist, joint
counts, units, reference frames, limits) and the agent picks calls from what
was actually declared.  This module provides the same minimal contract for
ActLLM:

    desc = describe_backend(backend)      # Discover
    state = read_capability(backend, "arm.state")
    write_capability(backend, "arm.move_eef", {...})

The descriptor is plain, JSON-friendly data so it can be logged, stored in a
scene-memory entry, or compared across simulators / real hardware.  Two
backends that both "have a hand" may declare different ``joint_count``; the
capability name alone does NOT imply the command arrays are interchangeable.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Mapping, Optional

import numpy as np


@dataclass(frozen=True)
class CapabilityConstraint:
    """Limits / units / frame attached to a capability."""

    units: str = ""
    frame: str = ""
    min_value: Optional[float] = None
    max_value: Optional[float] = None
    extra: dict[str, Any] = field(default_factory=dict)

    def as_dict(self) -> dict[str, Any]:
        out = {
            "units": self.units,
            "frame": self.frame,
            "min_value": self.min_value,
            "max_value": self.max_value,
        }
        out.update(self.extra)
        return out


@dataclass(frozen=True)
class Capability:
    """One declared device capability (``device.action`` naming)."""

    name: str
    device: str
    kind: str  # "describe" | "read" | "write"
    constraint: CapabilityConstraint = field(default_factory=CapabilityConstraint)
    notes: str = ""

    def as_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "device": self.device,
            "kind": self.kind,
            "constraint": self.constraint.as_dict(),
            "notes": self.notes,
        }


@dataclass(frozen=True)
class DeviceDescriptor:
    """One node of the discoverable device tree (arm/hand/camera/sensor/base)."""

    id: str
    kind: str
    capabilities: tuple[Capability, ...] = ()
    attributes: dict[str, Any] = field(default_factory=dict)

    def as_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "kind": self.kind,
            "capabilities": [c.as_dict() for c in self.capabilities],
            "attributes": dict(self.attributes),
        }

    def has(self, capability: str) -> bool:
        return any(c.name == capability for c in self.capabilities)

    def capability_names(self) -> list[str]:
        return [c.name for c in self.capabilities]


@dataclass(frozen=True)
class RobotDescriptor:
    """The full discoverable device tree + a flat capability index."""

    robot_id: str = "robot"
    devices: tuple[DeviceDescriptor, ...] = ()
    backend: dict[str, Any] = field(default_factory=dict)

    def as_dict(self) -> dict[str, Any]:
        return {
            "robot_id": self.robot_id,
            "device_count": len(self.devices),
            "devices": [d.as_dict() for d in self.devices],
            "backend": dict(self.backend),
        }

    def device(self, device_id: str) -> Optional[DeviceDescriptor]:
        for item in self.devices:
            if item.id == device_id:
                return item
        return None

    def capabilities(self) -> list[Capability]:
        return [cap for dev in self.devices for cap in dev.capabilities]

    def supports(self, capability_name: str) -> bool:
        return any(cap.name == capability_name for cap in self.capabilities())

    def find(self, kind: str) -> list[DeviceDescriptor]:
        return [dev for dev in self.devices if dev.kind == kind]


def describe_backend(backend: Any) -> RobotDescriptor:
    """Discover a backend's devices and capabilities (RAP ``Describe``).

    Priority:

    1. ``backend.describe() -> RobotDescriptor | full RAP mapping`` (a mapping
       with a ``devices`` list) is used verbatim.
    2. A legacy ``describe()`` that returns free-form introspection data
       (e.g. DexSuite's ``{"env": ..., "arm_dof": 7, ...}``) is *merged* into
       the derived descriptor instead of being mistaken for an empty RAP
       descriptor -- this keeps existing simulators working while exposing
       their real dof/cameras/workspace.
    3. Otherwise a minimal descriptor is derived from the legacy
       ``RobotBackend`` surface (observe / qpos / gripper_value / solve_ik /
       step) plus its ``capabilities`` (``BackendCapabilities``).
    """
    legacy_introspection: dict[str, Any] = {}
    explicit = getattr(backend, "describe", None)
    if callable(explicit):
        try:
            described = explicit()
        except Exception:
            described = None
        if isinstance(described, RobotDescriptor):
            return described
        if isinstance(described, Mapping):
            if _looks_like_rap_descriptor(described):
                return _descriptor_from_mapping(described)
            # Legacy free-form introspection (DexSuite): keep as attributes.
            legacy_introspection = dict(described)

    caps = getattr(backend, "capabilities", None)
    world_source = str(getattr(caps, "world_state_source", "") or "unknown")
    has_depth = bool(getattr(caps, "has_depth", False))
    has_tactile = bool(getattr(caps, "has_tactile", False))
    has_grasp = bool(getattr(caps, "has_grasp_state", False))

    intro = legacy_introspection
    arm_dof = int(intro.get("arm_dof", getattr(backend, "arm_dof", 0) or 0) or 0)
    arm_min = intro.get("workspace_min") or getattr(backend, "workspace_min", None)
    arm_max = intro.get("workspace_max") or getattr(backend, "workspace_max", None)
    cameras = intro.get("cameras") or getattr(backend, "camera_names", None)
    manipulator = str(intro.get("manipulator", getattr(backend, "manipulator", "")) or "")
    gripper = str(intro.get("gripper", getattr(backend, "gripper", "")) or "")
    control_hz = intro.get("control_hz", getattr(backend, "control_hz", None))
    has_limits = getattr(backend, "joint_low", None) is not None and getattr(
        backend, "joint_high", None
    ) is not None
    has_workspace = _as_list(arm_min) is not None and _as_list(arm_max) is not None

    arm_caps_list = [
        Capability(
            "arm.state",
            "arm",
            "read",
            CapabilityConstraint(units="rad", frame="joint"),
        ),
        Capability(
            "arm.tcp",
            "arm",
            "read",
            CapabilityConstraint(units="m", frame="base"),
        ),
        Capability(
            "arm.move_eef",
            "arm",
            "write",
            CapabilityConstraint(
                units="m",
                frame="base",
                extra={
                    "workspace_min": _as_list(arm_min),
                    "workspace_max": _as_list(arm_max),
                },
            ),
            notes="solved through backend.solve_ik",
        ),
        Capability(
            "arm.move_joints",
            "arm",
            "write",
            CapabilityConstraint(units="rad", frame="joint"),
        ),
    ]
    # Only declare a read capability the backend can actually answer: the
    # declare -> read invariant (RAP "no silent guess").
    if has_limits:
        arm_caps_list.append(
            Capability(
                "arm.limits",
                "arm",
                "read",
                CapabilityConstraint(units="rad", frame="joint"),
            )
        )
    if has_workspace:
        arm_caps_list.append(
            Capability(
                "arm.workspace",
                "arm",
                "read",
                CapabilityConstraint(units="m", frame="base"),
            )
        )
    arm_caps = tuple(arm_caps_list)
    hand_caps = (
        Capability(
            "hand.state",
            "hand",
            "read",
            CapabilityConstraint(units="normalized", frame="gripper"),
        ),
        Capability(
            "hand.move_joints",
            "hand",
            "write",
            CapabilityConstraint(units="normalized", frame="gripper"),
            notes="single closedness channel in the legacy backend",
        ),
    )
    camera_caps = [
        Capability(
            "camera.rgb",
            "camera",
            "read",
            CapabilityConstraint(units="px", frame="image"),
        )
    ]
    if has_depth:
        camera_caps.append(
            Capability(
                "camera.depth",
                "camera",
                "read",
                CapabilityConstraint(units="m", frame="image"),
            )
        )
    sensor_caps = []
    if has_tactile or has_grasp:
        sensor_caps.append(
            Capability(
                "sensor.contact",
                "sensor",
                "read",
                CapabilityConstraint(units="normalized", frame="hand"),
            )
        )

    devices = [
        DeviceDescriptor(
            "arm",
            "arm",
            tuple(arm_caps),
            {"world_state_source": world_source, "dof": arm_dof},
        ),
        DeviceDescriptor("hand", "hand", tuple(hand_caps), {}),
        DeviceDescriptor(
            "camera",
            "camera",
            tuple(camera_caps),
            {"cameras": [str(c) for c in cameras] if cameras else []},
        ),
    ]
    if sensor_caps:
        devices.append(DeviceDescriptor("sensor", "sensor", tuple(sensor_caps), {}))
    backend_info = {
        "world_state_source": world_source,
        "manipulator": manipulator,
        "gripper": gripper,
        "control_hz": _as_scalar(control_hz),
    }
    return RobotDescriptor(
        robot_id=str(
            intro.get("env")
            or getattr(backend, "env_name", "robot")
            or "robot"
        ),
        devices=tuple(devices),
        backend=backend_info,
    )


def _looks_like_rap_descriptor(payload: Mapping[str, Any]) -> bool:
    """True when ``payload`` is a RAP descriptor (has a ``devices`` list)."""
    devices = payload.get("devices")
    return isinstance(devices, (list, tuple))


def _as_list(value: Any) -> Optional[list[float]]:
    if value is None:
        return None
    try:
        arr = [float(v) for v in np.asarray(value, dtype=float).reshape(-1)]
    except Exception:
        return None
    return arr if arr else None


def _as_scalar(value: Any) -> Optional[float]:
    if value is None:
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _descriptor_from_mapping(payload: Mapping[str, Any]) -> RobotDescriptor:
    devices = []
    for item in payload.get("devices", []) or []:
        if not isinstance(item, Mapping):
            continue
        caps = []
        for cap in item.get("capabilities", []) or []:
            if not isinstance(cap, Mapping):
                continue
            constraint = cap.get("constraint", {}) or {}
            caps.append(
                Capability(
                    name=str(cap.get("name", "")),
                    device=str(cap.get("device", item.get("id", ""))),
                    kind=str(cap.get("kind", "")),
                    constraint=CapabilityConstraint(
                        units=str(constraint.get("units", "")),
                        frame=str(constraint.get("frame", "")),
                    ),
                    notes=str(cap.get("notes", "")),
                )
            )
        devices.append(
            DeviceDescriptor(
                id=str(item.get("id", "")),
                kind=str(item.get("kind", "")),
                capabilities=tuple(caps),
                attributes=dict(item.get("attributes", {}) or {}),
            )
        )
    return RobotDescriptor(
        robot_id=str(payload.get("robot_id", "robot")),
        devices=tuple(devices),
        backend=dict(payload.get("backend", {}) or {}),
    )


def read_capability(backend: Any, capability: str) -> Any:
    """Read a named capability (RAP ``Read``), e.g. ``camera.rgb`` / ``arm.tcp``.

    Falls back to the legacy ``RobotBackend`` methods; unknown capabilities
    raise ``KeyError`` so the agent cannot silently call something the device
    never declared.
    """
    if capability in {"arm.state"}:
        return backend.qpos()
    if capability == "arm.tcp":
        getter = getattr(backend, "tcp_position", None)
        if callable(getter):
            return getter()
        getter = getattr(backend, "tcp", None)
        if callable(getter):
            return getter()
        raise KeyError(f"backend has no {capability!r} getter")
    if capability == "arm.limits":
        low = getattr(backend, "joint_low", None)
        high = getattr(backend, "joint_high", None)
        if low is None or high is None:
            raise KeyError("backend has no joint limit declaration")
        return {
            "min": [float(v) for v in np.asarray(low, dtype=float).reshape(-1)],
            "max": [float(v) for v in np.asarray(high, dtype=float).reshape(-1)],
        }
    if capability == "arm.workspace":
        low = getattr(backend, "workspace_min", None)
        high = getattr(backend, "workspace_max", None)
        if low is None or high is None:
            raise KeyError("backend has no workspace declaration")
        return {
            "min": [float(v) for v in np.asarray(low, dtype=float).reshape(-1)],
            "max": [float(v) for v in np.asarray(high, dtype=float).reshape(-1)],
        }
    if capability == "hand.state":
        return backend.gripper_value()
    if capability == "camera.rgb":
        obs = backend.observe(capture_images=True)
        return dict(getattr(obs, "images", {}) or {})
    if capability == "camera.depth":
        obs = backend.observe(capture_images=True)
        return dict(getattr(obs, "depth_images", {}) or {})
    if capability == "sensor.contact":
        obs = backend.observe()
        return getattr(obs, "contact", None)
    raise KeyError(f"unknown capability {capability!r}")


def write_capability(backend: Any, capability: str, command: Any) -> Any:
    """Execute a named capability (RAP ``Write``).

    ``arm.move_eef`` accepts a target XYZ (metres, base frame), optional
    ``q_init`` and ``orientation`` and resolves it through the backend's IK;
    ``arm.move_joints`` accepts joint targets; ``hand.move_joints`` accepts a
    normalized closedness.  Unknown capabilities raise ``KeyError``.
    """
    if capability == "arm.move_eef":
        if isinstance(command, Mapping):
            target = command.get("target_xyz", command.get("xyz"))
            q_init = command.get("q_init")
            orientation = command.get("orientation", "hold")
        else:
            target, q_init, orientation = command, None, "hold"
        return backend.solve_ik(target, q_init=q_init, orientation=orientation)
    if capability == "arm.move_joints":
        return command
    if capability == "hand.move_joints":
        value = command.get("value", 0.0) if isinstance(command, Mapping) else command
        return {"gripper": float(value)}
    raise KeyError(f"unknown capability {capability!r}")


__all__ = [
    "Capability",
    "CapabilityConstraint",
    "DeviceDescriptor",
    "RobotDescriptor",
    "describe_backend",
    "read_capability",
    "write_capability",
]
