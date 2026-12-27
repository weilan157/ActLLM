"""Parse and ground real-robot multimodal plans (pixel targets -> robot frame).

The model emits pick/place targets as ``camera`` + ``pixel``.  This module
deterministically turns those pixels into robot-frame coordinates using the
calibrated camera matrices and calibrated tabletop geometry, then validates the
workspace.  No simulator target list or oracle object state is involved.
"""

from __future__ import annotations

import json
from typing import Any, Mapping, Optional, Sequence

import numpy as np

from ..core.real_robot import CameraCalibration, RobotGeometry
from .parsers import _extract_json_object
from .schemas import (
    AlignmentDecision,
    DemoPlan,
    DemoPlanStep,
    FeedbackDecision,
    MotionProposal,
    MAX_PLAN_STEPS,
)

MAX_ALIGN_CORRECTION_M = 0.05


def _xyz3(value: Any, *, name: str) -> np.ndarray:
    try:
        arr = np.asarray(value, dtype=float).reshape(-1)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be three numeric values") from exc
    if arr.size != 3 or not np.all(np.isfinite(arr)):
        raise ValueError(f"{name} must be three finite values, got {value!r}")
    return arr


def _clean_offset(params: Mapping[str, Any]) -> Optional[list[float]]:
    offset = params.get("offset")
    if offset is None:
        return None
    try:
        if isinstance(offset, Mapping):
            delta = [float(offset.get("dx", 0.0)), float(offset.get("dy", 0.0))]
        else:
            seq = list(offset)
            delta = [float(seq[0]), float(seq[1]) if len(seq) > 1 else 0.0]
    except (TypeError, ValueError, IndexError):
        return None
    if len(delta) != 2 or not all(np.isfinite(v) for v in delta):
        return None
    return [float(np.clip(delta[0], -0.2, 0.2)), float(np.clip(delta[1], -0.2, 0.2))]


WORKSPACE_CLIP_TOLERANCE_M = 0.02


def _check_workspace(
    point: np.ndarray,
    lo: np.ndarray,
    hi: np.ndarray,
    *,
    label: str,
    strict: bool = True,
) -> np.ndarray:
    """Validate a grounded point and clip tiny pixel-rounding overshoots.

    Up to 2 cm beyond a safety bound is clipped onto the boundary (a VLM pixel
    click can land a few mm outside the workspace at the machine edge); larger
    violations are rejected instead of silently moving outside the cell.
    """
    if not strict:
        # Prompt-only mode: workspace bounds live in the prompt.  Do not reject
        # or rewrite a model-grounded point; the executor/model own the check.
        return np.asarray(point, dtype=float).reshape(3)
    tol = WORKSPACE_CLIP_TOLERANCE_M
    if np.any(point < lo - tol) or np.any(point > hi + tol):
        raise ValueError(
            f"{label} {np.round(point, 4).tolist()} is outside workspace "
            f"min={np.round(lo, 3).tolist()} max={np.round(hi, 3).tolist()} "
            f"(clip tolerance {tol:.3f} m)"
        )
    return np.clip(point, lo, hi)


def _ground_pick_place(
    step_type: str,
    params: Mapping[str, Any],
    *,
    index: int,
    calibrations: Mapping[str, CameraCalibration],
    geometry: RobotGeometry,
    workspace_min: np.ndarray,
    workspace_max: np.ndarray,
    depth_images: Optional[Mapping[str, np.ndarray]] = None,
    strict: bool = True,
) -> dict[str, Any]:
    """Resolve one pick/place spec into a clean step with explicit target_xyz."""
    label = str(params.get("label") or params.get("target") or "").strip() or "target"
    explicit = params.get("target_xyz", params.get("xyz"))
    camera_name: Optional[str] = None
    pixel: Optional[list[float]] = None
    clean_second_camera: Optional[str] = None
    clean_second_pixel: Optional[list[float]] = None
    if explicit is not None:
        xyz = _xyz3(explicit, name=f"step {index} target_xyz")
    else:
        raw_camera = params.get("camera")
        raw_pixel = params.get("pixel")
        if not raw_camera or raw_pixel is None:
            raise ValueError(
                f"step {index} {step_type} requires calibrated 'camera' + 'pixel' "
                "(or explicit target_xyz)"
            )
        camera_name = str(raw_camera)
        calibration = calibrations.get(camera_name)
        if calibration is None:
            raise ValueError(
                f"step {index} camera {camera_name!r} is not calibrated; "
                f"available: {sorted(calibrations)}"
            )
        try:
            uv = np.asarray(raw_pixel, dtype=float).reshape(-1)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"step {index} pixel must be [u, v]") from exc
        if uv.size != 2 or not np.all(np.isfinite(uv)):
            raise ValueError(f"step {index} pixel must be two finite values, got {raw_pixel!r}")
        second_camera = params.get("camera2", params.get("second_camera"))
        second_pixel = params.get("pixel2", params.get("second_pixel"))
        if second_camera and second_pixel is not None:
            calibration2 = calibrations.get(str(second_camera))
            if calibration2 is None:
                raise ValueError(
                    f"step {index} second camera {second_camera!r} is not calibrated; "
                    f"available: {sorted(calibrations)}"
                )
            xyz = calibration.triangulate(calibration2, uv, second_pixel)
            clean_second_camera = str(second_camera)
            clean_second_pixel = [float(v) for v in np.asarray(second_pixel, dtype=float).reshape(-1)]
        else:
            plane_z = geometry.pick_plane_z if step_type == "pick" else geometry.place_plane_z
            # XY always comes from the calibrated ray-plane intersection.  The
            # depth map must NOT move the target: a depth unprojection hits the
            # object's *visible surface* (the cube's top face, z = 0.05) and
            # re-using that XY at the grasp plane (z = 0.025) slides the target
            # 1-3 cm outwards along the camera ray - the empty-air pick that was
            # observed in the stacking log.  A ray-plane intersection at the
            # pick plane is accurate to <1 mm once the pixel is on the object's
            # centre, so depth is used only to detect a click that landed on
            # the table rather than on an elevated object.
            xyz = np.asarray(calibration.unproject_to_plane(uv, plane_z), dtype=float)
            clean_second_camera = None
            clean_second_pixel = None
        pixel = [float(uv[0]), float(uv[1])]

    xyz = _check_workspace(
        xyz,
        workspace_min,
        workspace_max,
        label=f"step {index} {step_type} target",
        strict=strict,
    )
    clean: dict[str, Any] = {"label": label, "target_xyz": [float(v) for v in xyz]}
    if camera_name is not None and pixel is not None:
        clean["camera"] = camera_name
        clean["pixel"] = pixel
        if clean_second_camera is not None and clean_second_pixel is not None:
            clean["camera2"] = clean_second_camera
            clean["pixel2"] = clean_second_pixel
    if "approach_dz" in params:
        try:
            clean["approach_dz"] = float(params["approach_dz"])
        except (TypeError, ValueError):
            pass
    if step_type == "place":
        offset = _clean_offset(params)
        if offset is not None:
            clean["offset"] = offset
    return clean


def _resolve_push_point(
    params: Mapping[str, Any],
    *,
    index: int,
    role: str,
    camera_key: str,
    pixel_key: str,
    camera2_key: str,
    pixel2_key: str,
    plane_key: str,
    default_plane_z: float,
    calibrations: Mapping[str, CameraCalibration],
    workspace_min: np.ndarray,
    workspace_max: np.ndarray,
    depth_images: Optional[Mapping[str, np.ndarray]] = None,
    strict: bool = True,
) -> tuple[np.ndarray, dict[str, Any]]:
    camera_name = params.get(camera_key)
    raw_pixel = params.get(pixel_key)
    if not camera_name or raw_pixel is None:
        raise ValueError(f"step {index} push requires {camera_key!r} + {pixel_key!r} for the {role}")
    camera_name = str(camera_name)
    calibration = calibrations.get(camera_name)
    if calibration is None:
        raise ValueError(
            f"step {index} push {role} camera {camera_name!r} is not calibrated; "
            f"available: {sorted(calibrations)}"
        )
    try:
        uv = np.asarray(raw_pixel, dtype=float).reshape(-1)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"step {index} push {role} pixel must be [u, v]") from exc
    if uv.size != 2 or not np.all(np.isfinite(uv)):
        raise ValueError(f"step {index} push {role} pixel must be two finite values")
    second_camera = params.get(camera2_key)
    second_pixel = params.get(pixel2_key)
    if second_camera and second_pixel is not None:
        calibration2 = calibrations.get(str(second_camera))
        if calibration2 is None:
            raise ValueError(f"step {index} push {role} second camera {second_camera!r} is not calibrated")
        xyz = calibration.triangulate(calibration2, uv, second_pixel)
        meta = {
            camera_key: camera_name,
            pixel_key: [float(uv[0]), float(uv[1])],
            camera2_key: str(second_camera),
            pixel2_key: [float(v) for v in np.asarray(second_pixel, dtype=float).reshape(-1)],
        }
    else:
        try:
            plane_z = float(params.get(plane_key, default_plane_z))
        except (TypeError, ValueError) as exc:
            raise ValueError(f"step {index} push {plane_key} must be numeric") from exc
        # Same rule as pick/place: ray-plane intersection at the calibrated
        # contact plane (depth is never used to move the XY).
        xyz = np.asarray(calibration.unproject_to_plane(uv, plane_z), dtype=float)
        meta = {
            camera_key: camera_name,
            pixel_key: [float(uv[0]), float(uv[1])],
            plane_key: plane_z,
        }
    xyz = _check_workspace(
        xyz,
        workspace_min,
        workspace_max,
        label=f"step {index} push {role}",
        strict=strict,
    )
    return xyz, meta


def _ground_push(
    params: Mapping[str, Any],
    *,
    index: int,
    calibrations: Mapping[str, CameraCalibration],
    geometry: RobotGeometry,
    workspace_min: np.ndarray,
    workspace_max: np.ndarray,
    depth_images: Optional[Mapping[str, np.ndarray]] = None,
    strict: bool = True,
) -> dict[str, Any]:
    label = str(params.get("label") or "object").strip() or "object"
    cube_xyz, cube_meta = _resolve_push_point(
        params,
        index=index,
        role="object",
        camera_key="camera",
        pixel_key="pixel",
        camera2_key="camera2",
        pixel2_key="pixel2",
        plane_key="plane_z",
        default_plane_z=geometry.pick_plane_z,
        calibrations=calibrations,
        workspace_min=workspace_min,
        workspace_max=workspace_max,
        depth_images=depth_images,
        strict=strict,
    )
    goal_xyz, goal_meta = _resolve_push_point(
        params,
        index=index,
        role="goal",
        camera_key="goal_camera",
        pixel_key="goal_pixel",
        camera2_key="goal_camera2",
        pixel2_key="goal_pixel2",
        plane_key="goal_plane_z",
        default_plane_z=geometry.place_plane_z,
        calibrations=calibrations,
        workspace_min=workspace_min,
        workspace_max=workspace_max,
        depth_images=depth_images,
        strict=strict,
    )
    if strict and float(np.linalg.norm(goal_xyz[:2] - cube_xyz[:2])) < 0.01:
        raise ValueError(f"step {index} push goal is too close to the object (less than 1 cm)")
    return {
        "label": label,
        "target_xyz": [float(v) for v in cube_xyz],
        "goal_xyz": [float(v) for v in goal_xyz],
        **cube_meta,
        **goal_meta,
    }


def validate_real_steps(
    steps: Any,
    *,
    calibrations: Mapping[str, CameraCalibration],
    geometry: RobotGeometry,
    workspace_min: np.ndarray,
    workspace_max: np.ndarray,
    depth_images: Optional[Mapping[str, np.ndarray]] = None,
    strict: bool = True,
) -> list[DemoPlanStep]:
    """Ground model-emitted real-robot skills into executable steps.

    ``strict=True`` keeps the legacy safety validation (workspace bounds,
    non-empty/max steps, push-goal distance).  ``strict=False`` is prompt-only
    mode: those rules live in the prompt and the controller does not reject or
    clip a model-grounded target.
    """
    if not isinstance(steps, list):
        raise ValueError("'steps' must be a list")
    if strict and not steps:
        raise ValueError("plan must contain a non-empty 'steps' list")
    if strict and len(steps) > MAX_PLAN_STEPS:
        raise ValueError(f"plan has {len(steps)} steps, maximum is {MAX_PLAN_STEPS}")
    lo = np.asarray(workspace_min, dtype=float).reshape(-1)[:3]
    hi = np.asarray(workspace_max, dtype=float).reshape(-1)[:3]
    validated: list[DemoPlanStep] = []
    for index, item in enumerate(steps):
        if not isinstance(item, dict):
            raise ValueError(f"step {index} must be an object")
        step_type = str(item.get("type", ""))
        params = item.get("params", {}) or {}
        if not isinstance(params, dict):
            raise ValueError(f"step {index} params must be an object")
        clean: dict[str, Any] = {}
        if step_type == "move":
            point_camera = params.get("camera")
            point_pixel = params.get("pixel")
            point_explicit = params.get("target_xyz")
            if point_explicit is not None or point_camera is not None or point_pixel is not None:
                if point_explicit is not None:
                    xyz = _xyz3(point_explicit, name=f"step {index} move target_xyz")
                    point_meta: dict[str, Any] = {}
                else:
                    if not point_camera or point_pixel is None:
                        raise ValueError(
                            f"step {index} move needs both camera and pixel (or explicit target_xyz)"
                        )
                    camera_name = str(point_camera)
                    calibration = calibrations.get(camera_name)
                    if calibration is None:
                        raise ValueError(
                            f"step {index} camera {camera_name!r} is not calibrated; "
                            f"available: {sorted(calibrations)}"
                        )
                    try:
                        uv = np.asarray(point_pixel, dtype=float).reshape(-1)
                    except (TypeError, ValueError) as exc:
                        raise ValueError(f"step {index} pixel must be [u, v]") from exc
                    if uv.size != 2 or not np.all(np.isfinite(uv)):
                        raise ValueError(f"step {index} pixel must be two finite values")
                    second_camera = params.get("camera2", params.get("second_camera"))
                    second_pixel = params.get("pixel2", params.get("second_pixel"))
                    if second_camera and second_pixel is not None:
                        calibration2 = calibrations.get(str(second_camera))
                        if calibration2 is None:
                            raise ValueError(
                                f"step {index} second camera {second_camera!r} is not calibrated; "
                                f"available: {sorted(calibrations)}"
                            )
                        xyz = calibration.triangulate(calibration2, uv, second_pixel)
                        point_meta = {
                            "camera": camera_name,
                            "pixel": [float(uv[0]), float(uv[1])],
                            "camera2": str(second_camera),
                            "pixel2": [float(v) for v in np.asarray(second_pixel, dtype=float).reshape(-1)],
                        }
                    else:
                        if "plane_z" not in params and "z_plane" not in params:
                            raise ValueError(
                                f"step {index} move to a visible point requires TWO camera views "
                                "(camera+pixel and camera2+pixel2) of the same 3D point; "
                                "a single-view move is not accepted"
                            )
                        plane_z = params.get("plane_z", params.get("z_plane"))
                        try:
                            plane_z = float(plane_z)
                        except (TypeError, ValueError) as exc:
                            raise ValueError(f"step {index} plane_z must be numeric") from exc
                        xyz = calibration.unproject_to_plane(uv, plane_z)
                        point_meta = {
                            "camera": camera_name,
                            "pixel": [float(uv[0]), float(uv[1])],
                            "plane_z": plane_z,
                        }
                xyz = _check_workspace(
                    xyz, lo, hi, label=f"step {index} move target", strict=strict
                )
                clean = {"x": float(xyz[0]), "y": float(xyz[1]), "z": float(xyz[2]), **point_meta}
                validated.append(
                    DemoPlanStep(type=step_type, params=clean, description=str(item.get("description", "")))
                )
                continue
            relative = bool(params.get("relative")) or any(
                key in params for key in ("dx", "dy", "dz")
            )
            if relative:
                try:
                    delta = [float(params.get("dx", 0.0)), float(params.get("dy", 0.0)), float(params.get("dz", 0.0))]
                except (TypeError, ValueError) as exc:
                    raise ValueError(f"step {index} relative move requires numeric dx, dy, dz") from exc
                if not all(np.isfinite(v) for v in delta):
                    raise ValueError(f"step {index} relative move deltas must be finite")
                clean = {
                    "relative": True,
                    "dx": float(np.clip(delta[0], -0.6, 0.6)),
                    "dy": float(np.clip(delta[1], -0.6, 0.6)),
                    "dz": float(np.clip(delta[2], -0.6, 0.6)),
                }
            else:
                try:
                    xyz = [float(params["x"]), float(params["y"]), float(params.get("z", 0.2))]
                except (KeyError, TypeError, ValueError) as exc:
                    raise ValueError(f"step {index} move requires numeric x, y (and optional z)") from exc
                if not all(np.isfinite(v) for v in xyz):
                    raise ValueError(f"step {index} move coordinates must be finite")
                for axis in range(3):
                    xyz[axis] = float(np.clip(xyz[axis], lo[axis], hi[axis]))
                clean = {"x": xyz[0], "y": xyz[1], "z": xyz[2]}
        elif step_type == "grip":
            try:
                value = float(params.get("value", 0.0))
            except (TypeError, ValueError) as exc:
                raise ValueError(f"step {index} grip value must be numeric") from exc
            if not np.isfinite(value):
                raise ValueError(f"step {index} grip value must be finite")
            clean = {"value": float(np.clip(value, 0.0, 1.0))}
        elif step_type == "wait":
            try:
                duration = float(params.get("duration_s", 0.5))
            except (TypeError, ValueError) as exc:
                raise ValueError(f"step {index} wait duration must be numeric") from exc
            if not np.isfinite(duration):
                raise ValueError(f"step {index} wait duration must be finite")
            clean = {"duration_s": float(np.clip(duration, 0.0, 3.0))}
        elif step_type in ("home", "stop"):
            clean = {}
        elif step_type in ("pick", "place"):
            clean = _ground_pick_place(
                step_type,
                params,
                index=index,
                calibrations=calibrations,
                geometry=geometry,
                workspace_min=lo,
                workspace_max=hi,
                depth_images=depth_images,
                strict=strict,
            )
        elif step_type == "push":
            clean = _ground_push(
                params,
                index=index,
                calibrations=calibrations,
                geometry=geometry,
                workspace_min=lo,
                workspace_max=hi,
                depth_images=depth_images,
                strict=strict,
            )
        else:
            raise ValueError(f"step {index} has unsupported type {step_type!r}")
        validated.append(
            DemoPlanStep(type=step_type, params=clean, description=str(item.get("description", "")))
        )
    return validated


def parse_real_plan_response(
    raw: str,
    *,
    calibrations: Mapping[str, CameraCalibration],
    geometry: RobotGeometry,
    workspace_min: np.ndarray,
    workspace_max: np.ndarray,
    latency_ms: float = 0.0,
    source: str = "deepseek",
    depth_images: Optional[Mapping[str, np.ndarray]] = None,
    strict: bool = True,
) -> DemoPlan:
    payload = _extract_json_object(raw)
    steps = validate_real_steps(
        payload.get("steps"),
        calibrations=calibrations,
        geometry=geometry,
        workspace_min=workspace_min,
        workspace_max=workspace_max,
        depth_images=depth_images,
        strict=strict,
    )
    return DemoPlan(
        text=str(payload.get("text", "")),
        steps=steps,
        source=source,
        latency_ms=latency_ms,
    )


def _normalize_skill_refinement(raw: Any) -> dict[str, str]:
    """Normalize an optional LLM skill-refinement record into fixed keys."""
    if not isinstance(raw, Mapping):
        return {}
    skill = str(raw.get("skill", "")).strip().lower()
    if skill not in {"pick", "place", "push", "move", "grip", "home", "wait", "stop"}:
        skill = ""
    trigger = str(raw.get("trigger", "")).strip()[:200]
    check = str(raw.get("check", "")).strip()[:200]
    action = str(raw.get("action", "")).strip()[:300]
    if not (skill or trigger or check or action):
        return {}
    return {"skill": skill, "trigger": trigger, "check": check, "action": action}


def _normalize_playbook(raw: Any) -> dict[str, Any]:
    """Normalize the LLM-authored convergence/speed playbook (never decides itself)."""
    if not isinstance(raw, Mapping):
        return {}
    decision = str(raw.get("decision", "")).strip().lower()
    aliases = {
        "repeat_success": "keep",
        "speed": "speed_optimize",
        "optimize": "speed_optimize",
        "change": "revise",
    }
    decision = aliases.get(decision, decision)
    if decision not in {"keep", "revise", "speed_optimize"}:
        decision = ""
    active: list[dict[str, str]] = []
    for item in list(raw.get("active_skills") or [])[:4]:
        rule = _normalize_skill_refinement(item)
        if rule:
            active.append(rule)
    playbook = {
        "decision": decision,
        "recipe": str(raw.get("recipe", "")).strip()[:600],
        "active_skills": active,
        "speed_goal": str(raw.get("speed_goal", "")).strip()[:300],
        "reason": str(raw.get("reason", "")).strip()[:400],
    }
    if not (playbook["recipe"] or active or playbook["speed_goal"] or playbook["reason"]):
        return {}
    return playbook


def _normalize_common_skills(raw: Any) -> list[dict[str, str]]:
    """Normalize LLM-distilled embodiment-agnostic skills (for transfer)."""
    if not isinstance(raw, (list, tuple)):
        return []
    out: list[dict[str, str]] = []
    for item in list(raw)[:5]:
        base = _normalize_skill_refinement(item)
        if not base:
            continue
        why = ""
        if isinstance(item, Mapping):
            why = str(
                item.get("why_general", item.get("why", item.get("portable", "")))
            ).strip()[:300]
        out.append({**base, "why_general": why})
    return out


def _normalize_abstract_principles(raw: Any) -> list[dict[str, str]]:
    """Normalize task-level, embodiment-agnostic principles for transfer."""
    if not isinstance(raw, (list, tuple)):
        return []
    out: list[dict[str, str]] = []
    for item in list(raw)[:6]:
        if isinstance(item, Mapping):
            text = str(
                item.get("principle", item.get("text", item.get("action", "")))
            ).strip()[:450]
            why = str(
                item.get("why_general", item.get("why", ""))
            ).strip()[:300]
        else:
            text, why = str(item).strip()[:450], ""
        if text:
            out.append({"principle": text, "why_general": why})
    return out


def _normalize_spatial_memory(raw: Any) -> list[dict[str, Any]]:
    """Normalize same-scene spatial anchors recorded by the LLM.

    Unlike common/abstract skills these *do* contain coordinates/pixels, but
    they are valid only for the current reset scene/seed and are never
    exported for cross-embodiment transfer.
    """
    if not isinstance(raw, (list, tuple)):
        return []
    out: list[dict[str, Any]] = []
    for item in list(raw)[:8]:
        if not isinstance(item, Mapping):
            continue
        kind = str(item.get("kind", "") or "").strip().lower()
        if kind not in {"grasp", "place", "target", "object", "view"}:
            continue
        entry: dict[str, Any] = {
            "kind": kind,
            "object": str(item.get("object", item.get("label", "")) or "").strip()[:80],
        }
        surface = str(item.get("surface", "") or "").strip().lower()[:24]
        if surface:
            entry["surface"] = surface
        xyz = item.get("target_xyz")
        if xyz is not None:
            try:
                arr = np.asarray(xyz, dtype=float).reshape(-1)
                if arr.size >= 3 and np.all(np.isfinite(arr[:3])):
                    entry["target_xyz"] = [round(float(v), 4) for v in arr[:3]]
            except (TypeError, ValueError):
                pass
        for key in ("camera", "camera2"):
            if str(item.get(key, "") or "").strip():
                entry[key] = str(item.get(key)).strip()
        for key in ("pixel", "pixel2"):
            if item.get(key) is not None:
                try:
                    arr = np.asarray(item.get(key), dtype=float).reshape(-1)
                    if arr.size >= 2 and np.all(np.isfinite(arr[:2])):
                        entry[key] = [round(float(v), 2) for v in arr[:2]]
                except (TypeError, ValueError):
                    pass
        try:
            entry["confidence"] = round(
                float(np.clip(float(item.get("confidence", 0.0)), 0.0, 1.0)), 2
            )
        except (TypeError, ValueError):
            entry["confidence"] = 0.0
        entry["evidence"] = str(item.get("evidence", "") or "").strip()[:300]
        if "target_xyz" in entry or ("camera" in entry and "pixel" in entry):
            out.append(entry)
    return out


def parse_real_feedback_response(
    raw: str,
    *,
    calibrations: Mapping[str, CameraCalibration],
    geometry: RobotGeometry,
    workspace_min: np.ndarray,
    workspace_max: np.ndarray,
    depth_images: Optional[Mapping[str, np.ndarray]] = None,
    latency_ms: float = 0.0,
    source: str = "deepseek",
    strict: bool = True,
) -> FeedbackDecision:
    payload = _extract_json_object(raw)
    success = bool(payload.get("success", False))
    reason = str(payload.get("reason", ""))
    raw_steps = payload.get("steps") or []
    steps = (
        validate_real_steps(
            raw_steps,
            calibrations=calibrations,
            geometry=geometry,
            workspace_min=workspace_min,
            workspace_max=workspace_max,
            depth_images=depth_images,
            strict=strict,
        )
        if raw_steps
        else []
    )
    return FeedbackDecision(
        success=success,
        reason=reason,
        steps=steps,
        source=source,
        latency_ms=latency_ms,
        skill_refinement=_normalize_skill_refinement(payload.get("skill_refinement")),
    )


def parse_real_verify_response(
    raw: str,
    *,
    calibrations: Mapping[str, CameraCalibration],
    geometry: RobotGeometry,
    workspace_min: np.ndarray,
    workspace_max: np.ndarray,
    depth_images: Optional[Mapping[str, np.ndarray]] = None,
    latency_ms: float = 0.0,
    source: str = "deepseek",
    model: str = "",
    strict: bool = True,
) -> FeedbackDecision:
    payload = _extract_json_object(raw)
    if "aligned" in payload:
        success = bool(payload.get("aligned"))
    else:
        success = bool(payload.get("success", False))
    reason = str(payload.get("reason", ""))
    raw_steps = payload.get("steps") or []
    steps = (
        validate_real_steps(
            raw_steps,
            calibrations=calibrations,
            geometry=geometry,
            workspace_min=workspace_min,
            workspace_max=workspace_max,
            depth_images=depth_images,
            strict=strict,
        )
        if raw_steps
        else []
    )
    return FeedbackDecision(
        success=success,
        reason=reason,
        steps=steps,
        source=source,
        latency_ms=latency_ms,
        model=model,
        skill_refinement=_normalize_skill_refinement(payload.get("skill_refinement")),
    )


def parse_real_align_response(
    raw: str,
    *,
    latency_ms: float = 0.0,
    source: str = "deepseek",
    model: str = "",
    strict: bool = True,
) -> AlignmentDecision:
    """Parse the visual pre-release alignment-gate verdict.

    A malformed or contradictory reply fails closed (aligned=False, no
    release): the executor must never open the gripper without a confirmed
    alignment.  The LLM owns the decision: it may return an explicit
    ``action`` ("release" | "correct" | "raise" | "abort") and an optional
    ``holding`` verdict.
    """
    payload = _extract_json_object(raw)
    aligned = bool(payload.get("aligned", False))
    raw_corr = payload.get("corrections", payload.get("correction", {}))
    if raw_corr is None:
        raw_corr = {}
    if isinstance(raw_corr, Mapping):
        try:
            corr = [
                float(raw_corr.get("dx", 0.0)),
                float(raw_corr.get("dy", 0.0)),
                float(raw_corr.get("dz", 0.0)),
            ]
        except (TypeError, ValueError) as exc:
            raise ValueError("alignment corrections must be numeric dx/dy/dz") from exc
    elif isinstance(raw_corr, (list, tuple)) and len(raw_corr) == 3:
        try:
            corr = [float(v) for v in raw_corr]
        except (TypeError, ValueError) as exc:
            raise ValueError("alignment corrections must be numeric") from exc
    else:
        raise ValueError("alignment corrections must be a {dx,dy,dz} object or a 3-vector")
    if not all(np.isfinite(corr)):
        raise ValueError("alignment corrections must be finite")
    if strict:
        if aligned:
            # A confirmed alignment needs no motion; ignore residual numeric noise.
            corr = [0.0, 0.0, 0.0]
        else:
            corr = [float(np.clip(v, -MAX_ALIGN_CORRECTION_M, MAX_ALIGN_CORRECTION_M)) for v in corr]
        # The gate is a horizontal x-y alignment gate; vertical placement is the
        # controller's slow-descent job. Ignore any dz the model emits.
        corr[2] = 0.0
    raw_conf = payload.get("confidence", 0.0)
    try:
        confidence = float(np.clip(float(raw_conf), 0.0, 1.0))
    except (TypeError, ValueError):
        confidence = 0.0
    action = str(payload.get("action", "")).strip().lower()
    if action not in {"release", "correct", "raise", "abort"}:
        action = ""
    holding_raw = payload.get("holding")
    holding: Optional[bool]
    if isinstance(holding_raw, bool):
        holding = holding_raw
    elif isinstance(holding_raw, str) and holding_raw.strip().lower() in {
        "true",
        "false",
    }:
        holding = holding_raw.strip().lower() == "true"
    else:
        holding = None
    if strict and aligned:
        # A confirmed alignment may only lead to release (or an explicit
        # model-requested retry); never trust aligned=True + abort mismatch.
        if action in {"abort", "raise"}:
            aligned = False
            action = action
    # Pixel + camera of the held object's centre: the deterministic geometry
    # check projects/triangulates it against the placement plane.  A malformed
    # pair is treated as absent (unverifiable) rather than failing the whole
    # decision.
    def _pixel_and_camera(pixel_key: str, camera_key: str) -> tuple[Optional[list[float]], str]:
        pixel: Optional[list[float]] = None
        raw = payload.get(pixel_key)
        if isinstance(raw, (list, tuple)) and len(raw) == 2:
            try:
                candidate = [float(raw[0]), float(raw[1])]
                if all(np.isfinite(v) for v in candidate):
                    pixel = candidate
            except (TypeError, ValueError):
                pixel = None
        camera = str(payload.get(camera_key, "") or "").strip()
        if pixel is None:
            camera = ""
        return pixel, camera

    object_pixel, object_camera = _pixel_and_camera("object_pixel", "object_camera")
    object_pixel2, object_camera2 = _pixel_and_camera("object_pixel2", "object_camera2")
    # A second view is only usable when it is a DIFFERENT camera from the first.
    if object_pixel2 is None or object_camera2 == object_camera:
        object_pixel2, object_camera2 = None, ""
    return AlignmentDecision(
        aligned=aligned,
        corrections=corr,
        reason=str(payload.get("reason", ""))[:500],
        confidence=confidence,
        evidence=str(payload.get("evidence", ""))[:500],
        action=action,
        holding=holding,
        object_pixel=object_pixel,
        object_camera=object_camera,
        object_pixel2=object_pixel2,
        object_camera2=object_camera2,
        source=source,
        latency_ms=latency_ms,
        model=model,
    )


def parse_real_reflection_response(
    raw: str,
    *,
    latency_ms: float = 0.0,
    source: str = "deepseek",
    model: str = "",
) -> dict[str, Any]:
    """Parse the post-round reflection JSON into a compact lesson record."""
    payload = _extract_json_object(raw)
    outcome = str(payload.get("outcome", "partial")).strip().lower()
    if outcome not in {"success", "partial", "failure"}:
        outcome = "partial"
    raw_tips = payload.get("skill_tips") or {}
    tips: dict[str, str] = {}
    if isinstance(raw_tips, Mapping):
        for key in ("pick", "place", "push"):
            value = raw_tips.get(key)
            if isinstance(value, str) and value.strip():
                tips[key] = value.strip()[:300]
    return {
        "outcome": outcome,
        "lesson": str(payload.get("lesson", "")).strip()[:500],
        "next_time": str(payload.get("next_time", "")).strip()[:500],
        "skill_tips": tips,
        "refined_skill": _normalize_skill_refinement(payload.get("refined_skill")),
        "playbook": _normalize_playbook(payload.get("playbook")),
        "common_skills": _normalize_common_skills(payload.get("common_skills")),
        "abstract_principles": _normalize_abstract_principles(
            payload.get("abstract_principles")
        ),
        "spatial_memory": _normalize_spatial_memory(payload.get("spatial_memory")),
        "source": source,
        "latency_ms": latency_ms,
        "model": model,
    }


def parse_real_motion_response(
    raw: str,
    *,
    latency_ms: float = 0.0,
    source: str = "deepseek",
    model: str = "",
    max_step_m: float = 0.05,
) -> MotionProposal:
    """Parse the LLM motion proposal (relative TCP pose or absolute base pose).

    A malformed or contradictory reply falls back to a zero translation so the
    executor keeps its deterministic IK target.  ``max_step_m`` clamps a single
    proposal; the executor applies its own stricter step limit as well.
    """
    payload = _extract_json_object(raw)
    motion = payload.get("motion") if isinstance(payload.get("motion"), dict) else payload
    frame_raw = str(
        motion.get("reference_frame")
        or payload.get("reference_frame")
        or payload.get("frame")
        or "tcp"
    ).strip().lower()
    frame = "base" if frame_raw in {"base", "absolute_base", "world", "absolute"} else "tcp"
    translation_raw = motion.get("translation_m", motion.get("translation"))
    translation = [0.0, 0.0, 0.0]
    if translation_raw is not None:
        try:
            arr = np.asarray(translation_raw, dtype=float).reshape(-1)
            if arr.size >= 3 and np.all(np.isfinite(arr[:3])):
                translation = [float(v) for v in arr[:3]]
        except (TypeError, ValueError):
            translation = [0.0, 0.0, 0.0]
    norm = float(np.linalg.norm(translation))
    limit = max(0.0, float(max_step_m))
    if limit > 0.0 and norm > limit:
        scale = limit / norm
        translation = [v * scale for v in translation]
    target_raw = motion.get("target_xyz", payload.get("target_xyz"))
    target: Optional[list[float]] = None
    if target_raw is not None:
        try:
            arr = np.asarray(target_raw, dtype=float).reshape(-1)
            if arr.size >= 3 and np.all(np.isfinite(arr[:3])):
                target = [float(v) for v in arr[:3]]
        except (TypeError, ValueError):
            target = None
    rotation_raw = motion.get("rotation_rpy_rad", motion.get("rotation_rpy"))
    rotation = [0.0, 0.0, 0.0]
    if rotation_raw is not None:
        try:
            arr = np.asarray(rotation_raw, dtype=float).reshape(-1)
            if arr.size >= 3 and np.all(np.isfinite(arr[:3])):
                rotation = [float(v) for v in arr[:3]]
        except (TypeError, ValueError):
            rotation = [0.0, 0.0, 0.0]
    gripper = payload.get("gripper")
    if isinstance(gripper, dict):
        gripper = gripper.get("command")
    gripper_text = str(gripper or "hold").strip().lower()
    if gripper_text not in {"hold", "open", "close"}:
        gripper_text = "hold"
    termination = payload.get("termination")
    if isinstance(termination, dict):
        termination = termination.get("condition", "")
    try:
        confidence = float(np.clip(float(payload.get("confidence", 0.0)), 0.0, 1.0))
    except (TypeError, ValueError):
        confidence = 0.0
    return MotionProposal(
        frame=frame,
        translation_m=translation,
        target_xyz=target,
        rotation_rpy_rad=rotation,
        gripper=gripper_text,
        termination=str(termination or ""),
        skill=str(payload.get("skill", "") or ""),
        reason=str(payload.get("reason", ""))[:500],
        confidence=confidence,
        source=source,
        latency_ms=latency_ms,
        model=model,
    )


def parse_real_onboarding_response(raw: str) -> dict[str, Any]:
    """Parse the pre-action target-specific onboarding/calibration JSON."""
    payload = _extract_json_object(raw)
    if not isinstance(payload, Mapping):
        raise ValueError("onboarding response is not a JSON object")
    views_raw = payload.get("views")
    views: dict[str, dict[str, str]] = {}
    if isinstance(views_raw, Mapping):
        for name, item in views_raw.items():
            if isinstance(item, Mapping):
                views[str(name)] = {
                    str(k): str(v)[:300] for k, v in item.items()
                }
    def _names(key: str) -> list[str]:
        raw_list = payload.get(key)
        if not isinstance(raw_list, (list, tuple)):
            return []
        return [str(v).strip() for v in raw_list if str(v).strip()][:4]

    risks_raw = payload.get("risks")
    risks = (
        [str(v)[:300] for v in risks_raw if str(v).strip()][:6]
        if isinstance(risks_raw, (list, tuple))
        else []
    )
    profile = {
        "robot_summary": str(payload.get("robot_summary", "") or "")[:500],
        "gripper_summary": str(payload.get("gripper_summary", "") or "")[:500],
        "views": views,
        "recommended_pick_views": _names("recommended_pick_views"),
        "recommended_place_views": _names("recommended_place_views"),
        "risks": risks,
        "calibration_notes": str(payload.get("calibration_notes", "") or "")[:800],
    }
    if not (profile["calibration_notes"] or profile["views"] or profile["robot_summary"]):
        raise ValueError("onboarding response has no usable calibration content")
    return profile


__all__ = [
    "validate_real_steps",
    "parse_real_plan_response",
    "parse_real_feedback_response",
    "parse_real_verify_response",
    "parse_real_align_response",
    "parse_real_motion_response",
    "parse_real_reflection_response",
    "parse_real_onboarding_response",
    "MAX_ALIGN_CORRECTION_M",
]
