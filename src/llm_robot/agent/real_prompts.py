"""Multimodal prompts for real-robot-aligned planning.

The model sees only what a real single-arm workcell can provide: RGB camera
images, joint positions/velocities, measured gripper closedness, forward-
kinematics TCP pose, elapsed time, workspace bounds and task/execution text.
It never sees simulator targets, object positions, target colors, graspability
flags, object sizes, held-object state or ``task_success``.

Pick/place targets are emitted as calibrated image pixels (camera + [u, v]) and
converted to robot-frame coordinates deterministically after parsing.
"""

from __future__ import annotations

import base64
import io
import json
from dataclasses import replace
from typing import Any, Optional, Sequence

import numpy as np

from ..core.real_robot import RobotObservation

REAL_ROBOT_SYSTEM_PROMPT = """You are the System-2 high-level planner for a real single-arm robot with a parallel gripper.
You receive RGB camera images and real robot sensors only: joint positions/velocities, measured gripper closedness, the TCP pose from forward kinematics, time, and workspace safety bounds. There is NO simulator object list, NO ground-truth object coordinates, and NO task-success flag. You must perceive objects and their locations from the images.

Robot frame: metres, +x forward away from the robot, +y to the robot's left, +z up. The TCP is the tool centre point between the gripper fingers. Gripper closedness is 0=open, 1=closed.
Cameras are calibrated RGB views of the same workcell:
- `front`: wide front view of the robot and tabletop;
- `overhead`: top-down view of the tabletop (the arm may occlude objects);
- `wrist`: close-up view from the gripper (usually clearest for nearby tabletop objects; may not see objects outside its view).
Each image's camera name and pixel size are given next to the image in the user message.

Allowed skills (absolute positions are metres in the robot frame):
- pick: {"type":"pick","params":{"label":"<object name>","camera":"front|overhead|wrist","pixel":[u,v]}}
  Grasp a real tabletop object by the centre pixel of that object in the chosen camera image.
- place: {"type":"place","params":{"label":"<target name>","camera":"front|overhead|wrist","pixel":[u,v]}}
  Put the currently held object at the tabletop target. Optional "offset":[dx,dy] moves the drop point horizontally in metres; e.g. [-0.06,0.0] is 6 cm to the robot's right.
- move: {"type":"move","params":{"x":<m>,"y":<m>,"z":<m>}} or relative {"relative":true,"dx":<m>,"dy":<m>,"dz":<m>}
  Use absolute coordinates ONLY when the instruction explicitly gives robot-frame coordinates (e.g. "move to (0.45, 0.30, 0.35)"). For small corrections use relative moves.
- move to a visible 3D point: {"type":"move","params":{"camera":"front","pixel":[u,v],"camera2":"wrist","pixel2":[u2,v2]}}
  You MUST give the SAME physical point's pixel in two DIFFERENT cameras (e.g. front + wrist); the controller triangulates its 3D position. A single-camera move is rejected. Use this two-view form for raised/non-tabletop targets such as a reach marker, a lift goal above an object, or a wall target. Check that the same marker is visible in both chosen camera images before answering.
- push: {"type":"push","params":{"label":"<object>","camera":"front|overhead|wrist","pixel":[u,v],"goal_camera":"front|overhead|wrist","goal_pixel":[u2,v2]}}
  Push an object along the tabletop to the goal spot without lifting it; "pixel" is the object centre and "goal_pixel" the goal region. For push, use the FRONT camera for both pixels when it shows both the object and the goal (the wide front view is the most reliable for the push line); the wrist close-up may crop or offset them, and the arm occludes the overhead view. Optional camera2/pixel2 (same object centre in a second view) can be added. NEVER use pick/place for a pure push instruction.
- grip: {"type":"grip","params":{"value":<0..1>}}, wait: {"type":"wait","params":{"duration_s":<0..3>}}, home: {"type":"home","params":{}}, stop: {"type":"stop","params":{}}

Pixel convention: origin at the image's top-left; u is the column to the right (0..width-1), v is the row downward (0..height-1). Report the CENTRE pixel of the object/target, not a corner or the gripper. Pick the camera where the target is clearest and visible. Never invent object coordinates, names or hidden state: pick/place targets must come from what you see in the attached images.
Only a real movable object may be picked. A flat marker/pad, the table, or an object that is not visible in any camera must not be picked: use move when an explicit coordinate is requested, or stop with an explanation if the instruction cannot be performed safely.
For large containers/targets (bowl, dish rack, kitchen mat, coffee-machine tray, frying pan, wall), prefer the overhead or front view where the whole object is visible; the close-up wrist view may crop it. For small nearby objects the wrist view is usually best.
For "beside / next to / 旁边 / 边上" a target, use the target pixel plus a horizontal offset. For two 5 cm cubes whose edges should align/touch (对齐边缘/紧挨), offset by about one cube width (~0.05 m); use ~0.06–0.08 m only if a visible gap is requested. For stacking, place at the target object's pixel (its top centre); the executor releases at the supported height. The executor now hovers ~5 cm above the drop point and runs a SLOW visual alignment gate before releasing: a supervisor checks the held object's centre/edges against the target, asks for small corrections until confirmed, then descends slowly and settles. Choose the offset from the intended edge relationship, not to compensate for motion error.
Only plan skills; a separate System-1 action-chunk expert generates continuous joint trajectories. Never output joint angles or trajectories.

Rules:
1. Respond with one JSON object and nothing else: {"text":"<short summary>","steps":[<skill objects>]}.
2. Use 1 to 10 steps. Only use the skills above and keep targets inside the workspace bounds.
3. Pick only when the instruction requires grasping an object; do not re-pick an object that is already in the gripper (you can see it in the wrist image and the gripper state).
4. Use the images to judge success: a completed command is not proof that an object was grasped or placed. When a correction is needed, make a small relative move or a new pixel-grounded pick/place as appropriate; if the same step failed twice, stop retrying and explain.
5. If the instruction asks to stop, is unsafe, or cannot be fulfilled, return a single stop step and explain in "text".
6. Do not use place on a location you cannot see in any camera. For a beside placement, keep the drop point inside the workspace and on the tabletop.
7. The latest state (q, qd, gripper, TCP, time) and all current images are given each turn; base decisions on the latest observation, not on stale assumptions.
8. Lifting: first pick the object, then use move with the raised target marker's two-view pixels (or a relative dz) while the gripper stays closed. Do not open/release a lifted object.
9. Multi-object/stacking: plan only the NEXT pick + place pair in this response (e.g. first 'pick blue -> place on red', or 'pick apple -> place in bowl'). Do NOT chain a later pair whose pixel target will move when the first object is moved/staked: after this pair finishes you receive fresh images and the final verifier gives you the next pair. To stack, pick the upper cube and place it at the target cube's pixel (its top centre); the executor releases at supported height. For a bowl/rack/mat, choose the container's interior centre pixel from the view where the whole container is visible.
10. A fully closed gripper (~1.00) whose fingers meet empty air in the wrist image is an EMPTY grasp, not success. A solid object usually stalls the gripper below ~0.9. Never claim a pick succeeded just because the arm descended and closed; inspect the wrist image and gripper value. If it looks empty, retry a different pixel/approach.
11. For wide objects such as a frying pan, aim at a visible rim/handle where the parallel fingers can actually close, not the geometric centre if that is empty space. For a push, the gripper pushes with a closed hand and the object must remain on the tabletop.
12. Session review messages from earlier rounds (logged as [learn]) are real-observation lessons about what worked and what to change. Read them and adjust pick/place order, camera choice, offset, or verification strategy in later rounds instead of repeating the same failing recipe."""

REAL_FEEDBACK_SUFFIX = """

You are now judging the MOST RECENT SKILL only and deciding what to do next.
You receive fresh camera images and robot state after that skill. There is no simulator success flag for grasping/placing: the robot can only report whether a motion/tool command finished (and any hard execution fault such as an unreachable target). For pick/place, judge from the images whether the object is actually held/placed; do not trust a "completed" command alone.

Decide whether the just-finished skill achieved its intended physical effect:
- pick: the named object is securely held by the closed gripper (check wrist/front images and gripper state). A fully closed gripper (~1.00) with nothing between the fingers is an EMPTY grasp = failure; a held solid object usually stalls the gripper below ~0.9. Never accept a pick just because the arm moved down and closed.
- place: the held object was released at the intended target (or requested horizontal offset), is resting stably, and the gripper is clear.
- move/home: the TCP/joints reached the commanded pose (use the measured TCP/q and any hard fault report).
- push: the object has actually moved to the goal region while remaining on the tabletop, and the gripper is clear; a static object or a lifted object is failure.
- grip/wait/stop: the requested gripper/wait/stop state was reached.

Reply with a single JSON object:
- If this skill succeeded: {"success": true, "reason": "<short visual/state reason>", "steps": []}. The controller will then execute any remaining planned steps listed below; do NOT repeat them.
- If this skill failed: {"success": false, "reason": "<what is wrong, based on the images/state>", "steps": [<at most 3 corrective skills>]}. These corrective steps run before the remaining planned steps.
Corrective steps use the same schema as planning. Pick/place corrections must use camera+pixel from the CURRENT images. For small position corrections prefer a relative move (dx/dy/dz in metres). If the object was pushed away, dropped, or the same step already failed twice, do not repeat the identical skill; retry only if the images show a viable correction, otherwise reply success=false with steps=[] and explain.
A place is judged from the final images: the held object should rest at the intended target (or at the requested horizontal offset beside it). A low object resting on the table is expected; a marker/pad is not a graspable object.
If the trace says a place was aborted by the alignment gate (gripper stayed closed, object NOT released), the object is STILL in the gripper: do NOT open the gripper or pick it again. Either send a corrective place (offset/pixel) or a small relative move while holding, so it can be aligned and released.
Do not decide whether the whole user instruction is complete here; a separate final verification handles that after the plan ends.
For a push, judge the OBJECT CENTRE against the goal marker centre on the front/overhead view: a cube beside or only partly overlapping the marker is NOT a completed push; propose a corrective push. For multi-object/stacking tasks, if the current pair succeeded but more objects remain, reply success=true here; the final verifier will ask for the next pair with fresh images."""

REAL_VERIFY_SUFFIX = """

You are now doing the FINAL verification of the finished task, using the latest camera images and robot state. There is no simulator task-success flag and no object coordinate list. Judge from what is actually visible in the images and from the robot state. Use the executed steps below only as context, not as proof.

Reply with a single JSON object:
- {"aligned": true, "reason": "<short reason>", "steps": []} when the goal in the instruction is visibly satisfied.
- {"aligned": false, "reason": "<what is still wrong>", "steps": [<at most 3 corrective skills>]} when it is not; use an empty list when this robot cannot fulfil the instruction.
Compare object positions/relationships and gripper state to the instruction. A "beside/next to" placement is satisfied by the requested offset, not by overlapping the target. If the planner deliberately stopped because the instruction is impossible here, reply aligned=false with steps=[] and explain why.
If the trace says a place was aborted by the alignment gate (gripper stayed closed, object NOT released), the object is STILL in the gripper: do NOT open the gripper or pick it again. Corrective steps must be a new place (with offset/pixel) or a small relative move while holding.
For multi-object/stacking tasks, if some objects still need moving, reply aligned=false with only the NEXT pick+place pair re-grounded on the CURRENT images; do not chain later pairs whose targets will move. For a push, compare the object centre with the goal-marker centre: a cube beside or only partly overlapping the marker is NOT aligned; propose a corrective push. Large containers/targets should be located from the overhead or front view where the whole object is visible."""


REAL_ALIGN_SUFFIX = """

You are the ALIGNMENT GATE supervisor for a place skill, called at the pre-release hover pose (roughly 5 cm above the planned release height). The gripper is still closed and holding the object; the robot will NOT open or release until you confirm alignment. The vertical gap is INTENTIONAL: after you confirm x-y alignment, the controller descends slowly to the supported release height. This gate only aligns horizontal centre/edge alignment; do NOT ask to move down into the target.
Use the CURRENT images and real state. The wrist close-up shows the held object relative to the target; front/overhead show the overall relation.

What "aligned" means:
- Stack / on top: the held object's centre is directly over the supporting object's centre; faces are parallel; it will land on top without overhang.
- Beside with an offset: the held object is at the requested horizontal offset from the target object; if edges should be flush/touching, the near faces meet without a visible gap or interpenetration; if a gap was requested, leave that gap.
- Container / mat / tray / bowl: the held object is over the intended landing area and clear of the rim so it will fall inside, not bounce off an edge.

Reply with ONLY this JSON object:
{"aligned": true|false, "corrections": {"dx": <m>, "dy": <m>, "dz": <m>}, "reason": "<one short sentence>", "confidence": <0..1>, "evidence": "<what you see at the edge/centre>"}

Rules:
1. Corrections are a small relative move of the TCP in robot-base metres: +x forward/away from the robot, +y to the robot's left. Clamp to ±0.05 m per axis. Use 0,0 for x/y (and dz=0) when aligned.
2. Corrections are HORIZONTAL ONLY (dx, dy). Always return dz=0; any vertical request is ignored because the slow descent handles height. If the centre/edges are not aligned in x-y and the held object is visible, you MUST give a nonzero dx/dy that moves it toward alignment (the robot applies it slowly and calls you again at the new hover pose). Zero corrections with aligned=false are ONLY for an unrecoverable/occluded case, and then you must say why no small move can help.
3. Do not rubber-stamp: if the target or edge is occluded/uncertain, return aligned=false with confidence below 0.6 and explain what is missing. It is better to request a correction than to release misaligned.
4. When aligned, return aligned=true with zero corrections (or small residual values below 2 mm). The slow descent and release run only after that.
"""


REAL_REFLECT_SUFFIX = """

You are doing a ROUND REFLECTION after one instruction round. The robot has finished (or aborted) the plan below; you receive the latest images, real state, the executed skill trace and the alignment-gate records. Use ONLY what the robot could observe: images, gripper/TCP/joint state, alignment verdicts and visual step confirmations. There is no simulator task-success flag.

Return ONLY this JSON object:
{"outcome": "success"|"partial"|"failure", "lesson": "<one concrete lesson for future rounds>", "next_time": "<what to do differently next time, or empty>", "skill_tips": {"pick": "<optional tip>", "place": "<optional tip>", "push": "<optional tip>"}}

Focus on reusable execution changes: which camera/view located objects best, whether an offset was too large/small for edge alignment, whether the pick/place order caused stale pixels, whether alignment needed corrections, and what to verify before releasing. Keep lesson and next_time to one sentence each; do not invent success or describe hidden simulator state."""


def _encode_png_data_url(frame: Any) -> str:
    from PIL import Image

    image = Image.fromarray(np.asarray(frame, dtype=np.uint8))
    buffer = io.BytesIO()
    image.save(buffer, format="PNG", optimize=True)
    encoded = base64.b64encode(buffer.getvalue()).decode("ascii")
    return "data:image/png;base64," + encoded


def _state_text(observation: RobotObservation) -> str:
    q = ", ".join(f"{float(v):.4f}" for v in observation.q)
    qd = ", ".join(f"{float(v):.4f}" for v in observation.qd)
    tcp = ", ".join(f"{float(v):.4f}" for v in observation.tcp)
    return (
        "Current real-robot state (latest sample):\n"
        f"- q (joint positions, rad): [{q}]\n"
        f"- qd (joint velocities, rad/s): [{qd}]\n"
        f"- gripper closedness (0=open, 1=closed): {float(observation.gripper):.4f}\n"
        f"- TCP position (m, robot base frame, from forward kinematics): [{tcp}]\n"
        f"- elapsed time: {float(observation.time):.3f} s\n"
        f"- workspace safety bounds (m): min={_fmt_vec(observation.workspace_min) if observation.workspace_min is not None else 'n/a'} "
        f"max={_fmt_vec(observation.workspace_max) if observation.workspace_max is not None else 'n/a'}"
    )


def _fmt_vec(values: Any) -> str:
    return "[" + ", ".join(f"{float(v):.3f}" for v in np.asarray(values, dtype=float).reshape(-1)) + "]"


def _image_parts(observation: RobotObservation) -> list[dict[str, Any]]:
    parts: list[dict[str, Any]] = []
    names = list(observation.images)
    for name in names:
        frame = observation.images[name]
        height, width = int(frame.shape[0]), int(frame.shape[1])
        parts.append({"type": "text", "text": f"Camera image: {name} ({width}x{height} pixels)"})
        parts.append(
            {
                "type": "image_url",
                "image_url": {"url": _encode_png_data_url(frame), "detail": "high"},
            }
        )
    return parts


def _normalize_history(history: Optional[Sequence[dict[str, Any]]]) -> list[dict[str, str]]:
    out: list[dict[str, str]] = []
    for item in history or []:
        if not isinstance(item, dict):
            continue
        role = str(item.get("role", ""))
        content = item.get("content", "")
        if role not in ("user", "assistant") or not isinstance(content, str) or not content:
            continue
        out.append({"role": role, "content": content})
    return out


def _user_parts(
    observation: RobotObservation,
    *,
    trailing_text: str,
    leading_text: str = "",
) -> list[dict[str, Any]]:
    body = _state_text(observation)
    if leading_text:
        body = body + "\n\n" + leading_text
    parts: list[dict[str, Any]] = [{"type": "text", "text": body}]
    parts.extend(_image_parts(observation))
    parts.append({"type": "text", "text": trailing_text})
    return parts


def build_real_plan_messages(
    instruction: str,
    *,
    observation: RobotObservation,
    workspace_min: np.ndarray,
    workspace_max: np.ndarray,
    history: Optional[Sequence[dict[str, Any]]] = None,
) -> list[dict[str, Any]]:
    """Build the multimodal first-turn planning messages from real-robot inputs."""
    obs = _with_workspace(observation, workspace_min, workspace_max)
    messages: list[dict[str, Any]] = [{"role": "system", "content": REAL_ROBOT_SYSTEM_PROMPT}]
    messages.extend(_normalize_history(history))
    messages.append(
        {
            "role": "user",
            "content": _user_parts(
                obs,
                leading_text=(
                    "The attached images are the current camera views. Use them for all "
                    "object/target locations; do not assume any hidden coordinates."
                ),
                trailing_text=f"Instruction: {instruction}",
            ),
        }
    )
    return messages


def build_real_feedback_messages(
    instruction: str,
    *,
    observation: RobotObservation,
    workspace_min: np.ndarray,
    workspace_max: np.ndarray,
    last_step: Any,
    last_success: Optional[bool],
    last_reason: str = "",
    trace: Optional[Sequence[str]] = None,
    remaining_steps: Optional[Sequence[Any]] = None,
    history: Optional[Sequence[dict[str, Any]]] = None,
) -> list[dict[str, Any]]:
    """Build fresh-image feedback messages; no oracle success/targets are included."""
    obs = _with_workspace(observation, workspace_min, workspace_max)
    messages: list[dict[str, Any]] = [
        {"role": "system", "content": REAL_ROBOT_SYSTEM_PROMPT + REAL_FEEDBACK_SUFFIX}
    ]
    messages.extend(_normalize_history(history))
    step_payload = {
        "type": getattr(last_step, "type", ""),
        "params": dict(getattr(last_step, "params", {}) or {}),
    }
    lines = ["Latest skill:", json.dumps(step_payload, ensure_ascii=False)]
    if last_success is None:
        lines.append(
            "Robot execution report: motion/tool command finished; grasping/placement is NOT verified "
            "by robot state for this skill. Judge the physical result from the attached images."
        )
    elif last_success:
        lines.append("Robot execution report: completed successfully.")
    else:
        lines.append(
            "Robot execution report: did not complete"
            + (f" ({last_reason})" if last_reason else ".")
        )
    if trace:
        lines.append("Executed skills so far:")
        lines.extend(f"- {item}" for item in trace)
    remaining = [
        {"type": getattr(item, "type", ""), "params": dict(getattr(item, "params", {}) or {})}
        for item in (remaining_steps or [])
    ]
    lines.append(
        "Remaining planned steps after this skill (controller executes these only after your reply; do not repeat them):"
    )
    if remaining:
        lines.append(json.dumps(remaining, ensure_ascii=False))
    else:
        lines.append("- (none; this is the final planned skill)")
    lines.append("")
    lines.append("Judge whether the MOST RECENT SKILL succeeded from the latest images and state, then give your JSON.")
    lines.append(f"Instruction: {instruction}")
    messages.append(
        {
            "role": "user",
            "content": _user_parts(
                obs,
                leading_text="The attached images are the CURRENT views after the latest skill.",
                trailing_text="\n".join(lines),
            ),
        }
    )
    return messages


def build_real_verify_messages(
    instruction: str,
    *,
    observation: RobotObservation,
    workspace_min: np.ndarray,
    workspace_max: np.ndarray,
    trace: Optional[Sequence[str]] = None,
    history: Optional[Sequence[dict[str, Any]]] = None,
) -> list[dict[str, Any]]:
    """Build final verification messages from fresh images + real state only."""
    obs = _with_workspace(observation, workspace_min, workspace_max)
    messages: list[dict[str, Any]] = [
        {"role": "system", "content": REAL_ROBOT_SYSTEM_PROMPT + REAL_VERIFY_SUFFIX}
    ]
    messages.extend(_normalize_history(history))
    lines = ["Executed skills (context only; not proof of success):"]
    lines.extend(f"- {item}" for item in (trace or []))
    lines.append("")
    lines.append("Inspect the CURRENT images and robot state, then verify the instruction.")
    lines.append(f"Instruction: {instruction}")
    messages.append(
        {
            "role": "user",
            "content": _user_parts(
                obs,
                leading_text="The attached images are the CURRENT final views of the workcell.",
                trailing_text="\n".join(lines),
            ),
        }
    )
    return messages


def build_real_align_messages(
    instruction: str,
    *,
    observation: RobotObservation,
    workspace_min: np.ndarray,
    workspace_max: np.ndarray,
    step: Any,
    trace: Optional[Sequence[str]] = None,
    history: Optional[Sequence[dict[str, Any]]] = None,
    attempt: int = 1,
    max_attempts: int = 3,
    previous_attempts: Optional[Sequence[dict[str, Any]]] = None,
) -> list[dict[str, Any]]:
    """Build the pre-release visual alignment-gate messages (current hover views)."""
    obs = _with_workspace(observation, workspace_min, workspace_max)
    messages: list[dict[str, Any]] = [
        {"role": "system", "content": REAL_ROBOT_SYSTEM_PROMPT + REAL_ALIGN_SUFFIX}
    ]
    messages.extend(_normalize_history(history))
    lines = ["Alignment gate before release for the currently held object."]
    lines.append(
        "Current place skill: "
        + json.dumps(
            {
                "type": getattr(step, "type", ""),
                "params": dict(getattr(step, "params", {}) or {}),
            },
            ensure_ascii=False,
        )
    )
    lines.append(f"Alignment attempt: {int(attempt)} of {int(max_attempts)}.")
    if previous_attempts:
        lines.append("Previous alignment decisions (corrections already applied):")
        for item in previous_attempts[-4:]:
            lines.append(
                "- "
                + json.dumps(
                    {
                        "aligned": item.get("aligned"),
                        "corrections_applied": item.get("corrections"),
                        "applied": item.get("applied"),
                        "reason": item.get("reason", ""),
                    },
                    ensure_ascii=False,
                )
            )
    if trace:
        lines.append("Executed skills so far (context only):")
        lines.extend(f"- {item}" for item in trace)
    lines.append("")
    lines.append(
        "Inspect the CURRENT wrist/front/overhead views at this hover pose. Decide whether the held "
        "object is horizontally aligned (centre/edges) for the requested stacking/beside/container placement. "
        "A visible vertical gap is expected at this hover; do not ask to lower it. Return the JSON now."
    )
    lines.append(f"Instruction: {instruction}")
    messages.append(
        {
            "role": "user",
            "content": _user_parts(
                obs,
                leading_text=(
                    "The attached images are the CURRENT views at the pre-release hover pose. "
                    "The gripper is still closed and holding the object."
                ),
                trailing_text="\n".join(lines),
            ),
        }
    )
    return messages


def build_real_reflect_messages(
    instruction: str,
    *,
    observation: RobotObservation,
    workspace_min: np.ndarray,
    workspace_max: np.ndarray,
    trace: Optional[Sequence[str]] = None,
    history: Optional[Sequence[dict[str, Any]]] = None,
    summary: str = "",
    alignment_history: Optional[Sequence[dict[str, Any]]] = None,
) -> list[dict[str, Any]]:
    """Build round-reflection messages (fresh images + real feedback/alignment only)."""
    obs = _with_workspace(observation, workspace_min, workspace_max)
    messages: list[dict[str, Any]] = [
        {"role": "system", "content": REAL_ROBOT_SYSTEM_PROMPT + REAL_REFLECT_SUFFIX}
    ]
    messages.extend(_normalize_history(history))
    lines = ["ROUND REVIEW — real observations from the round that just ended:"]
    if summary:
        lines.append(summary)
    if trace:
        lines.append("Executed skill trace:")
        lines.extend(f"- {item}" for item in trace)
    if alignment_history:
        lines.append("Alignment-gate records (attempt, aligned, correction applied, reason):")
        for item in alignment_history[-8:]:
            lines.append(
                "- "
                + json.dumps(
                    {
                        "attempt": item.get("attempt"),
                        "aligned": item.get("aligned"),
                        "corrections": item.get("corrections"),
                        "applied": item.get("applied"),
                        "tcp": item.get("tcp"),
                        "reason": item.get("reason", ""),
                    },
                    ensure_ascii=False,
                )
            )
    else:
        lines.append("Alignment-gate records: (none this round)")
    lines.append("")
    lines.append(
        "Inspect the CURRENT final images/state and write one concrete lesson for future rounds. "
        "Return only the reflection JSON."
    )
    lines.append(f"Instruction: {instruction}")
    messages.append(
        {
            "role": "user",
            "content": _user_parts(
                obs,
                leading_text="The attached images are the CURRENT views after this round.",
                trailing_text="\n".join(lines),
            ),
        }
    )
    return messages


def _with_workspace(
    observation: RobotObservation,
    workspace_min: np.ndarray,
    workspace_max: np.ndarray,
) -> RobotObservation:
    """Attach workspace bounds to the observation object used by prompt formatting.

    Workspace bounds are robot safety limits known to a real controller.  They
    are not simulator object state; the dataclass itself intentionally does not
    require them so a real robot adapter can provide them from its own config.
    """
    lo = np.asarray(workspace_min, dtype=float).reshape(-1)[:3]
    hi = np.asarray(workspace_max, dtype=float).reshape(-1)[:3]
    return replace(observation, workspace_min=lo, workspace_max=hi)


__all__ = [
    "REAL_ROBOT_SYSTEM_PROMPT",
    "REAL_FEEDBACK_SUFFIX",
    "REAL_VERIFY_SUFFIX",
    "REAL_ALIGN_SUFFIX",
    "REAL_REFLECT_SUFFIX",
    "build_real_plan_messages",
    "build_real_feedback_messages",
    "build_real_verify_messages",
    "build_real_align_messages",
    "build_real_reflect_messages",
]
