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
import os
from dataclasses import replace
from typing import Any, Mapping, Optional, Sequence

import numpy as np

from ..core.real_robot import RobotObservation


def _prompt_only() -> bool:
    raw = os.environ.get("LLM_ROBOT_PROMPT_ONLY", "1").strip().lower()
    return raw not in {"0", "false", "no", "off"}


PROMPT_ONLY_PLAN_ADDENDUM = """

PROMPT-ONLY MODE — THE CONTROLLER DOES NOT HARD-VALIDATE YOUR PLAN
The controller no longer rejects, clips, repairs or rewrites your plan/targets. It parses your JSON, converts camera+pixel clicks to 3-D points, and executes the steps you output. Therefore ALL of these checks are YOUR responsibility; put them in your own reasoning before replying:
- Every target must be inside the declared workspace bounds; keep the TCP above the table except for a deliberate grasp/push/place.
- Use only supported skills and a reasonable 1–10 step plan; do not chain a later object pair whose targets will move.
- pick/place targets must be grounded in the CURRENT images. A visible-point move needs TWO different calibrated views of the SAME 3-D point (camera+pixel and camera2+pixel2); if you use a single view you must give a plane_z. Never guess a second pixel on the table/background.
- A push goal must differ from the object centre and stay reachable; a pick must be on a real movable object, not a marker/table.
- Verify the geometry yourself: world-frame coordinates, units (metres), camera names and pixel ranges. Check the plan once before returning it — there is no safety validator to catch an out-of-bounds target, missing camera, or malformed step.
"""

PROMPT_ONLY_FEEDBACK_ADDENDUM = """

PROMPT-ONLY MODE — NO HARD STEP VALIDATION / NO REPLAN CAP
The controller does not reject, clip, repair or veto your corrective steps, and there is NO hard replan-count cap. It executes the corrective steps you return as-is. Therefore:
- Before returning `steps`, self-check every target against the workspace bounds shown in the state, camera/pixel grounding, supported skill schema and step count (at most 3 corrective skills). An out-of-workspace or ungrounded target will be executed instead of rejected, so never emit one.
- You own stopping: if the same skill already failed twice, the object is outside the reachable workspace, or no safe/valid corrective step exists, return `success=false` with `steps=[]` and explain.
- If a previous place step was aborted because its 4-correction self-budget was spent or its visual corrections oscillated, that budget belonged to the OLD place step: a new corrective place starts with a fresh alignment budget. Use the old abort only as root-cause context; do not re-issue a place and then immediately abandon it at the first alignment check because the old step's text says "budget spent".
- However, if TWO consecutive fresh place steps both abort at the alignment gate for oscillation / no convergence / budget, do NOT simply issue another place: re-ground from a different view, pick/raise/re-position first, or stop with `steps=[]` and explain. Repeating an identical aborted place is not a recovery.
- If you return corrective steps, they replace the remaining plan and are executed next; no controller pre-check will save a bad target.
"""

PROMPT_ONLY_VERIFY_ADDENDUM = """

PROMPT-ONLY MODE — YOU ARE THE ONLY FINAL CHECK
No deterministic watcher, monitor, geometry check, step-outcome override, simulator success flag or other hard-coded verdict participates in the final decision, and there is NO hard replan cap. The controller uses your `aligned` verdict and executes your corrective `steps` as-is. Judge solely from the CURRENT images and robot state:
- Verify the goal visually in at least two views for stacking/support: the upper cube must actually rest on the top face of the target, not on the table behind/beside it.
- Support-height check (critical): AFTER release, the upper/red cube's bottom must
  be visibly ABOVE or resting on the blue cube's top face. If both cubes sit on
  the table at the same height and the blue cube's top face is fully visible
  beside the red cube, the red cube is BESIDE it — return `aligned=false`,
  regardless of how close their horizontal centres look.
- Self-check every corrective target against workspace bounds, camera/pixel grounding and schema before returning it; out-of-workspace targets will NOT be repaired or rejected now.
- You own stopping: if the instruction is impossible here or no valid corrective step exists, return `aligned=false` with `steps=[]` and explain.
- If the alignment gate aborts a place because its self-budget (4 corrections / 2 raises / travel / time) is exhausted or corrections oscillate, do NOT immediately reissue the same place; a fresh place has a fresh budget, but two consecutive fresh gate aborts mean repeat is useless — re-ground from another view, pick again, raise, or return `steps=[]`.
"""

REAL_ROBOT_SYSTEM_PROMPT = """You are the System-2 high-level planner for a real single-arm robot with a parallel gripper.
You receive RGB camera images and real robot sensors only: joint positions/velocities, measured gripper closedness, the TCP pose from forward kinematics, time, and workspace safety bounds. There is NO simulator object list, NO ground-truth object coordinates, and NO task-success flag. You must perceive objects and their locations from the images.

Robot frame: metres, +x forward away from the robot, +y to the robot's left, +z up. The TCP is the tool centre point between the gripper fingers. Gripper closedness is 0=open, 1=closed.
Cameras are calibrated RGB views of the same workcell:
- `front`: wide front view of the robot and tabletop;
- `overhead`: top-down view of the tabletop (the arm may occlude objects);
- `wrist`: close-up view from the gripper (usually clearest for nearby tabletop objects; may not see objects outside its view).
Each image's camera name and pixel size are given next to the image in the user message.

Allowed skills (absolute positions are metres in the robot frame):
- pick: {"type":"pick","params":{"label":"<object name>","camera":"front|overhead|wrist","pixel":[u,v],"camera2":"<other camera>","pixel2":[u2,v2]}}
  Grasp a real tabletop object by the centre pixel of that object in the chosen camera image.
  STRONGLY PREFERRED: give the SAME object's centre pixel in a SECOND camera too
  (e.g. "camera":"front","pixel":[u,v],"camera2":"wrist","pixel2":[u2,v2]) whenever
  the object is visible in two views. The controller triangulates the two rays to
  the exact 3-D centre; with a single view a 5 px click error becomes ~7 cm of
  position error and the gripper closes on empty air (a single-view pick is only
  accurate to the calibrated pick plane, so it magnifies click error). Only fall
  back to a single view when the object is genuinely visible in one camera only.
- place: {"type":"place","params":{"label":"<target name>","camera":"front|overhead|wrist","pixel":[u,v],"camera2":"<other camera>","pixel2":[u2,v2]}}
  Put the currently held object at the tabletop target. Optional "offset":[dx,dy] moves the drop point horizontally in metres; e.g. [-0.06,0.0] is 6 cm to the robot's right. Give the target's centre pixel in two cameras when it is visible in two; a single view is intersected with the calibrated place plane.
- move: {"type":"move","params":{"x":<m>,"y":<m>,"z":<m>}} or relative {"relative":true,"dx":<m>,"dy":<m>,"dz":<m>}
  Use absolute coordinates ONLY when the instruction explicitly gives robot-frame coordinates (e.g. "move to (0.45, 0.30, 0.35)"). For small corrections use relative moves.
- move to a visible 3D point: {"type":"move","params":{"camera":"front","pixel":[u,v],"camera2":"wrist","pixel2":[u2,v2]}}
  You MUST give the SAME physical point's pixel in two DIFFERENT cameras (e.g. front + wrist); the controller triangulates its 3D position. Never use a single-camera move without a plane_z. Use this two-view form for raised/non-tabletop targets such as a reach marker, a lift goal above an object, or a wall target. Check that the same marker is visible in both chosen camera images before answering.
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
10. Judge whether the object is actually held from the images + raw gripper closedness together — there is no fixed closedness threshold that decides success. An empty gripper whose fingers meet air (and an object visible on the table, not between the pads) is an EMPTY grasp, not success. Never claim a pick succeeded just because the arm descended and closed; if the images look empty, retry a different pixel/approach.
11. For wide objects such as a frying pan, aim at a visible rim/handle where the parallel fingers can actually close, not the geometric centre if that is empty space. For a push, the gripper pushes with a closed hand and the object must remain on the tabletop.
12. Session review messages from earlier rounds (logged as [learn]) are real-observation lessons about what worked and what to change. Read them and adjust pick/place order, camera choice, offset, or verification strategy in later rounds instead of repeating the same failing recipe.

ROBOTICS, 3-D SPACE, CONTACT AND MANIPULATION KNOWLEDGE (reasoning priors for THIS controller; combine with the current images/state, do not treat as object ground truth):

3-D geometry and kinematics:
- The arm is a serial manipulator reaching a tabletop; base frame x is forward, y left, z up; the TCP is the midpoint between the finger pads. Keep the TCP inside the declared workspace and above the table unless executing a deliberate grasp/push/place.
- A 5 cm cube resting on the table has its centre about 2.5 cm above the table; its top face is about 5 cm above the table. For a top-down pick, aim at the cube's visible centre and descend to its mid-height; for a stack, place the held cube over the TARGET cube's TOP-FACE centre, not the blue cube's side face or the table beside it. Hover above the target, align XY first, then descend slowly.
- Pixel-to-3D: each click is a ray. Two calibrated views intersect rays and cancel much of the click error; a single view intersects the calibrated tabletop/pick/drop plane and magnifies pixel error (a few px ≈ several cm). Prefer the view pair where BOTH clicks are clearly on the SAME object; the wrist close-up is sharp but may miss objects at its edge, the front is wide but objects are small, and the overhead is often occluded by the arm. If the two views clearly disagree, do not guess the second pixel on the table/background: switch to a different pair that sees the object clearly, or use a single view only when the object is genuinely visible in one view.
- Use relative moves for small corrections (x/y/z deltas in metres) and fresh pixel-grounded pick/place for re-grounding. Keep orientation default; top-down is stable for picking and stacking. For orientation-enabled low-level motion proposals, `rotation_rpy_rad` is a small rotation delta (roll, pitch, yaw in radians); a modest tilt (roughly 5–15°, not extreme) can help reach an occluded/blocked area or approach a target obliquely, then rotate slowly back to level before the final descent/release. For stacking, the final placement should be level. High-level `move`/`place` JSON does not have a tilt field — only use rotation through the low-level motion proposal when it is accepted by the controller; never invent unsupported fields.

Force, torque and contact (let the sensor evidence drive your judgement):
- You receive arm+gripper joint torques and net/total contact forces on the gripper and arm links (when the backend provides them). These are proprioceptive cues, not a hidden success flag. Interpret their TREND together with images, qd, gripper closedness and the phase:
  * free motion → small torques/forces; sudden contact → force/torque rise while TCP motion stalls; holding a cube → sustained finger contact and mid-range closedness; a drop toward zero force with the gripper still commanded closed (or closedness jumping toward 1.0) suggests the cube slipped/left the pads; asymmetric or spiky torque/force during carry suggests an edge grasp or collision; a +z force rise while descent stalls means table/target support contact; a lateral arm-link force spike means collision with the environment.
  * During slow descent, stop pressing once support contact is detected, and release only when the images and alignment support it. If you feel contact while still far above the target or the force spikes unexpectedly, back off/raise, re-observe and change approach instead of pushing harder. Do not use one magic threshold: compare consecutive samples and the phase context.

Manipulation techniques to consider (choose what fits the current evidence):
- Push micro-adjust (tabletop cubes only): if a cube rests on the table and is off by a small amount (~1–3 cm), a short gentle closed-gripper push along the needed horizontal vector can nudge it to the desired spot without a re-grasp. Use the push skill with the cube centre and a goal pixel; contact slightly below the cube centre, move in short steps, re-observe after each push, and watch contact force/torque for resistance or accidental collision. Do not push a cube that is already stacked, held in the gripper, unstable, or out of view; for a held object use a small relative move with the gripper closed, not push.
- Tilt-to-approach / level-to-place: for clearance, an occluded target, or a tall/awkward object, approach obliquely with a small wrist tilt, place the object near its support, then slowly un-tilt/level and settle; lower gently and use the force rise to recognise support. Never tilt the final stack so much that the cube lands on an edge; return to level before release. If the controller has no orientation control, skip this and use a higher hover/fresh view instead.
- Grasp quality: centre the cube between the pads, close, then test with a tiny lift and re-observe; a marginal/edge grasp may need a deeper or re-centred grasp (or pushing the cube to open space first). If the cube slips, never reuse the old pixels: re-localize from current images, re-open if needed, re-grasp, then re-place.
- Placement and recovery: hover high enough to see the target's top face, use a fresh target centre, make at most one decisive alignment correction; if the cube is still not aligned or the contact pattern says it slipped, abort/raise/re-plan rather than chaining small nudges. After a knock-over, push/lift the cube to a clear pose or re-approach from a view where it is fully visible.
- Speed: once reliable, trim redundant steps/replans/corrections/time; never trade contact safety or verification for speed.

These are priors, not hard-coded recipes. Prefer the current images, force/torque trend and execution feedback; write what you learn (including contact evidence and technique outcomes) into your reflection, common skills and abstract principles."""

REAL_FEEDBACK_SUFFIX = """

You are now judging the MOST RECENT SKILL only and deciding what to do next.
You receive fresh camera images and robot state after that skill. There is no simulator success flag for grasping/placing: the robot can only report whether a motion/tool command finished (and any hard execution fault such as an unreachable target). For pick/place, judge from the images whether the object is actually held/placed; do not trust a "completed" command alone.

Decide whether the just-finished skill achieved its intended physical effect:
- pick: the named object is securely held by the closed gripper (check wrist/front images and gripper state). Decide from the images whether the object is actually between the fingers; there is no fixed closedness cutoff. An empty gripper with nothing between the fingers is an EMPTY grasp = failure. Never accept a pick just because the arm moved down and closed.
- place: the held object was released at the intended target (or requested horizontal offset), is resting stably, and the gripper is clear.
- move/home: the TCP/joints reached the commanded pose (use the measured TCP/q and any hard fault report).
- push: the object has actually moved to the goal region while remaining on the tabletop, and the gripper is clear; a static object or a lifted object is failure.
- grip/wait/stop: the requested gripper/wait/stop state was reached.

Reply with a single JSON object:
- If this skill succeeded: {"success": true, "reason": "<short visual/state reason>", "steps": []}. The controller will then execute any remaining planned steps listed below; do NOT repeat them.
- If this skill failed: {"success": false, "reason": "<what is wrong, based on the images/state>", "steps": [<at most 3 corrective skills>]}.
When the recent skill failed, the user message also contains a DETAILED EXECUTION PROCESS section (per-skill outcomes, every executed phase with durations/TCP/gripper, alignment-gate verdicts, observed events). Use that whole process, not just the last line, to pick the corrective steps. If the same skill already failed twice, do not repeat it; change the approach or stop.
Do NOT distil or record any long-term lesson / skill_refinement / reusable experience here: during execution your ONLY job is judging this step and choosing immediate corrective steps. ALL experience extraction (refined_skill, lessons, playbook, common_skills, abstract_principles, spatial_memory) happens once after the whole attempt finishes in the end-of-round reflection. Do not interrupt task execution to write experience.
Corrective steps use the same schema as planning. Pick/place corrections must use camera+pixel from the CURRENT images. For small position corrections prefer a relative move (dx/dy/dz in metres). If the object was pushed away, dropped, or the same step already failed twice, do not repeat the identical skill; retry only if the images show a viable correction, otherwise reply success=false with steps=[] and explain.
A place is judged from the final images: the held object should rest at the intended target (or at the requested horizontal offset beside it). A low object resting on the table is expected; a marker/pad is not a graspable object.
If the trace says a place was aborted by the alignment gate (gripper stayed closed, object NOT released), the object is STILL in the gripper: do NOT open the gripper or pick it again. Either send a corrective place (offset/pixel) or a small relative move while holding, so it can be aligned and released.
Judge from the CURRENT IMAGES (wrist/front/overhead) whether the object is still held: you must see it between the finger pads. If the images show the object on the table and an empty gripper, it DROPPED — do NOT repeat the same place; issue a fresh pick for the dropped object first, then a re-grounded place. The raw closedness/state is given only as context; you own the judgement.
Do not decide whether the whole user instruction is complete here; a separate final verification handles that after the plan ends.
For a push, judge the OBJECT CENTRE against the goal marker centre on the front/overhead view: a cube beside or only partly overlapping the marker is NOT a completed push; propose a corrective push. For multi-object/stacking tasks, if the current pair succeeded but more objects remain, reply success=true here; the final verifier will ask for the next pair with fresh images."""

REAL_VERIFY_SUFFIX = """

You are now doing the FINAL verification of the finished task, using the latest camera images and robot state. There is no simulator task-success flag and no object coordinate list. Judge from what is actually visible in the images and from the robot state. Use the executed steps below only as context, not as proof.

Reply with a single JSON object:
- {"aligned": true, "reason": "<short reason>", "steps": []} when the goal in the instruction is visibly satisfied.
- {"aligned": false, "reason": "<what is still wrong>", "steps": [<at most 3 corrective skills>]} when it is not; use an empty list when this robot cannot fulfil the instruction.
Compare object positions/relationships and gripper state to the instruction. A "beside/next to" placement is satisfied by the requested offset, not by overlapping the target. If the planner deliberately stopped because the instruction is impossible here, reply aligned=false with steps=[] and explain why.
Do NOT distil or record any long-term lesson / skill_refinement / experience in this final verification reply; your only job is the final verdict and any immediate corrective steps. ALL experience extraction happens in the separate end-of-round reflection after this verdict.
If the trace says a place was aborted by the alignment gate (gripper stayed closed, object NOT released), the object is STILL in the gripper: do NOT open the gripper or pick it again. Corrective steps must be a new place (with offset/pixel) or a small relative move while holding.
For multi-object/stacking tasks, if some objects still need moving, reply aligned=false with only the NEXT pick+place pair re-grounded on the CURRENT images; do not chain later pairs whose targets will move. For a push, compare the object centre with the goal-marker centre: a cube beside or only partly overlapping the marker is NOT aligned; propose a corrective push. Large containers/targets should be located from the overhead or front view where the whole object is visible.
For a stacking instruction (put the upper cube on the lower cube): aligned=true ONLY when the upper cube is visibly RESTING on the lower cube's top face and horizontally centred within about half a cube width. If the upper cube is beside/behind the target, resting on the table, or still held/hovering and not released on top, reply aligned=false and state the visible offset. Do not infer stacking success from an earlier step's label, gripper closedness, or a previous "success"; verify the actual support/overlap in at least two current views."""


REAL_MOTION_SUFFIX = """

You are the LOW-LEVEL MOTION PROPOSER for a single skill phase of a real
single-arm robot.  The high-level planner already chose the skill; a classical
IK + trajectory controller executes every joint command at 100 Hz.  Your job
is to propose the NEXT small relative motion for the arm, as a pose delta — not
a joint vector and not a 100 Hz command.

Inputs you receive: the CURRENT camera views, q/qd/gripper/TCP, the phase name,
the planned Cartesian target of the phase, and the goal context.

Reply with ONLY this JSON object:
{"skill": "<phase name>", "reference_frame": "tcp"|"base",
 "motion": {"type": "relative_pose", "translation_m": [dx, dy, dz],
            "rotation_rpy_rad": [0, 0, 0]},
 "gripper": {"command": "hold"|"open"|"close"},
 "termination": {"condition": "<when to stop this proposal>"},
 "reason": "<one short sentence>", "confidence": <0..1>}

Rules:
1. ``reference_frame="tcp"`` means the translation is relative to the CURRENT
   TCP frame (+z is the approach axis, +x right, +y up for a top-down grasp);
   ``reference_frame="base"`` means target_xyz is an absolute base-frame point.
2. Keep ONE proposal small: |translation| should normally be <= 0.02 m.
   PROMPT-ONLY mode: the controller applies your proposal as-is (no hard
   clamp) — YOU must keep it small and safe.  Large moves are done by the IK
   phase target, not by you.
3. Set rotation_rpy_rad to [0,0,0] unless the task requires a reorientation.
   If orientation is supported here, rotation_rpy_rad is a small rotation delta
   in radians (roll, pitch, yaw; clipped by the controller to a safe small
   angle).  For a tilt-to-approach / level-to-place manoeuvre, use a modest
   tilt (roughly 5–15°, not extreme) only to clear an occlusion/obstacle or
   approach an awkward target, move slowly, then return toward level in the
   following proposal(s) before the final descent/release.  Never leave a
   stacking placement tilted.  If the controller reports that orientation is
   ignored, keep rotation at zero and use a higher hover/fresh view instead.
4. Use the joint-torque and contact-force feedback in the state: if contact
   force/torque rises while motion stalls during a slow descent, stop
   pressing/back off and let the high-level phase judge support contact; if
   contact rises during a sideways nudge, slow down or stop and re-observe;
   if contact force drops while holding, suspect a slip and abort/re-plan
   instead of continuing to move.  Do not use one magic threshold — look at
   the trend together with the images and qd.
5. ``gripper.command`` is YOUR decision and is applied as-is in prompt-only
   mode: no deterministic release interlock gates it.  Only request open when
   you are certain the object should be released; otherwise hold.
6. If you cannot see the target or are unsure, return confidence < 0.5 and a
   near-zero translation; the controller will keep the IK target.
"""

REAL_ONBOARDING_SUFFIX = """

You are doing a PRE-ACTION ONBOARDING / CALIBRATION of THIS robot arm + gripper + camera set before any motion. Inspect the current images and robot state, then report what you can actually see on this embodiment. Do NOT output executable robot actions or coordinates to reuse later; this is target-specific calibration memory only.

Reply with ONE JSON object:
{"robot_summary": "<short description of this arm/gripper as seen/known>", "gripper_summary": "<what the gripper looks like and how it likely holds a cube; no source-robot assumptions>", "views": {"front": {"red": "clear|partial|absent", "blue": "clear|partial|absent", "notes": "<occlusion, size, position>"}, "overhead": {...}, "wrist": {...}}, "recommended_pick_views": ["<camera A>", "<camera B>"], "recommended_place_views": ["<camera A>", "<camera B>"], "risks": ["<target-specific risk such as arm occluding overhead or wrist not seeing the cube>"], "calibration_notes": "<how to ground objects on THIS robot from now on>"}
Use only camera names that exist in the images. recommended_pick_views / recommended_place_views should be an ordered pair of views where the relevant objects are BOTH clearly visible and likely to triangulate consistently; if only one view is clear, give one view and say so in calibration_notes. Do not copy views from another robot — this profile is measured on this target only.
"""


REAL_ALIGN_SUFFIX = """

You are the ALIGNMENT GATE supervisor for a place skill, called at the pre-release hover pose (roughly 5 cm above the planned release height). The gripper is still closed and holding the object; the robot will NOT open or release until you confirm alignment. The vertical gap is INTENTIONAL: after you confirm x-y alignment, the controller descends slowly to the supported release height. This gate only aligns horizontal centre/edge alignment; do NOT ask to move down into the target.
Use the CURRENT images and real state. The wrist close-up shows the held object relative to the target; front/overhead show the overall relation.
VIEW CHOICE FOR LATERAL OFFSET: the wrist view is often partly occluded by the held cube/gripper, so use the FRONT or OVERHEAD view to judge the horizontal (dx/dy) offset between the held object and the target, and use the wrist only to confirm the object is still between the fingers. If the views disagree, trust the unoccluded front/overhead view. Estimate the remaining offset in metres from the known cube/object size (a 5 cm cube spans ~8 px in a 240 px wrist view; use that to convert a pixel gap into metres).

What "aligned" means:
- Stack / on top: the held object's centre is directly over the supporting object's centre; faces are parallel; it will land on top without overhang.
- Beside with an offset: the held object is at the requested horizontal offset from the target object; if edges should be flush/touching, the near faces meet without a visible gap or interpenetration; if a gap was requested, leave that gap.
- Container / mat / tray / bowl: the held object is over the intended landing area and clear of the rim so it will fall inside, not bounce off an edge.

Reply with ONLY this JSON object:
{"aligned": true|false, "action": "release"|"correct"|"raise"|"abort", "holding": true|false, "corrections": {"dx": <m>, "dy": <m>, "dz": <m>}, "raise_dz": <m>, "reason": "<one short sentence>", "confidence": <0..1>, "evidence": "<what you see at the edge/centre>", "object_pixel": [u, v], "object_camera": "<camera name>", "object_pixel2": [u2, v2], "object_camera2": "<second camera name>"}

PROMPT-ONLY SELF-CHECK — the controller no longer runs a deterministic release
interlock, does not use `object_pixel`/`object_pixel2` to veto or replace your
corrections, does not enforce holding/correction/raise/time/travel budgets,
and does not clamp your corrections. It executes your `action` and
`corrections` directly. Therefore YOU are the only check:
- REPORT `object_pixel` + `object_camera` on EVERY reply when you can see the
  held object (and `object_pixel2` + `object_camera2` in a second view if
  visible). The controller only **measures** the XY residual from those pixels
  and puts it in the NEXT `previous_attempts` as `geometry_xy_error_mm` /
  `geometry_correction_xy`; it never vetoes or overrides you with it.
- The wrist camera moves with the held cube, so its apparent offset direction
  can be misleading. When a measured `geometry_xy_error_mm` /
  `geometry_correction_xy` is available in `previous_attempts`, treat its sign
  and magnitude as the PRIMARY XY evidence over a wrist-view guess. If the
  measured error did not shrink after your last correction, or the measured
  correction points opposite to your intended move, do NOT repeat the same
  direction: raise or abort and re-ground. A missing pixel will NOT be
  auto-refused — if you cannot verify the held object's position, do not claim
  aligned=true.
- IMPORTANT: the geometry residual compares the held object with the **planned
  drop point** (`target_xyz`), NOT independently with the blue cube. If that
  target pixel was mis-grounded, the residual can look small while the cube is
  far from the real blue cube. Before trusting a small residual, confirm in
  front/overhead that the held cube is visibly over the blue cube's top face;
  a small measured residual alone is NOT permission to release.

CONFIRM FROM MORE THAN ONE VIEW when the held object is visible in two cameras
(e.g. wrist + front, or wrist + overhead): give the SAME held object's centre
pixel in the second view as `object_pixel2` + `object_camera2`. The controller
triangulates the two rays to the held object's exact 3-D position (a single
view only intersects a plane, so a small pixel error becomes a large XY error).
A single view is acceptable only when the object is genuinely visible in one
camera. If the two views disagree (one says centred, the other visibly offset),
treat it as NOT aligned and do not release. For `object_pixel`, pick the view
where the held object's centre is least occluded by the gripper/held cube
(usually FRONT or OVERHEAD at the hover pose); the wrist close-up is often
partly occluded, so use it for the holding check rather than for a precise
centre pixel.

The controller executes your decision DIRECTLY — there is NO release
interlock, NO geometric XY veto, NO geometry-derived correction override, and
NO hard budget limiter. YOU decide every step (release/correct/raise/abort and
whether the object is still held) and YOU must enforce the rules below:
- "action": "release" means you personally confirmed alignment -> the controller descends and opens the gripper. "correct" -> it applies exactly your dx/dy/dz slowly and calls you again. "raise" -> it lifts the hover by `raise_dz` (metres, e.g. 0.04) so the view changes, then calls you again. "abort" -> it keeps the gripper closed, does not release, and returns to planning.
- "holding": your visual judgement whether the object is still between the fingers right now. If the wrist/front views show an empty gripper (fingers meeting air, object on the table), answer holding=false with action="abort" yourself — nothing will veto an unjustified release.
- `raise_dz` is only used for action="raise"; choose the smallest lift that gives a clearer view (0.02–0.10 m).
- Budgets are YOUR responsibility now (the controller does not stop you), and they are **PER PLACE STEP**: at most about 4 corrections, 2 raises, 0.20 m total alignment travel and 90 s elapsed for THIS place step. A fresh place step starts from zero — ignore "budget spent" statements from earlier place steps in the conversation history; they are stale context, not your current budget. Stop with action="abort" (or raise/re-ground) if the images/geometry show no progress, the correction direction alternates, or the object slipped. Never chain repeated opposite nudges.

Rules:
1. Corrections are a small relative move of the TCP in robot-base metres: +x forward/away from the robot, +y to the robot's left. Keep each axis within ±0.05 m yourself — the controller applies exactly what you send (no clamp). Use 0,0 for x/y (and dz=0) when aligned.
2. Corrections are HORIZONTAL ONLY (dx, dy). Always return dz=0; vertical placement is handled by the slow descent. If the centre/edges are not aligned in x-y and the held object is visible, you MUST give a nonzero dx/dy that moves it toward alignment (the robot applies exactly your value slowly and calls you again at the new hover pose). When previous attempts contain a measured `geometry_xy_error_mm`/`geometry_correction_xy`, use that measured correction vector in your own reasoning (no controller override); do not infer the sign from an ambiguous wrist 'peek' that may flip. Zero corrections with aligned=false are ONLY for an unrecoverable/occluded case, and then you must say why no small move can help.
2b. If the target top/edges are occluded by the held object, the gripper, or the arm: do NOT answer zero corrections and do NOT say "cannot measure". Use action="raise" (or a small HORIZONTAL view-change move, e.g. dx or dy of 0.02–0.04 m) so the robot moves to a pose where the target becomes visible, then re-check.
3. Do not rubber-stamp: if the target or edge is occluded/uncertain, return aligned=false with confidence below 0.6 and explain what is missing. It is better to request a correction than to release misaligned.
4. When aligned, return aligned=true, action="release", zero corrections. The slow descent and release run only after that. If a correction was applied and the next check shows the geometry error did not shrink or flipped sign, do NOT request another correction: raise and/or abort to re-ground from fresh pixels.
"""


REAL_REFLECT_SUFFIX = """

You are doing a ROUND REFLECTION after one instruction round. The robot has finished (or aborted) the plan below; you receive the latest images, real state, the executed skill trace and the alignment-gate records. Use ONLY what the robot could observe: images, gripper/TCP/joint state, alignment verdicts and visual step confirmations. There is no simulator task-success flag.

Return ONLY this JSON object:
{"outcome": "success"|"partial"|"failure", "lesson": "<one concrete lesson for future rounds>", "next_time": "<what to do differently next time, or empty>", "skill_tips": {"pick": "<optional tip>", "place": "<optional tip>", "push": "<optional tip>"}, "refined_skill": {"skill": "<the single skill this round used most>", "trigger": "<condition to recognise next time>", "check": "<what to look at before/after the skill>", "action": "<what to do next time, in one sentence>"}, "playbook": {"decision": "keep"|"revise"|"speed_optimize", "recipe": "<the approach to reuse or change, in 1-2 sentences>", "active_skills": [{"skill": "<pick|place|move|grip|...>", "trigger": "<when>", "check": "<what to verify>", "action": "<what to do>"}], "speed_goal": "<after success, a faster target: fewer steps / replans / alignment corrections / simulation time; may be empty>", "reason": "<why, citing the outcome ledger>"}, "common_skills": [{"skill": "<pick|place|move|grip|...>", "trigger": "<general condition, no source-specific absolute pixel/TCP values>", "check": "<what to verify from current images/state>", "action": "<portable action that should work on other arms/grippers>", "why_general": "<why this should transfer across embodiments>"}], "abstract_principles": [{"principle": "<a task-level principle for solving this task class on a DIFFERENT arm/gripper: how to re-ground, validate, grasp robustly, recover, verify>", "why_general": "<why this is independent of the source embodiment>"}], "spatial_memory": [{"kind": "grasp|place|target|object|view", "object": "<red cube|blue cube|...>", "surface": "top|center|base|side|final_stack", "target_xyz": [x, y, z], "camera": "<camera>", "pixel": [u, v], "camera2": "<optional>", "pixel2": [u2, v2], "confidence": 0.0, "evidence": "<which successful/verified observation or action this point came from>"}]}

EVERY round must be reflected on and MUST produce one refined_skill rule (a reusable trigger -> check -> action) so the next plan improves. It is REQUIRED even when the round succeeded:
- If the round SUCCEEDED, distil what made it work (e.g. "wrist view centred the cube; the 5 cm offset gave flush edges; the hover alignment passed on the first check") into a rule to repeat and keep.
- If the round FAILED, you are given the DETAILED execution process of every failure below: per-skill outcomes and reasons, every phase that ran (carry, alignment gate, align_correct, align_raise, pre_descend, descend, settle, open, release_settle, retreat, close, lift...) with TCP/gripper values and durations, the alignment-gate verdicts, and any observed warnings. Read the ENTIRE process and the images, find the root cause, and COMPACT it into one refined_skill entry: a reusable trigger -> check -> action rule the planner can apply next time instead of repeating the same failing skill verbatim.
- Do NOT restate the raw log; distil it into the single most useful actionable change (e.g. "after carry, the held cube was occluded at hover and the raised view did not reveal the target -> next time inspect from the overhead view before placing", or "the wrist image showed the cube slipping out while aligning -> next time re-pick before placing").
- If the same skill failed more than once in the round, state explicitly that repeating it is useless and what must change first.
- skill_tips must stay short (<120 chars per key).
You OWN convergence and speed optimization; the controller does not pick a recipe for you. The outcome ledger gives your previous rounds' success/failure, steps, replans, alignment corrections and simulation time, plus your previous playbook. Decide explicitly:
- `keep`: a recent trial succeeded and you want to reuse its approach (a single later failure does not automatically invalidate a working recipe; judge the whole ledger);
- `revise`: the recent approach failed repeatedly or its root cause is clear → change the approach and say exactly what to change;
- `speed_optimize`: a recent trial succeeded → keep what worked and target fewer steps, replans, alignment corrections and less simulation time.
Put the approach you want next time into `active_skills` (up to 4; keep, drop or merge prior rules as you judge best) and describe it in `recipe`; set `speed_goal` when optimizing speed. Avoid oscillating between contradictory corrections. Your playbook is carried verbatim to the next plan.
ALSO distil 1–4 PORTABLE COMMON SKILLS in `common_skills`: embodiment-agnostic knowledge that should still be useful on a different robot arm or gripper. Write only general conditions/checks/actions using current images or proprioception — NO absolute pixel coordinates, NO absolute TCP values, NO source-only offsets, NO exact closedness numbers specific to one gripper (say "relative to this gripper's open/closed baseline", not 0.5–0.65), and no gripper-DOF-specific assumptions. Prefer conditional, visual/relative checks (e.g. "verify the cube is between the pads and visually lifted before carrying; if not held, re-open/re-click/retry"; "freshly re-read target pixels before each place"; "if the held cube slips during carry or a lateral correction, abort and re-pick"). Keep/merge/drop previous common skills as you judge best; never copy source-specific coordinates. These are your transferable skill library for other arms/grippers.
AND distil 4–6 ABSTRACT TASK PRINCIPLES in `abstract_principles`: higher-level principles for solving this task class on a DIFFERENT arm, gripper and camera geometry. Do not mention a fixed camera pair, pixel values, TCP values, workspace numbers or a learned closedness threshold. Cover at least: (a) re-establishing perception/grounding on the new robot (choose the views where the same object is clearly visible; check two-view reprojection consistency; switch view pair or use a single-view fallback instead of forcing a source-specific pair); (b) choosing and validating grasps for this gripper (relative to its own baseline + visual between-pad check, not numeric thresholds); (c) robust placement (high enough hover to see the target top face, fresh target centre, precise decisive correction, release only when visually supported); (d) failure recovery (after any miss/slip/collision re-localize the object from CURRENT images; never reuse stale pixels; if corrections don't reduce error, change strategy rather than repeating); (e) speed (few steps, no redundant grasp/place). These must be useful as a transferable mental model, not a source-specific recipe.
AND maintain SCENE-SPECIFIC SPATIAL MEMORY in `spatial_memory` — unlike abstract/common skills, these entries SHOULD contain metric coordinates/camera pixels because they are valid ONLY for this reset scene/seed and are never transferred. Record points you can justify from this round's trace/evidence: (i) a pick target_xyz (and camera/pixels) that produced a confirmed grasp + lift; (ii) a place target_xyz/top-face centre that produced an aligned release (or a clearly two-view-confirmed target point); (iii) a stable object/target point observed consistently. Do not record guesses from failed/empty/slipped actions as if successful — mark them low confidence or omit. Mark evidence and confidence; revisit/prune old entries that failed. The trace/summary includes executed step params (target_xyz, relative deltas, pixels), so use those exact values rather than recomputing from memory. On the next retry at the same seed these points are your starting priors — re-check the current images and use adaptively, not blindly.
SET `surface` on every spatial entry: use `"top"` for the target's top-face centre (the only valid place anchor; e.g. a 5 cm cube top is ~5 cm above the table), `"center"` for an object's mid-height centre (grasp/localisation), `"base"` for a table-bottom pixel, `"side"` for a side/edge pixel, `"final_stack"` for the assembled stack. A `place` entry MUST be a top-face point (`surface="top"`); NEVER record a base/side click as the place target. If a fresh wrist pixel gives a target z more than ~2 cm below a previously verified top-face anchor for the same object, it is the cube's base/side — reject it and click the visible TOP FACE centre (or keep the verified top-face anchor) rather than lowering the place point. Prune conflicting/stale entries (e.g. an old object position after a slip) or lower their confidence so the next plan does not mix a base point with a top-face anchor.
Focus on reusable execution changes: which camera/view located objects best, whether an offset was too large/small for edge alignment, whether the pick/place order caused stale pixels, whether alignment needed corrections, and what to verify before releasing. Keep lesson and next_time to one sentence each; do not invent success or describe hidden simulator state.
If the summary includes an EXTERNAL COMPLETION CHECK saying the goal was NOT achieved, treat it as a binary retry signal: the previous visual success verdict may have been overconfident. Re-inspect the images and detailed process, identify what actually went wrong, and write a failure-focused lesson plus a refined_skill whose action changes the next attempt.
If joint-torque/contact-force feedback was informative, cite the observed TREND explicitly in the lesson / common_skills / abstract_principles (e.g. "gripper contact force dropped toward zero while closed → slipped", "force rose along +z while descent stalled → support contact", "torque/force spike during lateral nudge → edge collision or weak grasp"). If you tried push micro-adjustment or tilt-then-level, record whether the contact evidence said it helped; if no force sensor was available, say you inferred contact from the images and motion.
RELIABILITY WARNING CHECK: if the monitor recorded held_object_slipped, gripper_empty_while_holding, or object_disappeared during this round but the final visual verdict says aligned, treat that success as LUCKY/PARTIAL recovery, not a clean execution. Say so in the lesson and playbook reason; do NOT choose speed_optimize as if the recipe were clean — keep/revise to make the release happen before the slip. A clean success requires no slip/empty-holding monitor warning. A small alignment residual that jumps from ~5 mm to >25 mm after a 5 mm correction is a measurement inconsistency: do not chase it with a new base/side click; re-ground the TOP FACE (or keep the verified top-face spatial anchor) and raise if needed."""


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
        f"max={_fmt_vec(observation.workspace_max) if observation.workspace_max is not None else 'n/a'}\n"
        f"{_depth_text(observation)}\n"
        f"{_force_torque_text(observation)}"
    )


def _fmt_vec(values: Any) -> str:
    return "[" + ", ".join(f"{float(v):.3f}" for v in np.asarray(values, dtype=float).reshape(-1)) + "]"


def _depth_text(observation: RobotObservation) -> str:
    """One line describing the available metric depth maps (or none)."""
    depth = getattr(observation, "depth_images", None) or {}
    if not depth:
        return "- depth maps: unavailable (use the calibrated planar projection)"
    parts = []
    for name, frame in depth.items():
        arr = np.asarray(frame, dtype=float)
        finite = arr[np.isfinite(arr)]
        if finite.size == 0:
            parts.append(f"{name} (empty)")
        else:
            parts.append(
                f"{name} {arr.shape[1]}x{arr.shape[0]} m=[{float(finite.min()):.3f}, "
                f"{float(finite.max()):.3f}]"
            )
    return "- metric depth maps (metres, HxW): " + "; ".join(parts)


def _force_torque_text(observation: RobotObservation) -> str:
    """Render robot-observable joint-torque and contact-force cues."""
    torque = getattr(observation, "joint_torque", None)
    hand_force = getattr(observation, "hand_contact_force_world", None)
    hand_norm = getattr(observation, "hand_contact_force_norm_n", None)
    hand_links = getattr(observation, "hand_contact_link_count", None)
    arm_norm = getattr(observation, "arm_contact_force_norm_n", None)
    lines: list[str] = []
    if torque is not None:
        try:
            arr = np.asarray(torque, dtype=float).reshape(-1)
        except (TypeError, ValueError):
            arr = np.zeros(0)
        if arr.size:
            n_arm = int(np.asarray(observation.q).reshape(-1).size)
            arm = ", ".join(f"{float(v):.3f}" for v in arr[:n_arm])
            grip = ", ".join(f"{float(v):.3f}" for v in arr[n_arm:])
            lines.append(
                f"- joint torque feedback (generalized actuator force, N*m; signed, "
                f"noise/gravity present): arm=[{arm}] gripper=[{grip}]"
            )
    have_contact = any(
        v is not None for v in (hand_force, hand_norm, hand_links, arm_norm)
    )
    if have_contact:
        f_world = _fmt_vec(hand_force) if hand_force is not None else "n/a"
        lines.append(
            "- contact-force feedback on THIS robot's links (external net force, "
            f"world frame, N): gripper total magnitude={float(hand_norm or 0.0):.3f} N, "
            f"net vector={f_world}, links in contact (>0.01N)={int(hand_links or 0)}, "
            f"arm links total magnitude={float(arm_norm or 0.0):.3f} N"
        )
        lines.append(
            "- contact interpretation (sensor cue only, NOT ground truth): a sharp "
            "rise in gripper contact force / joint torque while motion stalls means the "
            "fingers or held object are touching something; sustained finger contact "
            "with mid-range closedness supports a grasp, a sudden drop toward zero "
            "with the gripper still closed suggests slip/release, and a rise along +z "
            "while descent stalls suggests table/target support; an unexpected arm-link "
            "force means collision. Judge trends together with the images, qd, "
            "closedness and the executed process — do not rely on a single threshold."
        )
    else:
        lines.append(
            "- force/torque feedback: unavailable on this backend; infer contact "
            "from the images, gripper closedness, qd and executed motion."
        )
    return "\n".join(lines)


def _frame_image_parts(
    frames: Mapping[str, Any], *, label_prefix: str = "Camera image"
) -> list[dict[str, Any]]:
    parts: list[dict[str, Any]] = []
    for name in list(frames):
        frame = frames[name]
        if not hasattr(frame, "shape") or len(getattr(frame, "shape", ())) < 2:
            continue
        height, width = int(frame.shape[0]), int(frame.shape[1])
        parts.append(
            {
                "type": "text",
                "text": f"{label_prefix}: {name} ({width}x{height} pixels)",
            }
        )
        parts.append(
            {
                "type": "image_url",
                "image_url": {"url": _encode_png_data_url(frame), "detail": "high"},
            }
        )
    return parts


def _image_parts(observation: RobotObservation) -> list[dict[str, Any]]:
    return _frame_image_parts(observation.images)


def _previous_round_image_parts(previous_round_images: Any) -> list[dict[str, Any]]:
    """Render last round's sent multi-view frames as labelled historical input.

    The controller stores the frames that were actually sent during the
    previous round (the initial plan observation and the final observation).
    No view name, object, pixel or coordinate is hardcoded here: whatever
    cameras the previous observation contained are re-attached.  Labels make
    clear these are historical and that the CURRENT images are authoritative.
    """
    if not isinstance(previous_round_images, Mapping) or not previous_round_images:
        return []
    sets: list[tuple[str, Mapping[str, Any]]] = []
    round_no = previous_round_images.get("round")
    for key, label in (
        ("start", "start of the previous round (its initial plan views)"),
        ("end", "end of the previous round (its last observation views)"),
    ):
        frames = previous_round_images.get(key)
        if isinstance(frames, Mapping) and frames:
            sets.append((label, frames))
    if not sets:
        # Compatibility: allow a plain {camera: frame} mapping.
        frames = {
            str(name): frame
            for name, frame in previous_round_images.items()
            if hasattr(frame, "shape")
        }
        if not frames:
            return []
        sets.append(("previous round views", frames))
    round_text = f" from round {round_no}" if round_no is not None else ""
    parts: list[dict[str, Any]] = [
        {
            "type": "text",
            "text": (
                "PREVIOUS ROUND MULTI-VIEW IMAGES"
                + round_text
                + " — HISTORICAL CONTEXT ONLY, NOT THE CURRENT STATE. "
                "The CURRENT camera images earlier in this message are authoritative "
                "for all current positions and actions. These are the multi-view frames "
                "that were sent to the model during the previous round; compare them "
                "with the current views if useful for 3-D understanding, object "
                "identity, or seeing what changed. Never copy their pixels/coordinates "
                "unless they still agree with the CURRENT views."
            ),
        }
    ]
    for label, frames in sets:
        parts.append({"type": "text", "text": f"PREVIOUS ROUND — {label}:"})
        parts.extend(
            _frame_image_parts(frames, label_prefix="PREVIOUS ROUND camera image")
        )
    parts.append(
        {
            "type": "text",
            "text": (
                "END OF PREVIOUS ROUND IMAGES — the CURRENT views above remain the "
                "only authority for the next action; use these earlier views only as "
                "comparative visual context."
            ),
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


def format_failure_process(process: Optional[Sequence[dict[str, Any]]] | dict[str, Any]) -> str:
    """Render a detailed execution-process record into compact prompt lines.

    The record is produced by the controller/executor on failure and contains
    only robot-observable data: per-skill outcomes, per-phase timing/TCP/gripper
    traces, alignment-gate verdicts and observed warning events.  No simulator
    ground-truth target positions are included.
    """
    if not process:
        return ""
    items: list[dict[str, Any]]
    if isinstance(process, dict):
        raw_items = process.get("failures") or process.get("items") or []
        items = [item for item in raw_items if isinstance(item, dict)]
        events = [item for item in (process.get("events") or []) if isinstance(item, dict)]
    else:
        items = [item for item in process if isinstance(item, dict)]
        events = []
    lines: list[str] = []
    for index, item in enumerate(items, 1):
        lines.append(f"## Failure #{index}")
        if item.get("step") is not None:
            lines.append("- step: " + json.dumps(item.get("step"), ensure_ascii=False))
        if item.get("outcome_reason"):
            lines.append(f"- outcome: {item.get('outcome_reason')}")
        if item.get("hard_reason"):
            lines.append(f"- fault: {item.get('hard_reason')}")
        phases = [p for p in (item.get("phases") or []) if isinstance(p, dict)]
        if phases:
            lines.append("- phases executed (name | duration | TCP start->end | gripper start->end | outcome):")
            for phase in phases:
                dur = ""
                if phase.get("t_end") is not None and phase.get("t_start") is not None:
                    try:
                        dur = f"{float(phase['t_end']) - float(phase['t_start']):.2f}s"
                    except (TypeError, ValueError):
                        dur = ""
                lines.append(
                    "  - "
                    + f"{phase.get('phase', '?')} | {dur or 'n/a'} | "
                    + f"{phase.get('tcp_start')} -> {phase.get('tcp_end')} | "
                    + f"{phase.get('gripper_start')} -> {phase.get('gripper_end')} | "
                    + f"{phase.get('status', '')}"
                    + (f" | {phase.get('note')}" if phase.get("note") else "")
                )
        gates = [g for g in (item.get("alignment_gates") or []) if isinstance(g, dict)]
        if gates:
            lines.append("- alignment gates (attempt | aligned | corrections | applied | reason):")
            for gate in gates:
                lines.append(
                    "  - #"
                    + f"{gate.get('attempt', '?')} | aligned={gate.get('aligned')} | "
                    + f"corr={gate.get('corrections')} | applied={gate.get('applied')}"
                    + (f" | raise={gate.get('raise')}" if gate.get("raise") else "")
                    + (f" | {gate.get('reason')}" if gate.get("reason") else "")
                )
        warnings = item.get("warnings") or []
        for warning in warnings:
            lines.append(f"- warning: {warning}")
    if events:
        lines.append("- controller events around the failure:")
        for event in events[-12:]:
            lines.append(f"  - t={event.get('t')} [{event.get('kind')}] {event.get('message')}")
    return "\n".join(lines)


def format_deterministic_evidence(evidence: Optional[Mapping[str, Any]]) -> str:
    """Render controller-side execution evidence for the final adjudication.

    This is intentionally not a visual opinion: it summarizes the deterministic
    step outcome, Watcher verdict and slip/empty-hold monitor events.  The
    final VLM must reconcile its visual reading with this evidence instead of
    declaring a stack formed only because the cube slipped during descent.
    """
    if not isinstance(evidence, Mapping) or not evidence:
        return ""
    lines = [
        "DETERMINISTIC EXECUTION EVIDENCE (from the controller's watcher/monitor/"
        "step metrics; not a visual opinion — treat it as strong evidence):"
    ]
    last = evidence.get("last_skill")
    if isinstance(last, Mapping):
        lines.append(
            "- last skill: "
            f"{last.get('type', '?')} | step outcome_success="
            f"{last.get('outcome_success')} | reason="
            f"{str(last.get('outcome_reason', '') or 'none')[:240]}"
        )
    watcher = evidence.get("watcher")
    if isinstance(watcher, Mapping):
        lines.append(
            "- Watcher verdict: "
            f"{watcher.get('verdict', 'unknown')} | "
            f"{str(watcher.get('evidence', '') or '')[:240]}"
        )
    monitor = evidence.get("monitor_events") or []
    if monitor:
        rendered = []
        for event in list(monitor)[:8]:
            if isinstance(event, Mapping):
                kind = str(event.get("kind", "") or "?")
                detail = str(event.get("detail", "") or "")[:120]
                rendered.append(kind + (f": {detail}" if detail else ""))
            else:
                rendered.append(str(event))
        lines.append("- Monitor events: " + ", ".join(rendered))
    else:
        lines.append("- Monitor events: none")
    if "steps_succeeded" in evidence or "steps" in evidence:
        lines.append(
            f"- Step metrics: steps_succeeded={evidence.get('steps_succeeded', '?')}/"
            f"{evidence.get('steps', '?')}"
        )
    lines.append(
        "- FINAL ADJUDICATION RULES FOR THIS VERIFICATION:\n"
        "  * PRIMARY deterministic signal: the last pick/place/push step "
        "outcome_success. If it is false, the controller's physical placement "
        "check says the final placement failed — return aligned=false even if a "
        "close-up makes the cubes look overlapping. A stack formed only after the "
        "cube slipped/lost support is a LUCKY/PARTIAL recovery, not clean success.\n"
        "  * Watcher verdict is supporting evidence only, not a standalone veto: "
        "verify_place can false-fail when the LLM's target_xyz z is a base/table "
        "pixel rather than the target's top-face height.\n"
        "  * Monitor caveat: object_moved / object_disappeared and the step-end "
        "held_object_slipped event can be normal release bookkeeping (the object "
        "leaves the held state when the gripper opens). Only "
        "gripper_empty_while_holding while the gripper is still closed before "
        "release, or closedness reaching ~1.0 before descent, is a slip signal. "
        "Do NOT veto solely because of Watcher=fail or step-end held_object_slipped.\n"
        "  * For stacking, check actual 3-D support: the target cube's top face must "
        "be covered by the upper cube's bottom face. If BOTH cubes' top faces are "
        "visible, or one cube is behind/below the other on the tabletop, they are "
        "NOT stacked. A higher screen position in the front view can be perspective "
        "(a farther object), not higher z; partial overlap in a close-up wrist view "
        "is not proof of support. Use both wrist and front views and do not infer "
        "stacking from the task wording.\n"
        "  * If the instruction is not genuinely achieved, or the primary step outcome "
        "contradicts success, return success=false with a concise reason; otherwise "
        "judge the actual 3-D support from both views."
    )
    return "\n".join(lines)


def format_skill_refinements(refinements: Optional[Sequence[dict[str, Any]]]) -> str:
    """Render stored LLM-distilled skill rules (trigger -> check -> action)."""
    lines: list[str] = []
    for item in (refinements or [])[-6:]:
        if not isinstance(item, dict):
            continue
        skill = str(item.get("skill", "")).strip()
        trigger = str(item.get("trigger", "")).strip()
        check = str(item.get("check", "")).strip()
        action = str(item.get("action", "")).strip()
        if not (trigger or check or action):
            continue
        parts = [f"[{skill or '?'}]"]
        if trigger:
            parts.append(f"when: {trigger}")
        if check:
            parts.append(f"check: {check}")
        if action:
            parts.append(f"do: {action}")
        lines.append("- " + " | ".join(parts))
    return "\n".join(lines)


def format_common_skills(skills: Optional[Sequence[dict[str, Any]]]) -> str:
    """Render LLM-distilled portable, embodiment-agnostic skills."""
    lines: list[str] = []
    for item in (skills or [])[-5:]:
        if not isinstance(item, dict):
            continue
        skill = str(item.get("skill", "") or "?").strip()
        trigger = str(item.get("trigger", "") or "").strip()
        check = str(item.get("check", "") or "").strip()
        action = str(item.get("action", "") or "").strip()
        why = str(item.get("why_general", "") or "").strip()
        if not (trigger or check or action):
            continue
        parts = [f"[{skill}]"]
        if trigger:
            parts.append(f"when: {trigger}")
        if check:
            parts.append(f"check: {check}")
        if action:
            parts.append(f"do: {action}")
        if why:
            parts.append(f"why portable: {why}")
        lines.append("- " + " | ".join(parts))
    return "\n".join(lines)


def format_abstract_principles(
    principles: Optional[Sequence[dict[str, Any]]],
) -> str:
    """Render task-level, embodiment-agnostic principles (for transfer)."""
    lines: list[str] = []
    for item in (principles or [])[-6:]:
        if isinstance(item, Mapping):
            text = str(
                item.get("principle", item.get("text", item.get("action", "")))
            ).strip()
            why = str(item.get("why_general", item.get("why", ""))).strip()
        else:
            text, why = str(item).strip(), ""
        if not text:
            continue
        lines.append(
            f"- {text}" + (f" | why portable: {why}" if why else "")
        )
    return "\n".join(lines)


def format_embodiment_profile(profile: Optional[Mapping[str, Any]]) -> str:
    """Render target-specific onboarding/calibration memory (never transferred)."""
    if not isinstance(profile, Mapping) or not profile:
        return ""
    return json.dumps(dict(profile), ensure_ascii=False, indent=2)


def format_spatial_memory(entries: Optional[Sequence[dict[str, Any]]]) -> str:
    """Render same-scene spatial anchors (LLM-recorded, not transferable)."""
    lines: list[str] = []
    for item in (entries or [])[-8:]:
        if not isinstance(item, Mapping):
            continue
        parts = [f"[{item.get('kind', '?')}]"]
        if item.get("object"):
            parts.append(f"object={item['object']}")
        if item.get("surface"):
            parts.append(f"surface={item['surface']}")
        if item.get("target_xyz") is not None:
            parts.append(f"target_xyz={_fmt_vec(item['target_xyz'])}")
        for key in ("camera", "pixel", "camera2", "pixel2"):
            if item.get(key) is not None:
                parts.append(f"{key}={item[key]}")
        if item.get("confidence") is not None:
            parts.append(f"confidence={item['confidence']}")
        if item.get("evidence"):
            parts.append(f"evidence={str(item['evidence'])[:180]}")
        lines.append("- " + " | ".join(parts))
    return "\n".join(lines)


def format_avoid_actions(actions: Optional[Sequence[dict[str, Any]]]) -> str:
    """Render exact failed actions from the previous round."""
    lines: list[str] = []
    for item in (actions or [])[:8]:
        if isinstance(item, Mapping) and item:
            lines.append("- " + json.dumps(dict(item), ensure_ascii=False))
    return "\n".join(lines)


def format_outcome_ledger(entries: Optional[Sequence[dict[str, Any]]]) -> str:
    """Render recent robot-observable outcomes for LLM-owned convergence decisions."""
    lines: list[str] = []
    for item in (entries or [])[-8:]:
        if not isinstance(item, dict):
            continue
        outcome = str(item.get("outcome", "") or "").strip()
        if not outcome:
            outcome = "success" if item.get("verified_success") is True else "not_success"
        parts = [
            f"round {item.get('round', '?')}: {outcome}",
            f"steps={item.get('steps', '?')}",
            f"replans={item.get('replans', '?')}",
            f"align_corrections={item.get('alignment_corrections', '?')}",
            f"sim_time={item.get('simulation_time_s', '?')}s",
        ]
        if item.get("clean_success") is not None:
            parts.append(f"clean_success={bool(item.get('clean_success'))}")
        try:
            alert_count = int(item.get("monitor_alerts", 0) or 0)
        except (TypeError, ValueError):
            alert_count = 0
        if alert_count:
            parts.append(f"monitor_alerts={alert_count}")
        action = str(item.get("refined_action", "") or "").strip()
        lesson = str(item.get("lesson", "") or "").strip()
        if action:
            parts.append(f"refined_skill: {action[:220]}")
        elif lesson:
            parts.append(f"lesson: {lesson[:220]}")
        lines.append("- " + "; ".join(parts))
    return "\n".join(lines)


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
    skill_refinements: Optional[Sequence[dict[str, Any]]] = None,
    playbook: Optional[Mapping[str, Any]] = None,
    outcome_ledger: Optional[Sequence[dict[str, Any]]] = None,
    common_skills: Optional[Sequence[dict[str, Any]]] = None,
    abstract_principles: Optional[Sequence[dict[str, Any]]] = None,
    embodiment_profile: Optional[Mapping[str, Any]] = None,
    spatial_memory: Optional[Sequence[dict[str, Any]]] = None,
    avoid_actions: Optional[Sequence[dict[str, Any]]] = None,
    previous_round_images: Optional[Mapping[str, Any]] = None,
) -> list[dict[str, Any]]:
    """Build the multimodal first-turn planning messages from real-robot inputs."""
    obs = _with_workspace(observation, workspace_min, workspace_max)
    system_prompt = REAL_ROBOT_SYSTEM_PROMPT
    if _prompt_only():
        system_prompt += PROMPT_ONLY_PLAN_ADDENDUM
    messages: list[dict[str, Any]] = [{"role": "system", "content": system_prompt}]
    messages.extend(_normalize_history(history))
    sections: list[str] = []
    profile_text = format_embodiment_profile(embodiment_profile)
    if profile_text:
        sections.append(
            "TARGET-SPECIFIC ONBOARDING/CALIBRATION (measured on THIS arm/gripper "
            "and its current camera geometry; NOT transferred from another robot. "
            "Use it as a target prior and re-check the current images as objects move):\n"
            + profile_text
        )
    spatial_text = format_spatial_memory(spatial_memory)
    if spatial_text:
        sections.append(
            "SPATIAL MEMORY for THIS reset scene/seed (target_xyz/pixels recorded "
            "by the LLM after earlier observations/actions; they are scene-specific, "
            "NOT transferable to another scene. Re-check the current images: use a "
            "recorded point only if the object is still there; if it fails, revise "
            "or drop it in your next reflection instead of blindly repeating). "
            "Surface roles matter: a `place` entry with surface=top is the authoritative "
            "top-face drop anchor; NEVER place at a base/side/center point. After an "
            "alignment abort/reversal, prefer the verified top-face anchor over a fresh "
            "wrist click that gives a z >2 cm lower (that is the base/side). You are the "
            "sole decision maker for the next target — no deterministic plan check will "
            "block or rewrite it; use the verified top-face anchor as a strong prior and "
            "re-ground if the current images disagree:\n"
            + spatial_text
        )
    avoid_text = format_avoid_actions(avoid_actions)
    if avoid_text:
        sections.append(
            "FAILED ACTIONS TO AVOID — these exact actions failed in the previous "
            "round of this same scene. This is guidance only, not a hard filter: you "
            "decide. Repeating an identical target_xyz / relative delta / camera-pixel "
            "pair is usually unwise — re-ground from CURRENT images and consider a "
            "different pixel pair, depth, approach or target point:\n"
            + avoid_text
        )
    abstract_text = format_abstract_principles(abstract_principles)
    if abstract_text:
        sections.append(
            "ABSTRACT TASK PRINCIPLES (LLM-distilled, embodiment-agnostic; reason "
            "from these first, then adapt to this robot/gripper's current images, "
            "calibration and grasp behavior — they are guidance, not hard rules):\n"
            + abstract_text
        )
    common_text = format_common_skills(common_skills)
    if common_text:
        sections.append(
            "PORTABLE COMMON SKILL LIBRARY (LLM-distilled, embodiment-agnostic "
            "knowledge; adapt it to the current robot/gripper rather than copying "
            "coordinates):\n" + common_text
        )
    ledger_text = format_outcome_ledger(outcome_ledger)
    if ledger_text:
        sections.append(
            "YOUR OUTCOME LEDGER (previous rounds, robot-observable metrics only — "
            "you own convergence and speed decisions):\n" + ledger_text
        )
    if isinstance(playbook, Mapping) and playbook:
        sections.append(
            "YOUR LLM-AUTHORED PLAYBOOK from the previous reflection "
            "(you decide whether to keep it, revise it, or speed-optimize it):\n"
            + json.dumps(dict(playbook), ensure_ascii=False)
        )
    refinement_text = format_skill_refinements(skill_refinements)
    if refinement_text:
        sections.append(
            "Learned skill refinements from earlier rounds "
            "(choose what to apply using the outcome ledger; these are guidance, not hard rules):\n"
            + refinement_text
        )
    sections.append(
        "Convergence and speed are YOUR decision. After a success, prefer the approach that "
        "worked and try to finish with fewer steps, fewer replans, fewer alignment corrections, "
        "and less simulation time. After a failure, adapt or switch based on the newest "
        "reflection and ledger instead of repeating a failing approach or oscillating between "
        "contradictory corrections. Decide explicitly in your next reflection playbook."
    )
    trailing = "\n\n".join(sections + [f"Instruction: {instruction}"])
    previous_parts = _previous_round_image_parts(previous_round_images)
    leading = (
        "The first attached camera images are the CURRENT camera views. Use them for all "
        "object/target locations; do not assume any hidden coordinates."
    )
    if previous_parts:
        leading += (
            " Later images explicitly labelled PREVIOUS ROUND are historical multi-view "
            "frames from the previous round, not the current state."
        )
    user_parts = _user_parts(obs, leading_text=leading, trailing_text=trailing)
    if previous_parts:
        # Keep current images first, then historical views, then the instruction.
        user_parts = user_parts[:-1] + previous_parts + [user_parts[-1]]
    messages.append({"role": "user", "content": user_parts})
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
    failure_process: Optional[Any] = None,
) -> list[dict[str, Any]]:
    """Build fresh-image feedback messages; no oracle success/targets are included."""
    obs = _with_workspace(observation, workspace_min, workspace_max)
    feedback_system = REAL_ROBOT_SYSTEM_PROMPT + REAL_FEEDBACK_SUFFIX
    if _prompt_only():
        feedback_system += PROMPT_ONLY_FEEDBACK_ADDENDUM
    messages: list[dict[str, Any]] = [{"role": "system", "content": feedback_system}]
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
    failure_text = format_failure_process(failure_process)
    if failure_text:
        lines.append("DETAILED EXECUTION PROCESS of the failed skill(s) (use the whole process to find the root cause):")
        lines.append(failure_text)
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
    failure_process: Optional[Any] = None,
    deterministic_evidence: Optional[Mapping[str, Any]] = None,
) -> list[dict[str, Any]]:
    """Build final verification messages from fresh images + real state only."""
    obs = _with_workspace(observation, workspace_min, workspace_max)
    verify_system = REAL_ROBOT_SYSTEM_PROMPT + REAL_VERIFY_SUFFIX
    if _prompt_only():
        verify_system += PROMPT_ONLY_VERIFY_ADDENDUM
    messages: list[dict[str, Any]] = [{"role": "system", "content": verify_system}]
    messages.extend(_normalize_history(history))
    lines = ["Executed skills (context only; not proof of success):"]
    lines.extend(f"- {item}" for item in (trace or []))
    failure_text = format_failure_process(failure_process)
    if failure_text:
        lines.append("DETAILED EXECUTION PROCESS of the failed skill(s) in this round:")
        lines.append(failure_text)
    evidence_text = format_deterministic_evidence(deterministic_evidence)
    if evidence_text:
        lines.append("")
        lines.append(evidence_text)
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
    max_attempts: int = 0,
    previous_attempts: Optional[Sequence[dict[str, Any]]] = None,
) -> list[dict[str, Any]]:
    """Build the pre-release visual alignment-gate messages (current hover views).

    ``max_attempts`` is kept for signature compatibility only; the controller
    imposes no numeric attempt limit — the LLM decides to release, correct,
    raise or abort.  ``previous_attempts`` is the full record of what was
    already tried so the model can avoid oscillating corrections.
    """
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
    lines.append(f"Alignment attempt: {int(attempt)} (you decide the next action; no attempt cap).")
    if previous_attempts:
        lines.append(
            "Previous alignment decisions for THIS place step only (corrections "
            "already applied — do not blindly repeat an opposite correction). "
            "A new place step resets the self-enforced correction/raise/travel/time "
            "budget to zero; earlier place steps in the conversation history are "
            "stale root-cause context and must not make you abort this fresh step."
        )
        for item in previous_attempts[-8:]:
            geo = item.get("geometry") if isinstance(item.get("geometry"), dict) else {}
            try:
                geo_err_mm = round(float(geo.get("xy_error_m")) * 1000.0, 1)
            except (TypeError, ValueError):
                geo_err_mm = None
            lines.append(
                "- "
                + json.dumps(
                    {
                        "action": item.get("action", ""),
                        "aligned": item.get("aligned"),
                        "corrections_applied": item.get("corrections"),
                        "applied": item.get("applied"),
                        "raise": item.get("raise", False),
                        "geometry_xy_error_mm": geo_err_mm,
                        "geometry_correction_xy": geo.get("correction_xy"),
                        "geometry_correction_used": item.get("geometry_correction", False),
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
        "Inspect the CURRENT wrist/front/overhead views at this hover pose and decide the next action "
        "(release / correct / raise / abort) plus whether the object is still held. "
        "A visible vertical gap is expected at this hover; do not ask to lower it. "
        "PROMPT-ONLY: the controller will not compute, veto or override geometry and will not enforce "
        "holding/correction/raise/time/travel budgets — it executes your chosen action and corrections "
        "directly. You must verify the XY relation yourself from the images (and object_pixel(s) if you "
        "report them). The wrist camera moves with the held cube, so its apparent offset sign can be wrong; "
        "report object_pixel/object_camera (plus object_pixel2/object_camera2) every time and, when "
        "previous attempts show geometry_xy_error_mm / geometry_correction_xy, trust that measured residual "
        "as PRIMARY XY evidence; do not flip "
        "direction based only on wrist-view peek. If corrections repeat without progress or the direction "
        "oscillates, STOP nudging yourself: action=raise or abort and re-ground from fresh views. Never "
        "release unless you have visually confirmed alignment; never request a correction outside your "
        "self-enforced ±0.05 m / 4-correction / 2-raise budget. Return the JSON now."
    )
    lines.append(f"Instruction: {instruction}")
    messages.append(
        {
            "role": "user",
            "content": _user_parts(
                obs,
                leading_text=(
                    "The attached images are the CURRENT views at the pre-release hover pose. "
                    "The gripper is still closed. Check the images to judge whether the object is still held."
                ),
                trailing_text="\n".join(lines),
            ),
        }
    )
    return messages


def build_real_motion_messages(
    instruction: str,
    *,
    observation: RobotObservation,
    workspace_min: np.ndarray,
    workspace_max: np.ndarray,
    skill: str = "",
    phase: str = "",
    tcp: Optional[Sequence[float]] = None,
    trace: Optional[Sequence[str]] = None,
    history: Optional[Sequence[dict[str, Any]]] = None,
    skill_goal: Optional[Mapping[str, Any]] = None,
) -> list[dict[str, Any]]:
    """Build the motion-proposal messages for a skill phase (current views)."""
    obs = _with_workspace(observation, workspace_min, workspace_max)
    messages: list[dict[str, Any]] = [
        {"role": "system", "content": REAL_ROBOT_SYSTEM_PROMPT + REAL_MOTION_SUFFIX}
    ]
    messages.extend(_normalize_history(history))
    lines = ["Propose the next small relative motion for the current skill phase."]
    lines.append(
        "Current skill/phase: "
        + json.dumps(
            {
                "skill": str(skill),
                "phase": str(phase),
                "tcp_xyz_m": None
                if tcp is None
                else [float(v) for v in np.asarray(tcp, dtype=float).reshape(-1)[:3]],
                "skill_goal": dict(skill_goal or {}),
            },
            ensure_ascii=False,
        )
    )
    if trace:
        lines.append("Executed skills so far (context only):")
        lines.extend(f"- {item}" for item in trace)
    lines.append(
        "Inspect the CURRENT images (wrist/front/overhead) and robot state, then "
        "reply with the motion JSON object. Return the JSON now."
    )
    lines.append(f"Instruction: {instruction}")
    messages.append(
        {"role": "user", "content": _user_parts(
            obs,
            leading_text=(
                "The attached images are the CURRENT views at this skill phase. "
                "The gripper is closed when holding an object."
            ),
            trailing_text="\n".join(lines),
        )}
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
    failure_process: Optional[Any] = None,
    external_note: str = "",
    playbook: Optional[Mapping[str, Any]] = None,
    outcome_ledger: Optional[Sequence[dict[str, Any]]] = None,
    common_skills: Optional[Sequence[dict[str, Any]]] = None,
    abstract_principles: Optional[Sequence[dict[str, Any]]] = None,
    embodiment_profile: Optional[Mapping[str, Any]] = None,
    spatial_memory: Optional[Sequence[dict[str, Any]]] = None,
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
    profile_text = format_embodiment_profile(embodiment_profile)
    if profile_text:
        lines.append(
            "TARGET-SPECIFIC ONBOARDING/CALIBRATION (this target only; update your "
            "behavior if observations contradict it):"
        )
        lines.append(profile_text)
    spatial_text = format_spatial_memory(spatial_memory)
    if spatial_text:
        lines.append(
            "YOUR CURRENT SPATIAL MEMORY for this same reset scene (keep/revise/drop; "
            "only record points you can justify from verified actions/observations):"
        )
        lines.append(spatial_text)
    if external_note:
        lines.append(
            "EXTERNAL COMPLETION CHECK (binary retry signal only; no simulator state or object "
            f"coordinates were provided): NOT ACHIEVED — {external_note}"
        )
    ledger_text = format_outcome_ledger(outcome_ledger)
    if ledger_text:
        lines.append(
            "YOUR OUTCOME LEDGER (previous rounds, robot-observable metrics only):"
        )
        lines.append(ledger_text)
    if isinstance(playbook, Mapping) and playbook:
        lines.append(
            "YOUR CURRENT LLM-AUTHORED PLAYBOOK (keep, revise, or speed-optimize it): "
            + json.dumps(dict(playbook), ensure_ascii=False)
        )
    common_text = format_common_skills(common_skills)
    if common_text:
        lines.append(
            "YOUR PREVIOUS PORTABLE COMMON SKILL LIBRARY (merge, revise, or drop "
            "entries as you judge best — keep only knowledge that should transfer "
            "to other arms/grippers/cameras):"
        )
        lines.append(common_text)
    abstract_text = format_abstract_principles(abstract_principles)
    if abstract_text:
        lines.append(
            "YOUR PREVIOUS ABSTRACT TASK PRINCIPLES (revise/merge/drop; keep "
            "only embodiment-agnostic task-level guidance, no source-specific "
            "camera preferences, coordinates or numeric gripper thresholds):"
        )
        lines.append(abstract_text)
    if trace:
        lines.append("Executed skill trace:")
        lines.extend(f"- {item}" for item in trace)
    failure_text = format_failure_process(failure_process)
    if failure_text:
        lines.append("DETAILED FAILURE EXECUTION PROCESS (per-skill outcomes, phases, alignment gates, observed warnings):")
        lines.append(failure_text)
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
        "You own convergence and speed: compare the outcome ledger and current playbook, "
        "then write your updated playbook (active_skills/recipe/speed_goal/reason). "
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


def build_real_onboarding_messages(
    instruction: str,
    *,
    observation: RobotObservation,
    workspace_min: np.ndarray,
    workspace_max: np.ndarray,
    embodiment_name: str = "",
) -> list[dict[str, Any]]:
    """Build the target-specific pre-action onboarding/calibration request."""
    obs = _with_workspace(observation, workspace_min, workspace_max)
    messages: list[dict[str, Any]] = [
        {
            "role": "system",
            "content": REAL_ROBOT_SYSTEM_PROMPT + REAL_ONBOARDING_SUFFIX,
        }
    ]
    lines = [
        "PRE-ACTION ONBOARDING / CALIBRATION — inspect this target's current views and state.",
        f"Embodiment: {embodiment_name or 'current robot'}",
        f"Instruction: {instruction}",
    ]
    messages.append(
        {
            "role": "user",
            "content": _user_parts(
                obs,
                leading_text="The attached images are THIS target's current camera views.",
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
    "REAL_MOTION_SUFFIX",
    "REAL_REFLECT_SUFFIX",
    "build_real_plan_messages",
    "build_real_feedback_messages",
    "build_real_verify_messages",
    "build_real_align_messages",
    "build_real_reflect_messages",
    "build_real_onboarding_messages",
]
