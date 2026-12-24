"""Static DexSuite robot catalogs (no torch / Genesis imports).

Kept separate from ``bootstrap`` so the UI can render its selectors instantly
while the heavy DexSuite runtime loads in a background thread.
"""

from __future__ import annotations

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
