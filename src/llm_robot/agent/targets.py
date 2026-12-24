"""Target-name resolution, colour handling and instruction parsing for DexSuite plans."""

from __future__ import annotations

import re
from typing import Optional

import numpy as np


TARGET_ALIASES: dict[str, tuple[str, ...]] = {
    "cube": ("cube_pos", "cube"),
    "goal": ("goal_pos", "goal"),
    "target": ("target_pos", "target"),
    "mug": ("mug_pos", "mug"),
    "rack": ("rack_pos", "rack"),
    "apple": ("apple_pos", "apple"),
    "lemon": ("lemon_pos", "lemon"),
    "pan": ("pan_pos", "pan"),
    "mat": ("mat_inner", "mat"),
    "bowl": ("bowl_pos", "bowl"),
    "drill": ("drill_pos", "drill_tip", "drill"),
    "machine": ("machine_pos", "machine"),
    "wrench": ("wrench_pos", "wrench"),
    "hook": ("hook_frame_pos", "hook"),
    "stand": ("stand_pos", "stand"),
}

# Generic Chinese object nouns: they name an object kind regardless of colour
# ("白色方块" -> cube, "红色小球" -> the ball/goal marker). Checked alongside
# the colour matches so mixed sentences like "把白色方块放到红色小球左边"
# resolve both targets.
GENERIC_TARGET_WORDS: dict[str, tuple[str, ...]] = {
    "方块": ("cube_pos", "cube"),
    "立方体": ("cube_pos", "cube"),
    "方体": ("cube_pos", "cube"),
    "木块": ("cube_pos", "cube"),
    "积木": ("cube_pos", "cube"),
    "小球": ("goal_pos", "target_pos"),
    "球": ("goal_pos", "target_pos"),
    "圆球": ("goal_pos", "target_pos"),
    "目标": ("goal_pos", "target_pos"),
    "杯子": ("mug_pos", "mug"),
    "锅": ("pan_pos", "pan"),
    "碗": ("bowl_pos", "bowl"),
    "苹果": ("apple_pos", "apple"),
    "柠檬": ("lemon_pos", "lemon"),
    "螺丝刀": ("drill_pos", "drill_tip"),
    "电钻": ("drill_pos", "drill_tip"),
}

COLOR_LABELS_ZH: dict[str, str] = {
    "red": "红色",
    "blue": "蓝色",
    "green": "绿色",
    "white": "白色",
    "black": "黑色",
    "yellow": "黄色",
    "orange": "橙色",
    "purple": "紫色",
    "brown": "棕色",
    "gray": "灰色",
    "grey": "灰色",
}

# Colour words the rule planner maps onto suffixed cube targets like cube_a_pos.
# The DexSuite stack environment labels its cubes only by index, so colour hints
# ("red cube", "红色方块") are resolved against these conventional orderings.
COLOR_TARGET_HINTS: dict[str, str] = {
    "red": "a",
    "红": "a",
    "红色": "a",
    "blue": "b",
    "蓝": "b",
    "蓝色": "b",
    "green": "c",
    "绿": "c",
    "绿色": "c",
}

# Colour words -> coarse colour name, used when targets carry a real colour label
# (from DexSuite object surfaces) instead of the index convention above.
COLOR_WORDS: dict[str, str] = {
    "red": "red",
    "红": "red",
    "红色": "red",
    "blue": "blue",
    "蓝": "blue",
    "蓝色": "blue",
    "green": "green",
    "绿": "green",
    "绿色": "green",
}


def _position_targets(targets: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    """Keep only 3D position entries, dropping orientations like `cube_a_quat`."""
    filtered: dict[str, np.ndarray] = {}
    for name, value in (targets or {}).items():
        if "quat" in str(name).lower():
            continue
        vec = np.asarray(value, dtype=float).reshape(-1)
        if vec.size != 3:
            continue
        filtered[str(name)] = vec
    return filtered


def _color_name_map(targets: dict[str, np.ndarray]) -> dict[str, str]:
    """Fallback colour map derived from target names (cube_a -> red, etc.)."""
    colors: dict[str, str] = {}
    for name in targets:
        lowered = name.lower()
        if not lowered.startswith("cube_"):
            continue
        for color, suffix in COLOR_TARGET_HINTS.items():
            if f"_{suffix}" in lowered and color in ("red", "blue", "green"):
                colors[name] = color
                break
    return colors

COORD_RE = re.compile(
    r"(-?\d+(?:\.\d+)?)\s*(?:,|/|\s)\s*(-?\d+(?:\.\d+)?)\s*(?:,|/|\s)\s*(-?\d+(?:\.\d+)?)"
)


def _resolve_target_name(
    name: str,
    targets: dict[str, np.ndarray],
    color_map: Optional[dict[str, str]] = None,
) -> Optional[str]:
    if not name:
        return None
    lowered = name.lower()
    for existing in targets:
        if existing.lower() == lowered:
            return existing
    # Colour-qualified names from the model ("green_cube", "red_cube_c_pos").
    colors = color_map if color_map else _color_name_map(targets)
    for word, color in COLOR_WORDS.items():
        if word in lowered:
            for existing in targets:
                if colors.get(existing) == color:
                    return existing
    for word, suffix in COLOR_TARGET_HINTS.items():
        if word in lowered:
            for existing in targets:
                name_l = existing.lower()
                if name_l.startswith("cube_") and f"_{suffix}" in name_l:
                    return existing
    patterns = TARGET_ALIASES.get(lowered)
    if patterns:
        for pattern in patterns:
            for existing in targets:
                if pattern in existing.lower():
                    return existing
    for existing in targets:
        if lowered in existing.lower() or existing.lower() in lowered:
            return existing
    return None


def _find_target(text: str, targets: dict[str, np.ndarray]) -> Optional[str]:
    """Match a target name from the instruction against available environment targets."""
    lowered = text.lower()
    # Colour-qualified targets first: "red cube" -> cube_a_pos, "蓝色方块" -> cube_b_pos.
    for color, suffix in COLOR_TARGET_HINTS.items():
        if color not in lowered:
            continue
        for name in targets:
            name_l = name.lower()
            if name_l.startswith("cube_") and f"_{suffix}" in name_l:
                return name
    for alias, patterns in TARGET_ALIASES.items():
        if alias not in lowered:
            continue
        for pattern in patterns:
            for name in targets:
                if pattern in name.lower():
                    return name
    for name in targets:
        if name.lower() in lowered:
            return name
    return None


def _find_targets_in_order(
    text: str,
    targets: dict[str, np.ndarray],
    color_map: Optional[dict[str, str]] = None,
) -> list[str]:
    """Return every known target mentioned in `text`, ordered by first appearance."""
    lowered = text.lower()
    hits: list[tuple[int, str]] = []
    colors = color_map if color_map else _color_name_map(targets)

    # 1. Colour-qualified targets: prefer the real colour labels carried by the
    # environment objects ("红/red" -> whichever target is actually red), falling
    # back to the legacy cube_a/b/c index convention when no labels exist.
    for word, color in COLOR_WORDS.items():
        position = lowered.find(word)
        if position < 0:
            continue
        matched_colour = False
        for name in targets:
            if colors.get(name) == color:
                hits.append((position, name))
                matched_colour = True
        if not matched_colour:
            suffix = COLOR_TARGET_HINTS.get(word)
            if suffix:
                for name in targets:
                    name_l = name.lower()
                    if name_l.startswith("cube_") and f"_{suffix}" in name_l:
                        hits.append((position, name))

    # 1b. Generic Chinese nouns (方块/小球/…): matched even when a colour word
    # already matched another target, so "把白色方块放到红色小球左边" finds both.
    # Only applied when the noun maps to exactly one target: in a multi-cube
    # scene ("方块" -> cube_a/b/c) the colour words already resolved the targets.
    for word, patterns in GENERIC_TARGET_WORDS.items():
        position = lowered.find(word)
        if position < 0:
            continue
        matched = [
            name for name in targets if any(pattern in name.lower() for pattern in patterns)
        ]
        if len(matched) == 1:
            hits.append((position, matched[0]))

    # 2. Explicit target names, including short forms without the _pos suffix
    # ("cube_b" mentions cube_b_pos).
    for name in targets:
        name_l = name.lower()
        short = name_l[:-4] if name_l.endswith("_pos") else name_l
        position = lowered.find(name_l)
        if position < 0:
            position = lowered.find(short)
        if position >= 0:
            hits.append((position, name))

    # 3. Generic aliases only when nothing explicit matched (avoids the generic
    # "cube" alias matching every cube_* target at once).
    if not hits:
        for alias, patterns in TARGET_ALIASES.items():
            position = lowered.find(alias)
            if position < 0:
                continue
            for pattern in patterns:
                for name in targets:
                    if pattern in name.lower():
                        hits.append((position, name))
    ordered: list[str] = []
    for _, name in sorted(hits, key=lambda item: item[0]):
        if name not in ordered:
            ordered.append(name)
    return ordered


def _find_pick_and_place_targets(
    instruction: str,
    targets: dict[str, np.ndarray],
    color_map: Optional[dict[str, str]] = None,
) -> tuple[Optional[str], Optional[str]]:
    """Split pick/place instructions so each clause resolves its own target."""
    pick_target: Optional[str] = None
    place_target: Optional[str] = None
    pick_words = ("pick", "grasp", "grab", "拿", "抓", "取")
    place_words = ("place", "put", "drop", "stack", "on top", "放", "倒", "叠")
    clauses = re.split(r"\b(?:and then|then|and)\b|[，,。;；]", instruction, flags=re.IGNORECASE)
    for clause in clauses:
        clause = clause.strip()
        if not clause:
            continue
        lowered = clause.lower()
        mentioned = _find_targets_in_order(clause, targets, color_map)
        if not mentioned:
            continue
        has_place = any(word in lowered for word in place_words)
        has_pick = any(word in lowered for word in pick_words)
        if has_place and len(mentioned) >= 2:
            # e.g. "把红色方块放到蓝色方块上": first mention is the source,
            # last mention is the destination.
            if pick_target is None:
                pick_target = mentioned[0]
            if place_target is None:
                place_target = mentioned[-1]
        elif has_place:
            place_target = mentioned[-1] if place_target is None else place_target
        elif has_pick:
            pick_target = mentioned[0] if pick_target is None else pick_target
        else:
            pick_target = mentioned[0] if pick_target is None else pick_target
    if pick_target is None and place_target is None:
        mentioned = _find_targets_in_order(instruction, targets, color_map)
        if mentioned:
            lowered = instruction.lower()
            if any(word in lowered for word in place_words) and len(mentioned) >= 2:
                pick_target, place_target = mentioned[0], mentioned[-1]
            elif any(word in lowered for word in place_words):
                place_target = mentioned[-1]
            else:
                pick_target = mentioned[0]
    return pick_target, place_target
