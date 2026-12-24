"""Compatibility facade for the DexSuite planning agent.

The implementation moved to :mod:`llm_robot.agent` (schemas, targets, policies,
prompts, validation, parsers, rule planner, supervisor and DeepSeek facade).
This module keeps the historical import path used by the demo, README commands
and tests, and re-exports the exact same objects.  Do not add logic here.
"""

from __future__ import annotations

# Preserve the original module namespace (these imports were also exposed by
# the pre-split planner module and are kept for compatibility).
import json
import re
from dataclasses import dataclass, field
from typing import Any, Callable, Optional, Sequence

import numpy as np

from ..agent.deepseek_planner import DexSuitePlanner, plan_dexsuite_instruction
from ..agent.parsers import (
    _extract_json_object,
    parse_feedback_response,
    parse_plan_response,
    parse_verify_response,
)
from ..agent.policies import (
    BESIDE_OFFSET_M,
    BESIDE_WORDS,
    _apply_beside_offsets,
    _beside_offset,
    _enforce_grasp_target,
)
from ..agent.prompts import (
    DEXSUITE_FEEDBACK_SUFFIX,
    DEXSUITE_SYSTEM_PROMPT,
    DEXSUITE_VERIFY_SUFFIX,
    _available_targets_text,
    _format_state_feedback,
    _history_messages,
    build_feedback_prompt,
    build_plan_prompt,
    build_verify_prompt,
)
from ..agent.rule_planner import RuleBasedDexSuitePlanner
from ..agent.schemas import (
    ALLOWED_STEP_TYPES,
    MAX_PLAN_STEPS,
    DemoPlan,
    DemoPlanStep,
    FeedbackDecision,
)
from ..agent.targets import (
    COLOR_LABELS_ZH,
    COLOR_TARGET_HINTS,
    COLOR_WORDS,
    COORD_RE,
    GENERIC_TARGET_WORDS,
    TARGET_ALIASES,
    _color_name_map,
    _find_pick_and_place_targets,
    _find_target,
    _find_targets_in_order,
    _position_targets,
    _resolve_target_name,
)
from ..agent.validation import _validate_steps
from ..config import LLMSettings
from ..planning.deepseek_client import DeepSeekClient
