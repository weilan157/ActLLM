"""Per-environment last-used arm/gripper persistence for the desktop demo."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

# Robot choices are remembered per environment so reopening the demo or
# switching back does not require re-selecting the arm/gripper every time.
ROBOT_CACHE_ENV = "LLM_ROBOT_DEMO_CACHE"


def robot_cache_path() -> Path:
    override = os.environ.get(ROBOT_CACHE_ENV)
    if override:
        return Path(override)
    return Path.home() / ".cache" / "llm_robot" / "demo_robot_cache.json"


def load_robot_cache() -> dict[str, Any]:
    """Read the remembered {env: {manipulator, gripper}} choices."""
    path = robot_cache_path()
    empty: dict[str, Any] = {"last_env": "", "envs": {}}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return empty
    if not isinstance(data, dict):
        return empty
    envs = data.get("envs")
    if not isinstance(envs, dict):
        envs = {}
    return {"last_env": str(data.get("last_env", "")), "envs": envs}


def save_robot_cache(cache: dict[str, Any]) -> None:
    path = robot_cache_path()
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(cache, indent=2, ensure_ascii=False), encoding="utf-8")
    except Exception:
        pass
