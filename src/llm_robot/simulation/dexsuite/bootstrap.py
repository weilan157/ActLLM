"""Upstream DexSuite/Genesis bootstrap, compatibility shims, and catalog helpers.

The module deliberately contains no robot-control logic. It centralises the
workarounds needed for the installed DexSuite/Genesis/PyTorch combination and
caches registry lookups so the UI can query robot catalogs cheaply.
"""

from __future__ import annotations

import os
import sys
from functools import lru_cache
from typing import Any, Optional

import numpy as np
import torch

from .catalog import GRIPPERS, IK_MAX_POS_ERROR, MANIPULATORS, SINGLE_ARM_ENVS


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


def _ensure_console_encoding() -> None:
    """Make DexSuite's emoji startup logs safe on legacy Windows code pages.

    Windows consoles often default to GBK/cp1252; DexSuite prints emoji and
    aborts with ``UnicodeEncodeError`` while building the first scene. Replacing
    unencodable characters keeps the console usable without forcing every
    caller to remember ``PYTHONUTF8=1``. UTF-8 streams are already safe and are
    left untouched.
    """
    for stream in (sys.stdout, sys.stderr):
        encoding = str(getattr(stream, "encoding", "") or "").lower().replace("-", "")
        if not encoding or encoding == "utf8":
            continue
        try:
            stream.reconfigure(errors="replace")  # type: ignore[union-attr]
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


@lru_cache(maxsize=1)
def import_dexsuite():
    """Import DexSuite lazily with the torch.jit.script compatibility shim."""
    global _DEVICE_READY
    _ensure_console_encoding()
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


@lru_cache(maxsize=1)
def list_environments() -> list[str]:
    """Return curated single-arm DexSuite environments present in the registry."""
    try:
        ds = import_dexsuite()  # noqa: F841
        from dexsuite.core.registry import ENV_REG
    except Exception:
        return list(SINGLE_ARM_ENVS)
    available = set(ENV_REG)
    return [name for name in SINGLE_ARM_ENVS if name in available]


@lru_cache(maxsize=1)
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


@lru_cache(maxsize=1)
def list_grippers() -> list[str]:
    """Return gripper model names registered in DexSuite (fallback: curated list)."""
    try:
        ds = import_dexsuite()  # noqa: F841
        from dexsuite.core.registry import GRIP_REG
    except Exception:
        return list(GRIPPERS)
    available = sorted(GRIP_REG)
    return [name for name in GRIPPERS if name in set(available)]


@lru_cache(maxsize=32)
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
