"""System 1 execution runtime (XR-Harness-inspired layout).

The executor used to mix three concerns in one ~2000-line class: replaying
action chunks, deciding whether a skill actually succeeded, and storing
lessons.  Following the XR-Harness split (RAP runtime / Cerebellum /
Watcher-Monitor / Scene Memory), this package separates them:

* :mod:`capabilities`   - RAP-style ``describe/read/write`` capability
  discovery for ``RobotBackend`` (System 0 boundary);
* :mod:`verifier`       - the *Watcher*: does a skill's physical state match
  the requested outcome? (three layers: command completion, physical state,
  task completion);
* :mod:`monitor`        - the *Monitor*: watches the scene over time for
  slips, drops, occlusion and unexpected movement;
* :mod:`scene_memory`   - structured, searchable task experience (not prose).

Everything here is pure NumPy / plain dataclasses (no torch, no simulator
imports) so it stays importable from the agent layer.
"""

from .alignment import (
    AlignmentBudget,
    AlignmentOutcome,
    evaluate_alignment,
)
from .capabilities import (
    Capability,
    CapabilityConstraint,
    DeviceDescriptor,
    RobotDescriptor,
    describe_backend,
)
from .monitor import MonitorEvent, SceneMonitor, SceneMonitorConfig
from .scene_memory import SceneMemory, SceneMemoryEntry
from .verifier import (
    PlacementVerification,
    SkillVerifier,
    VerificationReport,
    VerificationVerdict,
    verify_place,
)

__all__ = [
    "AlignmentBudget",
    "AlignmentOutcome",
    "evaluate_alignment",
    "Capability",
    "CapabilityConstraint",
    "DeviceDescriptor",
    "RobotDescriptor",
    "describe_backend",
    "MonitorEvent",
    "SceneMonitor",
    "SceneMonitorConfig",
    "SceneMemory",
    "SceneMemoryEntry",
    "PlacementVerification",
    "SkillVerifier",
    "VerificationReport",
    "VerificationVerdict",
    "verify_place",
]
