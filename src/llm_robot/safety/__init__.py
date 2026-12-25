"""Deterministic safety layer (System 0/1 arbitration).

The language planner (System 2) proposes motion *intent*; this package owns the
deterministic checks that decide whether that intent may physically execute.
Nothing here calls a language model.
"""

from .release_interlock import (
    GeometryAlignmentCheck,
    ReleaseArbitration,
    ReleaseInterlock,
    ReleaseInterlockConfig,
    check_geometry_alignment,
)

__all__ = [
    "GeometryAlignmentCheck",
    "ReleaseArbitration",
    "ReleaseInterlock",
    "ReleaseInterlockConfig",
    "check_geometry_alignment",
]
