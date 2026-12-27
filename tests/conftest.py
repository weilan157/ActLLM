"""Test defaults: exercise the legacy strict layer in old regression tests.

Prompt-only mode is the shipped default (``LLM_ROBOT_PROMPT_ONLY=1`` in code and
``.env.example``).  Existing tests predate the prompt-only refactor and assert
the legacy strict/validator/interlock behaviour, so set 0 here; tests that
specifically cover prompt-only mode monkeypatch it back to 1.
"""

from __future__ import annotations

import os

os.environ.setdefault("LLM_ROBOT_PROMPT_ONLY", "0")
# Keep test runs from scattering UI session logs; log-retention tests set an
# explicit tmp path.
os.environ.setdefault("LLM_ROBOT_SESSION_LOG", "0")
