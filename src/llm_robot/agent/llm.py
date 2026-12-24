"""DeepSeek client lifecycle and model-tier settings shared by the planning agent."""

from __future__ import annotations

import time
from typing import Any, Callable, Optional

from ..config import LLMSettings
from ..models.deepseek_client import DeepSeekClient


class LLMStage:
    """Own the model-tier settings and DeepSeek client factory for the agent.

    The stage is deliberately unaware of planning schemas: callers build the
    messages and parse the returned raw text.  It centralizes the tier rules
    (planning/verification use ``llm_settings``; per-step supervision uses
    ``supervisor_settings``) and the timed JSON-mode client call.
    """

    def __init__(
        self,
        llm_settings: Optional[LLMSettings] = None,
        *,
        use_deepseek: bool = True,
        supervisor_settings: Optional[LLMSettings] = None,
        client_factory: Optional[Callable[[LLMSettings], Any]] = None,
    ) -> None:
        self.llm_settings = llm_settings
        self.use_deepseek = bool(use_deepseek)
        if supervisor_settings is not None:
            self.supervisor_settings: Optional[LLMSettings] = supervisor_settings
        elif llm_settings is not None:
            self.supervisor_settings = llm_settings.supervisor
        else:
            self.supervisor_settings = None
        # Injectable so tests (or a different backend) can supply the client.
        self.client_factory: Callable[[LLMSettings], Any] = client_factory or DeepSeekClient

    @property
    def ready(self) -> bool:
        return bool(
            self.use_deepseek and self.llm_settings is not None and self.llm_settings.configured
        )

    @property
    def name(self) -> str:
        return "deepseek" if self.ready else "rules"

    def client(self, settings: LLMSettings) -> Any:
        """Create one client for a single planning/supervision call."""
        return self.client_factory(settings)

    @staticmethod
    def complete_json(
        client: Any,
        messages: list[dict[str, str]],
        *,
        started: Optional[float] = None,
    ) -> tuple[str, float]:
        """Run one JSON-mode completion and return ``(raw_text, latency_ms)``.

        ``started`` lets callers include prompt construction in the latency,
        matching the timing of the pre-split planner.
        """
        if started is None:
            started = time.perf_counter()
        raw = client.complete(messages, json_mode=True)
        latency_ms = (time.perf_counter() - started) * 1000.0
        return raw, latency_ms
