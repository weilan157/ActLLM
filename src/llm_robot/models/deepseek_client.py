"""Minimal DeepSeek chat-completions client built on httpx."""

from __future__ import annotations

import json
import time
from typing import Any, Optional

import httpx

from ..config import LLMSettings

RETRYABLE_STATUS = {408, 409, 429, 500, 502, 503, 504}


def _extract_content(payload: dict[str, Any]) -> tuple[str, Optional[str]]:
    """Return (message content, finish_reason) from a chat-completions payload."""
    try:
        choice = payload["choices"][0]
    except (KeyError, IndexError, TypeError) as exc:
        raise DeepSeekAPIError(f"Unexpected DeepSeek response shape: {exc}") from exc
    message = choice.get("message") or {}
    content = message.get("content") or ""
    return str(content), choice.get("finish_reason")


class DeepSeekAPIError(RuntimeError):
    """Raised for HTTP, network or response-shape failures from the DeepSeek API."""

    def __init__(self, message: str, status_code: Optional[int] = None, body: Optional[str] = None) -> None:
        super().__init__(message)
        self.status_code = status_code
        self.body = body


class DeepSeekClient:
    """OpenAI-compatible chat completions client for DeepSeek models."""

    def __init__(self, settings: LLMSettings, http_client: Optional[httpx.Client] = None) -> None:
        self.settings = settings
        self._http = http_client or httpx.Client(timeout=settings.timeout_s)
        self.last_usage: dict[str, Any] = {}

    def close(self) -> None:
        self._http.close()

    def _headers(self) -> dict[str, str]:
        if not self.settings.api_key.strip():
            raise DeepSeekAPIError("DEEPSEEK_API_KEY is not set")
        return {
            "Authorization": f"Bearer {self.settings.api_key.strip()}",
            "Content-Type": "application/json",
        }

    def _body(
        self,
        messages: list[dict[str, str]],
        json_mode: bool,
        max_tokens: Optional[int],
        model: Optional[str] = None,
        thinking: Optional[bool] = None,
        reasoning_effort: Optional[str] = None,
    ) -> dict[str, Any]:
        use_thinking = self.settings.thinking if thinking is None else bool(thinking)
        body: dict[str, Any] = {
            "model": model or self.settings.model,
            "messages": messages,
            "max_tokens": self.settings.max_tokens if max_tokens is None else max_tokens,
            "stream": False,
            # Thinking mode is a request switch on the same model (DeepSeek
            # API: {"thinking": {"type": "enabled" | "disabled"}}).
            "thinking": {"type": "enabled" if use_thinking else "disabled"},
        }
        if use_thinking:
            effort = (
                self.settings.reasoning_effort if reasoning_effort is None else reasoning_effort
            )
            if effort:
                body["reasoning_effort"] = str(effort)
            # In thinking mode temperature is ignored by the API; keep the body
            # clean by not sending the non-thinking-only knobs.
        else:
            body["temperature"] = self.settings.temperature
        if json_mode:
            body["response_format"] = {"type": "json_object"}
        return body

    def chat(
        self,
        messages: list[dict[str, str]],
        json_mode: bool = False,
        max_tokens: Optional[int] = None,
        model: Optional[str] = None,
        thinking: Optional[bool] = None,
        reasoning_effort: Optional[str] = None,
    ) -> dict[str, Any]:
        """Send a chat completion request with retries and return the parsed JSON body."""
        url = self.settings.chat_completions_url
        body = self._body(
            messages,
            json_mode,
            max_tokens,
            model=model,
            thinking=thinking,
            reasoning_effort=reasoning_effort,
        )
        last_error: Optional[Exception] = None
        for attempt in range(self.settings.max_retries + 1):
            try:
                response = self._http.post(url, headers=self._headers(), json=body)
            except httpx.HTTPError as exc:
                last_error = DeepSeekAPIError(f"DeepSeek transport error: {exc}")
            else:
                if response.status_code < 400:
                    try:
                        payload = response.json()
                    except json.JSONDecodeError as exc:
                        raise DeepSeekAPIError(f"DeepSeek returned non-JSON body: {exc}", response.status_code, response.text[:500])
                    if isinstance(payload, dict):
                        usage = payload.get("usage")
                        self.last_usage = dict(usage) if isinstance(usage, dict) else {}
                    return payload
                last_error = DeepSeekAPIError(
                    f"DeepSeek HTTP {response.status_code}: {response.text[:300]}",
                    status_code=response.status_code,
                    body=response.text[:500],
                )
                if response.status_code not in RETRYABLE_STATUS:
                    raise last_error
            if attempt < self.settings.max_retries:
                time.sleep(self.settings.retry_backoff_s * (2**attempt))
        raise last_error if last_error is not None else DeepSeekAPIError("DeepSeek request failed")

    def complete(
        self,
        messages: list[dict[str, str]],
        json_mode: bool = False,
        model: Optional[str] = None,
        thinking: Optional[bool] = None,
        reasoning_effort: Optional[str] = None,
    ) -> str:
        """Return the assistant content, retrying once with a bigger budget for thinking mode.

        In thinking mode the model spends most of the token budget on
        `reasoning_content`. With a small `max_tokens` the response ends with
        `finish_reason="length"` and an empty `content`, which used to fail JSON
        parsing with "response contains no JSON object".
        """
        payload = self.chat(
            messages,
            json_mode=json_mode,
            model=model,
            thinking=thinking,
            reasoning_effort=reasoning_effort,
        )
        content, finish_reason = _extract_content(payload)
        if not content and finish_reason == "length":
            retry_budget = max(int(self.settings.max_tokens) * 2, 2048)
            payload = self.chat(
                messages,
                json_mode=json_mode,
                max_tokens=retry_budget,
                model=model,
                thinking=thinking,
                reasoning_effort=reasoning_effort,
            )
            content, finish_reason = _extract_content(payload)
        if not content:
            raise DeepSeekAPIError(
                f"DeepSeek returned empty content (model={model or self.settings.model}, "
                f"thinking={self.settings.thinking if thinking is None else thinking}, "
                f"finish_reason={finish_reason!r}); raise DEEPSEEK_MAX_TOKENS to give "
                "thinking mode enough budget"
            )
        return content

    def connectivity_check(self) -> dict[str, Any]:
        """Cheap round-trip used to validate key, base URL and model name."""
        started = time.perf_counter()
        reply = self.complete(
            [
                {"role": "system", "content": "Reply with the single word: pong"},
                {"role": "user", "content": "ping"},
            ]
        )
        return {
            "ok": True,
            "reply": reply.strip()[:60],
            "latency_ms": (time.perf_counter() - started) * 1000.0,
            "model": self.settings.model,
            "url": self.settings.chat_completions_url,
        }
