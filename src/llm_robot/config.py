"""Runtime configuration loaded from environment variables and optional .env files."""

from __future__ import annotations

import os
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Optional


def load_dotenv(path: Optional[str | Path] = None) -> dict[str, str]:
    """Load KEY=VALUE pairs into os.environ without overriding existing variables."""
    if path is None:
        path = Path(__file__).resolve().parents[2] / ".env"
    path = Path(path)
    if not path.exists():
        return {}
    loaded: dict[str, str] = {}
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip().strip('"').strip("'")
        if key and key not in os.environ:
            os.environ[key] = value
            loaded[key] = value
    return loaded


def _env_bool(name: str, default: bool = False) -> bool:
    raw = os.environ.get(name)
    if raw is None:
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


def _env_float(name: str, default: float) -> float:
    raw = os.environ.get(name)
    if raw is None or not raw.strip():
        return default
    try:
        return float(raw)
    except ValueError:
        return default


def _env_int(name: str, default: int) -> int:
    raw = os.environ.get(name)
    if raw is None or not raw.strip():
        return default
    try:
        return int(raw)
    except ValueError:
        return default


@dataclass
class LLMSettings:
    api_key: str = ""
    base_url: str = "https://api.deepseek.com"
    model: str = "deepseek-chat"
    # DeepSeek thinking mode is a request switch on the SAME model:
    #   {"thinking": {"type": "enabled" | "disabled"}} + optional reasoning_effort
    # Planning and the final goal verification run with thinking ENABLED, the
    # per-step supervision loop runs with thinking DISABLED (cheap and fast).
    thinking: bool = True
    reasoning_effort: str = "high"
    supervisor_thinking: bool = False
    # Optional: use a different model name for supervision (default: same model).
    supervisor_model: str = ""
    timeout_s: float = 30.0
    max_retries: int = 2
    retry_backoff_s: float = 0.5
    temperature: float = 0.0
    max_tokens: int = 2048
    offline: bool = False

    @property
    def configured(self) -> bool:
        return bool(self.api_key.strip()) and not self.offline

    @property
    def supervisor(self) -> "LLMSettings":
        """Settings for the per-step supervision loop (thinking off by default)."""
        name = self.supervisor_model.strip() or self.model
        if name == self.model and self.supervisor_thinking == self.thinking:
            return self
        return replace(
            self, model=name, thinking=self.supervisor_thinking, reasoning_effort=""
        )

    @property
    def tiered(self) -> bool:
        """True when supervision runs in a different thinking mode than planning."""
        name = self.supervisor_model.strip()
        return self.supervisor_thinking != self.thinking or (bool(name) and name != self.model)


    @property
    def chat_completions_url(self) -> str:
        base = self.base_url.rstrip("/")
        if base.endswith("/chat/completions"):
            return base
        return f"{base}/chat/completions"

    def masked_key(self) -> str:
        key = self.api_key.strip()
        if not key:
            return "<unset>"
        if len(key) <= 8:
            return "*" * len(key)
        return f"{key[:4]}...{key[-4:]}"

    @classmethod
    def from_env(cls) -> "LLMSettings":
        return cls(
            api_key=os.environ.get("DEEPSEEK_API_KEY", ""),
            base_url=os.environ.get("DEEPSEEK_BASE_URL", "https://api.deepseek.com"),
            model=os.environ.get("DEEPSEEK_MODEL", "deepseek-chat"),
            thinking=_env_bool("DEEPSEEK_THINKING", True),
            reasoning_effort=os.environ.get("DEEPSEEK_REASONING_EFFORT", "high"),
            supervisor_thinking=_env_bool("DEEPSEEK_SUPERVISOR_THINKING", False),
            supervisor_model=os.environ.get("DEEPSEEK_SUPERVISOR_MODEL")
            or os.environ.get("DEEPSEEK_FAST_MODEL", ""),
            timeout_s=_env_float("DEEPSEEK_TIMEOUT_S", 30.0),
            max_retries=_env_int("DEEPSEEK_MAX_RETRIES", 2),
            temperature=_env_float("DEEPSEEK_TEMPERATURE", 0.0),
            max_tokens=_env_int("DEEPSEEK_MAX_TOKENS", 2048),
            offline=_env_bool("LLM_ROBOT_OFFLINE", False),
        )


@dataclass
class RobotSettings:
    control_hz: int = 100
    chunk_hz: int = 20
    chunk_horizon: int = 10
    joint_dim: int = 3
    speed_multiplier: float = 8.0
    command_smoothing: float = 0.6
    reach_tolerance: float = 0.02
    home_tolerance_rad: float = 0.08
    max_skill_duration_s: float = 3.0
    max_command_rate_rad_s: float = 4.0
    flow_steps: int = 8

    @property
    def control_dt(self) -> float:
        return 1.0 / self.control_hz

    @property
    def chunk_dt(self) -> float:
        return 1.0 / self.chunk_hz

    @property
    def chunk_duration_s(self) -> float:
        return self.chunk_dt * self.chunk_horizon


@dataclass
class Settings:
    llm: LLMSettings = field(default_factory=LLMSettings.from_env)
    robot: RobotSettings = field(default_factory=RobotSettings)

    @classmethod
    def load(cls, dotenv: bool = True) -> "Settings":
        if dotenv:
            load_dotenv()
        return cls(llm=LLMSettings.from_env(), robot=RobotSettings())