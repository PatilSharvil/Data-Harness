"""Typed harness settings and OpenRouter configuration from the environment."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

from dotenv import load_dotenv

from dataharness.errors import ConfigError

DEFAULT_BASE_URL = "https://openrouter.ai/api/v1"


@dataclass(frozen=True)
class HarnessConfig:
    """Limits for one agent run. All limits are enforced by the harness."""

    max_steps: int = 8
    python_timeout_s: float = 20.0
    sql_timeout_s: float = 10.0
    max_sql_rows: int = 200
    max_tool_output_chars: int = 20_000
    max_python_code_chars: int = 50_000
    max_python_output_chars: int = 8_000
    max_python_result_chars: int = 12_000
    max_repair_attempts: int = 2
    runs_dir: Path = Path("runs")
    enable_checks: bool = True
    enable_repair: bool = True
    enable_clarification: bool = True

    def __post_init__(self) -> None:
        if self.max_steps < 1:
            raise ConfigError("max_steps must be at least 1")
        if not isinstance(self.enable_checks, bool):
            raise ConfigError("enable_checks must be true or false")
        if not isinstance(self.enable_repair, bool):
            raise ConfigError("enable_repair must be true or false")
        if not isinstance(self.enable_clarification, bool):
            raise ConfigError("enable_clarification must be true or false")
        if self.enable_repair and not self.enable_checks:
            raise ConfigError("enable_repair requires enable_checks")
        for name in (
            "python_timeout_s",
            "sql_timeout_s",
            "max_sql_rows",
            "max_tool_output_chars",
            "max_python_code_chars",
            "max_python_output_chars",
            "max_python_result_chars",
        ):
            if getattr(self, name) <= 0:
                raise ConfigError(f"{name} must be greater than zero")
        if self.max_repair_attempts < 0:
            raise ConfigError("max_repair_attempts cannot be negative")


@dataclass(frozen=True)
class LlmConfig:
    """OpenRouter credentials and model choice."""

    api_key: str = field(repr=False)
    model: str
    base_url: str = DEFAULT_BASE_URL
    temperature: float = 0.0
    request_timeout_s: float = 60.0

    @classmethod
    def from_env(cls, env_file: str | os.PathLike[str] | None = ".env") -> "LlmConfig":
        """Read a .env file into the environment, then read the settings.

        Values in the .env file take precedence over variables already set in
        the shell, so editing .env always changes the settings used for a run.
        Variables not present in the file still fall back to the environment.
        """

        if env_file is not None:
            load_dotenv(dotenv_path=env_file, override=True)

        api_key = (os.getenv("OPENROUTER_API_KEY") or "").strip()
        model = (os.getenv("OPENROUTER_MODEL") or "").strip()
        missing = [
            name
            for name, value in (
                ("OPENROUTER_API_KEY", api_key),
                ("OPENROUTER_MODEL", model),
            )
            if not value
        ]
        if missing:
            raise ConfigError(
                "Missing required setting(s): "
                + ", ".join(missing)
                + ". Add them to .env (see .env.example)."
            )

        base_url = (
            os.getenv("OPENROUTER_BASE_URL") or DEFAULT_BASE_URL
        ).strip().rstrip("/")
        return cls(api_key=api_key, model=model, base_url=base_url)
