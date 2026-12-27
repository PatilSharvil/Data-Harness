from __future__ import annotations

from pathlib import Path

import pytest

from dataharness.config import HarnessConfig, LlmConfig
from dataharness.errors import ConfigError


def _clear_openrouter_env(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in ("OPENROUTER_API_KEY", "OPENROUTER_MODEL", "OPENROUTER_BASE_URL"):
        monkeypatch.delenv(name, raising=False)


def test_llm_config_names_missing_variables(monkeypatch):
    _clear_openrouter_env(monkeypatch)

    with pytest.raises(ConfigError) as excinfo:
        LlmConfig.from_env(env_file=None)

    message = str(excinfo.value)
    assert "OPENROUTER_API_KEY" in message
    assert "OPENROUTER_MODEL" in message
    assert "Traceback" not in message


def test_llm_config_reads_dotenv_and_hides_key_in_repr(monkeypatch, tmp_path):
    _clear_openrouter_env(monkeypatch)
    env_file = tmp_path / ".env"
    env_file.write_text(
        "OPENROUTER_API_KEY=sk-or-secret-value\nOPENROUTER_MODEL=example/model\n",
        encoding="utf-8",
    )

    config = LlmConfig.from_env(env_file)

    assert config.api_key == "sk-or-secret-value"
    assert config.model == "example/model"
    assert config.base_url == "https://openrouter.ai/api/v1"
    assert config.temperature == 0.0
    assert "sk-or-secret-value" not in repr(config)


def test_dotenv_overrides_shell_environment(monkeypatch, tmp_path):
    _clear_openrouter_env(monkeypatch)
    env_file = tmp_path / ".env"
    env_file.write_text(
        "OPENROUTER_API_KEY=file-key\nOPENROUTER_MODEL=file/model\n"
        "OPENROUTER_BASE_URL=https://file.example/v1/\n",
        encoding="utf-8",
    )
    monkeypatch.setenv("OPENROUTER_API_KEY", "env-key")
    monkeypatch.setenv("OPENROUTER_MODEL", "env/model")
    monkeypatch.setenv("OPENROUTER_BASE_URL", "https://env.example/v1")

    config = LlmConfig.from_env(env_file)

    assert config.api_key == "file-key"
    assert config.model == "file/model"
    assert config.base_url == "https://file.example/v1"


def test_shell_environment_is_used_when_env_file_is_missing(monkeypatch, tmp_path):
    _clear_openrouter_env(monkeypatch)
    monkeypatch.setenv("OPENROUTER_API_KEY", "env-key")
    monkeypatch.setenv("OPENROUTER_MODEL", "env/model")

    config = LlmConfig.from_env(tmp_path / "does-not-exist.env")

    assert config.api_key == "env-key"
    assert config.model == "env/model"
    assert config.base_url == "https://openrouter.ai/api/v1"


@pytest.mark.parametrize(
    "overrides",
    [
        {"max_steps": 0},
        {"python_timeout_s": 0},
        {"sql_timeout_s": -1},
        {"max_sql_rows": 0},
        {"max_repair_attempts": -1},
    ],
)
def test_invalid_harness_limits_are_rejected(overrides):
    with pytest.raises(ConfigError):
        HarnessConfig(**overrides)


def test_repair_requires_checks_enabled():
    with pytest.raises(ConfigError) as excinfo:
        HarnessConfig(enable_checks=False, enable_repair=True)
    assert "enable_repair requires enable_checks" in str(excinfo.value)


def test_feature_switches_are_recorded_on_config():
    config = HarnessConfig(
        enable_checks=False,
        enable_repair=False,
        enable_clarification=False,
    )
    assert config.enable_checks is False
    assert config.enable_repair is False
    assert config.enable_clarification is False


def test_harness_config_accepts_paths_and_limits(tmp_path):
    config = HarnessConfig(
        max_steps=5,
        python_timeout_s=1.5,
        sql_timeout_s=0.5,
        runs_dir=tmp_path / "runs",
    )

    assert config.max_steps == 5
    assert isinstance(config.runs_dir, Path)
    assert config.runs_dir == tmp_path / "runs"
