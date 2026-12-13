"""Tests for .env loading and LlmConfig."""

from pathlib import Path

import pytest

from mini_harness.config import LlmConfig, load_dotenv


def test_load_dotenv_reads_values_without_overriding(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    env_file = tmp_path / ".env"
    env_file.write_text(
        '# comment\nLLM_API_KEY="from-file"\nLLM_MODEL=openrouter/free\n',
        encoding="utf-8",
    )
    monkeypatch.delenv("LLM_API_KEY", raising=False)
    monkeypatch.setenv("LLM_MODEL", "already-set")

    load_dotenv(env_file)
    assert LlmConfig.from_env(env_file).api_key == "from-file"
    assert LlmConfig.from_env(env_file).model == "already-set"


def test_llm_config_rejects_placeholder_key(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    env_file = tmp_path / ".env"
    env_file.write_text("LLM_API_KEY=your-openrouter-api-key-here\n", encoding="utf-8")
    monkeypatch.delenv("LLM_API_KEY", raising=False)

    with pytest.raises(ValueError, match="LLM_API_KEY is not set"):
        LlmConfig.from_env(env_file)
