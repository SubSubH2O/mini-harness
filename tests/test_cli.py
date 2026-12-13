"""Tests for CLI confirmation formatting."""

from mini_harness.cli import _build_live_client, _format_confirm_prompt
from mini_harness.config import LlmConfig
from mini_harness.llm import HttpLlmClient, OpenAILlmClient


def test_format_confirm_prompt_omits_large_file_content() -> None:
    prompt = _format_confirm_prompt(
        "write_file",
        {"path": "docs/spec.md", "content": "SECRET_LONG_BODY"},
    )
    assert "write_file" in prompt
    assert "docs/spec.md" in prompt
    assert "16 chars" in prompt
    assert "SECRET_LONG_BODY" not in prompt


def test_format_confirm_prompt_for_edit_and_command() -> None:
    edit_prompt = _format_confirm_prompt(
        "edit_file",
        {"path": "app.py", "target": "old", "replacement": "new"},
    )
    assert "edit_file" in edit_prompt
    assert "app.py" in edit_prompt
    assert "old" not in edit_prompt

    cmd_prompt = _format_confirm_prompt("run_safe_command", {"command": "pytest"})
    assert "run_safe_command" in cmd_prompt
    assert "pytest" in cmd_prompt


def test_build_live_client_selects_http_or_sdk() -> None:
    cfg = LlmConfig(
        base_url="https://example.com/v1",
        api_key="test-key",
        model="openrouter/free",
    )
    assert isinstance(_build_live_client(cfg, "http"), HttpLlmClient)
    assert isinstance(_build_live_client(cfg, "sdk"), OpenAILlmClient)
