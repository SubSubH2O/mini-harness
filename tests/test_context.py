"""Tests for context token estimation and two-tier compaction."""

import pytest

from mini_harness.context import compact_messages, estimate_tokens
from mini_harness.models import Message


def test_compact_messages_noop_below_threshold() -> None:
    msgs = [
        Message(role="system", content="You are a system design agent."),
        Message(role="user", content="Design a cache."),
        Message(role="assistant", content="Sure, let's check the repo."),
    ]
    result = compact_messages(msgs, max_tokens=1000, trigger_ratio=0.8)
    assert result == msgs


def test_compact_messages_tier1_prunes_old_tool_outputs_only() -> None:
    big_output = "line\n" * 400  # ~2000 chars (~500 tokens)
    msgs = [
        Message(role="system", content="System prompt"),
        Message(role="user", content="Turn 1"),
        Message(role="tool", tool_name="read_file", content=big_output),
        Message(role="assistant", content="Read file summary."),
        Message(role="user", content="Turn 2"),
        Message(role="tool", tool_name="list_files", content="recent_file.py\n" * 20),
        Message(role="assistant", content="Recent answer."),
    ]

    budget = estimate_tokens(msgs) - 100
    result = compact_messages(msgs, max_tokens=budget, trigger_ratio=0.5, keep_recent=3)

    assert result[0] == msgs[0]  # system preserved
    assert result[-3:] == msgs[-3:]  # recent window preserved
    assert result[2].role == "tool"
    assert result[2].tool_name == "read_file"
    assert result[2].content.startswith("[Compacted: read_file output")
    assert estimate_tokens(result) <= budget


def test_compact_messages_tier2_uses_summarizer_when_pruning_not_enough() -> None:
    msgs = [
        Message(role="system", content="System prompt"),
        Message(role="user", content="A" * 400),
        Message(role="assistant", content="B" * 400),
        Message(role="user", content="C" * 400),
        Message(role="assistant", content="D" * 400),
        Message(role="user", content="Latest question"),
        Message(role="assistant", content="Latest reply"),
    ]
    summarized_inputs: list[list[Message]] = []

    def fake_summarizer(old_msgs: list[Message]) -> str:
        summarized_inputs.append(old_msgs)
        return "User and assistant discussed A, B, C, D."

    result = compact_messages(
        msgs,
        max_tokens=120,
        trigger_ratio=0.8,
        keep_recent=2,
        summarizer=fake_summarizer,
    )

    assert len(summarized_inputs) == 1
    assert len(summarized_inputs[0]) == 4
    assert result[0] == msgs[0]
    assert result[1].role == "user"
    assert "[Conversation Summary]" in result[1].content
    assert result[-2:] == msgs[-2:]


def test_compact_messages_fallback_drops_oldest_without_summarizer() -> None:
    msgs = [
        Message(role="system", content="Sys"),
        Message(role="user", content="Old " * 80),
        Message(role="assistant", content="Old reply " * 80),
        Message(role="user", content="Recent"),
        Message(role="assistant", content="Recent reply"),
    ]
    result = compact_messages(msgs, max_tokens=60, trigger_ratio=0.8, keep_recent=2)
    assert result[0] == msgs[0]
    assert result[-2:] == msgs[-2:]
    assert len(result) < len(msgs)


def test_compact_messages_validates_bounds() -> None:
    with pytest.raises(ValueError, match="max_tokens"):
        compact_messages([], max_tokens=0)
    with pytest.raises(ValueError, match="trigger_ratio"):
        compact_messages([], max_tokens=100, trigger_ratio=1.5)
