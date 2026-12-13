"""Tests for core harness data contracts."""

import pytest
from pydantic import ValidationError

from mini_harness.models import AgentDecision, Message, ToolCall


def test_message_creation() -> None:
    msg = Message(role="user", content="Design a URL shortener")
    assert msg.role == "user"
    assert msg.content == "Design a URL shortener"
    assert msg.tool_name is None


def test_agent_decision_tool_call_valid() -> None:
    decision = AgentDecision(
        thought="Need to inspect the project structure first.",
        type="tool_call",
        tool_call=ToolCall(name="list_files", arguments={"path": "."}),
    )
    assert decision.type == "tool_call"
    assert decision.tool_call is not None
    assert decision.tool_call.name == "list_files"


def test_agent_decision_final_answer_valid() -> None:
    decision = AgentDecision(
        thought="I have enough context to answer.",
        type="final_answer",
        final_answer="Here is the architecture...",
    )
    assert decision.type == "final_answer"
    assert decision.final_answer == "Here is the architecture..."


def test_agent_decision_rejects_missing_tool_call() -> None:
    with pytest.raises(ValidationError, match="tool_call is required"):
        AgentDecision(thought="Oops", type="tool_call")


def test_agent_decision_rejects_missing_final_answer() -> None:
    with pytest.raises(ValidationError, match="final_answer is required"):
        AgentDecision(thought="Oops", type="final_answer")
