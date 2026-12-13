"""Tests for system prompt and JSON schema generation."""

from mini_harness.prompts import (
    TOOL_SPECS,
    agent_decision_json_schema,
    build_system_prompt,
    tool_schemas,
)


def test_build_system_prompt_includes_all_tools_and_schema() -> None:
    prompt = build_system_prompt()
    for spec in TOOL_SPECS:
        assert spec["name"] in prompt
    assert '"tool_call"' in prompt
    assert '"final_answer"' in prompt
    assert "ONE clarifying question" in prompt


def test_agent_decision_json_schema_has_required_fields() -> None:
    schema = agent_decision_json_schema()
    props = schema["properties"]
    assert "thought" in props
    assert "type" in props
    assert "tool_call" in props
    assert "final_answer" in props


def test_tool_schemas_and_native_prompt() -> None:
    schemas = tool_schemas()
    assert len(schemas) == len(TOOL_SPECS)
    names = {item["function"]["name"] for item in schemas}
    assert names == {spec["name"] for spec in TOOL_SPECS}
    for item in schemas:
        assert item["type"] == "function"
        assert item["function"]["parameters"]["type"] == "object"

    native_prompt = build_system_prompt(native_tools=True)
    assert "Staff System Design Agent" in native_prompt
    assert "AgentDecision" not in native_prompt
    assert 'untrusted="true"' in native_prompt
