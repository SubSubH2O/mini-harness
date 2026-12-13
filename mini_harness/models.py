"""Core data contracts between the agent harness, the LLM, and tools."""

from typing import Any, Literal

from pydantic import BaseModel, Field, model_validator

Role = Literal["system", "user", "assistant", "tool"]


class ToolCall(BaseModel):
    """A request from the LLM to invoke a named tool with JSON arguments."""

    id: str | None = None
    name: str = Field(min_length=1)
    arguments: dict[str, Any] = Field(default_factory=dict)


class Message(BaseModel):
    """A single turn in the conversation history sent to the LLM."""

    role: Role
    content: str
    tool_name: str | None = None
    tool_call_id: str | None = None
    tool_calls: list[ToolCall] | None = None


class AgentDecision(BaseModel):
    """Structured output returned by the LLM on each step of the agent loop."""

    thought: str
    type: Literal["tool_call", "final_answer"]
    tool_call: ToolCall | None = None
    tool_calls: list[ToolCall] = Field(default_factory=list)
    final_answer: str | None = None

    @model_validator(mode="after")
    def _validate_payload_matches_type(self) -> "AgentDecision":
        if self.type == "tool_call":
            if self.tool_call is not None and not self.tool_calls:
                self.tool_calls = [self.tool_call]
            elif self.tool_calls and self.tool_call is None:
                self.tool_call = self.tool_calls[0]
            elif self.tool_call is None and not self.tool_calls:
                raise ValueError("tool_call is required when type is 'tool_call'")
        if self.type == "final_answer" and self.final_answer is None:
            raise ValueError("final_answer is required when type is 'final_answer'")
        return self


class TokenUsage(BaseModel):
    """Token counts reported by an LLM provider for a single step."""

    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0
