"""Core agent loop with max_steps cap, tool dispatch, and step observability."""

import json
import time
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel

from mini_harness.context import compact_messages
from mini_harness.llm import LlmClient
from mini_harness.models import Message, TokenUsage
from mini_harness.rag import (
    Embedder,
    format_retrieved_chunks,
    index_workspace,
    retrieve_chunks,
)
from mini_harness.tools import (
    calculate_capacity,
    edit_file,
    list_files,
    read_file,
    run_safe_command,
    search_text,
    write_file,
)

GATED_TOOLS: frozenset[str] = frozenset(
    {"write_file", "edit_file", "run_safe_command"}
)
UNTRUSTED_CONTENT_TOOLS: frozenset[str] = frozenset(
    {"read_file", "search_text", "retrieve_docs", "run_safe_command"}
)

DEFAULT_SYSTEM_PROMPT = (
    "You are a System Design Agent. Inspect the workspace with read-only tools, "
    "use calculate_capacity for exact QPS/storage/bandwidth math, and return a "
    "clear final_answer when ready."
)


class StepLog(BaseModel):
    """Observability record for a single step in the agent loop."""

    step: int
    thought: str
    decision_type: Literal["tool_call", "final_answer"]
    tool_name: str | None = None
    tool_args: dict[str, Any] | None = None
    observation: str | None = None
    error: str | None = None
    latency_ms: float
    usage: TokenUsage | None = None


class RunResult(BaseModel):
    """Final outcome and full audit trail of an agent run."""

    final_answer: str | None = None
    stopped_reason: Literal["final_answer", "max_steps", "doom_loop"]
    steps: list[StepLog]
    messages: list[Message]
    total_tokens: int = 0


def _dispatch_tool(
    workspace_root: Path,
    name: str,
    arguments: dict[str, Any],
    confirm: Callable[[str, dict[str, Any]], bool] | None = None,
    on_tool_start: Callable[[str, dict[str, Any]], None] | None = None,
    embedder: Embedder | None = None,
) -> str:
    if name in GATED_TOOLS:
        if confirm is None or not confirm(name, arguments):
            raise PermissionError(f"User denied tool '{name}'")
    if on_tool_start is not None:
        on_tool_start(name, arguments)
    if name == "list_files":
        return list_files(workspace_root, **arguments)
    if name == "read_file":
        return read_file(workspace_root, **arguments)
    if name == "search_text":
        return search_text(workspace_root, **arguments)
    if name == "retrieve_docs":
        chunks = index_workspace(workspace_root, path=arguments.get("path", "."))
        results = retrieve_chunks(
            query=arguments["query"],
            chunks=chunks,
            top_k=arguments.get("top_k", 5),
            embedder=embedder,
        )
        return format_retrieved_chunks(results)
    if name == "calculate_capacity":
        return calculate_capacity(**arguments)
    if name == "write_file":
        return write_file(workspace_root, **arguments)
    if name == "edit_file":
        return edit_file(workspace_root, **arguments)
    if name == "run_safe_command":
        return run_safe_command(workspace_root, **arguments)
    raise ValueError(f"Unknown tool: {name}")


def _run_single_tool(
    workspace_root: Path,
    name: str,
    arguments: dict[str, Any],
    confirm: Callable[[str, dict[str, Any]], bool] | None = None,
    on_tool_start: Callable[[str, dict[str, Any]], None] | None = None,
    embedder: Embedder | None = None,
) -> tuple[str, str | None]:
    try:
        observation = _dispatch_tool(
            workspace_root,
            name,
            arguments,
            confirm=confirm,
            on_tool_start=on_tool_start,
            embedder=embedder,
        )
        if name in UNTRUSTED_CONTENT_TOOLS:
            observation = (
                f'<tool_output name="{name}" untrusted="true">\n'
                f"{observation}\n"
                "</tool_output>"
            )
        return observation, None
    except Exception as exc:
        return f"Error: {exc}", str(exc)


def run_agent(
    goal: str,
    llm: LlmClient,
    workspace_root: Path,
    max_steps: int = 8,
    system_prompt: str = DEFAULT_SYSTEM_PROMPT,
    on_step: Callable[[StepLog], None] | None = None,
    on_tool_start: Callable[[str, dict[str, Any]], None] | None = None,
    confirm: Callable[[str, dict[str, Any]], bool] | None = None,
    history: list[Message] | None = None,
    max_context_tokens: int | None = None,
    embedder: Embedder | None = None,
) -> RunResult:
    """Run the controlled think -> tool_call -> observation loop."""
    if max_steps <= 0:
        raise ValueError("max_steps must be positive")

    if history is None:
        messages: list[Message] = [
            Message(role="system", content=system_prompt),
            Message(role="user", content=goal),
        ]
    else:
        messages = [*history, Message(role="user", content=goal)]
    steps: list[StepLog] = []
    last_sig: tuple[tuple[str, str], ...] | None = None
    repeat_count = 0

    for step in range(1, max_steps + 1):
        if max_context_tokens is not None:
            messages = compact_messages(messages, max_tokens=max_context_tokens)
        start = time.perf_counter()
        decision = llm.decide(messages)
        latency_ms = round((time.perf_counter() - start) * 1000, 2)
        raw_usage = getattr(llm, "last_usage", None)
        usage = raw_usage.model_copy() if isinstance(raw_usage, TokenUsage) else None

        if decision.type == "final_answer":
            answer = decision.final_answer or ""
            messages.append(Message(role="assistant", content=decision.model_dump_json()))
            step_log = StepLog(
                step=step,
                thought=decision.thought,
                decision_type="final_answer",
                latency_ms=latency_ms,
                usage=usage,
            )
            steps.append(step_log)
            if on_step is not None:
                on_step(step_log)
            return RunResult(
                final_answer=answer,
                stopped_reason="final_answer",
                steps=steps,
                messages=messages,
                total_tokens=sum(s.usage.total_tokens for s in steps if s.usage),
            )

        calls = decision.tool_calls
        sig = tuple(
            (tc.name, json.dumps(tc.arguments, sort_keys=True)) for tc in calls
        )
        repeat_count = repeat_count + 1 if sig == last_sig else 1
        last_sig = sig

        messages.append(
            Message(
                role="assistant",
                content=decision.model_dump_json(),
                tool_calls=calls if any(tc.id for tc in calls) else None,
            )
        )

        if repeat_count > 3:
            error = "Doom loop detected: repeated identical tool call"
            step_log = StepLog(
                step=step,
                thought=decision.thought,
                decision_type="tool_call",
                tool_name=calls[0].name,
                tool_args=calls[0].arguments,
                observation=f"Error: {error}",
                error=error,
                latency_ms=latency_ms,
                usage=usage,
            )
            steps.append(step_log)
            if on_step is not None:
                on_step(step_log)
            return RunResult(
                final_answer=None,
                stopped_reason="doom_loop",
                steps=steps,
                messages=messages,
                total_tokens=sum(s.usage.total_tokens for s in steps if s.usage),
            )

        if repeat_count == 3:
            nudge = (
                "Error: You repeated the exact same tool call 3 times. "
                "Try a different tool/arguments or provide final_answer."
            )
            results = [(nudge, "Repeated identical tool call 3 times") for _ in calls]
        elif len(calls) > 1 and all(tc.name not in GATED_TOOLS for tc in calls):
            with ThreadPoolExecutor(max_workers=min(len(calls), 4)) as pool:
                futures = [
                    pool.submit(
                        _run_single_tool,
                        workspace_root,
                        tc.name,
                        tc.arguments,
                        confirm,
                        on_tool_start,
                        embedder,
                    )
                    for tc in calls
                ]
                results = [future.result() for future in futures]
        else:
            results = [
                _run_single_tool(
                    workspace_root,
                    tc.name,
                    tc.arguments,
                    confirm,
                    on_tool_start,
                    embedder,
                )
                for tc in calls
            ]

        for idx, (tc, (observation, error)) in enumerate(zip(calls, results)):
            messages.append(
                Message(
                    role="tool",
                    content=observation,
                    tool_name=tc.name,
                    tool_call_id=tc.id,
                )
            )
            step_log = StepLog(
                step=step,
                thought=decision.thought,
                decision_type="tool_call",
                tool_name=tc.name,
                tool_args=tc.arguments,
                observation=observation,
                error=error,
                latency_ms=latency_ms,
                usage=usage if idx == 0 else None,
            )
            steps.append(step_log)
            if on_step is not None:
                on_step(step_log)

    return RunResult(
        final_answer=None,
        stopped_reason="max_steps",
        steps=steps,
        messages=messages,
        total_tokens=sum(s.usage.total_tokens for s in steps if s.usage),
    )
