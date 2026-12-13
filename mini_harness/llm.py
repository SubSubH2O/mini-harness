"""LLM client interface, deterministic MockLLM, and OpenAI-compatible HttpLlmClient."""

import json
import re
import time
from collections.abc import Callable
from typing import Any, Protocol

import httpx
from openai import APITimeoutError, OpenAI
from pydantic import ValidationError

from mini_harness.models import AgentDecision, Message, TokenUsage, ToolCall
from mini_harness.prompts import tool_schemas


class LlmClient(Protocol):
    """Minimal interface any LLM backend (mock, HTTP, or SDK) must implement."""

    def decide(self, messages: list[Message]) -> AgentDecision:
        """Given conversation history, return the next structured decision."""
        ...


class MockLLM:
    """Deterministic LLM that replays a scripted list of AgentDecisions."""

    def __init__(self, decisions: list[AgentDecision]) -> None:
        self._decisions = list(decisions)
        self._index = 0
        self.calls: list[list[Message]] = []

    def decide(self, messages: list[Message]) -> AgentDecision:
        self.calls.append(list(messages))
        if self._index >= len(self._decisions):
            raise RuntimeError("MockLLM ran out of scripted decisions")
        decision = self._decisions[self._index]
        self._index += 1
        return decision


def _strip_code_fences(text: str) -> str:
    stripped = text.strip()
    match = re.match(r"^```(?:json)?\s*(.*?)\s*```$", stripped, flags=re.DOTALL)
    return match.group(1).strip() if match else stripped


def _to_api_messages(messages: list[Message]) -> list[dict[str, str]]:
    api_messages: list[dict[str, str]] = []
    for msg in messages:
        if msg.role == "tool":
            label = msg.tool_name or "unknown"
            api_messages.append(
                {
                    "role": "user",
                    "content": f"[Tool Result: {label}]\n{msg.content}",
                }
            )
        else:
            api_messages.append({"role": msg.role, "content": msg.content})
    return api_messages


def _decide_with_retries(
    call_fn: Callable[[list[dict[str, str]]], tuple[str, TokenUsage | None]],
    messages: list[Message],
    max_retries: int,
) -> tuple[AgentDecision, TokenUsage | None]:
    """Run an LLM call with Pydantic validation retries and token accumulation."""
    api_messages = _to_api_messages(messages)
    last_error: Exception | None = None
    accumulated: TokenUsage | None = None

    for _ in range(max_retries + 1):
        raw_content, usage = call_fn(api_messages)
        if usage is not None:
            if accumulated is None:
                accumulated = usage.model_copy()
            else:
                accumulated.prompt_tokens += usage.prompt_tokens
                accumulated.completion_tokens += usage.completion_tokens
                accumulated.total_tokens += usage.total_tokens

        cleaned = _strip_code_fences(raw_content)
        try:
            return AgentDecision.model_validate_json(cleaned), accumulated
        except (ValidationError, json.JSONDecodeError) as exc:
            last_error = exc
            api_messages.append({"role": "assistant", "content": raw_content})
            api_messages.append(
                {
                    "role": "user",
                    "content": (
                        f"Invalid JSON or schema: {exc}. "
                        "Respond ONLY with valid JSON matching AgentDecision."
                    ),
                }
            )

    raise ValueError(
        f"LLM failed to return valid AgentDecision after "
        f"{max_retries + 1} attempts: {last_error}"
    )


def _extract_sdk_usage(raw_usage: Any) -> TokenUsage | None:
    if raw_usage is None:
        return None
    return TokenUsage(
        prompt_tokens=getattr(raw_usage, "prompt_tokens", 0) or 0,
        completion_tokens=getattr(raw_usage, "completion_tokens", 0) or 0,
        total_tokens=getattr(raw_usage, "total_tokens", 0) or 0,
    )


class HttpLlmClient:
    """OpenAI-compatible HTTP client with Pydantic validation and retries."""

    def __init__(
        self,
        base_url: str,
        api_key: str,
        model: str,
        max_retries: int = 2,
        timeout: float = 30.0,
        stream: bool = False,
        on_token: Callable[[str], None] | None = None,
        transport: httpx.BaseTransport | None = None,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key
        self.model = model
        self.max_retries = max_retries
        self.stream = stream
        self.on_token = on_token
        self.last_usage: TokenUsage | None = None
        self._client = httpx.Client(timeout=timeout, transport=transport)

    def _read_sse(self, response: httpx.Response) -> tuple[str, TokenUsage | None]:
        chunks: list[str] = []
        usage: TokenUsage | None = None
        for line in response.iter_lines():
            if not line.startswith("data: "):
                continue
            data_str = line[6:].strip()
            if data_str == "[DONE]":
                break
            chunk = json.loads(data_str)
            raw_usage = chunk.get("usage")
            if isinstance(raw_usage, dict):
                usage = TokenUsage.model_validate(raw_usage)
            choices = chunk.get("choices") or []
            if choices:
                delta = choices[0].get("delta", {}).get("content")
                if isinstance(delta, str) and delta:
                    chunks.append(delta)
                    if self.on_token is not None:
                        self.on_token(delta)
        return "".join(chunks), usage

    def _post_chat(
        self, api_messages: list[dict[str, str]]
    ) -> tuple[str, TokenUsage | None]:
        payload: dict[str, Any] = {
            "model": self.model,
            "messages": api_messages,
            "temperature": 0.2,
            "response_format": {"type": "json_object"},
        }
        if self.stream:
            payload["stream"] = True
            payload["stream_options"] = {"include_usage": True}

        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }
        last_exc: Exception | None = None
        for attempt in range(3):
            try:
                if self.stream:
                    with self._client.stream(
                        "POST",
                        f"{self.base_url}/chat/completions",
                        headers=headers,
                        json=payload,
                    ) as response:
                        if response.status_code in {429, 500, 502, 503, 504} and attempt < 2:
                            time.sleep(1.5 * (attempt + 1))
                            continue
                        response.raise_for_status()
                        return self._read_sse(response)

                response = self._client.post(
                    f"{self.base_url}/chat/completions",
                    headers=headers,
                    json=payload,
                )
                if response.status_code in {429, 500, 502, 503, 504} and attempt < 2:
                    time.sleep(1.5 * (attempt + 1))
                    continue
                response.raise_for_status()
                data = response.json()
                raw_usage = data.get("usage")
                usage = (
                    TokenUsage.model_validate(raw_usage)
                    if isinstance(raw_usage, dict)
                    else None
                )
                return data["choices"][0]["message"]["content"], usage
            except httpx.TimeoutException as exc:
                raise TimeoutError(
                    f"LLM request timed out after {self._client.timeout.read}s"
                ) from exc
        raise RuntimeError(f"LLM HTTP request failed: {last_exc}")

    def decide(self, messages: list[Message]) -> AgentDecision:
        try:
            decision, accumulated = _decide_with_retries(
                self._post_chat, messages, self.max_retries
            )
            self.last_usage = accumulated
            return decision
        except ValueError:
            raise


def _unwrap_assistant_text(content: str) -> str:
    """Extract final_answer if an assistant turn was stored as AgentDecision JSON."""
    text = content.strip()
    if text.startswith("{"):
        try:
            parsed = json.loads(text)
            if isinstance(parsed, dict) and parsed.get("type") == "final_answer":
                return str(parsed.get("final_answer") or "")
        except json.JSONDecodeError:
            pass
    return content


def _to_native_api_messages(messages: list[Message]) -> list[dict[str, Any]]:
    api_messages: list[dict[str, Any]] = []
    for msg in messages:
        if msg.role == "tool" and msg.tool_call_id:
            api_messages.append(
                {
                    "role": "tool",
                    "tool_call_id": msg.tool_call_id,
                    "content": msg.content,
                }
            )
        elif msg.role == "tool":
            label = msg.tool_name or "unknown"
            api_messages.append(
                {
                    "role": "user",
                    "content": f"[Tool Result: {label}]\n{msg.content}",
                }
            )
        elif msg.role == "assistant" and msg.tool_calls:
            api_messages.append(
                {
                    "role": "assistant",
                    "content": msg.content or None,
                    "tool_calls": [
                        {
                            "id": tc.id or f"call_{idx}",
                            "type": "function",
                            "function": {
                                "name": tc.name,
                                "arguments": json.dumps(tc.arguments),
                            },
                        }
                        for idx, tc in enumerate(msg.tool_calls)
                    ],
                }
            )
        elif msg.role == "assistant":
            api_messages.append(
                {"role": "assistant", "content": _unwrap_assistant_text(msg.content)}
            )
        else:
            api_messages.append({"role": msg.role, "content": msg.content})
    return api_messages


def _parse_native_tool_calls(raw_calls: list[Any]) -> list[ToolCall]:
    parsed: list[ToolCall] = []
    for idx, tc in enumerate(raw_calls):
        fn = getattr(tc, "function", None)
        name = getattr(fn, "name", "") if fn is not None else ""
        raw_args = getattr(fn, "arguments", "{}") if fn is not None else "{}"
        args = json.loads(raw_args) if isinstance(raw_args, str) and raw_args.strip() else {}
        parsed.append(
            ToolCall(
                id=getattr(tc, "id", None) or f"call_{idx}",
                name=name,
                arguments=args,
            )
        )
    return parsed


class OpenAILlmClient:
    """Official OpenAI SDK adapter behind the LlmClient interface."""

    def __init__(
        self,
        base_url: str,
        api_key: str,
        model: str,
        max_retries: int = 2,
        timeout: float = 30.0,
        stream: bool = False,
        on_token: Callable[[str], None] | None = None,
        client: Any | None = None,
        native_tools: bool = False,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key
        self.model = model
        self.max_retries = max_retries
        self.timeout = timeout
        self.stream = stream
        self.on_token = on_token
        self.native_tools = native_tools
        self.last_usage: TokenUsage | None = None
        self._client = (
            client
            if client is not None
            else OpenAI(base_url=self.base_url, api_key=self.api_key, timeout=timeout)
        )

    def _call_sdk(
        self, api_messages: list[dict[str, str]]
    ) -> tuple[str, TokenUsage | None]:
        kwargs: dict[str, Any] = {
            "model": self.model,
            "messages": api_messages,
            "temperature": 0.2,
            "response_format": {"type": "json_object"},
        }
        try:
            if self.stream:
                kwargs["stream"] = True
                kwargs["stream_options"] = {"include_usage": True}
                chunks: list[str] = []
                usage: TokenUsage | None = None
                for chunk in self._client.chat.completions.create(**kwargs):
                    raw_usage = getattr(chunk, "usage", None)
                    if raw_usage is not None:
                        usage = _extract_sdk_usage(raw_usage)
                    choices = getattr(chunk, "choices", None) or []
                    if choices:
                        delta = getattr(choices[0].delta, "content", None)
                        if isinstance(delta, str) and delta:
                            chunks.append(delta)
                            if self.on_token is not None:
                                self.on_token(delta)
                return "".join(chunks), usage

            response = self._client.chat.completions.create(**kwargs)
            content = response.choices[0].message.content or ""
            usage = _extract_sdk_usage(getattr(response, "usage", None))
            return content, usage
        except APITimeoutError as exc:
            raise TimeoutError(
                f"LLM request timed out after {self.timeout}s"
            ) from exc

    def _decide_native(self, messages: list[Message]) -> AgentDecision:
        api_messages = _to_native_api_messages(messages)
        kwargs: dict[str, Any] = {
            "model": self.model,
            "messages": api_messages,
            "temperature": 0.2,
            "tools": tool_schemas(),
        }
        try:
            if self.stream:
                kwargs["stream"] = True
                kwargs["stream_options"] = {"include_usage": True}
                content_parts: list[str] = []
                tc_buffers: dict[int, dict[str, str]] = {}
                usage: TokenUsage | None = None
                for chunk in self._client.chat.completions.create(**kwargs):
                    raw_usage = getattr(chunk, "usage", None)
                    if raw_usage is not None:
                        usage = _extract_sdk_usage(raw_usage)
                    choices = getattr(chunk, "choices", None) or []
                    if not choices:
                        continue
                    delta = choices[0].delta
                    text = getattr(delta, "content", None)
                    if isinstance(text, str) and text:
                        content_parts.append(text)
                        if self.on_token is not None:
                            self.on_token(text)
                    for tc_delta in getattr(delta, "tool_calls", None) or []:
                        idx = getattr(tc_delta, "index", 0)
                        buf = tc_buffers.setdefault(idx, {"id": "", "name": "", "arguments": ""})
                        if getattr(tc_delta, "id", None):
                            buf["id"] = tc_delta.id
                        fn = getattr(tc_delta, "function", None)
                        if fn is not None:
                            if getattr(fn, "name", None):
                                buf["name"] += fn.name
                            if getattr(fn, "arguments", None):
                                buf["arguments"] += fn.arguments

                content = "".join(content_parts)
                tool_calls = [
                    ToolCall(
                        id=buf["id"] or f"call_{idx}",
                        name=buf["name"],
                        arguments=json.loads(buf["arguments"]) if buf["arguments"].strip() else {},
                    )
                    for idx, buf in sorted(tc_buffers.items())
                ]
            else:
                response = self._client.chat.completions.create(**kwargs)
                msg = response.choices[0].message
                content = getattr(msg, "content", None) or ""
                usage = _extract_sdk_usage(getattr(response, "usage", None))
                tool_calls = _parse_native_tool_calls(getattr(msg, "tool_calls", None) or [])
        except APITimeoutError as exc:
            raise TimeoutError(
                f"LLM request timed out after {self.timeout}s"
            ) from exc

        self.last_usage = usage
        if tool_calls:
            return AgentDecision(
                thought=content or f"Calling {len(tool_calls)} tool(s)",
                type="tool_call",
                tool_calls=tool_calls,
            )
        return AgentDecision(
            thought="Final answer",
            type="final_answer",
            final_answer=content,
        )

    def decide(self, messages: list[Message]) -> AgentDecision:
        if self.native_tools:
            return self._decide_native(messages)
        decision, accumulated = _decide_with_retries(
            self._call_sdk, messages, self.max_retries
        )
        self.last_usage = accumulated
        return decision
