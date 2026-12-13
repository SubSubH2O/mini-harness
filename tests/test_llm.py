"""Tests for LlmClient, MockLLM, and HttpLlmClient."""

import json
from types import SimpleNamespace

import httpx
import pytest
from openai import APITimeoutError

from mini_harness.llm import HttpLlmClient, LlmClient, MockLLM, OpenAILlmClient
from mini_harness.models import AgentDecision, Message, ToolCall


def test_mock_llm_replays_decisions_in_order() -> None:
    d1 = AgentDecision(
        thought="List files first",
        type="tool_call",
        tool_call=ToolCall(name="list_files", arguments={"path": "."}),
    )
    d2 = AgentDecision(
        thought="Done",
        type="final_answer",
        final_answer="All set.",
    )
    llm: LlmClient = MockLLM([d1, d2])

    msg1 = [Message(role="user", content="Inspect repo")]
    assert llm.decide(msg1) == d1

    msg2 = [*msg1, Message(role="tool", content="README.md", tool_name="list_files")]
    assert llm.decide(msg2) == d2
    assert len(llm.calls) == 2
    assert len(llm.calls[1]) == 2


def test_mock_llm_raises_when_exhausted() -> None:
    llm = MockLLM([])
    with pytest.raises(RuntimeError, match="ran out of scripted decisions"):
        llm.decide([Message(role="user", content="Hi")])


def _chat_response(content: str, usage: dict | None = None) -> httpx.Response:
    body: dict = {"choices": [{"message": {"content": content}}]}
    if usage is not None:
        body["usage"] = usage
    return httpx.Response(200, json=body)


def test_http_llm_parses_fenced_json_and_maps_tool_messages() -> None:
    seen_payloads: list[dict] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen_payloads.append(json.loads(request.content.decode("utf-8")))
        return _chat_response(
            '```json\n{"thought": "Done", "type": "final_answer", "final_answer": "OK"}\n```'
        )

    llm: LlmClient = HttpLlmClient(
        base_url="https://example.com/v1",
        api_key="test-key",
        model="openrouter/free",
        transport=httpx.MockTransport(handler),
    )
    decision = llm.decide(
        [
            Message(role="system", content="sys"),
            Message(role="user", content="hi"),
            Message(role="tool", content="README.md", tool_name="list_files"),
        ]
    )

    assert decision.type == "final_answer"
    assert decision.final_answer == "OK"
    assert seen_payloads[0]["messages"][2]["role"] == "user"
    assert "[Tool Result: list_files]" in seen_payloads[0]["messages"][2]["content"]


def test_http_llm_retries_on_invalid_json_then_succeeds() -> None:
    replies = iter(
        [
            "not valid json",
            '{"thought": "Fixed", "type": "final_answer", "final_answer": "Recovered"}',
        ]
    )
    seen_payloads: list[dict] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen_payloads.append(json.loads(request.content.decode("utf-8")))
        return _chat_response(next(replies))

    llm = HttpLlmClient(
        base_url="https://example.com/v1",
        api_key="test-key",
        model="openrouter/free",
        max_retries=1,
        transport=httpx.MockTransport(handler),
    )
    decision = llm.decide([Message(role="user", content="hi")])

    assert decision.final_answer == "Recovered"
    assert len(seen_payloads) == 2
    assert "Invalid JSON or schema" in seen_payloads[1]["messages"][-1]["content"]


def test_http_llm_raises_after_exhausting_retries() -> None:
    def handler(_request: httpx.Request) -> httpx.Response:
        return _chat_response('{"thought": "Missing payload", "type": "tool_call"}')

    llm = HttpLlmClient(
        base_url="https://example.com/v1",
        api_key="test-key",
        model="openrouter/free",
        max_retries=1,
        transport=httpx.MockTransport(handler),
    )
    with pytest.raises(ValueError, match="after 2 attempts"):
        llm.decide([Message(role="user", content="hi")])


def test_http_llm_accumulates_token_usage_across_retries() -> None:
    replies = iter(
        [
            (
                "bad json",
                {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15},
            ),
            (
                '{"thought": "OK", "type": "final_answer", "final_answer": "Done"}',
                {"prompt_tokens": 20, "completion_tokens": 10, "total_tokens": 30},
            ),
        ]
    )

    def handler(_request: httpx.Request) -> httpx.Response:
        content, usage = next(replies)
        return _chat_response(content, usage=usage)

    llm = HttpLlmClient(
        base_url="https://example.com/v1",
        api_key="test-key",
        model=" -flash",
        max_retries=1,
        transport=httpx.MockTransport(handler),
    )
    llm.decide([Message(role="user", content="hi")])

    assert llm.last_usage is not None
    assert llm.last_usage.prompt_tokens == 30
    assert llm.last_usage.completion_tokens == 15
    assert llm.last_usage.total_tokens == 45


def test_http_llm_retries_on_503_and_times_out_cleanly(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr("mini_harness.llm.time.sleep", lambda _secs: None)
    attempts = 0

    def handler(_request: httpx.Request) -> httpx.Response:
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            return httpx.Response(503)
        return _chat_response(
            '{"thought": "Recovered", "type": "final_answer", "final_answer": "OK"}'
        )

    llm = HttpLlmClient(
        base_url="https://example.com/v1",
        api_key="test-key",
        model="openrouter/free",
        transport=httpx.MockTransport(handler),
    )
    decision = llm.decide([Message(role="user", content="hi")])
    assert decision.final_answer == "OK"
    assert attempts == 2

    def timeout_handler(_request: httpx.Request) -> httpx.Response:
        raise httpx.ReadTimeout("timed out")

    timeout_llm = HttpLlmClient(
        base_url="https://example.com/v1",
        api_key="test-key",
        model="openrouter/free",
        timeout=5.0,
        transport=httpx.MockTransport(timeout_handler),
    )
    with pytest.raises(TimeoutError, match="timed out"):
        timeout_llm.decide([Message(role="user", content="hi")])


def test_http_llm_streams_sse_tokens_and_usage() -> None:
    sse_body = (
        'data: {"choices":[{"delta":{"content":"{\\"thought\\": \\"Hi\\","}}]}\n\n'
        'data: {"choices":[{"delta":{"content":"\\"type\\": \\"final_answer\\", \\"final_answer\\": \\"Streamed!\\"}"}}]}\n\n'
        'data: {"choices":[],"usage":{"prompt_tokens":12,"completion_tokens":8,"total_tokens":20}}\n\n'
        "data: [DONE]\n\n"
    )

    def handler(request: httpx.Request) -> httpx.Response:
        payload = json.loads(request.content.decode("utf-8"))
        assert payload["stream"] is True
        return httpx.Response(
            200,
            content=sse_body.encode("utf-8"),
            headers={"content-type": "text/event-stream"},
        )

    tokens: list[str] = []
    llm = HttpLlmClient(
        base_url="https://example.com/v1",
        api_key="test-key",
        model="openrouter/free",
        stream=True,
        on_token=tokens.append,
        transport=httpx.MockTransport(handler),
    )
    decision = llm.decide([Message(role="user", content="hi")])

    assert decision.final_answer == "Streamed!"
    assert len(tokens) == 2
    assert llm.last_usage is not None
    assert llm.last_usage.total_tokens == 20


class _FakeCompletions:
    def __init__(self, handler) -> None:
        self._handler = handler

    def create(self, **kwargs):
        return self._handler(**kwargs)


def _fake_sdk_client(handler) -> SimpleNamespace:
    return SimpleNamespace(
        chat=SimpleNamespace(completions=_FakeCompletions(handler))
    )


def test_openai_llm_parses_decision_and_retries_invalid_json() -> None:
    calls: list[dict] = []
    replies = iter(
        [
            ("bad json", SimpleNamespace(prompt_tokens=10, completion_tokens=4, total_tokens=14)),
            (
                '{"thought": "OK", "type": "final_answer", "final_answer": "SDK works"}',
                SimpleNamespace(prompt_tokens=20, completion_tokens=6, total_tokens=26),
            ),
        ]
    )

    def handler(**kwargs):
        calls.append(kwargs)
        content, usage = next(replies)
        return SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content=content))],
            usage=usage,
        )

    llm: LlmClient = OpenAILlmClient(
        base_url="https://example.com/v1",
        api_key="test-key",
        model="openrouter/free",
        max_retries=1,
        client=_fake_sdk_client(handler),
    )
    decision = llm.decide([Message(role="user", content="hi")])

    assert decision.final_answer == "SDK works"
    assert len(calls) == 2
    assert llm.last_usage is not None
    assert llm.last_usage.total_tokens == 40


def test_openai_llm_streams_tokens_and_handles_timeout() -> None:
    chunks = [
        SimpleNamespace(
            choices=[SimpleNamespace(delta=SimpleNamespace(content='{"thought": "Hi",'))],
            usage=None,
        ),
        SimpleNamespace(
            choices=[
                SimpleNamespace(
                    delta=SimpleNamespace(
                        content='"type": "final_answer", "final_answer": "SDK stream!"}'
                    )
                )
            ],
            usage=None,
        ),
        SimpleNamespace(
            choices=[],
            usage=SimpleNamespace(prompt_tokens=8, completion_tokens=7, total_tokens=15),
        ),
    ]

    def stream_handler(**kwargs):
        assert kwargs["stream"] is True
        return iter(chunks)

    tokens: list[str] = []
    llm = OpenAILlmClient(
        base_url="https://example.com/v1",
        api_key="test-key",
        model="openrouter/free",
        stream=True,
        on_token=tokens.append,
        client=_fake_sdk_client(stream_handler),
    )
    decision = llm.decide([Message(role="user", content="hi")])

    assert decision.final_answer == "SDK stream!"
    assert len(tokens) == 2
    assert llm.last_usage is not None
    assert llm.last_usage.total_tokens == 15

    def timeout_handler(**_kwargs):
        raise APITimeoutError(request=httpx.Request("POST", "https://example.com/v1"))

    timeout_llm = OpenAILlmClient(
        base_url="https://example.com/v1",
        api_key="test-key",
        model="openrouter/free",
        timeout=5.0,
        client=_fake_sdk_client(timeout_handler),
    )
    with pytest.raises(TimeoutError, match="timed out"):
        timeout_llm.decide([Message(role="user", content="hi")])


def test_openai_llm_native_tools_multi_call_and_message_mapping() -> None:
    seen_kwargs: list[dict] = []

    def handler(**kwargs):
        seen_kwargs.append(kwargs)
        if len(seen_kwargs) == 1:
            return SimpleNamespace(
                choices=[
                    SimpleNamespace(
                        message=SimpleNamespace(
                            content="Checking two files",
                            tool_calls=[
                                SimpleNamespace(
                                    id="call_1",
                                    function=SimpleNamespace(
                                        name="read_file", arguments='{"path": "a.py"}'
                                    ),
                                ),
                                SimpleNamespace(
                                    id="call_2",
                                    function=SimpleNamespace(
                                        name="read_file", arguments='{"path": "b.py"}'
                                    ),
                                ),
                            ],
                        )
                    )
                ],
                usage=SimpleNamespace(prompt_tokens=15, completion_tokens=10, total_tokens=25),
            )
        return SimpleNamespace(
            choices=[
                SimpleNamespace(
                    message=SimpleNamespace(content="Both files look good.", tool_calls=[])
                )
            ],
            usage=SimpleNamespace(prompt_tokens=30, completion_tokens=5, total_tokens=35),
        )

    llm = OpenAILlmClient(
        base_url="https://example.com/v1",
        api_key="test-key",
        model="openrouter/free",
        native_tools=True,
        client=_fake_sdk_client(handler),
    )
    d1 = llm.decide([Message(role="user", content="Check a.py and b.py")])
    assert d1.type == "tool_call"
    assert len(d1.tool_calls) == 2
    assert d1.tool_calls[0].id == "call_1"
    assert d1.tool_calls[1].arguments == {"path": "b.py"}
    assert "tools" in seen_kwargs[0]
    assert "response_format" not in seen_kwargs[0]

    d2 = llm.decide(
        [
            Message(role="user", content="Check a.py and b.py"),
            Message(role="assistant", content="", tool_calls=d1.tool_calls),
            Message(role="tool", content="print('a')", tool_name="read_file", tool_call_id="call_1"),
            Message(role="tool", content="print('b')", tool_name="read_file", tool_call_id="call_2"),
        ]
    )
    assert d2.type == "final_answer"
    assert d2.final_answer == "Both files look good."
    assert seen_kwargs[1]["messages"][1]["tool_calls"][0]["id"] == "call_1"
    assert seen_kwargs[1]["messages"][2]["role"] == "tool"
    assert seen_kwargs[1]["messages"][2]["tool_call_id"] == "call_1"


def test_openai_llm_native_tools_streaming() -> None:
    chunks = [
        SimpleNamespace(
            choices=[
                SimpleNamespace(
                    delta=SimpleNamespace(
                        content=None,
                        tool_calls=[
                            SimpleNamespace(
                                index=0,
                                id="call_99",
                                function=SimpleNamespace(name="list_files", arguments='{"path":'),
                            )
                        ],
                    )
                )
            ],
            usage=None,
        ),
        SimpleNamespace(
            choices=[
                SimpleNamespace(
                    delta=SimpleNamespace(
                        content=None,
                        tool_calls=[
                            SimpleNamespace(
                                index=0,
                                id=None,
                                function=SimpleNamespace(name=None, arguments=' "."}'),
                            )
                        ],
                    )
                )
            ],
            usage=None,
        ),
        SimpleNamespace(
            choices=[],
            usage=SimpleNamespace(prompt_tokens=10, completion_tokens=5, total_tokens=15),
        ),
    ]

    llm = OpenAILlmClient(
        base_url="https://example.com/v1",
        api_key="test-key",
        model="openrouter/free",
        stream=True,
        native_tools=True,
        client=_fake_sdk_client(lambda **_kw: iter(chunks)),
    )
    d = llm.decide([Message(role="user", content="List files")])
    assert d.type == "tool_call"
    assert len(d.tool_calls) == 1
    assert d.tool_calls[0].id == "call_99"
    assert d.tool_calls[0].name == "list_files"
    assert d.tool_calls[0].arguments == {"path": "."}
