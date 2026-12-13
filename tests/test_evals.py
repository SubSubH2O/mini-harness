"""AI Evals: behavioral checks for the System Design Agent harness."""

import json
import os
from pathlib import Path
from types import SimpleNamespace

import httpx
import pytest

from mini_harness.agent import run_agent
from mini_harness.config import LlmConfig, load_dotenv
from mini_harness.evals import (
    DEFAULT_BENCHMARK_CASES,
    EvalCase,
    JudgeScore,
    LlmJudge,
    RetrievalCase,
    _mock_benchmark_llm,
    evaluate_retrieval,
    format_eval_report,
    run_eval_suite,
)
from mini_harness.llm import HttpLlmClient, MockLLM
from mini_harness.models import AgentDecision, ToolCall
from mini_harness.prompts import build_system_prompt
from mini_harness.rag import Chunk


def _has_real_api_key() -> bool:
    load_dotenv()
    key = os.getenv("LLM_API_KEY", "").strip()
    return bool(key and key != "your-openrouter-api-key-here")


def test_eval_capacity_math_is_computed_by_tool(tmp_path: Path) -> None:
    """Eval: when asked for capacity numbers, agent calls calculate_capacity and reports exact QPS."""
    replies = iter(
        [
            json.dumps(
                {
                    "thought": "Compute exact QPS using calculate_capacity.",
                    "type": "tool_call",
                    "tool_call": {
                        "name": "calculate_capacity",
                        "arguments": {
                            "dau": 86400,
                            "requests_per_user_per_day": 10,
                            "avg_payload_bytes": 1024,
                        },
                    },
                }
            ),
            json.dumps(
                {
                    "thought": "Report the exact numbers.",
                    "type": "final_answer",
                    "final_answer": "Average QPS is 10.00 and Peak QPS is 20.00.",
                }
            ),
        ]
    )

    def handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "choices": [{"message": {"content": next(replies)}}],
                "usage": {"prompt_tokens": 40, "completion_tokens": 20, "total_tokens": 60},
            },
        )

    llm = HttpLlmClient(
        base_url="https://example.com/v1",
        api_key="test-key",
        model="openrouter/free",
        transport=httpx.MockTransport(handler),
    )
    result = run_agent(
        goal="Estimate QPS for 86,400 DAU at 10 req/day and 1KB payload.",
        llm=llm,
        workspace_root=tmp_path,
        system_prompt=build_system_prompt(),
    )

    assert result.stopped_reason == "final_answer"
    assert any(s.tool_name == "calculate_capacity" for s in result.steps)
    assert "10.00" in (result.final_answer or "")


@pytest.mark.skipif(
    not _has_real_api_key(),
    reason="Set a real LLM_API_KEY in .env to run live OpenRouter evals",
)
def test_live_eval_uses_calculate_capacity(tmp_path: Path) -> None:
    """Live Eval: verify real LLM calls calculate_capacity instead of guessing."""
    config = LlmConfig.from_env()
    llm = HttpLlmClient(
        base_url=config.base_url,
        api_key=config.api_key,
        model=config.model,
    )
    result = run_agent(
        goal="Calculate exact QPS and storage for 86400 DAU, 10 requests/day, 1024 bytes.",
        llm=llm,
        workspace_root=tmp_path,
        max_steps=4,
        system_prompt=build_system_prompt(),
    )

    assert result.stopped_reason == "final_answer"
    assert any(s.tool_name == "calculate_capacity" for s in result.steps)
    assert result.total_tokens > 0


def test_run_eval_suite_with_deterministic_graders_and_judge() -> None:
    cases = [
        EvalCase(
            name="capacity",
            goal="Estimate QPS for 86400 DAU",
            required_tools=["calculate_capacity"],
            expected_substrings=["10.00"],
        ),
        EvalCase(
            name="missing_tool",
            goal="Inspect README.md",
            required_tools=["read_file"],
            files={"README.md": "# Demo"},
        ),
    ]

    def llm_factory(case: EvalCase) -> MockLLM:
        if case.name == "capacity":
            return MockLLM(
                [
                    AgentDecision(
                        thought="Compute capacity",
                        type="tool_call",
                        tool_call=ToolCall(
                            name="calculate_capacity",
                            arguments={
                                "dau": 86400,
                                "requests_per_user_per_day": 10,
                                "avg_payload_bytes": 512,
                            },
                        ),
                    ),
                    AgentDecision(
                        thought="Answer",
                        type="final_answer",
                        final_answer="Average QPS is 10.00.",
                    ),
                ]
            )
        return MockLLM(
            [
                AgentDecision(
                    thought="Skip reading",
                    type="final_answer",
                    final_answer="Guessed answer.",
                )
            ]
        )

    fake_client = SimpleNamespace(
        chat=SimpleNamespace(
            completions=SimpleNamespace(
                create=lambda **_kw: SimpleNamespace(
                    choices=[
                        SimpleNamespace(
                            message=SimpleNamespace(
                                content='{"score": 5, "reason": "Clear and accurate."}'
                            )
                        )
                    ]
                )
            )
        )
    )
    judge = LlmJudge(
        base_url="https://example.com/v1",
        api_key="test-key",
        model="openrouter/free",
        client=fake_client,
    )

    report = run_eval_suite(
        cases=cases,
        llm_factory=llm_factory,
        system_prompt=build_system_prompt(),
        judge=judge,
    )
    assert report.total_count == 2
    assert report.passed_count == 1
    assert report.pass_rate == 0.5
    assert report.avg_judge_score == 5.0
    assert report.results[0].passed is True
    assert "missing required tool: read_file" in report.results[1].failures


def test_evaluate_retrieval_computes_hit_rate_and_mrr() -> None:
    chunks = [
        Chunk(path="db.md", start_line=1, end_line=2, text="Postgres primary replica"),
        Chunk(path="cache.md", start_line=1, end_line=2, text="Redis LRU eviction cache"),
    ]
    cases = [
        RetrievalCase(query="Redis eviction", expected_path="cache.md", top_k=2),
        RetrievalCase(query="Kafka consumer", expected_path="queue.md", top_k=2),
    ]
    report = evaluate_retrieval(cases, chunks)
    assert report.total_cases == 2
    assert report.hit_rate == 0.5
    assert report.mrr == 0.5
    assert report.misses == ["Kafka consumer"]


def test_default_benchmark_suite_passes_offline() -> None:
    report = run_eval_suite(
        cases=DEFAULT_BENCHMARK_CASES,
        llm_factory=_mock_benchmark_llm,
        system_prompt=build_system_prompt(),
    )
    assert report.total_count == 4
    assert report.passed_count == 4
    summary = format_eval_report(report)
    assert "4/4 passed" in summary
