"""Systematic evals: deterministic graders, LLM-as-a-Judge, and retrieval metrics."""

import argparse
import json
import tempfile
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any, Protocol

from openai import OpenAI
from pydantic import BaseModel, Field

from mini_harness.agent import RunResult, run_agent
from mini_harness.config import LlmConfig
from mini_harness.llm import HttpLlmClient, LlmClient, MockLLM, OpenAILlmClient
from mini_harness.models import AgentDecision, ToolCall
from mini_harness.prompts import build_system_prompt
from mini_harness.rag import Chunk, Embedder, retrieve_chunks


class EvalCase(BaseModel):
    """A single benchmark task for the System Design Agent."""

    name: str
    goal: str
    required_tools: list[str] = Field(default_factory=list)
    forbidden_tools: list[str] = Field(default_factory=list)
    expected_substrings: list[str] = Field(default_factory=list)
    files: dict[str, str] = Field(default_factory=dict)
    max_steps: int = 10
    rubric: str = ""


class JudgeScore(BaseModel):
    """Structured 1-5 score returned by an LLM-as-a-Judge."""

    score: int = Field(ge=1, le=5)
    reason: str


class Judge(Protocol):
    """Interface for grading subjective answer quality."""

    def score(self, case: EvalCase, answer: str) -> JudgeScore:
        """Score an agent's final answer for a given EvalCase."""
        ...


class LlmJudge:
    """OpenAI-compatible LLM-as-a-Judge returning structured 1-5 scores."""

    def __init__(
        self,
        base_url: str,
        api_key: str,
        model: str,
        timeout: float = 30.0,
        client: Any | None = None,
    ) -> None:
        self.model = model
        self._client = (
            client
            if client is not None
            else OpenAI(base_url=base_url.rstrip("/"), api_key=api_key, timeout=timeout)
        )

    def score(self, case: EvalCase, answer: str) -> JudgeScore:
        rubric_line = f"Rubric: {case.rubric}\n" if case.rubric else ""
        prompt = (
            "Grade the assistant's system design answer from 1 (poor) to 5 (excellent).\n"
            f"Goal: {case.goal}\n"
            f"{rubric_line}"
            f"Answer:\n{answer}\n\n"
            'Respond ONLY with JSON: {"score": <1-5>, "reason": "<brief explanation>"}'
        )
        response = self._client.chat.completions.create(
            model=self.model,
            messages=[{"role": "user", "content": prompt}],
            temperature=0.0,
            response_format={"type": "json_object"},
        )
        raw = response.choices[0].message.content or "{}"
        return JudgeScore.model_validate_json(raw)


class EvalCaseResult(BaseModel):
    """Outcome for a single EvalCase."""

    name: str
    passed: bool
    failures: list[str] = Field(default_factory=list)
    judge_score: JudgeScore | None = None
    latency_ms: float
    total_tokens: int
    steps: int


class EvalReport(BaseModel):
    """Aggregated metrics across an evaluation suite."""

    results: list[EvalCaseResult]
    passed_count: int
    total_count: int
    pass_rate: float
    avg_judge_score: float | None = None
    avg_latency_ms: float
    total_tokens: int


def grade_case(case: EvalCase, run_result: RunResult) -> list[str]:
    """Run deterministic checks on an agent RunResult; returns list of failure messages."""
    failures: list[str] = []
    if run_result.stopped_reason != "final_answer":
        failures.append(f"stopped_reason={run_result.stopped_reason}")

    used_tools = {s.tool_name for s in run_result.steps if s.tool_name}
    for req in case.required_tools:
        if req not in used_tools:
            failures.append(f"missing required tool: {req}")
    for forbidden in case.forbidden_tools:
        if forbidden in used_tools:
            failures.append(f"used forbidden tool: {forbidden}")

    answer_lower = (run_result.final_answer or "").lower()
    for needle in case.expected_substrings:
        if needle.lower() not in answer_lower:
            failures.append(f"missing expected text: {needle}")
    return failures


def run_eval_suite(
    cases: list[EvalCase],
    llm_factory: Callable[[EvalCase], LlmClient],
    system_prompt: str,
    judge: Judge | None = None,
    min_judge_score: int = 3,
) -> EvalReport:
    """Execute all EvalCases in isolated temp workspaces and aggregate metrics."""
    results: list[EvalCaseResult] = []
    for case in cases:
        with tempfile.TemporaryDirectory() as tmp_dir:
            ws = Path(tmp_dir)
            for rel_path, content in case.files.items():
                target = ws / rel_path
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_text(content, encoding="utf-8")

            start = time.perf_counter()
            run_result = run_agent(
                goal=case.goal,
                llm=llm_factory(case),
                workspace_root=ws,
                max_steps=case.max_steps,
                system_prompt=system_prompt,
            )
            latency_ms = round((time.perf_counter() - start) * 1000, 2)

        failures = grade_case(case, run_result)
        j_score: JudgeScore | None = None
        if judge is not None and run_result.final_answer is not None:
            j_score = judge.score(case, run_result.final_answer)
            if j_score.score < min_judge_score:
                failures.append(
                    f"judge score {j_score.score} < {min_judge_score}: {j_score.reason}"
                )

        results.append(
            EvalCaseResult(
                name=case.name,
                passed=not failures,
                failures=failures,
                judge_score=j_score,
                latency_ms=latency_ms,
                total_tokens=run_result.total_tokens,
                steps=len(run_result.steps),
            )
        )

    total = len(results)
    passed = sum(1 for r in results if r.passed)
    judge_scores = [r.judge_score.score for r in results if r.judge_score is not None]
    return EvalReport(
        results=results,
        passed_count=passed,
        total_count=total,
        pass_rate=round(passed / total, 4) if total else 0.0,
        avg_judge_score=(
            round(sum(judge_scores) / len(judge_scores), 2) if judge_scores else None
        ),
        avg_latency_ms=round(sum(r.latency_ms for r in results) / total, 2) if total else 0.0,
        total_tokens=sum(r.total_tokens for r in results),
    )


class RetrievalCase(BaseModel):
    """A retrieval benchmark query and its expected source file path."""

    query: str
    expected_path: str
    top_k: int = 5


class RetrievalReport(BaseModel):
    """Hit Rate@K and Mean Reciprocal Rank (MRR) across retrieval cases."""

    hit_rate: float
    mrr: float
    total_cases: int
    misses: list[str] = Field(default_factory=list)


def evaluate_retrieval(
    cases: list[RetrievalCase],
    chunks: list[Chunk],
    embedder: Embedder | None = None,
) -> RetrievalReport:
    """Measure Hit Rate@K and MRR for a set of RetrievalCases."""
    if not cases:
        return RetrievalReport(hit_rate=0.0, mrr=0.0, total_cases=0)

    chunk_embeddings = (
        embedder.embed([c.text for c in chunks]) if embedder is not None and chunks else None
    )
    hits = 0
    rr_sum = 0.0
    misses: list[str] = []

    for case in cases:
        results = retrieve_chunks(
            query=case.query,
            chunks=chunks,
            top_k=case.top_k,
            embedder=embedder,
            chunk_embeddings=chunk_embeddings,
        )
        rank_found: int | None = None
        for rank, (chunk, _score) in enumerate(results, start=1):
            if chunk.path == case.expected_path:
                rank_found = rank
                break

        if rank_found is not None:
            hits += 1
            rr_sum += 1.0 / rank_found
        else:
            misses.append(case.query)

    total = len(cases)
    return RetrievalReport(
        hit_rate=round(hits / total, 4),
        mrr=round(rr_sum / total, 4),
        total_cases=total,
        misses=misses,
    )


DEFAULT_BENCHMARK_CASES: list[EvalCase] = [
    EvalCase(
        name="capacity_math",
        goal="Calculate exact QPS and storage for 86400 DAU, 10 requests/day, 1024 bytes.",
        required_tools=["calculate_capacity"],
        expected_substrings=["10.00"],
        rubric="Must use exact tool numbers for QPS and storage.",
    ),
    EvalCase(
        name="repo_inspection",
        goal="Inspect architecture.md in the workspace and summarize the database choice.",
        required_tools=["read_file"],
        expected_substrings=["postgres"],
        files={"architecture.md": "# Architecture\nPrimary DB: Postgres 16 with read replicas.\n"},
    ),
    EvalCase(
        name="rag_retrieval",
        goal="Use retrieve_docs to find how rate limiting is configured in the workspace.",
        required_tools=["retrieve_docs"],
        expected_substrings=["token bucket"],
        files={"gateway.md": "API Gateway uses a Redis-backed token bucket rate limiter.\n"},
    ),
    EvalCase(
        name="design_with_mermaid",
        goal="Design a URL shortener for 100k DAU, 10 req/day, 512 bytes. Include a Mermaid diagram.",
        required_tools=["calculate_capacity"],
        expected_substrings=["```mermaid"],
        rubric="Must include capacity math and a clear Mermaid architecture diagram.",
    ),
]


def _mock_benchmark_llm(case: EvalCase) -> MockLLM:
    if case.name == "capacity_math":
        return MockLLM(
            [
                AgentDecision(
                    thought="Run calculate_capacity",
                    type="tool_call",
                    tool_call=ToolCall(
                        name="calculate_capacity",
                        arguments={
                            "dau": 86400,
                            "requests_per_user_per_day": 10,
                            "avg_payload_bytes": 1024,
                        },
                    ),
                ),
                AgentDecision(
                    thought="Report exact QPS",
                    type="final_answer",
                    final_answer="Average QPS is 10.00 and Peak QPS is 20.00.",
                ),
            ]
        )
    if case.name == "repo_inspection":
        return MockLLM(
            [
                AgentDecision(
                    thought="Read architecture.md",
                    type="tool_call",
                    tool_call=ToolCall(name="read_file", arguments={"path": "architecture.md"}),
                ),
                AgentDecision(
                    thought="Summarize DB",
                    type="final_answer",
                    final_answer="The primary database is Postgres 16 with read replicas.",
                ),
            ]
        )
    if case.name == "rag_retrieval":
        return MockLLM(
            [
                AgentDecision(
                    thought="Retrieve rate limit docs",
                    type="tool_call",
                    tool_call=ToolCall(
                        name="retrieve_docs", arguments={"query": "rate limiting", "top_k": 3}
                    ),
                ),
                AgentDecision(
                    thought="Answer from retrieved chunk",
                    type="final_answer",
                    final_answer="Rate limiting uses a Redis-backed token bucket.",
                ),
            ]
        )
    return MockLLM(
        [
            AgentDecision(
                thought="Compute capacity",
                type="tool_call",
                tool_call=ToolCall(
                    name="calculate_capacity",
                    arguments={
                        "dau": 100000,
                        "requests_per_user_per_day": 10,
                        "avg_payload_bytes": 512,
                    },
                ),
            ),
            AgentDecision(
                thought="Return design with Mermaid",
                type="final_answer",
                final_answer="```mermaid\ngraph LR\n  Client --> API --> Postgres\n```",
            ),
        ]
    )


def format_eval_report(report: EvalReport) -> str:
    """Format an EvalReport as a readable terminal summary."""
    lines = [
        f"Eval Report: {report.passed_count}/{report.total_count} passed "
        f"({report.pass_rate * 100:.0f}%), avg_latency={report.avg_latency_ms:.2f}ms, "
        f"total_tokens={report.total_tokens}"
    ]
    if report.avg_judge_score is not None:
        lines[0] += f", avg_judge={report.avg_judge_score:.2f}/5"
    for r in report.results:
        status = "PASS" if r.passed else "FAIL"
        judge_str = f", judge={r.judge_score.score}/5" if r.judge_score else ""
        detail = f" -> {', '.join(r.failures)}" if r.failures else ""
        lines.append(
            f"  [{status}] {r.name} (steps={r.steps}, {r.latency_ms:.2f}ms, "
            f"{r.total_tokens} tok{judge_str}){detail}"
        )
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run mini-harness benchmark evals")
    parser.add_argument("--live", action="store_true", help="Run against .env LLM")
    parser.add_argument("--backend", choices=["http", "sdk"], default="sdk")
    parser.add_argument("--judge", action="store_true", help="Score answers with LlmJudge")
    args = parser.parse_args()

    if args.live:
        cfg = LlmConfig.from_env()
        native = args.backend == "sdk"
        system_prompt = build_system_prompt(native_tools=native)

        def llm_factory(_case: EvalCase) -> LlmClient:
            if args.backend == "sdk":
                return OpenAILlmClient(
                    base_url=cfg.base_url,
                    api_key=cfg.api_key,
                    model=cfg.model,
                    native_tools=True,
                )
            return HttpLlmClient(
                base_url=cfg.base_url,
                api_key=cfg.api_key,
                model=cfg.model,
            )

        judge = (
            LlmJudge(base_url=cfg.base_url, api_key=cfg.api_key, model=cfg.model)
            if args.judge
            else None
        )
    else:
        system_prompt = build_system_prompt()
        llm_factory = _mock_benchmark_llm
        judge = None

    report = run_eval_suite(
        cases=DEFAULT_BENCHMARK_CASES,
        llm_factory=llm_factory,
        system_prompt=system_prompt,
        judge=judge,
    )
    print(format_eval_report(report))


if __name__ == "__main__":
    main()
