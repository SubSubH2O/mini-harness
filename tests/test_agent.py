"""Tests for the core agent loop, max_steps cap, and error recovery."""

from pathlib import Path

import httpx

from mini_harness.agent import StepLog, run_agent
from mini_harness.llm import HttpLlmClient, MockLLM
from mini_harness.models import AgentDecision, Message, ToolCall


def test_run_agent_tool_call_then_final_answer(tmp_path: Path) -> None:
    (tmp_path / "README.md").write_text("# Demo App", encoding="utf-8")

    llm = MockLLM(
        [
            AgentDecision(
                thought="Check what files exist.",
                type="tool_call",
                tool_call=ToolCall(name="list_files", arguments={"path": "."}),
            ),
            AgentDecision(
                thought="Now I can answer.",
                type="final_answer",
                final_answer="Found README.md in the workspace.",
            ),
        ]
    )

    seen_steps: list[StepLog] = []
    result = run_agent(
        goal="What is in this repo?",
        llm=llm,
        workspace_root=tmp_path,
        on_step=seen_steps.append,
    )

    assert result.stopped_reason == "final_answer"
    assert result.final_answer == "Found README.md in the workspace."
    assert len(result.steps) == 2
    assert len(seen_steps) == 2
    assert result.steps[0].observation == "README.md"
    assert result.steps[0].error is None
    assert llm.calls[1][-1].role == "tool"
    assert llm.calls[1][-1].tool_name == "list_files"


def test_run_agent_stops_at_max_steps(tmp_path: Path) -> None:
    loop_decision = AgentDecision(
        thought="Keep listing.",
        type="tool_call",
        tool_call=ToolCall(name="list_files", arguments={}),
    )
    llm = MockLLM([loop_decision, loop_decision, loop_decision])

    result = run_agent(
        goal="Loop forever",
        llm=llm,
        workspace_root=tmp_path,
        max_steps=2,
    )

    assert result.stopped_reason == "max_steps"
    assert result.final_answer is None
    assert len(result.steps) == 2


def test_run_agent_feeds_tool_errors_back_to_llm(tmp_path: Path) -> None:
    llm = MockLLM(
        [
            AgentDecision(
                thought="Try reading outside workspace.",
                type="tool_call",
                tool_call=ToolCall(name="read_file", arguments={"path": "../secret.txt"}),
            ),
            AgentDecision(
                thought="That was blocked, so report cleanly.",
                type="final_answer",
                final_answer="Cannot access files outside the workspace.",
            ),
        ]
    )

    result = run_agent(
        goal="Read ../secret.txt",
        llm=llm,
        workspace_root=tmp_path,
    )

    assert result.stopped_reason == "final_answer"
    assert result.steps[0].error is not None
    assert "escapes workspace root" in result.steps[0].error
    assert llm.calls[1][-1].role == "tool"
    assert llm.calls[1][-1].content.startswith("Error:")


def test_run_agent_gated_tool_requires_confirmation(tmp_path: Path) -> None:
    write_decision = AgentDecision(
        thought="Save the design spec.",
        type="tool_call",
        tool_call=ToolCall(
            name="write_file",
            arguments={"path": "spec.md", "content": "# Design"},
        ),
    )
    done_decision = AgentDecision(
        thought="Report outcome.",
        type="final_answer",
        final_answer="Done.",
    )

    denied_result = run_agent(
        goal="Write spec",
        llm=MockLLM([write_decision, done_decision]),
        workspace_root=tmp_path,
        confirm=lambda _name, _args: False,
    )
    assert denied_result.steps[0].error == "User denied tool 'write_file'"
    assert not (tmp_path / "spec.md").exists()

    approved_result = run_agent(
        goal="Write spec",
        llm=MockLLM([write_decision, done_decision]),
        workspace_root=tmp_path,
        confirm=lambda _name, _args: True,
    )
    assert approved_result.steps[0].error is None
    assert (tmp_path / "spec.md").read_text(encoding="utf-8") == "# Design"


def test_run_agent_edit_file_is_gated(tmp_path: Path) -> None:
    (tmp_path / "note.md").write_text("status: draft", encoding="utf-8")
    edit_decision = AgentDecision(
        thought="Update status.",
        type="tool_call",
        tool_call=ToolCall(
            name="edit_file",
            arguments={
                "path": "note.md",
                "target": "status: draft",
                "replacement": "status: final",
            },
        ),
    )
    done_decision = AgentDecision(
        thought="Done.",
        type="final_answer",
        final_answer="Updated.",
    )

    result = run_agent(
        goal="Finalize note",
        llm=MockLLM([edit_decision, done_decision]),
        workspace_root=tmp_path,
        confirm=lambda _name, _args: True,
    )
    assert result.steps[0].error is None
    assert (tmp_path / "note.md").read_text(encoding="utf-8") == "status: final"


def test_run_agent_aggregates_token_usage(tmp_path: Path) -> None:
    def handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "choices": [
                    {
                        "message": {
                            "content": '{"thought": "Done", "type": "final_answer", "final_answer": "OK"}'
                        }
                    }
                ],
                "usage": {"prompt_tokens": 50, "completion_tokens": 12, "total_tokens": 62},
            },
        )

    llm = HttpLlmClient(
        base_url="https://example.com/v1",
        api_key="test-key",
        model="openrouter/free",
        transport=httpx.MockTransport(handler),
    )
    result = run_agent(goal="Say OK", llm=llm, workspace_root=tmp_path)

    assert result.total_tokens == 62
    assert result.steps[0].usage is not None
    assert result.steps[0].usage.total_tokens == 62


def test_run_agent_resumes_multi_turn_history(tmp_path: Path) -> None:
    llm = MockLLM(
        [
            AgentDecision(
                thought="Answer turn 1",
                type="final_answer",
                final_answer="First answer.",
            ),
            AgentDecision(
                thought="Answer turn 2 using history",
                type="final_answer",
                final_answer="Follow-up answer.",
            ),
        ]
    )

    turn1 = run_agent(goal="Design X", llm=llm, workspace_root=tmp_path)
    turn2 = run_agent(
        goal="Now add caching",
        llm=llm,
        workspace_root=tmp_path,
        history=turn1.messages,
    )

    assert turn2.final_answer == "Follow-up answer."
    # Turn 2 sends: system + turn1 user + turn1 assistant + turn2 user
    assert len(llm.calls[1]) == 4
    assert llm.calls[1][1].content == "Design X"
    assert llm.calls[1][3].content == "Now add caching"


def test_run_agent_compacts_history_when_over_budget(tmp_path: Path) -> None:
    (tmp_path / "big.txt").write_text("x" * 1600, encoding="utf-8")
    llm = MockLLM(
        [
            AgentDecision(
                thought="Read big file",
                type="tool_call",
                tool_call=ToolCall(name="read_file", arguments={"path": "big.txt"}),
            ),
            AgentDecision(
                thought="Done turn 1",
                type="final_answer",
                final_answer="Read big.txt.",
            ),
            AgentDecision(
                thought="Turn 2",
                type="final_answer",
                final_answer="Follow-up.",
            ),
        ]
    )

    turn1 = run_agent(goal="Inspect big.txt", llm=llm, workspace_root=tmp_path)
    # Build enough recent messages after the tool output so it sits in the middle window
    history = [
        *turn1.messages,
        Message(role="user", content="Extra 1"),
        Message(role="assistant", content="Reply 1"),
        Message(role="user", content="Extra 2"),
        Message(role="assistant", content="Reply 2"),
        Message(role="user", content="Extra 3"),
        Message(role="assistant", content="Reply 3"),
    ]
    run_agent(
        goal="Final question",
        llm=llm,
        workspace_root=tmp_path,
        history=history,
        max_context_tokens=200,
    )

    sent_to_llm = llm.calls[-1]
    tool_msgs = [m for m in sent_to_llm if m.role == "tool"]
    assert len(tool_msgs) == 1
    assert tool_msgs[0].content.startswith("[Compacted: read_file output")


def test_run_agent_nudges_on_3rd_repeat_and_stops_on_4th(tmp_path: Path) -> None:
    repeated = AgentDecision(
        thought="List files again",
        type="tool_call",
        tool_call=ToolCall(name="list_files", arguments={"path": "."}),
    )

    # Case 1: Nudge on step 3 allows recovery on step 4
    recover_llm = MockLLM(
        [
            repeated,
            repeated,
            repeated,
            AgentDecision(
                thought="Change approach",
                type="final_answer",
                final_answer="Recovered after nudge.",
            ),
        ]
    )
    recovered = run_agent(goal="Inspect", llm=recover_llm, workspace_root=tmp_path)
    assert recovered.stopped_reason == "final_answer"
    assert recovered.final_answer == "Recovered after nudge."
    assert "3 times" in (recovered.steps[2].observation or "")

    # Case 2: 4th identical call triggers doom_loop stop
    stuck_llm = MockLLM([repeated, repeated, repeated, repeated])
    stuck = run_agent(goal="Inspect", llm=stuck_llm, workspace_root=tmp_path, max_steps=10)
    assert stuck.stopped_reason == "doom_loop"
    assert len(stuck.steps) == 4


def test_run_agent_executes_multiple_read_only_tools_in_parallel(tmp_path: Path) -> None:
    (tmp_path / "a.txt").write_text("alpha", encoding="utf-8")
    (tmp_path / "b.txt").write_text("beta", encoding="utf-8")

    llm = MockLLM(
        [
            AgentDecision(
                thought="Read both files at once",
                type="tool_call",
                tool_calls=[
                    ToolCall(id="c1", name="read_file", arguments={"path": "a.txt"}),
                    ToolCall(id="c2", name="read_file", arguments={"path": "b.txt"}),
                ],
            ),
            AgentDecision(
                thought="Done",
                type="final_answer",
                final_answer="alpha + beta",
            ),
        ]
    )
    result = run_agent(goal="Read both", llm=llm, workspace_root=tmp_path)
    assert result.final_answer == "alpha + beta"
    assert "alpha" in (result.steps[0].observation or "")
    assert 'untrusted="true"' in (result.steps[0].observation or "")
    assert "beta" in (result.steps[1].observation or "")
    tool_msgs = [m for m in result.messages if m.role == "tool"]
    assert [m.tool_call_id for m in tool_msgs] == ["c1", "c2"]


def test_run_agent_retrieve_docs_tool(tmp_path: Path) -> None:
    (tmp_path / "design.md").write_text(
        "Use a token bucket rate limiter at the API gateway.\n", encoding="utf-8"
    )
    llm = MockLLM(
        [
            AgentDecision(
                thought="Search docs via RAG",
                type="tool_call",
                tool_call=ToolCall(
                    name="retrieve_docs",
                    arguments={"query": "rate limiter gateway", "top_k": 2},
                ),
            ),
            AgentDecision(
                thought="Done",
                type="final_answer",
                final_answer="Found rate limiter doc.",
            ),
        ]
    )
    result = run_agent(goal="How is rate limiting done?", llm=llm, workspace_root=tmp_path)
    assert result.final_answer == "Found rate limiter doc."
    assert "[design.md:1-1]" in (result.steps[0].observation or "")
