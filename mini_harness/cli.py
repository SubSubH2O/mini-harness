"""CLI entrypoint for Phase 1 (MockLLM) and Phase 2 (--live real LLM)."""

import argparse
import sys
import termios
import threading
import time
import tty
from pathlib import Path
from typing import Any

from mini_harness.agent import DEFAULT_SYSTEM_PROMPT, StepLog, run_agent
from mini_harness.config import LlmConfig
from mini_harness.context import compact_messages, estimate_tokens
from mini_harness.llm import HttpLlmClient, LlmClient, MockLLM, OpenAILlmClient
from mini_harness.models import AgentDecision, Message, TokenUsage, ToolCall
from mini_harness.prompts import build_system_prompt
from mini_harness.storage import SessionStore


def _print_step(step: StepLog) -> None:
    token_info = (
        f", {step.usage.total_tokens} tokens" if step.usage else ""
    )
    print(f"\n[Step {step.step}] ({step.latency_ms:.2f} ms{token_info})")
    print(f"  think: {step.thought}")
    if step.decision_type == "tool_call":
        print(f"  tool_call: {step.tool_name}({step.tool_args})")
        print(f"  observation: {step.observation}")


def _read_key() -> str:
    fd = sys.stdin.fileno()
    old_settings = termios.tcgetattr(fd)
    try:
        tty.setraw(fd)
        ch = sys.stdin.read(1)
        if ch == "\x1b":
            seq = sys.stdin.read(2)
            if seq == "[A":
                return "UP"
            if seq == "[B":
                return "DOWN"
        if ch in {"\r", "\n"}:
            return "ENTER"
        if ch == "\x03":
            raise KeyboardInterrupt
        return ch
    finally:
        termios.tcsetattr(fd, termios.TCSADRAIN, old_settings)


def _select_yes_no(prompt: str) -> bool:
    options = ["Yes (Allow)", "No (Deny)"]
    selected = 0

    if not sys.stdin.isatty():
        while True:
            answer = input(f"{prompt} [y/n]: ").strip().lower()
            if answer in {"y", "n"}:
                return answer == "y"

    print(prompt)
    for idx, label in enumerate(options):
        prefix = ">" if idx == selected else " "
        print(f"  {prefix} {label}")

    while True:
        key = _read_key()
        if key == "UP":
            selected = (selected - 1) % len(options)
        elif key == "DOWN":
            selected = (selected + 1) % len(options)
        elif key == "ENTER":
            return selected == 0
        else:
            continue

        # Move cursor up 2 lines and redraw options cleanly.
        sys.stdout.write(f"\x1b[{len(options)}A")
        for idx, label in enumerate(options):
            prefix = ">" if idx == selected else " "
            sys.stdout.write(f"\x1b[2K  {prefix} {label}\n")
        sys.stdout.flush()


def _format_confirm_prompt(tool_name: str, arguments: dict[str, Any]) -> str:
    if tool_name == "write_file":
        path = arguments.get("path", "<unknown>")
        size = len(str(arguments.get("content", "")))
        return f"\n[Confirm] Allow 'write_file' on '{path}' ({size:,} chars)?"
    if tool_name == "edit_file":
        path = arguments.get("path", "<unknown>")
        return f"\n[Confirm] Allow 'edit_file' on '{path}'?"
    if tool_name == "run_safe_command":
        command = arguments.get("command", "<unknown>")
        return f"\n[Confirm] Allow 'run_safe_command': '{command}'?"
    return f"\n[Confirm] Allow '{tool_name}'?"


def _print_tool_start(tool_name: str, arguments: dict[str, Any]) -> None:
    labels = {
        "list_files": f"Listing '{arguments.get('path', '.')}'...",
        "read_file": f"Reading '{arguments.get('path', '')}'...",
        "search_text": f"Searching '{arguments.get('query', '')}'...",
        "retrieve_docs": f"Retrieving docs for '{arguments.get('query', '')}'...",
        "calculate_capacity": "Calculating capacity...",
        "write_file": f"Writing '{arguments.get('path', '')}'...",
        "edit_file": f"Editing '{arguments.get('path', '')}'...",
        "run_safe_command": f"Running '{arguments.get('command', '')}'...",
    }
    print(f"  {labels.get(tool_name, f'Running {tool_name}...')}")


def _cli_confirm(tool_name: str, arguments: dict[str, Any]) -> bool:
    return _select_yes_no(_format_confirm_prompt(tool_name, arguments))


class _ProgressLlm:
    """Wraps an LlmClient to display a live timer and streamed char count."""

    def __init__(self, inner: LlmClient) -> None:
        self._inner = inner
        self._chars = 0

    def on_token(self, delta: str) -> None:
        self._chars += len(delta)

    @property
    def last_usage(self) -> TokenUsage | None:
        return getattr(self._inner, "last_usage", None)

    def decide(self, messages: list[Message]) -> AgentDecision:
        stop = threading.Event()
        start = time.monotonic()
        self._chars = 0

        def _tick() -> None:
            while not stop.wait(0.25):
                elapsed = int(time.monotonic() - start)
                if self._chars > 0:
                    sys.stdout.write(f"\r  Streaming... {self._chars} chars ({elapsed}s)")
                else:
                    sys.stdout.write(f"\r  Thinking... {elapsed}s")
                sys.stdout.flush()

        timer_thread = threading.Thread(target=_tick, daemon=True)
        timer_thread.start()
        try:
            return self._inner.decide(messages)
        finally:
            stop.set()
            timer_thread.join(timeout=0.5)
            sys.stdout.write("\r\x1b[2K")
            sys.stdout.flush()


def _build_demo_llm() -> MockLLM:
    return MockLLM(
        [
            AgentDecision(
                thought="Inspect the workspace files first.",
                type="tool_call",
                tool_call=ToolCall(name="list_files", arguments={"path": "."}),
            ),
            AgentDecision(
                thought="Estimate QPS and storage for 100k DAU.",
                type="tool_call",
                tool_call=ToolCall(
                    name="calculate_capacity",
                    arguments={
                        "dau": 100_000,
                        "requests_per_user_per_day": 10,
                        "avg_payload_bytes": 512,
                    },
                ),
            ),
            AgentDecision(
                thought="Now I can summarize the design.",
                type="final_answer",
                final_answer=(
                    "Workspace inspected and capacity calculated. "
                    "At ~11.57 avg QPS (~23.15 peak QPS), a single stateless API "
                    "behind Nginx + one Postgres instance is sufficient."
                ),
            ),
        ]
    )


def _build_live_client(
    config: LlmConfig, backend: str
) -> HttpLlmClient | OpenAILlmClient:
    if backend == "sdk":
        return OpenAILlmClient(
            base_url=config.base_url,
            api_key=config.api_key,
            model=config.model,
            stream=True,
            native_tools=True,
        )
    return HttpLlmClient(
        base_url=config.base_url,
        api_key=config.api_key,
        model=config.model,
        stream=True,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="mini-harness System Design Agent")
    parser.add_argument(
        "goal",
        nargs="*",
        help="One-shot goal (omit to start interactive multi-turn chat)",
    )
    parser.add_argument(
        "--live",
        action="store_true",
        help="Use the real LLM configured in .env instead of MockLLM",
    )
    parser.add_argument(
        "--backend",
        choices=["http", "sdk"],
        default="http",
        help="Live LLM backend: raw httpx ('http') or official OpenAI SDK ('sdk')",
    )
    parser.add_argument(
        "--max-steps",
        type=int,
        default=15,
        help="Maximum steps per turn (default: 15)",
    )
    parser.add_argument(
        "--max-context-tokens",
        type=int,
        default=16000,
        help="Estimated token budget before automatic context compaction (default: 16000)",
    )
    parser.add_argument(
        "--resume",
        type=str,
        default=None,
        help="Resume a saved session ID from .mini_harness/sessions.db",
    )
    parser.add_argument(
        "--list-sessions",
        action="store_true",
        help="List saved sessions in .mini_harness/sessions.db and exit",
    )
    parser.add_argument(
        "--workspace",
        type=Path,
        default=Path.cwd(),
        help="Workspace directory the agent can access (default: current directory)",
    )
    args = parser.parse_args()
    workspace_root = args.workspace.resolve()
    one_shot_goal = " ".join(args.goal).strip()
    db_path = workspace_root / ".mini_harness" / "sessions.db"

    if args.list_sessions:
        with SessionStore(db_path) as store:
            sessions = store.list_sessions()
            if not sessions:
                print("No saved sessions.")
            for s in sessions:
                print(
                    f"{s.id} | {s.model} | {s.message_count} msgs | "
                    f"{s.total_tokens} tok | {s.updated_at}"
                )
        return

    llm: LlmClient
    if args.live:
        config = LlmConfig.from_env()
        live_client = _build_live_client(config, args.backend)
        progress_llm = _ProgressLlm(live_client)
        live_client.on_token = progress_llm.on_token
        llm = progress_llm
        system_prompt = build_system_prompt(native_tools=(args.backend == "sdk"))
        print(f"Mode: LIVE ({config.model}, backend={args.backend})")
    else:
        llm = _build_demo_llm()
        system_prompt = DEFAULT_SYSTEM_PROMPT
        print("Mode: MOCK (pass --live to use .env)")

    print(f"Workspace: {workspace_root}")

    store: SessionStore | None = None
    session_id: str | None = None
    history: list[Message] | None = None
    if args.live:
        store = SessionStore(db_path)
        if args.resume:
            history = store.load_messages(args.resume)
            session_id = args.resume
            print(f"Resumed session: {session_id} ({len(history)} messages)")
        else:
            session_id = store.create_session(workspace_root, model=config.model)
            print(f"Session: {session_id}")

    try:
        if one_shot_goal or not args.live:
            goal = one_shot_goal or "Design a URL shortener for 100k DAU"
            print(f"Goal: {goal}")
            result = run_agent(
                goal=goal,
                llm=llm,
                workspace_root=workspace_root,
                max_steps=args.max_steps,
                system_prompt=system_prompt,
                on_step=_print_step,
                on_tool_start=_print_tool_start,
                confirm=_cli_confirm,
                history=history,
                max_context_tokens=args.max_context_tokens,
            )
            if store is not None and session_id is not None:
                store.save_turn(session_id, result.messages, result.steps)
            print(
                f"\n=== Stopped ({result.stopped_reason}, {result.total_tokens} total tokens) ==="
            )
            if result.final_answer:
                print(result.final_answer)
            return

        print("Interactive chat started. Type '/compact' to prune history, or 'exit'/'quit' to stop.")
        while True:
            try:
                user_input = input("\nYou > ").strip()
            except (EOFError, KeyboardInterrupt):
                print("\nBye!")
                break
            if not user_input:
                continue
            if user_input.lower() in {"exit", "quit"}:
                print("Bye!")
                break
            if user_input.lower() == "/compact":
                if history:
                    before = estimate_tokens(history)
                    history = compact_messages(
                        history,
                        max_tokens=max(100, args.max_context_tokens // 2),
                        trigger_ratio=0.01,
                    )
                    after = estimate_tokens(history)
                    print(f"[Compacted] ~{before} -> ~{after} estimated tokens.")
                else:
                    print("[Compacted] No conversation history yet.")
                continue

            try:
                result = run_agent(
                    goal=user_input,
                    llm=llm,
                    workspace_root=workspace_root,
                    max_steps=args.max_steps,
                    system_prompt=system_prompt,
                    on_step=_print_step,
                    confirm=_cli_confirm,
                    history=history,
                    max_context_tokens=args.max_context_tokens,
                )
            except Exception as exc:
                print(f"\n[Error] {exc}")
                continue

            history = result.messages
            if store is not None and session_id is not None:
                store.save_turn(session_id, result.messages, result.steps)
            print(
                f"\n=== Turn finished ({result.stopped_reason}, {result.total_tokens} tokens) ==="
            )
            if result.final_answer:
                print(result.final_answer)
    finally:
        if store is not None:
            store.close()


if __name__ == "__main__":
    main()
