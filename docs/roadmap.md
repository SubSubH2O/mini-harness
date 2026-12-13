# Project Handoff & Roadmap

## Core Concept
**`mini-harness`** is a minimal, auditable **System Design Agent Harness** built from scratch in **Python 3.11+** (zero agent frameworks) as a hands-on introduction to AI Engineering.

```text
User Goal
   │
   ▼
[LLM Decision (JSON)] ──(tool_call)──► [Confirm / Sandbox] ──► [Execute Tool]
   ▲                                                                  │
   └───────────────────────(tool_result / observation)────────────────┘
   │
   ▼ (final_answer or max_steps reached)
Return Response + Step/Token Audit Trail
```

---

## Completed (Phases 1–4)
- **Data Contracts (`mini_harness/models.py`):** `Message`, `ToolCall` (`id`), `AgentDecision` (with boundary validation & multi-tool `tool_calls`), `TokenUsage`.
- **LLM Clients (`mini_harness/llm.py`):**
  - `LlmClient` protocol & deterministic `MockLLM` (records call history for offline tests).
  - `HttpLlmClient` (`httpx`, OpenAI-compatible `/chat/completions`, SSE streaming, `429`/`503` backoff, 30s timeout, Pydantic validation retries, token accumulation).
  - `OpenAILlmClient` (official `openai` SDK adapter with `native_tools=True` `tools=[...]` support and streaming tool-call deltas).
- **Sandboxed Tools (`mini_harness/tools.py` & `mini_harness/rag.py`):**
  - Read-only & math: `list_files`, `read_file` (with truncation), `search_text`, `retrieve_docs` (hybrid BM25 + `OpenAIEmbedder` cosine similarity with RRF), `calculate_capacity` (exact QPS, storage, bandwidth).
  - Side-effect tools: `write_file`, `edit_file` (unique-target match), `run_safe_command` (`shlex.split`, `shell=False`, `ALLOWED_COMMANDS`).
  - Workspace path-traversal & symlink-escape protection (`resolve_workspace_path`).
- **Agent Loop (`mini_harness/agent.py` & `mini_harness/context.py`):** `max_steps` cap, doom-loop detection (nudge on 3rd repeat, stop on 4th), parallel read-only tool execution (`ThreadPoolExecutor`), threshold-triggered two-tier context compaction (`estimate_tokens`, `compact_messages`), `GATED_TOOLS` confirmation, `<tool_output untrusted="true">` prompt-injection hardening, `StepLog`/`RunResult` observability, and multi-turn `history`.
- **Prompting, Config, Persistence & CLI (`mini_harness/prompts.py`, `config.py`, `storage.py`, `cli.py`):**
  - Single-source `TOOL_SPECS` / `tool_schemas()` + `grill-me` clarification + Mermaid diagram instruction.
  - `.env` / `.env.example` configured for **OpenRouter** (`openrouter/free`).
  - SQLite `SessionStore` (`.mini_harness/sessions.db`) with `--resume` and `--list-sessions`.
  - Interactive multi-turn CLI (`--live`, `--backend http|sdk`, `--workspace`, `--max-steps`, `--max-context-tokens`, `/compact`), live streaming timer, and Up/Down arrow `[y/n]` confirmation menu.
- **Systematic Evals & Tests (`mini_harness/evals.py`, `tests/`):**
  - Deterministic graders, `LlmJudge` (1–5 rubric), Retrieval Hit Rate@K + MRR, and 4-case benchmark (`python3 -m mini_harness.evals`).
  - 62 offline `pytest` tests passing + 1 live OpenRouter eval (`tests/test_evals.py`).

---

## Optional Next (Web / Full-Stack Extension)
- **FastAPI Wrapper + Minimal Web UI:** Expose `run_agent` and `SessionStore` over HTTP/SSE with browser-based `[Allow / Deny]` tool approval and Mermaid diagram rendering.
