# mini-harness

A minimal, auditable **System Design Agent Harness** built from scratch in **Python 3.11+** (zero agent frameworks) with a **FastAPI + SSE** backend and a **React + TypeScript + Tailwind** web UI.

```text
User Goal
   │
   ▼
[LLM Decision (Native Tools / JSON)] ──(tool_call)──► [Sandbox & Approval] ──► [Execute Tool(s)]
   ▲                                                                                 │
   └───────────────────────────(observation + compaction)────────────────────────────┘
   │
   ▼ (final_answer / max_steps / doom_loop)
Response + Step/Token Audit Trail + SQLite Session
```

---

## Key Capabilities

- **Dual LLM Backends (`mini_harness/llm.py`):**
  - `OpenAILlmClient` using the official `openai` SDK with native `tools=[...]` function calling, streaming tool-call deltas, and Pydantic validation retries.
  - `HttpLlmClient` built directly on `httpx` with SSE streaming, `429`/`503` backoff, and token accumulation.
  - `MockLLM` for deterministic offline testing.
- **Controlled Agent Loop (`mini_harness/agent.py`):**
  - Hard `max_steps` cap, **doom-loop detection** (nudges on 3rd identical call, stops on 4th), and **parallel execution** (`ThreadPoolExecutor`) for independent read-only tools.
- **Sandboxed Tools & Hybrid RAG (`mini_harness/tools.py`, `mini_harness/rag.py`):**
  - Workspace inspection (`list_files`, `read_file`, `search_text`), exact capacity math (`calculate_capacity`), and gated side-effect tools (`write_file`, `edit_file`, `run_safe_command`).
  - `retrieve_docs`: 45-line/8-overlap workspace chunking + **BM25** + **OpenAI embeddings** cosine similarity fused via **Reciprocal Rank Fusion (RRF)**.
- **Context Engineering & Guardrails (`mini_harness/context.py`, `mini_harness/prompts.py`):**
  - Threshold-triggered two-tier context compaction (KV-cache friendly no-op below 80%, tool-output pruning, and summarization/trimming fallback).
  - Path-traversal & symlink-escape protection, `shell=False` command allowlist, `<tool_output untrusted="true">` prompt-injection delimiting, and human-in-the-loop approvals.
- **Persistence & Systematic Evals (`mini_harness/storage.py`, `mini_harness/evals.py`):**
  - SQLite `SessionStore` (`.mini_harness/sessions.db`) with session resume and per-step latency/token audit logs.
  - Benchmark eval suite with deterministic graders, `LlmJudge` (1–5 rubric), and retrieval **Hit Rate@K / MRR** metrics.
- **Web UI & CLI (`mini_harness/server.py`, `mini_harness/cli.py`, `frontend/`):**
  - FastAPI SSE streaming with HTTP `[Allow / Deny]` tool approval, per-session workspace folder picker, slash-command dropup (`/compact`, `/quit`), collapsible step inspector, and expandable **Mermaid** architecture diagrams.

---

## Quick Start

### 1. Configure Environment
```zsh
cp .env.example .env
# Set LLM_API_KEY, LLM_BASE_URL, and LLM_MODEL in .env
```

### 2. Install & Build
```zsh
pip install -e .
npm --prefix frontend install && npm --prefix frontend run build
```

### 3. Run the Web UI
```zsh
python3 -m mini_harness.server
```
Open **http://127.0.0.1:8000** in your browser.

### 4. Run the CLI
```zsh
# Live interactive mode (official SDK + native tools)
python3 -m mini_harness.cli --live --backend sdk

# Resume a saved session
python3 -m mini_harness.cli --list-sessions
python3 -m mini_harness.cli --live --backend sdk --resume <session_id>
```

### 5. Run Tests & Evals
```zsh
# Offline unit & integration tests
python3 -m pytest -k "not test_live_eval_uses_calculate_capacity"

# Benchmark eval suite
python3 -m mini_harness.evals
```
