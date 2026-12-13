# GEMINI.md — Project Rules for `mini-harness`

## 1. Project Goal
**`mini-harness`** is an **Introduction to AI Engineering** learning project: a minimal, auditable **System Design Agent Harness** built from scratch in **Python**.

- **Target Purpose (Hybrid):**
  - Inspect existing codebases/docs (`list_files`, `read_file`, `search_text`) to review architecture, bottlenecks, and trade-offs.
  - Perform exact back-of-the-envelope math (`calculate_capacity` for QPS, storage, bandwidth) instead of letting the LLM guess numbers.
  - Produce structured system design specs & Mermaid diagrams (`write_file`, gated by `[y/n]` confirmation).
- **Keep for later:** [docs/java-project-ideas.md](docs/java-project-ideas.md) holds future Java + Spring Boot backend project ideas (separate from this repo).

---

## 2. Teaching & Collaboration Style
- **Co-build incrementally:**
  1. Explain the AI engineering concept in plain English *before* writing code.
  2. **Always discuss the design/plan with the user and get confirmation before creating or editing any code.**
  3. Implement **one small, focused piece at a time** (no dumping huge multi-file scaffolds).
  4. Verify every step with `pytest` before moving on.
- **Clarity over cleverness:** Prefer explicit, readable Python over premature abstractions or magic.
- **Industry standard by default:** Always follow industry-standard patterns and practices unless constrained by hardware limits or cost (if deviating, explain the tradeoff explicitly).

---

## 3. Tech Stack & Dependency Rules
- **Python 3.11+**
- **Phase 1 & 2 (Build from scratch):**
  - **Zero agent frameworks** (no LangChain, LangGraph, CrewAI, PydanticAI, LlamaIndex).
  - Allowed core libraries: `pydantic` (schemas & validation), `httpx` (HTTP calls in Phase 2), `pytest` (unit tests & evals).
- **Phase 3 (Production SDK practice):**
  - Keep the same `LlmClient` interface and add an adapter using an **official provider SDK** (`openai` or `google-genai`) so both raw HTTP and real-world SDK patterns are understood.

---

## 4. Architecture & Interface Progression
- **Interface:** **CLI first** (terminal loop showing `think → tool_call → observation`), with optional FastAPI wrapper later.
- **LLM Progression:**
  - **Phase 1:** Deterministic `MockLLM` (free, fast, reproducible tests for the loop, `max_steps`, and edge cases).
  - **Phase 2:** Real LLM API (OpenAI-compatible / Gemini / DeepSeek / local Ollama) with strict JSON schema validation, retries, and `pytest` evals.

---

## 5. Safety, Guardrails & Observability
Every tool and agent run must enforce:
1. **Step limit:** Hard `max_steps` cap on every agent run to prevent infinite loops.
2. **Workspace sandbox:** File tools (`list_files`, `read_file`, `search_text`, `write_file`) must resolve paths and reject any path traversal or access outside the configured workspace root.
3. **Command allowlist:** Shell execution (`run_safe_command`) only permits explicitly allowlisted commands.
4. **Human-in-the-loop confirmation:** Require explicit `[y/n]` terminal confirmation before any write or command-execution tool runs.
5. **Observability:** Log each step (step number, model decision, tool name/args, result/error, latency/tokens when available).
